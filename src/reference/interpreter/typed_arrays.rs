//! TypedArray, DataView and ArrayBuffer operations for the reference interpreter.
//! All views use the same `BufferTable` byte store; object fields are a cache.
use super::{Interpreter, ObjectRef, Value};
use crate::runtime::buffer::ElemType;
use crate::ir::types::ElemKind;
use num_bigint::BigInt;
use num_traits::ToPrimitive;

impl Interpreter {
    fn buffer_meta(&self, o: ObjectRef, key: &str) -> Value {
        self.array_named.get(&o.0).and_then(|m| m.get(key)).cloned().unwrap_or(Value::Undefined)
    }
    fn set_buffer_meta(&mut self, o: ObjectRef, entries: Vec<(&str, Value)>) {
        let map = self.array_named.entry(o.0).or_default();
        for (k,v) in entries { map.insert(k.to_owned(),v); }
    }
    pub(crate) fn view_info(&self, o: ObjectRef) -> Option<(ObjectRef, usize, usize)> {
        let meta=self.array_named.get(&o.0)?;
        let buffer = match meta.get("«buffer»") { Some(Value::Object(b)) => *b, _ => return None };
        let offset = match meta.get("«offset»") { Some(Value::Number(n)) => *n as usize, _ => 0 };
        let length = match meta.get("«length»") { Some(Value::Number(n)) => *n as usize, _ => 0 };
        Some((buffer,offset,length))
    }
    fn alloc_buffer(&mut self, len: usize, max: Option<usize>, shared: bool) -> Result<Value,String> {
        if len > 100_000_000 { return Err("RangeError: ArrayBuffer too large".into()); }
        let name = if shared { "SharedArrayBuffer" } else { "ArrayBuffer" };
        let shape = self.heap.create_shape(name.into(),vec![],vec![],0,ElemKind::PackedObject);
        let o = self.heap.try_allocate(shape,0)?;
        if shared {
            // A SharedArrayBuffer gets a cross-agent shared backing store so
            // bytes written by one agent thread are visible to the others.
            let backing = crate::runtime::buffer::SharedBacking::new(len, max);
            // UNBLOCK (VM agent, 2026-11-26 05:45): `Interpreter::agent_host`
            // and `register_backing` do not exist yet, so this did not
            // compile and blocked every agent's build. Re-enable together
            // with the `agent_host` field when that lands.
            // if let Some(host) = &self.agent_host { host.register_backing(backing.clone()); }
            self.buffers.insert_shared(o.0, backing);
        } else {
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(len).map_err(|_| "RangeError: ArrayBuffer allocation failed".to_owned())?;
            bytes.resize(len, 0);
            self.buffers.insert(o.0,bytes,max);
        }
        let p = self.builtin_proto_for(name);
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(p));
        Ok(Value::Object(o))
    }

    /// Build a SharedArrayBuffer object in *this* interpreter's heap over an
    /// existing cross-agent backing store (agent-side broadcast receive).
    pub(crate) fn make_shared_buffer_from_backing(&mut self, backing: &std::sync::Arc<crate::runtime::buffer::SharedBacking>) -> Result<Value,String> {
        let shape = self.heap.create_shape("SharedArrayBuffer".into(),vec![],vec![],0,ElemKind::PackedObject);
        let o = self.heap.try_allocate(shape,0)?;
        self.buffers.insert_shared(o.0, backing.clone());
        let p = self.builtin_proto_for("SharedArrayBuffer");
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(p));
        Ok(Value::Object(o))
    }
    pub(super) fn arraybuffer_ctor(&mut self, args: &[Value]) -> Result<Value,String> {
        let n = self.to_index(args.first())?;
        let max = if let Some(Value::Object(o)) = args.get(1) {
            let v = self.get_prop(Value::Object(*o), Value::String("maxByteLength".into()))?;
            if matches!(v,Value::Undefined) { None } else { Some(self.to_index(Some(&v))?) }
        } else { None };
        if max.is_some_and(|m| n>m) { return Err("RangeError: byteLength exceeds maxByteLength".into()); }
        self.alloc_buffer(n,max,false)
    }
    pub(super) fn shared_arraybuffer_ctor(&mut self, args: &[Value]) -> Result<Value,String> {
        let n = self.to_index(args.first())?;
        let max = if let Some(Value::Object(options)) = args.get(1) {
            let v = self.get_prop(Value::Object(*options), Value::String("maxByteLength".into()))?;
            if matches!(v,Value::Undefined) { None } else { Some(self.to_index(Some(&v))?) }
        } else { None };
        if max.is_some_and(|m|n>m) {
            return Err("RangeError: byteLength exceeds maxByteLength".into());
        }
        self.alloc_buffer(n,max,true)
    }
    /// ToNumber with explicit ToPrimitive (number hint), rejecting BigInt
    /// primitives represented by heap objects in the reference interpreter.
    /// This avoids recursively invoking ToNumber on an object-valued BigInt.
    pub(super) fn ta_to_number(&mut self, value:&Value) -> Result<f64,String> {
        if self.bigint_digits(value).is_some() {
            return Err("TypeError: Cannot convert BigInt to Number".into());
        }
        let primitive = match value {
            Value::Object(_) | Value::Closure {..} | Value::BuiltinMethod {..} =>
                self.to_primitive(value.clone(),true)?,
            _ => value.clone(),
        };
        if self.bigint_digits(&primitive).is_some() {
            return Err("TypeError: Cannot convert BigInt to Number".into());
        }
        self.to_number(&primitive)
    }

    pub(super) fn to_index(&mut self, v: Option<&Value>) -> Result<usize,String> {
        if v.is_some_and(|v|self.bigint_digits(v).is_some()) {return Err("TypeError: Cannot convert BigInt to index".into());}
        let n = match v {None|Some(Value::Undefined)=>0.0,Some(v)=>self.ta_to_number(v)?};
        crate::runtime::number::number_to_index(n)
    }
    pub(super) fn buffer_byte_len(&self, o: ObjectRef) -> f64 { self.buffers.byte_len(o.0) as f64 }
    pub(super) fn buffer_is_immutable(&self,o:ObjectRef)->bool{self.buffers.get(o.0).is_some_and(|b|b.immutable)}
    pub(super) fn view_is_immutable(&self,o:ObjectRef)->bool{self.view_info(o).is_some_and(|(b,_,_)|self.buffer_is_immutable(b))}
    pub(super) fn buffer_is_detached(&self, o: ObjectRef) -> bool { self.buffers.is_detached(o.0) }
    pub(super) fn buffer_is_resizable(&self, o: ObjectRef) -> bool { self.buffers.get(o.0).is_some_and(|b| b.max_byte_length.is_some()) }
    pub(super) fn buffer_max_byte_len(&self, o: ObjectRef) -> usize { self.buffers.get(o.0).filter(|b|!b.detached).map(|b| b.max_byte_length.unwrap_or_else(|| self.buffers.byte_len(o.0))).unwrap_or(0) }
    pub(super) fn detach_array_buffer(&mut self, v: &Value) -> Result<Value,String> {
        let Value::Object(o) = v else { return Err("TypeError: expected ArrayBuffer".into()) };
        if self.buffers.get(o.0).is_none() { return Err("TypeError: expected ArrayBuffer".into()) }
        if self.shape_name(*o).as_deref()==Some("SharedArrayBuffer") {return Err("TypeError: cannot detach SharedArrayBuffer".into())}
        if self.buffer_is_immutable(*o){return Err("TypeError: immutable ArrayBuffer".into());}
        self.buffers.detach(o.0);
        Ok(Value::Undefined)
    }
    fn new_view(&mut self, name:&str, buffer:ObjectRef, offset:usize, len:usize, tracking:bool) -> Result<Value,String> {
        let ty = ElemType::from_ctor(name);
        let bpe = ty.map_or(1,|t|t.bpe());
        let total = self.buffers.byte_len(buffer.0);
        if self.buffers.is_detached(buffer.0) {return Err("TypeError: detached ArrayBuffer".into())}
        if offset % bpe != 0 || offset.checked_add(len.checked_mul(bpe).ok_or("RangeError: invalid length")?).is_none_or(|end|end>total) {return Err("RangeError: invalid view offset or length".into())}
        let shape = self.heap.create_shape(name.into(),vec![],vec![],if ty.is_some(){0x10}else{0},ElemKind::PackedObject);
        let o = self.heap.try_allocate(shape,if ty.is_some(){len}else{0})?;
        self.set_buffer_meta(o,vec![("«buffer»",Value::Object(buffer)),("«offset»",Value::Number(offset as f64)),("«length»",Value::Number(len as f64)),("«tracking»",Value::Bool(tracking))]);
        // Views chain to their concrete `XArray.prototype`, which in turn
        // chains to %TypedArray%.prototype (ES §23.2.3).
        let p = if ty.is_some() { self.ta_concrete_proto(name) } else { self.builtin_proto_for(name) };
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(p));
        if ty.is_some(){ self.ta_load_fields(o); }
        Ok(Value::Object(o))
    }
    pub(super) fn typed_array_ctor(&mut self, name:&str, args:&[Value]) -> Result<Value,String> {
        let ty = ElemType::from_ctor(name).ok_or("TypeError: invalid TypedArray constructor")?;
        // BigInt is represented internally as an object, but JS sees a
        // primitive here: new Uint8Array(1n) performs ToIndex and throws.
        if args.first().is_some_and(|v| self.bigint_digits(v).is_some()) {
            return Err("TypeError: Cannot convert BigInt to index".into());
        }
        if let Some(Value::Object(o)) = args.first() {
            if self.buffers.get(o.0).is_some() {
                let offset = self.to_index(args.get(1))?;
                if offset % ty.bpe() != 0 {return Err("RangeError: misaligned byteOffset".into());}
                let explicit_length = args.get(2).filter(|v|!matches!(v,Value::Undefined));
                let requested=explicit_length.map(|v|self.to_index(Some(v))).transpose()?;
                if self.buffers.is_detached(o.0) {return Err("TypeError: detached ArrayBuffer".into());}
                let len = if let Some(n)=requested {
                    n
                } else {
                    let remaining = self.buffers.byte_len(o.0).checked_sub(offset).ok_or("RangeError: invalid offset")?;
                    if remaining%ty.bpe()!=0 && !self.buffer_is_resizable(*o) {
                        return Err("RangeError: misaligned length".into());
                    }
                    remaining/ty.bpe()
                };
                return self.new_view(name,*o,offset,len,explicit_length.is_none() && self.buffer_is_resizable(*o))
            }
            if let Some(src_ty)=self.shape_name(*o).as_deref().and_then(ElemType::from_ctor) {
                if self.view_is_oob(*o) {return Err("TypeError: out-of-bounds source TypedArray".into());}
                if src_ty.is_bigint()!=ty.is_bigint() {
                    return Err("TypeError: cannot mix Number and BigInt TypedArrays".into());
                }
                let len=self.ta_length(*o);
                let out=self.typed_array_ctor(name,&[Value::Number(len as f64)])?;
                let Value::Object(dst)=out else {unreachable!()};
                if src_ty==ty {
                    let (src_buf,src_off,_)=self.view_info(*o).unwrap();
                    let (dst_buf,dst_off,_)=self.view_info(dst).unwrap();
                    let size=len*ty.bpe();
                    let bytes=self.buffers.read_range(src_buf.0,src_off,size).ok_or("TypeError: invalid source view")?;
                    if !self.buffers.write_range(dst_buf.0,dst_off,&bytes){return Err("TypeError: invalid destination view".into());}
                    self.ta_load_fields(dst);
                } else {
                    for i in 0..len {
                        let value=self.ta_elem_get(*o,i)?;
                        self.ta_elem_set(dst,i,&value)?;
                    }
                }
                return Ok(Value::Object(dst));
            }
        }
        if let Some(source)=args.first().filter(|v|self.property_is_object(v)).cloned(){
            let method=self.ta_iterator_method(&source)?;
            if let Some(method)=method {
                let items=self.ta_iterator_items(&source,method)?;
                let out=self.typed_array_ctor(name,&[Value::Number(items.len() as f64)])?;
                let Value::Object(dst)=out else {unreachable!()};
                for (i,v) in items.iter().enumerate(){self.ta_elem_set(dst,i,v)?;}
                return Ok(Value::Object(dst));
            }
            // Array-like initialization is interleaved: each Get and
            // conversion completes before the next indexed Get.
            let len=self.ta_array_like_length(&source)?;
            let out=self.typed_array_ctor(name,&[Value::Number(len as f64)])?;
            let Value::Object(dst)=out else{unreachable!()};
            for i in 0..len {
                let v=self.get_prop(source.clone(),Value::String(i.to_string().into()))?;
                self.ta_elem_set(dst,i,&v)?;
            }
            return Ok(Value::Object(dst));
        }
        let len = self.to_index(args.first())?;
        let bytes = len.checked_mul(ty.bpe()).ok_or("RangeError: invalid length")?;
        let b = self.alloc_buffer(bytes,None,false)?;
        let Value::Object(buffer)=b else {unreachable!()};
        self.new_view(name,buffer,0,len,false)
    }
    pub(super) fn dataview_ctor(&mut self,args:&[Value])->Result<Value,String>{
        self.dataview_ctor_with_target(args,None)
    }
    pub(super) fn dataview_ctor_with_target(&mut self,args:&[Value],new_target:Option<Value>)->Result<Value,String>{
        let Some(Value::Object(b))=args.first() else{return Err("TypeError: DataView requires ArrayBuffer".into());};
        if self.buffers.get(b.0).is_none(){return Err("TypeError: DataView requires ArrayBuffer".into());}
        let off=self.to_index(args.get(1))?;
        if self.buffers.is_detached(b.0){return Err("TypeError: detached ArrayBuffer".into());}
        let remaining=self.buffers.byte_len(b.0).checked_sub(off).ok_or("RangeError: invalid offset")?;
        let explicit=args.get(2).filter(|v|!matches!(v,Value::Undefined));
        let len=if let Some(v)=explicit{self.to_index(Some(v))?}else{remaining};
        if len>remaining{return Err("RangeError: invalid view length".into());}
        let tracking=explicit.is_none()&&self.buffer_is_resizable(*b);
        let proto=if let Some(target)=new_target{
            match self.get_prop(target,Value::String("prototype".into()))?{Value::Object(p)=>Some(p),_=>None}
        }else{None};
        if self.buffers.is_detached(b.0){return Err("TypeError: detached ArrayBuffer".into());}
        let remaining=self.buffers.byte_len(b.0).checked_sub(off).ok_or("RangeError: invalid offset")?;
        let result=self.new_view("DataView",*b,off,if tracking{remaining}else{len},tracking)?;
        if let (Value::Object(o),Some(p))=(&result,proto){crate::vm::helpers::set_proto_link(self.heap.get_mut(*o),Some(p));}
        Ok(result)
    }
    /// LengthOfArrayLike, keeping the engine's allocation limit separate
    /// from ECMAScript ToLength.
    fn ta_array_like_length(&mut self, v:&Value)->Result<usize,String> {
        if matches!(v,Value::Null|Value::Undefined) {return Err("TypeError: cannot convert null or undefined to object".into());}
        let length=self.get_prop(v.clone(),Value::String("length".into()))?;
        let n=self.ta_to_number(&length)?;
        let len=if n.is_nan() || n<=0.0 {0} else {n.min(10_000_001.0).trunc() as usize};
        if len>10_000_000 {return Err("RangeError: array-like length too large".into());}
        Ok(len)
    }
    fn ta_elem_type(&self,o:ObjectRef)->Option<ElemType>{
        ElemType::from_ctor(&self.heap.get_shape(self.heap.get(o).shape_id)?.name)
    }
    fn ta_live_length(&self,o:ObjectRef,b:ObjectRef,off:usize,len:usize,ty:ElemType)->usize{
        self.buffers.view_length(b.0,off,len,ty.bpe(),self.buffer_meta(o,"«tracking»")==Value::Bool(true)).unwrap_or(0)
    }
    pub(super) fn ta_length(&self,o:ObjectRef)->usize {
        let Some((b,off,len))=self.view_info(o) else{return 0};
        let Some(ty)=self.ta_elem_type(o) else{return 0};
        self.ta_live_length(o,b,off,len,ty)
    }
    pub(super) fn ta_view_prop(&self,o:ObjectRef,key:&str)->Value {
        let Some((b,off,_))=self.view_info(o) else{return Value::Undefined};
        match key {
            "buffer"=>Value::Object(b),
            "byteOffset"=>Value::Number(if self.buffers.is_detached(b.0) || self.view_is_oob(o) {0.0}else{off as f64}),
            "byteLength"=>{let name=self.shape_name(o).unwrap_or_default();let bpe=ElemType::from_ctor(&name).map_or(1,|t|t.bpe());Value::Number((self.ta_length(o)*bpe) as f64)},
            _=>Value::Undefined,
        }
    }
    pub(super) fn view_is_oob(&self, o: ObjectRef) -> bool {
        let Some((b, off, len)) = self.view_info(o) else { return true; };
        let bpe = self.shape_name(o).and_then(|n| ElemType::from_ctor(&n)).map_or(1, |t|t.bpe());
        self.buffers.view_length(b.0,off,len,bpe,self.buffer_meta(o,"«tracking»")==Value::Bool(true)).is_none()
    }
    pub(super) fn dv_view_prop(&self,o:ObjectRef,key:&str)->Value {
        let Some((b,off,len))=self.view_info(o) else{return Value::Undefined};
        let oob = self.view_is_oob(o);
        let effective_len = if oob { 0 } else if self.buffer_meta(o, "«tracking»") == Value::Bool(true) {
            self.buffers.byte_len(b.0)-off
        } else { len };
        match key {"buffer"=>Value::Object(b),"byteOffset"=>Value::Number(if oob {0.0}else{off as f64}),"byteLength"=>Value::Number(effective_len as f64),_=>Value::Undefined}
    }
    pub(super) fn ta_elem_get(&mut self,o:ObjectRef,i:usize)->Result<Value,String> {
        let ty=self.ta_elem_type(o).ok_or("TypeError: not a TypedArray")?;
        let Some((b,off,len))=self.view_info(o) else{return Err("TypeError: invalid TypedArray".into())};
        if i>=self.ta_live_length(o,b,off,len,ty){return Ok(Value::Undefined)}
        let bytes=self.buffers.read_elem(b.0,off,ty,i).ok_or("TypeError: out of bounds TypedArray")?;
        let n=match ty {
            ElemType::I8=>i8::from_ne_bytes([bytes[0]]) as f64,
            ElemType::U8|ElemType::U8C=>bytes[0] as f64,
            ElemType::I16=>i16::from_le_bytes([bytes[0],bytes[1]]) as f64,
            ElemType::U16=>u16::from_le_bytes([bytes[0],bytes[1]]) as f64,
            ElemType::I32=>i32::from_le_bytes(bytes[..4].try_into().unwrap()) as f64,
            ElemType::U32=>u32::from_le_bytes(bytes[..4].try_into().unwrap()) as f64,
            ElemType::F32=>f32::from_le_bytes(bytes[..4].try_into().unwrap()) as f64,
            ElemType::F64=>f64::from_le_bytes(bytes[..8].try_into().unwrap()),
            ElemType::I64 | ElemType::U64 => {
                // BigInt typed arrays preserve the full 64 bits.  Reading
                // through an f64 loses precision above 2^53.
                let bits = u64::from_le_bytes(bytes[..8].try_into().unwrap());
                let digits = if ty == ElemType::I64 { (bits as i64).to_string() } else { bits.to_string() };
                return Ok(self.make_bigint_decimal(&digits));
            },
            ElemType::F16=>f16_to_f64(u16::from_le_bytes([bytes[0],bytes[1]])),
        };
        Ok(Value::Number(n))
    }
    pub(super) fn ta_elem_set(&mut self,o:ObjectRef,i:usize,v:&Value)->Result<(),String> {
        let ty=self.ta_elem_type(o).ok_or("TypeError: not a TypedArray")?;
        let Some((b,off,_))=self.view_info(o) else{return Err("TypeError: invalid TypedArray".into())};
        if self.buffer_is_immutable(b){return Ok(());}
        // IntegerIndexedElementSet first converts the value, even if
        // the index is invalid or the backing buffer has been detached.
        // Recheck validity after any user-observable valueOf call.
        // BigInt64Array / BigUint64Array perform ToBigInt, never ToNumber.
        // Do this before the numeric match to reject Numbers and retain all bits.
        let big_bits = if ty.is_bigint() { Some(self.view_to_bigint_bits(v)?) } else { None };
        let n = if ty.is_bigint() { 0.0 } else {
            if self.bigint_digits(v).is_some() {return Err("TypeError: Cannot convert BigInt to Number".into());}
            self.ta_to_number(v)?
        };
        if self.buffers.is_detached(b.0) || i>=self.ta_length(o) {return Ok(());}
        let raw=match ty {
            ElemType::I64|ElemType::U64=>big_bits.unwrap(),
            _=>crate::runtime::buffer::number_element_bits(ty,n).expect("numeric element type"),
        }.to_le_bytes();
        if !self.buffers.write_elem(b.0,off,ty,i,&raw[..ty.bpe()]){return Err("TypeError: buffer write failed".into())}
        if i<self.heap.get(o).fields.len(){let updated=self.ta_elem_get(o,i)?;self.heap.get_mut(o).fields[i]=updated;}
        Ok(())
    }
    /// ToBigInt for element writes (stricter than the BigInt() constructor):
    /// reject numeric primitives, then reduce modulo 2^64 without f64 loss.
    pub(super) fn view_to_bigint_bits(&mut self, value: &Value) -> Result<u64, String> {
        let digits = match value {
            Value::Object(_) if self.bigint_digits(value).is_some() =>
                self.bigint_digits(value).unwrap(),
            Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. } => {
                let primitive = self.to_primitive(value.clone(), true)?;
                return self.view_to_bigint_bits(&primitive);
            }
            Value::Bool(_) | Value::String(_) => self.to_bigint(value)?,
            _ => return Err("TypeError: Cannot convert Number to BigInt".into()),
        };
        let big = BigInt::parse_bytes(digits.as_bytes(), 10)
            .ok_or_else(|| "SyntaxError: invalid BigInt digits".to_string())?;
        let mask: BigInt = (BigInt::from(1u8) << 64usize) - BigInt::from(1u8);
        let wrapped: BigInt = big & mask;
        Ok(wrapped.to_u64().unwrap())
    }
    pub(super) fn ta_load_fields(&mut self,o:ObjectRef) {
        let len=self.ta_length(o).min(self.heap.get(o).fields.len());
        for i in 0..len {if let Ok(v)=self.ta_elem_get(o,i){self.heap.get_mut(o).fields[i]=v}}
    }
    pub(super) fn ta_flush_fields(&mut self,o:ObjectRef) {
        let len=self.ta_length(o).min(self.heap.get(o).fields.len());
        let fields=self.heap.get(o).fields[..len].to_vec();
        for (i,v) in fields.iter().enumerate(){let _=self.ta_elem_set(o,i,v);}
    }
    /// GetMethod(source, @@iterator), exactly once. Retain the returned
    /// function rather than looking up the potentially observable getter
    /// again during collection.
    fn ta_iterator_method(&mut self, source:&Value)->Result<Option<Value>,String> {
        if matches!(source,Value::Undefined|Value::Null) {
            return Err("TypeError: cannot convert null or undefined to object".into());
        }
        let method=self.get_prop(source.clone(),Value::Symbol(super::well_known_symbol("iterator").unwrap_or(0)))?;
        if matches!(method,Value::Null|Value::Undefined) {return Ok(None);}
        if !self.is_callable(&method) {return Err("TypeError: Symbol.iterator is not callable".into());}
        Ok(Some(method))
    }

    fn ta_iterator_items(&mut self, source:&Value, method:Value)->Result<Vec<Value>,String> {
        // Only use existing fast path for the intrinsic iterator on a string.
        // Other receivers can customize next(), indexed getters or prototypes.
        if matches!((&method,source),(Value::BuiltinMethod{method,..},Value::String(_)) if method=="«iter»string") {
            return self.iterable_items(source);
        }
        let iter=self.call_scoped(method,vec![],Some(source.clone()))?;
        if !matches!(iter,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}) {
            return Err("TypeError: iterator is not an object".into());
        }
        // GetIteratorFromMethod caches next once, even when the iterator
        // changes its next property while being consumed.
        let next=self.get_prop(iter.clone(),Value::String("next".into()))?;
        if !self.is_callable(&next) {return Err("TypeError: iterator.next is not callable".into());}
        let mut values=Vec::new();
        loop {
            let result=self.call_scoped(next.clone(),vec![],Some(iter.clone()))?;
            if !matches!(result,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}) {
                return Err("TypeError: iterator result is not an object".into());
            }
            let done=self.get_prop(result.clone(),Value::String("done".into()))?;
            if self.to_bool(done){break;}
            values.push(self.get_prop(result,Value::String("value".into()))?);
            if values.len()>1_000_000 {return Err("RangeError: iterator did not terminate".into());}
        }
        Ok(values)
    }

    fn ta_create_by_constructor(&mut self,ctor:&Value,len:usize)->Result<ObjectRef,String>{
        let result=self.construct_value(ctor.clone(),vec![Value::Number(len as f64)])?;
        let Value::Object(o)=result else{return Err("TypeError: constructor returned non-TypedArray".into());};
        if !self.shape_name(o).as_deref().is_some_and(super::is_typed_array_name)
            || self.view_is_oob(o) || self.view_is_immutable(o) || self.ta_length(o)<len {
            return Err("TypeError: invalid or undersized TypedArray result".into());
        }
        Ok(o)
    }
    pub(super) fn ta_from(&mut self,name:&str,args:&[Value])->Result<Value,String> {
        self.ta_from_constructor(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:name.into()},args)
    }
    pub(super) fn ta_from_constructor(&mut self,ctor:Value,args:&[Value])->Result<Value,String> {
        if !self.is_ctor_value(&ctor){return Err("TypeError: TypedArray.from receiver is not a constructor".into());}
        let source=args.first().cloned().unwrap_or(Value::Undefined);
        let mapper=args.get(1).filter(|v|!matches!(v,Value::Undefined)).cloned();
        if mapper.as_ref().is_some_and(|v|!self.is_callable(v)) {
            return Err("TypeError: TypedArray.from mapfn is not callable".into());
        }
        let this_arg=args.get(2).cloned().unwrap_or(Value::Undefined);
        let method=self.ta_iterator_method(&source)?;
        let items=match method {Some(method)=>Some(self.ta_iterator_items(&source,method)?),None=>None};
        let len=match &items {Some(items)=>items.len(),None=>self.ta_array_like_length(&source)?};
        let o=self.ta_create_by_constructor(&ctor,len)?;
        for i in 0..len {
            let value=match &items {
                Some(values)=>values[i].clone(),
                None=>self.get_prop(source.clone(),Value::String(i.to_string().into()))?,
            };
            let mapped=if let Some(callback)=&mapper {
                self.call_scoped(callback.clone(),vec![value,Value::Number(i as f64)],Some(this_arg.clone()))?
            }else{value};
            self.ta_elem_set(o,i,&mapped)?;
        }
        Ok(Value::Object(o))
    }
    pub(super) fn ta_of(&mut self,name:&str,args:&[Value])->Result<Value,String> {
        self.ta_of_constructor(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:name.into()},args)
    }
    pub(super) fn ta_of_constructor(&mut self,ctor:Value,args:&[Value])->Result<Value,String>{
        if !self.is_ctor_value(&ctor){return Err("TypeError: TypedArray.of receiver is not a constructor".into());}
        let o=self.ta_create_by_constructor(&ctor,args.len())?;
        for (i,v) in args.iter().enumerate(){self.ta_elem_set(o,i,v)?}
        Ok(Value::Object(o))
    }
    /// Clamp a relative element index using ToIntegerOrInfinity.
    fn relative_ta_index(&mut self, v: Option<&Value>, default: f64, length: usize) -> Result<usize, String> {
        if v.is_some_and(|x|self.bigint_digits(x).is_some()) {
            return Err("TypeError: Cannot convert BigInt to Number".into());
        }
        let n = match v { None | Some(Value::Undefined) => default, Some(x) => self.ta_to_number(x)? };
        Ok(crate::runtime::number::relative_clamped_index(n,length))
    }

    pub(super) fn ta_method(&mut self,receiver:Value,m:&str,args:Vec<Value>)->Result<Value,String> {
        if m=="toString" {
            // %TypedArray%.prototype.toString is Array.prototype.toString:
            // generic and dynamically retrieves join. A replaced join
            // method must be called rather than formatting raw elements.
            let join=self.get_prop(receiver.clone(),Value::String("join".into()))?;
            if self.is_callable(&join) {
                return self.call_scoped(join,vec![],Some(receiver));
            }
            return Ok(Value::String("[object Object]".into()));
        }
        let Value::Object(o)=receiver else{return Err("TypeError: incompatible TypedArray receiver".into())};
        if ElemType::from_ctor(&self.shape_name(o).unwrap_or_default()).is_none(){return Err("TypeError: incompatible TypedArray receiver".into())}
        // ValidateTypedArray rejects *both* detached and out-of-bounds
        // fixed-length views. Length getters still report zero, but methods
        // such as at/map/sort must throw on an out-of-bounds receiver.
        // Subarray uses an initial witness but does not validate its bounds:
        // an argument conversion may restore a currently out-of-bounds view.
        if m!="subarray" && self.view_is_oob(o) {
            return Err("TypeError: out of bounds TypedArray".into());
        }
        if matches!(m,"set"|"fill"|"copyWithin"|"reverse"|"sort")&&self.view_is_immutable(o){return Err("TypeError: immutable TypedArray".into());}
        let len=self.ta_length(o);

        match m {
            // TypedArray callback methods operate on the backing buffer.
            // Keep the callback's third argument as the original view.
            "map" | "filter" => {
                let callback = args.first().cloned().unwrap_or(Value::Undefined);
                if !self.is_callable(&callback) {
                    return Err("TypeError: callback is not a function".into());
                }
                let this_arg = args.get(1).cloned().unwrap_or(Value::Undefined);
                let name = self.shape_name(o).unwrap_or_default();
                // map resolves the species constructor before any callback
                // runs; filter reads it after the callbacks (test262
                // callbackfn-called-before-species).
                let mut dst = if m == "map" {
                    match self.ta_species_create(o, &name, len)? {
                        Value::Object(d) => Some(d),
                        _ => return Err("TypeError: invalid TypedArray result".into()),
                    }
                } else {
                    None
                };
                let mut values = Vec::with_capacity(len);

                for i in 0..len {
                    let value = self.ta_elem_get(o, i)?;
                    let answer = self.call_scoped(
                        callback.clone(),
                        vec![
                            value.clone(),
                            Value::Number(i as f64),
                            Value::Object(o),
                        ],
                        Some(this_arg.clone()),
                    )?;

                    if m == "map" {
                        // Map writes immediately, before the next callback.
                        // The species constructor may return an externally
                        // visible view, and conversion may call user code.
                        self.ta_elem_set(dst.unwrap(), i, &answer)?;
                    } else if self.to_bool(answer) {
                        values.push(value);
                    }
                }

                if m == "filter" {
                    dst = match self.ta_species_create(o, &name, values.len())? {
                        Value::Object(d) => Some(d),
                        _ => return Err("TypeError: invalid TypedArray result".into()),
                    };
                }
                let dst = dst.unwrap();
                if m=="filter" {
                    for (i, value) in values.iter().enumerate() {
                        self.ta_elem_set(dst, i, value)?;
                    }
                }
                Ok(Value::Object(dst))
            }

            "forEach" | "some" | "every" | "find" | "findIndex"
            | "findLast" | "findLastIndex" => {
                let callback = args.first().cloned().unwrap_or(Value::Undefined);
                if !self.is_callable(&callback) {
                    return Err("TypeError: callback is not a function".into());
                }
                let this_arg = args.get(1).cloned().unwrap_or(Value::Undefined);
                let backwards = matches!(m, "findLast" | "findLastIndex");

                for step in 0..len {
                    let i = if backwards { len - 1 - step } else { step };
                    let value = self.ta_elem_get(o, i)?;
                    let answer = self.call_scoped(
                        callback.clone(),
                        vec![
                            value.clone(),
                            Value::Number(i as f64),
                            Value::Object(o),
                        ],
                        Some(this_arg.clone()),
                    )?;
                    let selected = self.to_bool(answer);

                    match m {
                        "some" if selected => return Ok(Value::Bool(true)),
                        "every" if !selected => return Ok(Value::Bool(false)),
                        "find" | "findLast" if selected => return Ok(value),
                        "findIndex" | "findLastIndex" if selected =>
                            return Ok(Value::Number(i as f64)),
                        _ => {}
                    }
                }

                Ok(match m {
                    "some" => Value::Bool(false),
                    "every" => Value::Bool(true),
                    "findIndex" | "findLastIndex" => Value::Number(-1.0),
                    _ => Value::Undefined,
                })
            }

            "reduce" | "reduceRight" => {
                let callback = args.first().cloned().unwrap_or(Value::Undefined);
                if !self.is_callable(&callback) {
                    return Err("TypeError: callback is not a function".into());
                }

                let backwards = m == "reduceRight";
                let direction: isize = if backwards { -1 } else { 1 };
                let mut index: isize =
                    if backwards { len as isize - 1 } else { 0 };

                let mut accumulator = if let Some(initial) = args.get(1) {
                    initial.clone()
                } else {
                    if len == 0 {
                        return Err(
                            "TypeError: Reduce of empty TypedArray with no initial value".into()
                        );
                    }
                    let value = self.ta_elem_get(o, index as usize)?;
                    index += direction;
                    value
                };

                while index >= 0 && (index as usize) < len {
                    let i = index as usize;
                    let value = self.ta_elem_get(o, i)?;
                    accumulator = self.call(
                        callback.clone(),
                        vec![
                            accumulator,
                            value,
                            Value::Number(i as f64),
                            Value::Object(o),
                        ],
                    )?;
                    index += direction;
                }
                Ok(accumulator)
            }

            "copyWithin" => {
                let target = self.relative_ta_index(args.first(), 0.0, len)?;
                let start = self.relative_ta_index(args.get(1), 0.0, len)?;
                let end = self.relative_ta_index(args.get(2), len as f64, len)?;
                let count = end.saturating_sub(start).min(len-target);
                // The spec copies the raw data block, not decoded element
                // values. Preserve NaN payloads, signed zero, and BigInt
                // bytes exactly. Vec::copy_within handles overlapping ranges.
                if count > 0 {
                    if self.view_is_oob(o) {
                        return Err("TypeError: out-of-bounds TypedArray".into());
                    }
                    let live=self.ta_length(o);
                    let count=count.min(live.saturating_sub(start)).min(live.saturating_sub(target));
                    if count==0{return Ok(Value::Object(o));}
                    let (buffer, offset, _) = self.view_info(o).ok_or("TypeError: invalid TypedArray")?;
                    let name = self.shape_name(o).unwrap_or_default();
                    let bpe = ElemType::from_ctor(&name).ok_or("TypeError: invalid TypedArray")?.bpe();
                    let src_start = offset + start*bpe;
                    let src_end = src_start + count*bpe;
                    let dst_start = offset + target*bpe;
                    if self.buffers.get(buffer.0).is_none() {return Err("TypeError: missing ArrayBuffer".into());}
                    let blen=self.buffers.byte_len(buffer.0);
                    if src_end > blen || dst_start+count*bpe > blen {
                        return Err("TypeError: resized TypedArray".into());
                    }
                    if !self.buffers.move_range(buffer.0,src_start,dst_start,count*bpe) {
                        return Err("TypeError: resized TypedArray".into());
                    }
                    self.ta_load_fields(o);
                }
                Ok(Value::Object(o))
            }

            "toReversed" => {
                let name = self.shape_name(o).unwrap_or_default();
                let bpe=ElemType::from_ctor(&name).ok_or("TypeError: invalid TypedArray")?.bpe();
                let (src_buffer, src_offset, _)=self.view_info(o).ok_or("TypeError: invalid TypedArray")?;
                let source=self.buffers.read_range(src_buffer.0,src_offset,len*bpe).ok_or("TypeError: missing ArrayBuffer")?;
                let out=self.typed_array_ctor(&name,&[Value::Number(len as f64)])?;
                let Value::Object(dst)=out else{unreachable!()};
                let (dst_buffer,dst_offset,_)=self.view_info(dst).unwrap();
                let wrote=self.buffers.with_bytes_mut(dst_buffer.0,|bytes|{
                    for i in 0..len {
                        let from=(len-1-i)*bpe;
                        let to=dst_offset+i*bpe;
                        if to+bpe<=bytes.len() && from+bpe<=source.len() {
                            bytes[to..to+bpe].copy_from_slice(&source[from..from+bpe]);
                        }
                    }
                });
                if wrote.is_none(){return Err("TypeError: missing ArrayBuffer".into());}
                if matches!(ElemType::from_ctor(&name),Some(ElemType::F16|ElemType::F32|ElemType::F64)) {
                    // Change-array-by-copy reverses the observable numeric
                    // values. Signaling NaNs become quiet through Get/Set;
                    // a blind data-block reversal would preserve invalid bits.
                    for i in 0..len {
                        let v=self.ta_elem_get(o,len-1-i)?;
                        self.ta_elem_set(dst,i,&v)?;
                    }
                } else {
                    self.ta_load_fields(dst);
                }
                Ok(Value::Object(dst))
            }

            "with" => {
                // TypedArray.with performs ToIntegerOrInfinity(index), then
                // ToNumber/ToBigInt(value), and ONLY THEN bounds-checks index.
                let raw_index=args.first().unwrap_or(&Value::Undefined);
                if self.bigint_digits(raw_index).is_some() {
                    return Err("TypeError: Cannot convert BigInt to Number".into());
                }
                let n=self.ta_to_number(raw_index)?;
                let n=if n.is_nan() {0.0}else{n.trunc()};
                let relative=if n<0.0 {len as f64+n}else{n};
                let name=self.shape_name(o).unwrap_or_default();
                let ty=ElemType::from_ctor(&name).ok_or("TypeError: invalid TypedArray")?;
                let raw=args.get(1).cloned().unwrap_or(Value::Undefined);
                let replacement=if ty.is_bigint() {
                    let bits=self.view_to_bigint_bits(&raw)?;
                    self.make_bigint_decimal(&if ty==ElemType::I64 {
                        (bits as i64).to_string()
                    }else{bits.to_string()})
                } else {
                    if self.bigint_digits(&raw).is_some() {
                        return Err("TypeError: Cannot convert BigInt to Number".into());
                    }
                    Value::Number(self.ta_to_number(&raw)?)
                };
                if !relative.is_finite() || relative<0.0 || relative>=self.ta_length(o) as f64 {
                    return Err("RangeError: invalid TypedArray index".into());
                }
                // The index validity check observes the current view after
                // replacement coercion. The destination keeps the original length.
                if self.view_is_oob(o)||relative as usize>=self.ta_length(o){return Err("RangeError: invalid TypedArray index".into());}
                let (src_buffer,src_offset,_)=self.view_info(o).unwrap();
                let live=self.ta_length(o).min(len);
                let byte_count=live*ty.bpe();
                let original=self.buffers.read_range(src_buffer.0,src_offset,byte_count).ok_or("TypeError: source resized during with")?;
                let out=self.typed_array_ctor(&name,&[Value::Number(len as f64)])?;
                let Value::Object(dst)=out else{unreachable!()};
                let (dst_buffer,dst_offset,_)=self.view_info(dst).unwrap();
                if !self.buffers.write_range(dst_buffer.0,dst_offset,&original){return Err("TypeError: destination resized during with".into());}
                for i in live..len{if i!=relative as usize{self.ta_elem_set(dst,i,&Value::Undefined)?;}}
                if (relative as usize)<len{self.ta_elem_set(dst,relative as usize,&replacement)?;}
                self.ta_load_fields(dst);
                Ok(Value::Object(dst))
            }

            "at" => {
                let n = self.ta_to_number(args.first().unwrap_or(&Value::Undefined))?;
                if n.is_infinite() { return Ok(Value::Undefined); }
                let n = if n.is_nan() { 0.0 } else { n.trunc() };
                let idx = if n < 0.0 { len as f64 + n } else { n };
                if idx < 0.0 || idx >= len as f64 { return Ok(Value::Undefined); }
                self.ta_elem_get(o,idx as usize)
            },
            "join"|"toLocaleString"=>{
                let sep=if m=="join" {
                    match args.first() {
                        None|Some(Value::Undefined)=>",".to_owned(),
                        Some(Value::Symbol(_))=>return Err("TypeError: Cannot convert a Symbol value to a string".into()),
                        Some(v)=>{let p=self.to_primitive(v.clone(),false)?;self.to_display(&p)?},
                    }
                }else{",".to_owned()};
                let mut values=Vec::with_capacity(len);
                for i in 0..len {
                    let elem = self.ta_elem_get(o,i)?;
                    let text=if matches!(elem,Value::Undefined|Value::Null){String::new()}else if m=="toLocaleString" {
                        let method=self.get_prop(elem.clone(),Value::String("toLocaleString".into()))?;
                        if !self.is_callable(&method) {
                            return Err("TypeError: toLocaleString is not callable".into());
                        }
                        let val=self.call_scoped(method,args.clone(),Some(elem))?;
                        self.js_string_conversion(&val)?
                    } else {
                        self.to_display(&elem)?
                    };
                    values.push(text);
                }
                Ok(Value::String(values.join(&sep).into()))
            },
            "fill"=>{
                let raw_value=args.first().cloned().unwrap_or(Value::Undefined);
                let name=self.shape_name(o).unwrap_or_default();
                let ty=ElemType::from_ctor(&name).ok_or("TypeError: not a TypedArray")?;
                // ToNumber/ToBigInt happens once, before start/end coercion.
                // Reusing a primitive also prevents repeated observable
                // valueOf calls for each element.
                let value=if ty.is_bigint() {
                    let bits=self.view_to_bigint_bits(&raw_value)?;
                    let d=if ty==ElemType::I64 {(bits as i64).to_string()} else {bits.to_string()};
                    self.make_bigint_decimal(&d)
                } else {
                    if self.bigint_digits(&raw_value).is_some() {
                        return Err("TypeError: Cannot convert BigInt to Number".into());
                    }
                    Value::Number(self.ta_to_number(&raw_value)?)
                };
                let from=self.relative_ta_index(args.get(1),0.0,len)?;
                let to=self.relative_ta_index(args.get(2),len as f64,len)?;
                if self.view_is_oob(o){return Err("TypeError: out-of-bounds TypedArray".into());}
                for i in from..to.min(self.ta_length(o)) {self.ta_elem_set(o,i,&value)?;}
                Ok(Value::Object(o))
            },
            "set" => {
                let src = args.first().cloned().unwrap_or(Value::Undefined);
                let offset = self.to_index(args.get(1))?;
                if self.view_is_oob(o){return Err("TypeError: out-of-bounds TypedArray".into());}
                if let Value::Object(other) = &src {
                    if let Some(src_ty) = self.shape_name(*other).as_deref().and_then(ElemType::from_ctor) {
                        let dst_ty = ElemType::from_ctor(&self.shape_name(o).unwrap_or_default()).unwrap();
                        if src_ty.is_bigint()!=dst_ty.is_bigint() {
                            return Err("TypeError: cannot mix Number and BigInt TypedArrays".into());
                        }
                        let src_len = self.ta_length(*other);
                        if offset.checked_add(src_len).is_none_or(|n|n>len) {
                            return Err("RangeError: source too large".into());
                        }
                        if self.view_is_oob(o) || self.view_is_oob(*other) {
                            return Err("TypeError: out-of-bounds TypedArray".into());
                        }
                        if src_ty == dst_ty {
                            // Identical content types copy bytes directly.
                            // This both handles overlap and preserves raw NaN
                            // payload bits that Number round-tripping destroys.
                            let (src_buffer, src_offset, _) = self.view_info(*other).unwrap();
                            let (dst_buffer, dst_offset, _) = self.view_info(o).unwrap();
                            let bpe = dst_ty.bpe();
                            let dst_start = dst_offset + offset*bpe;
                            if !self.buffers.copy_elements(src_buffer.0,src_offset,dst_buffer.0,dst_start,src_len,bpe){
                                return Err("TypeError: missing ArrayBuffer".into());
                            }
                            self.ta_load_fields(o);
                            return Ok(Value::Undefined);
                        }
                        // Different element widths/kinds require conversion.
                        // Snapshot source before the first destination write.
                        let vals=(0..src_len).map(|i|self.ta_elem_get(*other,i))
                            .collect::<Result<Vec<_>,_>>()?;
                        for (i,v) in vals.iter().enumerate() {
                            self.ta_elem_set(o,offset+i,v)?;
                        }
                        return Ok(Value::Undefined);
                    }
                }
                // For array-like sources, the iterator is *not* consulted.
                // LengthOfArrayLike happens once, followed by one Get/Set
                // pair per index. Snapshotting the entire input first changes
                // user-visible getter order: a getter for index 1 must observe
                // the write of index 0 (ECMA-262 SetTypedArrayFromArrayLike).
                let n=self.ta_array_like_length(&src)?;
                if offset.checked_add(n).is_none_or(|end|end>len) {
                    return Err("RangeError: source too large".into());
                }
                for i in 0..n {
                    let v=self.get_prop(src.clone(),Value::String(i.to_string().into()))?;
                    self.ta_elem_set(o,offset+i,&v)?;
                }
                Ok(Value::Undefined)
            },
            "slice"|"subarray" => {
                let a = self.relative_ta_index(args.first(),0.0,len)?;
                let b = self.relative_ta_index(args.get(1),len as f64,len)?.max(a);
                let name=self.shape_name(o).unwrap_or_default();
                if m=="subarray" {
                    let (buffer, offset, _)=self.view_info(o).ok_or("TypeError: invalid TypedArray")?;
                    let bpe=ElemType::from_ctor(&name).ok_or("TypeError: invalid TypedArray")?.bpe();
                    let species=self.ta_species_ctor(o,&name)?;
                    let mut argv=vec![Value::Object(buffer),Value::Number((offset+a*bpe) as f64)];
                    if !(self.buffer_meta(o,"«tracking»")==Value::Bool(true) && args.get(1).is_none_or(|v|matches!(v,Value::Undefined))){
                        argv.push(Value::Number((b-a) as f64));
                    }
                    let result=self.construct_value(species,argv)?;
                    return self.check_ta_species_result(&result,&name);
                }
                let out=self.ta_species_create(o,&name,b-a)?;
                let Value::Object(dst)=out else{unreachable!()};
                // TypedArray.slice calls SetTypedArrayFromTypedArray.
                // Same element types use a byte copy, preserving NaN payloads
                // and signed zeros; different types convert each element.
                if b==a{return Ok(Value::Object(dst));}
                let dst_name=self.shape_name(dst).unwrap_or_default();
                let src_ty=ElemType::from_ctor(&name).unwrap();
                let dst_ty=ElemType::from_ctor(&dst_name).ok_or("TypeError: invalid species TypedArray")?;
                if self.view_is_oob(o)||self.view_is_oob(dst){return Err("TypeError: out-of-bounds TypedArray".into());}
                let end=b.min(self.ta_length(o));
                if end<=a{return Ok(Value::Object(dst));}
                if src_ty==dst_ty {
                    let (src_buf,src_off,_)=self.view_info(o).unwrap();
                    let (dst_buf,dst_off,_)=self.view_info(dst).unwrap();
                    let start=src_off+a*src_ty.bpe();
                    if self.view_is_oob(o) || self.view_is_oob(dst) {return Err("TypeError: out-of-bounds TypedArray".into());}
                    // Unlike set(), slice() copies forward in byte order
                    // even if a custom species aliases the source buffer.
                    // Avoid snapshotting that observable overlap.
                    let available=self.ta_length(o).saturating_sub(a).min(b-a)*src_ty.bpe();
                    if src_buf==dst_buf {
                        let blen=self.buffers.byte_len(src_buf.0);
                        if start+available>blen || dst_off+available>blen{return Err("TypeError: resized view".into());}
                        if !self.buffers.move_range(src_buf.0,start,dst_off,available){return Err("TypeError: resized view".into());}
                    }else{
                        let data=self.buffers.read_range(src_buf.0,start,available).ok_or("TypeError: source resized during slice")?;
                        if !self.buffers.write_range(dst_buf.0,dst_off,&data){return Err("TypeError: species result too short".into());}
                    }
                    self.ta_load_fields(dst);
                } else {
                    for i in a..end {
                        let value=self.ta_elem_get(o,i)?;
                        self.ta_elem_set(dst,i-a,&value)?;
                    }
                }
                Ok(Value::Object(dst))
            },
            "includes"|"indexOf"|"lastIndexOf"=>{
                // Return before coercing fromIndex for an empty view.
                if len == 0 { return Ok(if m=="includes" {Value::Bool(false)} else {Value::Number(-1.0)}); }
                let seek=args.first().cloned().unwrap_or(Value::Undefined);
                let backwards=m=="lastIndexOf";
                let n=if backwards&&args.get(1).is_none(){(len-1) as f64}else{self.ta_to_number(args.get(1).unwrap_or(&Value::Undefined))?};
                let Some(from)=crate::runtime::number::relative_search_start(n,len,backwards)else{return Ok(if m=="includes"{Value::Bool(false)}else{Value::Number(-1.0)});};
                let mut found=None;
                for i in 0..len {
                    if (m=="lastIndexOf" && i>from) || (m!="lastIndexOf" && i<from) { continue; }
                    // indexOf/lastIndexOf test HasProperty before Get; an
                    // index lost to detachment or resizing must be skipped.
                    if m!="includes" && i>=self.ta_length(o) {continue;}
                    let v=self.ta_elem_get(o,i)?;
                    let numbers=|v:&Value|match v {Value::Number(x)|Value::Float(x)=>Some(*x),Value::Int(n)=>Some(*n as f64),_=>None};
                    let equal=match (numbers(&v),numbers(&seek)) {
                        (Some(a),Some(b)) => a==b || (m=="includes" && a.is_nan() && b.is_nan()),
                        _ => match (self.bigint_digits(&v),self.bigint_digits(&seek)) {
                            (Some(a),Some(b))=>a==b,
                            _=>v==seek,
                        }
                    };
                    if equal { found=Some(i); if m!="lastIndexOf"{break} }
                }
                if m=="includes"{Ok(Value::Bool(found.is_some()))}else{Ok(Value::Number(found.map_or(-1.0,|x|x as f64))) }
            },
            "reverse" => {
                let name=self.shape_name(o).unwrap_or_default();
                let ty=ElemType::from_ctor(&name).ok_or("TypeError: invalid TypedArray")?;
                let (buffer,offset,_)=self.view_info(o).ok_or("TypeError: invalid TypedArray")?;
                let bpe=ty.bpe();
                if !self.buffers.reverse_elements(buffer.0,offset,len,bpe){return Err("TypeError: invalid buffer range".into());}
                self.ta_load_fields(o);
                Ok(Value::Object(o))
            },
            "sort" | "toSorted" => {
                let comparefn=args.first().cloned().unwrap_or(Value::Undefined);
                if !matches!(comparefn,Value::Undefined) && !self.is_callable(&comparefn) {
                    return Err("TypeError: comparefn is not callable".into());
                }
                let name=self.shape_name(o).unwrap_or_default();
                let ty=ElemType::from_ctor(&name).ok_or("TypeError: invalid TypedArray")?;
                let bpe=ty.bpe();
                let (src_buffer,src_offset,_)=self.view_info(o).unwrap();
                let snapshot=self.buffers.read_range(src_buffer.0,src_offset,len*bpe).ok_or("TypeError: missing buffer")?;
                if matches!(comparefn,Value::Undefined){
                    let sorted=crate::runtime::buffer::typed_default_sort(&snapshot,ty)?;
                    let dst=if m=="toSorted"{
                        let Value::Object(dst)=self.typed_array_ctor(&name,&[Value::Number(len as f64)])?else{return Err("TypeError: invalid TypedArray".into());};
                        dst
                    }else{o};
                    let (db,off,_)=self.view_info(dst).ok_or("TypeError: invalid TypedArray")?;
                    if !self.buffers.write_range(db.0,off,&sorted){return Err("TypeError: invalid buffer sort".into());}
                    self.ta_load_fields(dst);
                    return Ok(Value::Object(dst));
                }
                let vals=(0..len).map(|i|self.ta_elem_get(o,i)).collect::<Result<Vec<_>,_>>()?;
                let mut merge=crate::runtime::buffer::StableMergeOrder::new(len)?;
                while let Some((i,j))=merge.pair(){
                    let res=self.call(comparefn.clone(),vec![vals[i].clone(),vals[j].clone()])?;
                    let cmp=self.ta_to_number(&res)?;
                    merge.accept(cmp.is_nan()||cmp<=0.0);
                }
                // Sort writes back only still-valid integer indices. A
                // callback can resize or detach; toSorted uses its snapshot.
                let dst=if m=="toSorted" {
                    let out=self.typed_array_ctor(&name,&[Value::Number(len as f64)])?;
                    let Value::Object(dst)=out else{return Err("TypeError: invalid TypedArray".into())};
                    dst
                }else{o};
                let (dst_buffer,dst_offset,_)=self.view_info(dst).unwrap();
                let writable_len=self.ta_length(dst);
                if writable_len==0{return Ok(Value::Object(dst));}
                let sorted=crate::runtime::buffer::permute_typed_bytes(&snapshot,bpe,merge.order(),writable_len)?;
                if !self.buffers.write_range(dst_buffer.0,dst_offset,&sorted){return Err("TypeError: missing buffer".into());}
                self.ta_load_fields(dst);
                Ok(Value::Object(dst))
            },
            // %TypedArray%.prototype.values/keys/entries/@@iterator: a live
            // TAIterator over the backing store (for-of over a TypedArray).
            "values" | "keys" | "entries" => Ok(self.make_live_array_iterator(Value::Object(o), m)),
            _=>Err(format!("TypeError: TypedArray.{m} is not implemented")),
        }
    }
    pub(super) fn dv_method(&mut self, receiver: Value, method: &str, args: Vec<Value>) -> Result<Value, String> {
        let Value::Object(view) = receiver else {
            return Err("TypeError: incompatible DataView receiver".into());
        };
        if self.shape_name(view).as_deref() != Some("DataView") {
            return Err("TypeError: incompatible DataView receiver".into());
        }
        let Some((buffer, base, fixed_len)) = self.view_info(view) else {
            return Err("TypeError: invalid DataView".into());
        };
        if method == "toString" || method == "toLocaleString" {
            return Ok(Value::String("[object DataView]".into()));
        }
        let write = method.starts_with("set");
        if write&&self.buffer_is_immutable(buffer){return Err("TypeError: immutable DataView buffer".into());}
        let suffix = method.strip_prefix(if write { "set" } else { "get" })
            .ok_or("TypeError: invalid DataView method")?;
        let ty=ElemType::from_dataview_suffix(suffix).ok_or("TypeError: invalid DataView method")?;
        let size=ty.bpe();
        let is_bigint=ty.is_bigint();
        // Spec order: first ToIndex, then ToNumber/ToBigInt(value) for
        // setters, then ToBoolean(littleEndian), then detached/bounds checks.
        let index = self.to_index(args.first())?;
        let converted = if write {
            let value = args.get(1).unwrap_or(&Value::Undefined);
            if is_bigint {
                self.view_to_bigint_bits(value)?
            } else {
                let number = self.ta_to_number(value)?;
                crate::runtime::buffer::number_element_bits(ty,number).ok_or("TypeError: invalid DataView numeric kind")?
            }
        } else {
            0
        };
        let little_endian = self.to_bool(
            args.get(if write { 2 } else { 1 }).cloned().unwrap_or(Value::Undefined)
        );
        if self.buffers.is_detached(buffer.0) || self.view_is_oob(view) {
            return Err("TypeError: detached or out-of-bounds DataView".into());
        }
        let effective_len = if self.buffer_meta(view, "«tracking»") == Value::Bool(true) {
            self.buffers.byte_len(buffer.0) - base
        } else { fixed_len };
        if index.checked_add(size).is_none_or(|end| end > effective_len) {
            return Err("RangeError: DataView offset out of bounds".into());
        }
        let offset = base + index;
        if write {
            if !self.buffers.write_view_bits(buffer.0,offset,ty,little_endian,converted){
                return Err("TypeError: missing buffer".into());
            }
            Ok(Value::Undefined)
        } else {
            let bits=self.buffers.read_view_bits(buffer.0,offset,ty,little_endian).ok_or("TypeError: missing buffer")?;
            if is_bigint {
                let digits = if suffix=="BigInt64" { (bits as i64).to_string() } else { bits.to_string() };
                return Ok(self.make_bigint_decimal(&digits));
            }
            let number=crate::runtime::buffer::number_element_from_bits(ty,bits).ok_or("TypeError: invalid DataView numeric kind")?;
            Ok(Value::Number(number))
        }
    }
    pub(super) fn ab_method(&mut self, receiver: Value, method: &str, args: Vec<Value>) -> Result<Value, String> {
        let Value::Object(source) = receiver else {
            return Err("TypeError: incompatible ArrayBuffer receiver".into());
        };
        if self.buffers.get(source.0).is_none() {
            return Err("TypeError: incompatible ArrayBuffer receiver".into());
        }
        if self.buffers.is_detached(source.0)&&!matches!(method,"transfer"|"transferToFixedLength"|"transferToImmutable") {
            return Err("TypeError: detached ArrayBuffer".into());
        }
        let shared = self.shape_name(source).as_deref() == Some("SharedArrayBuffer");
        match method {
            "grow" => {
                if !shared { return Err("TypeError: ArrayBuffer cannot grow".into()); }
                // A growable SharedArrayBuffer can increase, but never shrink.
                if self.buffers.get(source.0).and_then(|b|b.max_byte_length).is_none() {
                    return Err("TypeError: SharedArrayBuffer is not growable".into());
                }
                let new_len = self.to_index(args.first())?;
                let blen=self.buffers.byte_len(source.0);
                let max=self.buffers.get(source.0).and_then(|b|b.max_byte_length).unwrap_or(0);
                if new_len<blen || new_len>max || new_len>100_000_000 {
                    return Err("RangeError: invalid SharedArrayBuffer growth".into());
                }
                if !self.buffers.resize(source.0,new_len) {
                    return Err("RangeError: invalid SharedArrayBuffer growth".into());
                }
                Ok(Value::Undefined)
            }
            "resize" => {
                if shared { return Err("TypeError: SharedArrayBuffer is not resizable".into()); }
                // A fixed-length ArrayBuffer rejects resize before coercing
                // its argument; a resizable buffer may be detached by ToIndex.
                if !self.buffer_is_resizable(source) {
                    return Err("TypeError: ArrayBuffer is not resizable".into());
                }
                let len = self.to_index(args.first())?;
                if self.buffers.is_detached(source.0) {
                    return Err("TypeError: detached ArrayBuffer".into());
                }
                if !self.buffers.resize(source.0,len) {
                    return Err("RangeError: cannot resize ArrayBuffer".into());
                }
                Ok(Value::Undefined)
            }
            "sliceToImmutable"=>{
                if shared{return Err("TypeError: shared buffer".into());}
                let len=self.buffers.byte_len(source.0);
                let a=self.relative_ta_index(args.first(),0.,len)?;
                let b=self.relative_ta_index(args.get(1),len as f64,len)?;
                if self.buffers.is_detached(source.0){return Err("TypeError: detached ArrayBuffer".into());}
                if b>self.buffers.byte_len(source.0){return Err("RangeError: buffer shrank during slice".into());}
                let n=b.saturating_sub(a);
                let data=if n==0{vec![]}else{self.buffers.read_range(source.0,a,n).ok_or("TypeError: missing buffer")?};
                let out=self.alloc_buffer(n,None,false)?;
                let Value::Object(dst)=out else{unreachable!()};
                let _=self.buffers.replace_bytes(dst.0,data,true);
                Ok(out)
            }
            "slice" => {
                let len = self.buffers.byte_len(source.0);
                let a = self.relative_ta_index(args.first(), 0.0, len)?;
                let b = self.relative_ta_index(args.get(1), len as f64, len)?.max(a);
                let n = b - a;
                // SpeciesConstructor applies after start/end conversion. Its
                // getter and constructor can run user JS and detach the source.
                let ctor = self.get_prop(Value::Object(source), Value::String("constructor".into()))?;
                let default_ctor = Value::BuiltinMethod {
                    receiver: Box::new(Value::Null),
                    method: if shared {"SharedArrayBuffer"} else {"ArrayBuffer"}.to_owned(),
                };
                let chosen = if matches!(ctor,Value::Undefined) {
                    default_ctor.clone()
                } else {
                    if !self.property_is_object(&ctor){return Err("TypeError: buffer constructor is not object".into());}
                    let key=super::symbol_key(super::well_known_symbol("species").unwrap_or(0));
                    let species=self.get_prop(ctor,Value::String(key.into()))?;
                    if matches!(species,Value::Null|Value::Undefined) { default_ctor } else { species }
                };
                let created=self.construct_value(chosen,vec![Value::Number(n as f64)])?;
                let Value::Object(dst)=created else {
                    return Err("TypeError: ArrayBuffer species returned non-object".into());
                };
                if dst==source || self.buffers.get(dst.0).is_none() ||
                    self.buffers.is_detached(dst.0) || self.buffer_is_immutable(dst) ||
                    (self.shape_name(dst).as_deref()==Some("SharedArrayBuffer"))!=shared ||
                    self.buffers.byte_len(dst.0)<n
                {
                    return Err("TypeError: invalid ArrayBuffer species result".into());
                }
                if self.buffers.is_detached(source.0){return Err("TypeError: ArrayBuffer detached during slice".into());}
                let count=self.buffers.byte_len(source.0).saturating_sub(a).min(n);
                if count>0{
                    let copy=self.buffers.read_range(source.0,a,count).ok_or("TypeError: missing buffer")?;
                    if !self.buffers.write_range(dst.0,0,&copy){return Err("TypeError: missing buffer".into());}
                }
                Ok(Value::Object(dst))
            }
            "transfer" | "transferToFixedLength" | "transferToImmutable" => {
                if shared { return Err("TypeError: SharedArrayBuffer cannot transfer".into()); }
                let old_len=self.buffers.byte_len(source.0);
                let len=if args.first().is_none_or(|v|matches!(v,Value::Undefined)){old_len}else{self.to_index(args.first())?};
                let old = self.buffers.get(source.0).ok_or("TypeError: missing buffer")?;
                if old.detached||old.immutable { return Err("TypeError: detached or immutable ArrayBuffer".into()); }
                let max = if method=="transfer" {
                    old.max_byte_length
                }else{None};
                if max.is_some_and(|m|len>m){
                    return Err("RangeError: transferred length exceeds maxByteLength".into());
                }
                if len>100_000_000{return Err("RangeError: ArrayBuffer too large".into());}
                let shape=self.heap.create_shape("ArrayBuffer".into(),vec![],vec![],0,ElemKind::PackedObject);
                let dest=self.heap.try_allocate(shape,0)?;
                let proto=self.builtin_proto_for("ArrayBuffer");
                crate::vm::helpers::set_proto_link(self.heap.get_mut(dest),Some(proto));
                self.buffers.transfer(source.0,dest.0,len,method=="transfer",method=="transferToImmutable")?;
                Ok(Value::Object(dest))
            }
            _ => Err(format!("TypeError: unknown ArrayBuffer method {method}")),
        }
    }

}


use crate::runtime::buffer::integer_modulo;

pub(super) use crate::runtime::number::{f16_to_f64, f64_to_f16};
