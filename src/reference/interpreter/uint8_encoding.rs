//! Uint8Array text encodings. Decode complete chunks before checking
//! later input, so setFrom methods retain the valid prefix on syntax errors.
use super::{Interpreter,Value,ObjectRef};
use crate::ir::types::ElemKind;
use crate::runtime::uint8_encoding::{self as encoding,EncodingOp,EncodingOptions};
impl Interpreter{
    pub(super) fn uint8_proto(&mut self)->ObjectRef{
        if let Some(o)=self.builtin_protos.get("Uint8Array"){return *o;}
        let keys:Vec<String>=["toBase64","toHex","setFromBase64","setFromHex"].iter().map(|s|s.to_string()).collect();
        let vals:Vec<Value>=keys.iter().map(|m|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("Uint8Proto.{m}")}).collect();
        let shape=self.heap.create_shape("Uint8ArrayPrototype".into(),keys.clone(),vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,vals.len());self.heap.get_mut(o).fields=vals;
        for k in keys{self.property_attrs.insert((o.0,k),(true,false,true));}
        self.builtin_protos.insert("Uint8Array".into(),o);
        let p=self.object_prototype();crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(p));o
    }
    fn uint8_options(&mut self,v:Option<&Value>,encode:bool)->Result<EncodingOptions,String>{
        let Some(v)=v.filter(|v|!matches!(v,Value::Undefined))else{return Ok(EncodingOptions::default());};
        if !self.property_is_object(v){return Err("TypeError: encoding options must be object".into());}
        let a=self.get_prop(v.clone(),Value::String("alphabet".into()))?;
        let mut opts=EncodingOptions{url:encoding::alphabet(&a)?,..Default::default()};
        if encode{let omit=self.get_prop(v.clone(),Value::String("omitPadding".into()))?;opts.omit=self.to_bool(omit);}
        else{let m=self.get_prop(v.clone(),Value::String("lastChunkHandling".into()))?;opts.mode=encoding::last_chunk(&m)?;}
        Ok(opts)
    }
    pub(super) fn uint8_encoding(&mut self,receiver:Value,m:&str,args:&[Value])->Result<Value,String>{
        let op=EncodingOp::parse(m)?;
        let target=if op.is_static(){None}else{
            let Value::Object(o)=receiver else{return Err("TypeError: incompatible Uint8Array receiver".into());};
            if self.shape_name(o).as_deref()!=Some("Uint8Array")||self.view_info(o).is_none(){return Err("TypeError: incompatible Uint8Array receiver".into());}
            if !op.encode()&&self.view_is_immutable(o){return Err("TypeError: immutable Uint8Array".into());}
            Some(o)
        };
        let input=op.input(args.first())?;
        let opts=if op.base64(){self.uint8_options(args.get(if op.encode(){0}else{1}),op.encode())?}else{EncodingOptions::default()};
        if let Some(o)=target{
            if self.view_is_oob(o){return Err("TypeError: out-of-bounds Uint8Array".into());}
            let cap=self.ta_length(o);
            let(b,offset,_)=self.view_info(o).ok_or("TypeError: invalid Uint8Array")?;
            if op.encode(){
                let bytes=self.buffers.read_range(b.0,offset,cap).ok_or("TypeError: invalid Uint8Array")?;
                return Ok(Value::String(encoding::encode(op,&bytes,opts).into()));
            }
            let result=encoding::decode_into(&mut self.buffers,b.0,offset,cap,op,&input,opts);
            self.ta_load_fields(o);
            let(read,written)=result?;
            return Ok(self.make_object_value(vec![("read".into(),Value::Number(read as f64)),("written".into(),Value::Number(written as f64))]));
        }
        let bytes=encoding::decode_static(op,&input,100_000_000,opts)?;
        let out=self.typed_array_ctor("Uint8Array",&[Value::Number(bytes.len()as f64)])?;
        let Value::Object(o)=out else{return Err("invalid Uint8Array allocation".into());};
        let(b,offset,_)=self.view_info(o).ok_or("TypeError: invalid Uint8Array")?;
        if !self.buffers.write_range(b.0,offset,&bytes){return Err("TypeError: invalid Uint8Array".into());}
        self.ta_load_fields(o);Ok(out)
    }
}
