from pathlib import Path
p=Path("src/vm/ops_async.rs");s=p.read_text()
def replace(a,b,n=1):
 global s
 assert s.count(a)==n,(a,s.count(a))
 s=s.replace(a,b)
replace('    ArgsLength(ReflectArgs),','''    ArrayLengthNumber { target:Value, desc:crate::runtime::object::PropertyDesc, first:Option<u32>, stage:u8, getter:bool },
    ArgsLength(ReflectArgs),''')
needle='            Self::ArgsLength(state)|Self::ArgsElement(state)=>state.visit_values(&mut f),'
replace(needle,'''            Self::ArrayLengthNumber{target,desc,..}=>{
                f(target);
                for v in [&desc.value,&desc.get,&desc.set].into_iter().flatten(){f(v);}
            }
'''+needle)
needle='            Self::ArgsLength(state)|Self::ArgsElement(state)=>state.visit_values_mut(&mut f),'
replace(needle,'''            Self::ArrayLengthNumber{target,desc,..}=>{
                f(target);
                for v in [&mut desc.value,&mut desc.get,&mut desc.set].into_iter().flatten(){f(v);}
            }
'''+needle)
needle='''        match self.vm_apply_normalized_descriptor(o,&name,&desc)?{'''
replace(needle,'''        if name=="length" && crate::vm::helpers::is_array(&self.heap,o) &&
            desc.value.as_ref().is_some_and(|v|self.reflect_object(v)){
            return self.array_length_number_lookup(module,Value::Object(o),desc,None,0);
        }
'''+needle)
needle='    fn proxy_descriptor_start(&mut self,'
idx=s.index(needle)
s=s[:idx]+'''    // ArraySetLength observes ToUint32 and ToNumber separately. Park
    // descriptor and receiver through both conversions; never replay getters.
    fn array_length_number_lookup(&mut self,module:&BytecodeModule,target:Value,desc:crate::runtime::object::PropertyDesc,first:Option<u32>,stage:u8)->Result<BuiltinOutcome,String>{
        use crate::vm::ops_classes::PropOutcome;
        if stage>2{return Err("TypeError: Cannot convert object to primitive value".into());}
        let obj=desc.value.clone().ok_or("missing array length value")?;
        let key=match stage{
            0=>Value::Symbol(crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap()),
            1=>Value::String("valueOf".into()),
            _=>Value::String("toString".into()),
        };
        match self.vm_get_until_proxy(obj.clone(),&key,obj.clone())?{
            Ok(PropOutcome::Value(v))=>self.array_length_number_method(module,target,desc,first,stage,v),
            Ok(PropOutcome::Getter(f,recv))=>self.reflect_callback(module,ReflectContinuation::ArrayLengthNumber{target,desc,first,stage,getter:true},f,recv,vec![]),
            Err(_)=>self.reflect_suboperation(module,ReflectContinuation::ArrayLengthNumber{target,desc,first,stage,getter:true},"Reflect.get",vec![obj,key]),
        }
    }
    fn array_length_number_method(&mut self,module:&BytecodeModule,target:Value,desc:crate::runtime::object::PropertyDesc,first:Option<u32>,stage:u8,f:Value)->Result<BuiltinOutcome,String>{
        if !self.reflect_callable(&f){
            if stage==0 && !matches!(f,Value::Null|Value::Undefined){return Err("TypeError: @@toPrimitive is not callable".into());}
            return self.array_length_number_lookup(module,target,desc,first,stage+1);
        }
        let recv=desc.value.clone().ok_or("missing array length value")?;
        let args=if stage==0{vec![Value::String("number".into())]}else{vec![]};
        self.reflect_callback(module,ReflectContinuation::ArrayLengthNumber{target,desc,first,stage,getter:false},f,recv,args)
    }
    fn array_length_number_result(&mut self,module:&BytecodeModule,target:Value,mut desc:crate::runtime::object::PropertyDesc,first:Option<u32>,stage:u8,v:Value)->Result<BuiltinOutcome,String>{
        if self.reflect_object(&v){
            if stage==0{return Err("TypeError: @@toPrimitive returned an object".into());}
            return self.array_length_number_lookup(module,target,desc,first,stage+1);
        }
        let n=crate::runtime::coercion::primitive_to_number(&v).ok_or("TypeError: cannot convert value to number")??;
        if let Some(len)=first{
            if n!=len as f64{return Err("RangeError: invalid array length".into());}
            desc.value=Some(crate::vm::helpers::int_or_float(len as i64));
            self.normalized_define_dispatch(module,target,Value::String("length".into()),desc)
        }else{
            let len=if n.is_finite(){n.trunc().rem_euclid(4294967296.0) as u32}else{0};
            self.array_length_number_lookup(module,target,desc,Some(len),0)
        }
    }
'''+s[idx:]
needle='            ReflectContinuation::ArgsLength(state)=>self.reflect_args_length(module,state,v),'
replace(needle,'''            ReflectContinuation::ArrayLengthNumber{target,desc,first,stage,getter:true}=>self.array_length_number_method(module,target,desc,first,stage,v),
            ReflectContinuation::ArrayLengthNumber{target,desc,first,stage,getter:false}=>self.array_length_number_result(module,target,desc,first,stage,v),
'''+needle)
p.write_text(s)
