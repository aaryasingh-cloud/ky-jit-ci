from pathlib import Path
assert Path("reports/agent1-runtime-evidence/jx-round17").exists(), "freeze R17 first"
p=Path("src/vm/ops_async.rs");s=p.read_text()
# Keep unsupported exotic targets on the existing path. All ordinary targets
# use the shared single-pass descriptor algorithm, including callable sources.
a=s.index('            "Object.defineProperty" => {')
b=s.index('                let key_v =',a)
old=s[a:b]
needle='''                if self.vm_is_proxy(&obj){'''
assert old.count(needle)==1
old=old.replace(needle,'''                if !self.reflect_object(&obj){return Err("TypeError: Object.defineProperty target must be object".into());}
                let shared=self.vm_is_proxy(&obj)||matches!(&obj,Value::Object(o) if
                    !self.builtin_protos.values().any(|p|p==o) &&
                    heap_get(&self.heap,*o).ok().and_then(|h|self.heap.get_shape(h.shape_id)).is_some_and(|sh|
                        sh.name=="Array"||sh.name=="Object"||sh.name=="StringObj"||sh.name=="PropertyDescriptor"||
                        sh.name.starts_with("shape+")||sh.name.starts_with("shape-")||
                        crate::vm::helpers::is_typed_array_name(&sh.name)));
                if shared{''',1)
s=s[:a]+old+s[b:]
# Use one resumable HasProperty/Get pair per descriptor field for proxy sources.
needle='''    Descriptor { target:Value, key:Value, source:Value, field:usize, desc:crate::runtime::object::PropertyDesc, proxy_result:Option<ProxyDescriptorState> },'''
assert s.count(needle)==1
s=s.replace(needle,needle.replace('Descriptor {','DescriptorHas {')+'\n'+needle,1)
s=s.replace('Self::Descriptor{target,key,source,desc,proxy_result,..}=>{','Self::Descriptor{target,key,source,desc,proxy_result,..}|Self::DescriptorHas{target,key,source,desc,proxy_result,..}=>{',2)
needle='''            let k=Value::String(names[field].into());
            if !self.vm_has_prop(source.clone(),k.clone())?{field+=1;continue;}'''
assert s.count(needle)==1
s=s.replace(needle,'''            let k=Value::String(names[field].into());
            if self.vm_is_proxy(&source){
                let args=vec![source.clone(),k];
                return self.reflect_suboperation(module,ReflectContinuation::DescriptorHas{target,key,source,field,desc,proxy_result},"Reflect.has",args);
            }
            if !self.vm_has_prop(source.clone(),k.clone())?{field+=1;continue;}''',1)
needle='''            ReflectContinuation::Descriptor{target,key,source,field,mut desc,proxy_result}=>{'''
assert s.count(needle)==1
s=s.replace(needle,'''            ReflectContinuation::DescriptorHas{target,key,source,field,desc,proxy_result}=>{
                if v==Value::Bool(false){return self.reflect_descriptor_next(module,target,key,source,field+1,desc,proxy_result);}
                let names=["enumerable","configurable","value","writable","get","set"];
                let args=vec![source.clone(),Value::String(names[field].into())];
                self.reflect_suboperation(module,ReflectContinuation::Descriptor{target,key,source,field,desc,proxy_result},"Reflect.get",args)
            }
'''+needle,1)
p.write_text(s)
# Object.getOwnPropertySymbols is a projection of [[OwnPropertyKeys]];
# unlike Object.keys it must not ask for descriptors.
p=Path("src/vm/ops_objects.rs");s=p.read_text()
s=s.replace('"Object.getOwnPropertyNames" | "Object.freeze"','"Object.getOwnPropertyNames" | "Object.getOwnPropertySymbols" | "Object.freeze"',1)
s=s.replace('"create" | "getOwnPropertyNames" | "assign"','"create" | "getOwnPropertyNames" | "getOwnPropertySymbols" | "assign"',1)
p.write_text(s)
p=Path("src/vm/ops_async.rs");s=p.read_text()
a=s.index('            "Object.getOwnPropertyNames" => {')
s=s[:a]+'''            "Object.getOwnPropertySymbols" => {
                let o=argv.first().cloned().unwrap_or(Value::Undefined);
                if matches!(o,Value::Null|Value::Undefined){return Err("TypeError: cannot convert null or undefined to object".into());}
                if !self.reflect_object(&o){return Ok(BuiltinOutcome::Direct(self.vm_array_from_values(vec![])?));}
                self.reflect_suboperation(module,ReflectContinuation::ProxySymbols,"Reflect.ownKeys",vec![o])
            }
'''+s[a:]
s=s.replace('    ProxyNames,','    ProxyNames,\n    ProxySymbols,',1)
assert s.count('Self::ProxyNames=>{},')==2
s=s.replace('Self::ProxyNames=>{},','Self::ProxyNames|Self::ProxySymbols=>{},')
a=s.index('            ReflectContinuation::ProxyNames=>{')
s=s[:a]+'''            ReflectContinuation::ProxySymbols=>{
                let keys=self.proxy_key_list(v)?.into_iter().filter(|v|matches!(v,Value::Symbol(_))).collect();
                Ok(BuiltinOutcome::Direct(self.vm_array_from_values(keys)?))
            }
'''+s[a:]
p.write_text(s)
# ToPrimitive's GetMethod must also dispatch proxy property traps.
p=Path("src/vm/ops_async.rs");s=p.read_text()
a=s.index('    fn reflect_key_lookup(')
b=s.index('        match self.vm_get_prop_or_accessor(obj.clone(),k)?{',a)
s=s[:b]+'''        if self.vm_is_proxy(&obj){
            return self.reflect_suboperation(module,ReflectContinuation::Key{method,args,stage,getter:true},"Reflect.get",vec![obj,k]);
        }
'''+s[b:]
a=s.index('    fn reflect_args_number_lookup(')
b=s.index('        match self.vm_get_prop_or_accessor(object.clone(),key)?{',a)
s=s[:b]+'''        if self.vm_is_proxy(&object){
            let args=vec![object.clone(),key];
            return self.reflect_suboperation(module,ReflectContinuation::ArgsNumber{state,object,stage,getter:true},"Reflect.get",args);
        }
'''+s[b:]
p.write_text(s)
