from pathlib import Path
p=Path("src/vm/ops_async.rs");s=p.read_text()
borrowed='&Value' in Path("src/vm/ops_classes.rs").read_text().split("fn vm_get_until_proxy(",1)[1].split("->",1)[0]
key="&k" if borrowed else "k.clone()"
needle='''            if self.vm_is_proxy(&source){
                let args=vec![source.clone(),k];
                return self.reflect_suboperation(module,ReflectContinuation::DescriptorHas{target,key,source,field,desc,proxy_result},"Reflect.has",args);
            }
            if !self.vm_has_prop(source.clone(),k.clone())?{field+=1;continue;}
            let outcome=self.vm_get_prop_or_accessor(source.clone(),k)?;'''
assert s.count(needle)==1
s=s.replace(needle,'''            match self.vm_has_prop_until_proxy(source.clone(),'''+key+''')?{
                Ok(false)=>{field+=1;continue;}
                Ok(true)=>{},
                Err(_)=>{
                    let args=vec![source.clone(),k];
                    return self.reflect_suboperation(module,ReflectContinuation::DescriptorHas{target,key,source,field,desc,proxy_result},"Reflect.has",args);
                }
            }
            let outcome=match self.vm_get_until_proxy(source.clone(),'''+key+''',source.clone())?{
                Ok(outcome)=>outcome,
                Err(_)=>{
                    let args=vec![source.clone(),k];
                    return self.reflect_suboperation(module,ReflectContinuation::Descriptor{target,key,source,field,desc,proxy_result},"Reflect.get",args);
                }
            };''',1)
p.write_text(s)
p=Path("src/vm/ops_objects.rs");s=p.read_text()
needle='''            if !self.vm_has_prop(desc.clone(),kv.clone())? { continue; }
            let v=match self.vm_get_prop_or_accessor(desc.clone(),kv)? {
                PropOutcome::Value(v)=>v,
                PropOutcome::Getter(..)=>return Ok(None),
            };'''
assert s.count(needle)==1
key="&kv" if borrowed else "kv.clone()"
s=s.replace(needle,'''            match self.vm_has_prop_until_proxy(desc.clone(),'''+key+''')?{
                Ok(false)=>continue,
                Ok(true)=>{},
                Err(_)=>return Ok(None),
            }
            let v=match self.vm_get_until_proxy(desc.clone(),'''+key+''',desc.clone())?{
                Ok(PropOutcome::Value(v))=>v,
                Ok(PropOutcome::Getter(..))|Err(_)=>return Ok(None),
            };''',1)
p.write_text(s)
