from pathlib import Path
p=Path("src/vm/ops_async.rs");s=p.read_text()
a='    fn reflect_object(&self,v:&Value)->bool{'
assert s.count(a)==1
s=s.replace(a,'''    // Dispatch only observable array-length conversions through the existing
    // continuation; primitive and ordinary indexed stores stay on fast paths.
    pub(crate) fn vm_needs_array_length_conversion(&self,target:&Value,key:&Value,value:&Value)->bool{
        if !matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){return false;}
        let Value::Object(o)=target else{return false;};
        if !crate::vm::helpers::is_array(&self.heap,*o){return false;}
        matches!(crate::vm::helpers::prop_key(key),Ok(crate::vm::helpers::PropKey::Name(n)) if n=="length") && self.reflect_object(value)
    }
'''+a,1)
a='''                match self.vm_apply_normalized_descriptor(o,&name,&d)?{
                    Some(b)=>direct(Value::Bool(b)),
                    None=>Err("TypeError: Reflect.set exotic receiver requires dispatch".into()),
                }'''
assert s.count(a)==1
s=s.replace(a,'''                if name=="length" && crate::vm::helpers::is_array(&self.heap,o)
                    && d.value.as_ref().is_some_and(|v|self.reflect_object(v)){
                    return self.normalized_define_dispatch(module,Value::Object(o),Value::String(name),d);
                }
'''+a,1)
p.write_text(s)
p=Path("src/vm/interpreter.rs");s=p.read_text()
for op,obj,key in [('SetProp','o','k'),('SetElem','a','i')]:
 a=s.index(f'            Instr::{op} {{')
 b=s.index(f'                if self.vm_is_proxy(&{obj}){{',a)
 n=f'                if self.vm_is_proxy(&{obj}){{'
 assert s[b:b+len(n)]==n
 s=s[:b]+s[b:].replace(n,f'                if self.vm_is_proxy(&{obj}) || self.vm_needs_array_length_conversion(&{obj},&{key},&v){{',1)
p.write_text(s)
