from pathlib import Path
p=Path("src/vm/ops_classes.rs");s=p.read_text()
a='''            other => {
                let v=self.vm_get_prop(other.clone(),key_value(&key))?;'''
assert s.count(a)==1
s=s.replace(a,'''            other => {
                // Native callable values inherit Function.prototype.constructor.
                // Resolve it on the actual prototype, including guest accessors.
                if matches!(other,Value::BuiltinMethod{method,..} if crate::vm::ops_objects::builtin_fn_name(method).is_some())
                    && matches!(&key,PropKey::Name(n) if n=="constructor"){
                    let proto=self.builtin_proto_for("Function");
                    return self.get_prop_or_accessor_object(proto,&key,other.clone());
                }
                let v=self.vm_get_prop(other.clone(),key_value(&key))?;''',1)
a='''            v=>Ok(PropOutcome::Value(self.vm_get_prop(v,key_value(&key))?)),'''
assert s.count(a)==1
s=s.replace(a,'''            v=>{
                if matches!(&v,Value::BuiltinMethod{method,..} if crate::vm::ops_objects::builtin_fn_name(method).is_some())
                    && matches!(&key,PropKey::Name(n) if n=="constructor"){
                    let proto=self.builtin_proto_for("Function");
                    return self.get_prop_or_accessor_object(proto,&key,receiver);
                }
                Ok(PropOutcome::Value(self.vm_get_prop(v,key_value(&key))?))
            },''',1)
p.write_text(s)
