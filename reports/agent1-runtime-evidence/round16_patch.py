from pathlib import Path
# This patch must only run after the round15 candidate has been frozen.
assert Path('reports/agent1-runtime-evidence/jx-round15').exists()
p=Path('src/runtime/object.rs');s=p.read_text()
assert 'PROXY_REVOKER' not in s
s+='''
// Internal capabilities are independent of the visible property shape.
const PROXY_REVOKER: u16 = 0x0004;
#[inline] pub fn is_proxy_revoker(o:&HeapObject)->bool{o.flags&PROXY_REVOKER!=0}
#[inline] pub fn mark_proxy_revoker(o:&mut HeapObject){o.flags|=PROXY_REVOKER;}
'''
p.write_text(s)
p=Path('src/vm/ops_classes.rs');s=p.read_text()
a=s.index('            "Proxy" => {',s.index('pub fn vm_construct_builtin'))
b=s.index('            "Number" => {',a)
s=s[:a]+'''            "Proxy" => self.vm_make_proxy(argv.first().cloned().unwrap_or(Value::Undefined),argv.get(1).cloned().unwrap_or(Value::Undefined)),
'''+s[b:]
a=s.index('    pub fn vm_construct_builtin(')
s=s[:a]+'''    /// Canonical allocation shared by Proxy and Proxy.revocable. Internal
    /// target and handler slots are never ordinary properties.
    pub(crate) fn vm_make_proxy(&mut self,target:Value,handler:Value)->Result<Value,String>{
        for v in [&target,&handler]{
            if !matches!(v,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})||
                crate::vm::helpers::bigint_digits(&self.heap,v).is_some(){
                return Err("TypeError: Proxy target and handler must be objects".into());
            }
        }
        let shape=self.heap.create_shape("Proxy".into(),vec!["«proxyTarget»".into(),"«proxyHandler»".into()],
            vec![crate::vm::helpers::dynamic_field_type();2],0,crate::ir::types::ElemKind::PackedObject);
        let obj=self.heap.try_allocate(shape,2)?;
        heap_get_mut(&mut self.heap,obj)?.fields=vec![target,handler];
        Ok(Value::Object(obj))
    }
    pub(crate) fn vm_make_revocable(&mut self,target:Value,handler:Value)->Result<Value,String>{
        let proxy=self.vm_make_proxy(target,handler)?;
        let revoke=self.vm_new_object()?;
        let Value::Object(r)=revoke else{unreachable!()};
        let proto=self.builtin_proto_for("Function");
        set_proto_link(heap_get_mut(&mut self.heap,r)?,Some(proto));
        self.shape_transition_add(r,"«proxyRevoke»",proxy.clone())?;
        self.shape_transition_add(r,"length",Value::Int(0))?;
        self.shape_transition_add(r,"name",Value::String(String::new()))?;
        self.property_attrs.insert((r.0,"length".into()),(false,false,true));
        self.property_attrs.insert((r.0,"name".into()),(false,false,true));
        crate::runtime::object::mark_proxy_revoker(heap_get_mut(&mut self.heap,r)?);
        let result=self.vm_new_object()?;
        let Value::Object(o)=result else{unreachable!()};
        self.shape_transition_add(o,"proxy",proxy)?;
        self.shape_transition_add(o,"revoke",Value::Object(r))?;
        Ok(Value::Object(o))
    }
    pub(crate) fn vm_call_revoker(&mut self,r:ObjectRef)->Result<Value,String>{
        let h=heap_get(&self.heap,r)?;
        let shape=self.heap.get_shape(h.shape_id).ok_or("missing revoker shape")?;
        let i=shape.field_names.iter().position(|n|n=="«proxyRevoke»").ok_or("missing revoker slot")?;
        let p=std::mem::replace(&mut heap_get_mut(&mut self.heap,r)?.fields[i],Value::Null);
        if let Value::Object(o)=p{
            let h=heap_get_mut(&mut self.heap,o)?;
            if h.fields.len()!=2{return Err("invalid proxy slots".into());}
            h.fields[0]=Value::Null;h.fields[1]=Value::Null;
        }
        Ok(Value::Undefined)
    }

'''+s[a:]
# Revoker is not constructible even if a user adds a property named prototype.
needle='''            is_class(heap, *o) || closure_has_prototype(heap, *o)'''
assert s.count(needle)==1
s=s.replace(needle,'''            !crate::vm::helpers::is_proxy_revoker(heap,*o) && (is_class(heap, *o) || closure_has_prototype(heap, *o))''',1)
p.write_text(s)
p=Path('src/vm/helpers.rs');s=p.read_text()
a=s.index('pub fn type_of(')
s=s[:a]+'''pub(crate) fn is_proxy_revoker(heap:&Heap,o:ObjectRef)->bool{
    heap_get(heap,o).ok().is_some_and(crate::runtime::object::is_proxy_revoker)
}

'''+s[a:]
a=s.index('pub fn type_of(');b=s.index('    .to_string()',a)
s=s[:a]+s[a:b].replace('is_closure(heap, *o) || is_class(heap, *o)','is_closure(heap, *o) || is_class(heap, *o) || is_proxy_revoker(heap,*o)',1)+s[b:]
p.write_text(s)
p=Path('src/vm/interpreter.rs');s=p.read_text()
a=s.index('    pub(crate) fn call_function_value(')
needle='''        match f {
            Value::BuiltinMethod { receiver, method } => {'''
b=s.index(needle,a)
s=s[:b]+s[b:].replace(needle,'''        match f {
            Value::Object(o) if crate::vm::helpers::is_proxy_revoker(&self.heap,o)=>{
                Ok(BuiltinOutcome::Direct(self.vm_call_revoker(o)?))
            }
            Value::BuiltinMethod { receiver, method } => {''',1)
# Explicitly reject construction before allocation or property access.
for op in ('New','NewSpread'):
 a=s.index('            Instr::'+op+' {')
 b=s.index('                if let Value::BuiltinMethod { method, .. } = &c {',a)
 s=s[:b]+'''                if matches!(&c,Value::Object(o) if crate::vm::helpers::is_proxy_revoker(&self.heap,*o)){
                    return Err("TypeError: proxy revoker is not a constructor".into());
                }
'''+s[b:]
p.write_text(s)
p=Path('src/vm/ops_objects.rs');s=p.read_text()
s=s.replace('''    "WeakMap" | "WeakSet" => 0,''','''    "WeakMap" | "WeakSet" => 0,
    "Proxy" | "Proxy.revocable" => 2,''',1)
a=s.index('                ("Symbol", PropKey::Name(n))')
s=s[:a]+'''                ("Proxy",PropKey::Name(n)) if n=="revocable"=>{
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Proxy.revocable".into()})
                }
'''+s[a:]
a=s.index('    pub fn vm_object_get_own_property_descriptor(')
b=s.index('                if matches!(k.as_str(),"name"|"length") {',a)
s=s[:b]+'''                if method=="Proxy"&&k=="revocable"{
                    let ds=self.heap.create_shape("PropertyDescriptor".into(),
                        vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],
                        vec![crate::vm::helpers::dynamic_field_type();4],0,crate::ir::types::ElemKind::PackedObject);
                    let r=self.heap.allocate(ds,4);
                    heap_get_mut(&mut self.heap,r)?.fields=vec![Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Proxy.revocable".into()},Value::Bool(true),Value::Bool(false),Value::Bool(true)];
                    return Ok(Value::Object(r));
                }
'''+s[b:]
s=s.replace('''&& method!="Object" {return None;}''','''&& method!="Object" && !matches!(method.as_str(),"Proxy"|"Proxy.revocable") {return None;}''',1)
p.write_text(s)
p=Path('src/vm/ops_async.rs');s=p.read_text()
a=s.index('            "Reflect.get"|"Reflect.set"|"Reflect.has"|"Reflect.deleteProperty"|')
s=s[:a]+'''            "Proxy.revocable"=>{
                Ok(BuiltinOutcome::Direct(self.vm_make_revocable(argv.first().cloned().unwrap_or(Value::Undefined),argv.get(1).cloned().unwrap_or(Value::Undefined))?))
            }
            "Proxy"=>Err("TypeError: Proxy constructor requires new".into()),
'''+s[a:]
s=s.replace('''                        method=="Reflect" ||
''','''                        matches!(method.as_str(),"Reflect"|"Proxy"|"Proxy.revocable") ||
''',1)
a=s.index('    fn reflect_callable(');b=s.index('    fn reflect_callback(',a)
s=s[:a]+s[a:b].replace('crate::vm::helpers::is_class(&self.heap,*o))','crate::vm::helpers::is_class(&self.heap,*o)||crate::vm::helpers::is_proxy_revoker(&self.heap,*o))',1)+s[b:]
a=s.index('            "Reflect.apply"|"Reflect.construct"=>{',s.index('    fn vm_reflect_call('))
b=s.index('                let construct=',a)
s=s[:a]+'''            "Reflect.apply"|"Reflect.construct"=>{
                let callable=self.reflect_callable(&target);
'''+s[b:]
p.write_text(s)
