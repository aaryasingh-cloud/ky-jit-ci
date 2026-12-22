from pathlib import Path
def patch(path,pairs):
 p=Path(path);s=p.read_text()
 for a,b in pairs:
  assert s.count(a)==1,(path,a,s.count(a))
  s=s.replace(a,b,1)
 p.write_text(s)
patch("src/vm/interpreter.rs",[
 ('    pub temporal_builtin_deleted:', '    pub object_static_storage: Option<ObjectRef>,\n    pub temporal_builtin_deleted:'),
 ('            temporal_builtin_deleted: std::collections::HashSet::new(),','            object_static_storage: None,\n            temporal_builtin_deleted: std::collections::HashSet::new(),')])
patch("src/vm/helpers.rs",[
 ('    roots.extend(interp.builtin_protos.values().copied());','    roots.extend(interp.builtin_protos.values().copied());\n    roots.extend(interp.object_static_storage);'),
 ('    for r in interp.builtin_protos.values_mut() {','    if let Some(r)=interp.object_static_storage.as_mut(){remap_ref_mut(r,remap);}\n    for r in interp.builtin_protos.values_mut() {')])
p=Path("src/vm/ops_objects.rs");s=p.read_text()
needle='    pub fn vm_get_prop(&mut self, obj: Value, key: Value) -> Result<Value, String> {'
assert s.count(needle)==1
s=s.replace(needle,'''    pub(crate) fn object_static_key(name:&str)->bool{
        matches!(name,"keys"|"getPrototypeOf"|"defineProperty"|"getOwnPropertyDescriptor"|"create"|"getOwnPropertyNames"|"getOwnPropertySymbols"|"assign"|"setPrototypeOf"|"freeze"|"is"|"entries"|"values"|"seal"|"preventExtensions"|"isExtensible"|"isSealed"|"isFrozen")
    }
    // Materialize just the Object constructor's implemented static methods.
    // Native call identity remains unchanged; canonical heap properties hold
    // their mutable descriptors and are traced by the VM's existing GC.
    pub(crate) fn object_static_properties(&mut self)->Result<ObjectRef,String>{
        if let Some(o)=self.object_static_storage{return Ok(o);}
        let names=["keys","getPrototypeOf","defineProperty","getOwnPropertyDescriptor","create","getOwnPropertyNames","getOwnPropertySymbols","assign","setPrototypeOf","freeze","is","entries","values","seal","preventExtensions","isExtensible","isSealed","isFrozen"];
        let Value::Object(o)=self.vm_new_object()? else{unreachable!()};
        crate::vm::helpers::set_proto_link(heap_get_mut(&mut self.heap,o)?,None);
        for n in names{
            self.shape_transition_add(o,n,Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("Object.{n}")})?;
            self.property_attrs.insert((o.0,n.into()),(true,false,true));
        }
        self.object_static_storage=Some(o);
        Ok(o)
    }
'''+needle)
needle='''            Value::BuiltinMethod { method, .. } => {
                if let PropKey::Name(n)=&key {'''
assert s.count(needle)==1
s=s.replace(needle,'''            Value::BuiltinMethod { method, .. } => {
                if let PropKey::Name(n)=&key {
                    if method=="Object" && Self::object_static_key(n){
                        let o=self.object_static_properties()?;
                        return self.get_prop_object(o,&key);
                    }''',1)
needle='''        if let Value::BuiltinMethod{method,..}=&obj{
            let n=crate::vm::helpers::prop_key_name(&key);'''
assert s.count(needle)==1
s=s.replace(needle,needle+'''
            if method=="Object" && Self::object_static_key(&n){
                let o=self.object_static_properties()?;
                return self.set_prop_object(o,&key,val);
            }''',1)
needle='''    pub fn vm_del_prop(&mut self, obj: Value, key: Value) -> Result<bool, String> {'''
a=s.index(needle);b=s.index('        match &obj {',a)
c=s[a:b]
n='        let key = prop_key(&key)?;'
assert c.count(n)==1
c=c.replace(n,n+'''
        if matches!(&obj,Value::BuiltinMethod{method,..} if method=="Object") &&
            Self::object_static_key(&crate::vm::helpers::prop_key_name(&key)){
            let o=self.object_static_properties()?;
            return self.vm_del_prop(Value::Object(o),Value::String(crate::vm::helpers::prop_key_name(&key)));
        }
''',1)
s=s[:a]+c+s[b:]
needle='''        if let Value::BuiltinMethod { method, .. }=&obj {
            if let PropKey::Name(k)=&key {'''
assert s.count(needle)==1
s=s.replace(needle,needle+'''
                if method=="Object" && Self::object_static_key(k){
                    let o=self.object_static_properties()?;
                    return self.vm_object_get_own_property_descriptor(Value::Object(o),Value::String(k.clone()));
                }
''',1)
# A null-prototype backing object is not itself an intrinsic prototype.
p.write_text(s)
patch("src/vm/ops_async.rs",[
 ('''                let shared=self.vm_is_proxy(&obj)||matches!(&obj,Value::Object(o) if''','''                let shared=matches!((&obj,&key),(Value::BuiltinMethod{method,..},Value::String(k)) if method=="Object" && Self::object_static_key(k))||self.vm_is_proxy(&obj)||matches!(&obj,Value::Object(o) if'''),
 ('''        let Value::Object(o)=target else{return Err("TypeError: exotic descriptor target".into());};
        let name=crate::vm::helpers::prop_key_name(&crate::vm::helpers::prop_key(&key)?);''','''        let name=crate::vm::helpers::prop_key_name(&crate::vm::helpers::prop_key(&key)?);
        let o=match target{
            Value::Object(o)=>o,
            Value::BuiltinMethod{method,..} if method=="Object" && Self::object_static_key(&name)=>self.object_static_properties()?,
            _=>return Err("TypeError: exotic descriptor target".into()),
        };'''),
 ('''if method.starts_with("Reflect.")){
                    return Err("TypeError: intrinsic delete requires dispatch".into());''','''if method.starts_with("Reflect.")||method=="Object"){
                    return Err("TypeError: intrinsic delete requires dispatch".into());''')
])
