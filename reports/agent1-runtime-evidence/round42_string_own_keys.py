from pathlib import Path
p=Path("src/vm/ops_objects.rs");s=p.read_text()
a='    pub fn vm_object_keys(&mut self, obj: Value) -> Result<Value, String> {'
assert s.count(a)==1
s=s.replace(a,'''    // String exotic own indices are UTF-16 code-unit indices, not bytes
    // or Unicode scalar indices. Enumerate without allocating a wrapper.
    fn primitive_string_names(obj:&Value,enumerable_only:bool)->Option<Vec<String>>{
        let len=match obj{
            Value::String(s)=>s.encode_utf16().count(),
            Value::Utf16String(s)=>s.len(),
            _=>return None,
        };
        let mut names:Vec<String>=(0..len).map(|i|i.to_string()).collect();
        if !enumerable_only{names.push("length".into());}
        Some(names)
    }
'''+a+'''
        if let Some(names)=Self::primitive_string_names(&obj,true){
            return self.vm_array_from_values(names.into_iter().map(Value::String).collect());
        }
''',1)
a='    pub fn vm_object_get_own_property_names(&mut self, obj: Value) -> Result<Value, String> {'
assert s.count(a)==1
s=s.replace(a,a+'''
        if let Some(names)=Self::primitive_string_names(&obj,false){
            return self.vm_array_from_values(names.into_iter().map(Value::String).collect());
        }
''',1)
p.write_text(s)
