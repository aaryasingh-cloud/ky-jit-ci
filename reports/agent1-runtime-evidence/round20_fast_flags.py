from pathlib import Path
assert Path("reports/agent1-runtime-evidence/jx-round19").exists(), "freeze R19 first"
p=Path("src/runtime/object.rs");s=p.read_text()
assert "PROXY_INSTANCE" not in s
s+="""
// Presence guards belong to the heap object, not its shared shape.
// These bits avoid hash/shape lookup on ordinary hot paths.
pub(crate) const PROXY_INSTANCE:u16=0x0020;
pub(crate) const ARRAY_LENGTH_OVERRIDE:u16=0x0040;
pub(crate) const ARRAY_NAMED_PROPERTIES:u16=0x0080;
"""
p.write_text(s)
p=Path("src/vm/ops_classes.rs");s=p.read_text()
a=s.index("    pub(crate) fn vm_make_proxy(")
b=s.index("    pub(crate) fn vm_make_revocable(",a)
c=s[a:b]
needle="        h.fields=vec![target,handler];"
assert c.count(needle)==1
c=c.replace(needle,needle+"\n        h.flags|=crate::runtime::object::PROXY_INSTANCE;",1)
s=s[:a]+c+s[b:];p.write_text(s)
p=Path("src/vm/ops_async.rs");s=p.read_text()
needle='matches!(v,Value::Object(o) if heap_get(&self.heap,*o).ok().and_then(|h|self.heap.get_shape(h.shape_id)).is_some_and(|sh|sh.name=="Proxy"))'
assert s.count(needle)==1
s=s.replace(needle,'matches!(v,Value::Object(o) if heap_get(&self.heap,*o).ok().is_some_and(|h|h.flags&crate::runtime::object::PROXY_INSTANCE!=0))',1)
p.write_text(s)
p=Path("src/runtime/value.rs");s=p.read_text()
s=s.replace('''        self.array_logical_lengths.get(&o.0).copied()''','''        if self.get(o).flags&crate::runtime::object::ARRAY_LENGTH_OVERRIDE==0{return None;}
        self.array_logical_lengths.get(&o.0).copied()''',1)
s=s.replace('''        if len==self.get(o).fields.len(){self.array_logical_lengths.remove(&o.0);}
        else{self.array_logical_lengths.insert(o.0,len);}''','''        if len==self.get(o).fields.len(){self.clear_array_logical_length(o);}
        else{
            self.array_logical_lengths.insert(o.0,len);
            self.get_mut(o).flags|=crate::runtime::object::ARRAY_LENGTH_OVERRIDE;
        }''',1)
s=s.replace('''pub fn clear_array_logical_length(&mut self,o:ObjectRef){self.array_logical_lengths.remove(&o.0);}''','''pub fn clear_array_logical_length(&mut self,o:ObjectRef){
        self.array_logical_lengths.remove(&o.0);
        self.get_mut(o).flags&=!crate::runtime::object::ARRAY_LENGTH_OVERRIDE;
    }''',1)
s=s.replace('''        self.array_named.get(&o.0).map(Vec::as_slice)''','''        if self.get(o).flags&crate::runtime::object::ARRAY_NAMED_PROPERTIES==0{return None;}
        self.array_named.get(&o.0).map(Vec::as_slice)''',1)
s=s.replace('''        let entries=self.array_named.entry(o.0).or_default();''','''        self.get_mut(o).flags|=crate::runtime::object::ARRAY_NAMED_PROPERTIES;
        let entries=self.array_named.entry(o.0).or_default();''',1)
s=s.replace('''if entries.is_empty(){self.array_named.remove(&o.0);}''','''if entries.is_empty(){self.clear_array_named(o);}''',1)
s=s.replace('''pub fn clear_array_named(&mut self,o:ObjectRef){self.array_named.remove(&o.0);}''','''pub fn clear_array_named(&mut self,o:ObjectRef){
        self.array_named.remove(&o.0);
        self.get_mut(o).flags&=!crate::runtime::object::ARRAY_NAMED_PROPERTIES;
    }''',1)
p.write_text(s)
