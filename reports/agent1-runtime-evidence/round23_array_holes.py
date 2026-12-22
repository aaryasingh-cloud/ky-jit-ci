from pathlib import Path
p=Path("src/vm/ops_arrays.rs");s=p.read_text()
anchor="    pub fn vm_get_elem(&mut self, arr: Value, idx: Value) -> Result<Value, String> {"
assert s.count(anchor)==1
s=s.replace(anchor,'''    // Only absent own dense elements need a prototype lookup.
    pub(crate) fn vm_array_index_miss(&self,o:ObjectRef,key:&Value)->bool{
        let index=match key{
            Value::Int(i) if *i>=0=>Some(*i as usize),
            _=>crate::vm::helpers::prop_key(key).ok().and_then(|k|
                crate::runtime::property_key::canonical_index(&crate::vm::helpers::prop_key_name(&k))),
        };
        let Some(i)=index else{return false;};
        self.heap.get(o).fields.get(i).is_none_or(|v|matches!(v,Value::TdzSentinel))
    }

'''+anchor,1)
p.write_text(s)
p=Path("src/vm/interpreter.rs");s=p.read_text()
needle="                if indexed || named_array || sparse || arguments || ordinary {"
assert s.count(needle)==1
s=s.replace(needle,'''                let hole=matches!(&a,Value::Object(o) if crate::vm::helpers::is_array(&self.heap,*o) && self.vm_array_index_miss(*o,&i));
                if indexed || named_array || sparse || arguments || ordinary || hole {''',1)
needle="                    if indexed || named_array || arguments || (is_arr && self.heap.array_length_override(*oref).is_some()) ||"
assert s.count(needle)==1
s=s.replace(needle,'''                    let hole=is_arr && self.vm_array_index_miss(*oref,&i);
                    if indexed || named_array || arguments || hole || (is_arr && self.heap.array_length_override(*oref).is_some()) ||''',1)
p.write_text(s)
