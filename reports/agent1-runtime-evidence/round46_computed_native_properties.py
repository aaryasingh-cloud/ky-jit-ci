from pathlib import Path
p=Path("src/vm/interpreter.rs");s=p.read_text()
a='if indexed || named_array || sparse || arguments || ordinary || hole {'
assert s.count(a)==1
s=s.replace(a,'if indexed || named_array || sparse || arguments || ordinary || hole || matches!(&a,Value::BuiltinMethod{..}|Value::Closure{..}) {',1)
p.write_text(s)
p=Path("src/vm/ops_arrays.rs");s=p.read_text()
a='            (Value::Object(_), _) => self.vm_set_prop(arr, idx, val).map(|_| ()),'
assert s.count(a)==1
s=s.replace(a,'''            (Value::Object(_), _) => self.vm_set_prop(arr, idx, val).map(|_| ()),
            (Value::BuiltinMethod{..}|Value::Closure{..},_) => self.vm_set_prop(arr,idx,val).map(|_|()),''',1)
p.write_text(s)
