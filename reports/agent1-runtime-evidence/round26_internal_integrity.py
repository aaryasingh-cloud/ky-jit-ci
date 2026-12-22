from pathlib import Path
p=Path("src/vm/ops_objects.rs");s=p.read_text()
needle="    fn ordinary_integrity_keys(&self,o:ObjectRef)->Result<Vec<(String,bool)>,String>{"
assert s.count(needle)==1
s=s.replace(needle,'''    // These ordinary objects have native internal slots, not exotic
    // property semantics. Keep the brand across public shape changes.
    fn integrity_native_brand(name:&str)->bool{
        matches!(name,"Date"|"Map"|"Set"|"WeakMap"|"WeakSet")
            || crate::vm::helpers::is_error_ctor(name)
    }
'''+needle,1)
needle='''        if (sh.flags!=0 && !closure) || h.fields.len()!=sh.field_names.len()
            || !(closure || boxed || sh.name=="Object"'''
assert s.count(needle)==1
s=s.replace(needle,'''        if (sh.flags!=0 && !closure) || h.fields.len()!=sh.field_names.len()
            || !(closure || boxed || Self::integrity_native_brand(&sh.name) || sh.name=="Object"''',1)
needle='''if matches!(old_name.as_str(), "Class" | "Arguments" | "Generator" | "AsyncGenerator" | "Promise") {'''
assert s.count(needle)==1
s=s.replace(needle,needle[:-2]+' || Self::integrity_native_brand(&old_name) {',1)
for v in ('shape','s'):
    needle=f'''if matches!({v}.name.as_str(),"Arguments"|"Generator"|"AsyncGenerator"|"Promise") {{ {v}.name }}'''
    assert s.count(needle)==1
    s=s.replace(needle,needle.replace(f') {{ {v}.name',f') || Self::integrity_native_brand(&{v}.name) {{ {v}.name'),1)
p.write_text(s)
