from pathlib import Path
assert Path("reports/agent1-runtime-evidence/jx-round19").exists(), "freeze R19 first"
# Only dispatch to the shared descriptor path when that path supports the
# target layout; preserve existing function/exotic handling otherwise.
p=Path("src/vm/ops_async.rs");s=p.read_text()
old='''                        sh.name=="Array"||sh.name=="Object"||sh.name=="StringObj"||sh.name=="PropertyDescriptor"||
                        sh.name.starts_with("shape+")||sh.name.starts_with("shape-")||
                        crate::vm::helpers::is_typed_array_name(&sh.name)));'''
new='''                        sh.name=="Array"||crate::vm::helpers::is_typed_array_name(&sh.name)||
                        (sh.flags==crate::vm::helpers::FLAG_CLOSURE &&
                            matches!(&key,Value::String(k) if k=="name"||k=="length"))||
                        (sh.flags==0 && (sh.name=="Object"||sh.name=="StringObj"||sh.name=="PropertyDescriptor"||
                            sh.name.starts_with("shape+")||sh.name.starts_with("shape-")))));'''
assert s.count(old)==1
s=s.replace(old,new,1);p.write_text(s)
# Integer-keyed ordinary reads/writes must observe the same accessor
# descriptor as named keys. Retain dense and typed integer fast paths.
p=Path("src/vm/interpreter.rs");s=p.read_text()
needle='''                if indexed || named_array || sparse || arguments {'''
assert s.count(needle)==1
s=s.replace(needle,'''                let ordinary=matches!(&a,Value::Object(o) if
                    self.heap.get_shape(self.heap.get(*o).shape_id).is_some_and(|sh|
                        sh.flags&crate::vm::helpers::FLAG_ARRAY==0 && !crate::vm::helpers::is_typed_array_name(&sh.name)));
                if indexed || named_array || sparse || arguments || ordinary {''',1)
needle='''                    if indexed || named_array || arguments || (is_arr && self.heap.array_length_override(*oref).is_some()) || (!is_arr && matches!(crate::vm::helpers::prop_key(&i), Ok(crate::vm::helpers::PropKey::Name(_)))) {'''
assert s.count(needle)==1
s=s.replace(needle,'''                    let typed=self.heap.get_shape(self.heap.get(*oref).shape_id).is_some_and(|sh|crate::vm::helpers::is_typed_array_name(&sh.name));
                    if indexed || named_array || arguments || (is_arr && self.heap.array_length_override(*oref).is_some()) ||
                        (!is_arr && (!typed || matches!(crate::vm::helpers::prop_key(&i), Ok(crate::vm::helpers::PropKey::Name(_))))) {''',1)
p.write_text(s)

# Heap closures already materialize name and length as real property slots.
# Permit canonical descriptor updates to those slots without exposing fid/env
# or changing construction capabilities or the closure shape flag.
p=Path("src/vm/ops_objects.rs");s=p.read_text()
a=s.index("    pub(crate) fn vm_apply_normalized_descriptor(")
b=s.index("        if sh.flags!=0 || h.fields.len()!=sh.field_names.len() ||",a)
s=s[:b]+s[b:].replace("        if sh.flags!=0 || h.fields.len()!=sh.field_names.len() ||","        let closure_metadata=sh.flags==crate::vm::helpers::FLAG_CLOSURE && matches!(key.as_str(),\"length\"|\"name\");\n        if (sh.flags!=0 && !closure_metadata) || h.fields.len()!=sh.field_names.len() ||",1)
a=s.index("        let closure_metadata=",a)
b=s.index("            || key.starts_with",a)
c=s[a:b]
assert c.count("!(sh.name==")==1
c=c.replace("!(sh.name==","!(closure_metadata||sh.name==",1)
s=s[:a]+c+s[b:]
p.write_text(s)
