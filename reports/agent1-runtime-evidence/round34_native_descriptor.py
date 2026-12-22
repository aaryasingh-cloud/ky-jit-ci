from pathlib import Path
p=Path("src/vm/ops_objects.rs");s=p.read_text()
def replace(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a))
 s=s.replace(a,b,1)
replace('    fn integrity_native_brand(name:&str)->bool{','    pub(crate) fn integrity_native_brand(name:&str)->bool{')
replace('|| !(sh.name=="Object" || sh.name=="Arguments" || typed_array_prototype_shape(&sh.name)', '|| !(sh.name=="Object" || sh.name=="Arguments" || Self::integrity_native_brand(&sh.name) || typed_array_prototype_shape(&sh.name)')
replace('!(closure_metadata||sh.name=="Object"||matches!', '!(closure_metadata||sh.name=="Object"||Self::integrity_native_brand(&sh.name)||matches!')
p.write_text(s)
p=Path("src/vm/ops_async.rs");s=p.read_text()
replace('(sh.flags==0 && (sh.name=="Object"||sh.name=="StringObj"||sh.name=="PropertyDescriptor"||','(sh.flags==0 && (sh.name=="Object"||sh.name=="StringObj"||sh.name=="PropertyDescriptor"||Self::integrity_native_brand(&sh.name)||')
p.write_text(s)
