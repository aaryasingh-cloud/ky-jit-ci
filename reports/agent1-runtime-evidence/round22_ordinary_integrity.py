from pathlib import Path
p=Path("src/vm/ops_objects.rs");s=p.read_text()
a=s.index("    fn ordinary_integrity_keys(")
b=s.index("    pub(crate) fn vm_object_integrity(",a)
c=s[a:b]
needle='''        if sh.flags!=0 || h.fields.len()!=sh.field_names.len()
            || !(sh.name=="Object" || sh.name=="Arguments" || sh.name.starts_with("shape+") || sh.name.starts_with("shape-") || sh.name=="PropertyDescriptor")'''
assert c.count(needle)==1
c=c.replace(needle,'''        let closure=sh.flags==crate::vm::helpers::FLAG_CLOSURE;
        let boxed=matches!(sh.name.as_str(),"StringObj"|"NumberObj"|"BooleanObj"|"SymbolObj");
        if (sh.flags!=0 && !closure) || h.fields.len()!=sh.field_names.len()
            || !(closure || boxed || sh.name=="Object" || sh.name=="Arguments" || sh.name.starts_with("shape+") || sh.name.starts_with("shape-") || sh.name=="PropertyDescriptor")''',1)
needle="        for slot in &sh.field_names {"
assert c.count(needle)==1
c=c.replace(needle,needle+'\n            if closure && matches!(slot.as_str(),"fid"|"env"){continue;}',1)
s=s[:a]+c+s[b:]
p.write_text(s)
