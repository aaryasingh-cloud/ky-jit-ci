from pathlib import Path
p=Path("src/vm/ops_classes.rs");s=p.read_text()
a=s.index('        if matches!(method,"Number"|"Boolean"|"String"){')
b=s.index('        if method=="Symbol" {',a)
c=s[a:b]
c=c.replace('vec!["«prim»".into(),"valueOf".into()]','vec!["«prim»".into(),"valueOf".into(),"toString".into()]')
c=c.replace('dynamic_field_type();2','dynamic_field_type();3').replace('allocate(shape,2)','allocate(shape,3)')
n='            set_proto_link(h,Some(parent));'
assert c.count(n)==1
c=c.replace(n,'            h.fields[2]=Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("{method}.toString")};\n'+n)
n='            self.property_attrs.insert((p.0,"valueOf".into()),(true,false,true));'
assert c.count(n)==1
c=c.replace(n,n+'\n            self.property_attrs.insert((p.0,"toString".into()),(true,false,true));')
s=s[:a]+c+s[b:];p.write_text(s)
p=Path("src/vm/ops_async.rs");s=p.read_text()
a=s.index('            "Number.toString" => {');b=s.index('                let radix = match argv.first()',a)
s=s[:a]+'''            "Number.toString" => {
                let n = match self.vm_primitive_wrapper_value(&receiver) {
                    Value::Int(i) => i as f64,
                    Value::Float(f) | Value::Number(f) => f,
                    _ => return Err("TypeError: incompatible Number.toString receiver".into()),
                };
'''+s[b:]
a=s.index('            "Boolean.toString" => {');b=s.index('            "Symbol.valueOf"',a)
s=s[:a]+'''            "Boolean.toString" => {
                match self.vm_primitive_wrapper_value(&receiver) {
                    Value::Bool(b) => Ok(BuiltinOutcome::Direct(Value::String(b.to_string()))),
                    _ => Err("TypeError: incompatible Boolean.toString receiver".into()),
                }
            }
'''+s[b:];p.write_text(s)
p=Path("src/vm/interpreter.rs");s=p.read_text()
n='                        | "String.toString"'
assert s.count(n)==1
s=s.replace(n,n+' | "Number.toString" | "Boolean.toString"')
p.write_text(s)
