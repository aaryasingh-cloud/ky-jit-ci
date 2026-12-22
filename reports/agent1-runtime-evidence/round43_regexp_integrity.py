from pathlib import Path
p=Path("src/vm/ops_objects.rs");s=p.read_text()
a='matches!(name,"Date"|"Map"|"Set"|"WeakMap"|"WeakSet"|"ArrayBuffer"|"SharedArrayBuffer"|"DataView")'
assert s.count(a)==1
s=s.replace(a,a[:-1]+'|"RegExp")',1)
p.write_text(s)
p=Path("src/vm/ops_classes.rs");s=p.read_text()
a=s.index('    fn vm_construct_regexp(')
b=s.index('\n    }',a)
c=s[a:b]
assert '"«reSource»".into(), "«reFlags»".into(), "lastIndex".into()' in c
n='        Ok(Value::Object(obj))'
assert c.count(n)==1
c=c.replace(n,'        self.property_attrs.insert((obj.0,"lastIndex".into()),(true,false,false));\n'+n)
p.write_text(s[:a]+c+s[b:])
