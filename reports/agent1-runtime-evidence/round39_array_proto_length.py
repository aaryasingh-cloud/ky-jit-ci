from pathlib import Path
p=Path("src/vm/ops_classes.rs")
s=p.read_text()
a=s.index('        if method=="Array"{')
b=s.index('        // Spec §20.5.3',a)
c=s[a:b]
x='let methods=["forEach"'
assert c.count(x)==1
c=c.replace(x,'let methods=["length","forEach"',1)
x='*slot=Value::BuiltinMethod{receiver:Box::new(Value::Null),method:if m=="constructor"{"Array".into()}else{format!("Array.{m}")}};'
assert c.count(x)==1
c=c.replace(x,'*slot=if m=="length"{Value::Int(0)}else{Value::BuiltinMethod{receiver:Box::new(Value::Null),method:if m=="constructor"{"Array".into()}else{format!("Array.{m}")}}};')
x='for m in methods{self.property_attrs.insert((p.0,m.into()),(true,false,true));}'
assert c.count(x)==1
c=c.replace(x,'for m in methods{self.property_attrs.insert((p.0,m.into()),(true,false,m!="length"));}')
p.write_text(s[:a]+c+s[b:])
