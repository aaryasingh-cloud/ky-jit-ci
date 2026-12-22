from pathlib import Path
p=Path("src/vm/ops_objects.rs");s=p.read_text()
a='matches!(name,"Date"|"Map"|"Set"|"WeakMap"|"WeakSet")'
assert s.count(a)==1
s=s.replace(a,'matches!(name,"Date"|"Map"|"Set"|"WeakMap"|"WeakSet"|"ArrayBuffer"|"SharedArrayBuffer"|"DataView")',1)
p.write_text(s)
p=Path("src/vm/ops_classes.rs");s=p.read_text()
# DataView owns three native slots; ordinary property additions must not
# invalidate its native brand or the slots' prefix layout.
a='let [Value::Object(b),Value::Number(off),len]=h.fields.as_slice()'
assert s.count(a)==3
for tail in ['else{return Err("TypeError: invalid DataView".into());};','else{return Ok(None);};']:
    assert s.count(a+tail)==1
    s=s.replace(a+tail,'let [Value::Object(b),Value::Number(off),len,..]=h.fields.as_slice()'+tail,1)
p.write_text(s)
