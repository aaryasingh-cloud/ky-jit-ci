from pathlib import Path
p=Path("src/vm/ops_objects.rs");s=p.read_text()
a='let closure_metadata=sh.flags==crate::vm::helpers::FLAG_CLOSURE && matches!(key.as_str(),"length"|"name");'
b='let closure_metadata=sh.flags==crate::vm::helpers::FLAG_CLOSURE && !matches!(key.as_str(),"fid"|"env");'
assert s.count(a)==1
s=s.replace(a,b,1)
p.write_text(s)
p=Path("src/vm/ops_async.rs");s=p.read_text()
a='''(sh.flags==crate::vm::helpers::FLAG_CLOSURE &&
                            matches!(&key,Value::String(k) if k=="name"||k=="length"))'''
b='''(sh.flags==crate::vm::helpers::FLAG_CLOSURE &&
                            !matches!(&key,Value::String(k) if k=="fid"||k=="env"))'''
assert s.count(a)==1
s=s.replace(a,b,1)
p.write_text(s)
