from pathlib import Path
# Shared ordinary walk stops at the first proxy only for module-aware callers.
# Preserve existing callback-free callers until their own migration.
p=Path("src/vm/ops_objects.rs");s=p.read_text()
a=s.index("    pub fn vm_has_prop(&mut self,")
b=s.index("    /// `get_proto",a)
c=s[a:b]
needle="    pub fn vm_has_prop(&mut self, obj: Value, key: Value) -> Result<bool, String> {"
assert c.count(needle)==1
c=c.replace(needle,'''    pub fn vm_has_prop(&mut self, obj: Value, key: Value) -> Result<bool, String> {
        self.vm_has_prop_walk::<false>(obj,key).map(|r|r.unwrap_or(false))
    }
    pub(crate) fn vm_has_prop_until_proxy(&mut self,obj:Value,key:Value)->Result<Result<bool,ObjectRef>,String>{
        self.vm_has_prop_walk::<true>(obj,key)
    }
    fn vm_has_prop_walk<const DISPATCH:bool>(&mut self,obj:Value,key:Value)->Result<Result<bool,ObjectRef>,String>{''',1)
c=c.replace("return Ok(true)","return Ok(Ok(true))").replace("return Ok(false)","return Ok(Ok(false))")
c=c.replace("return Ok(crate::runtime::property_key::valid_integer_index(i,self.ta_length(cur)).is_some());","return Ok(Ok(crate::runtime::property_key::valid_integer_index(i,self.ta_length(cur)).is_some()));")
c=c.replace("None => return Ok(false)","None => return Ok(Ok(false))").replace("_ => Ok(false),","_ => Ok(Ok(false)),")
needle="                loop {\n                    let (shape_id, flags, nfields)"
assert c.count(needle)==1
c=c.replace(needle,'''                loop {
                    if DISPATCH && self.vm_is_proxy(&Value::Object(cur)){return Ok(Err(cur));}
                    let (shape_id, flags, nfields)''',1)
s=s[:a]+c+s[b:];p.write_text(s)
p=Path("src/vm/ops_async.rs");s=p.read_text()
needle="                let mut has=self.vm_has_prop(target.clone(),key.clone())?;"
assert s.count(needle)==1
s=s.replace(needle,'''                let mut has=match self.vm_has_prop_until_proxy(target.clone(),key.clone())?{
                    Ok(b)=>b,
                    Err(p)=>return self.vm_reflect_call(module,"Reflect.has",&[Value::Object(p),key]),
                };''',1)
p.write_text(s)
p=Path("src/vm/interpreter.rs");s=p.read_text()
needle="                let has = self.vm_has_prop(o, k)?;"
assert s.count(needle)==1
s=s.replace(needle,'''                let has=match self.vm_has_prop_until_proxy(o,k.clone())?{
                    Ok(b)=>b,
                    Err(p)=>{
                        let strict=self.cur_strict();
                        match self.vm_proxy_opcode(module,"Reflect.has",vec![Value::Object(p),k],strict)?{
                            crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg(dst,v)?;self.step(pc);}
                            crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                            crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                        }
                        return Ok(());
                    }
                };''',1)
p.write_text(s)
