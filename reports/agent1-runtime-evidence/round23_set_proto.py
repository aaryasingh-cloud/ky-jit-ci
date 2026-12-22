from pathlib import Path
p=Path("src/vm/ops_classes.rs");s=p.read_text()
a=s.index("    pub fn vm_set_prop_or_accessor(")
b=s.index("    /// `Error.prototype.toString`",a)
c=s[a:b]
needle='''    ) -> Result<SetOutcome, String> {
        let key = prop_key(&key)?;'''
assert c.count(needle)==1
c=c.replace(needle,'''    ) -> Result<SetOutcome, String> {
        self.vm_set_prop_walk::<false>(obj,key,val,&mut None)
    }

    pub(crate) fn vm_set_until_proxy(&mut self,obj:Value,key:Value,val:Value)->Result<Result<SetOutcome,ObjectRef>,String>{
        let mut proxy=None;
        let outcome=self.vm_set_prop_walk::<true>(obj,key,val,&mut proxy)?;
        Ok(match proxy{Some(p)=>Err(p),None=>Ok(outcome)})
    }

    fn vm_set_prop_walk<const DISPATCH:bool>(&mut self,obj:Value,key:Value,val:Value,proxy:&mut Option<ObjectRef>)->Result<SetOutcome,String>{
        let key = prop_key(&key)?;
        let private_key=matches!(&key,PropKey::Name(n) if crate::vm::helpers::is_private_key(n));''',1)
needle='''                    let h=heap_get(&self.heap,c)?;'''
assert c.count(needle)==1
c=c.replace(needle,'''                    if DISPATCH && !private_key && self.vm_is_proxy(&Value::Object(c)){
                        *proxy=Some(c);
                        return Ok(SetOutcome::Done(false));
                    }
'''+needle,1)
# Array length is an own data descriptor, so a proxy further up must not intercept it.
needle='''                        let index=match &key {'''
assert c.count(needle)==1
c=c.replace(needle,'''                        if matches!(&key,PropKey::Name(n) if n=="length"){break;}
'''+needle,1)
s=s[:a]+c+s[b:];p.write_text(s)
p=Path("src/vm/interpreter.rs");s=p.read_text()
needle="                match self.vm_set_prop_or_accessor(o, k, v)? {"
assert s.count(needle)==1
s=s.replace(needle,'''                let outcome=match self.vm_set_until_proxy(o.clone(),k.clone(),v.clone())?{
                    Ok(outcome)=>outcome,
                    Err(p)=>{
                        let strict=self.cur_strict();
                        match self.vm_proxy_opcode(module,"Reflect.set",vec![Value::Object(p),k,v,o],strict)?{
                            crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg(dst,v)?;self.step(pc);}
                            crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                            crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                        }
                        return Ok(());
                    }
                };
                match outcome {''',1)
needle="                        match self.vm_set_prop_or_accessor(a.clone(), i.clone(), v.clone())? {"
assert s.count(needle)==1
s=s.replace(needle,'''                        let outcome=match self.vm_set_until_proxy(a.clone(),i.clone(),v.clone())?{
                            Ok(outcome)=>outcome,
                            Err(p)=>{
                                let strict=self.cur_strict();
                                match self.vm_proxy_opcode(module,"Reflect.set",vec![Value::Object(p),i,v,a],strict)?{
                                    crate::vm::ops_async::BuiltinOutcome::Direct(_)=>self.step(pc),
                                    crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                                    crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                                }
                                return Ok(());
                            }
                        };
                        match outcome {''',1)
p.write_text(s)
