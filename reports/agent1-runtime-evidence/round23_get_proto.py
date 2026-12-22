from pathlib import Path
p=Path("src/vm/ops_classes.rs");s=p.read_text()
a=s.index("    fn get_prop_or_accessor_object(")
b=s.index("    /// Property write with accessor dispatch",a)
c=s[a:b]
needle='''    ) -> Result<PropOutcome, String> {
        let mut hops = 0usize;'''
assert c.count(needle)==1
c=c.replace(needle,'''    ) -> Result<PropOutcome, String> {
        self.get_prop_or_accessor_walk::<false>(cur,key,recv,&mut None)
    }

    pub(crate) fn vm_get_until_proxy(&mut self,target:Value,key:Value,recv:Value)->Result<Result<PropOutcome,ObjectRef>,String>{
        let Value::Object(o)=target else{return self.vm_get_prop_or_accessor(target,key).map(Ok);};
        let key=prop_key(&key)?;
        let mut proxy=None;
        let value=self.get_prop_or_accessor_walk::<true>(o,&key,recv,&mut proxy)?;
        Ok(match proxy{Some(p)=>Err(p),None=>Ok(value)})
    }

    fn get_prop_or_accessor_walk<const DISPATCH:bool>(&mut self,mut cur:ObjectRef,key:&PropKey,recv:Value,proxy:&mut Option<ObjectRef>)->Result<PropOutcome,String>{
        let mut hops = 0usize;''',1)
needle='''            let (shape_id, flags, nfields) = {'''
assert c.count(needle)==1
c=c.replace(needle,'''            if DISPATCH && !private_key && self.vm_is_proxy(&Value::Object(cur)){
                *proxy=Some(cur);
                return Ok(PropOutcome::Value(Value::Undefined));
            }
'''+needle,1)
c=c.replace("        mut cur: ObjectRef,","        cur: ObjectRef,",1)
s=s[:a]+c+s[b:];p.write_text(s)
p=Path("src/vm/ops_async.rs");s=p.read_text()
needle='''                match self.vm_get_with_receiver(target,key,receiver)?{'''
assert s.count(needle)==1
s=s.replace(needle,'''                let outcome=if matches!(target,Value::Object(_)){
                    match self.vm_get_until_proxy(target,key.clone(),receiver.clone())?{
                        Ok(outcome)=>outcome,
                        Err(p)=>return self.vm_reflect_call(module,"Reflect.get",&[Value::Object(p),key,receiver]),
                    }
                }else{self.vm_get_with_receiver(target,key,receiver)?};
                match outcome{''',1)
p.write_text(s)
p=Path("src/vm/interpreter.rs");s=p.read_text()
def replacement(obj,key,indent):
 return indent+f'''let outcome=match self.vm_get_until_proxy({obj}.clone(),{key}.clone(),{obj}.clone())?{{
{indent}    Ok(v)=>v,
{indent}    Err(p)=>{{
{indent}        let strict=self.cur_strict();
{indent}        match self.vm_proxy_opcode(module,"Reflect.get",vec![Value::Object(p),{key},{obj}],strict)?{{
{indent}            crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{{self.set_reg(dst,v)?;self.step(pc);}}
{indent}            crate::vm::ops_async::BuiltinOutcome::Pushed=>{{}},
{indent}            crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
{indent}        }}
{indent}        return Ok(());
{indent}    }}
{indent}}};
{indent}match outcome {{'''
needle="                match self.vm_get_prop_or_accessor(o, k)? {"
assert s.count(needle)==1
s=s.replace(needle,replacement("o","k","                "),1)
needle="                    match self.vm_get_prop_or_accessor(a,i)? {"
assert s.count(needle)==1
s=s.replace(needle,replacement("a","i","                    "),1)
p.write_text(s)
