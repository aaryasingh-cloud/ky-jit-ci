from pathlib import Path
p=Path("src/vm/interpreter.rs");s=p.read_text()
needle='''                match self.vm_get_prop_or_accessor(o.clone(), k)? {'''
assert s.count(needle)==2,s.count(needle)
# Works with either borrowed-key R27 or current owned-key API.
borrowed='&Value' in Path("src/vm/ops_classes.rs").read_text().split("fn vm_get_until_proxy(",1)[1].split("->",1)[0]
key="&k" if borrowed else "k.clone()"
s=s.replace(needle,'''                let outcome=match self.vm_get_until_proxy(o.clone(),'''+key+''',o.clone())?{
                    Ok(outcome)=>outcome,
                    Err(p)=>{
                        let caller=self.frames.len().checked_sub(1).ok_or("missing inherited proxy method caller")?;
                        match self.vm_proxy_opcode(module,"Reflect.get",vec![Value::Object(p),k,o.clone()],false)?{
                            crate::vm::ops_async::BuiltinOutcome::Direct(f)=>self.exec_call(module,pc,dst,f,o,argv)?,
                            crate::vm::ops_async::BuiltinOutcome::Pushed=>{self.frames[caller].pending_mcall=Some((dst,o,argv));}
                            crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                        }
                        return Ok(());
                    }
                };
                match outcome {''')
p.write_text(s)
