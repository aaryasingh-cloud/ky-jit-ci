from pathlib import Path
p=Path("src/vm/ops_async.rs");s=p.read_text()
a=s.index('            "Reflect.set"=>{',s.index('    fn vm_reflect_call('))
b=s.index('            "Reflect.apply"|"Reflect.construct"=>{',a)
c=s[a:b]
needle='''                    if matches!(cur,Value::Null){break;}
                    desc=self.vm_object_get_own_property_descriptor(cur.clone(),key.clone())?;'''
assert c.count(needle)==1
c=c.replace(needle,'''                    if matches!(cur,Value::Null){break;}
                    // OrdinarySet delegates to the first exotic prototype
                    // with the original receiver, not the prototype itself.
                    if self.vm_is_proxy(&cur){
                        return self.vm_reflect_call(module,"Reflect.set",&[cur,key,val,recv]);
                    }
                    desc=self.vm_object_get_own_property_descriptor(cur.clone(),key.clone())?;''',1)
s=s[:a]+c+s[b:];p.write_text(s)
