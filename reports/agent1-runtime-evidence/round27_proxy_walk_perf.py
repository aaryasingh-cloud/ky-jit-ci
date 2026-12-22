from pathlib import Path
def replace(s,a,b,n=1):
    assert s.count(a)==n,(a,s.count(a))
    return s.replace(a,b)
p=Path("src/vm/ops_classes.rs");s=p.read_text()
s=replace(s,'pub(crate) fn vm_get_until_proxy(&mut self,target:Value,key:Value,recv:Value)', 'pub(crate) fn vm_get_until_proxy(&mut self,target:Value,key:&Value,recv:Value)')
s=replace(s,'return self.vm_get_prop_or_accessor(target,key).map(Ok);','return self.vm_get_prop_or_accessor(target,key.clone()).map(Ok);')
s=replace(s,'''            if DISPATCH && !private_key && self.vm_is_proxy(&Value::Object(cur)){
                *proxy=Some(cur);
                return Ok(PropOutcome::Value(Value::Undefined));
            }
            let (shape_id, flags, nfields) = {
                let h = heap_get(&self.heap, cur)?;''','''            let (shape_id, flags, nfields) = {
                let h = heap_get(&self.heap, cur)?;
                if DISPATCH && !private_key && h.flags&crate::runtime::object::PROXY_INSTANCE!=0{
                    *proxy=Some(cur);
                    return Ok(PropOutcome::Value(Value::Undefined));
                }''')
s=replace(s,'self.vm_set_prop_walk::<false>(obj,key,val,&mut None)','self.vm_set_prop_walk::<false>(obj,&key,val,&mut None)')
s=replace(s,'pub(crate) fn vm_set_until_proxy(&mut self,obj:Value,key:Value,val:Value)','pub(crate) fn vm_set_until_proxy(&mut self,obj:Value,key:&Value,val:Value)')
s=replace(s,'fn vm_set_prop_walk<const DISPATCH:bool>(&mut self,obj:Value,key:Value,val:Value','fn vm_set_prop_walk<const DISPATCH:bool>(&mut self,obj:Value,key:&Value,val:Value')
s=replace(s,'''                    if DISPATCH && !private_key && self.vm_is_proxy(&Value::Object(c)){
                        *proxy=Some(c);
                        return Ok(SetOutcome::Done(false));
                    }
                    let h=heap_get(&self.heap,c)?;''','''                    let h=heap_get(&self.heap,c)?;
                    if DISPATCH && !private_key && h.flags&crate::runtime::object::PROXY_INSTANCE!=0{
                        *proxy=Some(c);
                        return Ok(SetOutcome::Done(false));
                    }''')
p.write_text(s)
p=Path("src/vm/ops_objects.rs");s=p.read_text()
s=replace(s,'self.vm_has_prop_walk::<false>(obj,key)','self.vm_has_prop_walk::<false>(obj,&key)')
s=replace(s,'pub(crate) fn vm_has_prop_until_proxy(&mut self,obj:Value,key:Value)','pub(crate) fn vm_has_prop_until_proxy(&mut self,obj:Value,key:&Value)')
s=replace(s,'fn vm_has_prop_walk<const DISPATCH:bool>(&mut self,obj:Value,key:Value)','fn vm_has_prop_walk<const DISPATCH:bool>(&mut self,obj:Value,key:&Value)')
s=replace(s,'''                    if DISPATCH && self.vm_is_proxy(&Value::Object(cur)){return Ok(Err(cur));}
                    let (shape_id, flags, nfields) = {
                        let h = heap_get(&self.heap, cur)?;''','''                    let (shape_id, flags, nfields) = {
                        let h = heap_get(&self.heap, cur)?;
                        if DISPATCH && h.flags&crate::runtime::object::PROXY_INSTANCE!=0{return Ok(Err(cur));}''')
p.write_text(s)
p=Path("src/vm/interpreter.rs");s=p.read_text()
for a,b in [('vm_get_until_proxy(o.clone(),k.clone(),o.clone())','vm_get_until_proxy(o.clone(),&k,o.clone())'),('vm_set_until_proxy(o.clone(),k.clone(),v.clone())','vm_set_until_proxy(o.clone(),&k,v.clone())'),('vm_has_prop_until_proxy(o,k.clone())','vm_has_prop_until_proxy(o,&k)'),('vm_get_until_proxy(a.clone(),i.clone(),a.clone())','vm_get_until_proxy(a.clone(),&i,a.clone())'),('vm_set_until_proxy(a.clone(),i.clone(),v.clone())','vm_set_until_proxy(a.clone(),&i,v.clone())')]:
    s=replace(s,a,b)
p.write_text(s)
p=Path("src/vm/ops_async.rs");s=p.read_text()
s=replace(s,'vm_get_until_proxy(target,key.clone(),receiver.clone())','vm_get_until_proxy(target,&key,receiver.clone())')
s=replace(s,'vm_has_prop_until_proxy(target.clone(),key.clone())','vm_has_prop_until_proxy(target.clone(),&key)')
p.write_text(s)
