from pathlib import Path
p=Path("src/vm/ops_async.rs");s=p.read_text()
borrowed='&Value' in Path("src/vm/ops_classes.rs").read_text().split("fn vm_get_until_proxy(",1)[1].split("->",1)[0]
def change(obj,key,old,state,args):
    global s
    a=key if borrowed else key+'.clone()'
    if borrowed:a='&'+a
    new=f'''        let outcome=match self.vm_get_until_proxy({obj}.clone(),{a},{obj}.clone())?{{
            Ok(outcome)=>outcome,
            Err(_)=>return self.reflect_suboperation(module,{state},"Reflect.get",{args}),
        }};
        match outcome{{'''
    assert s.count(old)==1
    s=s.replace(old,new,1)
change('obj','k','''        if self.vm_is_proxy(&obj){
            return self.reflect_suboperation(module,ReflectContinuation::Key{method,args,stage,getter:true},"Reflect.get",vec![obj,k]);
        }
        match self.vm_get_prop_or_accessor(obj.clone(),k)?{''','ReflectContinuation::Key{method,args,stage,getter:true}','vec![obj,k]')
change('object','key','''        if self.vm_is_proxy(&object){
            let args=vec![object.clone(),key];
            return self.reflect_suboperation(module,ReflectContinuation::ArgsNumber{state,object,stage,getter:true},"Reflect.get",args);
        }
        match self.vm_get_prop_or_accessor(object.clone(),key)?{''','ReflectContinuation::ArgsNumber{state,object:object.clone(),stage,getter:true}','vec![object,key]')
p.write_text(s)
