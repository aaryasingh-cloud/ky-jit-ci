from pathlib import Path
p=Path("src/vm/ops_async.rs");s=p.read_text()
borrowed='&Value' in Path("src/vm/ops_classes.rs").read_text().split("fn vm_get_until_proxy(",1)[1].split("->",1)[0]
key="&key" if borrowed else "key.clone()"
for space,cont,decl,oldkey in [
    (8,"ArgsLength",'let key=Value::String("length".into());','Value::String("length".into())'),
    (12,"ArgsElement",'','key')]:
    i=" "*space
    old=f'''{i}if self.vm_is_proxy(&state.source){{
{i}    let source=state.source.clone();
{i}    return self.reflect_suboperation(module,ReflectContinuation::{cont}(state),"Reflect.get",vec![source,{oldkey}]);
{i}}}
{i}match self.vm_get_prop_or_accessor(state.source.clone(),{oldkey})?{{'''
    new=(i+decl+"\n" if decl else "")+f'''{i}let source=state.source.clone();
{i}let outcome=match self.vm_get_until_proxy(source.clone(),{key},source.clone())?{{
{i}    Ok(outcome)=>outcome,
{i}    Err(_)=>return self.reflect_suboperation(module,ReflectContinuation::{cont}(state),"Reflect.get",vec![source,key]),
{i}}};
{i}match outcome{{'''
    assert s.count(old)==1,cont
    s=s.replace(old,new,1)
p.write_text(s)
