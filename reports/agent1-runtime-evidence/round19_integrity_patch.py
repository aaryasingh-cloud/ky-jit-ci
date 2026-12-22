from pathlib import Path
assert Path("reports/agent1-runtime-evidence/jx-round18").exists(), "freeze R18 first"
p=Path("src/vm/ops_async.rs");s=p.read_text()
a=s.index("/// Parked ordinary Reflect operation.")
s=s[:a]+"""#[derive(Debug,Clone)]
pub(crate) struct ProxyIntegrityState {
    target:Value, keys:Vec<Value>, index:usize, frozen:bool, test:bool,
}
#[derive(Debug,Clone,Copy)]
pub(crate) enum ProxyIntegrityStage { Extensible, Prevented, Keys, Descriptor, Defined }
"""+s[a:]
s=s.replace("    SetDone,\n    ProxyCallLookup","    SetDone,\n    ProxyIntegrity{state:ProxyIntegrityState,stage:ProxyIntegrityStage},\n    ProxyCallLookup",1)
for mutable in [False,True]:
 needle="Self::ProxyCallLookup(state)|Self::ProxyConstructLookup(state)=>state.visit_values"+("_mut" if mutable else "")+"(&mut f),"
 assert s.count(needle)==1
 m="mut " if mutable else ""
 s=s.replace(needle,f"Self::ProxyIntegrity{{state,..}}=>{{f(&{m}state.target);for v in &{m}state.keys{{f(v);}}}},\n            "+needle,1)
a=s.index('    fn vm_proxy_own_keys(')
s=s[:a]+"""    fn proxy_integrity_start(&mut self,module:&BytecodeModule,target:Value,op:&str)->Result<BuiltinOutcome,String>{
        let test=matches!(op,"Object.isSealed"|"Object.isFrozen");
        let frozen=matches!(op,"Object.isFrozen"|"Object.freeze");
        let state=ProxyIntegrityState{target:target.clone(),keys:vec![],index:0,frozen,test};
        let (method,stage)=if test{("Reflect.isExtensible",ProxyIntegrityStage::Extensible)}
            else{("Reflect.preventExtensions",ProxyIntegrityStage::Prevented)};
        self.reflect_suboperation(module,ReflectContinuation::ProxyIntegrity{state,stage},method,vec![target])
    }
    fn proxy_integrity_next(&mut self,module:&BytecodeModule,state:ProxyIntegrityState)->Result<BuiltinOutcome,String>{
        if state.index>=state.keys.len(){
            return Ok(BuiltinOutcome::Direct(if state.test{Value::Bool(true)}else{state.target}));
        }
        if state.test||state.frozen{
            let args=vec![state.target.clone(),state.keys[state.index].clone()];
            self.reflect_suboperation(module,ReflectContinuation::ProxyIntegrity{state,stage:ProxyIntegrityStage::Descriptor},"Reflect.getOwnPropertyDescriptor",args)
        }else{
            self.proxy_integrity_define(module,state,false)
        }
    }
    fn proxy_integrity_define(&mut self,module:&BytecodeModule,state:ProxyIntegrityState,data:bool)->Result<BuiltinOutcome,String>{
        let d=crate::runtime::object::PropertyDesc{configurable:Some(false),writable:if data{Some(false)}else{None},..Default::default()};
        let descriptor=self.normalized_descriptor_object(&d)?;
        let args=vec![state.target.clone(),state.keys[state.index].clone(),descriptor];
        self.reflect_suboperation(module,ReflectContinuation::ProxyIntegrity{state,stage:ProxyIntegrityStage::Defined},"Reflect.defineProperty",args)
    }
    fn proxy_integrity_resume(&mut self,module:&BytecodeModule,mut state:ProxyIntegrityState,stage:ProxyIntegrityStage,v:Value)->Result<BuiltinOutcome,String>{
        use ProxyIntegrityStage::*;
        match stage{
            Extensible|Prevented=>{
                if matches!(stage,Extensible)&&v==Value::Bool(true){return Ok(BuiltinOutcome::Direct(Value::Bool(false)));}
                if matches!(stage,Prevented)&&v!=Value::Bool(true){return Err("TypeError: proxy rejected integrity operation".into());}
                let target=state.target.clone();
                self.reflect_suboperation(module,ReflectContinuation::ProxyIntegrity{state,stage:Keys},"Reflect.ownKeys",vec![target])
            }
            Keys=>{
                state.keys=self.proxy_key_list(v)?;
                self.proxy_integrity_next(module,state)
            }
            Descriptor=>{
                let Some(d)=self.read_normalized_descriptor(v)?else{
                    state.index+=1;return self.proxy_integrity_next(module,state);
                };
                if state.test{
                    if d.configurable==Some(true)||(state.frozen&&d.data()&&d.writable==Some(true)){
                        return Ok(BuiltinOutcome::Direct(Value::Bool(false)));
                    }
                    state.index+=1;self.proxy_integrity_next(module,state)
                }else{
                    self.proxy_integrity_define(module,state,d.data())
                }
            }
            Defined=>{
                if v!=Value::Bool(true){return Err("TypeError: proxy rejected integrity descriptor".into());}
                state.index+=1;self.proxy_integrity_next(module,state)
            }
        }
    }
"""+s[a:]
needle='''                        _=>return Err("TypeError: proxy integrity continuation required".into()),'''
assert s.count(needle)==1
s=s.replace(needle,'''                        _=>return self.proxy_integrity_start(module,o,method),''',1)
needle="            ReflectContinuation::SetDone=>Ok(BuiltinOutcome::Direct(Value::Bool(true))),"
assert s.count(needle)==1
s=s.replace(needle,needle+"\n            ReflectContinuation::ProxyIntegrity{state,stage}=>self.proxy_integrity_resume(module,state,stage,v),",1)
p.write_text(s)
