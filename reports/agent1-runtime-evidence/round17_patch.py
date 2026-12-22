from pathlib import Path
assert Path("reports/agent1-runtime-evidence/jx-round16").exists(), "freeze R16 first"
p=Path("src/runtime/object.rs");s=p.read_text()
assert "PROXY_CONSTRUCTIBLE" not in s
s+="""
const PROXY_CONSTRUCTIBLE:u16=0x0010;
#[inline] pub fn is_proxy_constructible(o:&HeapObject)->bool{o.flags&PROXY_CONSTRUCTIBLE!=0}
#[inline] pub fn mark_proxy_constructible(o:&mut HeapObject){o.flags|=PROXY_CONSTRUCTIBLE;}
"""
p.write_text(s)
p=Path("src/vm/ops_classes.rs");s=p.read_text()
needle="!crate::vm::helpers::is_proxy_revoker(heap,*o) && (is_class(heap, *o) || closure_has_prototype(heap, *o))"
assert s.count(needle)==1
s=s.replace(needle,"""!crate::vm::helpers::is_proxy_revoker(heap,*o) &&
                (crate::vm::helpers::heap_get(heap,*o).ok().is_some_and(crate::runtime::object::is_proxy_constructible)
                 || is_class(heap,*o) || closure_has_prototype(heap,*o))""",1)
a=s.index("    pub(crate) fn vm_make_proxy(");b=s.index("    pub(crate) fn vm_make_revocable(",a)
c=s[a:b].replace("let callable=self.reflect_callable(&target);","let callable=self.reflect_callable(&target);\n        let constructible=is_constructible_value(&self.heap,&target);",1)
c=c.replace("if callable{crate::runtime::object::mark_proxy_callable(h);}","if callable{crate::runtime::object::mark_proxy_callable(h);}\n        if constructible{crate::runtime::object::mark_proxy_constructible(h);}",1)
s=s[:a]+c+s[b:];p.write_text(s)
# Separate constructor newTarget from ctor_class, which drives derived-class semantics.
for name in ["interpreter","helpers","dispatch","eval","ops_calls"]:
 p=Path("src/vm/"+name+".rs");s=p.read_text()
 s=s.replace("ctor_class: None,","ctor_class: None,\n            new_target_override: None,")
 if name=="interpreter":
  s=s.replace("pub ctor_class: Option<Value>,","pub ctor_class: Option<Value>,\n    pub(crate) new_target_override: Option<Value>,",1)
  for op in ["New","NewSpread"]:
   a=s.index("            Instr::"+op+" {")
   b=s.index("                if matches!(&c,Value::Object(o) if crate::vm::helpers::is_proxy_revoker",a)
   s=s[:b]+"""                if self.vm_is_proxy(&c){
                    match self.vm_construct_value(module,c.clone(),c,argv)?{
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg(dst,v)?;self.step(pc);},
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                    }
                    return Ok(());
                }
"""+s[b:]
 if name=="ops_calls":
  s=s.replace("            ctor_class,\n            super_initialized:","            ctor_class,\n            new_target_override:None,\n            super_initialized:",1)
  s=s.replace("f.ctor_class.clone().or_else(|| f.self_closure.clone())","f.new_target_override.clone().or_else(|| f.ctor_class.clone()).or_else(|| f.self_closure.clone())",1)
 p.write_text(s)
p=Path("src/vm/frame.rs");s=p.read_text()
s=s.replace("            ctor_class,\n","            ctor_class,\n            new_target_override,\n",2)
s=s.replace("crate::vm::helpers::push_opt_value_roots(ctor_class.as_ref(), &mut roots);","crate::vm::helpers::push_opt_value_roots(ctor_class.as_ref(), &mut roots);\n        crate::vm::helpers::push_opt_value_roots(new_target_override.as_ref(),&mut roots);",1)
s=s.replace("ok &= remap_opt_value_mut(ctor_class.as_mut(), remap);","ok &= remap_opt_value_mut(ctor_class.as_mut(), remap);\n        ok &= remap_opt_value_mut(new_target_override.as_mut(),remap);",1)
p.write_text(s)
p=Path("src/vm/ops_async.rs");s=p.read_text()
s=s.replace("    ProxyCallLookup(ProxyCallState),","    ProxyCallLookup(ProxyCallState),\n    ProxyConstructLookup(ProxyCallState),\n    ProxyConstructDone,\n    ConstructPrototype{target:Value,nt:Value,args:Vec<Value>},",1)
for mut in (False,True):
 visit="visit_values_mut" if mut else "visit_values"
 m="mut " if mut else ""
 needle="Self::ProxyCallLookup(state)=>state."+visit+"(&mut f),"
 assert s.count(needle)==1
 s=s.replace(needle,"Self::ProxyCallLookup(state)|Self::ProxyConstructLookup(state)=>state."+visit+"(&mut f),\n            Self::ProxyConstructDone=>{},\n            Self::ConstructPrototype{target,nt,args}=>{f(target);f(nt);for v in args{f(v);}},",1)
a=s.index("    fn vm_proxy_own_keys(")
s=s[:a]+"""    fn vm_proxy_construct(&mut self,module:&BytecodeModule,proxy:Value,nt:Value,args:Vec<Value>)->Result<BuiltinOutcome,String>{
        let Value::Object(o)=proxy else{return Err("invalid proxy".into());};
        let h=heap_get(&self.heap,o)?;
        if !crate::runtime::object::is_proxy_constructible(h){return Err("TypeError: proxy is not a constructor".into());}
        let target=h.fields.first().cloned().unwrap_or(Value::Null);
        let handler=h.fields.get(1).cloned().unwrap_or(Value::Null);
        if !self.reflect_object(&handler){return Err("TypeError: revoked proxy".into());}
        let state=ProxyCallState{target,handler:handler.clone(),receiver:nt,args};
        self.reflect_suboperation(module,ReflectContinuation::ProxyConstructLookup(state),"Reflect.get",vec![handler,Value::String("construct".into())])
    }
    fn proxy_construct_lookup(&mut self,module:&BytecodeModule,state:ProxyCallState,v:Value)->Result<BuiltinOutcome,String>{
        if matches!(v,Value::Null|Value::Undefined){
            // Bound recursive forwarding before re-entering the internal method.
            let caller=self.frames.len().checked_sub(1).ok_or("missing constructor caller")?;
            if self.frames[caller].pending_reflect.len()>=128{return Err("RangeError: constructor nesting limit".into());}
            self.frames[caller].pending_reflect.push(ReflectContinuation::ProxyCallDone);
            let outcome=self.vm_construct_value(module,state.target,state.receiver,state.args);
            match outcome{
                Ok(BuiltinOutcome::Pushed)=>return Ok(BuiltinOutcome::Pushed),
                other=>{self.frames[caller].pending_reflect.pop();return other;}
            }
        }
        if !self.reflect_callable(&v){return Err("TypeError: construct trap is not callable".into());}
        let args=self.vm_array_from_values(state.args)?;
        self.reflect_callback(module,ReflectContinuation::ProxyConstructDone,v,state.handler,vec![state.target,args,state.receiver])
    }
    fn construct_with_prototype(&mut self,module:&BytecodeModule,target:Value,nt:Value,args:Vec<Value>,proto:Value)->Result<BuiltinOutcome,String>{
        let instance=self.vm_new_object()?;
        if matches!(proto,Value::Object(_))&&self.reflect_object(&proto){self.vm_set_proto(instance.clone(),proto)?;}
        self.prepare_call(module,target,instance.clone(),Some(instance),args)?;
        self.frames.last_mut().ok_or("missing constructor frame")?.new_target_override=Some(nt);
        Ok(BuiltinOutcome::Pushed)
    }
"""+s[a:]
a=s.index("    pub(crate) fn vm_construct_value(");b=s.index("    pub(crate) fn resume_reflect(",a)
c=s[a:b]
needle="        if let Value::BuiltinMethod{method,..}=&target{"
assert c.count(needle)==1
c=c.replace(needle,"        if self.vm_is_proxy(&target){return self.vm_proxy_construct(module,target,nt,argv);}\n"+needle,1)
a2=c.index("        let instance=self.vm_new_object()?;")
c=c[:a2]+"""        let state=ReflectContinuation::ConstructPrototype{target,nt:nt.clone(),args:argv};
        self.reflect_suboperation(module,state,"Reflect.get",vec![nt,Value::String("prototype".into())])
    }
"""
s=s[:a]+c+s[b:]
needle="            ReflectContinuation::ProxyCallLookup(state)=>self.proxy_call_lookup(module,state,v),"
assert s.count(needle)==1
s=s.replace(needle,needle+"""
            ReflectContinuation::ProxyConstructLookup(state)=>self.proxy_construct_lookup(module,state,v),
            ReflectContinuation::ProxyConstructDone=>{
                if !self.reflect_object(&v){return Err("TypeError: construct trap must return an object".into());}
                Ok(BuiltinOutcome::Direct(v))
            }
            ReflectContinuation::ConstructPrototype{target,nt,args}=>self.construct_with_prototype(module,target,nt,args,v),""",1)
p.write_text(s)
# Preserve existing primitive intrinsic reads, then resolve missing members
# through the actual wrapper prototype with the original primitive receiver.
p=Path("src/vm/ops_classes.rs");s=p.read_text()
a=s.index("    pub fn vm_get_prop_or_accessor(")
b=s.index("    pub(crate) fn vm_get_with_receiver(",a)
c=s[a:b]
needle="            other => Ok(PropOutcome::Value(self.vm_get_prop(other.clone(), key_value(&key))?)),"
assert c.count(needle)==1
c=c.replace(needle,"""            other => {
                let v=self.vm_get_prop(other.clone(),key_value(&key))?;
                if !matches!(v,Value::Undefined){return Ok(PropOutcome::Value(v));}
                let wrapper=match other{
                    Value::String(_)|Value::Utf16String(_)=>"String",
                    Value::Int(_)|Value::Float(_)|Value::Number(_)=>"Number",
                    Value::Bool(_)=>"Boolean",
                    _=>return Ok(PropOutcome::Value(v)),
                };
                let proto=self.builtin_proto_for(wrapper);
                self.get_prop_or_accessor_object(proto,&key,other.clone())
            },""",1)
s=s[:a]+c+s[b:];p.write_text(s)
p=Path("src/vm/ops_objects.rs");s=p.read_text()
a=s.index("    pub fn vm_object_get_own_property_descriptor(")
b=s.index("        if let Value::BuiltinMethod { method, .. }=&obj {",a)
s=s[:b]+"""        if matches!(obj,Value::String(_)|Value::Utf16String(_)){
            if let Some(d)=crate::runtime::string::string_exotic_descriptor(&obj,&crate::vm::helpers::prop_key_name(&key)){
                let ds=self.heap.create_shape("PropertyDescriptor".into(),vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],
                    vec![crate::vm::helpers::dynamic_field_type();4],0,crate::ir::types::ElemKind::PackedObject);
                let r=self.heap.allocate(ds,4);
                heap_get_mut(&mut self.heap,r)?.fields=vec![d.value.unwrap_or(Value::Undefined),Value::Bool(false),Value::Bool(d.enumerable.unwrap_or(false)),Value::Bool(false)];
                return Ok(Value::Object(r));
            }
        }
"""+s[b:]
p.write_text(s)
