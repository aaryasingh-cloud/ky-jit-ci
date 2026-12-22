//! Explicit resource management. Resources are recorded in acquisition
//! order, consumed in reverse order, and removed before invoking user code.
//! Async disposal awaits each result before processing the next resource.
use super::{Interpreter,Value,ObjectRef,well_known_symbol,symbol_key,ExecResult};
use crate::ir::types::ElemKind;
use crate::vm::helpers::set_proto_link;
use super::promises::Capability;
#[derive(Clone)]
pub(super) struct ResourceRecord{pub(super) receiver:Value,pub(super) method:Value,pub(super) args:Vec<Value>,pub(super) await_result:bool,pub(super) await_step:bool}
pub(super) struct DisposalState{resources:Vec<ResourceRecord>,error:Option<Value>,cap:Capability,needs_await:bool,has_awaited:bool}
impl Interpreter{
    fn disposal_native(m:&str,receiver:Value)->Value{Value::BuiltinMethod{receiver:Box::new(receiver),method:m.into()}}
    pub(super) fn disposal_proto(&mut self,name:&str)->ObjectRef{
        if let Some(p)=self.builtin_protos.get(name){return *p;}
        let async_=name=="AsyncDisposableStack";
        let dispose=if async_{"disposeAsync"}else{"dispose"};
        let sym=symbol_key(well_known_symbol(if async_{"asyncDispose"}else{"dispose"}).unwrap_or(0));
        let tag=symbol_key(well_known_symbol("toStringTag").unwrap_or(0));
        let mut keys=vec!["constructor".into(),"«get»disposed".into(),sym.clone(),tag.clone()];
        let mut vals=vec![Self::disposal_native(name,Value::Null),Self::disposal_native(&format!("{name}Proto.get disposed"),Value::Null),Self::disposal_native(&format!("{name}Proto.{dispose}"),Value::Null),Value::String(name.into())];
        for m in ["use","adopt","defer","move",dispose]{keys.push(m.into());vals.push(Self::disposal_native(&format!("{name}Proto.{m}"),Value::Null));}
        let shape=self.heap.create_shape(format!("{name}Prototype"),keys.clone(),vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,vals.len());self.heap.get_mut(o).fields=vals;
        for k in keys{
            let key=k.strip_prefix("«get»").unwrap_or(&k).to_string();
            self.property_attrs.insert((o.0,key.clone()),(key!="disposed"&&key!=tag,false,true));
        }
        self.builtin_protos.insert(name.into(),o);
        let p=self.object_prototype();set_proto_link(self.heap.get_mut(o),Some(p));o
    }
    pub(super) fn disposal_construct(&mut self,name:&str)->Value{
        let shape=self.heap.create_shape(name.into(),vec!["«disposed»".into()],vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,1);self.heap.get_mut(o).fields[0]=Value::Bool(false);
        let p=self.disposal_proto(name);set_proto_link(self.heap.get_mut(o),Some(p));
        self.disposal_resources.insert(o.0,Vec::new());Value::Object(o)
    }
    pub(super) fn disposal_construct_into(&mut self,name:&str,o:ObjectRef)->Value{
        let shape=self.heap.create_shape(name.into(),vec!["«disposed»".into()],vec![],0,ElemKind::PackedObject);
        let obj=self.heap.get_mut(o);obj.shape_id=shape;obj.fields=vec![Value::Bool(false)];
        self.disposal_resources.insert(o.0,Vec::new());Value::Object(o)
    }
    fn disposal_error(&mut self,e:String)->Value{
        self.pending_exception.take().unwrap_or_else(||self.make_error_from_msg(&e))
    }
    fn disposal_suppress(&mut self,new:Value,old:Option<Value>)->Value{
        let Some(old)=old else{return new;};
        self.suppressed_error(new,old,None).expect("internal SuppressedError construction")
    }
    pub(super) fn suppressed_error(&mut self,error:Value,suppressed:Value,message:Option<&Value>)->Result<Value,String>{
        let mut keys=vec!["error".into(),"suppressed".into()];let mut vals=vec![error,suppressed];
        if let Some(v)=message.filter(|v|!matches!(v,Value::Undefined)){
            keys.push("message".into());vals.push(Value::String(self.js_string_conversion(v)?.into()));
        }
        let shape=self.heap.create_shape("SuppressedError".into(),keys.clone(),vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,vals.len());self.heap.get_mut(o).fields=vals;
        let p=self.builtin_proto_for("SuppressedError");set_proto_link(self.heap.get_mut(o),Some(p));
        for k in keys{self.property_attrs.insert((o.0,k),(true,false,true));}
        Ok(Value::Object(o))
    }
    pub(super) fn disposal_method(&mut self,receiver:Value,name:&str,m:&str,args:Vec<Value>)->Result<Value,String>{
        let async_=name=="AsyncDisposableStack";
        let valid=matches!(&receiver,Value::Object(o) if self.shape_name(*o).as_deref()==Some(name)&&self.disposal_resources.contains_key(&o.0));
        if !valid{
            if m=="disposeAsync"{
                let cap=self.promise_capability_new(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Promise".into()})?;
                let e=self.make_type_error("incompatible AsyncDisposableStack receiver");self.call(cap.reject,vec![e])?;return Ok(cap.promise);
            }
            return Err("TypeError: incompatible disposable stack receiver".into());
        }
        let Value::Object(o)=receiver else{unreachable!()};
        let disposed=self.heap.get(o).fields[0]==Value::Bool(true);
        if m=="get disposed"{return Ok(Value::Bool(disposed));}
        if m=="dispose"||m=="disposeAsync"{
            self.heap.get_mut(o).fields[0]=Value::Bool(true);
            let mut resources=std::mem::take(self.disposal_resources.get_mut(&o.0).unwrap());
            if async_{
                let ctor=Self::disposal_native("Promise",Value::Null);
                let cap=self.promise_capability_new(ctor)?;
                let out=cap.promise.clone();
                let shape=self.heap.create_shape("AsyncDisposalState".into(),vec![],vec![],0,ElemKind::PackedObject);
                let state=self.heap.allocate(shape,0);
                self.disposal_states.insert(state.0,DisposalState{resources,error:None,cap,needs_await:false,has_awaited:false});
                self.disposal_async_step(state,None)?;
                return Ok(out);
            }
            let mut error=None;
            while let Some(r)=resources.pop(){
                if matches!(r.method,Value::Undefined){continue;}
                if let Err(e)=self.call_scoped(r.method,r.args,Some(r.receiver)){
                    let e=self.disposal_error(e);error=Some(self.disposal_suppress(e,error));
                }
            }
            if let Some(e)=error{let msg=self.uncaught_err(&e);self.pending_exception=Some(e);return Err(msg);}
            return Ok(Value::Undefined);
        }
        if disposed{return Err("ReferenceError: disposable stack already disposed".into());}
        if m=="move"{
            let out=self.disposal_construct(name);
            let Value::Object(new)=out else{unreachable!()};
            let records=std::mem::take(self.disposal_resources.get_mut(&o.0).unwrap());
            self.disposal_resources.insert(new.0,records);self.heap.get_mut(o).fields[0]=Value::Bool(true);
            return Ok(out);
        }
        let value=args.first().cloned().unwrap_or(Value::Undefined);
        let record=match m{
            "use"=>{
                if matches!(value,Value::Undefined|Value::Null){
                    if !async_{return Ok(value);}
                    ResourceRecord{receiver:Value::Undefined,method:Value::Undefined,args:vec![],await_result:false,await_step:true}
                }else{
                    if !self.property_is_object(&value){return Err("TypeError: resource must be object".into());}
                    let mut await_result=async_;
                    let mut f=self.get_prop(value.clone(),Value::Symbol(well_known_symbol(if async_{"asyncDispose"}else{"dispose"}).unwrap_or(0)))?;
                    if async_&&matches!(f,Value::Null|Value::Undefined){
                        f=self.get_prop(value.clone(),Value::Symbol(well_known_symbol("dispose").unwrap_or(0)))?;await_result=false;
                    }
                    if !self.is_callable(&f){return Err("TypeError: disposal method not callable".into());}
                    ResourceRecord{receiver:value.clone(),method:f,args:vec![],await_result,await_step:async_}
                }
            }
            "adopt"=>{
                let f=args.get(1).cloned().unwrap_or(Value::Undefined);
                if !self.is_callable(&f){return Err("TypeError: disposer not callable".into());}
                ResourceRecord{receiver:Value::Undefined,method:f,args:vec![value.clone()],await_result:async_,await_step:async_}
            }
            "defer"=>{
                if !self.is_callable(&value){return Err("TypeError: disposer not callable".into());}
                ResourceRecord{receiver:Value::Undefined,method:value.clone(),args:vec![],await_result:async_,await_step:async_}
            }
            _=>return Err("TypeError: unknown disposable stack method".into())
        };
        self.disposal_resources.get_mut(&o.0).unwrap().push(record);
        Ok(if m=="defer"{Value::Undefined}else{value})
    }
    /// `AddDisposableResource` + `InitializeBinding` for a `using` /
    /// `await using` declaration bound in the CURRENT environment: evaluate
    /// nothing here (the caller evaluated the initializer), record the
    /// resource on the current env's disposal stack, then bind the name
    /// (which a `LexicalHoist` put in TDZ). null/undefined record no
    /// resource; a non-object value or a missing/non-callable dispose
    /// method is a TypeError. For `await using`, `Symbol.asyncDispose` is
    /// preferred with `Symbol.dispose` as fallback, and the disposal
    /// result is awaited.
    pub(super) fn bind_using(&mut self,name:&str,value:Value,is_async:bool)->Result<(),String>{
        if !matches!(value,Value::Null|Value::Undefined){
            if !self.property_is_object(&value){
                return Err("TypeError: `using` declaration value must be an object or null/undefined".into());
            }
            let mut method=self.get_prop(value.clone(),Value::Symbol(well_known_symbol(if is_async{"asyncDispose"}else{"dispose"}).unwrap_or(0)))?;
            let mut await_result=is_async;
            if is_async&&matches!(method,Value::Null|Value::Undefined){
                method=self.get_prop(value.clone(),Value::Symbol(well_known_symbol("dispose").unwrap_or(0)))?;
                await_result=false;
            }
            if !self.is_callable(&method){
                return Err(if is_async{"TypeError: Symbol.asyncDispose/Symbol.dispose is not callable".into()}else{"TypeError: Symbol.dispose is not callable".into()});
            }
            self.envs[self.current_env].dispose.push(ResourceRecord{receiver:value.clone(),method,args:vec![],await_result,await_step:is_async});
        }else if is_async{
            self.envs[self.current_env].dispose.push(ResourceRecord{receiver:Value::Undefined,method:Value::Undefined,args:vec![],await_result:false,await_step:true});
        }
        self.envs[self.current_env].vars.insert(name.to_string(),value);
        Ok(())
    }

    /// `DisposeResources` for the environment `env`: dispose its recorded
    /// resources in reverse order and merge the outcome with the scope's
    /// exit `completion`. A disposal error during a throw completion becomes
    /// a `SuppressedError` (error = the new disposal error, suppressed = the
    /// in-flight one); during any other completion it replaces the
    /// completion with a throw.
    pub(super) fn dispose_env(&mut self,env:usize,completion:Result<ExecResult,String>)->Result<ExecResult,String>{
        let resources=std::mem::take(&mut self.envs[env].dispose);
        if resources.is_empty(){return completion;}
        // Normalize an Err completion into a Throw completion so the merge
        // below can combine it with a disposal error (the enclosing handler
        // converts Err→Throw anyway; this keeps the original error value).
        let completion=match completion{
            Err(e)=>{
                let v=match self.pending_exception.take(){
                    Some(v)=>v,
                    None=>self.make_error_from_msg(&e),
                };
                Ok(ExecResult::Throw(v))
            }
            other=>other,
        };
        // DisposeResources: walk the stack in reverse; each disposal error
        // merges with the in-flight completion — if that is a throw, the
        // result is SuppressedError { error: <new disposal error>,
        // suppressed: <in-flight value> }; otherwise the disposal error
        // replaces the completion with a throw.
        let mut completion=completion;
        for r in resources.into_iter().rev(){
            if matches!(r.method,Value::Undefined){continue;}
            let result=self.call_scoped(r.method.clone(),r.args.clone(),Some(r.receiver.clone()));
            let result=match result{
                Ok(v)=>if r.await_result{self.await_value(v)}else{Ok(v)},
                Err(e)=>Err(e),
            };
            if let Err(e)=result{
                let e=self.disposal_error(e);
                completion=match completion{
                    Ok(ExecResult::Throw(v))=>Ok(ExecResult::Throw(self.disposal_suppress(e,Some(v)))),
                    _=>Ok(ExecResult::Throw(e)),
                };
            }
        }
        if let Ok(ExecResult::Throw(v))=&completion{self.pending_exception=Some(v.clone());}
        completion
    }

    pub(super) fn disposal_async_step(&mut self,state:ObjectRef,error:Option<Value>)->Result<Value,String>{
        let Some(mut s)=self.disposal_states.remove(&state.0)else{return Ok(Value::Undefined);};
        if let Some(e)=error{s.error=Some(self.disposal_suppress(e,s.error));}
        loop{
            let result=if let Some(r)=s.resources.pop(){
                if matches!(r.method,Value::Undefined){
                    if r.await_step{s.needs_await=true;}
                    continue;
                }
                if !r.await_step&&s.needs_await&&!s.has_awaited{
                    s.needs_await=false;s.resources.push(r);Value::Undefined
                }else{
                    let result=self.call_scoped(r.method,r.args,Some(r.receiver));
                    let result=match result{
                        Ok(v)=>if r.await_result{v}else{Value::Undefined},
                        Err(e)=>{
                            let e=self.disposal_error(e);s.error=Some(self.disposal_suppress(e,s.error));
                            if r.await_step&&!r.await_result{Value::Undefined}else{continue;}
                        }
                    };
                    if !r.await_step{continue;}
                    s.has_awaited=true;result
                }
            }else if s.needs_await&&!s.has_awaited{
                s.has_awaited=true;Value::Undefined
            }else{break;};
            self.disposal_states.insert(state.0,s);
            let yes=Self::disposal_native("DisposalInternal.fulfill",Value::Object(state));
            let no=Self::disposal_native("DisposalInternal.reject",Value::Object(state));
            match self.promise_await_intrinsic(result,yes,no){
                Ok(())=>return Ok(Value::Undefined),
                Err(e)=>{let e=self.disposal_error(e);s=self.disposal_states.remove(&state.0).unwrap();s.error=Some(self.disposal_suppress(e,s.error));}
            }
        }
        if let Some(e)=s.error{self.call(s.cap.reject,vec![e])?;}else{self.call(s.cap.resolve,vec![Value::Undefined])?;}
        Ok(Value::Undefined)
    }
}
