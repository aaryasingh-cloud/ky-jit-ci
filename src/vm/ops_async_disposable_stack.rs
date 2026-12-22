//! Register-VM-native AsyncDisposableStack with Promise-job continuations.
//! Resource and continuation values remain in the VM's traced heap. Every
//! guest callback and every Await is run via the existing VM job scheduler.
use crate::reference::interpreter::{ObjectRef,Value};
use crate::vm::helpers::{heap_get,heap_get_mut,set_proto_link};
use crate::vm::interpreter::{Interpreter,PromiseJob,RetPromise};
use crate::vm::ops_async::BuiltinOutcome;
use crate::vm::ops_classes::PropOutcome;
use crate::vm::bytecode::BytecodeModule;

impl Interpreter {
    pub(crate) fn vm_async_stack_proto(&mut self) -> ObjectRef {
        if let Some(o)=self.builtin_protos.get("AsyncDisposableStack"){return *o;}
        let parent=self.object_prototype();
        let native=|method:&str|Value::BuiltinMethod{
            receiver:Box::new(Value::Null),method:method.into()
        };
        let dispose=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("asyncDispose").unwrap());
        let tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").unwrap());
        let keys=vec!["constructor".into(),"«get»disposed".into(),
            dispose.clone(),tag.clone(),"use".into(),"adopt".into(),
            "defer".into(),"move".into(),"disposeAsync".into()];
        let values=vec![native("AsyncDisposableStack"),
            native("AsyncDisposableStackProto.get disposed"),
            native("AsyncDisposableStackProto.disposeAsync"),
            Value::String("AsyncDisposableStack".into()),
            native("AsyncDisposableStackProto.use"),
            native("AsyncDisposableStackProto.adopt"),
            native("AsyncDisposableStackProto.defer"),
            native("AsyncDisposableStackProto.move"),
            native("AsyncDisposableStackProto.disposeAsync")];
        let shape=self.heap.create_shape("AsyncDisposableStackPrototype".into(),keys,
            vec![crate::vm::helpers::dynamic_field_type();values.len()],
            0,crate::vm::helpers::object_elem_kind());
        let o=self.heap.allocate(shape,values.len());
        let h=heap_get_mut(&mut self.heap,o).expect("new async stack prototype");
        h.fields=values;set_proto_link(h,Some(parent));
        for key in ["constructor",&dispose,"use","adopt","defer","move","disposeAsync"]{
            self.property_attrs.insert((o.0,key.into()),(true,false,true));
        }
        self.property_attrs.insert((o.0,"disposed".into()),(false,false,true));
        self.property_attrs.insert((o.0,tag),(false,false,true));
        self.builtin_protos.insert("AsyncDisposableStack".into(),o);
        o
    }

    /// [[DisposableState]] + records array, both stored in traced heap slots.
    pub(crate) fn vm_async_stack_construct(&mut self) -> Result<Value,String>{
        let proto=self.vm_async_stack_proto();
        let records=self.make_array_value(Vec::new());
        let fields=vec![Value::Bool(false),records];
        let shape=self.heap.create_shape("AsyncDisposableStack".into(),
            vec!["«disposed»".into(),"«records»".into()],
            vec![crate::vm::helpers::dynamic_field_type();2],
            0,crate::vm::helpers::object_elem_kind());
        let o=self.heap.allocate(shape,2);
        let h=heap_get_mut(&mut self.heap,o)?;
        h.fields=fields;set_proto_link(h,Some(proto));
        Ok(Value::Object(o))
    }

    fn vm_async_stack_brand(&self,receiver:&Value)->Result<ObjectRef,String>{
        let Value::Object(o)=receiver else {
            return Err("TypeError: incompatible AsyncDisposableStack receiver".into());
        };
        let h=heap_get(&self.heap,*o)?;
        let sh=self.heap.get_shape(h.shape_id).ok_or("missing AsyncDisposableStack shape")?;
        if sh.name!="AsyncDisposableStack" || h.fields.len()!=2 {
            return Err("TypeError: incompatible AsyncDisposableStack receiver".into());
        }
        Ok(*o)
    }

    fn vm_async_stack_disposed(&self,o:ObjectRef)->Result<bool,String>{
        Ok(heap_get(&self.heap,o)?.fields[0]==Value::Bool(true))
    }

    /// Each record has [[ResourceValue]], [[DisposeMethod]], [[Arguments]],
    /// [[Hint]] and whether an Await checkpoint is required.
    fn vm_async_stack_record(&mut self,o:ObjectRef,method:Value,
        receiver:Value,arg:Option<Value>,await_result:bool)->Result<(),String>{
        let fields=vec![method,receiver,arg.clone().unwrap_or(Value::Undefined),
            Value::Bool(arg.is_some()),Value::Bool(await_result)];
        let shape=self.heap.create_shape("AsyncDisposableRecord".into(),
            vec!["«method»".into(),"«receiver»".into(),"«argument»".into(),
                "«hasArgument»".into(),"«awaitResult»".into()],
            vec![crate::vm::helpers::dynamic_field_type();5],0,
            crate::vm::helpers::object_elem_kind());
        let r=self.heap.allocate(shape,5);
        heap_get_mut(&mut self.heap,r)?.fields=fields;
        let arr=heap_get(&self.heap,o)?.fields[1].clone();
        self.vm_array_push_multi(arr,vec![Value::Object(r)])?;
        Ok(())
    }

    /// Stage 0 is Symbol.asyncDispose; stage 1 is Symbol.dispose fallback.
    /// Call user getters with an actual VM frame; never inspect them through
    /// an unobservable/raw heap read.
    fn vm_async_stack_get_use(&mut self,module:&BytecodeModule,
        stack:Value,resource:Value,stage:u8)->Result<BuiltinOutcome,String>{
        let symbol=crate::runtime::symbol::well_known_symbol(
            if stage==0{"asyncDispose"}else{"dispose"}).unwrap();
        match self.vm_get_prop_or_accessor(resource.clone(),Value::Symbol(symbol))? {
            PropOutcome::Value(method)=>self.vm_async_stack_resume_use(module,stack,resource,stage,method),
            PropOutcome::Getter(fun,recv)=>{
                match self.call_function_value(module,fun,recv,Vec::new())?{
                    BuiltinOutcome::Pushed=>{
                        self.frames.last_mut().ok_or("missing AsyncDisposableStack getter frame")?
                            .ret_promise=Some(RetPromise::AsyncStackUse{stack,resource,stage});
                        Ok(BuiltinOutcome::Pushed)
                    }
                    BuiltinOutcome::Direct(method)=>self.vm_async_stack_resume_use(module,stack,resource,stage,method),
                    BuiltinOutcome::Raise(reason)=>Ok(BuiltinOutcome::Raise(reason)),
                }
            }
        }
    }

    pub(crate) fn vm_async_stack_resume_use(&mut self,module:&BytecodeModule,
        stack:Value,resource:Value,stage:u8,method:Value)
        ->Result<BuiltinOutcome,String>{
        let o=self.vm_async_stack_brand(&stack)?;
        if matches!(method,Value::Undefined|Value::Null) && stage==0 {
            return self.vm_async_stack_get_use(module,stack,resource,1);
        }
        if !self.reflect_callable(&method){
            return Err("TypeError: missing or non-callable async disposer".into());
        }
        self.vm_async_stack_record(o,method,resource.clone(),None,stage==0)?;
        Ok(BuiltinOutcome::Direct(resource))
    }

    fn vm_async_stack_use(&mut self,module:&BytecodeModule,
        stack:Value,resource:Value)->Result<BuiltinOutcome,String>{
        let o=self.vm_async_stack_brand(&stack)?;
        if self.vm_async_stack_disposed(o)?{
            return Err("ReferenceError: AsyncDisposableStack already disposed".into());
        }
        if matches!(resource,Value::Null|Value::Undefined){
            // Explicit await is required even for nullish resources.
            self.vm_async_stack_record(o,Value::Undefined,Value::Undefined,None,true)?;
            return Ok(BuiltinOutcome::Direct(resource));
        }
        if !matches!(resource,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
            return Err("TypeError: async resource must be object".into());
        }
        self.vm_async_stack_get_use(module,stack,resource,0)
    }

    fn vm_async_stack_pop(&mut self,o:ObjectRef)->Result<Option<(Value,Value,Vec<Value>,bool)>,String>{
        let Value::Object(array)=heap_get(&self.heap,o)?.fields[1].clone() else {
            return Err("invalid AsyncDisposableStack record array".into());
        };
        // Consume before calling user code, ensuring reentry cannot repeat it.
        let item=heap_get_mut(&mut self.heap,array)?.fields.pop();
        let Some(Value::Object(ro))=item else{return Ok(None)};
        let f=heap_get(&self.heap,ro)?.fields.clone();
        if f.len()!=5{return Err("invalid async disposal record".into());}
        let args=if f[3]==Value::Bool(true){vec![f[2].clone()]}else{Vec::new()};
        Ok(Some((f[0].clone(),f[1].clone(),args,f[4]==Value::Bool(true))))
    }

    /// [[State]]: stack, capability Promise, current error, hasError, awaitReturn.
    fn vm_async_stack_state(&self,cell:&Value)->Result<(Value,Value),String>{
        let Value::Object(o)=cell else{return Err("invalid async stack continuation".into())};
        let h=heap_get(&self.heap,*o)?;
        if h.fields.len()!=5{return Err("invalid async stack continuation fields".into())}
        Ok((h.fields[0].clone(),h.fields[1].clone()))
    }
    fn vm_async_stack_marker(cell:Value,stage:&str)->Value{
        Value::BuiltinMethod{receiver:Box::new(cell),
            method:format!("AsyncStackInternal.{stage}")}
    }

    fn vm_async_stack_enqueue(&mut self,cell:Value,stage:&str,
        source:Value)->Result<(),String>{
        let marker=Self::vm_async_stack_marker(cell,stage);
        self.vm_queue_promise_job(PromiseJob{
            source,target:Value::Undefined,fulfill:marker,
            reject:Value::Undefined,finally:false,adopt:false,thenable:false,
            restore:None,await_frame:None
        })
    }

    fn vm_async_stack_error(&mut self,cell:&Value,reason:Value)->Result<(),String>{
        let Value::Object(o)=cell else{return Err("missing async stack state".into())};
        let (previous,has_previous)={
            let h=heap_get(&self.heap,*o)?;
            (h.fields[2].clone(),h.fields[3]==Value::Bool(true))
        };
        let error=if has_previous{
            self.vm_construct_suppressed_error(&[reason,previous])?
        }else{reason};
        let h=heap_get_mut(&mut self.heap,*o)?;
        h.fields[2]=error;h.fields[3]=Value::Bool(true);
        Ok(())
    }

    fn vm_async_stack_finish(&mut self,cell:Value)->Result<(),String>{
        let Value::Object(o)=&cell else{return Err("bad async stack state".into())};
        let (promise,error,failed)={
            let h=heap_get(&self.heap,*o)?;
            (h.fields[1].clone(),h.fields[2].clone(),h.fields[3]==Value::Bool(true))
        };
        self.vm_settle_job_promise(promise,failed,if failed{error}else{Value::Undefined})
    }

    fn vm_async_stack_queue_await(&mut self,cell:Value,value:Value)->Result<(),String>{
        let source=self.vm_pending_promise()?;
        self.vm_async_stack_enqueue(cell,"await",source.clone())?;
        self.vm_resolve_async_return(source,value)
    }

    fn vm_async_stack_next(&mut self,module:&BytecodeModule,cell:Value)
        ->Result<(),String>{
        let (stack,_)=self.vm_async_stack_state(&cell)?;
        let o=self.vm_async_stack_brand(&stack)?;
        loop {
            let Some((method,receiver,args,await_result))=self.vm_async_stack_pop(o)? else {
                return self.vm_async_stack_finish(cell);
            };
            if matches!(method,Value::Undefined){
                return self.vm_async_stack_queue_await(cell,Value::Undefined);
            }
            let Value::Object(state)=&cell else{unreachable!()};
            heap_get_mut(&mut self.heap,*state)?.fields[4]=Value::Bool(await_result);
            let mut job=PromiseJob{
                source:Value::Undefined,target:Value::Undefined,
                fulfill:Self::vm_async_stack_marker(cell.clone(),"guest"),
                reject:Value::Undefined,finally:false,adopt:false,thenable:false,
                restore:None,await_frame:None
            };
            match self.call_function_value(module,method,receiver,args){
                Ok(BuiltinOutcome::Direct(value))=>{
                    // A sync disposer result is discarded, but its
                    // async-dispose checkpoint still awaits undefined.
                    return self.vm_async_stack_queue_await(
                        cell,if await_result{value}else{Value::Undefined});
                }
                Ok(BuiltinOutcome::Raise(reason))=>{
                    self.vm_async_stack_error(&cell,reason)?;
                }
                Ok(BuiltinOutcome::Pushed)=>{
                    self.active_promise_job=Some(job);
                    return Ok(());
                }
                Err(e)=>{
                    if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                        let reason=self.vm_make_error(kind,msg)?;
                        self.vm_async_stack_error(&cell,reason)?;
                    }else{return Err(e);}
                }
            }
            // A throwing disposer must not prevent later disposal.
            // For ordinary synchronous results we await before continuing.
            job.fulfill=Value::Undefined;
        }
    }

    pub(crate) fn vm_async_stack_run_job(&mut self,module:&BytecodeModule,
        job:PromiseJob,rejected:bool,value:Value)->Result<(),String>{
        let Value::BuiltinMethod{receiver,method}=&job.fulfill else{
            return Err("invalid async stack job marker".into());
        };
        let cell=(**receiver).clone();
        match method.as_str(){
            "AsyncStackInternal.step"=>self.vm_async_stack_next(module,cell),
            "AsyncStackInternal.await"=>{
                if rejected{self.vm_async_stack_error(&cell,value)?;}
                self.vm_async_stack_next(module,cell)
            }
            _=>Err("invalid async stack job stage".into())
        }
    }

    /// Guest disposer completed on an actual VM frame, with its PromiseJob
    /// serving as a GC root until completion or exception.
    pub(crate) fn vm_async_stack_guest_finish(&mut self,module:&BytecodeModule,
        job:PromiseJob,rejected:bool,value:Value)->Result<(),String>{
        let Value::BuiltinMethod{receiver,method}=&job.fulfill else{
            return Err("invalid async stack guest marker".into())
        };
        if method!="AsyncStackInternal.guest"{
            return Err("invalid async stack guest stage".into())
        }
        let cell=(**receiver).clone();
        if rejected{
            self.vm_async_stack_error(&cell,value)?;
            return self.vm_async_stack_next(module,cell);
        }
        let Value::Object(o)=&cell else{return Err("invalid async stack guest state".into())};
        let await_result=heap_get(&self.heap,*o)?.fields[4]==Value::Bool(true);
        self.vm_async_stack_queue_await(cell,if await_result{value}else{Value::Undefined})
    }

    pub(crate) fn vm_async_stack_builtin(&mut self,module:&BytecodeModule,
        method:&str,stack:Value,args:Vec<Value>)->Result<BuiltinOutcome,String>{
        let op=method.strip_prefix("AsyncDisposableStackProto.")
            .ok_or("invalid AsyncDisposableStack builtin method")?;
        // AsyncDispose always returns a Promise even on incompatible receivers,
        // unlike other brand-checked prototype methods.
        if op=="disposeAsync"{
            let promise=self.vm_pending_promise()?;
            let o=match self.vm_async_stack_brand(&stack){
                Ok(o)=>o,
                Err(_)=>{
                    let reason=self.vm_make_error("TypeError","invalid AsyncDisposableStack receiver")?;
                    self.vm_settle_job_promise(promise.clone(),true,reason)?;
                    return Ok(BuiltinOutcome::Direct(promise));
                }
            };
            if self.vm_async_stack_disposed(o)?{
                self.vm_settle_job_promise(promise.clone(),false,Value::Undefined)?;
                return Ok(BuiltinOutcome::Direct(promise));
            }
            heap_get_mut(&mut self.heap,o)?.fields[0]=Value::Bool(true);
            let fields=vec![stack,promise.clone(),Value::Undefined,
                Value::Bool(false),Value::Bool(false)];
            let shape=self.heap.create_shape("AsyncDisposableState".into(),
                vec!["«stack»".into(),"«promise»".into(),"«error»".into(),
                    "«hasError»".into(),"«awaitResult»".into()],
                vec![crate::vm::helpers::dynamic_field_type();5],0,
                crate::vm::helpers::object_elem_kind());
            let o=self.heap.allocate(shape,5);
            heap_get_mut(&mut self.heap,o)?.fields=fields;
            // Empty capabilities resolve immediately: waiting for an extra
            // synthetic Promise job would reorder Promise reactions.
            // A nullish top record creates one Await checkpoint right now,
            // not a separate "start" checkpoint plus an Await checkpoint.
            // Real user callbacks keep the dedicated detached job path:
            // guest frames must not overwrite the parked call-site result.
            let stack_value=heap_get(&self.heap,o)?.fields[0].clone();
            let stack_obj=self.vm_async_stack_brand(&stack_value)?;
            let list=heap_get(&self.heap,stack_obj)?.fields[1].clone();
            let Value::Object(records)=list else{return Err("invalid async stack record array".into())};
            let top=heap_get(&self.heap,records)?.fields.last().cloned();
            if top.is_none() {
                self.vm_settle_job_promise(promise.clone(),false,Value::Undefined)?;
                return Ok(BuiltinOutcome::Direct(promise));
            }
            let nullish=if let Some(Value::Object(top_obj))=top {
                matches!(heap_get(&self.heap,top_obj)?.fields.first(),Some(Value::Undefined))
            }else{false};
            if nullish{
                self.vm_async_stack_next(module,Value::Object(o))?;
            }else{
                let start=self.make_promise(Value::Undefined)?;
                self.vm_async_stack_enqueue(Value::Object(o),"step",start)?;
            }
            return Ok(BuiltinOutcome::Direct(promise));
        }
        let o=self.vm_async_stack_brand(&stack)?;
        if op=="get disposed"{
            return Ok(BuiltinOutcome::Direct(Value::Bool(self.vm_async_stack_disposed(o)?)));
        }
        if self.vm_async_stack_disposed(o)?{
            return Err("ReferenceError: AsyncDisposableStack already disposed".into());
        }
        let first=args.first().cloned().unwrap_or(Value::Undefined);
        match op {
            "use"=>self.vm_async_stack_use(module,stack,first),
            "adopt"=>{
                let method=args.get(1).cloned().unwrap_or(Value::Undefined);
                if !self.reflect_callable(&method){
                    return Err("TypeError: async disposer is not callable".into());
                }
                self.vm_async_stack_record(o,method,Value::Undefined,Some(first.clone()),true)?;
                Ok(BuiltinOutcome::Direct(first))
            }
            "defer"=>{
                if !self.reflect_callable(&first){
                    return Err("TypeError: async disposer is not callable".into());
                }
                self.vm_async_stack_record(o,first,Value::Undefined,None,true)?;
                Ok(BuiltinOutcome::Direct(Value::Undefined))
            }
            "move"=>{
                let target=self.vm_async_stack_construct()?;
                let records=heap_get(&self.heap,o)?.fields[1].clone();
                let Value::Object(dest)=target else{unreachable!()};
                heap_get_mut(&mut self.heap,dest)?.fields[1]=records;
                let empty=self.make_array_value(Vec::new());
                let h=heap_get_mut(&mut self.heap,o)?;
                h.fields[0]=Value::Bool(true);
                h.fields[1]=empty;
                Ok(BuiltinOutcome::Direct(target))
            }
            _=>Err("TypeError: unknown AsyncDisposableStack method".into())
        }
    }
}
