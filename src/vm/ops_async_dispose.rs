//! %AsyncIteratorPrototype%[@@asyncDispose] implemented with Promise jobs.
//! The returned Promise is created before any user callback runs. Observable
//! return getters/calls are resumed through the real VM's reaction frames.
use crate::reference::interpreter::Value;
use crate::vm::bytecode::BytecodeModule;
use crate::vm::ops_async::BuiltinOutcome;
use crate::vm::ops_classes::PropOutcome;
use crate::vm::interpreter::{Interpreter,PromiseJob};
use crate::vm::helpers::{heap_get,heap_get_mut};

impl Interpreter {
    fn vm_async_dispose_marker(cell:Value,kind:&str)->Value{
        Value::BuiltinMethod{receiver:Box::new(cell),method:format!("AsyncDisposeInternal.{kind}")}
    }
    fn vm_async_dispose_state(&self,cell:&Value)->Result<(Value,Value),String>{
        let Value::Object(o)=cell else{return Err("AsyncDispose: invalid state".into());};
        let h=heap_get(&self.heap,*o)?;
        if h.fields.len()!=2{return Err("AsyncDispose: invalid state size".into());}
        Ok((h.fields[0].clone(),h.fields[1].clone()))
    }
    pub(crate) fn vm_async_dispose_start(&mut self,receiver:Value)->Result<BuiltinOutcome,String>{
        let promise=self.vm_pending_promise()?;
        let shape=self.heap.create_shape("AsyncDisposeState".into(),vec![
            "«receiver»".into(),"«promise»".into()],
            vec![crate::vm::helpers::dynamic_field_type();2],0,
            crate::vm::helpers::object_elem_kind());
        let o=self.heap.allocate(shape,2);
        heap_get_mut(&mut self.heap,o)?.fields=vec![receiver,promise.clone()];
        let cell=Value::Object(o);
        let source=self.make_promise(Value::Undefined)?;
        self.vm_queue_promise_job(PromiseJob{
            source,target:Value::Undefined,
            fulfill:Self::vm_async_dispose_marker(cell,"start"),
            reject:Value::Undefined,finally:false,adopt:false,thenable:false,
            restore:None,await_frame:None,
        })?;
        Ok(BuiltinOutcome::Direct(promise))
    }
    fn vm_async_dispose_reject(&mut self,cell:Value,reason:Value)->Result<(),String>{
        let (_,promise)=self.vm_async_dispose_state(&cell)?;
        self.active_promise_job.take();
        self.vm_settle_job_promise(promise,true,reason)
    }
    fn vm_async_dispose_reject_diag(&mut self,cell:Value,error:String)->Result<(),String>{
        let (kind,message)=crate::vm::helpers::js_exception(&error)
            .ok_or_else(||error.clone())?;
        let reason=self.vm_make_error(kind,message)?;
        self.vm_async_dispose_reject(cell,reason)
    }
    fn vm_async_dispose_fulfill(&mut self,cell:Value)->Result<(),String>{
        let (_,promise)=self.vm_async_dispose_state(&cell)?;
        self.active_promise_job.take();
        self.vm_settle_job_promise(promise,false,Value::Undefined)
    }
    fn vm_async_dispose_resolve_return(&mut self,cell:Value,result:Value)->Result<(),String>{
        let (_,promise)=self.vm_async_dispose_state(&cell)?;
        let native=self.vm_promise_completion(&result)?.is_some();
        let source=if native{result.clone()}else{self.vm_pending_promise()?};
        self.vm_queue_promise_job(PromiseJob{
            source:source.clone(),target:promise,
            fulfill:Self::vm_async_dispose_marker(cell,"await"),
            reject:Value::Undefined,finally:false,adopt:false,thenable:false,
            restore:None,await_frame:None,
        })?;
        self.active_promise_job.take();
        if !native{self.vm_resolve_async_return(source,result)?;}
        Ok(())
    }
    pub(crate) fn vm_async_dispose_run_job(&mut self,module:&BytecodeModule,job:PromiseJob,
        rejected:bool,value:Value)->Result<(),String>{
        let Value::BuiltinMethod{receiver,method}=&job.fulfill else{
            return Err("AsyncDispose: invalid promise job".into());
        };
        let cell=(**receiver).clone();let kind=method.clone();
        if kind=="AsyncDisposeInternal.await"{
            let (_,promise)=self.vm_async_dispose_state(&cell)?;
            return self.vm_settle_job_promise(promise,rejected,if rejected{value}else{Value::Undefined});
        }
        self.active_promise_job=Some(job);
        if kind!="AsyncDisposeInternal.start"{
            return Err("AsyncDispose: invalid job stage".into());
        }
        let (iter,_)=self.vm_async_dispose_state(&cell)?;
        match self.vm_get_prop_or_accessor(iter,Value::String("return".into())){
            Ok(PropOutcome::Value(m))=>self.vm_async_dispose_invoke(module,cell,m),
            Ok(PropOutcome::Getter(f,recv))=>{
                if let Some(job)=self.active_promise_job.as_mut(){
                    job.fulfill=Self::vm_async_dispose_marker(cell.clone(),"getter");
                }
                self.vm_async_dispose_guest(module,cell,f,recv,Vec::new(),true)
            }
            Err(e)=>self.vm_async_dispose_reject_diag(cell,e),
        }
    }
    fn vm_async_dispose_guest(&mut self,module:&BytecodeModule,cell:Value,
        fun:Value,recv:Value,args:Vec<Value>,getting:bool)->Result<(),String>{
        match self.call_function_value(module,fun,recv,args){
            Ok(BuiltinOutcome::Pushed)=>Ok(()),
            Ok(BuiltinOutcome::Direct(v))=>{
                if getting{self.vm_async_dispose_invoke(module,cell,v)}
                else{self.vm_async_dispose_resolve_return(cell,v)}
            }
            Ok(BuiltinOutcome::Raise(reason))=>self.vm_async_dispose_reject(cell,reason),
            Err(e)=>self.vm_async_dispose_reject_diag(cell,e),
        }
    }
    fn vm_async_dispose_invoke(&mut self,module:&BytecodeModule,cell:Value,method:Value)
        ->Result<(),String>{
        if matches!(method,Value::Undefined|Value::Null){return self.vm_async_dispose_fulfill(cell);}
        if !self.reflect_callable(&method){
            let reason=self.vm_make_error("TypeError","AsyncIterator return method is not callable")?;
            return self.vm_async_dispose_reject(cell,reason);
        }
        let (iter,_)=self.vm_async_dispose_state(&cell)?;
        if let Some(job)=self.active_promise_job.as_mut(){
            job.fulfill=Self::vm_async_dispose_marker(cell.clone(),"return");
        }
        self.vm_async_dispose_guest(module,cell,method,iter,Vec::new(),false)
    }
    pub(crate) fn vm_async_dispose_guest_finish(&mut self,module:&BytecodeModule,
        job:PromiseJob,rejected:bool,value:Value)->Result<(),String>{
        let Value::BuiltinMethod{receiver,method}=&job.fulfill else{
            return Err("AsyncDispose: missing guest marker".into());
        };
        let cell=(**receiver).clone();let stage=method.clone();
        self.active_promise_job=Some(job);
        if rejected{return self.vm_async_dispose_reject(cell,value);}
        match stage.as_str(){
            "AsyncDisposeInternal.getter"=>self.vm_async_dispose_invoke(module,cell,value),
            "AsyncDisposeInternal.return"=>self.vm_async_dispose_resolve_return(cell,value),
            _=>Err("AsyncDispose: invalid guest resume".into()),
        }
    }
}

