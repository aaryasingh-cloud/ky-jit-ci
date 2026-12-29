//! Array.fromAsync: Promise-job-driven, lazy input consumption.
//!
//! State is a canonical heap object rooted through queued/active PromiseJob
//! BuiltinMethod receivers. No shadow Rust table or AST interpreter fallback.
//! Each guest getter/call can suspend and resumes through the normal VM
//! Promise job completion machinery.
use crate::reference::interpreter::{Value,ObjectRef};
use crate::vm::bytecode::BytecodeModule;
use crate::vm::helpers::{heap_get,heap_get_mut,set_proto_link};
use crate::vm::ops_async::BuiltinOutcome;
use crate::vm::ops_classes::PropOutcome;
use crate::vm::interpreter::{Interpreter,PromiseJob};

#[derive(Clone,Debug)]
struct AsyncFromState {
    input:Value,
    mapper:Value,
    this_arg:Value,
    promise:Value,
    output:Value,
    iter:Value,
    next:Value,
    record:Value,
    current:Value,
    error:Value,
    index:usize,
    length:usize,
    mode:String,
    phase:u8,
}
impl AsyncFromState {
    fn fields(&self)->Vec<Value>{
        vec![
            self.input.clone(),self.mapper.clone(),self.this_arg.clone(),self.promise.clone(),
            self.output.clone(),self.iter.clone(),self.next.clone(),self.record.clone(),
            self.current.clone(),self.error.clone(),Value::Number(self.index as f64),
            Value::Number(self.length as f64),Value::String(self.mode.clone().into()),
            Value::Int(self.phase as i32),
        ]
    }
    fn from_fields(fields:&[Value])->Result<Self,String>{
        if fields.len()!=14{return Err("Array.fromAsync invalid state layout".into());}
        let number=|i:usize|->Result<usize,String>{
            let n=crate::vm::helpers::as_f64(&fields[i])?;
            if !n.is_finite()||n<0.||n>1_000_000.||n.fract()!=0. {
                return Err("Array.fromAsync state index corrupted".into());
            }
            Ok(n as usize)
        };
        let Value::String(mode)=&fields[12] else{return Err("Array.fromAsync state mode missing".into());};
        let Value::Int(phase)=fields[13] else{return Err("Array.fromAsync state phase missing".into());};
        Ok(Self{
            input:fields[0].clone(),mapper:fields[1].clone(),this_arg:fields[2].clone(),
            promise:fields[3].clone(),output:fields[4].clone(),iter:fields[5].clone(),
            next:fields[6].clone(),record:fields[7].clone(),current:fields[8].clone(),
            error:fields[9].clone(),index:number(10)?,length:number(11)?,
            mode:mode.to_string(),phase:phase as u8
        })
    }
}
impl Interpreter {
    fn vm_from_async_state(&self,cell:&Value)->Result<AsyncFromState,String>{
        let Value::Object(o)=cell else{return Err("Array.fromAsync state is not object".into());};
        AsyncFromState::from_fields(&heap_get(&self.heap,*o)?.fields)
    }
    fn vm_from_async_save(&mut self,cell:&Value,s:&AsyncFromState)->Result<(),String>{
        let Value::Object(o)=cell else{return Err("Array.fromAsync state is not object".into());};
        heap_get_mut(&mut self.heap,*o)?.fields=s.fields();
        Ok(())
    }
    fn vm_from_async_marker(cell:Value,method:&str)->Value{
        Value::BuiltinMethod{receiver:Box::new(cell),method:format!("ArrayAsyncInternal.{method}")}
    }
    fn vm_from_async_queue(&mut self,cell:Value,source:Value,method:&str)->Result<(),String>{
        self.vm_queue_promise_job(PromiseJob{
            source,target:Value::Undefined,fulfill:Self::vm_from_async_marker(cell,method),
            reject:Value::Undefined,finally:false,adopt:false,thenable:false,
            restore:None,await_frame:None,
        })
    }
    pub(crate) fn vm_array_from_async_start(&mut self,module:&BytecodeModule,
        args:Vec<Value>)->Result<BuiltinOutcome,String>{
        let input=args.first().cloned().unwrap_or(Value::Undefined);
        // An async function executes its synchronous prefix *before*
        // returning its Promise. Array.fromAsync on an unmodified native
        // Array must acquire the first iterator step now, not defer that
        // step to the next queued microtask: mutation of array[0] just
        // after this call cannot change the first observed value.
        //
        // Only prime when both iteration methods are known standard
        // native properties. A guest iterator/getter may suspend and
        // cannot be entered from this direct-return builtin callsite.
        let prime_native_array=if let Value::Object(o)=&input{
            if self.active_promise_job.is_none() &&
                crate::vm::helpers::is_array(&self.heap,*o){
                let async_key=Value::Symbol(
                    crate::runtime::symbol::well_known_symbol("asyncIterator").unwrap());
                let sync_key=Value::Symbol(crate::vm::ops_iter::SYMBOL_ITERATOR);
                let mut standard=matches!(self.vm_get_prop_or_accessor(input.clone(),async_key),
                    Ok(PropOutcome::Value(Value::Undefined)));
                if standard{
                    standard=matches!(self.vm_get_prop_or_accessor(input.clone(),sync_key),
                        Ok(PropOutcome::Value(Value::BuiltinMethod{method,..}))
                            if method=="ArrayProto.values");
                }
                // The primed step runs INSIDE this builtin call, so its first
                // await resolves here too: an object-valued element would need
                // a `then` read (a getter, or a Proxy `get` trap), whose frame
                // `finish_call` would resume by delivering the result to the
                // caller's register — one this builtin has already answered
                // with the returned promise. Such inputs take the ordinary
                // queued path instead; a primitive element cannot suspend.
                standard && matches!(
                    crate::vm::helpers::heap_get(&self.heap,*o).ok()
                        .and_then(|h|h.fields.first().cloned()),
                    None|Some(Value::Undefined)|Some(Value::TdzSentinel)|Some(Value::Null)
                        |Some(Value::Bool(_))|Some(Value::Int(_))|Some(Value::Float(_))
                        |Some(Value::Number(_))|Some(Value::String(_))
                        |Some(Value::Utf16String(_))|Some(Value::Symbol(_)))
            }else{false}
        }else{false};
        let mapper=args.get(1).cloned().unwrap_or(Value::Undefined);
        let this_arg=args.get(2).cloned().unwrap_or(Value::Undefined);
        let promise=self.vm_pending_promise()?;
        if !matches!(mapper,Value::Undefined)&&!self.reflect_callable(&mapper){
            // node/V8 words this as a call on a non-callable (`5 is not a
            // function`), describing the value without running guest code.
            let described=match &mapper{
                Value::Int(i)=>format!("{i}"),
                Value::Float(f)|Value::Number(f)=>crate::runtime::number::js_number_to_string(*f),
                Value::Bool(b)=>format!("{b}"),
                Value::Null=>"null".to_string(),
                Value::String(t)=>t.as_str().to_string(),
                Value::Utf16String(t)=>String::from_utf16_lossy(t),
                Value::Symbol(_)=>self.render_val(&mapper),
                _=>"#<Object>".to_string(),
            };
            let e=self.vm_make_error("TypeError",&format!("{described} is not a function"))?;
            self.vm_settle_job_promise(promise.clone(),true,e)?;
            return Ok(BuiltinOutcome::Direct(promise));
        }
        if matches!(input,Value::Null|Value::Undefined){
            // V8: the `@@asyncIterator` read fails on the nullish value.
            let word=if matches!(input,Value::Null){"null"}else{"undefined"};
            let msg=format!(
                "Cannot read properties of {word} (reading 'Symbol(Symbol.asyncIterator)')");
            let e=self.vm_make_error("TypeError",&msg)?;
            self.vm_settle_job_promise(promise.clone(),true,e)?;
            return Ok(BuiltinOutcome::Direct(promise));
        }
        let output=self.make_array_value(Vec::new());
        let s=AsyncFromState{
            input,mapper,this_arg,promise:promise.clone(),output,iter:Value::Undefined,
            next:Value::Undefined,record:Value::Undefined,current:Value::Undefined,
            error:Value::Undefined,index:0,length:0,mode:String::new(),phase:0
        };
        let names=(0..14).map(|i|format!("«state{i}»")).collect();
        let shape=self.heap.create_shape("ArrayFromAsyncState".into(),names,
            vec![crate::vm::helpers::dynamic_field_type();14],0,
            crate::vm::helpers::object_elem_kind());
        let cell=Value::Object(self.heap.allocate(shape,14));
        self.vm_from_async_save(&cell,&s)?;
        let tick=self.make_promise(Value::Undefined)?;
        if prime_native_array{
            // Equivalent to running the first Promise reaction step,
            // but with no guest frames: ArrayProto.values and
            // ArrayIterator.next are native direct-dispatch builtins.
            // Once Await is reached, vm_from_async_await queues the
            // continuation in the ordinary Promise job machinery.
            self.active_promise_job=Some(PromiseJob{
                source:tick,target:Value::Undefined,
                fulfill:Self::vm_from_async_marker(cell.clone(),"start"),
                reject:Value::Undefined,finally:false,adopt:false,
                thenable:false,restore:None,await_frame:None
            });
            self.vm_array_async_drive(module,cell,false,None)?;
        }else{
            self.vm_from_async_queue(cell,tick,"start")?;
        }
        Ok(BuiltinOutcome::Direct(promise))
    }
    pub(crate) fn vm_array_async_job(&mut self,module:&BytecodeModule,job:PromiseJob,
        rejected:bool,value:Value)->Result<(),String>{
        let Value::BuiltinMethod{receiver,method}=&job.fulfill else{
            return Err("Array.fromAsync invalid Promise job".into());
        };
        let cell=(**receiver).clone();
        let step=method.clone();
        self.active_promise_job=Some(job);
        if step=="ArrayAsyncInternal.start"{
            self.vm_array_async_drive(module,cell,false,None)
        }else if step=="ArrayAsyncInternal.await"{
            self.vm_array_async_drive(module,cell,rejected,Some(value))
        }else{
            Err("Array.fromAsync unexpected job kind".into())
        }
    }
    pub(crate) fn vm_array_async_guest_complete(&mut self,module:&BytecodeModule,
        job:PromiseJob,rejected:bool,value:Value)->Result<(),String>{
        let Value::BuiltinMethod{receiver,method}=&job.fulfill else{
            return Err("Array.fromAsync guest completion missing marker".into());
        };
        if method!="ArrayAsyncInternal.guest"{
            return Err("Array.fromAsync invalid guest completion marker".into());
        }
        let cell=(**receiver).clone();
        let mut resume=job;
        resume.fulfill=Self::vm_from_async_marker(cell.clone(),"resume");
        self.active_promise_job=Some(resume);
        self.vm_array_async_drive(module,cell,rejected,Some(value))
    }
    fn vm_from_async_finish(&mut self,s:AsyncFromState,rejected:bool,value:Value)
        ->Result<(),String>{
        self.active_promise_job.take();
        self.vm_settle_job_promise(s.promise,rejected,value)
    }
    /// Deliver the answer of a frame-free Proxy `[[Get]]` (see
    /// `ops_async`'s `ProxyGetState` machine) back to the drive.
    ///
    /// `ok` carries the read's completion: the property value, or the value
    /// the `[[Get]]` threw with. The drive's own error handling (`get!`'s
    /// `Err` arm) decides whether the iterator must be closed, using the
    /// phase the read was started from, so the phases are the same.
    pub(crate) fn vm_array_async_read_resume(&mut self,module:&BytecodeModule,
        cell:Value,ok:bool,value:Value)->Result<(),String>{
        if ok{
            // The drive's parking discipline expects an active job carrying
            // its own marker; restore it before re-entering.
            self.active_promise_job=Some(PromiseJob{
                source:Value::Undefined,target:Value::Undefined,
                fulfill:Self::vm_from_async_marker(cell.clone(),"guest"),
                reject:Value::Undefined,finally:false,adopt:false,thenable:false,
                restore:None,await_frame:None});
            return self.vm_array_async_drive(module,cell,false,Some(value));
        }
        let s=self.vm_from_async_state(&cell)?;
        if (40..=43).contains(&s.phase){
            let original=s.error.clone();
            return self.vm_from_async_finish(s,true,original);
        }
        let close=matches!(s.phase,22|23|25);
        self.vm_from_async_error(module,cell,s,value,close)
    }
    fn vm_from_async_error(&mut self,module:&BytecodeModule,cell:Value,
        mut s:AsyncFromState,reason:Value,should_close:bool)->Result<(),String>{
        if should_close && !matches!(s.iter,Value::Undefined) &&
            !matches!(s.mode.as_str(),"arraylike") {
            s.error=reason;s.phase=40;
            self.vm_from_async_save(&cell,&s)?;
            return self.vm_array_async_drive(module,cell,false,None);
        }
        self.vm_from_async_finish(s,true,reason)
    }
    fn vm_from_async_await(&mut self,cell:Value,s:&AsyncFromState,value:Value)
        ->Result<(),String>{
        self.vm_from_async_save(&cell,s)?;
        let already_promise=self.vm_promise_completion(&value)?.is_some();
        let source=if already_promise{
            value.clone()
        }else{
            self.vm_pending_promise()?
        };
        self.vm_from_async_queue(cell,source.clone(),"await")?;
        self.active_promise_job.take();
        if !already_promise{
            self.vm_resolve_async_return(source,value)?;
        }
        Ok(())
    }
    // Only this method controls guest calls and awaited values. The promise
    // that Array.fromAsync returned is never substituted with the callback's
    // return value or with an intermediate iterator promise.
    fn vm_array_async_drive(&mut self,module:&BytecodeModule,cell:Value,
        rejected:bool,mut received:Option<Value>)->Result<(),String>{
        let mut s=self.vm_from_async_state(&cell)?;
        if rejected {
            let reason=received.take().ok_or("rejected Array.fromAsync job without reason")?;
            if matches!(s.phase,42|43) {
                let original=s.error.clone();
                return self.vm_from_async_finish(s,true,original);
            }
            let close=matches!(s.phase,20|23|25);
            return self.vm_from_async_error(module,cell,s,reason,close);
        }
        macro_rules! guest {($func:expr,$receiver:expr,$args:expr,$phase:expr)=>{{
            s.phase=$phase;
            self.vm_from_async_save(&cell,&s)?;
            let job=self.active_promise_job.as_mut().ok_or("Array.fromAsync lacks active job")?;
            job.fulfill=Self::vm_from_async_marker(cell.clone(),"guest");
            match self.call_function_value(module,$func,$receiver,$args){
                Ok(BuiltinOutcome::Pushed)=>return Ok(()),
                Ok(BuiltinOutcome::Direct(v))=>{
                    let job=self.active_promise_job.as_mut().ok_or("Array.fromAsync direct guest lost job")?;
                    job.fulfill=Self::vm_from_async_marker(cell.clone(),"resume");
                    received=Some(v);continue;
                }
                Ok(BuiltinOutcome::Raise(e))=>{
                    if (40..=43).contains(&s.phase){
                        let original=s.error.clone();
                        return self.vm_from_async_finish(s,true,original);
                    }
                    return self.vm_from_async_error(module,cell,s,e,$phase==23);
                }
                Err(e)=>{
                    if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                        let error=self.vm_make_error(kind,msg)?;
                        if (40..=43).contains(&s.phase){
                            let original=s.error.clone();
                            return self.vm_from_async_finish(s,true,original);
                        }
                        return self.vm_from_async_error(module,cell,s,error,$phase==23);
                    }
                    return Err(e);
                }
            }
        }};}
        macro_rules! get {($receiver:expr,$key:expr,$phase:expr)=>{{
            let receiver=$receiver;let key=$key;
            if self.vm_is_proxy(&receiver){
                // A Proxy `[[Get]]` is a guest `get` trap, so it must run
                // exactly once through the engine's resumable `[[Get]]`. This
                // drive runs from a Promise job with NO bytecode frame below
                // it, so the read parks on the active job (`ops_async`'s
                // `ProxyGetState` machine) instead of a ReflectContinuation.
                // Before this, the synchronous walk answered the Proxy's own
                // `«proxyTarget»/«proxyHandler»` slots, so no trap ran at all.
                s.phase=$phase;
                self.vm_from_async_save(&cell,&s)?;
                match self.proxy_get_start(module,receiver.clone(),key.clone(),"fromAsync",
                    [cell.clone(),Value::Undefined,Value::Undefined,Value::Undefined],[false;2]){
                    Ok(crate::vm::ops_async::PgOutcome::Value(v))=>{received=Some(v);continue;}
                    Ok(crate::vm::ops_async::PgOutcome::Parked)=>return Ok(()),
                    Ok(crate::vm::ops_async::PgOutcome::Raise(reason))=>{
                        if (40..=43).contains(&s.phase){
                            let original=s.error.clone();
                            return self.vm_from_async_finish(s,true,original);
                        }
                        let close=matches!(s.phase,22|23|25);
                        return self.vm_from_async_error(module,cell,s,reason,close);
                    }
                    Err(e)=>{
                        if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                            let error=self.vm_make_error(kind,msg)?;
                            if (40..=43).contains(&s.phase){
                                let original=s.error.clone();
                                return self.vm_from_async_finish(s,true,original);
                            }
                            let close=matches!(s.phase,22|23|25);
                            return self.vm_from_async_error(module,cell,s,error,close);
                        }
                        return Err(e);
                    }
                }
            }
            match self.vm_get_prop_or_accessor(receiver,key){
                Ok(PropOutcome::Value(v))=>{s.phase=$phase;received=Some(v);continue;}
                Ok(PropOutcome::Getter(f,this_arg))=>guest!(f,this_arg,Vec::new(),$phase),
                Err(e)=>{
                    if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                        let error=self.vm_make_error(kind,msg)?;
                        if (40..=43).contains(&s.phase){
                            let original=s.error.clone();
                            return self.vm_from_async_finish(s,true,original);
                        }
                        let close=matches!(s.phase,22|23|25);
                        return self.vm_from_async_error(module,cell,s,error,close);
                    }
                    return Err(e);
                }
            }
        }};}
        loop {
            match s.phase {
                0=>{
                    let input=s.input.clone();
                    get!(input,Value::Symbol(crate::runtime::symbol::well_known_symbol("asyncIterator").unwrap()),1);
                }
                1=>{
                    let method=received.take().ok_or("Array.fromAsync asyncIterator missing")?;
                    if !matches!(method,Value::Null|Value::Undefined){
                        if !self.reflect_callable(&method){
                            let e=self.vm_make_error("TypeError",
                                "Array.fromAsync requires that the property of the first argument, \
items[Symbol.asyncIterator], when exists, be a function")?;
                            return self.vm_from_async_error(module,cell,s,e,false);
                        }
                        s.mode="async".into();
                        let input=s.input.clone();guest!(method,input,Vec::new(),3);
                    }
                    s.phase=2;continue;
                }
                2=>{
                    let input=s.input.clone();
                    get!(input,Value::Symbol(crate::vm::ops_iter::SYMBOL_ITERATOR),11);
                }
                11=>{
                    let method=received.take().ok_or("Array.fromAsync iterator method missing")?;
                    if matches!(method,Value::Null|Value::Undefined){
                        s.mode="arraylike".into();s.phase=12;continue;
                    }
                    if !self.reflect_callable(&method){
                        let e=self.vm_make_error("TypeError",
                            "Array.fromAsync requires that the property of the first argument, \
items[Symbol.iterator], when exists, be a function")?;
                        return self.vm_from_async_error(module,cell,s,e,false);
                    }
                    // A Proxy input whose `@@iterator` is the pristine
                    // `%Array.prototype.values%` is iterated HERE instead of
                    // through the `ArrayIterator` record `values()` would
                    // return: that record's `next` is a synchronous reader and
                    // this drive has no frame to park its Proxy `get` trap on
                    // (`ops_iter::array_iterator_step_lane` declines when the
                    // frame stack is empty), so the elements would never be
                    // read. The observable effects are identical — ES
                    // §23.1.5.2.1 reads `length` and then the element on EVERY
                    // step, through the proxy — and the record is never
                    // reachable from guest code here.
                    let pristine_values=matches!(&method,Value::BuiltinMethod{method,..}
                        if match crate::vm::realms::split_realm_builtin(method)
                            {Some((_,base))=>base,None=>method.as_str()}=="ArrayProto.values");
                    if pristine_values && self.vm_is_proxy(&s.input) {
                        s.mode="proxyarray".into();s.phase=30;continue;
                    }
                    s.mode="sync".into();
                    let input=s.input.clone();guest!(method,input,Vec::new(),3);
                }
                3=>{
                    let iter=received.take().ok_or("Array.fromAsync missing iterator")?;
                    if !self.reflect_object(&iter){
                        let e=self.vm_make_error("TypeError",
                            "Result of the Symbol.iterator method is not an object")?;
                        return self.vm_from_async_error(module,cell,s,e,false);
                    }
                    s.iter=iter;s.phase=4;continue;
                }
                4=>{
                    let iter=s.iter.clone();get!(iter,Value::String("next".into()),15);
                }
                15=>{
                    s.next=received.take().ok_or("Array.fromAsync next getter missing")?;
                    s.phase=5;continue;
                }
                5=>{
                    if !self.reflect_callable(&s.next){
                        let e=self.vm_make_error("TypeError","Array.fromAsync next is not callable")?;
                        return self.vm_from_async_error(module,cell,s,e,false);
                    }
                    let method=s.next.clone();let this=s.iter.clone();
                    guest!(method,this,Vec::new(),6);
                }
                6=>{
                    let res=received.take().ok_or("Array.fromAsync next result missing")?;
                    if s.mode=="async"{
                        s.phase=7;
                        return self.vm_from_async_await(cell,&s,res);
                    }
                    received=Some(res);s.phase=8;continue;
                }
                7=>{
                    s.phase=8;continue;
                }
                8=>{
                    let result=received.take().ok_or("Array.fromAsync iterator result missing")?;
                    if !self.reflect_object(&result){
                        let e=self.vm_make_error("TypeError","Array.fromAsync next result is not an object")?;
                        return self.vm_from_async_error(module,cell,s,e,false);
                    }
                    s.record=result.clone();
                    get!(result,Value::String("done".into()),9);
                }
                9=>{
                    let done=received.take().ok_or("Array.fromAsync done getter missing")?;
                    if crate::vm::helpers::to_boolean_heap(&self.heap,&done){
                        let output=s.output.clone();
                        return self.vm_from_async_finish(s,false,output);
                    }
                    let result=s.record.clone();
                    get!(result,Value::String("value".into()),10);
                }
                10=>{
                    let value=received.take().ok_or("Array.fromAsync value missing")?;
                    if s.mode=="async" {
                        s.current=value;s.phase=22;continue;
                    }
                    s.phase=20;
                    return self.vm_from_async_await(cell,&s,value);
                }
                12=>{
                    let input=s.input.clone();
                    get!(input,Value::String("length".into()),13);
                }
                13=>{
                    let length=received.take().ok_or("Array.fromAsync arraylike length missing")?;
                    let n=match crate::runtime::coercion::primitive_to_number(&length){
                        Some(Ok(n))=>n,Some(Err(_))=>0.,
                        None=>{
                            let e=self.vm_make_error("TypeError","arraylike length needs ToPrimitive")?;
                            return self.vm_from_async_error(module,cell,s,e,false);
                        }
                    };
                    if n.is_nan()||n<=0.{s.length=0;}
                    else if n>1_000_000.{
                        let e=self.vm_make_error("RangeError","Array.fromAsync length exceeds VM allocation limit")?;
                        return self.vm_from_async_error(module,cell,s,e,false);
                    }else{s.length=n.floor() as usize;}
                    s.phase=17;continue;
                }
                17=>{
                    if s.index>=s.length{
                        let output=s.output.clone();
                        return self.vm_from_async_finish(s,false,output);
                    }
                    let obj=s.input.clone();
                    let key=Value::String(s.index.to_string().into());
                    get!(obj,key,18);
                }
                18=>{
                    let val=received.take().ok_or("Array.fromAsync arraylike value missing")?;
                    s.phase=20;return self.vm_from_async_await(cell,&s,val);
                }
                20=>{
                    s.current=received.take().ok_or("Array.fromAsync awaited input missing")?;
                    s.phase=22;continue;
                }
                22=>{
                    if matches!(s.mapper,Value::Undefined){
                        s.phase=25;received=Some(s.current.clone());continue;
                    }
                    let func=s.mapper.clone();let this=s.this_arg.clone();
                    let input=s.current.clone();
                    let idx=Value::Number(s.index as f64);
                    guest!(func,this,vec![input,idx],23);
                }
                23=>{
                    let mapped=received.take().ok_or("Array.fromAsync mapper result missing")?;
                    s.phase=25;
                    return self.vm_from_async_await(cell,&s,mapped);
                }
                25=>{
                    let val=received.take().ok_or("Array.fromAsync mapped value missing")?;
                    if s.index>=1_000_000{
                        let e=self.vm_make_error("RangeError","Array.fromAsync result too large")?;
                        return self.vm_from_async_error(module,cell,s,e,true);
                    }
                    let output=s.output.clone();
                    let index=Value::Int(s.index as i32);
                    if let Err(e)=self.vm_set_prop(output,index,val){
                        if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                            let reason=self.vm_make_error(kind,msg)?;
                            return self.vm_from_async_error(module,cell,s,reason,true);
                        }
                        return Err(e);
                    }
                    s.index+=1;
                    s.phase=match s.mode.as_str(){"arraylike"=>17,"proxyarray"=>30,_=>5};
                    continue;
                }
                // ── Proxy input stepped by this drive (`mode=="proxyarray"`):
                //    ES §23.1.5.2.1 in its own order, one `[[Get]]` per read.
                //    `length` is re-read on EVERY step, exactly like
                //    `%ArrayIteratorPrototype%.next`, so a shrinking or
                //    growing proxy array stops/continues where node does.
                30=>{
                    let input=s.input.clone();
                    get!(input,Value::String("length".into()),31);
                }
                31=>{
                    let length=received.take().ok_or("Array.fromAsync proxy length missing")?;
                    let n=match crate::runtime::coercion::primitive_to_number(&length){
                        Some(Ok(n))=>n,Some(Err(_))=>0.,
                        None=>{
                            let e=self.vm_make_error("TypeError","length needs ToPrimitive")?;
                            return self.vm_from_async_error(module,cell,s,e,false);
                        }
                    };
                    if n.is_nan()||n<=0.{s.length=0;}
                    else if n>1_000_000.{
                        let e=self.vm_make_error("RangeError","Array.fromAsync length exceeds VM allocation limit")?;
                        return self.vm_from_async_error(module,cell,s,e,false);
                    }else{s.length=n.floor() as usize;}
                    if s.index>=s.length{
                        let output=s.output.clone();
                        return self.vm_from_async_finish(s,false,output);
                    }
                    let input=s.input.clone();
                    let key=Value::String(s.index.to_string().into());
                    get!(input,key,32);
                }
                32=>{
                    let value=received.take().ok_or("Array.fromAsync proxy element missing")?;
                    s.phase=20;
                    return self.vm_from_async_await(cell,&s,value);
                }
                40=>{
                    let iter=s.iter.clone();
                    if matches!(iter,Value::Undefined){
                        let reason=s.error.clone();return self.vm_from_async_finish(s,true,reason);
                    }
                    get!(iter,Value::String("return".into()),41);
                }
                41=>{
                    let ret=received.take().ok_or("Array.fromAsync return getter missing")?;
                    if matches!(ret,Value::Null|Value::Undefined){
                        let reason=s.error.clone();return self.vm_from_async_finish(s,true,reason);
                    }
                    if !self.reflect_callable(&ret){
                        let reason=s.error.clone();return self.vm_from_async_finish(s,true,reason);
                    }
                    let iter=s.iter.clone();guest!(ret,iter,Vec::new(),42);
                }
                42=>{
                    let val=received.take().ok_or("Array.fromAsync return result missing")?;
                    s.phase=43;
                    return self.vm_from_async_await(cell,&s,val);
                }
                43=>{
                    let reason=s.error.clone();
                    return self.vm_from_async_finish(s,true,reason);
                }
                _=>return Err("Array.fromAsync invalid continuation phase".into()),
            }
        }
    }
}

