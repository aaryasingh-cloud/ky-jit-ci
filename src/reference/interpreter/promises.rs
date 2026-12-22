//! Promise jobs, resolving functions and capabilities. Reactions are queued
//! rather than executed inside then(); resolving functions share a once cell.
use super::{Interpreter,Value,ObjectRef,well_known_symbol,ARRAY_ELEM_CAP};
use crate::ir::types::ElemKind;
#[derive(Clone)]
pub(super) struct Capability {pub promise:Value,pub resolve:Value,pub reject:Value}
#[derive(Clone)]
pub(super) struct Reaction {fulfill:Value,reject:Value,cap:Capability}
pub(super) enum PromiseJob {Reaction(Reaction,bool,Value),Thenable(ObjectRef,Value,Value),ModuleImport(ObjectRef,std::path::PathBuf,String,super::module_runtime::ImportPhase,super::module_runtime::ModuleKind)}
impl Interpreter {
    fn promise_native(name:&str,recv:Value)->Value{Value::BuiltinMethod{receiver:Box::new(recv),method:name.into()}}
    fn promise_ctor_value()->Value{Self::promise_native("Promise",Value::Null)}
    fn promise_is_native(&self,v:&Value)->bool{matches!(v,Value::Object(o) if self.shape_name(*o).as_deref()==Some("Promise"))}
    fn promise_cell(&mut self,name:&str,fields:Vec<Value>)->ObjectRef{
        let keys=(0..fields.len()).map(|i|format!("«slot{i}»")).collect();
        let shape=self.heap.create_shape(name.into(),keys,vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,fields.len());self.heap.get_mut(o).fields=fields;o
    }
    pub(super) fn promise_pending(&mut self)->ObjectRef{
        let shape=self.heap.create_shape("Promise".into(),vec!["«state»".into(),"«value»".into()],vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,2);self.heap.get_mut(o).fields=vec![Value::String("pending".into()),Value::Undefined];
        let p=self.builtin_proto_for("Promise");crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(p));o
    }
    fn promise_pair(&mut self,p:ObjectRef)->(Value,Value){
        let cell=Value::Object(self.promise_cell("PromiseResolveCell",vec![Value::Object(p),Value::Bool(false)]));
        (Self::promise_native("PromiseInternal.resolve",cell.clone()),Self::promise_native("PromiseInternal.reject",cell))
    }
    fn promise_reason(&mut self,e:String)->Value{self.pending_exception.take().unwrap_or_else(||self.make_error_from_msg(&e))}
    fn promise_settle(&mut self,p:ObjectRef,rejected:bool,v:Value){
        if self.heap.get(p).fields.first()!=Some(&Value::String("pending".into())){return;}
        let f=&mut self.heap.get_mut(p).fields;f[0]=Value::String(if rejected{"rejected"}else{"fulfilled"}.into());f[1]=v.clone();
        if let Some(reactions)=self.promise_reactions.remove(&p.0){
            for r in reactions{self.promise_jobs.push_back(PromiseJob::Reaction(r,rejected,v.clone()));}
        }else if rejected&&self.strict_unhandled_rejections{
            self.unhandled_rejections.insert(p.0,v);
        }
    }
    fn promise_resolve_into(&mut self,p:ObjectRef,v:Value){
        if matches!(v,Value::Object(o) if o==p){let e=self.make_type_error("Promise cannot resolve to itself");self.promise_settle(p,true,e);return;}
        if self.property_is_object(&v){
            let then=match self.get_prop(v.clone(),Value::String("then".into())){Ok(t)=>t,Err(e)=>{let e=self.promise_reason(e);self.promise_settle(p,true,e);return;}};
            if self.is_callable(&then){self.promise_jobs.push_back(PromiseJob::Thenable(p,v,then));return;}
        }
        self.promise_settle(p,false,v)
    }
    pub(super) fn promise_from_completion(&mut self,result:Result<Value,String>)->Value{
        let p=self.promise_pending();
        match result{
            Ok(v)=>self.promise_resolve_into(p,v),
            Err(e)=>{let reason=self.promise_reason(e);self.promise_settle(p,true,reason);}
        }
        Value::Object(p)
    }
    pub(super) fn promise_construct(&mut self,executor:Value)->Result<Value,String>{
        if !self.is_callable(&executor){return Err("TypeError: Promise executor is not callable".into());}
        let p=self.promise_pending();self.promise_construct_into(p,executor)
    }
    pub(super) fn promise_construct_into(&mut self,p:ObjectRef,executor:Value)->Result<Value,String>{
        if !self.is_callable(&executor){return Err("TypeError: Promise executor is not callable".into());}
        let shape=self.heap.create_shape("Promise".into(),vec!["«state»".into(),"«value»".into()],vec![],0,ElemKind::PackedObject);
        let obj=self.heap.get_mut(p);obj.shape_id=shape;obj.fields=vec![Value::String("pending".into()),Value::Undefined];
        let (r,j)=self.promise_pair(p);
        if let Err(e)=self.call_scoped(executor,vec![r,j.clone()],None){let e=self.promise_reason(e);self.call(j,vec![e])?;}
        Ok(Value::Object(p))
    }
    pub(super) fn promise_capability_new(&mut self,c:Value)->Result<Capability,String>{
        if matches!(&c,Value::BuiltinMethod{method,..} if method=="Promise"){
            let p=self.promise_pending();let (resolve,reject)=self.promise_pair(p);
            return Ok(Capability{promise:Value::Object(p),resolve,reject});
        }
        if !self.is_ctor_value(&c){return Err("TypeError: Promise receiver is not a constructor".into());}
        let holder=self.promise_cell("PromiseCapabilityCell",vec![Value::Undefined,Value::Undefined]);
        let exec=Self::promise_native("PromiseInternal.capability",Value::Object(holder));
        let promise=self.construct_value(c,vec![exec])?;
        let f=&self.heap.get(holder).fields;
        if !self.is_callable(&f[0])||!self.is_callable(&f[1]){return Err("TypeError: invalid promise capability".into());}
        Ok(Capability{promise,resolve:f[0].clone(),reject:f[1].clone()})
    }
    fn promise_species(&mut self,p:Value)->Result<Value,String>{
        let c=self.get_prop(p,Value::String("constructor".into()))?;
        if matches!(c,Value::Undefined){return Ok(Self::promise_ctor_value());}
        if !self.property_is_object(&c){return Err("TypeError: promise constructor is not object".into());}
        let s=self.get_prop(c,Value::Symbol(well_known_symbol("species").unwrap_or(0)))?;
        if matches!(s,Value::Null|Value::Undefined){return Ok(Self::promise_ctor_value());}
        if !self.is_ctor_value(&s){return Err("TypeError: invalid promise species".into());}Ok(s)
    }
    fn promise_react(&mut self,p:ObjectRef,rx:Reaction){
        if self.strict_unhandled_rejections{self.unhandled_rejections.remove(&p.0);}
        let f=&self.heap.get(p).fields;
        match f[0]{Value::String(ref s) if s=="pending"=>self.promise_reactions.entry(p.0).or_default().push(rx),
            _=>self.promise_jobs.push_back(PromiseJob::Reaction(rx,f[0]==Value::String("rejected".into()),f[1].clone()))}
    }
    pub(super) fn promise_await_intrinsic(&mut self,v:Value,yes:Value,no:Value)->Result<(),String>{
        let p=self.promise_resolve_constructor(Self::promise_ctor_value(),v)?;
        let Value::Object(p)=p else{return Err("TypeError: invalid intrinsic promise".into());};
        let cap=self.promise_capability_new(Self::promise_ctor_value())?;
        self.promise_react(p,Reaction{fulfill:yes,reject:no,cap});Ok(())
    }
    pub(super) fn promise_enqueue_module(&mut self,base:std::path::PathBuf,spec:String,phase:super::module_runtime::ImportPhase,kind:super::module_runtime::ModuleKind)->Value{
        let p=self.promise_pending();self.promise_jobs.push_back(PromiseJob::ModuleImport(p,base,spec,phase,kind));Value::Object(p)
    }
    // Host policy, checked only at the end of a top-level job checkpoint.
    // A rejection handled by another microtask is not reported prematurely.
    pub(super) fn promise_host_checkpoint(&self)->Result<(),String>{
        if let Some((_,reason))=self.unhandled_rejections.first_key_value(){
            return Err(format!("UnhandledPromiseRejection: {}",self.uncaught_err(reason)));
        }
        Ok(())
    }
    pub(super) fn promise_drain_jobs(&mut self)->Result<(),String>{
        let mut count=0;
        let drain_start=std::time::Instant::now();
        loop {
            self.atomics_expire_waiters()?;
            let Some(job)=self.promise_jobs.pop_front() else {
                if let Some(deadline)=self.atomics_next_deadline(){
                    // Sleep in small slices so a cross-agent notify that wakes
                    // a shared waitAsync waiter is observed promptly instead
                    // of sleeping to the full deadline.
                    let now=std::time::Instant::now();
                    if deadline<=now {continue;}
                    let slice=(deadline-now).min(std::time::Duration::from_millis(5));
                    std::thread::sleep(slice);
                    continue;
                }
                // A pending shared waitAsync waiter with no deadline can
                // still be woken by another agent's notify at any time;
                // poll briefly (bounded) instead of exiting immediately.
                let pending_shared=self.atomic_waiters.iter().any(|w|w.shared.is_some());
                if pending_shared && drain_start.elapsed()<std::time::Duration::from_secs(8) {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    continue;
                }
                break;
            };
            count+=1;if count>ARRAY_ELEM_CAP{return Err("RangeError: promise job limit exceeded".into());}
            match job{
                PromiseJob::ModuleImport(p,base,spec,phase,kind)=>{
                    match self.module_import_job(base,spec,phase,kind){
                        Ok(v)=>self.promise_resolve_into(p,v),
                        Err(e)=>{let reason=self.promise_reason(e);self.promise_settle(p,true,reason);}
                    }
                }
                PromiseJob::Thenable(p,v,then)=>{
                    let (r,j)=self.promise_pair(p);
                    if let Err(e)=self.call_scoped(then,vec![r,j.clone()],Some(v)){let e=self.promise_reason(e);self.call(j,vec![e])?;}
                }
                PromiseJob::Reaction(r,rejected,v)=>{
                    let handler=if rejected{r.reject}else{r.fulfill};
                    if !self.is_callable(&handler){
                        self.call(if rejected{r.cap.reject}else{r.cap.resolve},vec![v])?;
                    }else{
                        match self.call_scoped(handler,vec![v],None){
                            Ok(v)=>{self.call(r.cap.resolve,vec![v])?;}
                            Err(e)=>{let e=self.promise_reason(e);self.call(r.cap.reject,vec![e])?;}
                        }
                    }
                }
            }
        }Ok(())
    }
    pub(super) fn promise_resolve_constructor(&mut self,c:Value,v:Value)->Result<Value,String>{
        if !self.property_is_object(&c){return Err("TypeError: Promise.resolve receiver must be object".into());}
        if self.promise_is_native(&v){
            let constructor=self.get_prop(v.clone(),Value::String("constructor".into()))?;
            if self.same_value(&constructor,&c){return Ok(v);}
        }
        let cap=self.promise_capability_new(c)?;self.call(cap.resolve,vec![v])?;Ok(cap.promise)
    }
    // %AsyncIteratorPrototype%[@@asyncDispose] uses the intrinsic Promise
    // constructor and attaches an internal reaction; it never looks up
    // user-visible .then or @@species on the result promise.
    pub(super) fn async_iterator_dispose(&mut self,receiver:Value)->Result<Value,String>{
        let cap=self.promise_capability_new(Self::promise_ctor_value())?;
        let out=cap.promise.clone();
        let result=(||->Result<Option<ObjectRef>,String>{
            let method=self.get_prop(receiver.clone(),Value::String("return".into()))?;
            if matches!(method,Value::Undefined|Value::Null){return Ok(None);}
            if !self.is_callable(&method){return Err("TypeError: iterator return is not callable".into());}
            let result=self.call_scoped(method,vec![],Some(receiver))?;
            let wrapped=self.promise_resolve_constructor(Self::promise_ctor_value(),result)?;
            let Value::Object(p)=wrapped else{return Err("TypeError: invalid intrinsic promise".into());};
            Ok(Some(p))
        })();
        match result{
            Ok(None)=>{self.call(cap.resolve,vec![Value::Undefined])?;}
            Ok(Some(p))=>self.promise_react(p,Reaction{fulfill:Self::promise_native("PromiseInternal.discard",Value::Null),reject:Value::Undefined,cap}),
            Err(e)=>{let reason=self.promise_reason(e);self.call(cap.reject,vec![reason])?;}
        }
        Ok(out)
    }
    pub(super) fn promise_method(&mut self,recv:Value,m:&str,args:Vec<Value>)->Result<Value,String>{
        let a=args.first().cloned().unwrap_or(Value::Undefined);
        let b=args.get(1).cloned().unwrap_or(Value::Undefined);
        if m=="catch"{let then=self.get_prop(recv.clone(),Value::String("then".into()))?;return self.call_scoped(then,vec![Value::Undefined,a],Some(recv));}
        if m=="finally"{
            if !self.property_is_object(&recv){return Err("TypeError: Promise finally receiver must be object".into());}
            let c=self.promise_species(recv.clone())?;
            let (f,j)=if self.is_callable(&a){
                let cell=Value::Object(self.promise_cell("PromiseFinallyCell",vec![a,c]));
                (Self::promise_native("PromiseInternal.finallyFulfill",cell.clone()),Self::promise_native("PromiseInternal.finallyReject",cell))
            }else{(a.clone(),a)};
            let then=self.get_prop(recv.clone(),Value::String("then".into()))?;
            return self.call_scoped(then,vec![f,j],Some(recv));
        }
        if m=="then"{
            if !self.promise_is_native(&recv){return Err("TypeError: incompatible Promise receiver".into());}
            let Value::Object(p)=recv else{unreachable!()};
            let c=self.promise_species(Value::Object(p))?;let cap=self.promise_capability_new(c)?;
            let out=cap.promise.clone();self.promise_react(p,Reaction{fulfill:a,reject:b,cap});return Ok(out);
        }
        let c=recv;
        if m=="resolve"{return self.promise_resolve_constructor(c,a);}
        let cap=self.promise_capability_new(c.clone())?;
        match m{
            "reject"=>{self.call(cap.reject,vec![a])?;}
            "try"=>{let r=self.call(a,args.into_iter().skip(1).collect());match r{Ok(v)=>{self.call(cap.resolve,vec![v])?;},Err(e)=>{let e=self.promise_reason(e);self.call(cap.reject,vec![e])?;}}}
            "withResolvers"=>return Ok(self.make_object_value(vec![("promise".into(),cap.promise),("resolve".into(),cap.resolve),("reject".into(),cap.reject)])),
            "all"|"allSettled"|"race"|"any"=>{if let Err(e)=self.promise_combinator(c,m,a,&cap){let e=self.promise_reason(e);self.call(cap.reject,vec![e])?;}}
            "allKeyed"|"allSettledKeyed"=>{if let Err(e)=self.promise_keyed(c,m,a,&cap){let e=self.promise_reason(e);self.call(cap.reject,vec![e])?;}}
            _=>return Err("TypeError: unknown Promise method".into())
        }
        Ok(cap.promise)
    }
    fn promise_combinator(&mut self,c:Value,m:&str,input:Value,cap:&Capability)->Result<(),String>{
        let resolve=self.get_prop(c.clone(),Value::String("resolve".into()))?;
        if !self.is_callable(&resolve){return Err("TypeError: Promise.resolve is not callable".into());}
        // GetIterator requires a method, unlike Iterator.from.
        let method=self.get_prop(input.clone(),Value::Symbol(well_known_symbol("iterator").unwrap_or(0)))?;
        if !self.is_callable(&method){return Err("TypeError: input is not iterable".into());}
        let iter=self.call_scoped(method,vec![],Some(input))?;let r=self.iterator_direct(iter)?;
        let values=self.make_array(vec![]);
        let state=self.promise_cell("PromiseCombinator",vec![Value::String(m.into()),values,Value::Number(1.),cap.resolve.clone(),cap.reject.clone()]);
        let mut index=0usize;
        loop{
            let Some(v)=self.iterator_step(&r)?else{break;};
            if index>=ARRAY_ELEM_CAP{return Err(self.iterator_close_error(&r,"RangeError: promise combinator limit".into()));}
            let result=(||->Result<(),String>{
                let p=self.call_scoped(resolve.clone(),vec![v],Some(c.clone()))?;
                let then=self.get_prop(p.clone(),Value::String("then".into()))?;
                let (f,j)=if m=="race"{(cap.resolve.clone(),cap.reject.clone())}else{
                    let array=self.heap.get(state).fields[1].clone();
                    let Value::Object(a)=array else{unreachable!()};self.heap.get_mut(a).fields.push(Value::Undefined);
                    let f=&mut self.heap.get_mut(state).fields;if let Value::Number(n)=f[2]{f[2]=Value::Number(n+1.);}
                    let el=Value::Object(self.promise_cell("PromiseElement",vec![Value::Object(state),Value::Number(index as f64),Value::Bool(false)]));
                    let yes=Self::promise_native("PromiseInternal.elementFulfill",el.clone());
                    let no=Self::promise_native("PromiseInternal.elementReject",el);
                    (if m=="any"{cap.resolve.clone()}else{yes},if m=="all"{cap.reject.clone()}else{no})
                };
                self.call_scoped(then,vec![f,j],Some(p))?;Ok(())
            })();
            if let Err(e)=result{return Err(self.iterator_close_error(&r,e));}
            index+=1;
        }
        if m!="race"{self.promise_combine_count_down(state)?;}
        Ok(())
    }
    fn promise_keyed(&mut self,c:Value,m:&str,input:Value,cap:&Capability)->Result<(),String>{
        if !self.property_is_object(&input){return Err("TypeError: keyed promises must be object".into());}
        let resolve=self.get_prop(c.clone(),Value::String("resolve".into()))?;
        if !self.is_callable(&resolve){return Err("TypeError: Promise.resolve not callable".into());}
        let keys=self.property_own_keys(&input)?;
        let values=self.make_object_value(vec![]);self.property_set_prototype(&values,&Value::Null)?;
        let state=self.promise_cell("PromiseCombinator",vec![Value::String(m.into()),values.clone(),Value::Number(1.),cap.resolve.clone(),cap.reject.clone()]);
        for key in keys{
            if !self.property_current(&input,&key)?.is_some_and(|d|d.enumerable==Some(true)){continue;}
            let value=self.get_prop(input.clone(),key.clone())?;
            // Reserve property order before any user callbacks can settle.
            let desc=super::property_ops::PropertyDesc{value:Some(Value::Undefined),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()};
            self.property_define_normalized(&values,&key,&desc)?;
            let p=self.call_scoped(resolve.clone(),vec![value],Some(c.clone()))?;
            let then=self.get_prop(p.clone(),Value::String("then".into()))?;
            let f=&mut self.heap.get_mut(state).fields;if let Value::Number(n)=f[2]{f[2]=Value::Number(n+1.);}
            let el=Value::Object(self.promise_cell("PromiseElement",vec![Value::Object(state),key,Value::Bool(false)]));
            let yes=Self::promise_native("PromiseInternal.elementFulfill",el.clone());
            let no=if m=="allSettledKeyed"{Self::promise_native("PromiseInternal.elementReject",el)}else{cap.reject.clone()};
            self.call_scoped(then,vec![yes,no],Some(p))?;
        }
        self.promise_combine_count_down(state)
    }
    fn promise_combine_count_down(&mut self,state:ObjectRef)->Result<(),String>{
        let f=&mut self.heap.get_mut(state).fields;
        let n=if let Value::Number(n)=f[2]{n-1.}else{0.};f[2]=Value::Number(n);
        if n!=0.{return Ok(());}
        let f=f.clone();let v=f[1].clone();
        if f[0]==Value::String("any".into()){
            let err=self.make_error_object("AggregateError","All promises were rejected");
            let d=self.make_descriptor(vec![("value",v),("writable",Value::Bool(true)),("configurable",Value::Bool(true))]);
            self.define_property_value(&err,&Value::String("errors".into()),&d)?;
            self.call(f[4].clone(),vec![err])?;
        }else{self.call(f[3].clone(),vec![v])?;}Ok(())
    }
    pub(super) fn promise_internal(&mut self,recv:Value,m:&str,args:Vec<Value>)->Result<Value,String>{
        if m=="discard"{return Ok(Value::Undefined);}
        let Value::Object(o)=recv else{return Err("TypeError: invalid internal Promise function".into());};
        let a=args.first().cloned().unwrap_or(Value::Undefined);
        match m{
            "resolve"|"reject"=>{
                let f=&mut self.heap.get_mut(o).fields;if f[1]==Value::Bool(true){return Ok(Value::Undefined);}f[1]=Value::Bool(true);
                let Value::Object(p)=f[0]else{unreachable!()};
                if m=="reject"{self.promise_settle(p,true,a)}else{self.promise_resolve_into(p,a)}
            }
            "capability"=>{
                let f=&mut self.heap.get_mut(o).fields;if f[0]!=Value::Undefined||f[1]!=Value::Undefined{return Err("TypeError: capability executor called twice".into());}
                f[0]=a;f[1]=args.get(1).cloned().unwrap_or(Value::Undefined);
            }
            "elementFulfill"|"elementReject"=>{
                let f=&mut self.heap.get_mut(o).fields;if f[2]==Value::Bool(true){return Ok(Value::Undefined);}f[2]=Value::Bool(true);
                let Value::Object(state)=f[0]else{unreachable!()};let key=f[1].clone();
                let f=self.heap.get(state).fields.clone();let Value::Object(array)=f[1]else{unreachable!()};
                let v=if matches!(&f[0],Value::String(s) if s=="allSettled"||s=="allSettledKeyed"){let reject=m=="elementReject";self.make_object_value(vec![("status".into(),Value::String(if reject{"rejected"}else{"fulfilled"}.into())),(if reject{"reason"}else{"value"}.into(),a)])}else{a};
                if let Value::Number(i)=key{self.heap.get_mut(array).fields[i as usize]=v;}
                else{let d=super::property_ops::PropertyDesc{value:Some(v),..Default::default()};self.property_define_normalized(&Value::Object(array),&key,&d)?;}
                self.promise_combine_count_down(state)?;
            }
            "finallyFulfill"|"finallyReject"=>{
                let f=self.heap.get(o).fields.clone();let v=self.call(f[0].clone(),vec![])?;
                let p=self.promise_resolve_constructor(f[1].clone(),v)?;
                let cell=Value::Object(self.promise_cell("PromiseFinallyValue",vec![a,Value::Bool(m=="finallyReject")]));
                let then=self.get_prop(p.clone(),Value::String("then".into()))?;
                return self.call_scoped(then,vec![Self::promise_native("PromiseInternal.finallyValue",cell)],Some(p));
            }
            "finallyValue"=>{let f=self.heap.get(o).fields.clone();if f[1]==Value::Bool(true){let e=self.uncaught_err(&f[0]);self.pending_exception=Some(f[0].clone());return Err(e);}return Ok(f[0].clone());}
            _=>return Err("TypeError: unknown Promise internal function".into())
        }
        Ok(Value::Undefined)
    }
}
