//! Array.fromAsync: one outstanding await at a time, with observable iterator
//! and array-like reads deferred until the preceding element has settled.
use super::{Interpreter,Value,ObjectRef,well_known_symbol,ARRAY_ELEM_CAP};
use super::iterator_protocols::IteratorRecord;
use super::promises::Capability;
use crate::ir::types::ElemKind;
enum Source{Iter(IteratorRecord,bool),ArrayLike(Value,usize)}
pub(super) struct ArrayAsyncState{
    source:Source,target:Value,mapper:Option<Value>,this:Value,index:usize,cap:Capability,
    closing:Option<Value>,
}
impl Interpreter{
    fn array_async_cb(o:ObjectRef,op:&str)->Value{
        Value::BuiltinMethod{receiver:Box::new(Value::Object(o)),method:format!("ArrayAsyncInternal.{op}")}
    }
    pub(super) fn array_from_async(&mut self,ctor:Value,args:Vec<Value>)->Result<Value,String>{
        let cap=self.promise_capability_new(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Promise".into()})?;
        let result=cap.promise.clone();
        match self.array_async_init(ctor,args,cap.clone()){
            Ok(state)=>{self.array_async_pull(state)?;}
            Err(e)=>{let reason=self.pending_exception.take().unwrap_or_else(||self.make_error_from_msg(&e));self.call(cap.reject,vec![reason])?;}
        }
        Ok(result)
    }
    fn array_async_init(&mut self,ctor:Value,args:Vec<Value>,cap:Capability)->Result<ObjectRef,String>{
        let input=args.first().cloned().unwrap_or(Value::Undefined);
        let mapper=args.get(1).filter(|v|!matches!(v,Value::Undefined)).cloned();
        if mapper.as_ref().is_some_and(|v|!self.is_callable(v)){return Err("TypeError: Array.fromAsync mapper is not callable".into());}
        let this=args.get(2).cloned().unwrap_or(Value::Undefined);
        let custom=self.is_ctor_value(&ctor)&&!matches!(&ctor,Value::BuiltinMethod{method,..} if method=="Array");
        let mut method=self.get_prop(input.clone(),Value::Symbol(well_known_symbol("asyncIterator").unwrap_or(0)))?;
        let async_=!matches!(method,Value::Null|Value::Undefined);
        if !async_{method=self.get_prop(input.clone(),Value::Symbol(well_known_symbol("iterator").unwrap_or(0)))?;}
        let (source,target)=if !matches!(method,Value::Null|Value::Undefined){
            if !self.is_callable(&method){return Err("TypeError: iterator method is not callable".into());}
            let target=if custom{self.construct_value(ctor,vec![])?}else{self.make_array(vec![])};
            let iter=self.call_scoped(method,vec![],Some(input))?;
            (Source::Iter(self.iterator_direct(iter)?,async_),target)
        }else{
            let input=self.array_to_object(input)?;
            let len=self.array_length_of(&input)?;
            let target=if custom{self.construct_value(ctor,vec![Value::Number(len as f64)])?}else{self.array_hole_create(len)?};
            (Source::ArrayLike(input,len),target)
        };
        let shape=self.heap.create_shape("ArrayAsyncState".into(),vec![],vec![],0,ElemKind::PackedObject);
        let state=self.heap.allocate(shape,0);
        self.array_async_states.insert(state.0,ArrayAsyncState{source,target,mapper,this,index:0,cap,closing:None});
        Ok(state)
    }
    fn array_async_fail(&mut self,o:ObjectRef,e:String,close:bool)->Result<(),String>{
        let reason=self.pending_exception.take().unwrap_or_else(||self.make_error_from_msg(&e));
        self.array_async_reject(o,reason,close)
    }
    fn array_async_reject(&mut self,o:ObjectRef,reason:Value,close:bool)->Result<(),String>{
        let Some(mut s)=self.array_async_states.remove(&o.0)else{return Ok(());};
        if close{
            if let Source::Iter(r,_)=&s.source{
                let iter=r.iter.clone();
                let result=(||{
                    let ret=self.get_prop(iter.clone(),Value::String("return".into()))?;
                    if matches!(ret,Value::Null|Value::Undefined){return Ok(None);}
                    self.call_scoped(ret,vec![],Some(iter)).map(Some)
                })();
                match result{
                    Ok(Some(v))=>{
                        s.closing=Some(reason.clone());self.array_async_states.insert(o.0,s);
                        if self.promise_await_intrinsic(v,Self::array_async_cb(o,"closed"),Self::array_async_cb(o,"closed")).is_ok(){return Ok(());}
                        self.pending_exception.take();
                        s=self.array_async_states.remove(&o.0).unwrap();
                    }
                    Err(_)=>{self.pending_exception.take();}
                    _=>{}
                }
            }
        }
        self.call(s.cap.reject,vec![reason])?;Ok(())
    }
    fn array_async_finish(&mut self,o:ObjectRef)->Result<(),String>{
        let Some(s)=self.array_async_states.remove(&o.0)else{return Ok(());};
        if let Err(e)=self.array_set_length(&s.target,s.index){
            let reason=self.pending_exception.take().unwrap_or_else(||self.make_error_from_msg(&e));
            self.call(s.cap.reject,vec![reason])?;
        }else{self.call(s.cap.resolve,vec![s.target])?;}
        Ok(())
    }
    fn array_async_await(&mut self,o:ObjectRef,v:Value,op:&str,close:bool)->Result<(),String>{
        let no=if close{"rejectClose"}else{"reject"};
        if let Err(e)=self.promise_await_intrinsic(v,Self::array_async_cb(o,op),Self::array_async_cb(o,no)){
            self.array_async_fail(o,e,close)?;
        }Ok(())
    }
    fn array_async_pull(&mut self,o:ObjectRef)->Result<(),String>{
        let Some(s)=self.array_async_states.remove(&o.0)else{return Ok(());};
        if matches!(&s.source,Source::ArrayLike(_,len) if s.index>=*len){
            self.array_async_states.insert(o.0,s);return self.array_async_finish(o);
        }
        let result=match &s.source{
            Source::Iter(r,true)=>self.call_scoped(r.next.clone(),vec![],Some(r.iter.clone())).map(|v|Some((v,"nextResult",false))),
            Source::Iter(r,false)=>self.iterator_step(r).map(|v|v.map(|v|(v,"value",true))),
            Source::ArrayLike(input,_)=>self.get_prop(input.clone(),Value::String(s.index.to_string().into())).map(|v|Some((v,"value",false))),
        };
        self.array_async_states.insert(o.0,s);
        match result{
            Ok(Some((v,op,close)))=>self.array_async_await(o,v,op,close),
            Ok(None)=>self.array_async_finish(o),
            Err(e)=>self.array_async_fail(o,e,false)
        }
    }
    pub(super) fn array_async_step(&mut self,o:ObjectRef,op:&str,v:Value)->Result<Value,String>{
        match op{
            "closed"=>{
                if let Some(s)=self.array_async_states.remove(&o.0){self.call(s.cap.reject,vec![s.closing.unwrap_or(Value::Undefined)])?;}
            }
            "reject"|"rejectClose"=>self.array_async_reject(o,v,op=="rejectClose")?,
            "nextResult"=>{
                let result=(||{
                    if !self.property_is_object(&v){return Err("TypeError: iterator result is not an object".into());}
                    let done=self.get_prop(v.clone(),Value::String("done".into()))?;
                    if self.to_bool(done){Ok(None)}else{self.get_prop(v,Value::String("value".into())).map(Some)}
                })();
                match result{Ok(None)=>self.array_async_finish(o)?,Ok(Some(v))=>{self.array_async_step(o,"value",v)?;},Err(e)=>self.array_async_fail(o,e,false)?,}
            }
            "value"=>{
                let Some(s)=self.array_async_states.get(&o.0)else{return Ok(Value::Undefined);};
                let (mapper,this,index)=(s.mapper.clone(),s.this.clone(),s.index);
                if let Some(mapper)=mapper{
                    match self.call_scoped(mapper,vec![v,Value::Number(index as f64)],Some(this)){
                        Ok(v)=>self.array_async_await(o,v,"mapped",true)?,
                        Err(e)=>self.array_async_fail(o,e,true)?
                    }
                }else{self.array_async_step(o,"mapped",v)?;}
            }
            "mapped"=>{
                let Some(s)=self.array_async_states.get(&o.0)else{return Ok(Value::Undefined);};
                let (target,index)=(s.target.clone(),s.index);
                let result=if index>=ARRAY_ELEM_CAP{Err("RangeError: array operation exceeds allocation limit".into())}
                    else{self.array_create_data(&target,index,v)};
                match result{
                    Ok(())=>{if let Some(s)=self.array_async_states.get_mut(&o.0){s.index+=1;}self.array_async_pull(o)?;}
                    Err(e)=>self.array_async_fail(o,e,true)?
                }
            }
            _=>return Err("TypeError: invalid Array.fromAsync continuation".into())
        }
        Ok(Value::Undefined)
    }
}
