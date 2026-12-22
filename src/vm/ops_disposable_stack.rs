//! VM-native synchronous Explicit Resource Management.
//! Every record is stored in ordinary GC-traced heap slots, including methods
//! and receivers. Guest callbacks are performed with resumable VM frames;
//! no reference-interpreter execution or synchronous recursion occurs.
use crate::reference::interpreter::{ObjectRef,Value};
use crate::vm::helpers::{heap_get,heap_get_mut,set_proto_link};
use crate::vm::interpreter::{Interpreter,RetPromise};
use crate::vm::ops_async::BuiltinOutcome;
use crate::vm::ops_classes::PropOutcome;
use crate::vm::bytecode::BytecodeModule;

impl Interpreter {
    pub(crate) fn vm_disposable_proto(&mut self) -> ObjectRef {
        if let Some(o)=self.builtin_protos.get("DisposableStack") {return *o;}
        let parent=self.object_prototype();
        let native=|method:&str|Value::BuiltinMethod{
            receiver:Box::new(Value::Null),method:method.to_string()
        };
        let dispose=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("dispose").unwrap());
        let to_string_tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").unwrap());
        let keys=vec!["constructor".into(),"«get»disposed".into(),
            dispose.clone(),to_string_tag.clone(),"use".into(),"adopt".into(),
            "defer".into(),"move".into(),"dispose".into()];
        let values=vec![native("DisposableStack"),native("DisposableStackProto.get disposed"),
            native("DisposableStackProto.dispose"),Value::String("DisposableStack".into()),
            native("DisposableStackProto.use"),native("DisposableStackProto.adopt"),
            native("DisposableStackProto.defer"),native("DisposableStackProto.move"),
            native("DisposableStackProto.dispose")];
        let shape=self.heap.create_shape("DisposableStackPrototype".into(),keys,
            vec![crate::vm::helpers::dynamic_field_type();values.len()],0,
            crate::vm::helpers::object_elem_kind());
        let o=self.heap.allocate(shape,values.len());
        let h=self.heap.get_mut(o);
        h.fields=values;
        set_proto_link(h,Some(parent));
        for key in ["constructor",&dispose,"use","adopt","defer","move","dispose"] {
            self.property_attrs.insert((o.0,key.into()),(true,false,true));
        }
        self.property_attrs.insert((o.0,"disposed".into()),(false,false,true));
        self.property_attrs.insert((o.0,to_string_tag),(false,false,true));
        self.builtin_protos.insert("DisposableStack".into(),o);
        o
    }

    /// Layout is [disposed, records(array), error, hasError]. Both record array
    /// and pending error are GC roots from the stack object.
    pub(crate) fn vm_disposable_construct(&mut self) -> Result<Value,String> {
        let proto=self.vm_disposable_proto();
        let records=self.make_array_value(Vec::new());
        let fields=vec![Value::Bool(false),records,Value::Undefined,Value::Bool(false)];
        let shape=self.heap.create_shape("DisposableStack".into(),
            vec!["«disposed»".into(),"«records»".into(),"«error»".into(),"«hasError»".into()],
            vec![crate::vm::helpers::dynamic_field_type();4],0,
            crate::vm::helpers::object_elem_kind());
        let o=self.heap.allocate(shape,4);
        let h=heap_get_mut(&mut self.heap,o)?;
        h.fields=fields;
        set_proto_link(h,Some(proto));
        Ok(Value::Object(o))
    }

    fn vm_disposable_brand(&self,receiver:&Value)->Result<ObjectRef,String>{
        let Value::Object(o)=receiver else{return Err("TypeError: incompatible DisposableStack receiver".into())};
        let h=heap_get(&self.heap,*o)?;
        let sh=self.heap.get_shape(h.shape_id).ok_or("missing DisposableStack shape")?;
        if sh.name!="DisposableStack" || h.fields.len()!=4 {
            return Err("TypeError: incompatible DisposableStack receiver".into());
        }
        Ok(*o)
    }

    fn vm_disposable_disposed(&self,o:ObjectRef)->Result<bool,String>{
        Ok(heap_get(&self.heap,o)?.fields[0]==Value::Bool(true))
    }

    fn vm_disposable_record(&mut self,o:ObjectRef,method:Value,receiver:Value,arg:Option<Value>)
        ->Result<(),String>{
        // A record is a heap object, not a Rust side table. This preserves
        // all guest callbacks and argument identities across GC compaction.
        let record=self.heap.create_shape("DisposableRecord".into(),
            vec!["«method»".into(),"«receiver»".into(),"«argument»".into(),"«hasArgument»".into()],
            vec![crate::vm::helpers::dynamic_field_type();4],0,
            crate::vm::helpers::object_elem_kind());
        let r=self.heap.allocate(record,4);
        heap_get_mut(&mut self.heap,r)?.fields=vec![
            method,receiver,arg.clone().unwrap_or(Value::Undefined),Value::Bool(arg.is_some())];
        let array=heap_get(&self.heap,o)?.fields[1].clone();
        self.vm_array_push_multi(array,vec![Value::Object(r)])?;
        Ok(())
    }

    pub(crate) fn vm_disposable_accept_use(&mut self,stack:Value,resource:Value,method:Value)
        ->Result<BuiltinOutcome,String>{
        let o=self.vm_disposable_brand(&stack)?;
        if !self.reflect_callable(&method){
            return Err("TypeError: resource does not provide callable Symbol.dispose".into());
        }
        self.vm_disposable_record(o,method,resource.clone(),None)?;
        Ok(BuiltinOutcome::Direct(resource))
    }

    fn vm_disposable_use(&mut self,module:&BytecodeModule,stack:Value,resource:Value)
        ->Result<BuiltinOutcome,String>{
        let o=self.vm_disposable_brand(&stack)?;
        if self.vm_disposable_disposed(o)?{return Err("ReferenceError: DisposableStack already disposed".into());}
        if matches!(resource,Value::Null|Value::Undefined){return Ok(BuiltinOutcome::Direct(resource));}
        if !matches!(resource,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
            return Err("TypeError: disposable resource must be object".into());
        }
        let key=Value::Symbol(crate::runtime::symbol::well_known_symbol("dispose").unwrap());
        match self.vm_get_prop_or_accessor(resource.clone(),key)?{
            PropOutcome::Value(method)=>self.vm_disposable_accept_use(stack,resource,method),
            PropOutcome::Getter(fun,recv)=>{
                match self.call_function_value(module,fun,recv,Vec::new())?{
                    BuiltinOutcome::Pushed=>{
                        self.frames.last_mut().ok_or("missing disposable getter continuation")?
                            .ret_promise=Some(RetPromise::StackUse{stack,resource});
                        Ok(BuiltinOutcome::Pushed)
                    },
                    BuiltinOutcome::Direct(method)=>self.vm_disposable_accept_use(stack,resource,method),
                    BuiltinOutcome::Raise(reason)=>Ok(BuiltinOutcome::Raise(reason)),
                }
            }
        }
    }

    fn vm_disposable_pop(&mut self,o:ObjectRef)->Result<Option<(Value,Value,Vec<Value>)>,String>{
        let Value::Object(array)=heap_get(&self.heap,o)?.fields[1].clone() else{
            return Err("invalid DisposableStack record array".into());
        };
        // Atomically consume the record BEFORE guest code. A reentrant dispose
        // observes a disposed stack, rather than invoking callbacks twice.
        let record=heap_get_mut(&mut self.heap,array)?.fields.pop();
        let Some(Value::Object(ro))=record else{return Ok(None)};
        let f=heap_get(&self.heap,ro)?.fields.clone();
        if f.len()!=4{return Err("invalid disposal record".into());}
        let args=if f[3]==Value::Bool(true){vec![f[2].clone()]}else{Vec::new()};
        Ok(Some((f[0].clone(),f[1].clone(),args)))
    }

    fn vm_disposable_fail(&mut self,o:ObjectRef,reason:Value)->Result<(),String>{
        let (prior,has_prior)={
            let fields=&heap_get(&self.heap,o)?.fields;
            (fields[2].clone(),fields[3]==Value::Bool(true))
        };
        let reason=if has_prior{
            self.vm_construct_suppressed_error(&[reason,prior])?
        }else{reason};
        let h=heap_get_mut(&mut self.heap,o)?;
        h.fields[2]=reason;
        h.fields[3]=Value::Bool(true);
        Ok(())
    }

    /// Run one iteration of DisposeResources. The last successful/abrupt
    /// guest callback resumes this function via RetPromise::StackDispose.
    pub(crate) fn vm_disposable_next(&mut self,module:&BytecodeModule,stack:Value,
                                    abrupt:Option<Value>)->Result<BuiltinOutcome,String>{
        let o=self.vm_disposable_brand(&stack)?;
        if let Some(reason)=abrupt{self.vm_disposable_fail(o,reason)?;}
        loop {
            let Some((method,receiver,args))=self.vm_disposable_pop(o)? else {
                let h=heap_get(&self.heap,o)?;
                if h.fields[3]==Value::Bool(true){
                    return Ok(BuiltinOutcome::Raise(h.fields[2].clone()));
                }
                return Ok(BuiltinOutcome::Direct(Value::Undefined));
            };
            match self.call_function_value(module,method,receiver,args){
                Ok(BuiltinOutcome::Direct(_))=>{},
                Ok(BuiltinOutcome::Raise(reason))=>self.vm_disposable_fail(o,reason)?,
                Ok(BuiltinOutcome::Pushed)=>{
                    self.frames.last_mut().ok_or("missing disposer callback frame")?
                        .ret_promise=Some(RetPromise::StackDispose(stack));
                    return Ok(BuiltinOutcome::Pushed);
                },
                Err(err)=>{
                    if let Some((kind,msg))=crate::vm::helpers::js_exception(&err){
                        let reason=self.vm_make_error(kind,msg)?;
                        self.vm_disposable_fail(o,reason)?;
                    }else{return Err(err);}
                }
            }
        }
    }

    pub(crate) fn vm_disposable_builtin(&mut self,module:&BytecodeModule,method:&str,
        stack:Value,args:Vec<Value>)->Result<BuiltinOutcome,String>{
        let op=method.strip_prefix("DisposableStackProto.")
            .ok_or("invalid disposable builtin")?;
        let o=self.vm_disposable_brand(&stack)?;
        if op=="get disposed"{
            return Ok(BuiltinOutcome::Direct(Value::Bool(self.vm_disposable_disposed(o)?)));
        }
        if op=="dispose"{
            if self.vm_disposable_disposed(o)?{return Ok(BuiltinOutcome::Direct(Value::Undefined));}
            heap_get_mut(&mut self.heap,o)?.fields[0]=Value::Bool(true);
            return self.vm_disposable_next(module,stack,None);
        }
        if self.vm_disposable_disposed(o)?{
            return Err("ReferenceError: DisposableStack already disposed".into());
        }
        let first=args.first().cloned().unwrap_or(Value::Undefined);
        match op{
            "use"=>self.vm_disposable_use(module,stack,first),
            "adopt"=>{
                let method=args.get(1).cloned().unwrap_or(Value::Undefined);
                if !self.reflect_callable(&method){
                    return Err("TypeError: disposer is not callable".into());
                }
                self.vm_disposable_record(o,method,Value::Undefined,Some(first.clone()))?;
                Ok(BuiltinOutcome::Direct(first))
            },
            "defer"=>{
                if !self.reflect_callable(&first){
                    return Err("TypeError: disposer is not callable".into());
                }
                self.vm_disposable_record(o,first,Value::Undefined,None)?;
                Ok(BuiltinOutcome::Direct(Value::Undefined))
            },
            "move"=>{
                let target=self.vm_disposable_construct()?;
                let old=heap_get(&self.heap,o)?.fields[1].clone();
                let Value::Object(t)=target else{unreachable!()};
                heap_get_mut(&mut self.heap,t)?.fields[1]=old;
                let empty=self.make_array_value(Vec::new());
                let h=heap_get_mut(&mut self.heap,o)?;
                h.fields[0]=Value::Bool(true);
                h.fields[1]=empty;
                Ok(BuiltinOutcome::Direct(target))
            },
            _=>Err("TypeError: unknown DisposableStack method".into()),
        }
    }
}
