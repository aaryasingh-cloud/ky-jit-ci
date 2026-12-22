//! Synchronous iterator factory and continuation: no AST interpreter calls.
use crate::reference::interpreter::{Value,ObjectRef};
use crate::vm::bytecode::BytecodeModule;
use crate::vm::ops_async::BuiltinOutcome;
use crate::vm::ops_classes::{CollectionCallback,PropOutcome};
use crate::vm::helpers::{heap_get,heap_get_mut,proto_of,set_proto_link,shape_name_of};
use crate::vm::interpreter::Interpreter;

impl Interpreter {
    pub(crate) fn vm_iterator_from(&mut self,module:&BytecodeModule,source:Value)->Result<BuiltinOutcome,String>{
        if matches!(&source,Value::String(_)|Value::Utf16String(_)){
            let it=self.make_string_iterator_value(source);
            return self.vm_iterator_from_direct(module,it);
        }
        if !self.reflect_object(&source){return Err("TypeError: Iterator.from requires an object or string".into());}
        let symbol=Value::Symbol(crate::vm::ops_iter::SYMBOL_ITERATOR);
        if self.vm_is_proxy(&source){
            return self.reflect_suboperation(module,
                crate::vm::ops_async::ReflectContinuation::IteratorFromProxy{
                    source:source.clone(),iter:Value::Undefined,next:Value::Undefined,phase:0
                },"Reflect.get",vec![source,symbol]);
        }
        match self.vm_get_prop_or_accessor(source.clone(),symbol)?{
            PropOutcome::Value(method)=>self.vm_iterator_from_method(module,source,method),
            PropOutcome::Getter(getter,this_arg)=>{
                self.frames.last_mut().ok_or("Iterator.from missing caller")?.pending_collection.push(
                    CollectionCallback::IteratorFrom{original:source,iter:Value::Undefined,phase:0}
                );
                match self.call_function_value(module,getter,this_arg,Vec::new())?{
                    BuiltinOutcome::Direct(v)=>{
                        let c=self.frames.last_mut().unwrap().pending_collection.pop().unwrap();
                        let CollectionCallback::IteratorFrom{original,iter,phase}=c else{unreachable!()};
                        self.vm_iterator_from_resume(module,original,iter,phase,v)
                    }
                    other=>Ok(other)
                }
            }
        }
    }
    pub(crate) fn vm_iterator_from_resume(&mut self,module:&BytecodeModule,original:Value,iter:Value,phase:u8,value:Value)->Result<BuiltinOutcome,String>{
        match phase{
            0=>self.vm_iterator_from_method(module,original,value),
            1=>self.vm_iterator_from_direct(module,value),
            2=>self.vm_iterator_from_finish(module,iter,value),
            _=>Err("invalid Iterator.from continuation".into())
        }
    }
    fn vm_iterator_from_method(&mut self,module:&BytecodeModule,source:Value,method:Value)->Result<BuiltinOutcome,String>{
        if matches!(method,Value::Undefined|Value::Null){return self.vm_iterator_from_direct(module,source);}
        if !self.reflect_callable(&method){return Err("TypeError: @@iterator is not callable".into());}
        self.frames.last_mut().ok_or("Iterator.from missing caller")?.pending_collection.push(
            CollectionCallback::IteratorFrom{original:source.clone(),iter:Value::Undefined,phase:1}
        );
        match self.call_function_value(module,method,source,Vec::new())?{
            BuiltinOutcome::Direct(v)=>{
                let c=self.frames.last_mut().unwrap().pending_collection.pop().unwrap();
                let CollectionCallback::IteratorFrom{original,iter,phase}=c else{unreachable!()};
                self.vm_iterator_from_resume(module,original,iter,phase,v)
            }
            other=>Ok(other)
        }
    }
    fn vm_iterator_from_direct(&mut self,module:&BytecodeModule,iter:Value)->Result<BuiltinOutcome,String>{
        if !self.reflect_object(&iter){return Err("TypeError: iterator is not an object".into());}
        if self.vm_is_proxy(&iter){
            return self.reflect_suboperation(module,
                crate::vm::ops_async::ReflectContinuation::IteratorFromProxy{
                    source:Value::Undefined,iter:iter.clone(),
                    next:Value::Undefined,phase:1
                },"Reflect.get",vec![iter,Value::String("next".into())]);
        }
        match self.vm_get_prop_or_accessor(iter.clone(),Value::String("next".into()))?{
            PropOutcome::Value(next)=>self.vm_iterator_from_finish(module,iter,next),
            PropOutcome::Getter(getter,this_arg)=>{
                self.frames.last_mut().ok_or("Iterator.from missing caller")?.pending_collection.push(
                    CollectionCallback::IteratorFrom{original:Value::Undefined,iter,phase:2}
                );
                match self.call_function_value(module,getter,this_arg,Vec::new())?{
                    BuiltinOutcome::Direct(v)=>{
                        let c=self.frames.last_mut().unwrap().pending_collection.pop().unwrap();
                        let CollectionCallback::IteratorFrom{original,iter,phase}=c else{unreachable!()};
                        self.vm_iterator_from_resume(module,original,iter,phase,v)
                    }
                    other=>Ok(other)
                }
            }
        }
    }
    pub(crate) fn vm_iterator_from_proxy_resume(&mut self,module:&BytecodeModule,
        source:Value,iter:Value,next:Value,phase:u8,v:Value)
        ->Result<BuiltinOutcome,String>{
        match phase{
            0=>self.vm_iterator_from_method(module,source,v),
            1=>self.vm_iterator_from_finish(module,iter,v),
            2=>self.vm_iterator_from_proxy_prototype(module,iter,next,v),
            _=>Err("invalid Iterator.from proxy continuation phase".into())
        }
    }

    fn vm_iterator_from_proxy_prototype(&mut self,module:&BytecodeModule,
        iter:Value,next:Value,mut current:Value)->Result<BuiltinOutcome,String>{
        let base=self.builtin_proto_for("Iterator");
        for _ in 0..1000{
            if current==Value::Object(base){
                return Ok(BuiltinOutcome::Direct(iter));
            }
            match &current{
                Value::Null=>return self.vm_iterator_from_wrap(iter,next),
                Value::Object(o)=>{
                    if self.vm_is_proxy(&current){
                        return self.reflect_suboperation(module,
                            crate::vm::ops_async::ReflectContinuation::IteratorFromProxy{
                                source:Value::Undefined,iter,next,phase:2
                            },"Reflect.getPrototypeOf",vec![current]);
                    }
                    current=match proto_of(heap_get(&self.heap,*o)?){
                        Some(p)=>Value::Object(p),None=>Value::Null
                    };
                }
                _=>return Err("TypeError: Iterator.from prototype must be object or null".into()),
            }
        }
        Err("RangeError: iterator prototype chain too long".into())
    }

    fn vm_iterator_from_finish(&mut self,module:&BytecodeModule,iter:Value,next:Value)
        ->Result<BuiltinOutcome,String>{
        // OrdinaryHasInstance examines an observable [[GetPrototypeOf]]
        // for Proxy iterators. A raw proto_of() walk would silently skip
        // user traps, and would incorrectly wrap Proxy(IteratorSubclass).
        if self.vm_is_proxy(&iter){
            return self.reflect_suboperation(module,
                crate::vm::ops_async::ReflectContinuation::IteratorFromProxy{
                    source:Value::Undefined,iter:iter.clone(),next,phase:2
                },"Reflect.getPrototypeOf",vec![iter]);
        }
        // OrdinaryHasInstance: known intrinsic iterator chain fast path.
        if let Value::Object(o)=&iter{
            let base=self.builtin_proto_for("Iterator");
            let mut current=Some(*o);
            for _ in 0..1000{
                let Some(v)=current else{break};
                if v==base{return Ok(BuiltinOutcome::Direct(iter));}
                current=proto_of(heap_get(&self.heap,v)?);
            }
        }
        self.vm_iterator_from_wrap(iter,next)
    }

    fn vm_iterator_from_wrap(&mut self,iter:Value,next:Value)
        ->Result<BuiltinOutcome,String>{
        let shape=self.heap.create_shape("IteratorWrapper".into(),
            vec!["«iter»".into(),"«next»".into()],
            vec![crate::vm::helpers::dynamic_field_type();2],0,
            crate::vm::helpers::object_elem_kind());
        let o=self.heap.allocate(shape,2);
        let proto=self.builtin_proto_for("IteratorWrapper");
        let h=heap_get_mut(&mut self.heap,o)?;
        h.fields=vec![iter,next];set_proto_link(h,Some(proto));
        Ok(BuiltinOutcome::Direct(Value::Object(o)))
    }
}

/// Iterator.concat validates object arguments and reads @@iterator methods
/// *before* building the lazy helper. No iterator method is called yet.
#[derive(Clone,Debug)]
pub struct IteratorConcatStartState {
    pub args:Vec<Value>,
    pub records:Vec<Value>,
    pub cursor:usize,
}
impl IteratorConcatStartState {
    pub fn visit_values(&self,mut f:impl FnMut(&Value)){
        for v in &self.args{f(v);}
        for v in &self.records{f(v);}
    }
    pub fn visit_values_mut(&mut self,mut f:impl FnMut(&mut Value)){
        for v in &mut self.args{f(v);}
        for v in &mut self.records{f(v);}
    }
}

#[derive(Debug,Clone)]
pub struct IteratorWorkState {
    pub source:Value,
    pub next:Value,
    pub helper:Option<Value>,
    pub op:String,
    pub arg:Value,
    pub index:f64,
    pub limit:f64,
    pub values:Vec<Value>,
    pub current:Value,
    pub mapped:Value,
    pub inner:Value,
    pub inner_next:Value,
    pub result:Value,
    pub accumulator:Value,
    pub has_accumulator:bool,
    pub phase:u8,
    pub returning:bool,
    pub partial:bool,
    pub closed_window:bool,
    /// An abrupt guest completion being preserved through IteratorClose.
    pub pending_throw:Option<Value>,
}
impl IteratorWorkState {
    pub fn visit_values(&self,mut f:impl FnMut(&Value)){
        for v in [&self.source,&self.next,&self.arg,&self.current,&self.mapped,&self.inner,&self.inner_next,&self.result,&self.accumulator] {f(v);}
        if let Some(v)=&self.helper{f(v);}
        for v in &self.values{f(v);}
        if let Some(v)=&self.pending_throw{f(v);}
    }
    pub fn visit_values_mut(&mut self,mut f:impl FnMut(&mut Value)){
        for v in [&mut self.source,&mut self.next,&mut self.arg,&mut self.current,&mut self.mapped,&mut self.inner,&mut self.inner_next,&mut self.result,&mut self.accumulator]{f(v);}
        if let Some(v)=&mut self.helper{f(v);}
        for v in &mut self.values{f(v);}
        if let Some(v)=&mut self.pending_throw{f(v);}
    }
}

impl Interpreter {
    fn iterator_work_new(&self,source:Value,next:Value,op:&str,arg:Value,helper:Option<Value>)->IteratorWorkState{
        IteratorWorkState{source,next,helper,op:op.into(),arg,index:0.,limit:0.,
            values:Vec::new(),current:Value::Undefined,mapped:Value::Undefined,
            inner:Value::Undefined,inner_next:Value::Undefined,result:Value::Undefined,
            accumulator:Value::Undefined,has_accumulator:false,phase:0,
            returning:false,partial:false,closed_window:false,pending_throw:None}
    }

    fn vm_iterator_work_pop(&mut self)->Result<IteratorWorkState,String>{
        match self.frames.last_mut().and_then(|f|f.pending_collection.pop()){
            Some(CollectionCallback::IteratorWork(s))=>Ok(s),
            _=>Err("missing iterator work continuation".into()),
        }
    }

    pub(crate) fn vm_iterable_collect_start(&mut self,module:&BytecodeModule,source:Value,op:&str,target:Value)->Result<BuiltinOutcome,String>{
        if !self.reflect_object(&source) && !matches!(&source,Value::String(_)|Value::Utf16String(_)){
            return Err("TypeError: value is not iterable".into());
        }
        self.reflect_suboperation(module,crate::vm::ops_async::ReflectContinuation::CollectIterable{source:source.clone(),target,op:op.into(),phase:0},
            "Reflect.get",vec![source,Value::Symbol(crate::vm::ops_iter::SYMBOL_ITERATOR)])
    }
    pub(crate) fn vm_iterable_collect_resume(&mut self,module:&BytecodeModule,source:Value,target:Value,op:String,phase:u8,v:Value)->Result<BuiltinOutcome,String>{
        use crate::vm::ops_async::ReflectContinuation::CollectIterable;
        match phase {
            0=>{
                if !self.reflect_callable(&v){return Err("TypeError: @@iterator is not callable".into());}
                self.reflect_callback(module,CollectIterable{source:source.clone(),target,op,phase:1},v,source,vec![])
            }
            1=>{
                if !self.reflect_object(&v){return Err("TypeError: iterator is not an object".into());}
                self.reflect_suboperation(module,CollectIterable{source:v.clone(),target,op,phase:2},"Reflect.get",vec![v,Value::String("next".into())])
            }
            2=>{let w=self.iterator_work_new(source,v,&op,target,None);self.vm_iterator_drive(module,w,None)}
            _=>Err("invalid iterable collection phase".into())
        }
    }

    pub(crate) fn vm_iterator_concat_start(&mut self,module:&BytecodeModule,args:Vec<Value>)
        ->Result<BuiltinOutcome,String>{
        self.vm_iterator_concat_start_drive(module,
            IteratorConcatStartState{args,records:Vec::new(),cursor:0},None)
    }

    pub(crate) fn vm_iterator_concat_start_drive(&mut self,module:&BytecodeModule,
        mut state:IteratorConcatStartState,mut delivered:Option<Value>)
        ->Result<BuiltinOutcome,String>{
        loop{
            if state.cursor==state.args.len(){
                let records=self.make_array_value(state.records);
                let shape=self.heap.create_shape("IteratorHelper".into(),vec![
                    "«iter»".into(),"«next»".into(),"«kind»".into(),"«arg»".into(),
                    "«count»".into(),"«state»".into(),"«inner»".into(),"«innerNext»".into(),
                    "«buffer»".into(),"«partial»".into()],
                    vec![crate::vm::helpers::dynamic_field_type();10],0,
                    crate::vm::helpers::object_elem_kind());
                let o=self.heap.allocate(shape,10);
                let parent=self.builtin_proto_for("IteratorHelper");
                let h=heap_get_mut(&mut self.heap,o)?;
                h.fields=vec![records,Value::Undefined,Value::String("concat".into()),
                    Value::Undefined,Value::Number(0.),Value::Number(0.),
                    Value::Undefined,Value::Undefined,Value::Undefined,Value::Bool(false)];
                set_proto_link(h,Some(parent));
                return Ok(BuiltinOutcome::Direct(Value::Object(o)));
            }
            let current=state.args[state.cursor].clone();
            if !self.reflect_object(&current){
                return Err("TypeError: Iterator.concat requires iterable objects".into());
            }
            let method=if let Some(v)=delivered.take(){v}else{
                match self.vm_get_prop_or_accessor(
                    current.clone(),Value::Symbol(crate::vm::ops_iter::SYMBOL_ITERATOR))?{
                    PropOutcome::Value(v)=>v,
                    PropOutcome::Getter(f,recv)=>{
                        self.frames.last_mut().ok_or("Iterator.concat missing caller")?
                            .pending_collection.push(CollectionCallback::IteratorConcat(state));
                        match self.call_function_value(module,f,recv,Vec::new()){
                            Ok(BuiltinOutcome::Direct(v))=>{
                                state=match self.frames.last_mut().and_then(|f|f.pending_collection.pop()){
                                    Some(CollectionCallback::IteratorConcat(s))=>s,
                                    _=>return Err("Iterator.concat getter continuation missing".into())
                                };
                                delivered=Some(v);continue;
                            }
                            Ok(BuiltinOutcome::Pushed)=>return Ok(BuiltinOutcome::Pushed),
                            Ok(BuiltinOutcome::Raise(v))=>{
                                self.frames.last_mut().and_then(|f|f.pending_collection.pop());
                                return Ok(BuiltinOutcome::Raise(v));
                            }
                            Err(e)=>{
                                self.frames.last_mut().and_then(|f|f.pending_collection.pop());
                                return Err(e);
                            }
                        }
                    }
                }
            };
            if !self.reflect_callable(&method){
                return Err("TypeError: Iterator.concat @@iterator must be callable".into());
            }
            state.records.extend([current,method]);
            state.cursor+=1;
        }
    }

    // Join's ToString preserves unpaired UTF-16 surrogates as raw code
    // units; no lossy UTF-16 conversion is permitted. Objects are converted
    // in VM guest frames below rather than guessed by render().
    fn vm_iterator_join_primitive_text(&self,v:&Value,content:bool)
        ->Result<Value,String>{
        Ok(match v{
            Value::Undefined|Value::Null if content=>Value::String(String::new().into()),
            Value::Symbol(_)=>return Err("TypeError: Cannot convert a Symbol value to a string".into()),
            Value::String(_)|Value::Utf16String(_)=>v.clone(),
            value if !self.reflect_object(value)=>Value::String(crate::vm::helpers::render(value).into()),
            _=>return Err("TypeError: join requires observable object ToPrimitive".into()),
        })
    }
    fn vm_iterator_join_finish_conversion(&mut self,module:&BytecodeModule,
        mut w:IteratorWorkState,primitive:Value)->Result<BuiltinOutcome,String>{
        if self.reflect_object(&primitive){
            return self.vm_iterator_start_error(module,w.source,&w.op,w.arg,
                "TypeError","join ToPrimitive must return primitive");
        }
        let result=match self.vm_iterator_join_primitive_text(&primitive,w.partial){
            Ok(v)=>v,
            Err(e)=>{
                let (kind,msg)=crate::vm::helpers::js_exception(&e)
                    .unwrap_or(("TypeError","join coercion failed"));
                return self.vm_iterator_start_error(module,w.source,&w.op,w.arg,kind,msg);
            }
        };
        w.mapped=Value::Undefined;
        if w.partial{
            w.values.push(result);
            w.phase=0;w.partial=false;
            return self.vm_iterator_drive(module,w,None);
        }
        w.result=result;
        w.partial=false;
        if self.vm_is_proxy(&w.source){
            let obj=w.source.clone();
            return self.reflect_suboperation(module,
                crate::vm::ops_async::ReflectContinuation::IteratorProxyStart(w),
                "Reflect.get",vec![obj,Value::String("next".into())]);
        }
        match self.vm_get_prop_or_accessor(w.source.clone(),Value::String("next".into()))?{
            PropOutcome::Value(next)=>{w.next=next;self.vm_iterator_start_complete(module,w)}
            PropOutcome::Getter(getter,this_arg)=>{
                w.phase=80;
                self.frames.last_mut().ok_or("join next getter has no caller")?
                    .pending_collection.push(CollectionCallback::IteratorWork(w));
                match self.call_function_value(module,getter,this_arg,Vec::new())?{
                    BuiltinOutcome::Direct(next)=>{
                        let mut w=self.vm_iterator_work_pop()?;
                        w.next=next;self.vm_iterator_start_complete(module,w)
                    }
                    other=>Ok(other)
                }
            }
        }
    }

    // Continuation after an observable object-valued limit has completed
    // ToPrimitive(number). The original iterator's next getter is read only
    // after conversion and range validation. Every state value is traced by
    // IteratorWorkState's existing canonical GC root visitor.
    fn vm_iterator_numeric_limit_finish(&mut self,module:&BytecodeModule,
        mut w:IteratorWorkState,primitive:Value)->Result<BuiltinOutcome,String>{
        let source=w.source.clone();
        let op=w.op.clone();
        let arg=w.arg.clone();
        let n=match crate::runtime::coercion::primitive_to_number(&primitive){
            Some(Ok(n))=>n,
            Some(Err(e))=>{
                let (kind,msg)=crate::vm::helpers::js_exception(&e)
                    .unwrap_or(("TypeError","invalid numeric iterator limit"));
                return self.vm_iterator_start_error(module,source,&op,arg,kind,msg);
            }
            None=>return self.vm_iterator_start_error(module,source,&op,arg,
                "TypeError","numeric limit conversion did not yield primitive"),
        };
        if matches!(op.as_str(),"chunks"|"windows"){
            if !n.is_finite()||n.fract()!=0.||n<1.||n>4294967295.{
                return self.vm_iterator_start_error(module,source,&op,arg,
                    "RangeError","invalid chunk size");
            }
        }else if n.is_nan()||n.trunc()<0.||(n.is_finite()&&n>9007199254740991.){
            return self.vm_iterator_start_error(module,source,&op,arg,
                "RangeError","invalid iterator limit");
        }
        w.limit=n.trunc();
        w.arg=Value::Number(w.limit);
        w.mapped=Value::Undefined;
        match self.vm_get_prop_or_accessor(w.source.clone(),Value::String("next".into()))?{
            PropOutcome::Value(next)=>{w.next=next;self.vm_iterator_start_complete(module,w)}
            PropOutcome::Getter(getter,this_arg)=>{
                w.phase=80;
                self.frames.last_mut().ok_or("iterator limit continuation missing caller")?
                    .pending_collection.push(CollectionCallback::IteratorWork(w));
                match self.call_function_value(module,getter,this_arg,Vec::new())?{
                    BuiltinOutcome::Direct(next)=>{
                        let mut w=self.vm_iterator_work_pop()?;
                        w.next=next;self.vm_iterator_start_complete(module,w)
                    }
                    other=>Ok(other)
                }
            }
        }
    }

    // Validation is performed before GetIteratorDirect for callback helpers.
    // IteratorClose on invalid callbacks must *not* read next: a getter may
    // throw, and the spec explicitly closes using return alone.
    fn vm_iterator_start_error(&mut self,module:&BytecodeModule,receiver:Value,op:&str,
        arg:Value,kind:&str,message:&str)->Result<BuiltinOutcome,String>{
        let thrown=self.vm_make_error(kind,message)?;
        let mut w=self.iterator_work_new(receiver,Value::Undefined,op,arg,None);
        w.pending_throw=Some(thrown);w.phase=20;
        self.vm_iterator_drive(module,w,None)
    }

    pub(crate) fn vm_iterator_start_complete(&mut self,module:&BytecodeModule,mut w:IteratorWorkState)
        ->Result<BuiltinOutcome,String>{
        // Getter continuation phase belongs to startup, not the first
        // iteration. A terminal immediately drives next(); helpers cache it.
        w.phase=0;
        let op=w.op.clone();
        if matches!(op.as_str(),"map"|"filter"|"take"|"drop"|"flatMap"|"chunks"|"windows"){
            let shape=self.heap.create_shape("IteratorHelper".into(),vec![
                "«iter»".into(),"«next»".into(),"«kind»".into(),"«arg»".into(),
                "«count»".into(),"«state»".into(),"«inner»".into(),"«innerNext»".into(),
                "«buffer»".into(),"«partial»".into()],
                vec![crate::vm::helpers::dynamic_field_type();10],0,crate::vm::helpers::object_elem_kind());
            let obj=self.heap.allocate(shape,10);
            let proto=self.builtin_proto_for("IteratorHelper");
            let h=heap_get_mut(&mut self.heap,obj)?;
            h.fields=vec![w.source,w.next,Value::String(op.clone().into()),
                if matches!(op.as_str(),"take"|"drop"|"chunks"|"windows"){Value::Number(w.limit)}else{w.arg},
                Value::Number(0.),Value::Number(0.),Value::Undefined,Value::Undefined,
                Value::Undefined,Value::Bool(w.partial)];
            set_proto_link(h,Some(proto));
            return Ok(BuiltinOutcome::Direct(Value::Object(obj)));
        }
        self.vm_iterator_drive(module,w,None)
    }

    pub(crate) fn vm_iterator_proto_call(&mut self,module:&BytecodeModule,receiver:Value,op:&str,args:Vec<Value>)->Result<BuiltinOutcome,String>{
        if op=="identity"{return Ok(BuiltinOutcome::Direct(receiver));}
        if !self.reflect_object(&receiver){return Err("TypeError: invalid Iterator receiver".into());}
        if op=="dispose"{
            let mut w=self.iterator_work_new(receiver.clone(),Value::Undefined,"dispose",Value::Undefined,None);
            w.returning=true;
            return self.vm_iterator_drive(module,w,None);
        }
        let arg=args.first().cloned().unwrap_or(Value::Undefined);
        let callback=matches!(op,"map"|"filter"|"flatMap"|"reduce"|"forEach"|"some"|"every"|"find");
        if callback&&!self.reflect_callable(&arg){
            return self.vm_iterator_start_error(module,receiver,op,arg,
                "TypeError","iterator callback is not callable");
        }
        // Take/drop arguments are evaluated BEFORE next. Their abrupt
        // conversions, NaN and negative values are closed through return.
        let num=if matches!(op,"take"|"drop"|"chunks"|"windows"){
            // Chunk/window sizes are Numbers, not ToNumber-coercible
            // values. Reject even a numeric string or a Number wrapper
            // before reading next and close the original iterator.
            if matches!(op,"chunks"|"windows") &&
                !matches!(arg,Value::Int(_)|Value::Number(_)|Value::Float(_)){
                return self.vm_iterator_start_error(module,receiver,op,arg,
                    "TypeError","chunk/window size must be a Number");
            }
            let n=match crate::runtime::coercion::primitive_to_number(&arg){
                Some(Ok(n))=>n,
                Some(Err(e))=>{
                    let (kind,msg)=crate::vm::helpers::js_exception(&e)
                        .unwrap_or(("TypeError","invalid iterator limit"));
                    return self.vm_iterator_start_error(module,receiver,op,arg,kind,msg);
                }
                None if self.reflect_object(&arg)=>{
                    let mut w=self.iterator_work_new(receiver.clone(),
                        Value::Undefined,op,arg.clone(),None);
                    w.phase=100;
                    return self.vm_iterator_drive(module,w,None);
                }
                None=>return Err("TypeError: iterator limit requires observable coercion".into()),
            };
            if matches!(op,"chunks"|"windows"){
                if !n.is_finite()||n.fract()!=0. {
                    return self.vm_iterator_start_error(module,receiver,op,arg,
                        "TypeError","chunk/window size must be a finite integral Number");
                }
                if n<1.||n>4294967295. {
                    return self.vm_iterator_start_error(module,receiver,op,arg,
                        "RangeError","invalid chunk size");
                }
            }else if n.is_nan()||n.trunc()<0.||n>9007199254740991. {
                if n!=f64::INFINITY{
                    return self.vm_iterator_start_error(module,receiver,op,arg,
                        "RangeError","invalid iterator limit");
                }
            }
            n.trunc()
        }else{0.};
        let partial=if op=="windows"{
            match args.get(1){None|Some(Value::Undefined)=>false,
                Some(Value::String(s)) if s=="allow-partial"=>true,
                Some(Value::String(s)) if s=="only-full"=>false,
                _=>return self.vm_iterator_start_error(module,receiver,
                    op,arg,"TypeError","invalid undersized option")}
        }else{false};
        let mut skip=0.;
        if op=="includes" {
            match args.get(1) {
                None|Some(Value::Undefined)=>{},
                Some(Value::Int(n))=>skip=*n as f64,
                Some(Value::Number(n)|Value::Float(n))=>skip=*n,
                // Iterator.prototype.includes deliberately DOES NOT
                // perform ToNumber on skippedElements. In particular,
                // valueOf and @@toPrimitive must not be observed here.
                _=>return self.vm_iterator_start_error(
                    module,receiver,op,arg,
                    "TypeError","skippedElements must be a Number"),
            }
            if skip.is_nan()||(skip.is_finite()&&skip.fract()!=0.) {
                return self.vm_iterator_start_error(module,receiver,op,arg,
                    "TypeError","skippedElements must be an integral Number");
            }
            if skip<0.||(skip.is_finite()&&skip>9007199254740991.){
                return self.vm_iterator_start_error(module,receiver,op,arg,
                    "RangeError","invalid skippedElements");
            }
        }
        let mut w=self.iterator_work_new(receiver.clone(),Value::Undefined,op,arg,None);
        w.limit=if op=="includes"{skip}else{num};
        w.partial=partial;
        if op=="join"{
            if matches!(w.arg,Value::Undefined){
                // The omitted / undefined separator defaults to comma.
                // ToString(undefined) applies only to iterator contents.
                w.result=Value::String(",".into());
            }else if self.reflect_object(&w.arg){
                w.mapped=w.arg.clone();
                w.partial=false;w.phase=120;
                return self.vm_iterator_drive(module,w,None);
            }
            if !matches!(w.arg,Value::Undefined){
            match self.vm_iterator_join_primitive_text(&w.arg,false){
                Ok(separator)=>w.result=separator,
                Err(e)=>{
                    let (kind,msg)=crate::vm::helpers::js_exception(&e)
                        .unwrap_or(("TypeError","invalid join separator"));
                    return self.vm_iterator_start_error(module,w.source,&w.op,w.arg,kind,msg);
                }
            }
            }
        }
        if op=="reduce"{
            w.has_accumulator=args.len()>1;
            w.accumulator=args.get(1).cloned().unwrap_or(Value::Undefined);
        }
        if self.vm_is_proxy(&receiver){
            return self.reflect_suboperation(module,
                crate::vm::ops_async::ReflectContinuation::IteratorProxyStart(w),
                "Reflect.get",vec![receiver,Value::String("next".into())]);
        }
        match self.vm_get_prop_or_accessor(receiver.clone(),Value::String("next".into()))?{
            PropOutcome::Value(next)=>{
                w.next=next;self.vm_iterator_start_complete(module,w)
            }
            PropOutcome::Getter(getter,this_arg)=>{
                w.phase=80;
                self.frames.last_mut().ok_or("Iterator getter missing caller")?.pending_collection
                    .push(CollectionCallback::IteratorWork(w));
                match self.call_function_value(module,getter,this_arg,Vec::new())?{
                    BuiltinOutcome::Direct(next)=>{
                        let mut w=self.vm_iterator_work_pop()?;
                        w.next=next;
                        self.vm_iterator_start_complete(module,w)
                    }
                    other=>Ok(other)
                }
            }
        }
    }

    pub(crate) fn vm_iterator_helper_call(&mut self,module:&BytecodeModule,receiver:Value,method:&str)->Result<BuiltinOutcome,String>{
        let Value::Object(o)=receiver.clone() else{return Err("TypeError: incompatible iterator helper".into());};
        if shape_name_of(&self.heap,o).as_deref()!=Some("IteratorHelper"){
            return Err("TypeError: incompatible iterator helper".into());
        }
        let f=heap_get(&self.heap,o)?.fields.clone();
        if matches!(f.get(5),Some(Value::Number(2.))){return Ok(BuiltinOutcome::Direct(self.make_iter_result(Value::Undefined,true)?));}
        if matches!(f.get(5),Some(Value::Number(1.))){return Err("TypeError: iterator helper is already running".into());}
        let op=match &f[2]{Value::String(s)=>s.clone(),_=>return Err("TypeError: invalid iterator helper kind".into())};
        if matches!(op.as_str(),"zip"|"zipKeyed"){
            return self.vm_zip_helper_call(module,receiver,method);
        }
        let mut w=self.iterator_work_new(f[0].clone(),f[1].clone(),&op,f[3].clone(),Some(receiver));
        w.index=crate::vm::helpers::as_f64(&f[4]).unwrap_or(0.);
        w.limit=crate::vm::helpers::as_f64(&f[3]).unwrap_or(0.);
        w.partial=f[9]==Value::Bool(true);
        w.inner=f[6].clone();
        w.inner_next=f[7].clone();
        if let Value::Object(a)=&f[8]{
            w.values=heap_get(&self.heap,*a)?.fields.clone();
        }
        w.returning=method=="return";
        heap_get_mut(&mut self.heap,o)?.fields[5]=Value::Number(1.);
        let outcome=self.vm_iterator_drive(module,w,None);
        // Once the helper's own native step/return has completed abruptly,
        // it is exhausted. Otherwise a later .next() wrongly throws
        // "already running" forever. Guest-pushed completions are handled
        // separately by the VM unwind continuation (which also marks done).
        if matches!(outcome,Err(_)|Ok(BuiltinOutcome::Raise(_))) {
            if let Ok(h)=heap_get_mut(&mut self.heap,o){
                if h.fields.len()>5 {h.fields[5]=Value::Number(2.);}
            }
        }
        outcome
    }

    pub(crate) fn vm_iterator_wrapper_call(&mut self,module:&BytecodeModule,receiver:Value,method:&str)->Result<BuiltinOutcome,String>{
        let Value::Object(o)=receiver else{return Err("TypeError: incompatible iterator wrapper".into());};
        if shape_name_of(&self.heap,o).as_deref()!=Some("IteratorWrapper"){
            return Err("TypeError: incompatible iterator wrapper".into());
        }
        let f=heap_get(&self.heap,o)?.fields.clone();
        let iter=f[0].clone();
        if method=="next"{return self.call_function_value(module,f[1].clone(),iter,Vec::new());}
        if self.vm_is_proxy(&iter){
            return self.reflect_suboperation(module,
                crate::vm::ops_async::ReflectContinuation::IteratorWrapperReturn{
                    iter:iter.clone()
                },"Reflect.get",vec![iter,Value::String("return".into())]);
        }
        let ret=match self.vm_get_prop_or_accessor(iter.clone(),Value::String("return".into()))?{
            PropOutcome::Value(v)=>v,
            PropOutcome::Getter(..)=>return Err("TypeError: iterator return getter needs continuation".into())
        };
        if matches!(ret,Value::Undefined|Value::Null){
            return Ok(BuiltinOutcome::Direct(self.make_iter_result(Value::Undefined,true)?));
        }
        self.call_function_value(module,ret,iter,Vec::new())
    }

    pub(crate) fn vm_iterator_wrapper_return_after_proxy_get(
        &mut self,module:&BytecodeModule,iter:Value,ret:Value)
        ->Result<BuiltinOutcome,String>{
        if matches!(ret,Value::Null|Value::Undefined){
            return Ok(BuiltinOutcome::Direct(self.make_iter_result(Value::Undefined,true)?));
        }
        if !self.reflect_callable(&ret){
            return Err("TypeError: iterator return is not callable".into());
        }
        self.call_function_value(module,ret,iter,Vec::new())
    }

    fn vm_iterator_end(&mut self,w:IteratorWorkState,done:bool,result:Value)->Result<BuiltinOutcome,String>{
        let throwing=w.pending_throw.clone();
        if let Some(Value::Object(o))=w.helper {
            let buffer=if matches!(w.op.as_str(),"chunks"|"windows")&&!w.values.is_empty(){
                Some(self.make_array_value(w.values.clone()))
            }else{None};
            let h=heap_get_mut(&mut self.heap,o)?;
            if h.fields.len()>=10{
                h.fields[4]=Value::Number(w.index);
                h.fields[5]=Value::Number(if done{2.}else{0.});
                h.fields[8]=buffer.unwrap_or(Value::Undefined);
                h.fields[6]=w.inner;
                h.fields[7]=w.inner_next;
            }
            if let Some(v)=throwing{return Ok(BuiltinOutcome::Raise(v));}
            return Ok(BuiltinOutcome::Direct(self.make_iter_result(if done{Value::Undefined}else{result},done)?));
        }
        if let Some(v)=throwing{return Ok(BuiltinOutcome::Raise(v));}
        Ok(BuiltinOutcome::Direct(result))
    }

    fn vm_iterator_default_result(&mut self,w:&IteratorWorkState)->Result<Value,String>{
        Ok(match w.op.as_str(){
            "toArray"=>self.make_array_value(w.values.clone()),
            "sumPrecise"=>{
                let mut sum=crate::runtime::math::PreciseSum::new();
                for v in &w.values {sum.push(crate::vm::helpers::as_f64(v)?);}
                Value::Number(sum.finish())
            },
            "AggregateError"=>{
                let arr=self.make_array_value(w.values.clone());
                let Value::Object(o)=w.arg else{return Err("invalid AggregateError instance".into());};
                self.shape_transition_add(o,"errors",arr)?;
                self.property_attrs.insert((o.0,"errors".into()),(true,false,true));
                Value::Object(o)
            },
            "reduce" if !w.has_accumulator=>return Err("TypeError: reduce of empty iterator without initial value".into()),
            "reduce"=>w.accumulator.clone(),
            "every"=>Value::Bool(true),
            "some"|"includes"=>Value::Bool(false),
            "find"|"forEach"|"dispose"=>Value::Undefined,
            "join"=>{
                let sep=w.result.string_units().ok_or("TypeError: join separator corrupted")?;
                let mut text=Vec::new();
                for (i,item) in w.values.iter().enumerate(){
                    if i>0{text.extend_from_slice(&sep);}
                    let Some(units)=item.string_units()else{
                        return Err("TypeError: join content corrupted".into());
                    };
                    text.extend_from_slice(&units);
                }
                Value::from_utf16_units(text)
            },
            _=>Value::Undefined
        })
    }

    pub(crate) fn vm_iterator_drive(&mut self,module:&BytecodeModule,mut w:IteratorWorkState,mut delivered:Option<Value>)->Result<BuiltinOutcome,String>{
        macro_rules! call_guest {($fun:expr,$recv:expr,$args:expr,$phase:expr)=>{{
            w.phase=$phase;
            self.frames.last_mut().ok_or("no iterator caller frame")?.pending_collection.push(CollectionCallback::IteratorWork(w));
            let outcome=self.call_function_value(module,$fun,$recv,$args);
            match outcome {
                Ok(BuiltinOutcome::Direct(v))=>{
                    w=self.vm_iterator_work_pop()?;
                    delivered=Some(v);
                    continue;
                }
                Ok(BuiltinOutcome::Pushed)=>return Ok(BuiltinOutcome::Pushed),
                Ok(BuiltinOutcome::Raise(v))=>{
                    let state=self.vm_iterator_work_pop()?;
                    return Ok(BuiltinOutcome::Raise(state.pending_throw.unwrap_or(v)));
                }
                Err(e)=>{
                    let state=self.vm_iterator_work_pop()?;
                    if crate::vm::helpers::js_exception(&e).is_some(){
                        if let Some(original)=state.pending_throw{return Ok(BuiltinOutcome::Raise(original));}
                    }
                    return Err(e);
                }
            }
        }};}
        loop{
            match w.phase {
                // Observable ToString for join's separator and contents.
                // A guest call can suspend, and the original object is kept
                // alive in w.mapped through canonical GC root remapping.
                120=>{
                    let obj=w.mapped.clone();
                    match self.vm_get_prop_or_accessor(obj,
                        Value::Symbol(crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap()))?{
                        PropOutcome::Value(v)=>{w.phase=121;delivered=Some(v);continue;}
                        PropOutcome::Getter(f,recv)=>call_guest!(f,recv,Vec::new(),121),
                    }
                }
                121=>{
                    let method=delivered.take().ok_or("missing join @@toPrimitive method")?;
                    if matches!(method,Value::Undefined|Value::Null){w.phase=123;continue;}
                    if !self.reflect_callable(&method){
                        return self.vm_iterator_start_error(module,w.source,&w.op,w.arg,
                            "TypeError","join @@toPrimitive is not callable");
                    }
                    let this=w.mapped.clone();
                    call_guest!(method,this,vec![Value::String("string".into())],122);
                }
                122=>{
                    let v=delivered.take().ok_or("missing join @@toPrimitive result")?;
                    return self.vm_iterator_join_finish_conversion(module,w,v);
                }
                123=>{
                    let obj=w.mapped.clone();
                    match self.vm_get_prop_or_accessor(obj,Value::String("toString".into()))?{
                        PropOutcome::Value(v)=>{w.phase=124;delivered=Some(v);continue;}
                        PropOutcome::Getter(f,recv)=>call_guest!(f,recv,Vec::new(),124),
                    }
                }
                124=>{
                    let method=delivered.take().ok_or("missing join toString method")?;
                    if !self.reflect_callable(&method){w.phase=126;continue;}
                    let this=w.mapped.clone();
                    call_guest!(method,this,Vec::new(),125);
                }
                125=>{
                    let v=delivered.take().ok_or("missing join toString result")?;
                    if self.reflect_object(&v){w.phase=126;continue;}
                    return self.vm_iterator_join_finish_conversion(module,w,v);
                }
                126=>{
                    let obj=w.mapped.clone();
                    match self.vm_get_prop_or_accessor(obj,Value::String("valueOf".into()))?{
                        PropOutcome::Value(v)=>{w.phase=127;delivered=Some(v);continue;}
                        PropOutcome::Getter(f,recv)=>call_guest!(f,recv,Vec::new(),127),
                    }
                }
                127=>{
                    let method=delivered.take().ok_or("missing join valueOf method")?;
                    if !self.reflect_callable(&method){
                        return self.vm_iterator_start_error(module,w.source,&w.op,w.arg,
                            "TypeError","join object cannot convert to primitive");
                    }
                    let this=w.mapped.clone();
                    call_guest!(method,this,Vec::new(),128);
                }
                128=>{
                    let v=delivered.take().ok_or("missing join valueOf result")?;
                    return self.vm_iterator_join_finish_conversion(module,w,v);
                }
                100=>{
                    let obj=w.arg.clone();
                    match self.vm_get_prop_or_accessor(obj,
                        Value::Symbol(crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap()))?{
                        PropOutcome::Value(v)=>{w.phase=101;delivered=Some(v);continue;}
                        PropOutcome::Getter(f,this)=>call_guest!(f,this,Vec::new(),101),
                    }
                }
                101=>{
                    let method=delivered.take().ok_or("missing limit @@toPrimitive")?;
                    if matches!(method,Value::Undefined|Value::Null){w.phase=104;continue;}
                    if !self.reflect_callable(&method){
                        return self.vm_iterator_start_error(module,w.source,
                            &w.op,w.arg,"TypeError","@@toPrimitive not callable");
                    }
                    let arg=w.arg.clone();
                    call_guest!(method,arg,vec![Value::String("number".into())],102);
                }
                102=>{
                    let result=delivered.take().ok_or("missing limit primitive result")?;
                    if self.reflect_object(&result){
                        return self.vm_iterator_start_error(module,w.source,
                            &w.op,w.arg,"TypeError","@@toPrimitive returned an object");
                    }
                    return self.vm_iterator_numeric_limit_finish(module,w,result);
                }
                104=>{
                    let obj=w.arg.clone();
                    match self.vm_get_prop_or_accessor(obj,Value::String("valueOf".into()))?{
                        PropOutcome::Value(v)=>{w.phase=105;delivered=Some(v);continue;}
                        PropOutcome::Getter(f,this)=>call_guest!(f,this,Vec::new(),105),
                    }
                }
                105=>{
                    let method=delivered.take().ok_or("missing limit valueOf method")?;
                    if !self.reflect_callable(&method){w.phase=107;continue;}
                    let obj=w.arg.clone();call_guest!(method,obj,Vec::new(),106);
                }
                106=>{
                    let result=delivered.take().ok_or("missing limit valueOf result")?;
                    if self.reflect_object(&result){w.phase=107;continue;}
                    return self.vm_iterator_numeric_limit_finish(module,w,result);
                }
                107=>{
                    let obj=w.arg.clone();
                    match self.vm_get_prop_or_accessor(obj,Value::String("toString".into()))?{
                        PropOutcome::Value(v)=>{w.phase=108;delivered=Some(v);continue;}
                        PropOutcome::Getter(f,this)=>call_guest!(f,this,Vec::new(),108),
                    }
                }
                108=>{
                    let method=delivered.take().ok_or("missing limit toString method")?;
                    if !self.reflect_callable(&method){
                        return self.vm_iterator_start_error(module,w.source,
                            &w.op,w.arg,"TypeError","cannot convert limit object to primitive");
                    }
                    let obj=w.arg.clone();call_guest!(method,obj,Vec::new(),109);
                }
                109=>{
                    let result=delivered.take().ok_or("missing limit toString result")?;
                    if self.reflect_object(&result){
                        return self.vm_iterator_start_error(module,w.source,
                            &w.op,w.arg,"TypeError","cannot convert limit object to primitive");
                    }
                    return self.vm_iterator_numeric_limit_finish(module,w,result);
                }
                80=>{
                    w.next=delivered.take().ok_or("missing iterator next getter result")?;
                    return self.vm_iterator_start_complete(module,w);
                }
                0=>{
                    if w.op=="concat"{
                        if w.returning {
                            if matches!(w.inner,Value::Undefined){
                                return self.vm_iterator_end(w,true,Value::Undefined);
                            }
                            w.phase=50;continue;
                        }
                        if matches!(w.inner,Value::Undefined){w.phase=70;continue;}
                        if !self.reflect_callable(&w.inner_next){
                            return Err("TypeError: Iterator.concat next is not callable".into());
                        }
                        let next=w.inner_next.clone();let iter=w.inner.clone();
                        call_guest!(next,iter,Vec::new(),60);
                    }
                    if w.returning || w.op=="take"&&w.index>=w.limit || w.op=="dispose" {
                        w.result=Value::Undefined;
                        w.phase=if w.op=="flatMap"&&!matches!(w.inner,Value::Undefined){50}else{20};
                        continue;
                    }
                    if w.op=="flatMap"&&!matches!(w.inner,Value::Undefined){
                        let next=w.inner_next.clone();let iter=w.inner.clone();
                        if !self.reflect_callable(&next){
                            let reason=self.vm_make_error("TypeError",
                                "flatMap inner next is not callable")?;
                            w.pending_throw=Some(reason);w.returning=true;w.phase=20;continue;
                        }
                        call_guest!(next,iter,Vec::new(),30);
                    }
                    if matches!(w.op.as_str(),"windows"|"chunks")&&w.index<0. {
                        return self.vm_iterator_end(w,true,Value::Undefined);
                    }
                    if w.op=="windows"&&w.values.len()>=w.limit as usize&&!w.values.is_empty(){
                        w.values.remove(0);
                    }
                    if !self.reflect_callable(&w.next){return Err("TypeError: iterator next is not callable".into());}
                    let next=w.next.clone();let iter=w.source.clone();
                    call_guest!(next,iter,Vec::new(),1);
                }
                1=>{
                    let result=delivered.take().ok_or("missing iterator result")?;
                    if !self.reflect_object(&result){return Err("TypeError: iterator next result is not an object".into());}
                    w.current=result.clone();
                    if self.vm_is_proxy(&result){
                        w.phase=2;
                        return self.reflect_suboperation(module,
                            crate::vm::ops_async::ReflectContinuation::IteratorProxyWork(w),
                            "Reflect.get",vec![result,Value::String("done".into())]);
                    }
                    match self.vm_get_prop_or_accessor(result,Value::String("done".into()))?{
                        PropOutcome::Value(v)=>{w.phase=2;delivered=Some(v);continue;}
                        PropOutcome::Getter(getter,recv)=>call_guest!(getter,recv,Vec::new(),2),
                    }
                }
                2=>{
                    let done=delivered.take().ok_or("missing iterator done")?;
                    if crate::vm::helpers::to_boolean_heap(&self.heap,&done){
                        if w.op=="chunks"&&!w.values.is_empty()&&!w.closed_window{
                            w.closed_window=true;
                            let out=self.make_array_value(std::mem::take(&mut w.values));
                            w.index=-1.;
                            return self.vm_iterator_end(w,false,out);
                        }
                        if w.op=="windows"&&!w.values.is_empty()&&w.index<w.limit&&w.partial{
                            let out=self.make_array_value(std::mem::take(&mut w.values));
                            w.index=-1.;
                            return self.vm_iterator_end(w,false,out);
                        }
                        let answer=self.vm_iterator_default_result(&w)?;
                        return self.vm_iterator_end(w,true,answer);
                    }
                    let result=w.current.clone();
                    if self.vm_is_proxy(&result){
                        w.phase=3;
                        return self.reflect_suboperation(module,
                            crate::vm::ops_async::ReflectContinuation::IteratorProxyWork(w),
                            "Reflect.get",vec![result,Value::String("value".into())]);
                    }
                    match self.vm_get_prop_or_accessor(result,Value::String("value".into()))?{
                        PropOutcome::Value(v)=>{w.phase=3;delivered=Some(v);continue;}
                        PropOutcome::Getter(getter,recv)=>call_guest!(getter,recv,Vec::new(),3),
                    }
                }
                3=>{
                    let v=delivered.take().ok_or("missing iterator value")?;
                    w.current=v.clone();
                    let index=w.index;
                    w.index+=1.;
                    match w.op.as_str(){
                        "map"|"filter"|"flatMap"|"forEach"|"some"|"every"|"find"=>{
                            let func=w.arg.clone();
                            call_guest!(func,Value::Undefined,vec![v,Value::Number(index)],4);
                        }
                        "reduce"=>{
                            if !w.has_accumulator {
                                w.accumulator=v;w.has_accumulator=true;w.phase=0;continue;
                            }
                            let func=w.arg.clone();
                            let acc=w.accumulator.clone();
                            call_guest!(func,Value::Undefined,vec![acc,v,Value::Number(index)],4);
                        }
                        "take"=>return self.vm_iterator_end(w,false,v),
                        "drop"=>{
                            if index>=w.limit{return self.vm_iterator_end(w,false,v);}
                            w.phase=0;continue;
                        }
                        "sumPrecise"|"AggregateError"=>{
                            if w.op=="sumPrecise"&&!matches!(&v,Value::Number(_)|Value::Float(_)|Value::Int(_)){
                                w.pending_throw=Some(self.vm_make_error("TypeError","Math.sumPrecise requires Numbers")?);w.phase=20;continue;
                            }
                            if w.values.len()>=1_000_000{
                                w.pending_throw=Some(self.vm_make_error("RangeError","iterable result too large")?);w.phase=20;continue;
                            }
                            w.values.push(v);w.phase=0;continue;
                        }
                        "toArray"=>{
                            if w.values.len()>=1_000_000{return Err("RangeError: iterator result too large".into());}
                            w.values.push(v);w.phase=0;continue;
                        }
                        "includes"=>{
                            let equal=crate::runtime::coercion::numeric_same_value(&v,&w.arg,true)
                                .unwrap_or_else(||crate::vm::helpers::same_value_heap(&self.heap,&v,&w.arg));
                            if index>=w.limit && equal {
                                w.result=Value::Bool(true);w.phase=20;continue;
                            }
                            w.phase=0;continue;
                        }
                        "join"=>{
                            if self.reflect_object(&v){
                                w.mapped=v;w.partial=true;w.phase=120;continue;
                            }
                            let text=match self.vm_iterator_join_primitive_text(&v,true){
                                Ok(v)=>v,
                                Err(e)=>{
                                    let (kind,msg)=crate::vm::helpers::js_exception(&e)
                                        .unwrap_or(("TypeError","invalid join content"));
                                    return self.vm_iterator_start_error(module,w.source,
                                        &w.op,w.arg,kind,msg);
                                }
                            };
                            w.values.push(text);w.phase=0;continue;
                        }
                        "chunks"|"windows"=>{
                            w.values.push(v);
                            if w.values.len()==w.limit as usize {
                                let out=self.make_array_value(w.values.clone());
                                if w.op=="chunks"{w.values.clear();}
                                return self.vm_iterator_end(w,false,out);
                            }
                            w.phase=0;continue;
                        }
                        other=>return Err(format!("TypeError: unsupported iterator operation {other}")),
                    }
                }
                4=>{
                    let v=delivered.take().ok_or("missing iterator callback result")?;
                    match w.op.as_str(){
                        "map"=>return self.vm_iterator_end(w,false,v),
                        "filter"=>{
                            if crate::vm::helpers::to_boolean_heap(&self.heap,&v){
                                let value=w.current.clone();
                                return self.vm_iterator_end(w,false,value);
                            }
                            w.phase=0;continue;
                        }
                        "reduce"=>{w.accumulator=v;w.phase=0;continue;}
                        "forEach"=>{w.phase=0;continue;}
                        "some"|"every"|"find"=>{
                            let truth=crate::vm::helpers::to_boolean_heap(&self.heap,&v);
                            if w.op=="some"&&truth{
                                w.result=Value::Bool(true);w.phase=20;continue;
                            }
                            if w.op=="every"&&!truth{
                                w.result=Value::Bool(false);w.phase=20;continue;
                            }
                            if w.op=="find"&&truth{
                                w.result=w.current.clone();w.phase=20;continue;
                            }
                            w.phase=0;continue;
                        }
                        "flatMap"=>{
                            if !self.reflect_object(&v){
                                let reason=self.vm_make_error("TypeError",
                                    "flatMap mapper must produce an object")?;
                                w.pending_throw=Some(reason);w.returning=true;
                                w.phase=20;continue;
                            }
                            w.mapped=v;
                            let symbol=Value::Symbol(crate::vm::ops_iter::SYMBOL_ITERATOR);
                            match self.vm_get_prop_or_accessor(w.mapped.clone(),symbol)?{
                                PropOutcome::Value(method)=>{w.phase=40;delivered=Some(method);continue;}
                                PropOutcome::Getter(getter,recv)=>call_guest!(getter,recv,Vec::new(),40)
                            }
                        },
                        _=>return Err("invalid iterator callback continuation".into())
                    }
                }
                60=>{
                    let res=delivered.take().ok_or("missing Iterator.concat next result")?;
                    if !self.reflect_object(&res){
                        return Err("TypeError: Iterator.concat next result must be object".into());
                    }
                    w.current=res.clone();
                    match self.vm_get_prop_or_accessor(res,Value::String("done".into()))?{
                        PropOutcome::Value(v)=>{w.phase=61;delivered=Some(v);continue;}
                        PropOutcome::Getter(f,recv)=>call_guest!(f,recv,Vec::new(),61),
                    }
                }
                61=>{
                    let done=delivered.take().ok_or("missing Iterator.concat done")?;
                    if crate::vm::helpers::to_boolean_heap(&self.heap,&done){
                        w.inner=Value::Undefined;w.inner_next=Value::Undefined;
                        w.phase=0;continue;
                    }
                    let res=w.current.clone();
                    match self.vm_get_prop_or_accessor(res,Value::String("value".into()))?{
                        PropOutcome::Value(v)=>{w.phase=62;delivered=Some(v);continue;}
                        PropOutcome::Getter(f,recv)=>call_guest!(f,recv,Vec::new(),62),
                    }
                }
                62=>{
                    let out=delivered.take().ok_or("missing Iterator.concat value")?;
                    return self.vm_iterator_end(w,false,out);
                }
                70=>{
                    let Value::Object(records)=w.source.clone() else{
                        return Err("TypeError: Iterator.concat storage corrupted".into());
                    };
                    let fields=heap_get(&self.heap,records)?.fields.clone();
                    let cursor=w.index as usize;
                    if cursor>=fields.len()/2{
                        return self.vm_iterator_end(w,true,Value::Undefined);
                    }
                    w.mapped=fields[cursor*2].clone();
                    let method=fields[cursor*2+1].clone();
                    let item=w.mapped.clone();
                    call_guest!(method,item,Vec::new(),71);
                }
                71=>{
                    let inner=delivered.take().ok_or("missing Iterator.concat iterator")?;
                    if !self.reflect_object(&inner){
                        return Err("TypeError: Iterator.concat iterator is not an object".into());
                    }
                    w.inner=inner;w.phase=72;continue;
                }
                72=>{
                    match self.vm_get_prop_or_accessor(w.inner.clone(),Value::String("next".into()))?{
                        PropOutcome::Value(v)=>{w.phase=73;delivered=Some(v);continue;}
                        PropOutcome::Getter(f,recv)=>call_guest!(f,recv,Vec::new(),73)
                    }
                }
                73=>{
                    w.inner_next=delivered.take().ok_or("missing Iterator.concat next method")?;
                    w.mapped=Value::Undefined;
                    w.index+=1.;
                    w.phase=0;continue;
                }
                30=>{
                    let res=delivered.take().ok_or("missing flatMap inner result")?;
                    if !self.reflect_object(&res){return Err("TypeError: flatMap inner iterator result is not object".into());}
                    w.current=res.clone();
                    match self.vm_get_prop_or_accessor(res,Value::String("done".into()))?{
                        PropOutcome::Value(v)=>{w.phase=31;delivered=Some(v);continue;}
                        PropOutcome::Getter(getter,recv)=>call_guest!(getter,recv,Vec::new(),31)
                    }
                }
                31=>{
                    let done=delivered.take().ok_or("missing flatMap inner done")?;
                    if crate::vm::helpers::to_boolean_heap(&self.heap,&done){
                        w.inner=Value::Undefined;w.inner_next=Value::Undefined;
                        w.phase=0;continue;
                    }
                    let res=w.current.clone();
                    match self.vm_get_prop_or_accessor(res,Value::String("value".into()))?{
                        PropOutcome::Value(v)=>{w.phase=32;delivered=Some(v);continue;}
                        PropOutcome::Getter(getter,recv)=>call_guest!(getter,recv,Vec::new(),32)
                    }
                }
                32=>{
                    let item=delivered.take().ok_or("missing flatMap inner value")?;
                    return self.vm_iterator_end(w,false,item);
                }
                40=>{
                    let method=delivered.take().ok_or("missing flatMap iterable method")?;
                    if matches!(method,Value::Undefined|Value::Null){
                        w.inner=w.mapped.clone();w.phase=42;continue;
                    }
                    if !self.reflect_callable(&method){
                        let reason=self.vm_make_error("TypeError","flatMap @@iterator is not callable")?;
                        w.pending_throw=Some(reason);w.returning=true;w.phase=20;continue;
                    }
                    let iter=w.mapped.clone();
                    call_guest!(method,iter,Vec::new(),41);
                }
                41=>{
                    let inner=delivered.take().ok_or("missing flatMap iterator")?;
                    if !self.reflect_object(&inner){
                        let reason=self.vm_make_error("TypeError","flatMap iterator is not object")?;
                        w.pending_throw=Some(reason);w.returning=true;w.phase=20;continue;
                    }
                    w.inner=inner;w.phase=42;continue;
                }
                42=>{
                    if !self.reflect_object(&w.inner){return Err("TypeError: invalid flatMap inner iterator".into());}
                    match self.vm_get_prop_or_accessor(w.inner.clone(),Value::String("next".into()))?{
                        PropOutcome::Value(v)=>{w.phase=43;delivered=Some(v);continue;}
                        PropOutcome::Getter(getter,recv)=>call_guest!(getter,recv,Vec::new(),43)
                    }
                }
                43=>{
                    w.inner_next=delivered.take().ok_or("missing flatMap inner next")?;
                    w.mapped=Value::Undefined;w.phase=0;continue;
                }
                50=>{
                    match self.vm_get_prop_or_accessor(w.inner.clone(),Value::String("return".into()))?{
                        PropOutcome::Value(v)=>{w.phase=51;delivered=Some(v);continue;}
                        PropOutcome::Getter(getter,recv)=>call_guest!(getter,recv,Vec::new(),51)
                    }
                }
                51=>{
                    let ret=delivered.take().ok_or("missing flatMap inner return")?;
                    if matches!(ret,Value::Undefined|Value::Null){
                        w.inner=Value::Undefined;w.inner_next=Value::Undefined;
                        if w.op=="concat"{return self.vm_iterator_end(w,true,Value::Undefined);}
                        w.phase=20;continue;
                    }
                    if !self.reflect_callable(&ret){return Err("TypeError: flatMap inner return not callable".into());}
                    let inner=w.inner.clone();
                    call_guest!(ret,inner,Vec::new(),52);
                }
                52=>{
                    let result=delivered.take().ok_or("missing flatMap inner close result")?;
                    if !self.reflect_object(&result){return Err("TypeError: flatMap inner return result not object".into());}
                    w.inner=Value::Undefined;w.inner_next=Value::Undefined;
                    if w.op=="concat"{return self.vm_iterator_end(w,true,Value::Undefined);}
                    w.phase=20;continue;
                }
                20=>{
                    // IteratorClose: always read 'return' at the time of
                    // close, never at iterator creation.
                    if self.vm_is_proxy(&w.source){
                        let source=w.source.clone();
                        w.phase=21;
                        return self.reflect_suboperation(module,
                            crate::vm::ops_async::ReflectContinuation::IteratorProxyWork(w),
                            "Reflect.get",vec![source,Value::String("return".into())]);
                    }
                    match self.vm_get_prop_or_accessor(w.source.clone(),Value::String("return".into())){
                        Ok(PropOutcome::Value(v))=>{w.phase=21;delivered=Some(v);continue;}
                        Ok(PropOutcome::Getter(getter,recv))=>call_guest!(getter,recv,Vec::new(),21),
                        Err(e)=>{
                            // IteratorClose(throwCompletion) keeps its
                            // incoming throw even when return getter throws.
                            if w.pending_throw.is_some(){
                                return self.vm_iterator_end(w,true,Value::Undefined);
                            }
                            return Err(e);
                        }
                    }
                }
                21=>{
                    let ret=delivered.take().ok_or("missing iterator return method")?;
                    if matches!(ret,Value::Null|Value::Undefined){
                        let answer=w.result.clone();
                        let done=w.helper.is_some();
                        return self.vm_iterator_end(w,done,answer);
                    }
                    if !self.reflect_callable(&ret){
                        if w.pending_throw.is_some(){return self.vm_iterator_end(w,true,Value::Undefined);}
                        return Err("TypeError: iterator return is not callable".into());
                    }
                    let iter=w.source.clone();
                    call_guest!(ret,iter,Vec::new(),22);
                }
                22=>{
                    let result=delivered.take().ok_or("missing iterator return result")?;
                    // IteratorClose(throwCompletion): the *original* throw
                    // wins over the return method's returned value. It is
                    // not required to be an object in this branch (and
                    // user-defined return() commonly returns undefined).
                    // Normal completion still enforces the iterator-result
                    // object requirement.
                    if w.pending_throw.is_none()&&!self.reflect_object(&result){
                        return Err("TypeError: iterator return did not return object".into());
                    }
                    let answer=w.result.clone();
                    let done=w.helper.is_some();
                    return self.vm_iterator_end(w,done,answer);
                }
                _=>return Err("invalid iterator continuation phase".into())
            }
        }
    }
}

