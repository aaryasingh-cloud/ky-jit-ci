//! Map.groupBy and Object.groupBy use VM-suspended guest callbacks and the canonical
//! collection heap. The input IteratorRecord is closed on callback throws.
use crate::reference::interpreter::Value;
use crate::vm::bytecode::BytecodeModule;
use crate::vm::ops_async::BuiltinOutcome;
use crate::vm::ops_classes::{CollectionCallback,PropOutcome};
use crate::vm::interpreter::Interpreter;

#[derive(Clone,Debug)]
pub struct GroupByState{
    pub map:bool,
    pub items:Value,
    pub callback:Value,
    pub iterator:Value,
    pub next:Value,
    pub result:Value,
    pub current:Value,
    pub groups:Vec<(Value,Vec<Value>)>,
    pub index:u64,
    pub phase:u8,
    pub pending_throw:Option<Value>,
}
impl GroupByState{
    pub fn visit_values(&self,mut f:impl FnMut(&Value)){
        for v in [&self.items,&self.callback,&self.iterator,&self.next,&self.result,&self.current]{f(v);}
        if let Some(v)=&self.pending_throw{f(v);}
        for (key,items) in &self.groups{
            f(key);
            for item in items{f(item);}
        }
    }
    pub fn visit_values_mut(&mut self,mut f:impl FnMut(&mut Value)){
        for v in [&mut self.items,&mut self.callback,&mut self.iterator,&mut self.next,&mut self.result,&mut self.current]{f(v);}
        if let Some(v)=&mut self.pending_throw{f(v);}
        for (key,items) in &mut self.groups{
            f(key);
            for item in items{f(item);}
        }
    }
}
impl Interpreter{
    pub(crate) fn vm_map_group_by_start(&mut self,module:&BytecodeModule,args:Vec<Value>)
        ->Result<BuiltinOutcome,String>{
        self.vm_group_by_start(module,args,true)
    }
    pub(crate) fn vm_object_group_by_start(&mut self,module:&BytecodeModule,args:Vec<Value>)
        ->Result<BuiltinOutcome,String>{
        self.vm_group_by_start(module,args,false)
    }
    fn vm_group_by_start(&mut self,module:&BytecodeModule,args:Vec<Value>,map:bool)
        ->Result<BuiltinOutcome,String>{
        let items=args.first().cloned().unwrap_or(Value::Undefined);
        let callback=args.get(1).cloned().unwrap_or(Value::Undefined);
        if matches!(items,Value::Null|Value::Undefined){
            return Err("TypeError: Map.groupBy requires iterable items".into());
        }
        if !self.reflect_callable(&callback){
            return Err("TypeError: Map.groupBy callback must be callable".into());
        }
        let state=GroupByState{
            map,items,callback,iterator:Value::Undefined,next:Value::Undefined,
            result:Value::Undefined,current:Value::Undefined,groups:Vec::new(),
            index:0,phase:0,pending_throw:None
        };
        self.vm_map_group_by_drive(module,state,None)
    }
    fn vm_group_by_pop(&mut self)->Result<GroupByState,String>{
        match self.frames.last_mut().and_then(|f|f.pending_collection.pop()){
            Some(CollectionCallback::GroupBy(s))=>Ok(s),
            _=>Err("Map.groupBy continuation absent".into())
        }
    }
    pub(crate) fn vm_group_by_begin_close(&mut self,module:&BytecodeModule,
        mut state:GroupByState,error:Value)->Result<BuiltinOutcome,String>{
        if state.pending_throw.is_none(){state.pending_throw=Some(error);}
        // IteratorStepValue errors do not close the iterator on their own,
        // but callbacks, output coercions, and index overflow do.
        state.phase=90;
        self.vm_map_group_by_drive(module,state,None)
    }
    fn vm_group_by_finish(&mut self,state:GroupByState)->Result<BuiltinOutcome,String>{
        if let Some(e)=state.pending_throw{return Ok(BuiltinOutcome::Raise(e));}
        if state.map{
            let map=self.vm_construct_map_set("Map",&[])?;
            for (key,values) in state.groups{
                let items=self.make_array_value(values);
                self.vm_map_method(map.clone(),"set",&[key,items])?;
            }
            return Ok(BuiltinOutcome::Direct(map));
        }
        // Object.groupBy's result is a mutable ordinary null-prototype
        // object, not a Map and not an object inheriting __proto__.
        let out=self.vm_new_object()?;
        self.vm_set_proto(out.clone(),Value::Null)?;
        for (key,values) in state.groups{
            let grouped=self.make_array_value(values);
            self.vm_set_prop(out.clone(),key,grouped)?;
        }
        Ok(BuiltinOutcome::Direct(out))
    }
    fn vm_group_by_record(&self,state:&mut GroupByState,key:Value){
        let item=state.current.clone();
        let index=state.groups.iter().position(|(existing,_)|
            crate::runtime::coercion::numeric_same_value(existing,&key,true)
                .unwrap_or_else(||crate::vm::helpers::same_value_heap(&self.heap,existing,&key)));
        match index{
            Some(i)=>state.groups[i].1.push(item),
            None=>state.groups.push((key,vec![item])),
        }
        state.index+=1;state.phase=4;
    }
    pub(crate) fn vm_map_group_by_drive(&mut self,module:&BytecodeModule,
        mut state:GroupByState,mut delivered:Option<Value>)->Result<BuiltinOutcome,String>{
        macro_rules! guest {($fun:expr,$this:expr,$args:expr,$resume:expr)=>{{
            state.phase=$resume;
            self.frames.last_mut().ok_or("Map.groupBy caller absent")?
                .pending_collection.push(CollectionCallback::GroupBy(state));
            let res=self.call_function_value(module,$fun,$this,$args);
            match res{
                Ok(BuiltinOutcome::Direct(v))=>{
                    state=self.vm_group_by_pop()?;delivered=Some(v);continue;
                }
                Ok(BuiltinOutcome::Pushed)=>return Ok(BuiltinOutcome::Pushed),
                Ok(BuiltinOutcome::Raise(e))=>{
                    state=self.vm_group_by_pop()?;
                    if state.pending_throw.is_some(){return Ok(BuiltinOutcome::Raise(state.pending_throw.unwrap()));}
                    if (9..=79).contains(&state.phase){return self.vm_group_by_begin_close(module,state,e);}
                    return Ok(BuiltinOutcome::Raise(e));
                }
                Err(e)=>{
                    state=self.vm_group_by_pop()?;
                    if state.pending_throw.is_some(){return Ok(BuiltinOutcome::Raise(state.pending_throw.unwrap()));}
                    if (9..=79).contains(&state.phase) {
                        if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                            let error=self.vm_make_error(kind,msg)?;
                            return self.vm_group_by_begin_close(module,state,error);
                        }
                    }
                    return Err(e);
                }
            }
        }};}
        macro_rules! get {($receiver:expr,$key:expr,$resume:expr)=>{{
            let receiver=$receiver;let key=$key;
            if self.vm_is_proxy(&receiver){
                // A Proxy `[[Get]]` is a guest `get` trap: it must run exactly
                // once. `Reflect.get` IS the engine's resumable `[[Get]]`, and
                // this builtin runs inside a real caller frame, so the states
                // it parks are chained by `finish_call`: the Reflect states are
                // resolved BEFORE this GroupBy callback (see the pre-drain in
                // `interpreter::finish_call`), so the drive receives the
                // property VALUE — invariant check included — not the trap's
                // raw return. Before this, the synchronous walk read the
                // Proxy's own `«proxyTarget»/«proxyHandler»` slots and answered
                // `undefined`, so `Map.groupBy(proxy)` refused with
                // "requires an iterable" and ran no trap at all.
                state.phase=$resume;
                self.frames.last_mut().ok_or("Map.groupBy caller absent")?
                    .pending_collection.push(CollectionCallback::GroupBy(state));
                match self.vm_reflect_call(module,"Reflect.get",&[receiver.clone(),key.clone()]){
                    Ok(BuiltinOutcome::Direct(v))=>{
                        state=self.vm_group_by_pop()?;delivered=Some(v);continue;
                    }
                    Ok(BuiltinOutcome::Pushed)=>return Ok(BuiltinOutcome::Pushed),
                    Ok(BuiltinOutcome::Raise(e))=>{
                        state=self.vm_group_by_pop()?;
                        if state.pending_throw.is_some(){return Ok(BuiltinOutcome::Raise(state.pending_throw.unwrap()));}
                        if (9..=79).contains(&state.phase){return self.vm_group_by_begin_close(module,state,e);}
                        return Ok(BuiltinOutcome::Raise(e));
                    }
                    Err(e)=>{
                        state=self.vm_group_by_pop()?;
                        if state.pending_throw.is_some(){return Ok(BuiltinOutcome::Raise(state.pending_throw.unwrap()));}
                        if (9..=79).contains(&state.phase){
                            if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                                let reason=self.vm_make_error(kind,msg)?;
                                return self.vm_group_by_begin_close(module,state,reason);
                            }
                        }
                        return Err(e);
                    }
                }
            }
            match self.vm_get_prop_or_accessor(receiver,key){
                Ok(PropOutcome::Value(v))=>{state.phase=$resume;delivered=Some(v);continue;}
                Ok(PropOutcome::Getter(f,recv))=>guest!(f,recv,Vec::new(),$resume),
                Err(e)=>{
                    if (9..=79).contains(&state.phase){
                        if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                            let reason=self.vm_make_error(kind,msg)?;
                            return self.vm_group_by_begin_close(module,state,reason);
                        }
                    }
                    return Err(e);
                }
            }
        }};}
        loop{
            match state.phase{
                0=>{
                    let items=state.items.clone();
                    get!(items,Value::Symbol(crate::vm::ops_iter::SYMBOL_ITERATOR),1);
                }
                1=>{
                    let method=delivered.take().ok_or("Map.groupBy iterator method missing")?;
                    if !self.reflect_callable(&method){
                        return Err("TypeError: Map.groupBy requires an iterable".into());
                    }
                    let items=state.items.clone();
                    guest!(method,items,Vec::new(),2);
                }
                2=>{
                    let iterator=delivered.take().ok_or("Map.groupBy iterator missing")?;
                    if !self.reflect_object(&iterator){
                        return Err("TypeError: Map.groupBy iterator must be object".into());
                    }
                    state.iterator=iterator;state.phase=3;continue;
                }
                3=>{
                    let iterator=state.iterator.clone();
                    get!(iterator,Value::String("next".into()),4);
                }
                4=>{
                    if let Some(next)=delivered.take(){state.next=next;}
                    if !self.reflect_callable(&state.next){
                        return Err("TypeError: Map.groupBy next must be callable".into());
                    }
                    let next=state.next.clone();let iterator=state.iterator.clone();
                    guest!(next,iterator,Vec::new(),5);
                }
                5=>{
                    let result=delivered.take().ok_or("Map.groupBy next result missing")?;
                    if !self.reflect_object(&result){
                        return Err("TypeError: Map.groupBy next must return object".into());
                    }
                    state.result=result.clone();
                    get!(result,Value::String("done".into()),6);
                }
                6=>{
                    let done=delivered.take().ok_or("Map.groupBy done missing")?;
                    if crate::vm::helpers::to_boolean_heap(&self.heap,&done){
                        return self.vm_group_by_finish(state);
                    }
                    let result=state.result.clone();
                    get!(result,Value::String("value".into()),7);
                }
                7=>{
                    state.current=delivered.take().ok_or("Map.groupBy value missing")?;
                    if state.index>=9007199254740991 {
                        let error=self.vm_make_error("TypeError","Map.groupBy maximum array index exceeded")?;
                        return self.vm_group_by_begin_close(module,state,error);
                    }
                    let cb=state.callback.clone();let value=state.current.clone();
                    let idx=state.index as f64;
                    guest!(cb,Value::Undefined,vec![value,Value::Number(idx)],9);
                }
                9=>{
                    let key=delivered.take().ok_or("groupBy callback result missing")?;
                    if state.map {
                        self.vm_group_by_record(&mut state,crate::runtime::collections::normalize_key(key));
                        continue;
                    }
                    if self.reflect_object(&key) {
                        // ToPropertyKey calls ToPrimitive with a string hint;
                        // guest getters and conversions suspend in the VM.
                        state.result=key;state.phase=70;continue;
                    }
                    let key=match crate::vm::helpers::to_prop_key(key){
                        Ok(k)=>k,
                        Err(e)=>{
                            let reason=self.vm_make_error("TypeError",&e)?;
                            return self.vm_group_by_begin_close(module,state,reason);
                        }
                    };
                    self.vm_group_by_record(&mut state,key);continue;
                }
                70=>{
                    let candidate=state.result.clone();
                    get!(candidate,Value::Symbol(crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap()),71);
                }
                71=>{
                    let m=delivered.take().ok_or("missing groupBy @@toPrimitive")?;
                    if matches!(m,Value::Undefined|Value::Null){state.phase=73;continue;}
                    if !self.reflect_callable(&m){
                        let e=self.vm_make_error("TypeError","@@toPrimitive is not callable")?;
                        return self.vm_group_by_begin_close(module,state,e);
                    }
                    let this=state.result.clone();guest!(m,this,vec![Value::String("string".into())],72);
                }
                72=>{
                    let key=delivered.take().ok_or("missing @@toPrimitive result")?;
                    if self.reflect_object(&key){
                        let e=self.vm_make_error("TypeError","@@toPrimitive returned object")?;
                        return self.vm_group_by_begin_close(module,state,e);
                    }
                    let key=crate::vm::helpers::to_prop_key(key)?;
                    self.vm_group_by_record(&mut state,key);continue;
                }
                73=>{
                    let candidate=state.result.clone();
                    get!(candidate,Value::String("toString".into()),74);
                }
                74=>{
                    let method=delivered.take().ok_or("missing groupBy toString")?;
                    if !self.reflect_callable(&method){state.phase=76;continue;}
                    let this=state.result.clone();guest!(method,this,Vec::new(),75);
                }
                75=>{
                    let key=delivered.take().ok_or("missing groupBy toString result")?;
                    if self.reflect_object(&key){state.phase=76;continue;}
                    let key=crate::vm::helpers::to_prop_key(key)?;
                    self.vm_group_by_record(&mut state,key);continue;
                }
                76=>{
                    let candidate=state.result.clone();
                    get!(candidate,Value::String("valueOf".into()),77);
                }
                77=>{
                    let method=delivered.take().ok_or("missing groupBy valueOf")?;
                    if !self.reflect_callable(&method){
                        let e=self.vm_make_error("TypeError","cannot convert groupBy key to primitive")?;
                        return self.vm_group_by_begin_close(module,state,e);
                    }
                    let this=state.result.clone();guest!(method,this,Vec::new(),78);
                }
                78=>{
                    let key=delivered.take().ok_or("missing groupBy valueOf result")?;
                    if self.reflect_object(&key){
                        let e=self.vm_make_error("TypeError","cannot convert groupBy key to primitive")?;
                        return self.vm_group_by_begin_close(module,state,e);
                    }
                    let key=crate::vm::helpers::to_prop_key(key)?;
                    self.vm_group_by_record(&mut state,key);continue;
                }
                90=>{
                    let iterator=state.iterator.clone();
                    if matches!(iterator,Value::Undefined){return self.vm_group_by_finish(state);}
                    get!(iterator,Value::String("return".into()),91);
                }
                91=>{
                    let method=delivered.take().ok_or("Map.groupBy return method missing")?;
                    if matches!(method,Value::Undefined|Value::Null){
                        return self.vm_group_by_finish(state);
                    }
                    if !self.reflect_callable(&method){
                        return self.vm_group_by_finish(state);
                    }
                    let iterator=state.iterator.clone();
                    guest!(method,iterator,Vec::new(),92);
                }
                92=>{
                    // A pending throw is dominant; do not inspect return's
                    // result object when the iterator is closing on throw.
                    return self.vm_group_by_finish(state);
                }
                _=>return Err("invalid Map.groupBy continuation phase".into())
            }
        }
    }
}

