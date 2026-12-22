//! Iterator.zip / Iterator.zipKeyed in the register VM.
//!
//! All observable guest calls run through call_function_value, and all
//! suspended records are visited by canonical GC root remapping.
//! Underlying iterators are acquired at zip() creation; .next() steps
//! them lazily, one row at a time.
use crate::reference::interpreter::Value;
use crate::vm::bytecode::BytecodeModule;
use crate::vm::helpers::{heap_get,heap_get_mut,set_proto_link};
use crate::vm::ops_async::BuiltinOutcome;
use crate::vm::ops_classes::{CollectionCallback,PropOutcome};
use crate::vm::interpreter::Interpreter;

#[derive(Clone,Debug)]
pub struct ZipRecord {
    pub iter:Value,
    pub next:Value,
    pub pad:Value,
    pub key:Value,
    pub active:bool,
}
impl ZipRecord {
    fn visit(&self, f:&mut impl FnMut(&Value)){
        for v in [&self.iter,&self.next,&self.pad,&self.key]{f(v);}
    }
    fn visit_mut(&mut self,f:&mut impl FnMut(&mut Value)){
        for v in [&mut self.iter,&mut self.next,&mut self.pad,&mut self.key]{f(v);}
    }
}
#[derive(Clone,Debug)]
pub struct ZipState {
    pub keyed:bool,
    pub input:Value,
    pub options:Value,
    pub mode:String,
    pub padding:Value,
    pub outer:Value,
    pub outer_next:Value,
    pub outer_done:bool,
    pub padding_iter:Value,
    pub padding_next:Value,
    pub padding_done:bool,
    pub keys:Vec<Value>,
    pub recs:Vec<ZipRecord>,
    pub current:Value,
    pub current_key:Value,
    pub temporary_iter:Value,
    pub result:Vec<Value>,
    pub helper:Option<Value>,
    pub index:usize,
    pub phase:u8,
    pub yielded:bool,
    pub strict_probe:bool,
    pub closing_cursor:usize,
    pub closing_error:Option<Value>,
    pub pending_throw:Option<Value>,
}
impl ZipState {
    pub fn visit_values(&self,mut f:impl FnMut(&Value)){
        for v in [&self.input,&self.options,&self.padding,&self.outer,&self.outer_next,
            &self.padding_iter,&self.padding_next,&self.current,&self.current_key,
            &self.temporary_iter]{f(v);}
        for k in &self.keys{f(k);}
        for r in &self.recs{r.visit(&mut f);}
        for v in &self.result{f(v);}
        if let Some(v)=&self.helper{f(v);}
        if let Some(v)=&self.closing_error{f(v);}
        if let Some(v)=&self.pending_throw{f(v);}
    }
    pub fn visit_values_mut(&mut self,mut f:impl FnMut(&mut Value)){
        for v in [&mut self.input,&mut self.options,&mut self.padding,&mut self.outer,&mut self.outer_next,
            &mut self.padding_iter,&mut self.padding_next,&mut self.current,&mut self.current_key,
            &mut self.temporary_iter]{f(v);}
        for k in &mut self.keys{f(k);}
        for r in &mut self.recs{r.visit_mut(&mut f);}
        for v in &mut self.result{f(v);}
        if let Some(v)=&mut self.helper{f(v);}
        if let Some(v)=&mut self.closing_error{f(v);}
        if let Some(v)=&mut self.pending_throw{f(v);}
    }
}
impl Interpreter {
    fn zip_new(&self,input:Value,options:Value,keyed:bool)->ZipState{
        ZipState{
            keyed,input,options,mode:"shortest".into(),padding:Value::Undefined,
            outer:Value::Undefined,outer_next:Value::Undefined,outer_done:false,
            padding_iter:Value::Undefined,padding_next:Value::Undefined,
            padding_done:false,keys:Vec::new(),recs:Vec::new(),
            current:Value::Undefined,current_key:Value::Undefined,
            temporary_iter:Value::Undefined,result:Vec::new(),
            helper:None,index:0,phase:0,yielded:false,strict_probe:false,
            closing_cursor:0,closing_error:None,pending_throw:None,
        }
    }
    /// Resume IteratorClose on abrupt completion. Iterate all acquired
    /// records in reverse order, and preserve the original thrown value even
    /// if a return callback raises another exception. The iterator whose
    /// IteratorStepValue threw is excluded from IteratorClose.
    pub(crate) fn vm_zip_begin_close_on_throw(
        &mut self,module:&BytecodeModule,mut s:ZipState,error:Value
    )->Result<BuiltinOutcome,String>{
        if s.pending_throw.is_none(){
            if s.helper.is_some(){
                if (60..=63).contains(&s.phase) && s.index<s.recs.len(){
                    s.recs[s.index].active=false;
                }
            }else{
                // During GetIteratorFlattenable the outer iterator is still
                // open and must be closed *after* all previously acquired
                // sources (the outer source was acquired first).
                if (20..=24).contains(&s.phase)&&!s.outer_done &&
                    !matches!(s.outer,Value::Undefined){
                    s.recs.insert(0,ZipRecord{
                        iter:s.outer.clone(),next:s.outer_next.clone(),
                        key:Value::Undefined,pad:Value::Undefined,active:true
                    });
                }
                // A padding iterator, when open, is the most recently
                // acquired and therefore must be closed first.
                if (40..=48).contains(&s.phase)&&!s.padding_done &&
                    !matches!(s.padding_iter,Value::Undefined){
                    s.recs.push(ZipRecord{
                        iter:s.padding_iter.clone(),next:s.padding_next.clone(),
                        key:Value::Undefined,pad:Value::Undefined,active:true
                    });
                }
            }
            s.pending_throw=Some(error);
        }
        s.closing_cursor=s.recs.len().min(if (90..=92).contains(&s.phase){
            s.closing_cursor
        }else{s.recs.len()});
        s.phase=90;
        self.vm_zip_drive(module,s,None)
    }

    fn vm_zip_fail_type(&mut self,module:&BytecodeModule,s:ZipState,message:&str)
        ->Result<BuiltinOutcome,String>{
        let reason=self.vm_make_error("TypeError",message)?;
        self.vm_zip_begin_close_on_throw(module,s,reason)
    }

    fn vm_zip_pop(&mut self)->Result<ZipState,String>{
        match self.frames.last_mut().and_then(|f|f.pending_collection.pop()){
            Some(CollectionCallback::Zip(s))=>Ok(s),
            _=>Err("VM zip: missing parked continuation".into())
        }
    }
    pub(crate) fn vm_zip_start(&mut self,module:&BytecodeModule,args:Vec<Value>,keyed:bool)
        ->Result<BuiltinOutcome,String>{
        let input=args.first().cloned().unwrap_or(Value::Undefined);
        let options=args.get(1).cloned().unwrap_or(Value::Undefined);
        if !self.reflect_object(&input){return Err("TypeError: Iterator.zip input must be an object".into());}
        if !matches!(options,Value::Undefined)&&!self.reflect_object(&options){
            return Err("TypeError: Iterator.zip options must be an object".into());
        }
        self.vm_zip_drive(module,self.zip_new(input,options,keyed),None)
    }
    pub(crate) fn vm_zip_helper_call(&mut self,module:&BytecodeModule,receiver:Value,method:&str)
        ->Result<BuiltinOutcome,String>{
        let Value::Object(o)=receiver.clone() else{return Err("TypeError: invalid zip helper receiver".into());};
        let fields=heap_get(&self.heap,o)?.fields.clone();
        if fields.len()<10{return Err("TypeError: invalid zip helper layout".into());}
        if fields[5]==Value::Number(2.) {
            return Ok(BuiltinOutcome::Direct(self.make_iter_result(Value::Undefined,true)?));
        }
        if fields[5]==Value::Number(1.) {
            return Err("TypeError: iterator is already running".into());
        }
        let keyed=fields[2]==Value::String("zipKeyed".into());
        let Value::Object(st)=&fields[0] else{return Err("TypeError: zip helper storage invalid".into());};
        let records=heap_get(&self.heap,*st)?.fields.clone();
        if records.len()%4!=0{return Err("TypeError: zip helper record layout invalid".into());}
        let mut s=self.zip_new(Value::Undefined,Value::Undefined,keyed);
        s.mode=match &fields[3]{Value::String(mode)=>mode.to_string(),_=>return Err("TypeError: zip mode missing".into())};
        for r in records.chunks_exact(4){
            s.recs.push(ZipRecord{
                iter:r[0].clone(),next:r[1].clone(),pad:r[2].clone(),
                key:r[3].clone(),active:!matches!(r[0],Value::Null)
            });
        }
        s.helper=Some(receiver);
        s.phase=if method=="return"{90}else{60};
        s.closing_cursor=s.recs.len();
        heap_get_mut(&mut self.heap,o)?.fields[5]=Value::Number(1.);
        self.vm_zip_drive(module,s,None)
    }
    fn vm_zip_output(&mut self,s:&ZipState)->Result<Value,String>{
        if !s.keyed{return Ok(self.make_array_value(s.result.clone()));}
        use crate::vm::helpers::object_elem_kind;
        let keys=s.recs.iter().map(|r|match &r.key{
            Value::String(v)=>Ok(v.to_string()),
            Value::Symbol(id)=>Ok(format!("@@symbol:{id}")),
            _=>Err("TypeError: zipKeyed invalid key".into())
        }).collect::<Result<Vec<String>,String>>()?;
        let shape=self.heap.create_shape("Object".into(),keys.clone(),
            vec![crate::vm::helpers::dynamic_field_type();keys.len()],0,object_elem_kind());
        let o=self.heap.allocate(shape,keys.len());
        let h=heap_get_mut(&mut self.heap,o)?;
        h.fields=s.result.clone();set_proto_link(h,None);
        for k in keys{self.property_attrs.insert((o.0,k),(true,true,true));}
        Ok(Value::Object(o))
    }
    fn vm_zip_finish(&mut self,mut s:ZipState,out:Option<Value>)->Result<BuiltinOutcome,String>{
        if let Some(Value::Object(h))=s.helper.take(){
            let storage=heap_get(&self.heap,h)?.fields.first().cloned().ok_or("missing zip storage")?;
            let Value::Object(st)=storage else{return Err("TypeError: zip storage no longer object".into());};
            let mut record_fields=Vec::with_capacity(s.recs.len()*4);
            for r in &s.recs{
                record_fields.extend([
                    if r.active{r.iter.clone()}else{Value::Null},
                    if r.active{r.next.clone()}else{Value::Undefined},
                    r.pad.clone(),r.key.clone()
                ]);
            }
            heap_get_mut(&mut self.heap,st)?.fields=record_fields;
            heap_get_mut(&mut self.heap,h)?.fields[5]=Value::Number(if out.is_none(){2.}else{0.});
            if let Some(err)=s.pending_throw{return Ok(BuiltinOutcome::Raise(err));}
            return Ok(BuiltinOutcome::Direct(self.make_iter_result(
                out.clone().unwrap_or(Value::Undefined),out.is_none())?));
        }
        if let Some(e)=s.pending_throw{return Ok(BuiltinOutcome::Raise(e));}
        Err("TypeError: zip creation did not finish".into())
    }
    fn vm_zip_make_helper(&mut self,s:ZipState)->Result<BuiltinOutcome,String>{
        let mut records=Vec::with_capacity(s.recs.len()*4);
        for r in s.recs{
            records.extend([r.iter,r.next,r.pad,r.key]);
        }
        let storage=self.make_array_value(records);
        let shape=self.heap.create_shape("IteratorHelper".into(),vec![
            "«iter»".into(),"«next»".into(),"«kind»".into(),"«arg»".into(),
            "«count»".into(),"«state»".into(),"«inner»".into(),"«innerNext»".into(),
            "«buffer»".into(),"«partial»".into()],
            vec![crate::vm::helpers::dynamic_field_type();10],0,
            crate::vm::helpers::object_elem_kind());
        let h=self.heap.allocate(shape,10);
        let parent=self.builtin_proto_for("IteratorHelper");
        let f=heap_get_mut(&mut self.heap,h)?;
        f.fields=vec![storage,Value::Undefined,
            Value::String(if s.keyed{"zipKeyed".into()}else{"zip".into()}),
            Value::String(s.mode.into()),Value::Number(0.),Value::Number(0.),
            Value::Undefined,Value::Undefined,Value::Undefined,Value::Bool(false)];
        set_proto_link(f,Some(parent));
        Ok(BuiltinOutcome::Direct(Value::Object(h)))
    }

    // The 'phase' controls all recursive guest calls; no state is retained in
    // the Rust recursion stack while a guest frame is executing.
    pub(crate) fn vm_zip_drive(&mut self,module:&BytecodeModule,mut s:ZipState,mut value:Option<Value>)
        ->Result<BuiltinOutcome,String>{
        macro_rules! guest {($func:expr,$this:expr,$args:expr,$resume:expr)=>{{
            s.phase=$resume;
            self.frames.last_mut().ok_or("zip guest caller missing")?
                .pending_collection.push(CollectionCallback::Zip(s));
            match self.call_function_value(module,$func,$this,$args){
                Ok(BuiltinOutcome::Direct(v))=>{
                    s=self.vm_zip_pop()?;value=Some(v);continue;
                }
                Ok(BuiltinOutcome::Pushed)=>return Ok(BuiltinOutcome::Pushed),
                Ok(BuiltinOutcome::Raise(e))=>{
                    s=self.vm_zip_pop()?;
                    return self.vm_zip_begin_close_on_throw(module,s,e);
                }
                Err(e)=>{
                    s=self.vm_zip_pop()?;
                    if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                        let reason=self.vm_make_error(kind,msg)?;
                        return self.vm_zip_begin_close_on_throw(module,s,reason);
                    }
                    return Err(e);
                }
            }
        }};}
        macro_rules! get {($recv:expr,$key:expr,$resume:expr)=>{{
            let recv=$recv;let key=$key;
            match self.vm_get_prop_or_accessor(recv.clone(),key){
                Ok(PropOutcome::Value(v))=>{s.phase=$resume;value=Some(v);continue;}
                Ok(PropOutcome::Getter(f,this))=>guest!(f,this,Vec::new(),$resume),
                Err(e)=>{
                    if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                        let reason=self.vm_make_error(kind,msg)?;
                        if s.phase==90 {
                            if s.pending_throw.is_none(){s.pending_throw=Some(reason);}
                            continue;
                        }
                        return self.vm_zip_begin_close_on_throw(module,s,reason);
                    }
                    return Err(e);
                }
            }
        }};}
        loop{
            match s.phase {
                0=>{if matches!(s.options,Value::Undefined){s.phase=2;continue;}
                    let opts=s.options.clone();get!(opts,Value::String("mode".into()),1);
                }
                1=>{
                    let mode=value.take().ok_or("zip options mode getter missing")?;
                    s.mode=match mode{
                        Value::Undefined=>"shortest".into(),
                        Value::String(v) if matches!(v.as_str(),"shortest"|"longest"|"strict")=>v.to_string(),
                        _=>return Err("TypeError: invalid zip mode".into())
                    };
                    s.phase=2;continue;
                }
                2=>{
                    if s.mode!="longest"||matches!(s.options,Value::Undefined){s.phase=4;continue;}
                    let opts=s.options.clone();get!(opts,Value::String("padding".into()),3);
                }
                3=>{
                    s.padding=value.take().ok_or("zip options padding getter missing")?;
                    if !matches!(s.padding,Value::Undefined)&&!self.reflect_object(&s.padding){
                        return Err("TypeError: Iterator.zip padding must be an object".into());
                    }
                    s.phase=4;continue;
                }
                4=>{
                    if s.keyed {
                        if self.vm_is_proxy(&s.input){return Err("TypeError: zipKeyed ownKeys proxy continuation pending".into());}
                        let keys=self.vm_reflect_own_keys(s.input.clone())?;
                        let Value::Object(o)=keys else{return Err("zipKeyed expected ownKeys array".into());};
                        s.keys=heap_get(&self.heap,o)?.fields.clone();
                        s.index=0;s.phase=50;continue;
                    }
                    s.phase=10;continue;
                }
                10=>{
                    let input=s.input.clone();
                    get!(input,Value::Symbol(crate::vm::ops_iter::SYMBOL_ITERATOR),11);
                }
                11=>{
                    let method=value.take().ok_or("zip input @@iterator missing")?;
                    if !self.reflect_callable(&method){return Err("TypeError: Iterator.zip input is not iterable".into());}
                    let input=s.input.clone();guest!(method,input,Vec::new(),12);
                }
                12=>{
                    let iter=value.take().ok_or("zip input iterator missing")?;
                    if !self.reflect_object(&iter){return Err("TypeError: zip outer iterator is not an object".into());}
                    s.outer=iter;s.phase=13;continue;
                }
                13=>{
                    let outer=s.outer.clone();get!(outer,Value::String("next".into()),14);
                }
                14=>{
                    if let Some(next)=value.take(){s.outer_next=next;}
                    if !self.reflect_callable(&s.outer_next){return Err("TypeError: zip outer next must be callable".into());}
                    let next=s.outer_next.clone();let outer=s.outer.clone();
                    guest!(next,outer,Vec::new(),15);
                }
                15=>{
                    let res=value.take().ok_or("zip outer iterator result missing")?;
                    if !self.reflect_object(&res){
                        return self.vm_zip_fail_type(module,s,"zip outer next must return object");
                    }
                    s.current=res.clone();
                    get!(res,Value::String("done".into()),16);
                }
                16=>{
                    let done=value.take().ok_or("zip outer done getter missing")?;
                    if crate::vm::helpers::to_boolean_heap(&self.heap,&done){
                        s.outer_done=true;s.phase=30;continue;
                    }
                    let current=s.current.clone();get!(current,Value::String("value".into()),17);
                }
                17=>{
                    s.current=value.take().ok_or("zip outer item missing")?;
                    s.current_key=Value::Undefined;
                    s.phase=20;continue;
                }
                20=>{
                    if s.recs.len()>=100000{return Err("RangeError: Iterator.zip has too many sources".into());}
                    if !self.reflect_object(&s.current){
                        return self.vm_zip_fail_type(module,s,"zip source must be an object");
                    }
                    let current=s.current.clone();
                    get!(current,Value::Symbol(crate::vm::ops_iter::SYMBOL_ITERATOR),21);
                }
                21=>{
                    let method=value.take().ok_or("zip source @@iterator getter missing")?;
                    if matches!(method,Value::Undefined|Value::Null){
                        s.temporary_iter=s.current.clone();s.phase=23;continue;
                    }
                    if !self.reflect_callable(&method){
                        return self.vm_zip_fail_type(module,s,"zip source @@iterator must be callable");
                    }
                    let current=s.current.clone();guest!(method,current,Vec::new(),22);
                }
                22=>{
                    let iter=value.take().ok_or("zip source iterator missing")?;
                    if !self.reflect_object(&iter){
                        return self.vm_zip_fail_type(module,s,"zip source iterator must be an object");
                    }
                    s.temporary_iter=iter;s.phase=23;continue;
                }
                23=>{
                    let iter=s.temporary_iter.clone();
                    get!(iter,Value::String("next".into()),24);
                }
                24=>{
                    let next=value.take().ok_or("zip source next getter missing")?;
                    s.recs.push(ZipRecord{
                        iter:s.temporary_iter.clone(),next,pad:Value::Undefined,
                        key:s.current_key.clone(),active:true
                    });
                    s.current=Value::Undefined;s.temporary_iter=Value::Undefined;
                    if s.keyed{s.index+=1;s.phase=50;}
                    else{s.phase=14;}
                    continue;
                }
                50=>{
                    if s.index>=s.keys.len(){s.phase=30;continue;}
                    s.current_key=s.keys[s.index].clone();
                    if !self.vm_prop_is_enumerable(s.input.clone(),s.current_key.clone())?{
                        s.index+=1;continue;
                    }
                    let input=s.input.clone();let key=s.current_key.clone();
                    get!(input,key,51);
                }
                51=>{
                    let item=value.take().ok_or("zipKeyed property getter missing")?;
                    if matches!(item,Value::Undefined){s.index+=1;s.phase=50;continue;}
                    s.current=item;s.phase=20;continue;
                }
                30=>{
                    if matches!(s.padding,Value::Undefined){return self.vm_zip_make_helper(s);}
                    if s.keyed{s.index=0;s.phase=31;continue;}
                    s.phase=40;continue;
                }
                31=>{
                    if s.index>=s.recs.len(){return self.vm_zip_make_helper(s);}
                    let key=s.recs[s.index].key.clone();let pad=s.padding.clone();
                    get!(pad,key,32);
                }
                32=>{
                    s.recs[s.index].pad=value.take().ok_or("zipKeyed padding value missing")?;
                    s.index+=1;s.phase=31;continue;
                }
                40=>{
                    let pad=s.padding.clone();get!(pad,Value::Symbol(crate::vm::ops_iter::SYMBOL_ITERATOR),41);
                }
                41=>{
                    let method=value.take().ok_or("zip padding method missing")?;
                    if !self.reflect_callable(&method){return Err("TypeError: zip padding is not iterable".into());}
                    let padding=s.padding.clone();guest!(method,padding,Vec::new(),42);
                }
                42=>{
                    let iter=value.take().ok_or("zip padding iterator missing")?;
                    if !self.reflect_object(&iter){return Err("TypeError: zip padding iterator must be object".into());}
                    s.padding_iter=iter;s.phase=43;continue;
                }
                43=>{
                    let iter=s.padding_iter.clone();get!(iter,Value::String("next".into()),44);
                }
                44=>{
                    if let Some(next)=value.take(){s.padding_next=next;s.index=0;}
                    if s.index>=s.recs.len()||s.padding_done{s.phase=49;continue;}
                    if !self.reflect_callable(&s.padding_next){return Err("TypeError: zip padding next not callable".into());}
                    let next=s.padding_next.clone();let iter=s.padding_iter.clone();
                    guest!(next,iter,Vec::new(),45);
                }
                45=>{
                    let res=value.take().ok_or("zip padding result missing")?;
                    if !self.reflect_object(&res){return Err("TypeError: zip padding result not object".into());}
                    s.current=res.clone();get!(res,Value::String("done".into()),46);
                }
                46=>{
                    let done=value.take().ok_or("zip padding done missing")?;
                    if crate::vm::helpers::to_boolean_heap(&self.heap,&done){
                        s.padding_done=true;s.phase=49;continue;
                    }
                    let res=s.current.clone();get!(res,Value::String("value".into()),47);
                }
                47=>{
                    s.recs[s.index].pad=value.take().ok_or("zip padding value missing")?;
                    s.index+=1;s.phase=44;continue;
                }
                49=>{
                    // The padding iterator must close if not exhausted
                    // (including when there are no zipped input sources).
                    if s.padding_done{return self.vm_zip_make_helper(s);}
                    let iter=s.padding_iter.clone();get!(iter,Value::String("return".into()),48);
                }
                48=>{
                    let ret=value.take().ok_or("zip padding return missing")?;
                    if matches!(ret,Value::Undefined|Value::Null){return self.vm_zip_make_helper(s);}
                    if !self.reflect_callable(&ret){return Err("TypeError: zip padding return not callable".into());}
                    let iter=s.padding_iter.clone();guest!(ret,iter,Vec::new(),52);
                }
                52=>{
                    let result=value.take().ok_or("zip padding close result missing")?;
                    if !self.reflect_object(&result){return Err("TypeError: zip padding return must return object".into());}
                    return self.vm_zip_make_helper(s);
                }
                // Row stepping: exactly one Next per active source, preserving
                // order. A source that is exhausted is never stepped again.
                60=>{
                    if s.index>=s.recs.len() {
                        if !s.yielded{return self.vm_zip_finish(s,None);}
                        let out=self.vm_zip_output(&s)?;
                        return self.vm_zip_finish(s,Some(out));
                    }
                    if !s.recs[s.index].active{
                        let pad=s.recs[s.index].pad.clone();
                        s.result.push(pad);s.index+=1;continue;
                    }
                    let next=s.recs[s.index].next.clone();
                    if !self.reflect_callable(&next){
                        return self.vm_zip_fail_type(module,s,"zip next must be callable");
                    }
                    let iter=s.recs[s.index].iter.clone();
                    guest!(next,iter,Vec::new(),61);
                }
                61=>{
                    let res=value.take().ok_or("zip stepped result missing")?;
                    if !self.reflect_object(&res){
                        return self.vm_zip_fail_type(module,s,"zip next must return object");
                    }
                    s.current=res.clone();get!(res,Value::String("done".into()),62);
                }
                62=>{
                    let done=value.take().ok_or("zip done getter missing")?;
                    if crate::vm::helpers::to_boolean_heap(&self.heap,&done){
                        s.recs[s.index].active=false;
                        if s.mode=="shortest"{
                            s.closing_cursor=s.recs.len();s.phase=90;continue;
                        }
                        if s.mode=="strict" && !s.strict_probe && (s.yielded||s.index>0){
                            s.pending_throw=Some(self.vm_make_error("TypeError","zip iterators have different lengths")?);
                            s.closing_cursor=s.recs.len();s.phase=90;continue;
                        }
                        if s.mode=="strict"{s.strict_probe=true;}
                        s.result.push(s.recs[s.index].pad.clone());
                        s.index+=1;s.phase=60;continue;
                    }
                    if s.strict_probe {
                        s.pending_throw=Some(self.vm_make_error("TypeError","zip iterators have different lengths")?);
                        s.closing_cursor=s.recs.len();s.phase=90;continue;
                    }
                    let result=s.current.clone();get!(result,Value::String("value".into()),63);
                }
                63=>{
                    let item=value.take().ok_or("zip value getter missing")?;
                    s.result.push(item);s.yielded=true;
                    s.index+=1;s.phase=60;continue;
                }
                90=>{
                    if s.closing_cursor==0 {
                        return self.vm_zip_finish(s,None);
                    }
                    s.closing_cursor-=1;
                    let idx=s.closing_cursor;
                    if !s.recs[idx].active{continue;}
                    // Mark consumed before invoking external callbacks to
                    // prevent accidentally closing an iterator twice.
                    s.recs[idx].active=false;
                    let iter=s.recs[idx].iter.clone();
                    get!(iter,Value::String("return".into()),91);
                }
                91=>{
                    let method=value.take().ok_or("zip return getter missing")?;
                    if matches!(method,Value::Undefined|Value::Null){s.phase=90;continue;}
                    if !self.reflect_callable(&method){
                        if s.pending_throw.is_none(){
                            s.pending_throw=Some(self.vm_make_error("TypeError","zip return is not callable")?);
                        }
                        s.phase=90;continue;
                    }
                    let iter=s.recs[s.closing_cursor].iter.clone();
                    guest!(method,iter,Vec::new(),92);
                }
                92=>{
                    let result=value.take().ok_or("zip return result missing")?;
                    if !self.reflect_object(&result) && s.pending_throw.is_none(){
                        s.pending_throw=Some(self.vm_make_error("TypeError","zip return must return object")?);
                    }
                    s.phase=90;continue;
                }
                _=>return Err(format!("invalid Iterator.zip continuation phase {}",s.phase)),
            }
        }
    }
}
