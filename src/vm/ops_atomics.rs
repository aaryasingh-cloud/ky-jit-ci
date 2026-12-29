// JX VM Atomics compatibility (isolated branch, no AST fallback).
use crate::reference::interpreter::{ObjectRef, Value};
use crate::runtime::buffer::ElemType;
use crate::vm::helpers::{bigint_digits, shape_name_of};
use crate::vm::interpreter::Interpreter;
use crate::vm::ops_async::BuiltinOutcome;

impl Interpreter {
    fn atomics_number(&self, value: Option<&Value>) -> Result<f64,String> {
        let x=value.unwrap_or(&Value::Undefined);
        if bigint_digits(&self.heap,x).is_some() {
            return Err("TypeError: Cannot convert BigInt to Number".into());
        }
        crate::runtime::coercion::primitive_to_number(x)
            .ok_or_else(||"TypeError: atomic operand conversion requires a continuation".to_string())?
    }

    fn atomics_integer_bits(&mut self,view:ObjectRef,ty:ElemType,input:Option<&Value>)
        -> Result<(u64,Value),String>
    {
        let input=input.cloned().unwrap_or(Value::Undefined);
        if ty.is_bigint() {
            let bits=self.ta_primitive_bits(view,input.clone())?;
            let original=if let Some(text)=bigint_digits(&self.heap,&input){
                self.vm_make_bigint(text.to_string())
            } else {
                match &input {
                    Value::Bool(v)=>self.vm_make_bigint(if *v{"1"}else{"0"}.into()),
                    Value::String(t)=>{
                        let n=crate::runtime::bigint::string_to_bigint(t)
                            .ok_or("SyntaxError: invalid BigInt atomic operand")?;
                        self.vm_make_bigint(n.to_string())
                    }
                    _=>return Err("TypeError: invalid atomic BigInt operand".into()),
                }
            };
            Ok((bits,original))
        }else{
            let n=self.atomics_number(Some(&input))?;
            let integer=if n.is_nan() || n==0.0 {0.0}else{n.trunc()};
            let bits=if !integer.is_finite(){0}
                else{integer.rem_euclid(4_294_967_296.0) as u64};
            Ok((bits,Value::Number(integer)))
        }
    }

    fn atomics_old_value(&mut self,ty:ElemType,old:u64)->Value {
        match ty {
            ElemType::I8 => Value::Number(old as u8 as i8 as f64),
            ElemType::U8 => Value::Number(old as u8 as f64),
            ElemType::I16 => Value::Number(old as u16 as i16 as f64),
            ElemType::U16 => Value::Number(old as u16 as f64),
            ElemType::I32 => Value::Number(old as u32 as i32 as f64),
            ElemType::U32 => Value::Number(old as u32 as f64),
            ElemType::I64 => self.vm_make_bigint((old as i64).to_string()),
            ElemType::U64 => self.vm_make_bigint(old.to_string()),
            _=>Value::Undefined,
        }
    }

    /// Validate the typed array and backing store before observing any
    /// user-supplied index. Atomics.ValidateAtomicAccess requires this order.
    /// The index's ToIndex runs later using the VM's regular, GC-rooted guest
    /// ToPrimitive continuation, never a host/reference interpreter call.
    pub(crate) fn vm_atomics_validate_view(&self,op:&str,args:&[Value])->Result<(),String>{
        let view=match args.first(){
            Some(Value::Object(o))=>*o,
            _=>return Err("TypeError: Atomics requires integer TypedArray".into()),
        };
        let ty=shape_name_of(&self.heap,view).as_deref()
            .and_then(ElemType::from_ctor)
            .ok_or("TypeError: Atomics requires integer TypedArray")?;
        if matches!(ty,ElemType::F16|ElemType::F32|ElemType::F64|ElemType::U8C){
            return Err("TypeError: Atomics requires integer TypedArray".into());
        }
        let waiting=matches!(op,"wait"|"waitAsync"|"notify");
        if waiting&&!matches!(ty,ElemType::I32|ElemType::I64){
            return Err("TypeError: Atomics wait/notify requires Int32 or BigInt64".into());
        }
        let (buffer,_,_)=self.ta_view(view)
            .ok_or("TypeError: invalid Atomics TypedArray view")?;
        if self.buffers.is_detached(buffer.0){
            return Err("TypeError: detached Atomics TypedArray".into());
        }
        // ValidateTypedArray(accessMode=write) is performed BEFORE
        // ToIndex(index), and before any value operand coercion. In
        // particular immutable backing storage must throw without invoking
        // an observable index.valueOf / @@toPrimitive getter.
        if matches!(op,"store"|"exchange"|"compareExchange"|"add"|"sub"|"and"|"or"|"xor")
            && self.buffers.get(buffer.0).is_some_and(|b|b.immutable){
            return Err("TypeError: immutable atomic buffer".into());
        }
        if matches!(op,"wait"|"waitAsync") &&
           self.buffers.shared_backing(buffer.0).is_none(){
            return Err("TypeError: Atomics.wait requires SharedArrayBuffer".into());
        }
        Ok(())
    }

    pub(crate) fn vm_atomics_builtin(&mut self,op:&str,args:&[Value],length_before:usize)
        -> Result<BuiltinOutcome,String>
    {
        if op=="isLockFree" {
            let n=self.atomics_number(args.first())?;
            let t=if n.is_nan(){0.0}else{n.trunc()};
            return Ok(BuiltinOutcome::Direct(Value::Bool(
                t.is_finite()&&matches!(t as i32,1|2|4|8)&&t>0.0&&t<=8.0
            )));
        }
        if op=="pause"{
            if let Some(x)=args.first(){
                if !matches!(x,Value::Undefined|Value::Int(_)|Value::Number(_)|Value::Float(_)){
                    return Err("TypeError: Atomics.pause hint must be Number".into());
                }
            }
            return Ok(BuiltinOutcome::Direct(Value::Undefined));
        }
        let view=match args.first(){
            Some(Value::Object(o))=>*o,
            _=>return Err("TypeError: Atomics requires integer TypedArray".into()),
        };
        let ty=shape_name_of(&self.heap,view).as_deref().and_then(ElemType::from_ctor)
            .ok_or("TypeError: Atomics requires integer TypedArray")?;
        if matches!(ty,ElemType::F16|ElemType::F32|ElemType::F64|ElemType::U8C){
            return Err("TypeError: Atomics requires integer TypedArray".into());
        }
        let waiting=matches!(op,"wait"|"waitAsync"|"notify");
        if waiting&&!matches!(ty,ElemType::I32|ElemType::I64){
            return Err("TypeError: Atomics wait/notify requires Int32 or BigInt64".into());
        }
        let (buffer,byte_off,_)=self.ta_view(view)
            .ok_or("TypeError: invalid Atomics TypedArray view")?;
        let len=self.ta_length(view);
        let index=self.vm_buffer_index(args.get(1))?;
        // ES ValidateAtomicAccess: the RangeError decision uses the length
        // captured BEFORE the observable index/value coercions
        // (`length_before`), never a length a getter mutated afterwards.
        if index>=length_before {
            return Err("RangeError: atomic index out of bounds".into());
        }
        // Memory-touching operations fail closed when the view the guest
        // left behind is no longer addressable (detached or shrunk during a
        // coercion). `notify` never reads or writes element memory — it only
        // counts waiters on the shared block — so a buffer invalidated
        // during the index coercion simply has no waiters: 0.
        let touches_memory=matches!(op,"load"|"store"|"exchange"|"compareExchange"
            |"add"|"sub"|"and"|"or"|"xor"|"wait"|"waitAsync");
        if self.buffers.is_detached(buffer.0){
            if op=="notify"{return Ok(BuiltinOutcome::Direct(Value::Number(0.0)));}
            if touches_memory{return Err("TypeError: detached Atomics TypedArray".into());}
        }
        if touches_memory && index>=len {
            return Err("TypeError: invalidated atomic TypedArray view".into());
        }
        let bpe=ty.bpe();
        let offset=byte_off.checked_add(index.checked_mul(bpe)
            .ok_or("RangeError: atomic byte offset overflow")?)
            .ok_or("RangeError: atomic byte offset overflow")?;
        let mask=if bpe==8{u64::MAX}else{(1u64<<(bpe*8))-1};
        let shared=self.buffers.shared_backing(buffer.0);
        if matches!(op,"wait"|"waitAsync") && shared.is_none(){
            return Err("TypeError: Atomics.wait requires SharedArrayBuffer".into());
        }
        if op=="load"{
            return Ok(BuiltinOutcome::Direct(self.ta_get_elem(view,index)?));
        }
        if op=="notify" {
            let count=if matches!(args.get(2),None|Some(Value::Undefined)){usize::MAX}
                else{let n=self.atomics_number(args.get(2))?;
                    if n.is_nan()||n<=0.0{0}else if n.is_infinite(){usize::MAX}
                    else{n.trunc() as usize}};
            return Ok(BuiltinOutcome::Direct(Value::Number(
                shared.as_ref().map_or(0,|b|b.wake(offset,count)) as f64
            )));
        }
        if op=="wait"||op=="waitAsync" {
            let (expected,_)=self.atomics_integer_bits(view,ty,args.get(2))?;
            let timeout=if matches!(args.get(3),None|Some(Value::Undefined)){f64::INFINITY}
                else{self.atomics_number(args.get(3))?};
            let timeout=if timeout.is_nan(){f64::INFINITY}else{timeout.max(0.0)};
            let old=self.buffers.read_raw_le(buffer.0,offset,bpe)
                .ok_or("TypeError: invalid atomic read")?;
            let immediate=if (old&mask)!=(expected&mask){Some("not-equal")}
                else if timeout==0.0{Some("timed-out")}else{None};
            if op=="waitAsync" {
                if let Some(value)=immediate {
                    let result=self.vm_new_object()?;
                    self.vm_set_prop(result.clone(),Value::String("async".into()),
                                     Value::Bool(false))?;
                    self.vm_set_prop(result.clone(),Value::String("value".into()),
                                     Value::String(value.into()))?;
                    return Ok(BuiltinOutcome::Direct(result));
                }
                let backing=shared.ok_or("TypeError: Atomics.waitAsync requires SharedArrayBuffer")?;
                let Some(id)=backing.add_async_waiter_if_equal(
                    self.agent_id.unwrap_or(0),offset,bpe,expected,mask) else{
                    // Another agent wrote the value between the initial
                    // comparison and waiter registration. Treat as the
                    // required immediate not-equal result; no lost wakeup.
                    let obj=self.vm_new_object()?;
                    self.vm_set_prop(obj.clone(),Value::String("async".into()),Value::Bool(false))?;
                    self.vm_set_prop(obj.clone(),Value::String("value".into()),
                        Value::String("not-equal".into()))?;
                    return Ok(BuiltinOutcome::Direct(obj));
                };
                let promise=self.vm_pending_promise()?;
                let deadline=timeout.is_finite().then(||
                    std::time::Instant::now()+std::time::Duration::from_secs_f64(
                        timeout.min(1_000_000_000.0)/1000.0));
                self.atomics_async_waiters.push(
                    crate::vm::atomics_async::AsyncAtomicWaiter{
                        promise:promise.clone(),backing,id,deadline,
                    });
                let result=self.vm_new_object()?;
                self.vm_set_prop(result.clone(),Value::String("async".into()),Value::Bool(true))?;
                self.vm_set_prop(result.clone(),Value::String("value".into()),promise)?;
                return Ok(BuiltinOutcome::Direct(result));
            }
            if let Some(value)=immediate{
                return Ok(BuiltinOutcome::Direct(Value::String(value.into())));
            }
            // Worker agents may genuinely suspend on the canonical shared
            // backing (and must remain asleep until notify or timeout).
            // Main-isolate behavior retains its preexisting bounded refusal;
            // no unverified main-thread deadlock is introduced.
            if self.agent_id.is_none() && (!timeout.is_finite()||timeout>250.0){
                return Err("RangeError: Atomics.wait cannot block indefinitely in this context".into());
            }
            let backing=shared.ok_or("TypeError: Atomics.wait requires SharedArrayBuffer")?;
            let delay=timeout.is_finite().then(||
                std::time::Duration::from_secs_f64(timeout.min(100_000_000.0)/1000.0));
            let value=backing.wait(self.agent_id.unwrap_or(0),offset,bpe,expected,mask,delay);
            return Ok(BuiltinOutcome::Direct(Value::String(value.into())));
        }
        if !matches!(op,"store"|"exchange"|"compareExchange"|"add"|"sub"|"and"|"or"|"xor"){
            return Err(format!("TypeError: unknown Atomics operation {op}"));
        }
        let (rhs,original)=self.atomics_integer_bits(view,ty,args.get(2))?;
        let replacement=if op=="compareExchange"{
            self.atomics_integer_bits(view,ty,args.get(3))?.0
        }else{rhs};
        if self.buffers.is_detached(buffer.0)||index>=self.ta_length(view){
            return Err("TypeError: invalidated atomic TypedArray view".into());
        }
        if self.buffers.get(buffer.0).is_some_and(|b|b.immutable){
            return Err("TypeError: immutable atomic buffer".into());
        }
        let old=self.buffers.rmw_raw_le(buffer.0,offset,bpe,|old|{
            let next=match op{
                "store"|"exchange"=>Some(rhs),
                "compareExchange"=>if (old&mask)==(rhs&mask){Some(replacement)}else{None},
                "add"=>Some(old.wrapping_add(rhs)),
                "sub"=>Some(old.wrapping_sub(rhs)),
                "and"=>Some(old&rhs),
                "or"=>Some(old|rhs),
                "xor"=>Some(old^rhs),
                _=>None,
            };
            next.map(|value|value&mask)
        }).ok_or("TypeError: atomic read-modify-write rejected")?;
        if op=="store"{
            return Ok(BuiltinOutcome::Direct(original));
        }
        Ok(BuiltinOutcome::Direct(self.atomics_old_value(ty,old)))
    }
}
