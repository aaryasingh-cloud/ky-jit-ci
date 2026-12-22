//! ECMA-262 Atomics operations.
//!
//! Atomic access is performed against the exact ArrayBuffer backing bytes.
//! SharedArrayBuffer backings live in a cross-agent `SharedBacking`, so
//! writes from one agent thread are immediately visible to the others and
//! blocking `Atomics.wait` parks on the backing's condvar until another
//! agent's `Atomics.notify` wakes it. Nonshared buffers keep the plain
//! single-agent fast path.
use super::{Interpreter, ObjectRef, Value};
use crate::runtime::buffer::{ElemType, SharedBacking};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(super) struct AtomicWaiter {
    pub(super) buffer: ObjectRef,
    pub(super) offset: usize,
    pub(super) deadline: Option<Instant>,
    pub(super) resolve: Value,
    /// For waitAsync on a SharedArrayBuffer: the shared waiter id registered
    /// in the cross-agent backing. Resolved only by the owning agent (during
    /// its own promise drain), never by the notifying thread.
    pub(super) shared: Option<(Arc<SharedBacking>, u64)>,
}

impl Interpreter {
    /// ValidateIntegerTypedArray / ValidateAtomicAccess. Float and clamped
    /// arrays are rejected; wait/notify additionally require Int32/BigInt64.
    fn atomics_target(&mut self, args: &[Value], waitable: bool, write: bool, require_shared: bool)
        -> Result<(ObjectRef, ElemType, usize, ObjectRef, usize),String>
    {
        let view=match args.first() {
            Some(Value::Object(v))=>*v,
            _=>return Err("TypeError: Atomics requires an integer TypedArray".into()),
        };
        let ty=self.shape_name(view).as_deref().and_then(ElemType::from_ctor)
            .ok_or("TypeError: Atomics requires an integer TypedArray")?;
        if waitable {
            if !matches!(ty,ElemType::I32|ElemType::I64) {
                return Err("TypeError: Atomics.wait/notify requires Int32Array or BigInt64Array".into());
            }
        } else if matches!(ty,ElemType::U8C|ElemType::F16|ElemType::F32|ElemType::F64) {
            return Err("TypeError: Atomics requires an integer TypedArray".into());
        }
        if self.view_is_oob(view) {
            return Err("TypeError: detached or out-of-bounds TypedArray".into());
        }
        if write&&self.view_is_immutable(view){return Err("TypeError: immutable atomic buffer".into());}
        let (buffer, offset, _)=self.view_info(view).ok_or("TypeError: invalid TypedArray view")?;
        if require_shared && self.shape_name(buffer).as_deref()!=Some("SharedArrayBuffer") {
            return Err("TypeError: Atomics.wait requires a SharedArrayBuffer".into());
        }
        // ValidateAtomicAccess uses the length of the original witness, not
        // the length after user code runs during index coercion.
        let length=self.ta_length(view);
        let index=self.to_index(args.get(1))?;
        if index>=length { return Err("RangeError: Atomics index out of range".into()); }
        Ok((view,ty,index,buffer,offset+index*ty.bpe()))
    }

    /// ToBigInt / ToNumber once, before touching the data block. BigInts
    /// remain exact 64-bit residues; numeric TAs use ToIntegerOrInfinity.
    fn atomics_operand(&mut self, ty:ElemType, value:Option<&Value>)
        -> Result<(u64,Value),String>
    {
        let v=value.cloned().unwrap_or(Value::Undefined);
        if ty.is_bigint() {
            let prim=if self.property_is_object(&v){self.to_primitive(v,true)?}else{v};
            let original=if self.bigint_digits(&prim).is_some(){prim}
            else if matches!(prim,Value::Bool(_)|Value::String(_)){
                let digits=self.to_bigint(&prim)?;self.make_bigint_decimal(&digits)
            }else{return Err("TypeError: cannot convert to BigInt".into());};
            let bits=self.view_to_bigint_bits(&original)?;
            Ok((bits,original))
        } else {
            let n=self.ta_to_number(&v)?;
            let integer=if n.is_nan() || n==0.0 {0.0} else {n.trunc()};
            let bits=if !integer.is_finite() {0} else {
                // The remainder is computed in floating point only for
                // Number-based integer arrays with <=32-bit elements.
                integer.rem_euclid(4_294_967_296.0) as u64
            };
            // AtomicReadModifyWrite ToIntegerOrInfinity supplies the
            // return value of Atomics.store; the actual array write wraps
            // independently to its element width.
            Ok((bits,Value::Number(integer)))
        }
    }

    fn atomics_read_raw(&self,buffer:ObjectRef,byte_offset:usize,bpe:usize)
        -> Result<u64,String>
    {
        if self.buffers.is_detached(buffer.0) {return Err("TypeError: detached ArrayBuffer".into());}
        self.buffers.read_raw_le(buffer.0,byte_offset,bpe)
            .ok_or("TypeError: out-of-bounds atomic access".into())
    }

    fn atomics_write_raw(&mut self,view:ObjectRef,buffer:ObjectRef,
        byte_offset:usize,bpe:usize,bits:u64)->Result<(),String>
    {
        if !self.buffers.write_raw_le(buffer.0,byte_offset,bpe,bits) {
            if self.buffers.is_detached(buffer.0) {return Err("TypeError: detached ArrayBuffer".into());}
            return Err("TypeError: non-writable or out-of-bounds atomic access".into());
        }
        self.ta_load_fields(view);
        Ok(())
    }

    pub(super) fn atomics_expire_waiters(&mut self)->Result<(),String>{
        let now=Instant::now();
        let mut i=0;
        while i<self.atomic_waiters.len(){
            let w=&self.atomic_waiters[i];
            // A cross-agent wake is only observable by the owning agent, so
            // shared waitAsync waiters are resolved here, in the owner's own
            // promise drain, never by the notifying thread.
            let woken=w.shared.as_ref().is_some_and(|(b,id)|b.waiter_woken(*id));
            let expired=w.deadline.is_some_and(|d|d<=now);
            if woken||expired{
                let w=self.atomic_waiters.remove(i).unwrap();
                if let Some((b,id))=&w.shared { b.remove_waiter(*id); }
                let result=if woken {"ok"}else{"timed-out"};
                self.call(w.resolve,vec![Value::String(result.into())])?;
            }else{i+=1;}
        }
        Ok(())
    }
    pub(super) fn atomics_next_deadline(&self)->Option<Instant>{
        self.atomic_waiters.iter().filter_map(|w|w.deadline).min()
    }

    /// The single-threaded, spec-coercing atomic memory-operation dispatcher.
    /// Cross-agent notifications are not simulated.
    pub(super) fn atomics_method(&mut self,op:&str,args:&[Value])->Result<Value,String> {
        if op=="isLockFree" {
            let value=self.ta_to_number(args.first().unwrap_or(&Value::Undefined))?;
            let size=if value.is_nan(){0.0}else{value.trunc()};
            return Ok(Value::Bool(matches!(size as i32,1|2|4|8)
                && size.is_finite() && size>0.0 && size<=8.0));
        }
        if op=="pause" {
            // AgentPause is an implementation-specific CPU yield hint.
            if let Some(x)=args.first() {
                if !matches!(x,Value::Undefined|Value::Int(_)|Value::Number(_)|Value::Float(_)) {
                    return Err("TypeError: Atomics.pause argument must be a Number".into());
                }
            }
            return Ok(Value::Undefined);
        }
        let waiting=matches!(op,"wait"|"waitAsync"|"notify");
        let (view,ty,index,buffer,offset)=self.atomics_target(args,waiting,!waiting&&op!="load",matches!(op,"wait"|"waitAsync"))?;
        let bpe=ty.bpe();
        let mask=if bpe==8 {u64::MAX} else {(1u64<<(bpe*8))-1};
        if op=="notify" {
            let count=match args.get(2) {
                None | Some(Value::Undefined) => usize::MAX,
                Some(v) => self.ta_to_number(v)?.trunc().max(0.0) as usize,
            };
            if self.shape_name(buffer).as_deref()!=Some("SharedArrayBuffer") {
                return Ok(Value::Number(0.0));
            }
            self.atomics_expire_waiters()?;
            let mut woke=0usize;
            // Wake cross-agent waiters: sync waits parked on the shared
            // backing's condvar (any agent thread) plus waitAsync waiters
            // owned by other agents, which their own promise drains resolve.
            if let Some(backing)=self.buffers.shared_backing(buffer.0) {
                woke=backing.wake(offset,count);
            }
            // Resolve this agent's own waitAsync waiters at the location
            // that the wake above marked; they were already counted.
            let mut i=0;
            while i<self.atomic_waiters.len() {
                let w=&self.atomic_waiters[i];
                if w.buffer==buffer && w.offset==offset
                    && w.shared.as_ref().is_some_and(|(b,id)|b.waiter_woken(*id))
                {
                    let waiter=self.atomic_waiters.remove(i).unwrap();
                    if let Some((b,id))=&waiter.shared { b.remove_waiter(*id); }
                    self.call(waiter.resolve,vec![Value::String("ok".into())])?;
                } else { i+=1; }
            }
            return Ok(Value::Number(woke as f64));
        }
        if op=="wait" || op=="waitAsync" {
            let (expected,_)=self.atomics_operand(ty,args.get(2))?;
            let timeout_arg=args.get(3).unwrap_or(&Value::Undefined);
            let timeout=if matches!(timeout_arg,Value::Undefined) {f64::INFINITY}
                else {self.ta_to_number(timeout_arg)?};
            let timeout=if timeout.is_nan(){f64::INFINITY}else{timeout.max(0.0)};
            let got=self.atomics_read_raw(buffer,offset,bpe)?;
            let immediate=if (got&mask)!=(expected&mask) {Some("not-equal")}
                else if timeout==0.0 {Some("timed-out")}else{None};
            if op=="waitAsync" {
                if let Some(result)=immediate {
                    return Ok(self.make_object_value(vec![
                        ("async".into(),Value::Bool(false)),
                        ("value".into(),Value::String(result.into())),
                    ]));
                }
                let ctor=Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Promise".into()};
                let cap=self.promise_capability_new(ctor)?;
                let deadline=Duration::try_from_secs_f64(timeout/1000.0).ok()
                    .and_then(|d|Instant::now().checked_add(d));
                // On a SharedArrayBuffer the waiter is also registered in
                // the cross-agent backing, so any agent's notify can wake
                // it; only the owning agent resolves the promise (in its own
                // promise drain — the notifying thread never touches this
                // interpreter).
                let shared=self.buffers.shared_backing(buffer.0).map(|b|{
                    let id=b.add_waiter(self.agent_id.unwrap_or(0),offset);
                    (b,id)
                });
                self.atomic_waiters.push_back(AtomicWaiter{buffer,offset,deadline,resolve:cap.resolve,shared});
                return Ok(self.make_object_value(vec![
                    ("async".into(),Value::Bool(true)),("value".into(),cap.promise),
                ]));
            }
            if let Some(result)=immediate{return Ok(Value::String(result.into()));}
            // Blocking wait on a SharedArrayBuffer parks this agent's OS
            // thread on the shared backing's condvar; another agent's
            // notify (or the deadline, or host shutdown) wakes it.
            if let Some(backing)=self.buffers.shared_backing(buffer.0) {
                let dur=Duration::try_from_secs_f64(timeout/1000.0).ok();
                let result=backing.wait(self.agent_id.unwrap_or(0),offset,bpe,expected,mask,dur);
                return Ok(Value::String(result.into()));
            }
            // Nonshared single-agent path: a finite blocking wait can expire
            // without a notification; an unbounded blocking wait requires a
            // SharedArrayBuffer.
            if let Ok(d)=Duration::try_from_secs_f64(timeout/1000.0) {
                std::thread::sleep(d);
                return Ok(Value::String("timed-out".into()));
            }
            return Err("TypeError: unbounded blocking wait requires a SharedArrayBuffer".into());
        }
        if op=="load" {
            return self.ta_elem_get(view,index);
        }
        // Argument coercion and ordering for writes:
        //  - store/exchange: one value
        //  - compareExchange: expected then replacement
        //  - all RMW operators: operand before accessing/altering bytes.
        let (rhs,original)=self.atomics_operand(ty,args.get(2))?;
        let replacement=if op=="compareExchange" {
            let (r,_) = self.atomics_operand(ty,args.get(3))?;
            r
        } else {rhs};
        // Coercions can modify or detach the view before the operation.
        if self.view_is_oob(view)||index>=self.ta_length(view){return Err("TypeError: invalidated atomic access".into());}
        if !matches!(op,"store"|"exchange"|"compareExchange"|"add"|"sub"|"and"|"or"|"xor") {
            return Err(format!("TypeError: unknown Atomics operation {op}"));
        }
        // The read-modify-write must be a single atomic step: on a shared
        // backing, two agents racing `compareExchange`/`add` must not both
        // observe the same old value (that breaks lock protocols and loses
        // increments). `rmw_raw_le` holds the backing lock across the whole
        // operation; plain buffers are single-agent so read+write is atomic.
        let old=self.buffers.rmw_raw_le(buffer.0,offset,bpe,|old|{
            let next=match op {
                "store" | "exchange" => Some(rhs),
                "compareExchange" =>
                    if (old&mask)==(rhs&mask) {Some(replacement)} else {None},
                "add" =>Some(old.wrapping_add(rhs)),
                "sub" =>Some(old.wrapping_sub(rhs)),
                "and" =>Some(old & rhs),
                "or"  =>Some(old | rhs),
                "xor" =>Some(old ^ rhs),
                _=>None,
            };
            next.map(|v|v&mask)
        }).ok_or("TypeError: out-of-bounds atomic access")?;
        // Refresh the view's cached heap fields after the write.
        self.ta_load_fields(view);
        if op=="store" {return Ok(original);}
        // Return the original value as an observable Number/BigInt, not the
        // newly written value. Avoid allocating when old is a small Number.
        if ty.is_bigint() {
            let digits=if ty==ElemType::I64 {(old as i64).to_string()}
                else {old.to_string()};
            return Ok(self.make_bigint_decimal(&digits));
        }
        let n=match ty {
            ElemType::I8 => old as u8 as i8 as f64,
            ElemType::U8 => old as u8 as f64,
            ElemType::I16=> old as u16 as i16 as f64,
            ElemType::U16=> old as u16 as f64,
            ElemType::I32=> old as u32 as i32 as f64,
            ElemType::U32=> old as u32 as f64,
            _=>unreachable!(),
        };
        Ok(Value::Number(n))
    }
}
