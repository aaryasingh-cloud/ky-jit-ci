//! Agent 4 compatibility candidate — ECMAScript Atomics on the canonical
//! BufferTable / SharedBacking. No new object store, heap, or interpreter.
//!
//! Primitive argument paths use the shared buffer algorithms. Object-valued
//! coercion that requires guest execution *fails closed* until the existing
//! resumable ToPrimitive ABI is integrated by Agent 2/3. Blocking waits must
//! not hang the VM while there is no verified agent event loop.

use crate::reference::interpreter::Value;
use crate::runtime::buffer::{number_element_from_bits, ElemType};
use crate::vm::helpers::{bigint_digits, shape_name_of};
use crate::vm::interpreter::Interpreter;

fn to_number(v: &Value) -> Result<f64, String> {
    crate::runtime::coercion::primitive_to_number(v)
        .ok_or_else(|| "Atomics ToNumber object continuation required".to_string())?
}

fn to_integer(v: &Value) -> Result<f64, String> {
    let n=to_number(v)?;
    Ok(if n.is_nan() || n==0.0 {0.0_f64.copysign(n)} else {n.trunc()})
}

impl Interpreter {
    /// Spec §25.4 Atomics built-ins, sharing the actual TypedArray backing.
    pub(crate) fn vm_atomics(&mut self, op: &str, args: &[Value]) -> Result<Value, String> {
        if op=="isLockFree" {
            let n=to_integer(args.first().unwrap_or(&Value::Undefined))?;
            return Ok(Value::Bool(n.is_finite() && matches!(n,1.0|2.0|4.0|8.0)));
        }
        if op=="pause" {
            if let Some(value)=args.first() {
                if !matches!(value,Value::Undefined|Value::Number(_)|Value::Int(_)|Value::Float(_)) {
                    return Err("TypeError: Atomics.pause argument must be a Number".into());
                }
            }
            return Ok(Value::Undefined);
        }
        if !matches!(op,"load"|"store"|"exchange"|"compareExchange"|"add"|"sub"|"and"|"or"|"xor"|"wait"|"waitAsync"|"notify") {
            return Err(format!("TypeError: unknown Atomics operation {op}"));
        }
        let obj=match args.first() {
            Some(Value::Object(o))=>*o,
            _=>return Err("TypeError: Atomics requires an integer TypedArray".into()),
        };
        let ty=shape_name_of(&self.heap,obj).and_then(|s|ElemType::from_ctor(&s))
            .ok_or("TypeError: Atomics requires an integer TypedArray")?;
        let waiting=matches!(op,"wait"|"waitAsync"|"notify");
        if waiting && !matches!(ty,ElemType::I32|ElemType::I64) {
            return Err("TypeError: Atomics.wait/notify requires Int32Array or BigInt64Array".into());
        }
        if !waiting && matches!(ty,ElemType::F16|ElemType::F32|ElemType::F64|ElemType::U8C) {
            return Err("TypeError: Atomics requires an integer TypedArray".into());
        }
        let (buffer,off,_) = self.ta_view(obj).ok_or("TypeError: invalid TypedArray view")?;
        let length = self.ta_length(obj);
        if self.buffers.is_detached(buffer.0) {
            return Err("TypeError: detached TypedArray".into());
        }
        if matches!(op,"wait"|"waitAsync") && self.buffers.shared_backing(buffer.0).is_none() {
            return Err("TypeError: Atomics.wait requires a SharedArrayBuffer".into());
        }
        // `ValidateAtomicAccess`: capture the view length before any coercion.
        let index = self.vm_buffer_index(args.get(1))?;
        if index>=length {return Err("RangeError: Atomics index out of range".into());}
        let bpe=ty.bpe();
        let byteoff=off.checked_add(index.checked_mul(bpe).ok_or("RangeError: invalid atomic index")?)
            .ok_or("RangeError: invalid atomic index")?;
        let mask=if bpe==8 {u64::MAX}else{(1u64<<(bpe*8))-1};
        if op=="notify" {
            let count=match args.get(2) {
                None|Some(Value::Undefined)=>usize::MAX,
                Some(v)=>{let n=to_integer(v)?; if n.is_nan()||n<0.0{0}else if !n.is_finite(){usize::MAX}else{n as usize}}
            };
            let woke=self.buffers.shared_backing(buffer.0)
                .map(|backing|backing.wake(byteoff,count)).unwrap_or(0);
            return Ok(Value::Number(woke as f64));
        }
        if op=="load" {
            let bits=self.buffers.read_raw_le(buffer.0,byteoff,bpe)
                .ok_or("TypeError: invalid atomic buffer")?;
            return Ok(self.atomic_value(ty,bits)?);
        }
        if matches!(op,"wait"|"waitAsync") {
            // Conversion of expected and timeout precedes access to data.
            let expected=self.atomic_primitive_operand(ty,args.get(2))?.0;
            let time=match args.get(3) {
                None|Some(Value::Undefined)=>f64::INFINITY,
                Some(v)=>{let n=to_number(v)?;if n.is_nan(){f64::INFINITY}else{n.max(0.0)}}
            };
            let got=self.buffers.read_raw_le(buffer.0,byteoff,bpe)
                .ok_or("TypeError: invalid atomic buffer")?;
            let immediate=if (got&mask)!=(expected&mask){Some("not-equal")}
                else if time==0.0{Some("timed-out")}else{None};
            if op=="waitAsync" {
                let Some(outcome)=immediate else {
                    return Err("Atomics.waitAsync requires certified Promise/agent continuation".into());
                };
                let result=self.vm_new_object()?;
                self.vm_set_prop(result.clone(),Value::String("async".into()),Value::Bool(false))?;
                self.vm_set_prop(result.clone(),Value::String("value".into()),Value::String(outcome.into()))?;
                return Ok(result);
            }
            let Some(outcome)=immediate else {
                return Err("Atomics.wait requires certified blocking agent host".into());
            };
            return Ok(Value::String(outcome.into()));
        }
        if self.buffers.get(buffer.0).is_some_and(|b|b.immutable) {
            return Err("TypeError: immutable atomic buffer".into());
        }
        let (rhs,original)=self.atomic_primitive_operand(ty,args.get(2))?;
        let replacement=if op=="compareExchange" {
            self.atomic_primitive_operand(ty,args.get(3))?.0
        } else{rhs};
        // After conversion, an exotic view could have become detached/shorter.
        if self.buffers.is_detached(buffer.0) || index>=self.ta_length(obj) {
            return Err("TypeError: invalidated atomic access".into());
        }
        let old=self.buffers.rmw_raw_le(buffer.0,byteoff,bpe,|old|{
            let v=match op {
                "store"|"exchange"=>Some(rhs),
                "compareExchange"=>if (old&mask)==(rhs&mask){Some(replacement)}else{None},
                "add"=>Some(old.wrapping_add(rhs)),
                "sub"=>Some(old.wrapping_sub(rhs)),
                "and"=>Some(old & rhs),
                "or"=>Some(old | rhs),
                "xor"=>Some(old ^ rhs),
                _=>None,
            };
            v.map(|x|x&mask)
        }).ok_or("TypeError: invalid atomic buffer")?;
        if op=="store" {return Ok(original);}
        self.atomic_value(ty,old)
    }

    fn atomic_value(&mut self,ty:ElemType,bits:u64)->Result<Value,String>{
        if ty.is_bigint(){
            let s=if ty==ElemType::I64{(bits as i64).to_string()}else{bits.to_string()};
            return Ok(self.vm_make_bigint(s));
        }
        let n=number_element_from_bits(ty,bits).ok_or("invalid atomic Number element")?;
        Ok(Value::Number(n))
    }

    fn atomic_primitive_operand(&mut self,ty:ElemType,arg:Option<&Value>)->Result<(u64,Value),String>{
        let v=arg.cloned().unwrap_or(Value::Undefined);
        if ty.is_bigint(){
            // The typed view conversion returns modulo 2^64 bits, but
            // Atomics.store must return the unwrapped original BigInt.
            let original=if bigint_digits(&self.heap,&v).is_some(){v.clone()}
                else{match &v{
                    Value::Bool(b)=>self.vm_make_bigint(if *b{"1".into()}else{"0".into()}),
                    Value::String(s)=>{
                        let n=crate::runtime::bigint::string_to_bigint(s)
                            .ok_or("SyntaxError: invalid atomic BigInt string")?;
                        self.vm_make_bigint(n.to_string())
                    },
                    Value::Utf16String(u)=>{
                        let n=crate::runtime::bigint::string_to_bigint(&String::from_utf16_lossy(u))
                            .ok_or("SyntaxError: invalid atomic BigInt string")?;
                        self.vm_make_bigint(n.to_string())
                    },
                    _=>return Err("TypeError: Atomics ToBigInt object continuation or invalid value".into()),
                }};
            let bits=self.ta_primitive_bits_for_atomic(ty,&original)?;
            return Ok((bits,original));
        }
        if bigint_digits(&self.heap,&v).is_some(){return Err("TypeError: Cannot convert BigInt to Number".into());}
        let n=to_integer(&v)?;
        let bits=crate::runtime::buffer::number_element_bits(ty,n)
            .ok_or("TypeError: invalid Atomics numeric element")?;
        Ok((bits,Value::Number(n)))
    }

    fn ta_primitive_bits_for_atomic(&mut self,ty:ElemType,value:&Value)->Result<u64,String>{
        let name=ty.ctor_name();
        let v=self.ta_clamp(name,value.clone())?;
        let digits=bigint_digits(&self.heap,&v).ok_or("invalid wrapped Atomics BigInt")?;
        // BigInt64Array signed values retain sign; cast through BigInt
        // to recover the exact two's-complement representation.
        if ty==ElemType::I64 {
            let i=digits.parse::<i64>().map_err(|_|"invalid wrapped signed BigInt")?;
            Ok(i as u64)
        }else{
            digits.parse::<u64>().map_err(|_|"invalid wrapped unsigned BigInt".into())
        }
    }
}
