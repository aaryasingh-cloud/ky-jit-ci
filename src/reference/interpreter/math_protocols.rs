//! ECMAScript Math numeric conversions and IEEE-754 edge cases.
//! The optimized numeric tiers remain untouched.
use super::{Interpreter,Value,well_known_symbol,ARRAY_ELEM_CAP};
impl Interpreter{
    pub(super) fn math_protocol(&mut self,m:&str,args:&[Value])->Result<Value,String>{
        if m=="random"{return Ok(Value::Number(rand::random::<f64>()));}
        if m=="sumPrecise"{return self.math_sum_precise(args.first().cloned().unwrap_or(Value::Undefined)).map(Value::Number);}
        if matches!(m,"min"|"max"|"hypot"){
            let mut nums=Vec::with_capacity(args.len());
            for v in args {nums.push(self.ta_to_number(v)?);}
            return Ok(Value::Number(crate::runtime::math::variadic(m,&nums)));
        }
        let x=self.ta_to_number(args.first().unwrap_or(&Value::Undefined))?;
        let y=if matches!(m,"atan2"|"pow"|"imul"){self.ta_to_number(args.get(1).unwrap_or(&Value::Undefined))?}else{0.};
        crate::runtime::math::scalar(m,x,y).map(Value::Number)
    }
    // Sum finite doubles exactly in units of the least subnormal. Round
    // once, ties-to-even, including cancellation and intermediate overflow.
    fn math_sum_precise(&mut self,input:Value)->Result<f64,String>{
        let method=self.get_prop(input.clone(),Value::Symbol(well_known_symbol("iterator").unwrap_or(0)))?;
        if !self.is_callable(&method){return Err("TypeError: sumPrecise requires iterable".into());}
        let iter=self.call_scoped(method,vec![],Some(input))?;let r=self.iterator_direct(iter)?;
        let mut sum=crate::runtime::math::PreciseSum::new();
        let mut count=0usize;
        while let Some(v)=self.iterator_step(&r)?{
            count+=1;if count>ARRAY_ELEM_CAP{return Err(self.iterator_close_error(&r,"RangeError: sumPrecise limit".into()));}
            let n=match v{Value::Number(x)|Value::Float(x)=>x,Value::Int(x)=>x as f64,_=>return Err(self.iterator_close_error(&r,"TypeError: sumPrecise input must contain Numbers".into()))};
            sum.push(n);
        }
        Ok(sum.finish())
    }
}
