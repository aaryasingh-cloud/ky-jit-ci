//! Date internal slots, ordered coercions and UTC calendar arithmetic.
//! The host timezone policy is UTC; this module does not call the host clock
//! except for Date.now and the zero-argument constructor.
use super::{Interpreter,Value,ObjectRef,well_known_symbol,symbol_key,date_fields,date_parse,date_to_iso_string,date_to_string,date_to_date_string,date_to_time_string,date_to_utc_string,time_clip,days_from_civil};
use crate::ir::types::ElemKind;
use crate::vm::helpers::set_proto_link;

use crate::runtime::date::{self, METHODS, now};
impl Interpreter{
    pub(super) fn date_prototype(&mut self)->ObjectRef{
        if let Some(o)=self.builtin_protos.get("Date"){return *o;}
        let mut keys=vec!["constructor".to_string()];
        let mut values=vec![Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Date".into()}];
        for &m in METHODS{
            keys.push(m.into());values.push(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("DateProto.{}",if m=="toGMTString"{"toUTCString"}else{m})});
        }
        let sym=symbol_key(well_known_symbol("toPrimitive").unwrap_or(0));
        keys.push(sym.clone());values.push(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"DateProto.[Symbol.toPrimitive]".into()});
        let shape=self.heap.create_shape("DatePrototype".into(),keys.clone(),vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,values.len());self.heap.get_mut(o).fields=values;
        for k in keys{self.property_attrs.insert((o.0,k.clone()),(k!=sym,false,true));}
        self.builtin_protos.insert("Date".into(),o);let p=self.object_prototype();set_proto_link(self.heap.get_mut(o),Some(p));o
    }
    fn date_slot(&self,v:&Value)->Option<f64>{
        if let Value::Object(o)=v{
            if self.shape_name(*o).as_deref()==Some("Date"){
                return match self.heap.get(*o).fields.first(){Some(Value::Number(n))=>Some(*n),_=>None};
            }
        }None
    }
    pub(super) fn date_components(&mut self,args:&[Value])->Result<f64,String>{
        let mut nums=Vec::new();
        for v in args.iter().take(7){nums.push(self.ta_to_number(v)?);}
        Ok(date::components(&nums))
    }
    pub(super) fn date_components_utc(&mut self,args:&[Value])->Result<f64,String>{
        let mut nums=Vec::new();
        for v in args.iter().take(7){nums.push(self.ta_to_number(v)?);}
        Ok(date::components_utc(&nums))
    }
    pub(super) fn date_new_value(&mut self,args:&[Value])->Result<f64,String>{
        Ok(match args.len(){
            0=>now(),
            1=>if let Some(t)=self.date_slot(&args[0]){t}else{
                let p=if self.property_is_object(&args[0]){self.to_primitive_with_hint(args[0].clone(),"default")?}else{args[0].clone()};
                if let Value::String(s)=p{time_clip(date_parse(&s))}else{time_clip(self.ta_to_number(&p)?)}
            },
            _=>self.date_components(args)?
        })
    }
    pub(super) fn date_static(&mut self,m:&str,args:&[Value])->Result<Value,String>{
        match m{
            "now"=>Ok(Value::Number(now())),
            "parse"=>{let s=self.js_string_conversion(args.first().unwrap_or(&Value::Undefined))?;Ok(Value::Number(time_clip(date_parse(&s))))},
            "UTC"=>self.date_components_utc(args).map(Value::Number),
            _=>Err("TypeError: unknown Date method".into())
        }
    }
    pub(super) fn date_dispatch(&mut self,receiver:Value,m:&str,args:&[Value])->Result<Value,String>{
        if m=="[Symbol.toPrimitive]"{
            if !self.property_is_object(&receiver){return Err("TypeError: Date conversion receiver is not object".into());}
            let order=match args.first(){
                Some(Value::String(s)) if s=="default"||s=="string"=>["toString","valueOf"],
                Some(Value::String(s)) if s=="number"=>["valueOf","toString"],
                _=>return Err("TypeError: invalid Date conversion hint".into())
            };
            for name in order{
                let f=self.get_prop(receiver.clone(),Value::String(name.into()))?;
                if self.is_callable(&f){
                    let v=self.call_scoped(f,vec![],Some(receiver.clone()))?;
                    if !self.property_is_object(&v){return Ok(v);}
                }
            }return Err("TypeError: cannot convert object to primitive".into());
        }
        if m=="toJSON"{
            let o=self.array_to_object(receiver)?;
            let p=self.to_primitive(o.clone(),true)?;
            if matches!(p,Value::Number(n)|Value::Float(n) if !n.is_finite()){return Ok(Value::Null);}
            let f=self.get_prop(o.clone(),Value::String("toISOString".into()))?;
            return self.call_scoped(f,vec![],Some(o));
        }
        let t=self.date_slot(&receiver).ok_or("TypeError: incompatible Date receiver")?;
        let Value::Object(o)=receiver else{unreachable!()};
        if m.starts_with("set"){
            // Capture the old time before ToNumber, and convert only the
            // specified arguments, once each, even if one is NaN.
            let n=date::setter_arity(m);
            let mut a=Vec::with_capacity(n);
            for i in 0..args.len().max(1).min(n){a.push(self.ta_to_number(args.get(i).unwrap_or(&Value::Undefined))?);}
            let Some(nt)=date::setter_result(t,m,&a)?else{return Ok(Value::Number(f64::NAN));};
            self.heap.get_mut(o).fields[0]=Value::Number(nt);return Ok(Value::Number(nt));
        }
        if m=="toTemporalInstant"{
            if !t.is_finite(){return Err("RangeError: invalid time value".into());}
            let ns=self.make_bigint_decimal(&((t as i128)*1_000_000).to_string());
            return self.temporal_construct("Instant",&[ns]);
        }
        match m{
            "toLocaleString"=>self.date_locale_format(t,args,"all"),
            "toLocaleDateString"=>self.date_locale_format(t,args,"date"),
            "toLocaleTimeString"=>self.date_locale_format(t,args,"time"),
            _=>date::getter(t,m),
        }
    }
}
