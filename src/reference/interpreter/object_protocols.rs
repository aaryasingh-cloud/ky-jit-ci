//! Object.prototype operations using receiver and descriptor semantics.
use super::{Interpreter,Value,well_known_symbol,is_error_ctor};
use super::property_ops::PropertyDesc;
impl Interpreter {
    pub(super) fn object_proto_call(&mut self,receiver:Value,op:&str,args:Vec<Value>)->Result<Value,String>{
        let arg=|i:usize|args.get(i).cloned().unwrap_or(Value::Undefined);
        if op=="toString"{
            if matches!(receiver,Value::Undefined){return Ok(Value::String("[object Undefined]".into()));}
            if matches!(receiver,Value::Null){return Ok(Value::String("[object Null]".into()));}
            let o=self.box_value(receiver)?;
            let array=self.array_is_array(&o)?;
            let tag=if array{"Array"}else if self.is_callable(&o){"Function"}else if let Value::Object(r)=o{
                match self.shape_name(r).as_deref(){
                    Some("StringObj"|"StringPrototype")=>"String",
                    Some("NumberObj"|"NumberPrototype")=>"Number",
                    Some("BooleanObj"|"BooleanPrototype")=>"Boolean",
                    Some("Date")=>"Date",
                    Some("RegExp")=>"RegExp",
                    Some("Arguments")=>"Arguments",
                    Some(s) if is_error_ctor(s)=>"Error",
                    _=>"Object",
                }
            }else{"Object"};
            let value=self.get_prop(o,Value::Symbol(well_known_symbol("toStringTag").unwrap_or(0)))?;
            return Ok(Value::String(format!("[object {}]",match &value{Value::String(t)=>t.as_str(),_=>tag}).into()));
        }
        if matches!(op,"hasOwnProperty"|"propertyIsEnumerable"){
            let key=self.prop_key_value(&arg(0))?;
            let o=self.array_to_object(receiver)?;
            let d=self.property_current(&o,&key)?;
            return Ok(Value::Bool(if op=="hasOwnProperty"{d.is_some()}else{d.is_some_and(|d|d.enumerable==Some(true))}));
        }
        if op=="isPrototypeOf"{
            let mut v=arg(0);
            if !self.property_is_object(&v){return Ok(Value::Bool(false));}
            let o=self.array_to_object(receiver)?;
            for _ in 0..self.prototype_walk_budget(){
                v=self.property_get_prototype(&v)?;
                if matches!(v,Value::Null){return Ok(Value::Bool(false));}
                if self.same_value(&o,&v){return Ok(Value::Bool(true));}
            }
            return Err("RangeError: prototype cycle".into());
        }
        if op=="set __proto__"{
            if matches!(receiver,Value::Null|Value::Undefined){return Err("TypeError: invalid receiver".into());}
            let p=arg(0);
            if !matches!(p,Value::Null)&&!self.property_is_object(&p){return Ok(Value::Undefined);}
            if self.property_is_object(&receiver)&&!self.property_set_prototype(&receiver,&p)?{
                return Err("TypeError: cannot change prototype".into());
            }
            return Ok(Value::Undefined);
        }
        let o=self.array_to_object(receiver.clone())?;
        match op{
            "get __proto__"=>self.property_get_prototype(&o),
            "valueOf"=>Ok(o),
            "toLocaleString"=>{
                let f=self.get_prop(receiver.clone(),Value::String("toString".into()))?;
                self.call_scoped(f,vec![],Some(receiver))
            }
            "__defineGetter__"|"__defineSetter__"=>{
                let f=arg(1);if !self.is_callable(&f){return Err("TypeError: accessor must be callable".into());}
                let key=self.prop_key_value(&arg(0))?;
                let mut d=PropertyDesc{enumerable:Some(true),configurable:Some(true),..Default::default()};
                if op=="__defineGetter__"{d.get=Some(f);}else{d.set=Some(f);}
                if !self.property_define_normalized(&o,&key,&d)?{return Err("TypeError: cannot define accessor".into());}
                Ok(Value::Undefined)
            }
            "__lookupGetter__"|"__lookupSetter__"=>{
                let key=self.prop_key_value(&arg(0))?;let mut current=o;
                for _ in 0..self.prototype_walk_budget(){
                    if let Some(d)=self.property_current(&current,&key)?{
                        return Ok(if op=="__lookupGetter__"{d.get}else{d.set}.unwrap_or(Value::Undefined));
                    }
                    current=self.property_get_prototype(&current)?;
                    if matches!(current,Value::Null){return Ok(Value::Undefined);}
                }
                Err("RangeError: prototype cycle".into())
            }
            _=>Err(format!("TypeError: unsupported Object.prototype operation {op}"))
        }
    }
}
