//! Reference adapter for canonical Annex B CreateHTML.
use super::{Interpreter,Value};
pub(super) use crate::runtime::annex_b_strings::HTML_METHODS;
impl Interpreter{
    pub(super) fn string_create_html(&mut self,receiver:Value,method:&str,args:&[Value])->Result<Value,String>{
        if matches!(receiver,Value::Null|Value::Undefined){return Err("TypeError: String HTML method called on null or undefined".into());}
        let p=self.to_primitive_with_hint(receiver,"string")?;
        let text=match p{Value::Utf16String(u)=>u,_=>self.js_string_conversion(&p)?.encode_utf16().collect()};
        let(_,attr)=crate::runtime::annex_b_strings::tag_and_attr(method)?;
        let raw=if attr.is_some(){
            let p=self.to_primitive_with_hint(args.first().cloned().unwrap_or(Value::Undefined),"string")?;
            Some(match p{Value::Utf16String(u)=>u,_=>self.js_string_conversion(&p)?.encode_utf16().collect()})
        }else{None};
        Ok(Value::from_utf16_units(crate::runtime::annex_b_strings::create_html(method,&text,raw.as_deref())?))
    }
}
