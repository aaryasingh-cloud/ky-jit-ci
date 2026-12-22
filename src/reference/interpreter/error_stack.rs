//! SetterThatIgnoresPrototypeProperties: use the receiver's real own
//! descriptor and [[Set]]/[[DefineOwnProperty]], including proxy traps.
use super::{Interpreter,Value};
use super::property_ops::PropertyDesc;

impl Interpreter {
    pub(crate) fn error_stack_set_own(&mut self,receiver:&Value,value:Value)->Result<Value,String>{
        let home=Value::Object(self.builtin_proto_for("Error"));
        if !self.property_is_object(receiver)||self.same_value(receiver,&home){
            return self.raise_native_error("TypeError","invalid Error.prototype.stack receiver".into());
        }
        let key=Value::String("stack".into());
        let ok=if self.property_current(receiver,&key)?.is_some(){
            self.property_set_receiver(receiver.clone(),key,value,receiver.clone())?
        }else{
            self.property_define_normalized(receiver,&key,&PropertyDesc{
                value:Some(value),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()
            })?
        };
        if !ok{return self.raise_native_error("TypeError","stack property assignment rejected".into());}
        Ok(Value::Undefined)
    }
}
