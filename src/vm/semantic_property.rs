//! Canonical semantic property operation adapter for VM and native slow paths.
//! Reuses existing Reflect property algorithms, never duplicates OwnProperty
//! semantics inside the physical GcHeap. Guest calls may suspend through
//! the existing rooted ReflectContinuation and must resume exactly once.
//! NativeOrdinaryContext stays callback-free storage; this is not a C ABI.

use crate::reference::interpreter::Value;
use crate::vm::bytecode::BytecodeModule;
use crate::vm::interpreter::Interpreter;
use crate::vm::ops_async::BuiltinOutcome;

#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum SemanticPropertyOp {
    OrdinaryGet, OrdinarySet, GetOwnProperty, DefineOwnProperty,
    Delete, HasProperty, GetPrototypeOf, SetPrototypeOf, ToPropertyKey,
}
impl SemanticPropertyOp {
    pub const fn reflect_method(self)->Option<&'static str>{
        match self {
            Self::OrdinaryGet=>Some("Reflect.get"),
            Self::OrdinarySet=>Some("Reflect.set"),
            Self::GetOwnProperty=>Some("Reflect.getOwnPropertyDescriptor"),
            Self::DefineOwnProperty=>Some("Reflect.defineProperty"),
            Self::Delete=>Some("Reflect.deleteProperty"),
            Self::HasProperty=>Some("Reflect.has"),
            Self::GetPrototypeOf=>Some("Reflect.getPrototypeOf"),
            Self::SetPrototypeOf=>Some("Reflect.setPrototypeOf"),
            Self::ToPropertyKey=>None,
        }
    }
}
/// ECMAScript ToPropertyKey returns a String or Symbol. The existing
/// internal property-storage adapter deliberately encodes small array indices
/// as Int and symbols as an internal "@@symbol:..." String; those storage
/// encodings MUST NOT escape into the canonical observable semantic ABI.
pub fn vm_primitive_to_property_key(value:Value)->Result<Value,String>{
    let primitive=crate::runtime::property_key::primitive_key(value)?;
    Ok(match primitive{
        Value::Int(i)=>Value::String(i.to_string().into()),
        primitive=>primitive,
    })
}
impl Interpreter {
    /// Shared dispatch. Guest callback results must flow through
    /// BuiltinOutcome::Pushed or Raise, not a raw borrowed heap slot.
    pub fn vm_semantic_property(
        &mut self,module:&BytecodeModule,operation:SemanticPropertyOp,
        target:Value,key:Value,value:Value,receiver:Option<Value>,
    )->Result<BuiltinOutcome,String>{
        use SemanticPropertyOp::*;
        if operation==ToPropertyKey {
            if self.reflect_object(&key){
                return self.reflect_key_lookup(module,
                    "SemanticToPropertyKey".into(),
                    vec![Value::Undefined,key],0);
            }
            return Ok(BuiltinOutcome::Direct(vm_primitive_to_property_key(key)?));
        }
        let method=operation.reflect_method().expect("known property method");
        let mut args=vec![target];
        match operation {
            OrdinaryGet|HasProperty|Delete|GetOwnProperty=>args.push(key),
            OrdinarySet|DefineOwnProperty=>{args.push(key);args.push(value);},
            GetPrototypeOf=>{},
            SetPrototypeOf=>args.push(value),
            ToPropertyKey=>unreachable!(),
        }
        if let Some(receiver)=receiver {
            if matches!(operation,OrdinaryGet|OrdinarySet){args.push(receiver);}
        }
        self.vm_reflect_call(module,method,&args)
    }
}
