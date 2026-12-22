//! Agent 4 Round 57: bounded bulk migration from the older reference interpreter.
//!
//! Source algorithm: `src/reference/interpreter/property_ops.rs`, especially
//! `property_descriptor_from`, `property_define_many`, `property_current`.
//! This is a port of the *algorithms*, not an AST-interpreter fallback: every
//! actual property access and definition uses the existing canonical JX VM
//! heap/shape/accessor and descriptor operations. A custom getter, Proxy
//! trap or user-defined ToPrimitive requires a resumable guest callback;
//! until that ABI is integrated, those paths fail closed with a non-spec
//! diagnostic rather than pretending the operation completed.

use crate::reference::interpreter::{Value, ObjectRef};
use crate::runtime::object::PropertyDesc;
use crate::vm::helpers::{heap_get, prop_key, prop_key_name};
use crate::vm::interpreter::Interpreter;
use crate::vm::ops_classes::PropOutcome;

impl Interpreter {
    /// `ToPropertyDescriptor` (ECMA-262 §6.2.6.5), restricted to VM-native
    /// non-observable property reads. Import the reference interpreter's
    /// field-presence distinction; an absent field is NOT `undefined`.
    pub(crate) fn vm_legacy_descriptor_from(&mut self, value:&Value)->Result<PropertyDesc,String>{
        if !self.reflect_object(value) {
            return Err("TypeError: property descriptor must be an object".into());
        }
        let mut d=PropertyDesc::default();
        for key in ["enumerable","configurable","value","writable","get","set"] {
            let k=Value::String(key.into());
            let present=match self.vm_has_prop_until_proxy(value.clone(),&k)? {
                Ok(found)=>found,
                Err(_)=>return Err("descriptor property presence requires guest proxy callback".into()),
            };
            if !present{continue;}
            let raw=match self.vm_get_until_proxy(value.clone(),&k,value.clone())? {
                Ok(PropOutcome::Value(v))=>v,
                Ok(PropOutcome::Getter(..))|Err(_)=>return Err("descriptor getter requires guest continuation".into()),
            };
            match key {
                "enumerable"=>d.enumerable=Some(crate::vm::helpers::to_boolean_heap(&self.heap,&raw)),
                "configurable"=>d.configurable=Some(crate::vm::helpers::to_boolean_heap(&self.heap,&raw)),
                "writable"=>d.writable=Some(crate::vm::helpers::to_boolean_heap(&self.heap,&raw)),
                "value"=>d.value=Some(raw),
                "get" | "set"=>{
                    if !matches!(raw,Value::Undefined)&&!self.reflect_callable(&raw){
                        return Err(format!("TypeError: descriptor {key} is not callable"));
                    }
                    if key=="get"{d.get=Some(raw);}else{d.set=Some(raw);}
                }
                _=>unreachable!(),
            }
        }
        if d.accessor()&&d.data(){return Err("TypeError: invalid property descriptor".into());}
        Ok(d)
    }

    /// The reference interpreter's `property_define_many`: enumerate own
    /// keys, read only enumerable property *values*, validate ALL descriptor
    /// records, then apply in original key order. Validation failure cannot
    /// partially mutate the target, unlike an eager per-field loop.
    pub(crate) fn vm_legacy_define_many(&mut self,target:Value,properties:Value)->Result<Value,String>{
        let Value::Object(target_ref)=target.clone() else {
            if !self.reflect_object(&target){return Err("TypeError: Object.defineProperties target must be an object".into());}
            return Err("Object.defineProperties native callable target descriptor continuation required".into());
        };
        if matches!(properties,Value::Null|Value::Undefined){
            return Err("TypeError: cannot convert null or undefined to object".into());
        }
        // ToObject on Boolean/Number/Symbol wrappers has no enumerable own
        // properties. String exotic code units ARE enumerable and their
        // values are not descriptor objects (must throw TypeError).
        if !self.reflect_object(&properties) {
            match &properties {
                Value::String(s) if !s.is_empty()=>return Err("TypeError: property descriptor must be an object".into()),
                Value::Utf16String(u) if !u.is_empty()=>return Err("TypeError: property descriptor must be an object".into()),
                _=>return Ok(target),
            }
        }
        if self.vm_is_proxy(&properties){
            return Err("Object.defineProperties source Proxy.ownKeys requires guest continuation".into());
        }
        let key_array=self.vm_reflect_own_keys(properties.clone())?;
        let Value::Object(ka)=key_array else{return Err("invalid enumerable key array".into());};
        let keys=heap_get(&self.heap,ka)?.fields.clone();
        if keys.len()>16_384 {return Err("RangeError: property definition key budget exceeded".into());}
        let mut normalized:Vec<(String,PropertyDesc)>=Vec::new();
        for key in keys {
            if !self.vm_prop_is_enumerable(properties.clone(),key.clone())?{continue;}
            let raw=match self.vm_get_until_proxy(properties.clone(),&key,properties.clone())?{
                Ok(PropOutcome::Value(v))=>v,
                Ok(PropOutcome::Getter(..))|Err(_)=>return Err("Object.defineProperties enumerable getter requires guest continuation".into()),
            };
            let desc=self.vm_legacy_descriptor_from(&raw)?;
            let name=prop_key_name(&prop_key(&key)?);
            normalized.push((name,desc));
        }
        for (name,desc) in normalized {
            match self.vm_apply_normalized_descriptor(target_ref,&name,&desc)? {
                Some(true)=>{},
                Some(false)=>return Err("TypeError: cannot define property".into()),
                None=>return Err("Object.defineProperties exotic DefineOwnProperty continuation required".into()),
            }
        }
        Ok(target)
    }

    /// `Object.hasOwn(O,P)` with ToObject; primitive non-null values are
    /// valid, including String exotic own indices. The descriptor lookup is
    /// canonical and does not invoke a prototype or inherited accessor.
    pub(crate) fn vm_legacy_has_own(&mut self,source:Value,key:Value)->Result<Value,String>{
        if matches!(source,Value::Null|Value::Undefined){
            return Err("TypeError: cannot convert null or undefined to object".into());
        }
        if self.vm_is_proxy(&source){
            return Err("Object.hasOwn Proxy.getOwnPropertyDescriptor requires guest continuation".into());
        }
        let key=match prop_key(&key){
            Ok(k)=>Value::String(prop_key_name(&k)),
            Err(e)=>return Err(e),
        };
        Ok(Value::Bool(self.vm_has_own_prop(source,key)?))
    }

    /// `Object.getOwnPropertyDescriptors(O)`: own strings + symbols, each
    /// standard descriptor materialized through the VM's existing algorithm.
    pub(crate) fn vm_legacy_own_descriptors(&mut self,source:Value)->Result<Value,String>{
        if matches!(source,Value::Null|Value::Undefined){
            return Err("TypeError: cannot convert null or undefined to object".into());
        }
        if self.vm_is_proxy(&source){
            return Err("Object.getOwnPropertyDescriptors Proxy.ownKeys requires guest continuation".into());
        }
        let keys=if self.reflect_object(&source){
            let key_array=self.vm_reflect_own_keys(source.clone())?;
            let Value::Object(k)=key_array else{return Err("invalid own key array".into());};
            heap_get(&self.heap,k)?.fields.clone()
        }else{
            let key_array=self.vm_object_get_own_property_names(source.clone())?;
            let Value::Object(k)=key_array else{return Err("invalid own key array".into());};
            heap_get(&self.heap,k)?.fields.clone()
        };
        let value=self.vm_new_object()?;
        let Value::Object(new_ref)=value.clone() else {unreachable!()};
        for key in keys {
            let desc=self.vm_object_get_own_property_descriptor(source.clone(),key.clone())?;
            if matches!(desc,Value::Undefined){continue;}
            let name=prop_key_name(&prop_key(&key)?);
            let d=PropertyDesc{value:Some(desc),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()};
            match self.vm_apply_normalized_descriptor(new_ref,&name,&d)?{
                Some(true)=>{},
                Some(false)=>return Err("TypeError: descriptor result cannot be written".into()),
                None=>return Err("own descriptors canonical property definition unavailable".into()),
            }
        }
        Ok(value)
    }

    /// Object.fromEntries, for arrays of pairs. The legacy interpreter uses
    /// GetIterator + IteratorClose; the current VM's `spread_args` supports
    /// canonical Array and String iteration but not arbitrary guest iterators.
    /// Do not pretend custom iterator getters/callbacks succeeded.
    pub(crate) fn vm_legacy_from_entries(&mut self,entries:Value)->Result<Value,String>{
        if matches!(entries,Value::Null|Value::Undefined){
            return Err("TypeError: Object.fromEntries requires an iterable".into());
        }
        let list=self.vm_spread_args_value(entries)?;
        let object=self.vm_new_object()?;
        let Value::Object(root)=object.clone() else {unreachable!()};
        if list.len()>16_384{return Err("RangeError: entry iteration budget exceeded".into());}
        for entry in list {
            if !self.reflect_object(&entry){return Err("TypeError: iterator entry must be an object".into());}
            if self.vm_is_proxy(&entry){return Err("Object.fromEntries guest property getter continuation required".into());}
            let k=self.vm_get_prop(entry.clone(),Value::String("0".into()))?;
            let v=self.vm_get_prop(entry,Value::String("1".into()))?;
            let name=prop_key_name(&prop_key(&k)?);
            let d=PropertyDesc{value:Some(v),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()};
            match self.vm_apply_normalized_descriptor(root,&name,&d)?{
                Some(true)=>{},
                Some(false)=>return Err("TypeError: Object.fromEntries cannot create property".into()),
                None=>return Err("Object.fromEntries exotic property continuation required".into()),
            }
        }
        Ok(object)
    }
}
