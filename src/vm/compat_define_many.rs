//! Resumable ECMA-262 ObjectDefineProperties for the register VM.
//!
//! The common, callback-free ordinary path lives in compat_descriptors.rs.
//! This path covers observable source getters, descriptor getters, Proxy
//! traps, callable builtin namespaces, and symbol keys *without* entering
//! the AST interpreter. It performs the required two-phase algorithm:
//! gather and normalize all descriptors before mutating the target.
//!
//! Each callback parks a fully traceable state in the existing VM's
//! ReflectContinuation stack, including all JS Values held in descriptors.
use crate::reference::interpreter::Value;
use crate::runtime::object::PropertyDesc;
use crate::vm::bytecode::BytecodeModule;
use crate::vm::helpers::{heap_get,heap_get_mut};
use crate::vm::interpreter::Interpreter;
use crate::vm::ops_async::{BuiltinOutcome,ReflectContinuation};
use crate::ir::types::ElemKind;

#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub(crate) enum DefineManyStage {
    OwnKeys,
    OwnDescriptor,
    SourceValue,
    HasDescriptorField,
    GetDescriptorField,
    DefineApplied,
}

#[derive(Debug,Clone)]
pub(crate) struct DefineManyState {
    pub(crate) target: Value,
    pub(crate) source: Value,
    pub(crate) keys: Vec<Value>,
    pub(crate) position: usize,
    pub(crate) raw: Option<Value>,
    pub(crate) field: usize,
    pub(crate) working: PropertyDesc,
    pub(crate) descriptors: Vec<(Value,PropertyDesc)>,
    pub(crate) applied: usize,
}

impl DefineManyState {
    pub(crate) fn visit_values(&self,mut f:impl FnMut(&Value)){
        f(&self.target);f(&self.source);
        for key in &self.keys {f(key);}
        if let Some(raw)=&self.raw {f(raw);}
        for value in [&self.working.value,&self.working.get,&self.working.set]
            .into_iter().flatten(){f(value);}
        for (key,desc) in &self.descriptors {
            f(key);
            for value in [&desc.value,&desc.get,&desc.set].into_iter().flatten(){f(value);}
        }
    }
    pub(crate) fn visit_values_mut(&mut self,mut f:impl FnMut(&mut Value)){
        f(&mut self.target);f(&mut self.source);
        for key in &mut self.keys {f(key);}
        if let Some(raw)=&mut self.raw {f(raw);}
        for value in [&mut self.working.value,&mut self.working.get,&mut self.working.set]
            .into_iter().flatten(){f(value);}
        for (key,desc) in &mut self.descriptors {
            f(key);
            for value in [&mut desc.value,&mut desc.get,&mut desc.set]
                .into_iter().flatten(){f(value);}
        }
    }
}

const FIELDS: [&str;6]=["enumerable","configurable","value","writable","get","set"];

impl Interpreter {
    /// A fail-closed signal from the ordinary path is safe to retry only
    /// if target mutation could not yet have started. The ordinary bridge
    /// returns these constants *and* guarantees the ordering (it collects and
    /// normalises every descriptor before the first commit, and refuses the
    /// exotic-target retry only while `applied == 0`), so matching the exact
    /// constant is the whole test.
    pub(crate) fn vm_define_many_can_resume(error:&str)->bool{
        use crate::vm::compat_descriptors as cd;
        matches!(error,
            cd::DEFINE_MANY_PROXY_DESCRIPTOR|
            cd::DEFINE_MANY_DESCRIPTOR_GETTER|
            cd::DEFINE_MANY_PROPERTIES_GETTER|
            cd::DEFINE_MANY_SYMBOL_KEY|
            cd::DEFINE_MANY_PROXY|
            cd::DEFINE_MANY_ARRAY_LENGTH|
            cd::DEFINE_MANY_EXOTIC_OPERATION|
            "TypeError: properties argument is not an object")
    }

    /// node's wording for a refused ordinary [[DefineOwnProperty]]: a target
    /// that already owns the property says "Cannot redefine property: k"; a
    /// missing property on a non-extensible target says "Cannot define
    /// property k, object is not extensible". The own-property probe is
    /// best-effort — if it cannot answer synchronously the message stays the
    /// generic (still node-shaped) form rather than escaping as a hard error.
    fn vm_define_many_refused_message(&mut self,target:&Value,key:&Value)->String{
        let name=crate::vm::helpers::render(key);
        let own=self.vm_has_own_prop(target.clone(),key.clone()).unwrap_or(true);
        if own {
            format!("TypeError: Cannot redefine property: {name}")
        } else {
            format!("TypeError: Cannot define property {name}, object is not extensible")
        }
    }

    pub(crate) fn vm_define_properties_resumable(
        &mut self,module:&BytecodeModule,target:Value,source:Value
    )->Result<BuiltinOutcome,String>{
        match &source{
            Value::Null|Value::Undefined=>
                return Err("TypeError: Cannot convert null or undefined to object".into()),
            // The ToObject wrapper of these primitives has no enumerable
            // own properties. An empty string wrapper has none either.
            Value::Bool(_)|Value::Int(_)|Value::Float(_)|Value::Number(_)|Value::Symbol(_)=>
                return Ok(BuiltinOutcome::Direct(target)),
            Value::String(s) if s.is_empty()=>return Ok(BuiltinOutcome::Direct(target)),
            Value::Utf16String(s) if s.is_empty()=>return Ok(BuiltinOutcome::Direct(target)),
            Value::String(_)|Value::Utf16String(_)=>
                return Err("TypeError: Property description must be an object".into()),
            Value::TdzSentinel=>return Err("ReferenceError: TDZ".into()),
            _=>{},
        }
        if crate::vm::helpers::bigint_digits(&self.heap,&source).is_some(){
            return Ok(BuiltinOutcome::Direct(target));
        }
        if !self.reflect_object(&source){
            return Err("TypeError: Properties cannot be converted to object".into());
        }
        let state=DefineManyState{
            target,source:source.clone(),keys:vec![],position:0,
            raw:None,field:0,working:PropertyDesc::default(),
            descriptors:vec![],applied:0,
        };
        self.reflect_suboperation(module,
            ReflectContinuation::DefineMany{state,stage:DefineManyStage::OwnKeys},
            "Reflect.ownKeys",vec![source])
    }

    fn vm_define_many_next_property(
        &mut self,module:&BytecodeModule,state:DefineManyState
    )->Result<BuiltinOutcome,String>{
        if state.position>=state.keys.len(){
            return self.vm_define_many_next_apply(module,state);
        }
        let args=vec![state.source.clone(),state.keys[state.position].clone()];
        self.reflect_suboperation(module,
            ReflectContinuation::DefineMany{state,stage:DefineManyStage::OwnDescriptor},
            "Reflect.getOwnPropertyDescriptor",args)
    }

    fn vm_define_many_next_field(
        &mut self,module:&BytecodeModule,state:DefineManyState
    )->Result<BuiltinOutcome,String>{
        if state.field>=FIELDS.len(){
            if state.working.data()&&state.working.accessor(){
                return Err("TypeError: Invalid property descriptor: data and accessor".into());
            }
            let mut state=state;
            state.descriptors.push((state.keys[state.position].clone(),state.working.clone()));
            state.position+=1;
            state.raw=None;
            state.working=PropertyDesc::default();
            state.field=0;
            return self.vm_define_many_next_property(module,state);
        }
        let raw=state.raw.clone()
            .ok_or("TypeError: internal Object.defineProperties state is incomplete")?;
        let field=Value::String(FIELDS[state.field].into());
        self.reflect_suboperation(module,
            ReflectContinuation::DefineMany{state,stage:DefineManyStage::HasDescriptorField},
            "Reflect.has",vec![raw,field])
    }

    /// Materialize an ordinary descriptor object with exactly the present
    /// fields. Reflect.defineProperty will read this inert object once; guest
    /// getters on the original source have already been invoked exactly once.
    fn vm_define_many_descriptor_object(
        &mut self,desc:&PropertyDesc
    )->Result<Value,String>{
        let mut names=Vec::with_capacity(6);
        let mut values=Vec::with_capacity(6);
        if let Some(v)=desc.enumerable{names.push("enumerable".into());values.push(Value::Bool(v));}
        if let Some(v)=desc.configurable{names.push("configurable".into());values.push(Value::Bool(v));}
        if let Some(v)=&desc.value{names.push("value".into());values.push(v.clone());}
        if let Some(v)=desc.writable{names.push("writable".into());values.push(Value::Bool(v));}
        if let Some(v)=&desc.get{names.push("get".into());values.push(v.clone());}
        if let Some(v)=&desc.set{names.push("set".into());values.push(v.clone());}
        let count=values.len();
        let shape=self.heap.create_shape(
            "Object".into(),names,
            vec![crate::vm::helpers::dynamic_field_type();count],
            0,ElemKind::PackedObject);
        let obj=self.heap.allocate(shape,count);
        heap_get_mut(&mut self.heap,obj)?.fields=values;
        Ok(Value::Object(obj))
    }

    fn vm_define_many_next_apply(
        &mut self,module:&BytecodeModule,state:DefineManyState
    )->Result<BuiltinOutcome,String>{
        if state.applied>=state.descriptors.len(){
            return Ok(BuiltinOutcome::Direct(state.target));
        }
        let (key,desc)=state.descriptors[state.applied].clone();
        let descriptor=self.vm_define_many_descriptor_object(&desc)?;
        let args=vec![state.target.clone(),key,descriptor];
        self.reflect_suboperation(module,
            ReflectContinuation::DefineMany{state,stage:DefineManyStage::DefineApplied},
            "Reflect.defineProperty",args)
    }

    pub(crate) fn vm_define_many_resume(
        &mut self,module:&BytecodeModule,mut state:DefineManyState,
        stage:DefineManyStage,value:Value
    )->Result<BuiltinOutcome,String>{
        match stage{
            DefineManyStage::OwnKeys=>{
                let Value::Object(keys)=value else{
                    return Err("TypeError: Reflect.ownKeys returned non-array".into());
                };
                state.keys=heap_get(&self.heap,keys)?.fields.clone();
                self.vm_define_many_next_property(module,state)
            }
            DefineManyStage::OwnDescriptor=>{
                if matches!(value,Value::Undefined){
                    state.position+=1;
                    return self.vm_define_many_next_property(module,state);
                }
                // Reflect returns a new, inert own-descriptor object, not
                // the original source property. Its enumerable flag is safe
                // to read synchronously without invoking guest code.
                let enumerable=self.vm_get_prop(value,Value::String("enumerable".into()))?;
                if !crate::vm::helpers::to_boolean_heap(&self.heap,&enumerable){
                    state.position+=1;
                    return self.vm_define_many_next_property(module,state);
                }
                let args=vec![state.source.clone(),state.keys[state.position].clone()];
                self.reflect_suboperation(module,
                    ReflectContinuation::DefineMany{state,stage:DefineManyStage::SourceValue},
                    "Reflect.get",args)
            }
            DefineManyStage::SourceValue=>{
                if !self.reflect_object(&value)
                    || crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
                    return Err("TypeError: Property description must be an object".into());
                }
                state.raw=Some(value);
                state.field=0;
                state.working=PropertyDesc::default();
                self.vm_define_many_next_field(module,state)
            }
            DefineManyStage::HasDescriptorField=>{
                if !crate::vm::helpers::to_boolean_heap(&self.heap,&value){
                    state.field+=1;
                    return self.vm_define_many_next_field(module,state);
                }
                let raw=state.raw.clone()
                    .ok_or("TypeError: internal Object.defineProperties state is incomplete")?;
                let key=Value::String(FIELDS[state.field].into());
                self.reflect_suboperation(module,
                    ReflectContinuation::DefineMany{state,stage:DefineManyStage::GetDescriptorField},
                    "Reflect.get",vec![raw,key])
            }
            DefineManyStage::GetDescriptorField=>{
                match state.field{
                    0=>state.working.enumerable=Some(crate::vm::helpers::to_boolean_heap(&self.heap,&value)),
                    1=>state.working.configurable=Some(crate::vm::helpers::to_boolean_heap(&self.heap,&value)),
                    2=>state.working.value=Some(value),
                    3=>state.working.writable=Some(crate::vm::helpers::to_boolean_heap(&self.heap,&value)),
                    4|5=>{
                        if !matches!(value,Value::Undefined)&&!self.reflect_callable(&value){
                            return Err("TypeError: descriptor getter/setter must be callable".into());
                        }
                        if state.field==4{state.working.get=Some(value);}else{state.working.set=Some(value);}
                    }
                    _=>return Err("TypeError: internal Object.defineProperties descriptor field is invalid".into()),
                }
                state.field+=1;
                self.vm_define_many_next_field(module,state)
            }
            DefineManyStage::DefineApplied=>{
                if value!=Value::Bool(true){
                    let key=state.descriptors.get(state.applied)
                        .map(|(k,_)|k.clone()).unwrap_or(Value::Undefined);
                    let target=state.target.clone();
                    return Err(self.vm_define_many_refused_message(&target,&key));
                }
                state.applied+=1;
                self.vm_define_many_next_apply(module,state)
            }
        }
    }
}
