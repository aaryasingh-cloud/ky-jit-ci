//! Arguments exotic objects. Mapped indices alias parameter bindings until
//! deletion, accessor redefinition or conversion to non-writable data.
use super::{Interpreter,Value,ObjectRef,Param,well_known_symbol,symbol_key,canonical_index};
use super::property_ops::PropertyDesc;
use std::collections::HashMap;

pub(super) struct LazyArguments {
    params: Vec<Param>,
    args: Vec<Value>,
    callee: Value,
    strict: bool,
}
pub(super) struct ParameterMap{
    pub env:usize,
    pub names:HashMap<usize,String>,
}
impl Interpreter{
    pub(super) fn prepare_arguments(&mut self,env:usize,params:&[Param],args:&[Value],callee:Value,strict:bool){
        if params.iter().any(|p|{
            if p.pattern.is_none(){return p.name=="arguments";}
            let mut names=vec![];Self::parameter_names(p,&mut names);
            names.iter().any(|n|n=="arguments")
        }){return;}
        self.envs[env].vars.insert("arguments".into(),Value::Undefined);
        self.envs[env].lazy_arguments=Some(LazyArguments{params:params.to_vec(),args:args.to_vec(),callee,strict});
    }
    pub(super) fn materialize_arguments(&mut self,env:usize){
        if let Some(a)=self.envs[env].lazy_arguments.take(){
            let value=self.make_arguments_object(env,&a.params,&a.args,a.callee,a.strict);
            self.envs[env].vars.insert("arguments".into(),value);
        }
    }

    pub(super) fn make_arguments_object(&mut self,env:usize,params:&[Param],args:&[Value],callee:Value,strict:bool)->Value{
        let simple=!params.iter().any(|p|p.is_rest||p.pattern.is_some()||p.default.is_some()||p.name.starts_with("__jx_p")||p.name.starts_with("«default-param»"));
        let mapped=!strict&&simple;
        let mut keys:Vec<String>=(0..args.len()).map(|i|i.to_string()).collect();
        let mut values=args.to_vec();
        keys.push("length".into());values.push(Value::Number(args.len() as f64));
        let iter=symbol_key(well_known_symbol("iterator").unwrap());
        keys.push(iter.clone());values.push(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"ArrayProto.values".into()});
        if mapped{keys.push("callee".into());values.push(callee);}
        else{
            for k in ["«get»callee","«set»callee"]{keys.push(k.into());values.push(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"ThrowTypeError".into()});}
        }
        let shape=self.heap.create_shape("Arguments".into(),keys,vec![],0,crate::ir::types::ElemKind::PackedObject);
        let o=self.heap.allocate(shape,values.len());self.heap.get_mut(o).fields=values;
        let p=self.object_prototype();crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(p));
        self.property_attrs.insert((o.0,"length".into()),(true,false,true));
        self.property_attrs.insert((o.0,iter),(true,false,true));
        self.property_attrs.insert((o.0,"callee".into()),if mapped{(true,false,true)}else{(false,false,false)});
        if mapped{
            let names=crate::runtime::object::mapped_argument_names(params.iter().map(|p|p.name.as_str()).enumerate(),args.len());
            if !names.is_empty(){self.capture_environment(env);self.arguments_maps.insert(o.0,ParameterMap{env,names});}
        }
        Value::Object(o)
    }
    pub(super) fn argument_mapped_value(&self,o:ObjectRef,key:&str)->Option<Value>{
        let map=self.arguments_maps.get(&o.0)?;
        let name=map.names.get(&canonical_index(key)?)?;
        self.envs[map.env].vars.get(name).cloned()
    }
    pub(super) fn argument_update_mapping(&mut self,o:ObjectRef,key:&str,d:&PropertyDesc){
        let Some(i)=canonical_index(key)else{return;};
        let Some(map)=self.arguments_maps.get_mut(&o.0)else{return;};
        let Some(name)=map.names.get(&i).cloned()else{return;};
        if !d.accessor(){
            if let Some(v)=&d.value{self.envs[map.env].vars.insert(name,v.clone());}
        }
        if d.accessor()||d.writable==Some(false){map.names.remove(&i);}
    }
    pub(super) fn argument_delete_mapping(&mut self,o:ObjectRef,key:&str){
        if let Some(i)=canonical_index(key){
            if let Some(map)=self.arguments_maps.get_mut(&o.0){map.names.remove(&i);}
        }
    }
}
