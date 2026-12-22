//! WeakRef and FinalizationRegistry internal slots.
//! The reference heap is an arena and does not currently collect garbage.
//! Consequently no target is reclaimed and no cleanup job is fabricated.
//! The cells retain the identity information needed for a future collector.
use super::{Interpreter,Value,ObjectRef,symbol_key,well_known_symbol};
use crate::ir::types::ElemKind;
use crate::vm::helpers::set_proto_link;

pub(super) struct RegistryCell { target:Value, holdings:Value, token:Value }
pub(super) struct RegistrySlots { cleanup:Value, cells:Vec<RegistryCell> }

impl Interpreter {
    fn can_be_held_weakly(&self,v:&Value)->bool {
        self.property_is_object(v)||matches!(v,Value::Symbol(id) if !self.symbol_registry.is_registered(*id))
    }
    pub(super) fn weak_ref_proto(&mut self,name:&str)->ObjectRef{
        if let Some(p)=self.builtin_protos.get(name){return *p;}
        let methods:&[&str]=if name=="WeakRef"{&["deref"]}else{&["register","unregister"]};
        let tag=symbol_key(well_known_symbol("toStringTag").unwrap());
        let mut keys=vec!["constructor".into(),tag.clone()];
        let mut values=vec![
            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:name.into()},
            Value::String(name.into())
        ];
        for &m in methods {
            keys.push(m.into());values.push(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("{name}Proto.{m}")});
        }
        let shape=self.heap.create_shape(format!("{name}Prototype"),keys,vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,values.len());self.heap.get_mut(o).fields=values;
        self.builtin_protos.insert(name.into(),o);
        let p=self.object_prototype();set_proto_link(self.heap.get_mut(o),Some(p));
        self.property_attrs.insert((o.0,"constructor".into()),(true,false,true));
        self.property_attrs.insert((o.0,tag),(false,false,true));
        for &m in methods {self.property_attrs.insert((o.0,m.into()),(true,false,true));}
        o
    }
    fn weak_ref_validate(&self,name:&str,arg:&Value)->Result<(),String>{
        if name=="WeakRef"&&!self.can_be_held_weakly(arg){return Err("TypeError: WeakRef target cannot be held weakly".into());}
        if name=="FinalizationRegistry"&&!self.is_callable(arg){return Err("TypeError: cleanup callback is not callable".into());}
        Ok(())
    }
    pub(super) fn weak_ref_construct(&mut self,name:&str,arg:Value,new_target:Option<Value>)->Result<Value,String>{
        self.weak_ref_validate(name,&arg)?;
        let proto=match new_target{
            Some(t)=>match self.get_prop(t,Value::String("prototype".into()))? {
                Value::Object(p)=>p,_=>self.weak_ref_proto(name)
            },
            None=>self.weak_ref_proto(name),
        };
        let shape=self.heap.create_shape(name.into(),vec![],vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,0);
        set_proto_link(self.heap.get_mut(o),Some(proto));
        self.weak_ref_construct_into(name,o,arg)
    }
    pub(super) fn weak_ref_construct_into(&mut self,name:&str,o:ObjectRef,arg:Value)->Result<Value,String>{
        self.weak_ref_validate(name,&arg)?;
        let shape=self.heap.create_shape(name.into(),vec![],vec![],0,ElemKind::PackedObject);
        let obj=self.heap.get_mut(o);obj.shape_id=shape;obj.fields.clear();
        if name=="WeakRef"{self.weak_ref_targets.insert(o.0,arg);}
        else{self.finalization_registries.insert(o.0,RegistrySlots{cleanup:arg,cells:Vec::new()});}
        Ok(Value::Object(o))
    }
    pub(super) fn weak_ref_method(&mut self,receiver:Value,name:&str,args:&[Value])->Result<Value,String>{
        let Value::Object(o)=receiver else{return Err("TypeError: incompatible weak reference receiver".into());};
        if name=="WeakRefProto.deref"{
            return self.weak_ref_targets.get(&o.0).cloned().ok_or_else(||"TypeError: receiver has no WeakRef internal slot".into());
        }
        if !self.finalization_registries.contains_key(&o.0){return Err("TypeError: receiver has no FinalizationRegistry internal slot".into());}
        let arg=args.first().cloned().unwrap_or(Value::Undefined);
        if name=="FinalizationRegistryProto.register"{
            let holdings=args.get(1).cloned().unwrap_or(Value::Undefined);
            let token=args.get(2).cloned().unwrap_or(Value::Undefined);
            if !self.can_be_held_weakly(&arg)||self.same_value(&arg,&holdings){
                return Err("TypeError: invalid finalization target or holdings".into());
            }
            if !matches!(token,Value::Undefined)&&!self.can_be_held_weakly(&token){return Err("TypeError: invalid unregister token".into());}
            self.finalization_registries.get_mut(&o.0).unwrap().cells.push(RegistryCell{target:arg,holdings,token});
            return Ok(Value::Undefined);
        }
        if name=="FinalizationRegistryProto.unregister"{
            if !self.can_be_held_weakly(&arg){return Err("TypeError: invalid unregister token".into());}
            let mut cells=std::mem::take(&mut self.finalization_registries.get_mut(&o.0).unwrap().cells);
            let old=cells.len();
            cells.retain(|c|matches!(c.token,Value::Undefined)||!self.same_value(&c.token,&arg));
            let removed=cells.len()!=old;
            self.finalization_registries.get_mut(&o.0).unwrap().cells=cells;
            return Ok(Value::Bool(removed));
        }
        Err("TypeError: invalid weak reference method".into())
    }
}
