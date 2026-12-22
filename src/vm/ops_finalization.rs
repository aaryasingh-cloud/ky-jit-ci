//! ECMAScript FinalizationRegistry on the canonical JX-VM heap.
//!
//! Each registry holds the cleanup callback strongly in its own heap slot.
//! Registration target and unregister token remain WEAK, in a side table
//! whose owners are actual GC-traced registry objects. Held values are rooted
//! conditionally while their registry is alive (GC fixed-point in helpers).
//! Dead targets become queued cleanup jobs after sweeping; cleanup scheduling
//! is performed at the VM's ordinary host job checkpoint, not inside GC.
use crate::reference::interpreter::{ObjectRef,Value};
use crate::vm::helpers::{heap_get,heap_get_mut,set_proto_link,shape_name_of};
use crate::vm::interpreter::Interpreter;
use crate::vm::ops_async::BuiltinOutcome;

#[derive(Debug,Clone)]
pub struct FinalizationRegistration {
    /// Never treat this as a strong GC root or ordinary heap object field.
    pub target:Value,
    /// Strongly reachable only while the registry is reachable.
    pub holdings:Value,
    /// Weak unregister token. None corresponds to omitted/undefined.
    pub token:Option<Value>,
}
#[derive(Debug,Clone)]
pub struct FinalizationCleanup {
    pub callback:Value,
    pub holdings:Value,
}
impl Interpreter {
    pub(crate) fn vm_finalization_proto(&mut self)->ObjectRef{
        if let Some(p)=self.builtin_protos.get("FinalizationRegistry"){return *p;}
        let parent=self.object_prototype();
        let tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").expect("toStringTag well-known symbol"));
        let names=vec!["constructor".to_string(),"register".to_string(),"unregister".to_string(),tag.clone()];
        let fields=vec![
            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"FinalizationRegistry".into()},
            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"FinalizationRegistryProto.register".into()},
            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"FinalizationRegistryProto.unregister".into()},
            Value::String("FinalizationRegistry".into()),
        ];
        let shape=self.heap.create_shape("FinalizationRegistryPrototype".into(),names,
            vec![crate::vm::helpers::dynamic_field_type();fields.len()],0,
            crate::vm::helpers::object_elem_kind());
        let obj=self.heap.allocate(shape,fields.len());
        heap_get_mut(&mut self.heap,obj).expect("fresh FinalizationRegistryPrototype").fields=fields;
        set_proto_link(self.heap.get_mut(obj),Some(parent));
        for key in ["constructor","register","unregister"] {
            self.property_attrs.insert((obj.0,key.into()),(true,false,true));
        }
        self.property_attrs.insert((obj.0,tag),(false,false,true));
        self.builtin_protos.insert("FinalizationRegistry".into(),obj);
        obj
    }

    pub(crate) fn vm_construct_finalization(&mut self,cleanup:Value)->Result<Value,String>{
        let callable=self.reflect_callable(&cleanup) &&
            !matches!(&cleanup,Value::Object(o) if crate::vm::helpers::is_class(&self.heap,*o));
        if !callable{return Err("TypeError: FinalizationRegistry cleanup callback must be callable".into());}
        let parent=self.vm_finalization_proto();
        let shape=self.heap.create_shape("FinalizationRegistry".into(),
            vec!["«cleanup»".into()],
            vec![crate::vm::helpers::dynamic_field_type()],0,
            crate::vm::helpers::object_elem_kind());
        let obj=self.heap.try_allocate(shape,1)?;
        let h=heap_get_mut(&mut self.heap,obj)?;
        h.fields=vec![cleanup];
        set_proto_link(h,Some(parent));
        Ok(Value::Object(obj))
    }

    fn vm_finalization_brand(&self,receiver:Value)->Result<ObjectRef,String>{
        let Value::Object(o)=receiver else{
            return Err("TypeError: incompatible FinalizationRegistry receiver".into());
        };
        if shape_name_of(&self.heap,o).as_deref()!=Some("FinalizationRegistry") {
            return Err("TypeError: incompatible FinalizationRegistry receiver".into());
        }
        let h=heap_get(&self.heap,o)?;
        if h.fields.is_empty(){return Err("TypeError: invalid FinalizationRegistry".into());}
        Ok(o)
    }

    pub(crate) fn vm_finalization_register(&mut self,receiver:Value,args:&[Value])
        ->Result<BuiltinOutcome,String>{
        let owner=self.vm_finalization_brand(receiver)?;
        let target=args.first().cloned().unwrap_or(Value::Undefined);
        let holdings=args.get(1).cloned().unwrap_or(Value::Undefined);
        let token=args.get(2).cloned().unwrap_or(Value::Undefined);
        if !self.can_be_held_weakly(&target){
            return Err("TypeError: FinalizationRegistry target cannot be held weakly".into());
        }
        if crate::vm::helpers::same_value_heap(&self.heap,&target,&holdings){
            return Err("TypeError: FinalizationRegistry holdings must differ from target".into());
        }
        if token!=Value::Undefined && !self.can_be_held_weakly(&token){
            return Err("TypeError: invalid FinalizationRegistry unregister token".into());
        }
        let token=if token==Value::Undefined{None}else{Some(token)};
        self.finalization_records.entry(owner).or_default()
            .push(FinalizationRegistration{target,holdings,token});
        Ok(BuiltinOutcome::Direct(Value::Undefined))
    }

    pub(crate) fn vm_finalization_unregister(&mut self,receiver:Value,args:&[Value])
        ->Result<BuiltinOutcome,String>{
        let owner=self.vm_finalization_brand(receiver)?;
        let token=args.first().cloned().unwrap_or(Value::Undefined);
        if !self.can_be_held_weakly(&token) {
            return Err("TypeError: FinalizationRegistry.unregister token cannot be held weakly".into());
        }
        let mut removed=false;
        if let Some(records)=self.finalization_records.get_mut(&owner){
            records.retain(|r|{
                let matches=r.token.as_ref().is_some_and(|v|v==&token);
                if matches {removed=true;}
                !matches
            });
        }
        Ok(BuiltinOutcome::Direct(Value::Bool(removed)))
    }
}
