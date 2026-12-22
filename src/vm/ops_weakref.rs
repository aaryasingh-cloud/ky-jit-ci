//! Native ECMAScript WeakRef semantics in the canonical JX-VM heap.
//!
//! [[Target]] is NOT stored as a heap object field: ordinary heap tracing must
//! not retain weakly referenced targets. A weak side table maps the actual
//! WeakRef object to its target and is pruned/relocated by the same VM GC.
//! AddToKeptObjects uses VM job-scoped roots, never a permanent strong edge.
//! All constructor/prototype/brand effects use the normal VM and heap.
use crate::reference::interpreter::{ObjectRef, Value};
use crate::vm::helpers::{heap_get_mut, set_proto_link, shape_name_of};
use crate::vm::interpreter::Interpreter;

impl Interpreter {
    pub(crate) fn vm_weak_ref_proto(&mut self) -> ObjectRef {
        if let Some(p)=self.builtin_protos.get("WeakRef") {return *p;}
        let parent=self.object_prototype();
        let tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").expect("well-known toStringTag"));
        let keys=vec!["constructor".to_owned(),"deref".to_owned(),tag.clone()];
        let fields=vec![
            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"WeakRef".to_owned()},
            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"WeakRefProto.deref".to_owned()},
            Value::String("WeakRef".to_owned().into())
        ];
        let shape=self.heap.create_shape("WeakRefPrototype".into(),keys,
            vec![crate::vm::helpers::dynamic_field_type();fields.len()],
            0,crate::vm::helpers::object_elem_kind());
        let proto=self.heap.allocate(shape,fields.len());
        let h=self.heap.get_mut(proto);
        h.fields=fields;
        set_proto_link(h,Some(parent));
        for key in ["constructor","deref"]{
            self.property_attrs.insert((proto.0,key.to_owned()),(true,false,true));
        }
        self.property_attrs.insert((proto.0,tag),(false,false,true));
        self.builtin_protos.insert("WeakRef".to_owned(),proto);
        proto
    }

    pub(crate) fn vm_construct_weak_ref(&mut self,target:Value)->Result<Value,String>{
        if !self.can_be_held_weakly(&target){
            return Err("TypeError: WeakRef target cannot be held weakly".into());
        }
        let parent=self.vm_weak_ref_proto();
        let shape=self.heap.create_shape("WeakRef".into(),vec![],vec![],
            0,crate::vm::helpers::object_elem_kind());
        let obj=self.heap.try_allocate(shape,0)?;
        set_proto_link(heap_get_mut(&mut self.heap,obj)?,Some(parent));
        // This table is excluded from gather_vm_roots. The collector retains
        // its key only when the instance is otherwise reachable and replaces
        // dead targets with Undefined. During the current Job the spec keeps
        // the referent alive after both construction and dereference.
        self.weak_ref_targets.insert(obj,target.clone());
        self.weak_kept_alive.push(target);
        Ok(Value::Object(obj))
    }

    pub(crate) fn vm_weak_ref_deref(&mut self,receiver:Value)->Result<Value,String>{
        let Value::Object(obj)=receiver else{
            return Err("TypeError: WeakRef.prototype.deref incompatible receiver".into());
        };
        if shape_name_of(&self.heap,obj).as_deref()!=Some("WeakRef"){
            return Err("TypeError: WeakRef.prototype.deref incompatible receiver".into());
        }
        let target=self.weak_ref_targets.get(&obj).cloned()
            .unwrap_or(Value::Undefined);
        if target!=Value::Undefined{
            self.weak_kept_alive.push(target.clone());
        }
        Ok(target)
    }
}
