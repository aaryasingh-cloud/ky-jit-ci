from pathlib import Path
p=Path("src/vm/ops_classes.rs");s=p.read_text()
a='        if matches!(method,"Number"|"Boolean"|"String"){'
assert s.count(a)==1
s=s.replace(a,'''        if method=="Function"{
            let methods=["constructor","call","apply","bind","toString"];
            let mut keys=vec!["length".into(),"name".into()];
            keys.extend(methods.iter().map(|m|m.to_string()));
            let shape=self.heap.create_shape("FunctionPrototype".into(),keys.clone(),
                vec![crate::vm::helpers::dynamic_field_type();keys.len()],0,crate::vm::helpers::object_elem_kind());
            let parent=self.object_prototype();
            let h=self.heap.get_mut(obj);
            h.shape_id=shape;
            h.fields=vec![Value::Int(0),Value::String(String::new())];
            h.fields.extend(methods.iter().map(|m|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:if *m=="constructor"{"Function".into()}else{format!("FunctionProto.{m}")}}));
            set_proto_link(h,Some(parent));
            for k in keys{
                let writable=!matches!(k.as_str(),"name"|"length");
                self.property_attrs.insert((obj.0,k),(writable,false,true));
            }
            return obj;
        }
'''+a,1)
p.write_text(s)
p=Path("src/vm/ops_objects.rs");s=p.read_text()
a='!(closure_metadata||sh.name=="Object"||'
assert s.count(a)==1
s=s.replace(a,'!(closure_metadata||sh.name=="FunctionPrototype"||sh.name=="Object"||',1)
# On the now-materialized function prototype use the canonical descriptor
# path, not the legacy virtual-method rejection.
a='if self.builtin_protos.values().any(|p|p==o) && builtin_method_for(&sh.name,&key,obj.clone()).is_some(){return Ok(None);}'
assert s.count(a)==1
s=s.replace(a,'if sh.name!="FunctionPrototype" && self.builtin_protos.values().any(|p|p==o) && builtin_method_for(&sh.name,&key,obj.clone()).is_some(){return Ok(None);}',1)
p.write_text(s)
p=Path("src/vm/ops_async.rs");s=p.read_text()
a='''                    !self.builtin_protos.values().any(|p|p==o) &&
                    heap_get(&self.heap,*o).ok().and_then(|h|self.heap.get_shape(h.shape_id)).is_some_and(|sh|'''
assert s.count(a)==1
s=s.replace(a,'''                    heap_get(&self.heap,*o).ok().and_then(|h|self.heap.get_shape(h.shape_id)).is_some_and(|sh|
                        sh.name=="FunctionPrototype"||(!self.builtin_protos.values().any(|p|p==o) && (''',1)
a='sh.name.starts_with("shape+")||sh.name.starts_with("shape-")))));'
assert s.count(a)==1
s=s.replace(a,'sh.name.starts_with("shape+")||sh.name.starts_with("shape-")))))));',1)
p.write_text(s)
