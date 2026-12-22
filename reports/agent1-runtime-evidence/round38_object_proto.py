from pathlib import Path
p=Path("src/vm/ops_objects.rs");s=p.read_text()
a='''        let shape=self.heap.create_shape("Object".into(),vec!["constructor".into()],
            vec![crate::vm::helpers::dynamic_field_type()],0,crate::vm::helpers::object_elem_kind());
        let h=self.heap.get_mut(obj);
        h.shape_id=shape;
        h.fields.push(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Object".into()});
        self.property_attrs.insert((obj.0,"constructor".into()),(true,false,true));'''
b='''        let methods=["constructor","toString","valueOf","hasOwnProperty","isPrototypeOf","propertyIsEnumerable"];
        let shape=self.heap.create_shape("Object".into(),methods.iter().map(|m|m.to_string()).collect(),
            vec![crate::vm::helpers::dynamic_field_type();methods.len()],0,crate::vm::helpers::object_elem_kind());
        let h=self.heap.get_mut(obj);
        h.shape_id=shape;
        h.fields=methods.iter().map(|m|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:if *m=="constructor"{"Object".into()}else{format!("ObjectProto.{m}")}}).collect();
        for m in methods{self.property_attrs.insert((obj.0,m.into()),(true,false,true));}'''
assert s.count(a)==1
s=s.replace(a,b,1)
p.write_text(s)
