from pathlib import Path
p=Path("src/vm/ops_classes.rs");s=p.read_text()
needle='''        if method=="Promise" {
            let parent=self.object_prototype();'''
assert s.count(needle)==1
s=s.replace(needle,'''        if method=="Symbol" {
            let parent=self.object_prototype();
            let tpk=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap());
            let keys=vec!["constructor".into(),"valueOf".into(),tpk.clone()];
            let shape=self.heap.create_shape("SymbolPrototype".into(),keys,
                vec![crate::vm::helpers::dynamic_field_type();3],0,crate::vm::helpers::object_elem_kind());
            let h=self.heap.get_mut(obj);
            h.shape_id=shape;
            h.fields=vec!["Symbol","Symbol.valueOf","Symbol.toPrimitive"].into_iter()
                .map(|m|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:m.into()}).collect();
            set_proto_link(h,Some(parent));
            self.property_attrs.insert((obj.0,"constructor".into()),(true,false,true));
            self.property_attrs.insert((obj.0,"valueOf".into()),(true,false,true));
            self.property_attrs.insert((obj.0,tpk),(false,false,true));
            return obj;
        }
'''+needle,1)
p.write_text(s)
p=Path("src/vm/ops_async.rs");s=p.read_text()
needle='''            "Number.valueOf" | "Boolean.valueOf" => {'''
assert s.count(needle)==1
s=s.replace(needle,'''            "Symbol.valueOf" | "Symbol.toPrimitive" => {
                let v=self.vm_primitive_wrapper_value(&receiver);
                if !matches!(v,Value::Symbol(_)){return Err("TypeError: Symbol method requires a Symbol receiver".into());}
                Ok(BuiltinOutcome::Direct(v))
            }
'''+needle,1)
p.write_text(s)
p=Path("src/vm/ops_objects.rs");s=p.read_text()
needle='''            Value::Symbol(id)=>match &key{
                PropKey::Name(n) if n=="description"'''
assert s.count(needle)==1
s=s.replace(needle,'''            Value::Symbol(id)=>match &key{
                PropKey::Name(n) if n=="valueOf"=>Ok(Value::BuiltinMethod{receiver:Box::new(obj.clone()),method:"Symbol.valueOf".into()}),
                PropKey::Name(n) if n==&format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap())=>Ok(Value::BuiltinMethod{receiver:Box::new(obj.clone()),method:"Symbol.toPrimitive".into()}),
                PropKey::Name(n) if n=="description"''',1)
needle='''"String.valueOf" | "Number.valueOf" | "Boolean.valueOf" | "String.toString" => 0,'''
assert s.count(needle)==1
s=s.replace(needle,needle.replace(' | "String.toString"', ' | "Symbol.valueOf" | "String.toString"')+'\n    "Symbol.toPrimitive" => 1,',1)
p.write_text(s)
