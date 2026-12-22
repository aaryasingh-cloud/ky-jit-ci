from pathlib import Path
p=Path("src/vm/interpreter.rs");s=p.read_text()
needle='        set_value(self,"Reflect",Value::Object(ro))?;'
assert s.count(needle)==1
s=s.replace(needle,needle+'''
        // Math and JSON use the same ordinary namespace representation as
        // Reflect. Keep existing native implementations and descriptors.
        for (name,methods,constants) in [
            ("Math",&["abs","acos","acosh","asin","asinh","atan","atanh","atan2","cbrt","ceil","clz32","cos","cosh","exp","expm1","floor","fround","f16round","hypot","imul","log","log1p","log2","log10","max","min","pow","random","round","sign","sin","sinh","sqrt","tan","tanh","trunc"][..],&["E","LN10","LN2","LOG10E","LOG2E","PI","SQRT1_2","SQRT2"][..]),
            ("JSON",&["parse","stringify"][..],&[][..]),
        ] {
            let Value::Object(o)=self.vm_new_object()? else{unreachable!()};
            let legacy=Value::BuiltinMethod{receiver:Box::new(Value::Null),method:name.into()};
            for key in constants {
                let value=self.vm_get_prop(legacy.clone(),Value::String((*key).into()))?;
                self.shape_transition_add(o,key,value)?;
                self.property_attrs.insert((o.0,(*key).into()),(false,false,false));
            }
            for key in methods {
                self.shape_transition_add(o,key,Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("{name}.{key}")})?;
                self.property_attrs.insert((o.0,(*key).into()),(true,false,true));
            }
            let tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").unwrap());
            self.shape_transition_add(o,&tag,Value::String(name.into()))?;
            self.property_attrs.insert((o.0,tag),(false,false,true));
            set_value(self,name,Value::Object(o))?;
        }
''',1)
p.write_text(s)
