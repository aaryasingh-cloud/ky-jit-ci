//! Observable collection insertion order and live iteration. Deleted entries
//! remain tombstones while cursors can observe their positions; ordinary
//! insertions append at the end, including reinsertion after deletion.
use super::{Interpreter,Value,ObjectRef,well_known_symbol,ARRAY_ELEM_CAP};
use crate::ir::types::ElemKind;
impl Interpreter{
    pub(super) fn set_prototype(&mut self)->ObjectRef{
        if let Some(p)=self.builtin_protos.get("Set"){return *p;}
        let tag=super::symbol_key(well_known_symbol("toStringTag").unwrap());
        let iter=super::symbol_key(well_known_symbol("iterator").unwrap());
        let native=|m:&str|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:m.into()};
        let mut keys=vec!["constructor".into(),"«get»size".into()];
        let mut vals=vec![native("Set"),native("SetProto.get size")];
        for m in ["add","clear","delete","entries","forEach","has","keys","values","difference","intersection","union","symmetricDifference","isSubsetOf","isSupersetOf","isDisjointFrom"]{
            keys.push(m.into());vals.push(native(&format!("SetProto.{}",if m=="keys"{"values"}else{m})));
        }
        keys.push(iter.clone());vals.push(native("SetProto.values"));
        keys.push(tag.clone());vals.push(Value::String("Set".into()));
        let shape=self.heap.create_shape("SetPrototype".into(),keys.clone(),vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,vals.len());self.heap.get_mut(o).fields=vals;
        for k in keys{let prop=k.strip_prefix("«get»").unwrap_or(&k);self.property_attrs.insert((o.0,prop.into()),(prop!="size"&&prop!=tag,false,true));}
        let p=self.object_prototype();crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(p));
        self.builtin_protos.insert("Set".into(),o);o
    }

    /// Real prototype methods, shared by instances and accessed through
    /// ordinary property lookup, so overrides and deletion remain observable.
    pub(super) fn map_weak_prototype(&mut self,name:&str)->ObjectRef{
        if let Some(p)=self.builtin_protos.get(name){return *p;}
        let tag=super::symbol_key(well_known_symbol("toStringTag").unwrap());
        let native=|m:&str|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:m.into()};
        let mut keys=vec!["constructor".to_string()];
        let mut vals=vec![native(name)];
        let methods:&[&str]=match name{
            "Map"=>&["clear","delete","entries","forEach","get","getOrInsert","getOrInsertComputed","has","keys","set","values"],
            "WeakMap"=>&["delete","get","getOrInsert","getOrInsertComputed","has","set"],
            "WeakSet"=>&["add","delete","has"],
            _=>unreachable!()
        };
        for m in methods{
            keys.push((*m).into());vals.push(native(&format!("{name}Proto.{m}")));
        }
        if name=="Map"{
            keys.push("«get»size".into());vals.push(native("MapProto.get size"));
            keys.push(super::symbol_key(well_known_symbol("iterator").unwrap()));vals.push(native("MapProto.entries"));
        }
        keys.push(tag.clone());vals.push(Value::String(name.into()));
        let shape=self.heap.create_shape(format!("{name}Prototype"),keys.clone(),vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,vals.len());self.heap.get_mut(o).fields=vals;
        for k in keys{
            let prop=k.strip_prefix("«get»").unwrap_or(&k);
            self.property_attrs.insert((o.0,prop.into()),(prop!="size"&&prop!=tag,false,true));
        }
        let p=self.object_prototype();crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(p));
        self.builtin_protos.insert(name.into(),o);o
    }

    pub(super) fn collection_slots(&self,o:ObjectRef)->Option<ObjectRef>{
        let obj=self.heap.get(o);
        let shape=self.heap.get_shape(obj.shape_id)?;
        let i=shape.field_names.iter().position(|n|n=="«entries»")?;
        match obj.fields.get(i)?{Value::Object(a)=>Some(*a),_=>None}
    }
    pub(super) fn collection_iter(&mut self,o:ObjectRef,kind:&str)->Value{
        let map=self.shape_name(o).as_deref()==Some("Map");
        let name=if map{"MapIterator"}else{"SetIterator"};
        let shape=self.heap.create_shape(name.into(),vec!["«collection»".into(),"«pos»".into(),"«kind»".into()],vec![],0,ElemKind::PackedObject);
        let it=self.heap.allocate(shape,3);
        self.heap.get_mut(it).fields=vec![Value::Object(o),Value::Number(0.),Value::String(kind.into())];
        let p=self.iterator_kind_proto(name);crate::vm::helpers::set_proto_link(self.heap.get_mut(it),Some(p));
        Value::Object(it)
    }
    pub(super) fn collection_next(&mut self,it:ObjectRef)->Result<Value,String>{
        let f=self.heap.get(it).fields.clone();
        let Value::Object(o)=f[0]else{return Ok(self.make_iter_result(Value::Undefined,true));};
        let a=self.collection_slots(o).ok_or("TypeError: incompatible collection iterator")?;
        let mut i=if let Value::Number(n)=f[1]{n as usize}else{0};
        let Value::String(kind)=&f[2]else{unreachable!()};
        let map=self.shape_name(o).as_deref()==Some("Map");
        while let Some(index)=crate::runtime::collections::next_live_index(&self.heap.get(a).fields,i){
            let v=self.heap.get(a).fields[index].clone();i=index+1;
            self.heap.get_mut(it).fields[1]=Value::Number(i as f64);
            let v=if map{
                let Value::Object(p)=v else{continue;};
                let pair=self.heap.get(p).fields.clone();
                match kind.as_str(){"keys"=>pair[0].clone(),"values"=>pair[1].clone(),_=>self.make_array(pair)}
            }else if kind=="entries"{self.make_array(vec![v.clone(),v])}else{v};
            return Ok(self.make_iter_result(v,false));
        }
        self.heap.get_mut(it).fields[0]=Value::Undefined;
        Ok(self.make_iter_result(Value::Undefined,true))
    }
    pub(super) fn collection_construct_into(&mut self,o:ObjectRef,name:&str,input:Value)->Result<Value,String>{
        let entries=self.make_array(vec![]);
        let shape=self.heap.create_shape(name.into(),vec!["«entries»".into()],vec![],0,ElemKind::PackedObject);
        let obj=self.heap.get_mut(o);obj.shape_id=shape;obj.fields=vec![entries];
        let result=Value::Object(o);
        if matches!(input,Value::Undefined|Value::Null){return Ok(result);}
        let map=matches!(name,"Map"|"WeakMap");
        let adder=self.get_prop(result.clone(),Value::String(if map{"set"}else{"add"}.into()))?;
        if !self.is_callable(&adder){return Err("TypeError: collection adder not callable".into());}
        let m=self.get_prop(input.clone(),Value::Symbol(well_known_symbol("iterator").unwrap_or(0)))?;
        if !self.is_callable(&m){return Err("TypeError: collection input not iterable".into());}
        let it=self.call_scoped(m,vec![],Some(input))?;
        let r=self.iterator_direct(it)?;let mut count=0;
        while let Some(v)=self.iterator_step(&r)?{
            let action=(||{
                if count>=ARRAY_ELEM_CAP{return Err("RangeError: collection limit".into());}
                let args=if map{
                    if !self.property_is_object(&v){return Err("TypeError: map entry must be object".into());}
                    vec![self.get_prop(v.clone(),Value::String("0".into()))?,self.get_prop(v,Value::String("1".into()))?]
                }else{vec![v]};
                self.call_scoped(adder.clone(),args,Some(result.clone())).map(|_|())
            })();
            if let Err(e)=action{return Err(self.iterator_close_error(&r,e));}
            count+=1;
        }
        Ok(result)
    }
    pub(super) fn collection_construct(&mut self,name:&str,input:Value)->Result<Value,String>{
        let shape=self.heap.create_shape(name.into(),vec!["«entries»".into()],vec![],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,1);let p=self.builtin_proto_for(name);crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(p));
        self.collection_construct_into(o,name,input)
    }
    pub(super) fn collection_foreach(&mut self,o:ObjectRef,cb:Value,this:Value)->Result<Value,String>{
        if !self.is_callable(&cb){return Err("TypeError: collection callback not callable".into());}
        let a=self.collection_slots(o).ok_or("TypeError: incompatible collection receiver")?;
        let mut i=0;
        let map=self.shape_name(o).as_deref()==Some("Map");
        while i<self.heap.get(a).fields.len(){
            if i>=ARRAY_ELEM_CAP{return Err("RangeError: collection iteration limit".into());}
            let v=self.heap.get(a).fields[i].clone();i+=1;
            if matches!(v,Value::TdzSentinel){continue;}
            let (key,val)=if map{
                let Value::Object(p)=v else{continue;};
                let f=&self.heap.get(p).fields;(f[0].clone(),f[1].clone())
            }else{(v.clone(),v)};
            self.call_scoped(cb.clone(),vec![val,key,Value::Object(o)],Some(this.clone()))?;
        }
        Ok(Value::Undefined)
    }
    // Use the live tombstone-bearing backing store for the algorithms that
    // observe receiver mutations; copy it only for difference/union/symmetricDifference.
    pub(super) fn set_algebra(&mut self,o:ObjectRef,m:&str,other:Value)->Result<Value,String>{
        let a=self.collection_slots(o).ok_or("TypeError: incompatible Set receiver")?;
        let (has,keys,other_size)=self.set_like_parts(&other)?;
        let initial=self.entries_of(o);
        let size=initial.len() as f64;
        if (m=="isSubsetOf"&&size>other_size)||(m=="isSupersetOf"&&size<other_size){return Ok(Value::Bool(false));}
        let mut result=if matches!(m,"difference"|"union"|"symmetricDifference"){initial.clone()}else{vec![]};
        let iterate_self=matches!(m,"isSubsetOf")||matches!(m,"intersection"|"isDisjointFrom"|"difference")&&size<=other_size;
        if iterate_self{
            if m=="difference"{
                for v in initial{if self.set_like_has(&has,&other,&v)?{result.retain(|x|!self.same_value_zero(x,&v));}}
            }else{
                let mut i=0;
                while i<self.heap.get(a).fields.len(){
                    if i>=ARRAY_ELEM_CAP{return Err("RangeError: Set iteration limit".into());}
                    let v=self.heap.get(a).fields[i].clone();i+=1;
                    if matches!(v,Value::TdzSentinel){continue;}
                    let found=self.set_like_has(&has,&other,&v)?;
                    match m{
                        "isSubsetOf" if !found=>return Ok(Value::Bool(false)),
                        "isDisjointFrom" if found=>return Ok(Value::Bool(false)),
                        "intersection" if found=>{if !result.iter().any(|x|self.same_value_zero(x,&v)){result.push(v);}},
                        _=>{}
                    }
                }
            }
        }else{
            let iter=self.call_scoped(keys,vec![],Some(other))?;
            let r=self.iterator_direct(iter)?;
            if matches!(m,"union"|"symmetricDifference"){result=self.entries_of(o);}
            let mut count=0usize;
            while let Some(v)=self.iterator_step(&r)?{
                if count>=ARRAY_ELEM_CAP{return Err(self.iterator_close_error(&r,"RangeError: Set iteration limit".into()));}
                count+=1;
                let v=self.collection_normalize_key(v);
                let contains=self.heap.get(a).fields.iter().any(|x|!matches!(x,Value::TdzSentinel)&&self.same_value_zero(x,&v));
                let in_result=result.iter().any(|x|self.same_value_zero(x,&v));
                match m{
                    "difference"=>result.retain(|x|!self.same_value_zero(x,&v)),
                    "intersection" if contains&&!in_result=>result.push(v),
                    "union" if !in_result=>result.push(v),
                    "symmetricDifference"=>{if contains{result.retain(|x|!self.same_value_zero(x,&v));}else if !in_result{result.push(v);}},
                    "isSupersetOf" if !contains=>{self.iterator_close(&r)?;return Ok(Value::Bool(false));},
                    "isDisjointFrom" if contains=>{self.iterator_close(&r)?;return Ok(Value::Bool(false));},
                    _=>{}
                }
            }
        }
        if matches!(m,"isSubsetOf"|"isSupersetOf"|"isDisjointFrom"){return Ok(Value::Bool(true));}
        let s=self.make_set_object();
        if let Value::Object(out)=s{self.set_entries(out,result);}
        Ok(s)
    }
    pub(super) fn collection_normalize_key(&self,v:Value)->Value{
        crate::runtime::collections::normalize_key(v)
    }
    pub(super) fn collection_group_by(&mut self,input:Value,cb:Value,map:bool)->Result<Value,String>{
        if matches!(input,Value::Null|Value::Undefined){return Err("TypeError: groupBy input is nullish".into());}
        if !self.is_callable(&cb){return Err("TypeError: groupBy callback not callable".into());}
        let m=self.get_prop(input.clone(),Value::Symbol(well_known_symbol("iterator").unwrap_or(0)))?;
        if !self.is_callable(&m){return Err("TypeError: groupBy input not iterable".into());}
        let it=self.call_scoped(m,vec![],Some(input))?;let r=self.iterator_direct(it)?;
        let mut groups:Vec<(Value,Vec<Value>)>=vec![];let mut i=0;
        while let Some(v)=self.iterator_step(&r)?{
            let result=(||{
                if i>=ARRAY_ELEM_CAP{return Err("RangeError: groupBy limit".into());}
                let key=self.call(cb.clone(),vec![v.clone(),Value::Number(i as f64)])?;
                let key=if map{self.collection_normalize_key(key)}else{self.prop_key_value(&key)?};
                if let Some((_,vals))=groups.iter_mut().find(|(k,_)|self.same_value_zero(k,&key)){vals.push(v);}
                else{groups.push((key,vec![v]));}
                Ok(())
            })();
            if let Err(e)=result{return Err(self.iterator_close_error(&r,e));}
            i+=1;
        }
        if map{
            let out=self.make_map_object();
            let Value::Object(o)=out else{unreachable!()};let mut pairs=vec![];
            for(k,v)in groups{let arr=self.make_array(v);pairs.push(self.make_array(vec![k,arr]));}
            self.set_entries(o,pairs);Ok(out)
        }else{
            let out=self.make_object_value(vec![]);self.property_set_prototype(&out,&Value::Null)?;
            for(k,v)in groups{
                let v=self.make_array(v);
                let d=super::property_ops::PropertyDesc{value:Some(v),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()};
                self.property_define_normalized(&out,&k,&d)?;
            }Ok(out)
        }
    }
}
