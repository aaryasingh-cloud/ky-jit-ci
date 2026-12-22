//! Observable Array prototype algorithms shared by ordinary arrays and
//! array-like receivers. Capture length once, but perform each indexed
//! HasProperty/Get/Set at the point specified by ECMA-262.
use super::{Interpreter, Value, ObjectRef, BinOp, ARRAY_ELEM_CAP, well_known_symbol, is_typed_array_name};
use std::cmp::Ordering;

// Ordinary joins retain the UTF-8 builder fast path. Promote once only when
// a string contains unpaired UTF-16 code units; never substitute U+FFFD.
#[derive(Default)]
struct JoinBuffer {
    text:String,
    units:Option<Vec<u16>>,
}
impl JoinBuffer {
    fn push(&mut self,value:&Value){
        match value {
            Value::String(s)=>if let Some(u)=&mut self.units{u.extend(s.encode_utf16());}else{self.text.push_str(s);},
            Value::Utf16String(u)=>{
                let units=self.units.get_or_insert_with(||std::mem::take(&mut self.text).encode_utf16().collect());
                units.extend_from_slice(u);
            },
            _=>unreachable!("join string conversion must return a String"),
        }
    }
    fn finish(self)->Value{
        match self.units{Some(u)=>Value::from_utf16_units(u),None=>Value::String(self.text.into())}
    }
}
impl Interpreter {
    pub(super) fn array_prototype(&mut self)->ObjectRef{
        if let Some(p)=self.builtin_protos.get("Array"){return *p;}
        let shape=self.heap.create_shape("ArrayPrototype".into(),vec![],vec![],0x10,crate::ir::types::ElemKind::PackedObject);
        let o=self.heap.allocate(shape,0);
        self.builtin_protos.insert("Array".into(),o);
        self.array_proto=Some(o);
        let parent=self.object_prototype();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(parent));
        let mut entries=indexmap::IndexMap::new();
        entries.insert("constructor".into(),Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Array".into()});
        for k in ["push", "pop", "map", "filter", "forEach", "find", "findIndex", "findLast", "findLastIndex", "some", "every", "reduce", "reduceRight", "slice", "splice", "indexOf", "lastIndexOf", "includes", "sort", "reverse", "join", "concat", "shift", "unshift", "fill", "at", "keys", "values", "entries", "flat", "toString", "toLocaleString", "flatMap", "copyWithin", "with", "toSorted", "toReversed", "toSpliced"]{
            entries.insert(k.into(),Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("ArrayProto.{k}")});
        }
        let iterator=super::symbol_key(well_known_symbol("iterator").unwrap());
        entries.insert(iterator,entries["values"].clone());
        let names=["at","copyWithin","entries","fill","find","findIndex","findLast","findLastIndex","flat","flatMap","includes","keys","toReversed","toSorted","toSpliced","values"];
        let shape=self.heap.create_shape("Object".into(),names.iter().map(|s|s.to_string()).collect(),vec![],0,crate::ir::types::ElemKind::PackedObject);
        let u=self.heap.allocate(shape,names.len());
        self.heap.get_mut(u).fields=vec![Value::Bool(true);names.len()];
        self.null_prototype_objects.insert(u.0);
        let unscopables=super::symbol_key(well_known_symbol("unscopables").unwrap());
        entries.insert(unscopables.clone(),Value::Object(u));
        for k in entries.keys(){self.property_attrs.insert((o.0,k.clone()),(k!=&unscopables,false,true));}
        self.array_named.insert(o.0,entries);
        o
    }

    pub(super) fn ordinary_array(&self,v:&Value)->bool {
        matches!(v,Value::Object(o) if self.is_array_object(*o) && !self.shape_name(*o).as_deref().is_some_and(is_typed_array_name))
    }
    /// `ordinary_array` for an object already known to be an object, without
    /// cloning the shape name: indexed assignment asks on every element store.
    pub(super) fn ordinary_array_ref(&self,o:ObjectRef)->bool {
        let sid=self.heap.get(o).shape_id;
        self.heap.get_shape(sid).is_some_and(|s|s.flags&0x10!=0&&!is_typed_array_name(&s.name))
    }
    pub(super) fn array_to_object(&mut self,v:Value)->Result<Value,String>{
        if matches!(v,Value::Null|Value::Undefined){return Err("TypeError: cannot convert null or undefined to object".into());}
        self.box_value(v)
    }
    pub(super) fn array_length_of(&mut self,o:&Value)->Result<usize,String>{
        let v=self.get_prop(o.clone(),Value::String("length".into()))?;
        let n=self.ta_to_number(&v)?;
        Ok(if n.is_nan()||n<=0.0 {0}else{n.trunc().min(9007199254740991.0) as usize})
    }
    fn array_limit(n:usize)->Result<(),String>{
        if n>ARRAY_ELEM_CAP {Err("RangeError: array operation exceeds allocation limit".into())}else{Ok(())}
    }
    pub(super) fn array_logical_length(&self,o:ObjectRef)->usize{
        self.array_logical_lengths.get(&o.0).copied().unwrap_or_else(||self.heap.get(o).fields.len())
    }
    pub(super) fn array_sparse_index(&self,o:ObjectRef,i:usize)->bool{
        i>=ARRAY_ELEM_CAP || i>self.heap.get(o).fields.len().saturating_add(16384)
    }
    pub(super) fn array_grow_logical(&mut self,o:ObjectRef,len:usize){
        if len>self.array_logical_length(o){self.array_logical_lengths.insert(o.0,len);}
    }
    pub(super) fn array_hole_create(&mut self,n:usize)->Result<Value,String>{
        if n>4294967295usize{return Err("RangeError: invalid array length".into());}
        // Keep small hole arrays compatible with existing dense readers.
        if n<=16384{
            let a=self.make_array(vec![Value::Undefined;n]);
            if let Value::Object(o)=a{if n!=0{self.array_holes.insert(o.0,(0..n).collect());}}
            return Ok(a);
        }
        let a=self.make_array(vec![]);
        if let Value::Object(o)=a{self.array_logical_lengths.insert(o.0,n);}
        Ok(a)
    }
    fn array_species_create(&mut self,o:&Value,n:usize)->Result<Value,String>{
        self.array_species_create_kind(o,n).map(|(v,_)|v)
    }
    fn array_species_create_kind(&mut self,o:&Value,n:usize)->Result<(Value,bool),String>{
        if self.array_is_array(o)?{
            let ctor=self.get_prop(o.clone(),Value::String("constructor".into()))?;
            let species=if self.property_is_object(&ctor){
                self.get_prop(ctor,Value::Symbol(well_known_symbol("species").unwrap_or(0)))?
            }else if matches!(ctor,Value::Undefined){Value::Undefined}
            else{return Err("TypeError: array constructor is not an object".into());};
            if !matches!(species,Value::Null|Value::Undefined){
                if !self.is_ctor_value(&species){return Err("TypeError: array species is not a constructor".into());}
                if !matches!(&species,Value::BuiltinMethod{method,..} if method=="Array"){
                    return self.construct_value(species,vec![Value::Number(n as f64)]).map(|v|(v,false));
                }
            }
        }
        self.array_hole_create(n).map(|v|(v,true))
    }
    fn array_get_index(&mut self,o:&Value,i:usize)->Result<Value,String>{
        self.get_prop(o.clone(),Value::String(i.to_string().into()))
    }
    fn array_has_index(&mut self,o:&Value,i:usize)->Result<bool,String>{
        Ok(matches!(self.binop(BinOp::In,Value::String(i.to_string().into()),o.clone())?,Value::Bool(true)))
    }
    fn array_write(&mut self,o:&Value,key:String,v:Value)->Result<(),String>{
        if self.property_set_receiver(o.clone(),Value::String(key.into()),v,o.clone())?{Ok(())}
        else{Err("TypeError: property write rejected".into())}
    }
    fn array_set_index(&mut self,o:&Value,i:usize,v:Value)->Result<(),String>{
        self.array_write(o,i.to_string(),v)
    }
    pub(super) fn array_set_length(&mut self,o:&Value,n:usize)->Result<(),String>{
        self.array_write(o,"length".into(),Value::Number(n as f64))
    }
    fn array_delete_index(&mut self,o:&Value,i:usize)->Result<(),String>{
        let key=Value::String(i.to_string().into());
        if let Value::Object(r)=o {if let Some(ok)=self.proxy_delete_hook(r,&key)?{
            return if ok{Ok(())}else{Err("TypeError: cannot delete property".into())};
        }}
        if !self.delete_own_prop(o,&key)?{return Err("TypeError: cannot delete property".into());}
        Ok(())
    }
    pub(super) fn array_create_data(&mut self,o:&Value,i:usize,v:Value)->Result<(),String>{
        let key=i.to_string();
        if self.ordinary_array(o){
            let Value::Object(r)=o else{unreachable!()};
            if self.non_extensible.contains(&r.0)&&!self.has_own_prop(o,&key){return Err("TypeError: object is not extensible".into());}
            if self.has_own_prop(o,&key)&&!self.own_attrs(o,&key).2{return Err("TypeError: property is not configurable".into());}
            if i>=4294967295usize{return Err("RangeError: array index limit".into());}
            if i>=self.array_logical_length(*r)&&!self.own_attrs(o,"length").0{return Err("TypeError: array length is not writable".into());}
            if let Some(m)=self.array_named.get_mut(&r.0){
                m.shift_remove(&key);m.shift_remove(&format!("«get»{key}"));m.shift_remove(&format!("«set»{key}"));
            }
            self.property_attrs.remove(&(r.0,key.clone()));
            if self.array_sparse_index(*r,i){
                self.array_named.entry(r.0).or_default().insert(key,v);
                self.array_grow_logical(*r,i+1);return Ok(());
            }
            let len=self.array_logical_length(*r);
            let fields=&mut self.heap.get_mut(*r).fields;
            if fields.len()<=i{
                self.array_holes.entry(r.0).or_default().extend(fields.len()..i);
                fields.resize(i+1,Value::Undefined);
            }
            fields[i]=v;
            if self.array_logical_lengths.contains_key(&r.0){self.array_logical_lengths.insert(r.0,len.max(i+1));}
            if let Some(h)=self.array_holes.get_mut(&r.0){h.remove(&i);}
            return Ok(());
        }
        let desc=self.make_descriptor(vec![("value",v),("writable",Value::Bool(true)),("enumerable",Value::Bool(true)),("configurable",Value::Bool(true))]);
        self.define_property_value(o,&Value::String(key.into()),&desc)?;
        Ok(())
    }
    fn array_relative(&mut self,v:Option<&Value>,len:usize,default:usize)->Result<usize,String>{
        let Some(v)=v.filter(|v|!matches!(v,Value::Undefined))else{return Ok(default)};
        let n=self.ta_to_number(v)?;
        let n=if n.is_nan(){0.0}else{n.trunc()};
        Ok(if n<0.0{(len as f64+n).max(0.0) as usize}else{n.min(len as f64) as usize})
    }
    fn array_copy_index(&mut self,o:&Value,from:usize,to:usize)->Result<(),String>{
        if self.array_has_index(o,from)?{let v=self.array_get_index(o,from)?;self.array_set_index(o,to,v)}
        else{self.array_delete_index(o,to)}
    }
    fn array_flatten_into(&mut self,out:&Value,src:&Value,len:usize,depth:f64,pos:&mut usize,level:usize)->Result<(),String>{
        if level>256{return Err("RangeError: nested arrays too deep".into());}
        Self::array_limit(len)?;
        for i in 0..len{
            if !self.array_has_index(src,i)?{continue;}
            let v=self.array_get_index(src,i)?;
            if depth>0.0&&self.array_is_array(&v)?{
                let n=self.array_length_of(&v)?;
                self.array_flatten_into(out,&v,n,depth-1.0,pos,level+1)?;
            }else{Self::array_limit(*pos)?;self.array_create_data(out,*pos,v)?;*pos+=1;}
        }
        Ok(())
    }
    // Enumerate present indices only when the entire lookup chain is
    // ordinary and contains no indexed accessors. No Proxy Has/Get trap
    // or getter may be skipped. Non-indexed properties do not participate.
    // This is used only for enormous sparse lengths; normal dense paths
    // are unchanged.
    fn sparse_ordinary_ref(&self,o:ObjectRef)->bool{
        o!=self.global_obj&&!self.is_proxy_obj(&o)
        &&!self.arguments_maps.contains_key(&o.0)
        &&!self.module_namespaces.contains_key(&o.0)
        &&matches!(self.shape_name(o).as_deref(),Some("Object"|"ObjectPrototype"|"Array"|"ArrayPrototype"))
    }
    fn sparse_key_index(k:&str,len:usize)->Option<usize>{
        crate::runtime::property_key::sparse_sequence_index(k,len as u64).map(|i|i as usize)
    }
    fn sparse_own_indices(&self,o:ObjectRef,len:usize)->Vec<usize>{
        let mut keys=self.own_keys_of(o).into_iter().filter_map(|k|Self::sparse_key_index(&k,len)).collect::<Vec<_>>();
        keys.sort_unstable();keys.dedup();keys
    }
    fn sparse_data_indices(&mut self,o:&Value,len:usize)->Result<Option<Vec<usize>>,String>{
        let mut target=o.clone();let mut indices=Vec::new();
        for _ in 0..256{
            let Value::Object(r)=target else{return Ok(if matches!(target,Value::Null){indices.sort_unstable();indices.dedup();Some(indices)}else{None});};
            if !self.sparse_ordinary_ref(r){return Ok(None);}
            let keys=self.sparse_own_indices(r,len);
            for i in keys{
                let key=Value::String(i.to_string().into());
                if self.property_current(&Value::Object(r),&key)?.is_some_and(|d|d.accessor()){return Ok(None);}
                indices.push(i);
                Self::array_limit(indices.len())?;
            }
            target=self.property_get_prototype(&Value::Object(r))?;
        }
        Ok(None)
    }
    fn array_compare(&mut self,a:&Value,b:&Value,cb:&Value)->Result<Ordering,String>{
        if matches!(a,Value::Undefined){return Ok(if matches!(b,Value::Undefined){Ordering::Equal}else{Ordering::Greater});}
        if matches!(b,Value::Undefined){return Ok(Ordering::Less);}
        if self.is_callable(cb){
            let v=self.call(cb.clone(),vec![a.clone(),b.clone()])?;
            let n=self.ta_to_number(&v)?;
            return Ok(if n<0.0{Ordering::Less}else if n>0.0{Ordering::Greater}else{Ordering::Equal});
        }
        // ES §23.1.3.30.1 compares the ToString forms as UTF-16 code unit
        // sequences. A string holding an unpaired surrogate lives in
        // `Value::Utf16String`, which cannot round-trip through a Rust
        // `String` (its units are not valid UTF-8) — so compare the code
        // units directly instead of re-encoding a lossy `String`.
        let a=self.to_string_value(a)?;let b=self.to_string_value(b)?;
        let au=a.string_units().unwrap_or_default();let bu=b.string_units().unwrap_or_default();
        Ok(au.cmp(&bu))
    }
    fn array_merge_sort(&mut self,a:&mut[Value],cb:&Value)->Result<(),String>{
        if a.len()<2{return Ok(());}
        let mid=a.len()/2;
        self.array_merge_sort(&mut a[..mid],cb)?;
        self.array_merge_sort(&mut a[mid..],cb)?;
        let left=a[..mid].to_vec();let right=a[mid..].to_vec();
        let(mut i,mut j)=(0,0);
        for slot in a{
            if j==right.len() || (i<left.len()&&self.array_compare(&left[i],&right[j],cb)?!=Ordering::Greater){
                *slot=left[i].clone();i+=1;
            }else{*slot=right[j].clone();j+=1;}
        }
        Ok(())
    }
    pub(super) fn array_static(&mut self,ctor:Value,m:&str,args:Vec<Value>)->Result<Value,String>{
        if m=="isArray"{return self.array_is_array(args.first().unwrap_or(&Value::Undefined)).map(Value::Bool);}
        let custom=self.is_ctor_value(&ctor)&&!matches!(&ctor,Value::BuiltinMethod{method,..} if method=="Array");
        if m=="of" {
            let n=args.len();let out=if custom{self.construct_value(ctor,vec![Value::Number(n as f64)])?}else{self.array_hole_create(n)?};
            for(i,v)in args.into_iter().enumerate(){self.array_create_data(&out,i,v)?;}
            self.array_set_length(&out,n)?;return Ok(out);
        }
        let src=args.first().cloned().unwrap_or(Value::Undefined);
        let mapper=args.get(1).filter(|v|!matches!(v,Value::Undefined)).cloned();
        if mapper.as_ref().is_some_and(|v|!self.is_callable(v)){return Err("TypeError: Array.from mapper is not callable".into());}
        let this=args.get(2).cloned().unwrap_or(Value::Undefined);
        if matches!(src,Value::Null|Value::Undefined){return Err("TypeError: cannot convert null or undefined to object".into());}
        let iter=self.get_prop(src.clone(),Value::Symbol(well_known_symbol("iterator").unwrap_or(0)))?;
        if !matches!(iter,Value::Null|Value::Undefined){
            if !self.is_callable(&iter){return Err("TypeError: iterator method is not callable".into());}
            let out=if custom{self.construct_value(ctor,vec![])?}else{self.make_array(vec![])};
            let it=self.call_scoped(iter,vec![],Some(src))?;
            let r=self.iterator_direct(it)?;let mut i=0;
            while let Some(v)=self.iterator_step(&r)?{
                let result=(||{
                    Self::array_limit(i)?;
                    let v=if let Some(f)=&mapper{self.call_scoped(f.clone(),vec![v,Value::Number(i as f64)],Some(this.clone()))?}else{v};
                    self.array_create_data(&out,i,v)
                })();
                if let Err(e)=result{return Err(self.iterator_close_error(&r,e));}
                i+=1;
            }
            self.array_set_length(&out,i)?;return Ok(out);
        }
        let src=self.array_to_object(src)?;
        let n=self.array_length_of(&src)?;
        let out=if custom{self.construct_value(ctor,vec![Value::Number(n as f64)])?}else{self.array_hole_create(n)?};
        Self::array_limit(n)?;
        for i in 0..n{
            let v=self.array_get_index(&src,i)?;
            let v=if let Some(f)=&mapper{self.call_scoped(f.clone(),vec![v,Value::Number(i as f64)],Some(this.clone()))?}else{v};
            self.array_create_data(&out,i,v)?;
        }
        self.array_set_length(&out,n)?;Ok(out)
    }
    pub(super) fn array_protocol(&mut self,receiver:Value,m:&str,args:Vec<Value>)->Result<Value,String>{
        let o=self.array_to_object(receiver)?;
        if m=="toString"{
            let join=self.get_prop(o.clone(),Value::String("join".into()))?;
            if self.is_callable(&join){return self.call_scoped(join,vec![],Some(o));}
            return self.call_method(o,"ObjectProto.toString",vec![]);
        }
        if matches!(m,"keys"|"values"|"entries"){return Ok(self.make_live_array_iterator(o,m));}
        let arg=|i:usize|args.get(i).cloned().unwrap_or(Value::Undefined);
        let len=if m=="concat"{0}else{self.array_length_of(&o)?};
        // Preserve constant-amortized append for ordinary, unmodified arrays.
        if m=="push" {
            if let Value::Object(r)=&o {
                let proto=crate::vm::helpers::proto_of(self.heap.get(*r));
                let standard=self.builtin_protos.get("Array").copied();
                if self.ordinary_array(&o)&&proto==standard&&!self.non_extensible.contains(&r.0)
                    &&self.own_attrs(&o,"length").0
                    &&!self.array_named.contains_key(&r.0)
                    &&standard.is_some_and(|p|self.heap.get(p).fields.is_empty()
                        &&crate::vm::helpers::proto_of(self.heap.get(p))==self.object_proto
                        &&self.array_named.get(&p.0).is_none_or(|m|m.keys().all(|k|super::canonical_index(k.strip_prefix("«get»").or_else(||k.strip_prefix("«set»")).unwrap_or(k)).is_none())))
                    &&self.object_proto.is_some_and(|p|self.heap.get_shape(self.heap.get(p).shape_id).is_some_and(|s|s.field_names.iter().all(|k|super::canonical_index(k.strip_prefix("«get»").or_else(||k.strip_prefix("«set»")).unwrap_or(k)).is_none())))
                    &&len==self.heap.get(*r).fields.len()
                    &&len.checked_add(args.len()).is_some_and(|n|n<=ARRAY_ELEM_CAP){
                    self.array_logical_lengths.remove(&r.0);
                    self.heap.get_mut(*r).fields.extend(args);
                    return Ok(Value::Number(self.heap.get(*r).fields.len() as f64));
                }
            }
            let n=len.checked_add(args.len()).filter(|x|*x<=9007199254740991usize).ok_or("TypeError: array length overflow")?;
            for(i,v)in args.into_iter().enumerate(){self.array_set_index(&o,len+i,v)?;}
            self.array_set_length(&o,n)?;return Ok(Value::Number(n as f64));
        }
        if m=="pop"{
            if len==0{self.array_set_length(&o,0)?;return Ok(Value::Undefined);}
            let v=self.array_get_index(&o,len-1)?;self.array_delete_index(&o,len-1)?;
            self.array_set_length(&o,len-1)?;return Ok(v);
        }
        if m=="at"{
            let n=self.ta_to_number(&arg(0))?;let n=if n.is_nan(){0.0}else{n.trunc()};
            let i=if n<0.0{len as f64+n}else{n};
            return if i<0.0||i>=len as f64{Ok(Value::Undefined)}else{self.array_get_index(&o,i as usize)};
        }
        if matches!(m,"map"|"filter"|"forEach"|"some"|"every"|"find"|"findIndex"|"findLast"|"findLastIndex"|"reduce"|"reduceRight"|"flatMap"){
            let cb=arg(0);
            if !self.is_callable(&cb){return Err("TypeError: callback is not callable".into());}
            let out=if matches!(m,"map"|"filter"|"flatMap"){Some(self.array_species_create(&o,if m=="map"{len}else{0})?)}else{None};
            let mut acc=args.get(1).cloned();let mut pos=0;
            for j in 0..len {
                Self::array_limit(j)?;
                let i=if matches!(m,"reduceRight"|"findLast"|"findLastIndex"){len-1-j}else{j};
                if !matches!(m,"find"|"findIndex"|"findLast"|"findLastIndex")&&!self.array_has_index(&o,i)?{continue;}
                let v=self.array_get_index(&o,i)?;
                if matches!(m,"reduce"|"reduceRight"){
                    acc=Some(if let Some(a)=acc{self.call(cb.clone(),vec![a,v,Value::Number(i as f64),o.clone()])?}else{v});
                    continue;
                }
                let r=self.call_scoped(cb.clone(),vec![v.clone(),Value::Number(i as f64),o.clone()],Some(arg(1)))?;
                let yes=self.to_bool(r.clone());
                match m{
                    "map"=>self.array_create_data(out.as_ref().unwrap(),i,r)?,
                    "filter" if yes=>{self.array_create_data(out.as_ref().unwrap(),pos,v)?;pos+=1;},
                    "flatMap"=>{if self.array_is_array(&r)?{let n=self.array_length_of(&r)?;self.array_flatten_into(out.as_ref().unwrap(),&r,n,0.0,&mut pos,0)?;}else{self.array_create_data(out.as_ref().unwrap(),pos,r)?;pos+=1;}},
                    "some" if yes=>return Ok(Value::Bool(true)),
                    "every" if !yes=>return Ok(Value::Bool(false)),
                    "find"|"findLast" if yes=>return Ok(v),
                    "findIndex"|"findLastIndex" if yes=>return Ok(Value::Number(i as f64)),
                    _=>{}
                }
            }
            return match m{
                "map"|"filter"|"flatMap"=>Ok(out.unwrap()),
                "some"=>Ok(Value::Bool(false)),"every"=>Ok(Value::Bool(true)),
                "findIndex"|"findLastIndex"=>Ok(Value::Number(-1.0)),
                "reduce"|"reduceRight"=>acc.ok_or("TypeError: reduce of empty array without initial value".into()),
                _=>Ok(Value::Undefined)
            };
        }
        if matches!(m,"includes"|"indexOf"|"lastIndexOf"){
            let missing=||if m=="includes"{Value::Bool(false)}else{Value::Number(-1.0)};
            if len==0{return Ok(missing());}
            let n=if m=="lastIndexOf"&&args.len()<2{len as f64-1.0}else{self.ta_to_number(&arg(1))?};
            let n=if n.is_nan(){0.0}else{n.trunc()};
            let start=if n<0.0{len as f64+n}else{n};
            if (m=="lastIndexOf"&&start<0.0)||(m!="lastIndexOf"&&start>=len as f64){return Ok(missing());}
            let start=if m=="lastIndexOf"{start.min(len as f64-1.0)}else{start.max(0.0)}as usize;
            let seek=arg(0);
            let count=if m=="lastIndexOf"{start+1}else{len-start};
            if count>ARRAY_ELEM_CAP{
                if let Some(mut indices)=self.sparse_data_indices(&o,len)?{
                    indices.retain(|&i|if m=="lastIndexOf"{i<=start}else{i>=start});
                    if m=="lastIndexOf"{indices.reverse();}
                    if m=="includes"&&matches!(seek,Value::Undefined)&&indices.len()<count{return Ok(Value::Bool(true));}
                    for i in indices{
                        let v=self.array_get_index(&o,i)?;
                        if if m=="includes"{self.same_value_zero(&v,&seek)}else{self.value_eq(v,seek.clone())}{
                            return Ok(if m=="includes"{Value::Bool(true)}else{Value::Number(i as f64)});
                        }
                    }
                    return Ok(missing());
                }
            }
            for j in 0..count{
                Self::array_limit(j)?;
                let i=if m=="lastIndexOf"{start-j}else{start+j};
                if m!="includes"&&!self.array_has_index(&o,i)?{continue;}
                let v=self.array_get_index(&o,i)?;
                if if m=="includes"{self.same_value_zero(&v,&seek)}else{self.value_eq(v,seek.clone())}{
                    return Ok(if m=="includes"{Value::Bool(true)}else{Value::Number(i as f64)});
                }
            }
            return Ok(missing());
        }
        if m=="join"||m=="toLocaleString"{
            let sep=if m=="toLocaleString"||matches!(arg(0),Value::Undefined){Value::String(",".into())}else{self.to_string_value(&arg(0))?};
            // Empty-separator joins on enormous sparse arrays need not visit
            // holes. Restrict this shortcut to primitive values: object
            // conversion could mutate later indices or their prototype.
            if m=="join"&&len>ARRAY_ELEM_CAP&&matches!(&sep,Value::String(s) if s.is_empty()){
                if let Some(indices)=self.sparse_data_indices(&o,len)?{
                    let mut values=Vec::with_capacity(indices.len());
                    let mut safe=true;
                    for i in indices{
                        let v=self.array_get_index(&o,i)?;
                        if self.property_is_object(&v){safe=false;break;}
                        values.push(v);
                    }
                    if safe{
                        let mut result=JoinBuffer::default();
                        for v in values{
                            if !matches!(v,Value::Null|Value::Undefined){result.push(&self.to_string_value(&v)?);}
                        }
                        return Ok(result.finish());
                    }
                }
            }
            Self::array_limit(len)?;
            // V8 and SpiderMonkey suppress recursive array stringification.
            // Guard only active receivers, not repeated siblings, and do not
            // suppress a user-defined toString that never re-enters join.
            if self.array_join_active.iter().any(|active|self.value_eq(active.clone(),o.clone())){
                return Ok(Value::String(String::new().into()));
            }
            self.array_join_active.push(o.clone());
            let joined=(||{
                let mut result=JoinBuffer::default();
                for i in 0..len{
                    if i!=0{result.push(&sep);}
                    let v=self.array_get_index(&o,i)?;
                    if matches!(v,Value::Null|Value::Undefined){continue;}
                    let value=if m=="toLocaleString"{
                        let f=self.get_prop(v.clone(),Value::String("toLocaleString".into()))?;
                        self.call_scoped(f,vec![arg(0),arg(1)],Some(v))?
                    }else{v};
                    let text=self.to_string_value(&value)?;
                    result.push(&text);
                }
                Ok(result.finish())
            })();
            self.array_join_active.pop();
            return joined;
        }
        // Logical length can be 2^53-1 on generic receivers. Bound work,
        // not the input length, so small slices and early abrupt completions
        // at large indices remain observable without allocating a dense array.
        match m{
            "slice"=>{
                let start=self.array_relative(args.first(),len,0)?;
                let end=self.array_relative(args.get(1),len,len)?.max(start);
                let out=self.array_species_create(&o,end-start)?;
                for i in start..end{Self::array_limit(i-start)?;if self.array_has_index(&o,i)?{let v=self.array_get_index(&o,i)?;self.array_create_data(&out,i-start,v)?;}}
                self.array_set_length(&out,end-start)?;Ok(out)
            }
            "fill"=>{
                let start=self.array_relative(args.get(1),len,0)?;
                let end=self.array_relative(args.get(2),len,len)?;
                for i in start..end{Self::array_limit(i-start)?;self.array_set_index(&o,i,arg(0))?;}Ok(o)
            }
            "copyWithin"=>{
                let to=self.array_relative(args.first(),len,0)?;
                let from=self.array_relative(args.get(1),len,0)?;
                let end=self.array_relative(args.get(2),len,len)?;
                let count=end.saturating_sub(from).min(len-to);
                for j in 0..count{Self::array_limit(j)?;let i=if from<to&&to<from+count{count-1-j}else{j};self.array_copy_index(&o,from+i,to+i)?;}Ok(o)
            }
            "reverse"=>{
                let sparse=if len>ARRAY_ELEM_CAP{self.sparse_data_indices(&o,len)?}else{None};
                let reverse_pair=|this:&mut Self,low:usize|->Result<(),String>{
                    let high=len-1-low;
                    let l=if this.array_has_index(&o,low)?{Some(this.array_get_index(&o,low)?)}else{None};
                    let h=if this.array_has_index(&o,high)?{Some(this.array_get_index(&o,high)?)}else{None};
                    match(l,h){
                        (Some(l),Some(h))=>{this.array_set_index(&o,low,h)?;this.array_set_index(&o,high,l)?;},
                        (None,Some(h))=>{this.array_set_index(&o,low,h)?;this.array_delete_index(&o,high)?;},
                        (Some(l),None)=>{this.array_delete_index(&o,low)?;this.array_set_index(&o,high,l)?;},
                        _=>{}
                    }
                    Ok(())
                };
                if let Some(indices)=sparse{
                    let mut lows=indices.into_iter().map(|i|i.min(len-1-i)).filter(|i|*i<len/2).collect::<Vec<_>>();
                    lows.sort_unstable();lows.dedup();
                    for low in lows{reverse_pair(self,low)?;}
                }else{
                    for low in 0..len/2{Self::array_limit(low)?;reverse_pair(self,low)?;}
                }Ok(o)
            }
            "shift"=>{
                if len==0{self.array_set_length(&o,0)?;return Ok(Value::Undefined);}
                let first=self.array_get_index(&o,0)?;
                let sparse=if len>ARRAY_ELEM_CAP{self.sparse_data_indices(&o,len)?}else{None};
                if let Some(indices)=sparse{
                    // A pair matters when either the source or destination
                    // exists. Process in ascending order, exactly as shift.
                    let mut work=Vec::with_capacity(indices.len().saturating_mul(2));
                    for i in indices{if i>0{work.push(i);}if i+1<len{work.push(i+1);}}
                    work.sort_unstable();work.dedup();
                    for i in work{self.array_copy_index(&o,i,i-1)?;}
                }else{for i in 1..len{Self::array_limit(i-1)?;self.array_copy_index(&o,i,i-1)?;}}
                self.array_delete_index(&o,len-1)?;self.array_set_length(&o,len-1)?;Ok(first)
            }
            "unshift"=>{
                let n=args.len();let total=len.checked_add(n).filter(|x|*x<=9007199254740991usize).ok_or("TypeError: array length overflow")?;
                if n!=0{for (j,i) in(0..len).rev().enumerate(){Self::array_limit(j)?;self.array_copy_index(&o,i,i+n)?;}for(i,v)in args.into_iter().enumerate(){self.array_set_index(&o,i,v)?;}}
                self.array_set_length(&o,total)?;Ok(Value::Number(total as f64))
            }
            "splice"|"toSpliced"=>{
                let start=self.array_relative(args.first(),len,0)?;
                let count=if args.len()>1{self.ta_to_number(&arg(1))?}else{0.0};
                let delete=crate::runtime::collections::splice_delete_count(len,start,args.len(),count);
                let ins=args.len().saturating_sub(2);let total=(len-delete).checked_add(ins).filter(|n|*n<=9007199254740991usize).ok_or("TypeError: array length overflow")?;
                if m=="toSpliced"{
                    Self::array_limit(total)?;
                    let mut out=Vec::with_capacity(total);
                    for i in 0..start{out.push(self.array_get_index(&o,i)?);}
                    out.extend(args.into_iter().skip(2));
                    for i in start+delete..len{out.push(self.array_get_index(&o,i)?);}
                    return Ok(self.make_array(out));
                }
                let removed=self.array_species_create(&o,delete)?;
                for i in 0..delete{Self::array_limit(i)?;if self.array_has_index(&o,start+i)?{let v=self.array_get_index(&o,start+i)?;self.array_create_data(&removed,i,v)?;}}
                self.array_set_length(&removed,delete)?;
                if ins!=delete{
                    let moves=len.saturating_sub(start+delete);
                    for cursor in 0..moves{
                        Self::array_limit(cursor)?;
                        let (from,to)=crate::runtime::collections::splice_move_pair(len,start,delete,ins,cursor)
                            .ok_or("InternalError: invalid splice index plan")?;
                        self.array_copy_index(&o,from,to)?;
                    }
                }
                if ins<delete{
                    for (j,i) in(total..len).rev().enumerate(){Self::array_limit(j)?;self.array_delete_index(&o,i)?;}
                }
                for(i,v)in args.into_iter().skip(2).enumerate(){self.array_set_index(&o,start+i,v)?;}
                self.array_set_length(&o,total)?;Ok(removed)
            }
            "toReversed"|"with"=>{
                let idx=if m=="with"{
                    let n=self.ta_to_number(&arg(0))?;let n=if n.is_nan(){0.0}else{n.trunc()};let n=if n<0.0{len as f64+n}else{n};
                    if n<0.0||n>=len as f64{return Err("RangeError: array index out of range".into());}Some(n as usize)
                }else{None};
                Self::array_limit(len)?;
                let mut out=Vec::with_capacity(len);
                for i in 0..len{out.push(if idx==Some(i){arg(1)}else{self.array_get_index(&o,if m=="toReversed"{len-1-i}else{i})?});}Ok(self.make_array(out))
            }
            "sort"|"toSorted"=>{
                let cb=arg(0);if !matches!(cb,Value::Undefined)&&!self.is_callable(&cb){return Err("TypeError: comparator is not callable".into());}
                let mut values=Vec::new();
                let sparse=if m=="sort"&&len>ARRAY_ELEM_CAP{self.sparse_data_indices(&o,len)?}else{None};
                let sparse_used=sparse.is_some();
                if let Some(indices)=sparse{
                    for i in indices{values.push(self.array_get_index(&o,i)?);}
                }else{
                    Self::array_limit(len)?;
                    for i in 0..len{if m=="toSorted"||self.array_has_index(&o,i)?{values.push(self.array_get_index(&o,i)?);}}
                }
                self.array_merge_sort(&mut values,&cb)?;
                if m=="toSorted"{return Ok(self.make_array(values));}
                let n=values.len();for(i,v)in values.into_iter().enumerate(){self.array_set_index(&o,i,v)?;}
                if sparse_used{
                    // Comparisons and writes can mutate the receiver. Take a
                    // NEW own-key snapshot after all writes. Ordinary own
                    // deletes do not call user code; absent deletes are inert.
                    let Value::Object(r)=&o else{unreachable!()};
                    for i in self.sparse_own_indices(*r,len).into_iter().filter(|i|*i>=n){self.array_delete_index(&o,i)?;}
                }else{for i in n..len{self.array_delete_index(&o,i)?;}}
                Ok(o)
            }
            "flat"=>{
                let depth=if matches!(arg(0),Value::Undefined){1.0}else{self.ta_to_number(&arg(0))?.trunc().max(0.0)};
                let out=self.array_species_create(&o,0)?;let mut pos=0;
                self.array_flatten_into(&out,&o,len,depth,&mut pos,0)?;Ok(out)
            }
            "concat"=>{
                let (out,fresh)=self.array_species_create_kind(&o,0)?;let mut n=0usize;
                for item in std::iter::once(o).chain(args){
                    let spread=if matches!(item,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
                        let s=self.get_prop(item.clone(),Value::Symbol(well_known_symbol("isConcatSpreadable").unwrap_or(0)))?;
                        if matches!(s,Value::Undefined){self.array_is_array(&item)?}else{self.to_bool(s)}
                    }else{false};
                    if spread{
                        let count=self.array_length_of(&item)?;
                        n.checked_add(count).filter(|x|*x<=9007199254740991usize).ok_or("TypeError: array length overflow")?;
                        // A fresh ordinary result cannot alias a source or run
                        // user code during CreateDataProperty. Skip absent indices
                        // only on the guarded ordinary, data-only source chain.
                        let sparse=if fresh&&count>ARRAY_ELEM_CAP{self.sparse_data_indices(&item,count)?}else{None};
                        if let Some(indices)=sparse{
                            for i in indices{let v=self.array_get_index(&item,i)?;self.array_create_data(&out,n+i,v)?;}
                        }else{
                            for i in 0..count{Self::array_limit(i)?;if self.array_has_index(&item,i)?{let v=self.array_get_index(&item,i)?;self.array_create_data(&out,n+i,v)?;}}
                        }
                        n+=count;
                    }else{self.array_create_data(&out,n,item)?;n+=1;}
                }self.array_set_length(&out,n)?;Ok(out)
            }
            _=>Err(format!("TypeError: unsupported Array method {m}"))
        }
    }
    pub(super) fn make_live_array_iterator(&mut self,source:Value,kind:&str)->Value{
        let shape=self.heap.create_shape("LiveArrayIterator".into(),vec!["«source»".into(),"«pos»".into(),"«kind»".into()],vec![],0,crate::ir::types::ElemKind::PackedObject);
        let r=self.heap.allocate(shape,3);
        self.heap.get_mut(r).fields=vec![source,Value::Number(0.0),Value::String(kind.into())];
        let p=self.iterator_kind_proto("LiveArrayIterator");crate::vm::helpers::set_proto_link(self.heap.get_mut(r),Some(p));
        Value::Object(r)
    }
    /// The unboxed result of the actual intrinsic next operation. A caller
    /// that immediately consumes IteratorValue need not allocate a guest
    /// {value,done} record; a direct JS next() still returns that record.
    pub(super) fn live_array_iterator_value(&mut self,r:ObjectRef)->Result<Option<Value>,String>{
        let (source,i,kind)={
            let f=&self.heap.get(r).fields;
            let pos=match f[1]{Value::Number(n)=>n as usize,_=>0};
            let kind=match &f[2]{Value::String(s) if s=="keys"=>1,Value::String(s) if s=="entries"=>2,_=>0};
            (f[0].clone(),pos,kind)
        };
        if matches!(source,Value::Undefined){return Ok(None);}
        // Ordinary array length is an own, non-accessor property. Reading a
        // present dense element cannot invoke prototype or accessor code.
        let dense=if let Value::Object(o)=&source{
            self.heap.get_shape(self.heap.get(*o).shape_id).is_some_and(|s|s.name=="Array"&&s.flags&0x10!=0)
            && !self.array_named.contains_key(&o.0)
            && !self.arguments_maps.contains_key(&o.0)
            && self.module_namespaces.is_empty()
        }else{false};
        let len=if let Value::Object(o)=&source{
            if dense {self.array_logical_length(*o)}
            else if self.shape_name(*o).as_deref().is_some_and(is_typed_array_name){
                if self.view_is_oob(*o){return Err("TypeError: out-of-bounds TypedArray".into());}
                self.ta_length(*o)
            }else{self.array_length_of(&source)?}
        }else{self.array_length_of(&source)?};
        if i>=len{self.heap.get_mut(r).fields[0]=Value::Undefined;return Ok(None);}
        self.heap.get_mut(r).fields[1]=Value::Number((i+1)as f64);
        if kind==1{return Ok(Some(Value::Number(i as f64)));}
        let own=if dense{
            let o=source.as_object().unwrap();
            if !self.array_holes.get(&o.0).is_some_and(|h|h.contains(&i)){
                self.heap.get(o).fields.get(i).cloned()
            }else{None}
        }else{None};
        let v=match own{Some(v)=>v,None=>self.array_get_index(&source,i)?};
        Ok(Some(if kind==2{self.make_array(vec![Value::Number(i as f64),v])}else{v}))
    }
    pub(super) fn live_array_iterator_next(&mut self,r:ObjectRef)->Result<Value,String>{
        match self.live_array_iterator_value(r)?{
            Some(v)=>Ok(self.make_iter_result(v,false)),
            None=>Ok(self.make_iter_result(Value::Undefined,true))
        }
    }

}
