//! Ordered property descriptor conversion and ordinary [[DefineOwnProperty]].
//! Descriptor reads are separated from application, so getters run exactly
//! once, and Object.defineProperties validates all descriptors before writes.
use super::{Interpreter, Value, ObjectRef, BinOp, canonical_index, ARRAY_ELEM_CAP, symbol_key};

pub(super) use crate::runtime::object::PropertyDesc;

/// Preserve property creation order when replacing data/accessor slots.
/// Dense array element writes do not call this helper.
fn store_ordered_named(
    map: &mut indexmap::IndexMap<String,Value>, key: &str, desc: PropertyDesc,
) {
    let get=format!("«get»{key}");
    let set=format!("«set»{key}");
    let pos=[key,get.as_str(),set.as_str()].iter()
        .filter_map(|k|map.get_index_of(*k)).min();
    map.shift_remove(key);map.shift_remove(&get);map.shift_remove(&set);
    let pos=pos.unwrap_or(map.len());
    if desc.accessor(){
        map.shift_insert(pos,get,desc.get.unwrap_or(Value::Undefined));
        map.shift_insert(pos+1,set,desc.set.unwrap_or(Value::Undefined));
    } else {
        map.shift_insert(pos,key.into(),desc.value.unwrap_or(Value::Undefined));
    }
}
impl Interpreter {
    pub(super) fn property_is_object(&self,v:&Value)->bool{
        matches!(v,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})&&self.bigint_digits(v).is_none()
    }
    pub(super) fn property_descriptor_from(&mut self,v:&Value)->Result<PropertyDesc,String>{
        if !self.property_is_object(v){return Err("TypeError: property descriptor must be an object".into());}
        let mut d=PropertyDesc::default();
        for k in ["enumerable","configurable","value","writable","get","set"]{
            if !matches!(self.binop(BinOp::In,Value::String(k.into()),v.clone())?,Value::Bool(true)){continue;}
            let raw=self.get_prop(v.clone(),Value::String(k.into()))?;
            match k{
                "enumerable"=>d.enumerable=Some(self.to_bool(raw)),
                "configurable"=>d.configurable=Some(self.to_bool(raw)),
                "value"=>d.value=Some(raw),
                "writable"=>d.writable=Some(self.to_bool(raw)),
                "get"|"set"=>{
                    if !matches!(raw,Value::Undefined)&&!self.is_callable(&raw){return Err(format!("TypeError: descriptor {k} is not callable"));}
                    if k=="get"{d.get=Some(raw);}else{d.set=Some(raw);}
                }
                _=>unreachable!()
            }
        }
        if d.accessor()&&d.data(){return Err("TypeError: invalid property descriptor".into());}
        Ok(d)
    }
    pub(super) fn property_descriptor_value(&mut self,d:&PropertyDesc)->Value{
        let mut fields=Vec::new();
        if let Some(v)=&d.value{fields.push(("value",v.clone()));}
        if let Some(v)=d.writable{fields.push(("writable",Value::Bool(v)));}
        if let Some(v)=&d.get{fields.push(("get",v.clone()));}
        if let Some(v)=&d.set{fields.push(("set",v.clone()));}
        if let Some(v)=d.enumerable{fields.push(("enumerable",Value::Bool(v)));}
        if let Some(v)=d.configurable{fields.push(("configurable",Value::Bool(v)));}
        self.make_descriptor(fields)
    }
    /// Read native ordinary descriptors without allocating observable JS
    /// objects. The old path allocated a temporary descriptor on every
    /// [[Set]]/[[Get]], and the reference arena retains all such objects.
    /// Exotic objects, virtual intrinsic properties and proxies retain their
    /// existing dispatch, including user-observable descriptor traps.
    fn ordinary_descriptor(&self,o:ObjectRef,k:&str)->Option<Option<PropertyDesc>>{
        if o==self.global_obj||self.is_proxy_obj(&o){return None;}
        let obj=self.heap.get(o);
        let shape=self.heap.get_shape(obj.shape_id)?;
        if !matches!(shape.name.as_str(),"Object"|"Array"|"ArrayPrototype"|"IteratorResult"|"Arguments"){return None;}
        let is_array=shape.flags&0x10!=0;
        let (w,e,c)=self.own_attrs(&Value::Object(o),k);
        let mut d=PropertyDesc{enumerable:Some(e),configurable:Some(c),..Default::default()};
        if is_array&&k=="length"{
            d.value=Some(Value::Number(self.array_logical_length(o) as f64));d.writable=Some(w);
            return Some(Some(d));
        }
        let get=format!("«get»{k}");let set=format!("«set»{k}");
        if is_array{
            if let Some(m)=self.array_named.get(&o.0){
                if m.contains_key(&get)||m.contains_key(&set){
                    d.get=Some(m.get(&get).cloned().unwrap_or(Value::Undefined));
                    d.set=Some(m.get(&set).cloned().unwrap_or(Value::Undefined));
                    return Some(Some(d));
                }
            }
            if let Some(i)=canonical_index(k){
                if i<obj.fields.len()&&!self.array_holes.get(&o.0).is_some_and(|h|h.contains(&i)){
                    d.value=Some(obj.fields[i].clone());d.writable=Some(w);return Some(Some(d));
                }
            }
            if let Some(v)=self.array_named.get(&o.0).and_then(|m|m.get(k)){
                d.value=Some(v.clone());d.writable=Some(w);return Some(Some(d));
            }
        }
        let slot=|name:&str|shape.field_names.iter().position(|n|n==name).and_then(|i|obj.fields.get(i)).cloned();
        if let Some(v)=slot(k){d.value=Some(self.argument_mapped_value(o,k).unwrap_or(v));d.writable=Some(w);return Some(Some(d));}
        let g=slot(&get);let t=slot(&set);
        if g.is_some()||t.is_some(){d.get=Some(g.unwrap_or(Value::Undefined));d.set=Some(t.unwrap_or(Value::Undefined));return Some(Some(d));}
        Some(None)
    }
    pub(super) fn global_property_desc(&self,key:&str)->Option<PropertyDesc>{
        let target=Value::Object(self.global_obj);
        if !self.has_own_prop(&target,key){return None;}
        let (w,e,c)=self.own_attrs(&target,key);
        let mut d=PropertyDesc{enumerable:Some(e),configurable:Some(c),..Default::default()};
        if let Some((g,s))=self.global_accessors.get(key){
            d.get=Some(g.clone());d.set=Some(s.clone());
        }else{
            d.value=self.envs[0].vars.get(key).cloned();d.writable=Some(w);
        }
        Some(d)
    }

    pub(super) fn set_global_property(&mut self,key:&str,v:Value)->Result<bool,String>{
        let target=Value::Object(self.global_obj);
        if let Some((_,set))=self.global_accessors.get(key).cloned(){
            if !self.is_callable(&set){return Ok(false);}
            self.call_scoped(set,vec![v],Some(target))?;
            return Ok(true);
        }
        if self.has_own_prop(&target,key){
            if !self.own_attrs(&target,key).0{return Ok(false);}
            if let Some(slot)=self.envs[0].vars.get_mut(key){*slot=v;return Ok(true);}
        }
        self.property_set_receiver(target.clone(),Value::String(key.into()),v,target)
    }

    pub(super) fn property_current(&mut self,o:&Value,key:&Value)->Result<Option<PropertyDesc>,String>{
        if matches!(o,Value::Object(r) if *r==self.global_obj){
            let key=self.key_to_string(key.clone())?;
            return Ok(self.global_property_desc(&key));
        }
        if let Value::Object(r)=o{
            if matches!(key,Value::String(_)|Value::Symbol(_)|Value::Number(_)|Value::Int(_)|Value::Float(_)){
                let k=self.key_to_string(key.clone())?;
                if let Some(d)=self.ordinary_descriptor(*r,&k){return Ok(d);}
            }
        }
        let d=self.get_own_descriptor(o,key.clone())?;
        if matches!(d,Value::Undefined){return Ok(None);}
        // Internal descriptor records contain own data fields only. Do not
        // re-run ToPropertyDescriptor with user-modified Object.prototype.
        let mut r=PropertyDesc::default();
        for k in ["enumerable","configurable","value","writable","get","set"]{
            if !self.has_own_prop(&d,k){continue;}
            let v=self.get_prop(d.clone(),Value::String(k.into()))?;
            match k{"enumerable"=>r.enumerable=Some(self.to_bool(v)),"configurable"=>r.configurable=Some(self.to_bool(v)),"value"=>r.value=Some(v),"writable"=>r.writable=Some(self.to_bool(v)),"get"=>r.get=Some(v),"set"=>r.set=Some(v),_=>unreachable!()}
        }
        Ok(Some(r))
    }
    pub(super) fn property_compatible(&self,extensible:bool,d:&PropertyDesc,old:Option<&PropertyDesc>)->bool{
        crate::runtime::object::property_compatible(extensible,d,old,|a,b|self.same_value(a,b))
    }
    fn property_merge(&self,d:&PropertyDesc,old:Option<PropertyDesc>)->PropertyDesc{
        crate::runtime::object::property_merge(d,old)
    }
    pub(super) fn object_literal_data(&mut self,o:ObjectRef,k:&str,v:Value)->Result<(),String>{
        self.property_remove_slots(o,&[format!("«get»{k}"),format!("«set»{k}")]);
        self.property_store_slot(o,k,v);self.property_attrs.remove(&(o.0,k.into()));Ok(())
    }
    pub(super) fn object_literal_accessor(&mut self,o:ObjectRef,k:&str,v:Value,get:bool)->Result<(),String>{
        self.property_remove_slots(o,&[k.into()]);
        self.property_store_slot(o,&format!("«{}»{k}",if get{"get"}else{"set"}),v);
        self.property_attrs.insert((o.0,k.into()),(false,true,true));Ok(())
    }
    fn property_store_slot(&mut self,o:ObjectRef,key:&str,v:Value){
        let sid=self.heap.get(o).shape_id;
        if let Some(i)=self.heap.get_shape(sid).and_then(|s|s.field_names.iter().position(|n|n==key)){
            self.heap.get_mut(o).fields[i]=v;
        }else{
            let sid=self.heap.extend_shape(sid,key);
            let obj=self.heap.get_mut(o);obj.shape_id=sid;obj.fields.push(v);
        }
    }
    // A descriptor conversion does not delete and re-create the property.
    // Reuse the earliest physical slot to retain ECMAScript key order.
    fn property_replace_slots(&mut self,o:ObjectRef,k:&str,slots:Vec<(String,Value)>){
        let sid=self.heap.get(o).shape_id;
        let get=format!("«get»{k}");let set=format!("«set»{k}");
        let Some(mut shape)=self.heap.get_shape(sid).cloned()else{return;};
        let indices:Vec<usize>=shape.field_names.iter().enumerate().filter_map(|(i,n)|
            (n==k||n==&get||n==&set).then_some(i)).collect();
        let mut rest=slots.into_iter();
        let mut changed=false;
        for i in indices{
            if let Some((name,v))=rest.next(){
                changed|=shape.field_names[i]!=name;shape.field_names[i]=name;
                self.heap.get_mut(o).fields[i]=v;
            }else{
                changed=true;shape.field_names[i]=format!("«del»{}",shape.field_names[i]);
                self.heap.get_mut(o).fields[i]=Value::Undefined;
            }
        }
        if changed{
            let sid=self.heap.create_shape(shape.name,shape.field_names,shape.field_types,shape.flags,shape.elem_kind);
            self.heap.get_mut(o).shape_id=sid;
        }
        for (name,v) in rest{self.property_store_slot(o,&name,v);}
    }
    fn property_remove_slots(&mut self,o:ObjectRef,keys:&[String]){
        let sid=self.heap.get(o).shape_id;
        let Some(mut shape)=self.heap.get_shape(sid).cloned()else{return;};
        let mut changed=false;
        for k in &mut shape.field_names{
            if keys.contains(k){*k=format!("«del»{k}");changed=true;}
        }
        if changed{
            let sid=self.heap.create_shape(shape.name,shape.field_names,shape.field_types,shape.flags,shape.elem_kind);
            self.heap.get_mut(o).shape_id=sid;
        }
    }
    pub(super) fn property_array_length(&mut self,o:ObjectRef,d:&PropertyDesc)->Result<bool,String>{
        let obj=Value::Object(o);let mut next=d.clone();
        let mut requested=None;
        if let Some(v)=&d.value{
            let first=self.ta_to_number(v)?;
            let uint=if !first.is_finite()||first==0.0{0}else{first.trunc().rem_euclid(4294967296.0) as u32};
            let second=self.ta_to_number(v)?;
            if second!=uint as f64{return Err("RangeError: invalid array length".into());}
            requested=Some(uint as usize);next.value=Some(Value::Number(second));
        }
        let old_len=self.array_logical_length(o);
        let old=self.property_current(&obj,&Value::String("length".into()))?;
        let requested=requested.unwrap_or(old_len);
        if !self.property_compatible(true,&next,old.as_ref()){return Ok(false);}
        let old_writable=self.own_attrs(&obj,"length").0;
        let writable=d.writable.unwrap_or(old_writable);
        if requested!=old_len&&!old_writable{return Ok(false);}
        let mut actual=requested;let mut ok=true;
        let dense_before=self.heap.get(o).fields.len();
        let clean_dense=requested>=old_len||(self.array_named.get(&o.0).is_none_or(|m|m.is_empty())
            && if dense_before==old_len && old_len-requested<=64 {
                // Only own indices being removed can prevent an ordinary
                // dense shrink. Probe those directly instead of scanning
                // unrelated descriptors accumulated across the entire heap.
                (requested..dense_before).all(|i|!self.property_attrs.contains_key(&(o.0,i.to_string())))
            }else{
                // Keep the established conservative path for large or
                // sparse arrays and preserve all custom descriptor behavior.
                self.property_attrs.keys().all(|(id,k)|*id!=o.0||canonical_index(k).is_none())
            });
        if requested<old_len&&!clean_dense{
            let mut indices:Vec<usize>=(requested..self.heap.get(o).fields.len()).collect();
            if let Some(named)=self.array_named.get(&o.0){
                indices.extend(named.keys().filter_map(|k|canonical_index(k.strip_prefix("«get»").or_else(||k.strip_prefix("«set»")).unwrap_or(k))).filter(|i|*i>=requested&&*i<old_len));
            }
            indices.sort_unstable();indices.dedup();
            for i in indices.into_iter().rev(){
                if !self.delete_own_prop(&obj,&Value::String(i.to_string().into()))?{actual=i+1;ok=false;break;}
            }
        }
        if let Some(h)=self.array_holes.get_mut(&o.0){h.retain(|i|*i<actual);}
        self.heap.get_mut(o).fields.truncate(actual);
        let dense=self.heap.get(o).fields.len();
        if actual>dense&&actual-dense<=16384&&!self.array_logical_lengths.contains_key(&o.0){
            self.array_holes.entry(o.0).or_default().extend(dense..actual);
            self.heap.get_mut(o).fields.resize(actual,Value::Undefined);
        }
        if actual==self.heap.get(o).fields.len(){self.array_logical_lengths.remove(&o.0);}
        else{self.array_logical_lengths.insert(o.0,actual);}
        self.property_attrs.insert((o.0,"length".into()),(writable,false,false));
        Ok(ok)
    }
    /// Return None only for the legacy native exotic/function storage paths.
    pub(super) fn property_apply(&mut self,target:&Value,key:&Value,d:&PropertyDesc)->Result<Option<bool>,String>{
        if matches!(target,Value::BuiltinMethod{method,..} if method=="FunctionProto"){
            let storage=self.function_proto_storage();
            return self.property_apply(&Value::Object(storage),key,d);
        }
        if let Value::BuiltinMethod{method,..}=target{
            let ks=self.key_to_string(key.clone())?;
            let old=self.property_current(target,key)?;
            if !self.property_compatible(!self.non_extensible_intrinsics.contains(method),d,old.as_ref()){return Ok(Some(false));}
            let result=self.property_merge(d,old);
            self.deleted_builtins.remove(&format!("{method}.{ks}"));
            self.intrinsic_descriptors.insert((method.clone(),ks),result);
            return Ok(Some(true));
        }
        if let Value::Closure{func,env}=target{
            let ks=self.key_to_string(key.clone())?;
            let old=self.property_current(target,key)?;
            if !self.property_compatible(!self.fn_non_extensible.contains(&(*func,*env)),d,old.as_ref()){return Ok(Some(false));}
            // Legacy activation-backed data descriptors are non-configurable
            // and non-writable. Compatible definitions are no-ops.
            if matches!(ks.as_str(),"caller"|"arguments")&&self.legacy_function_properties(*func){return Ok(Some(true));}
            let next=self.property_merge(d,old);
            self.fn_descriptors.insert((*func,*env,ks),Some(next));
            return Ok(Some(true));
        }
        let Value::Object(o)=target else{return Ok(None);};
        if self.module_namespaces.contains_key(&o.0){
            let old=self.property_current(target,key)?;
            let Some(old)=old else{return Ok(Some(false));};
            return Ok(Some(!d.accessor()&&self.property_compatible(false,d,Some(&old))&&
                d.writable!=Some(false)&&d.value.as_ref().is_none_or(|v|old.value.as_ref().is_some_and(|o|self.same_value(v,o)))));
        }
        if self.is_proxy_obj(o){return Ok(Some(self.proxy_define_descriptor(*o,key,d)?));}
        let array=self.ordinary_array(target);
        let name=self.shape_name(*o).unwrap_or_default();
        if super::is_typed_array_name(&name){
            let ks=self.key_to_string(key.clone())?;
            if let Some(i)=super::typed_numeric_index(&ks){
                if i>=self.ta_length(*o)||d.accessor(){return Ok(Some(false));}
                if self.view_is_immutable(*o){
                    if d.configurable==Some(true)||d.enumerable==Some(false)||d.writable==Some(true){return Ok(Some(false));}
                    if let Some(v)=&d.value{let old=self.ta_elem_get(*o,i)?;return Ok(Some(self.same_value(v,&old)));}
                    return Ok(Some(true));
                }
                if d.configurable==Some(false)||d.enumerable==Some(false)||d.writable==Some(false){return Ok(Some(false));}
                if let Some(v)=&d.value{self.ta_elem_set(*o,i,v)?;}return Ok(Some(true));
            }
            // Typed arrays use a dense cache for numeric elements; named
            // own properties must live in independent storage.
            let old=self.property_current(target,key)?;
            if !self.property_compatible(!self.non_extensible.contains(&o.0),d,old.as_ref()){return Ok(Some(false));}
            let next=self.property_merge(d,old);
            let m=self.array_named.entry(o.0).or_default();
            let attrs=(next.writable.unwrap_or(false),next.enumerable.unwrap_or(false),next.configurable.unwrap_or(false));
            store_ordered_named(m,&ks,next);
            self.property_attrs.insert((o.0,ks),attrs);
            return Ok(Some(true));
        }

        if *o==self.global_obj{
            let ks=self.key_to_string(key.clone())?;
            let old=self.global_property_desc(&ks);
            if !self.property_compatible(!self.non_extensible.contains(&o.0),d,old.as_ref()){return Ok(Some(false));}
            let new=old.is_none();
            let next=self.property_merge(d,old);
            if new{self.global_key_order.push(ks.clone());}
            if next.accessor(){
                self.global_accessors.insert(ks.clone(),(next.get.unwrap_or(Value::Undefined),next.set.unwrap_or(Value::Undefined)));
                self.envs[0].vars.insert(ks.clone(),Value::Undefined);
            }else{
                self.global_accessors.remove(&ks);
                self.envs[0].vars.insert(ks.clone(),next.value.unwrap_or(Value::Undefined));
            }
            self.property_attrs.insert((o.0,ks),(next.writable.unwrap_or(false),next.enumerable.unwrap_or(false),next.configurable.unwrap_or(false)));
            return Ok(Some(true));
        }
        if name=="StringObj"{
            let ks=self.key_to_string(key.clone())?;
            if ks=="length"||canonical_index(&ks).is_some_and(|i|self.heap.get(*o).fields.first().is_some_and(|v|matches!(v,Value::String(t) if i<t.encode_utf16().count()))){
                let old=self.property_current(target,key)?;return Ok(Some(self.property_compatible(false,d,old.as_ref())));
            }
        }
        if !(array||name.starts_with("Intl.")||super::is_error_ctor(&name)||name.strip_suffix("Prototype").is_some_and(super::is_error_ctor)||matches!(name.as_str(),"Object"|"ObjectPrototype"|"FunctionPrototype"|"IteratorResult"|"TypedArray"|"TypedArrayPrototype"|"ArrayBufferPrototype"|"SharedArrayBufferPrototype"|"DataViewPrototype"|"StringObj"|"NumberObj"|"BooleanObj"|"SymbolObj"| "BigIntObj"|"Class"|"ShadowRealm"|"ShadowRealmPrototype"|"Arguments"|"WeakRef"|"FinalizationRegistry"|"WeakRefPrototype"|"FinalizationRegistryPrototype"|"BooleanPrototype"|"SymbolPrototype"|"BigIntPrototype"|"PromisePrototype"|"AsyncIteratorPrototype"|"Promise"|"RegExp"|"MapPrototype"|"WeakMapPrototype"|"WeakSetPrototype"|"Map"|"WeakMap"|"WeakSet"|"SetPrototype"|"IteratorPrototype"|"RegExpStringIterator"|"RegExpStringIteratorPrototype"|"Set")||name.strip_suffix("Prototype").is_some_and(super::is_typed_array_name)){return Ok(None);}
        let ks=self.key_to_string(key.clone())?;
        if array&&ks=="length"{return self.property_array_length(*o,d).map(Some);}
        let old=self.property_current(target,key)?;
        if !self.property_compatible(!self.non_extensible.contains(&o.0),d,old.as_ref()){return Ok(Some(false));}
        let result=self.property_merge(d,old);
        let ordinary_default=!result.accessor()&&result.writable==Some(true)&&result.enumerable==Some(true)&&result.configurable==Some(true)
            && matches!(name.as_str(),"Array"|"Object"|"IteratorResult");
        let get=format!("«get»{ks}");let set=format!("«set»{ks}");
        if array{
            if let Some(i)=canonical_index(&ks){
                let logical=self.array_logical_length(*o);
                if i>=logical&&!self.own_attrs(target,"length").0{return Ok(Some(false));}
                let sparse=self.array_sparse_index(*o,i);
                let len=self.heap.get(*o).fields.len();
                if !sparse&&i>=len{
                    self.array_holes.entry(o.0).or_default().extend(len..i+1);
                    self.heap.get_mut(*o).fields.resize(i+1,Value::Undefined);
                }
                let named=self.array_named.entry(o.0).or_default();
                named.shift_remove(&get);named.shift_remove(&set);
                named.shift_remove(&ks);
                if result.accessor(){
                    named.insert(get,result.get.unwrap_or(Value::Undefined));
                    named.insert(set,result.set.unwrap_or(Value::Undefined));
                    if !sparse{self.array_holes.entry(o.0).or_default().insert(i);self.heap.get_mut(*o).fields[i]=Value::Undefined;}
                }else if sparse{named.insert(ks.clone(),result.value.unwrap_or(Value::Undefined));}
                else{
                    self.heap.get_mut(*o).fields[i]=result.value.unwrap_or(Value::Undefined);
                    if let Some(h)=self.array_holes.get_mut(&o.0){h.remove(&i);}
                }
                if sparse||self.array_logical_lengths.contains_key(&o.0){self.array_logical_lengths.insert(o.0,logical.max(i+1));}
            }else{
                let named=self.array_named.entry(o.0).or_default();
                store_ordered_named(named,&ks,result.clone());
            }
        }else if result.accessor(){
            self.property_replace_slots(*o,&ks,vec![(get,result.get.unwrap_or(Value::Undefined)),(set,result.set.unwrap_or(Value::Undefined))]);
        }else{
            self.property_replace_slots(*o,&ks,vec![(ks.clone(),result.value.unwrap_or(Value::Undefined))]);
        }
        if name=="Arguments"{self.argument_update_mapping(*o,&ks,d);}
        if ordinary_default{self.property_attrs.remove(&(o.0,ks));}
        else{self.property_attrs.insert((o.0,ks),(result.writable.unwrap_or(false),result.enumerable.unwrap_or(false),result.configurable.unwrap_or(false)));}
        Ok(Some(true))
    }
    pub(super) fn property_define_normalized(&mut self,target:&Value,key:&Value,d:&PropertyDesc)->Result<bool,String>{
        if let Some(ok)=self.property_apply(target,key,d)?{return Ok(ok);}
        let desc=self.property_descriptor_value(d);
        match self.define_property_value(target,key,&desc){
            Ok(_)=>Ok(true),
            Err(e) if e=="TypeError: invalid TypedArray property descriptor"||e=="TypeError: Cannot redefine property"||e=="TypeError: Cannot define property on a non-extensible object"=>Ok(false),
            Err(e)=>Err(e)
        }
    }
    /// Ordinary own-property-key order: integer indices, strings, symbols.
    pub(super) fn property_own_keys(&mut self,target:&Value)->Result<Vec<Value>,String>{
        if matches!(target,Value::BuiltinMethod{method,..} if method=="FunctionProto"){
            let storage=self.function_proto_storage();
            return self.property_own_keys(&Value::Object(storage));
        }
        if !self.property_is_object(target){return Err("TypeError: target must be an object".into());}
        let mut keys=Vec::<String>::new();
        match target{
            Value::Object(o)=>{
                if self.is_proxy_obj(o){return self.proxy_own_keys(*o);}
                self.module_namespace_trigger(*o,None)?;
                if let Some(bindings)=self.module_namespaces.get(&o.0){
                    let mut names:Vec<_>=bindings.keys().cloned().collect();
                    names.sort_by(|a,b|a.encode_utf16().cmp(b.encode_utf16()));
                    let mut out:Vec<_>=names.into_iter().map(|s| Value::String(s.into())).collect();
                    out.push(Value::Symbol(super::well_known_symbol("toStringTag").unwrap()));return Ok(out);
                }
                if *o==self.global_obj{
                    keys.extend(self.global_key_order.iter().filter(|k|self.has_own_prop(target,k)).cloned());
                }else{keys=self.own_keys_of(*o);}
                if self.ordinary_array(target)&&!keys.iter().any(|k|k=="length"){keys.push("length".into());}
                if self.shape_name(*o).as_deref()==Some("StringObj"){
                    if let Some(Value::String(s))=self.heap.get(*o).fields.first(){
                        keys.extend((0..s.encode_utf16().count()).map(|i|i.to_string()));keys.push("length".into());
                    }
                }
                if let Some(shape)=self.heap.get_shape(self.heap.get(*o).shape_id){
                    for field in &shape.field_names{
                        if let Some(k)=field.strip_prefix("«get»").or_else(||field.strip_prefix("«set»")){
                            if !keys.iter().any(|s|s==k){keys.push(k.into());}
                        }
                    }
                }
                if let Some(m)=self.array_named.get(&o.0){
                    for field in m.keys(){
                        if let Some(k)=field.strip_prefix("«get»").or_else(||field.strip_prefix("«set»")){
                            if !keys.iter().any(|s|s==k){keys.push(k.into());}
                        }
                    }
                }
            }
            Value::Closure{func,env}=>{
                keys.extend(["length".into(),"name".into()]);
                if self.legacy_function_properties(*func){keys.extend(["arguments".into(),"caller".into()]);}
                if self.has_own_prop(target,"prototype"){keys.push("prototype".into());}
                if let Some(p)=self.fn_props.get(&(*func,*env)){keys.extend(p.keys().filter(|k|!k.starts_with('«')).cloned());}
                keys.retain(|k|self.has_own_prop(target,k));
                keys.extend(self.fn_descriptors.iter().filter(|((f,e,_),d)|f==func&&e==env&&d.is_some()).map(|((_,_,k),_)|k.clone()));
            }
            Value::BuiltinMethod{method,receiver}=>{
                keys=if matches!(receiver.as_ref(),Value::Null){super::builtin_own_keys(method).into_iter().map(str::to_owned).collect()}else{vec!["length".into(),"name".into()]};
                keys.extend(self.builtin_ctor_symbols(method).into_iter().filter_map(|v|if let Value::Symbol(id)=v{Some(symbol_key(id))}else{None}));
                if let Some(p)=self.bm_props.get(method){keys.extend(p.keys().filter(|k|!k.starts_with('«')).cloned());}
                keys.retain(|k|!self.builtin_deleted(method, k));
                keys.extend(self.intrinsic_descriptors.keys().filter(|(m,_)|m==method).map(|(_,k)|k.clone()));
            }
            _=>{}
        }
        let mut unique=std::collections::HashSet::new();keys.retain(|k|unique.insert(k.clone()));
        keys.sort_by(|a,b|match(canonical_index(a),canonical_index(b)){
            (Some(a),Some(b))=>a.cmp(&b),(Some(_),None)=>std::cmp::Ordering::Less,(None,Some(_))=>std::cmp::Ordering::Greater,
            _=>a.starts_with("@@sym:").cmp(&b.starts_with("@@sym:")),
        });
        Ok(keys.into_iter().map(|k|if let Some(id)=k.strip_prefix("@@sym:").and_then(|s|s.parse().ok()){Value::Symbol(id)}else{Value::String(k.into())}).collect())
    }
    pub(super) fn property_enumerate(&mut self,target:Value,mode:&str)->Result<Value,String>{
        let target=self.array_to_object(target)?;
        let keys=self.property_own_keys(&target)?;
        let mut out=Vec::new();
        for key in keys{
            let symbol=matches!(key,Value::Symbol(_));
            if mode=="getOwnPropertySymbols"{if symbol{out.push(key);}continue;}
            if symbol{continue;}
            if mode=="getOwnPropertyNames"{out.push(key);continue;}
            let Some(d)=self.property_current(&target,&key)?else{continue;};
            if d.enumerable!=Some(true){continue;}
            if mode=="keys"{out.push(key);}else{
                let v=self.get_prop(target.clone(),key.clone())?;
                out.push(if mode=="entries"{self.make_array(vec![key,v])}else{v});
            }
        }
        Ok(self.make_array(out))
    }
    pub(super) fn property_define_many(&mut self,target:Value,props:Value)->Result<Value,String>{
        if !self.property_is_object(&target){return Err("TypeError: target must be an object".into());}
        let props=self.array_to_object(props)?;
        let keys=self.property_own_keys(&props)?;
        let mut descs=Vec::new();
        for k in keys{
            if self.property_current(&props,&k)?.is_some_and(|d|d.enumerable==Some(true)){
                let raw=self.get_prop(props.clone(),k.clone())?;
                descs.push((k,self.property_descriptor_from(&raw)?));
            }
        }
        for(k,d)in descs{if !self.property_define_normalized(&target,&k,&d)?{return Err("TypeError: property definition rejected".into());}}
        Ok(target)
    }
}
impl Interpreter {
    pub(super) fn property_is_extensible(&mut self,target:&Value)->Result<bool,String>{
        if matches!(target,Value::BuiltinMethod{method,..} if method=="FunctionProto"){
            let storage=self.function_proto_storage();
            return Ok(!self.non_extensible.contains(&storage.0));
        }
        if !self.property_is_object(target){return Err("TypeError: target must be object".into());}
        if let Value::Object(o)=target{
            if self.is_proxy_obj(o){return self.proxy_extensible(*o);}
            return Ok(!self.non_extensible.contains(&o.0));
        }
        if let Value::BuiltinMethod{method,..}=target{return Ok(!self.non_extensible_intrinsics.contains(method));}
        if let Value::Closure{func,env}=target{return Ok(!self.fn_non_extensible.contains(&(*func,*env)));}
        Ok(true)
    }
    pub(super) fn property_prevent_extensions(&mut self,target:&Value)->Result<bool,String>{
        if matches!(target,Value::BuiltinMethod{method,..} if method=="FunctionProto"){
            let storage=self.function_proto_storage();
            self.non_extensible.insert(storage.0);
            return Ok(true);
        }
        if !self.property_is_object(target){return Err("TypeError: target must be object".into());}
        if let Value::Object(o)=target{
            if self.is_proxy_obj(o){return self.proxy_prevent_extensions(*o);}
            self.non_extensible.insert(o.0);
        }else if let Value::BuiltinMethod{method,..}=target{self.non_extensible_intrinsics.insert(method.clone());}else if let Value::Closure{func,env}=target{self.fn_non_extensible.insert((*func,*env));}
        Ok(true)
    }
    pub(super) fn property_get_prototype(&mut self,target:&Value)->Result<Value,String>{
        if !self.property_is_object(target){return Err("TypeError: target must be object".into());}
        match target {
            Value::Object(o)=>{
                if self.is_proxy_obj(o){return self.proxy_get_prototype(*o);}
                // A prototype recorded as an override (a function used as a
                // prototype) is the object's real [[Prototype]].
                if let Some(p)=self.proto_overrides.get(&o.0){return Ok(p.clone());}
                if let Some(p)=self.class_parents.get(&o.0){return Ok(p.clone());}
                let p=crate::vm::helpers::proto_of(self.heap.get(*o));
                if let Some(p)=p{
                    let fp=self.function_proto_storage();
                    return Ok(if p==fp{Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"FunctionProto".into()}}else{Value::Object(p)});
                }
                if !self.null_prototype_objects.contains(&o.0)&&Some(*o)!=self.object_proto&&self.shape_name(*o).as_deref()!=Some("ObjectPrototype"){
                    return Ok(Value::Object(self.object_prototype()));
                }
                Ok(Value::Null)
            }
            Value::Closure{func,env} if self.fn_prototypes.contains_key(&(*func,*env))=>Ok(self.fn_prototypes[&(*func,*env)].clone()),
            Value::Closure{func,..} if self.functions.get(*func).is_some_and(|d|d.is_generator||d.is_async)=>{
                let d=&self.functions[*func];
                let kind=if d.is_generator{if d.is_async{"AsyncGeneratorFunction"}else{"GeneratorFunction"}}else{"AsyncFunction"};
                Ok(Value::Object(self.function_kind_proto(kind)))
            }
            Value::BuiltinMethod{method,..} if matches!(method.as_str(),"GeneratorFunction"|"AsyncFunction"|"AsyncGeneratorFunction")=>
                Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Function".into()}),
            Value::BuiltinMethod{method,..} if super::is_error_ctor(method)&&method!="Error"=>
                Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Error".into()}),
            Value::BuiltinMethod{method,..} if super::is_typed_array_name(method)=>Ok(Value::Object(self.typed_array_abstract())),
            Value::BuiltinMethod{method,..} if matches!(method.as_str(),"FunctionProto"|"Math"|"JSON"|"Reflect")=>Ok(Value::Object(self.object_prototype())),
            _=>Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"FunctionProto".into()})
        }
    }
    // Ordinary prototype chains cannot contain more distinct objects than
    // exist in the heap plus the explicitly recorded function prototypes.
    // Keep the previous minimum resource allowance for exotic/proxy walks.
    #[inline]
    pub(super) fn prototype_walk_budget(&self)->usize{
        self.heap.object_count().saturating_add(self.fn_prototypes.len()).saturating_add(64).max(256)
    }
    // OrdinarySetPrototypeOf stops at exotic [[GetPrototypeOf]] (proxy)
    // without invoking its trap. Reject any ordinary cycle, not just cycles
    // within the first 256 links. No mutations precede this validation.
    fn ordinary_proto_change_is_acyclic(&mut self,target:&Value,proto:&Value)->Result<bool,String>{
        let mut current=proto.clone();
        for _ in 0..self.prototype_walk_budget(){
            if matches!(current,Value::Null){return Ok(true);}
            if self.same_value(target,&current){return Ok(false);}
            if matches!(&current,Value::Object(o) if self.is_proxy_obj(o)){return Ok(true);}
            current=self.property_get_prototype(&current)?;
        }
        Ok(false)
    }
    pub(super) fn property_set_prototype(&mut self,target:&Value,proto:&Value)->Result<bool,String>{
        if !self.property_is_object(target)||(!matches!(proto,Value::Null)&&!self.property_is_object(proto)){return Err("TypeError: invalid prototype".into());}
        if let Value::Closure{func,env}=target{
            let old=self.property_get_prototype(target)?;
            if self.same_value(&old,proto){return Ok(true);}
            if self.fn_non_extensible.contains(&(*func,*env)){return Ok(false);}
            if !self.ordinary_proto_change_is_acyclic(target,proto)?{return Ok(false);}
            self.fn_prototypes.insert((*func,*env),proto.clone());return Ok(true);
        }
        let Value::Object(o)=target else{return Ok(false);};
        if self.is_proxy_obj(o){return self.proxy_set_prototype(*o,proto);}
        let old=self.property_get_prototype(target)?;
        if self.same_value(&old,proto){return Ok(true);}
        if self.non_extensible.contains(&o.0)||Some(*o)==self.object_proto{return Ok(false);}
        if !self.ordinary_proto_change_is_acyclic(target,proto)?{return Ok(false);}
        if self.class_parents.contains_key(&o.0){
            let physical=match proto{Value::Object(p)=>Some(*p),Value::Null=>None,_=>Some(self.function_proto_storage())};
            crate::vm::helpers::set_proto_link(self.heap.get_mut(*o),physical);
            self.class_parents.insert(o.0,proto.clone());return Ok(true);
        }
        // Function-valued prototypes are represented by an override. Keep
        // the old override intact if any of the validation above fails.
        if !matches!(proto,Value::Object(_)|Value::Null)
            &&!matches!(proto,Value::BuiltinMethod{method,..} if method=="FunctionProto"){
            self.proto_overrides.insert(o.0,proto.clone());return Ok(true);
        }
        let new=match proto{Value::Object(p)=>Some(*p),Value::Null=>None,Value::BuiltinMethod{method,..} if method=="FunctionProto"=>Some(self.function_proto_storage()),_=>return Ok(false)};
        self.proto_overrides.remove(&o.0);
        crate::vm::helpers::set_proto_link(self.heap.get_mut(*o),new);
        if new.is_none(){self.null_prototype_objects.insert(o.0);}else{self.null_prototype_objects.remove(&o.0);}
        Ok(true)
    }
    pub(super) fn property_get_receiver(&mut self,target:Value,key:Value,recv:Value)->Result<Value,String>{
        if self.same_value(&target,&recv){return self.get_prop(target,key);}
        let mut current=target;
        for _ in 0..self.prototype_walk_budget(){
            if let Value::Object(o)=&current {
                if let Some(v)=self.proxy_get_hook_recv(o,&key,&recv)?{return Ok(v);}
            }
            if let Value::Object(o)=current{
                if self.view_info(o).is_some()&&self.shape_name(o).as_deref().is_some_and(super::is_typed_array_name){
                    let ks=self.key_to_string(key.clone())?;
                    if let Some(i)=super::typed_numeric_index(&ks){return self.ta_elem_get(o,i);}
                }
            }
            if let Some(d)=self.property_current(&current,&key)?{
                if d.accessor(){
                    let f=d.get.unwrap_or(Value::Undefined);
                    return if self.is_callable(&f){self.call_scoped(f,vec![],Some(recv))}else{Ok(Value::Undefined)};
                }
                return Ok(d.value.unwrap_or(Value::Undefined));
            }
            current=self.property_get_prototype(&current)?;
            if matches!(current,Value::Null){return Ok(Value::Undefined);}
        }
        Err("RangeError: prototype chain too deep".into())
    }
    /// Packed array data writes do not need materialized JS descriptor objects.
    /// The guard is rechecked for every write; modified prototypes, accessors,
    /// holes, sparse indexes and special attributes take the ordinary path.
    pub(super) fn try_dense_array_write(&mut self,o:ObjectRef,key:&Value,v:&Value)->Option<bool>{
        let Value::String(k)=key else{return None;};
        let i=canonical_index(k)?;
        self.dense_array_write(o,i,k,v)
    }
    /// Same guard with the index already in hand: the interpreter's indexed
    /// assignment (`a[i] = v`) formats the key once — for the attribute probe
    /// and the prototype check — instead of round-tripping number → string → number.
    pub(super) fn try_dense_array_write_idx(&mut self,o:ObjectRef,i:usize,v:&Value)->Option<bool>{
        let k=i.to_string();
        self.dense_array_write(o,i,&k,v)
    }
    fn dense_array_write(&mut self,o:ObjectRef,i:usize,k:&str,v:&Value)->Option<bool>{
        if i>=ARRAY_ELEM_CAP || self.is_proxy_obj(&o){return None;}
        let obj=self.heap.get(o);
        let shape=self.heap.get_shape(obj.shape_id)?;
        if shape.name!="Array" || !shape.field_names.is_empty(){return None;}
        let len=obj.fields.len();
        if i>len || self.array_logical_lengths.contains_key(&o.0) ||
            self.array_named.get(&o.0).is_some_and(|m|!m.is_empty()) ||
            self.array_holes.get(&o.0).is_some_and(|h|h.contains(&i)){
            return None;
        }
        // A non-default attribute on this index (defineProperty made it
        // non-writable, or an accessor) survives in the side table only, so
        // probe it with the canonical key string.
        if self.property_attrs.contains_key(&(o.0,k.to_owned())){return None;}
        if i==len{
            if self.non_extensible.contains(&o.0)||
                !self.property_attrs.get(&(o.0,"length".to_owned())).is_none_or(|a|a.0){return None;}
            // Ordinary Array.prototype -> Object.prototype only. Check the
            // actual chain and the indexed property, not the constructor name.
            let parent=crate::vm::helpers::proto_of(obj)?;
            if Some(&parent)!=self.array_proto.as_ref(){return None;}
            let root=crate::vm::helpers::proto_of(self.heap.get(parent))?;
            if Some(root)!=self.object_proto||self.is_proxy_obj(&parent)||self.is_proxy_obj(&root)||
                crate::vm::helpers::proto_of(self.heap.get(root)).is_some()||
                self.has_own_prop(&Value::Object(parent),k)||self.has_own_prop(&Value::Object(root),k){return None;}
            self.heap.get_mut(o).fields.push(v.clone());
        }else{
            self.heap.get_mut(o).fields[i]=v.clone();
        }
        Some(true)
    }
    pub(super) fn property_set_receiver(&mut self,target:Value,key:Value,v:Value,recv:Value)->Result<bool,String>{
        if matches!(&target,Value::Object(o) if self.module_namespaces.contains_key(&o.0)){return Ok(false);}

        if let (Value::Object(o),Value::Object(r))=(&target,&recv){
            if o==r{if let Some(ok)=self.try_dense_array_write(*o,&key,&v){return Ok(ok);}}
        }
        if self.same_value(&target,&recv){
            if let Value::Object(o)=target{
                if self.shape_name(o).as_deref().is_some_and(super::is_typed_array_name){
                    let ks=self.key_to_string(key.clone())?;
                    if let Some(i)=super::typed_numeric_index(&ks){if self.view_is_immutable(o)&&i<self.ta_length(o){return Ok(false);}self.ta_elem_set(o,i,&v)?;return Ok(true);}
                }
            }
        }
        // [[Set]] on a proxy belongs to the object the assignment started
        // from. ES `OrdinarySet` walks the *prototype* chain with
        // [[GetOwnProperty]]/[[GetPrototypeOf]], so a proxy found mid-chain
        // never gets its `set` trap — and re-applying the hook there made a
        // trapless proxy forward to its target and re-walk the very chain
        // that contains it, recursing in Rust until the process aborted
        // (`map.__proto__ = p` with `p` a `set`-less proxy already in `map`'s
        // chain — JSC stress/proxy-property-replace).
        if let Value::Object(o)=&target {
            if let Some((_,ok))=self.proxy_set_hook_recv(o,&key,&v,&recv)?{return Ok(ok);}
        }
        let mut current=target;
        let mut desc=None;
        for _ in 0..self.prototype_walk_budget(){
            if let Value::Object(o)=current{
                if self.shape_name(o).as_deref().is_some_and(super::is_typed_array_name){
                    let ks=self.key_to_string(key.clone())?;
                    if let Some(i)=super::typed_numeric_index(&ks){
                        if self.same_value(&current,&recv){
                            if self.view_is_immutable(o)&&i<self.ta_length(o){return Ok(false);}
                            self.ta_elem_set(o,i,&v)?;return Ok(true);
                        }
                        if i>=self.ta_length(o){return Ok(true);}
                    }
                }
            }
            if let Some(d)=self.property_current(&current,&key)?{desc=Some(d);break;}
            current=self.property_get_prototype(&current)?;
            if matches!(current,Value::Null){break;}
        }
        if desc.is_none()&&!matches!(current,Value::Null){return Err("RangeError: prototype chain too deep".into());}
        if let Some(d)=desc{
            if d.accessor(){
                let f=d.set.unwrap_or(Value::Undefined);
                if !self.is_callable(&f){return Ok(false);}
                let home=if let Value::Object(o)=current{Some(o)}else{None};self.call_scoped_home(f,vec![v],Some(recv),home)?;return Ok(true);
            }
            if d.writable==Some(false){return Ok(false);}
        }
        if !self.property_is_object(&recv){return Ok(false);}
        if let Some(d)=self.property_current(&recv,&key)?{
            if d.accessor()||d.writable==Some(false){return Ok(false);}
            return self.property_define_normalized(&recv,&key,&PropertyDesc{value:Some(v),..Default::default()});
        }
        self.property_define_normalized(&recv,&key,&PropertyDesc{value:Some(v),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()})
    }
}
