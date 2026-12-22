//! ECMA-402 VM adapters. Native ICU4X calculations are imported from the
//! reference engine; observable JS operations must stay on the VM heap.
//!
//! This adapter deliberately refuses operations that need a suspended guest
//! callback rather than incorrectly replacing getters, proxies or iterators
//! with data-only reads.
use crate::runtime::value::{ObjectRef,Value};
use crate::vm::interpreter::Interpreter;
use crate::vm::ops_classes::PropOutcome;
use crate::vm::helpers::{heap_get,heap_get_mut,set_proto_link};
use crate::ir::types::ElemKind;
use std::cell::Cell;

pub const ARRAY_ELEM_CAP:usize=1<<22;

pub fn symbol_key(id:u64)->String {format!("@@symbol:{id}")}

pub struct IntlIterator {
    values:Vec<Value>,
    cursor:Cell<usize>,
}
impl Interpreter {
    pub(super) fn intl_shape_name(&self,o:ObjectRef)->Option<String>{
        let h=heap_get(&self.heap,o).ok()?;
        Some(self.heap.get_shape(h.shape_id)?.name.to_string())
    }
    pub(super) fn intl_is_object(&self,v:&Value)->bool {
        matches!(v,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
    }
    pub(super) fn intl_truthy(&self,v:Value)->bool {
        crate::vm::helpers::to_boolean_heap(&self.heap,&v)
    }
    pub(super) fn intl_bigint_digits(&self,v:&Value)->Option<String>{
        crate::vm::helpers::bigint_digits(&self.heap,v).map(str::to_owned)
    }
    pub(super) fn intl_get_prop(&mut self,obj:Value,key:Value)->Result<Value,String>{
        // A VM continuation is mandatory when a JS getter must execute.
        match self.vm_get_prop_or_accessor(obj,key)?{
            PropOutcome::Value(v)=>Ok(v),
            PropOutcome::Getter(..)=>Err("TypeError: Intl property getter requires VM continuation".into()),
        }
    }
    pub(super) fn intl_make_object(&mut self,fields:Vec<(String,Value)>)->Value{
        let names:Vec<String>=fields.iter().map(|(k,_)|k.clone()).collect();
        let len=names.len();
        let shape=self.heap.create_shape("Object".into(),names,
            vec![crate::vm::helpers::dynamic_field_type();len],0,ElemKind::PackedObject);
        let o=self.heap.allocate(shape,len);
        let parent=self.object_prototype();
        let h=self.heap.get_mut(o);
        h.fields=fields.into_iter().map(|(_,v)|v).collect();
        set_proto_link(h,Some(parent));
        Value::Object(o)
    }
    pub(super) fn intl_to_object(&mut self,v:Value)->Result<Value,String>{
        if matches!(v,Value::Null|Value::Undefined){
            return Err("TypeError: Cannot convert undefined or null to object".into());
        }
        if self.intl_is_object(&v){Ok(v)}
        else{self.vm_wrap_primitive(v)}
    }
    pub(super) fn intl_array_length(&mut self,v:&Value)->Result<usize,String>{
        let len=self.intl_get_prop(v.clone(),Value::String("length".into()))?;
        let n=self.intl_to_number(&len)?;
        if n.is_nan()||n<=0.0{return Ok(0);}
        if !n.is_finite(){return Err("RangeError: Intl locale list length too large".into());}
        let n=n.floor().min(9007199254740991.0);
        if n>ARRAY_ELEM_CAP as f64{return Err("RangeError: Intl locale list too large".into());}
        Ok(n as usize)
    }
    /// ECMAScript ToPrimitive. The direct subpath is intentionally limited to
    /// native, synchronous, non-effectful builtins. Any guest method, proxy
    /// trap, or accessor needs the VM continuation and is *not* invoked here:
    /// launching a guest frame inside an active native-call opcode would
    /// corrupt its caller destination and can replay earlier option getters.
    pub(super) fn intl_to_primitive(&mut self,v:Value,numeric:bool)->Result<Value,String>{
        if !self.intl_is_object(&v){return Ok(v);}
        if self.intl_bigint_digits(&v).is_some(){return Ok(v);}
        if let Some(p)=crate::vm::helpers::wrapper_prim(Some(&self.heap),&v){return Ok(p);}
        if !matches!(v,Value::Object(_)){
            return Err("TypeError: Intl object ToPrimitive requires VM continuation".into());
        }
        use crate::vm::ops_async::BuiltinOutcome;
        let get_direct=|this:&mut Self,name:Value|->Result<Value,String>{
            match this.vm_get_until_proxy(v.clone(),&name,v.clone())? {
                Ok(PropOutcome::Value(value))=>Ok(value),
                Ok(PropOutcome::Getter(..))|Err(..)=>
                    Err("TypeError: Intl property getter requires VM continuation".into()),
            }
        };
        let exotic=get_direct(self,Value::Symbol(crate::runtime::symbol::well_known_symbol("toPrimitive")
            .ok_or("TypeError: missing Symbol.toPrimitive")?))?;
        if !matches!(exotic,Value::Null|Value::Undefined){
            if !self.reflect_callable(&exotic){
                return Err("TypeError: @@toPrimitive is not callable".into());
            }
            // Date.prototype[@@toPrimitive] with numeric hint performs
            // OrdinaryToPrimitive(number): native Date.prototype.valueOf
            // returns the TimeClip value without user code. It is safe to
            // execute synchronously only on a genuine Date with the default
            // native valueOf. All custom overrides/getters remain suspended
            // continuation cases, not guessed numeric conversions.
            if numeric && matches!(&exotic,Value::BuiltinMethod{method,..}
                if method=="DateProto.[Symbol.toPrimitive]"){
                if matches!(&v,Value::Object(o)
                    if self.intl_shape_name(*o).as_deref()==Some("Date")){
                    let value_of=get_direct(self,Value::String("valueOf".into()))?;
                    if matches!(&value_of,Value::BuiltinMethod{method,..}
                        if method=="DateProto.valueOf"){
                        let module=self.module.clone().ok_or(
                            "TypeError: Intl Date conversion without VM module")?;
                        match self.call_function_value(&module,value_of,v.clone(),vec![])? {
                            BuiltinOutcome::Direct(p) if !self.intl_is_object(&p)=>
                                return Ok(p),
                            _=>return Err(
                                "TypeError: Intl Date ToPrimitive requires VM continuation".into()),
                        }
                    }
                }
            }
            // An exotic guest callback must not execute without a complete
            // VM continuation. No effect has happened yet.
            return Err("TypeError: Intl object ToPrimitive requires VM continuation".into());
        }
        let names=if numeric{["valueOf","toString"]}else{["toString","valueOf"]};
        for name in names {
            let f=get_direct(self,Value::String(name.into()))?;
            // Array.prototype.toString first reads the dynamic join
            // property. The default native Array.join can be executed
            // synchronously only on dense, accessor-free primitive arrays:
            // anything else can trigger guest code, proxies, Symbol
            // conversion or an observable property getter. Refuse all of
            // those cases rather than bypassing an ECMAScript callback.
            if matches!(&f,Value::BuiltinMethod{method,..} if method=="Array.toString") {
                let eligible=if let Value::Object(o)=&v {
                    if !crate::vm::helpers::is_array(&self.heap,*o)
                        || self.heap.array_length_override(*o).is_some()
                        || self.heap.indexed_accessors(*o).is_some()
                        || self.vm_is_proxy(&v) {false}
                    else {
                        let h=heap_get(&self.heap,*o)?;
                        h.fields.iter().all(|x|matches!(x,
                            Value::Undefined|Value::Null|Value::TdzSentinel|
                            Value::Bool(_)|Value::Int(_)|Value::Float(_)|
                            Value::Number(_)|Value::String(_)|Value::Utf16String(_)))
                    }
                }else{false};
                if !eligible {
                    return Err("TypeError: Intl array ToPrimitive requires VM continuation".into());
                }
                let join=get_direct(self,Value::String("join".into()))?;
                if !matches!(&join,Value::BuiltinMethod{method,..} if method=="Array.join"){
                    return Err("TypeError: Intl array ToPrimitive requires VM continuation".into());
                }
                let module=self.module.clone()
                    .ok_or("TypeError: Intl native conversion without VM module")?;
                // With native join selected and no effectful element coercion,
                // this is exactly the result of Array.prototype.toString.
                match self.call_function_value(&module,join,v.clone(),vec![])? {
                    BuiltinOutcome::Direct(result) if !self.intl_is_object(&result)=>
                        return Ok(result),
                    _=>return Err(
                        "TypeError: Intl array ToPrimitive callback requires VM continuation".into()),
                }
            }
            let builtin=match &f {
                Value::BuiltinMethod{method,..} if matches!(method.as_str(),
                    "ObjectProto.valueOf"|"ObjectProto.toString"|"Intl.Locale.toString")=>true,
                _=>false,
            };
            if !builtin {
                if self.reflect_callable(&f){
                    return Err("TypeError: Intl object ToPrimitive requires VM continuation".into());
                }
                continue;
            }
            if matches!(&f,Value::BuiltinMethod{method,..} if method=="ObjectProto.toString"){
                // Object.prototype.toString observes @@toStringTag. A getter
                // or proxy here would need a suspended callback; reject
                // BEFORE entering the direct native function.
                get_direct(self,Value::Symbol(crate::runtime::symbol::well_known_symbol("toStringTag")
                    .ok_or("TypeError: missing Symbol.toStringTag")?))?;
            }
            let module=self.module.clone().ok_or("TypeError: Intl native conversion without VM module")?;
            match self.call_function_value(&module,f,v.clone(),vec![])? {
                BuiltinOutcome::Direct(result) if !self.intl_is_object(&result)=>return Ok(result),
                BuiltinOutcome::Direct(_)=>{},
                BuiltinOutcome::Raise(_)|BuiltinOutcome::Pushed=>
                    return Err("TypeError: Intl native ToPrimitive callback requires VM continuation".into()),
            }
        }
        Err("TypeError: Cannot convert object to primitive value".into())
    }
    pub(super) fn intl_to_string(&mut self,v:&Value)->Result<String,String>{
        if let Some(d)=self.intl_bigint_digits(v){return Ok(d);}
        let primitive=self.intl_to_primitive(v.clone(),false)?;
        match primitive {
            Value::String(s)=>Ok(s.to_string()),
            Value::Utf16String(s)=>String::from_utf16(&s).map_err(|_|"TypeError: ill-formed UTF-16 conversion requires VM string continuation".into()),
            Value::Int(n)=>Ok(n.to_string()),
            Value::Number(n)|Value::Float(n)=>Ok(crate::vm::helpers::render(&Value::Number(n))),
            Value::Bool(b)=>Ok(if b{"true"}else{"false"}.into()),
            Value::Null=>Ok("null".into()),
            Value::Undefined=>Ok("undefined".into()),
            Value::Symbol(_)=>Err("TypeError: cannot convert a Symbol to a string".into()),
            _=>Err("TypeError: Intl object string conversion requires VM continuation".into())
        }
    }
    pub(super) fn intl_to_number(&mut self,v:&Value)->Result<f64,String>{
        let p=self.intl_to_primitive(v.clone(),true)?;
        if self.intl_bigint_digits(&p).is_some(){
            return Err("TypeError: Cannot convert a BigInt to a number".into());
        }
        crate::vm::helpers::to_number(&p)
    }
    pub(super) fn intl_to_string_value(&mut self,v:&Value)->Result<Value,String>{
        let p=self.intl_to_primitive(v.clone(),false)?;
        if matches!(&p,Value::String(_)|Value::Utf16String(_)){Ok(p)}
        else{Ok(Value::String(self.intl_to_string(&p)?.into()))}
    }
    pub(super) fn intl_to_string_units(&mut self,v:&Value)->Result<Vec<u16>,String>{
        let p=self.intl_to_string_value(v)?;
        if let Some(units)=p.string_units(){Ok(units)}
        else{Err("TypeError: Intl string conversion failed".into())}
    }
    /// Array and String default iterators can be read here, without invoking
    /// any guest callback. Override/proxy/custom iterators are rejected.
    pub(super) fn intl_iterator_get(&mut self,v:Value)->Result<IntlIterator,String>{
        let vals=match &v {
            Value::String(s)=>s.chars().map(|c|Value::String(c.to_string().into())).collect(),
            Value::Utf16String(s)=>String::from_utf16_lossy(s).chars()
                .map(|c|Value::String(c.to_string().into())).collect(),
            Value::Object(o) if crate::vm::helpers::is_array(&self.heap,*o)=>{
                let iterator=self.intl_get_prop(v.clone(),
                    Value::Symbol(crate::runtime::symbol::well_known_symbol("iterator").unwrap()))?;
                if !matches!(iterator,Value::BuiltinMethod{method,..} if method=="ArrayProto.values"){
                    return Err("TypeError: Intl overridden array iterator requires VM continuation".into());
                }
                let len=self.intl_array_length(&v)?;
                let mut values=Vec::with_capacity(len);
                for i in 0..len{
                    values.push(self.intl_get_prop(v.clone(),Value::String(i.to_string().into()))?);
                }
                values
            }
            _=>return Err("TypeError: Intl iterable requires VM iterator continuation".into()),
        };
        Ok(IntlIterator{values:vals,cursor:Cell::new(0)})
    }
    pub(super) fn intl_iterator_step(&mut self,r:&IntlIterator)->Result<Option<Value>,String>{
        let i=r.cursor.get();
        if i>=r.values.len(){return Ok(None);}
        r.cursor.set(i+1);
        Ok(Some(r.values[i].clone()))
    }
    pub(super) fn intl_iterator_close_error(&mut self,_r:&IntlIterator,e:String)->String{e}
}

pub const INTL_CONSTRUCTORS:&[&str]=&[
    "Collator","DateTimeFormat","DisplayNames","DurationFormat","ListFormat",
    "Locale","NumberFormat","PluralRules","RelativeTimeFormat","Segmenter",
];
pub fn is_intl_constructor(method:&str)->bool {
    method.strip_prefix("Intl.").is_some_and(|name|INTL_CONSTRUCTORS.contains(&name))
}
/// ECMAScript function names/arity for every exported ECMA-402 native method.
/// This is shared with VM function property lookup and descriptor machinery.
pub fn intl_function_metadata(method:&str)->Option<(String,i32)>{
    let method=method.strip_prefix("Intl.")?;
    if INTL_CONSTRUCTORS.contains(&method){return Some((method.into(),
        if method=="Locale"{1}else if method=="DisplayNames"{2}else{0}));}
    if matches!(method,"getCanonicalLocales"|"supportedValuesOf"){return Some((method.into(),1));}
    let (family,member)=method.split_once('.')?;
    if family=="Segments" {
        return match member {
            "containing"=>Some(("containing".into(),1)),
            "iterator"=>Some(("[Symbol.iterator]".into(),0)),
            _=>None,
        };
    }
    if family=="SegmentIterator" {
        return match member {
            "next"=>Some(("next".into(),0)),
            "iterator"=>Some(("[Symbol.iterator]".into(),0)),
            _=>None,
        };
    }
    if !INTL_CONSTRUCTORS.contains(&family){return None;}
    if member=="supportedLocalesOf"{return Some(("supportedLocalesOf".into(),1));}
    if let Some(get)=member.strip_prefix("get "){return Some((format!("get {get}"),0));}
    if member=="boundFormat"{return Some((String::new(),1));}
    if member=="boundCompare"{return Some((String::new(),2));}
    let arity=match (family,member) {
        (_,"formatRange"|"formatRangeToParts"|"selectRange")
        |("RelativeTimeFormat","format"|"formatToParts") => 2,
        (_,"formatToParts"|"format"|"select"|"of"|"segment"|"containing"|"toString") => 1,
        (_,"compare")=>2,
        (_,"getCalendars"|"getCollations"|"getHourCycles"|"getNumberingSystems"|
        "getTimeZones"|"getWeekInfo"|"getTextInfo"|"resolvedOptions"|"maximize"|"minimize") => 0,
        _=>0,
    };
    Some((member.into(),arity))
}
impl Interpreter {
    pub(crate) fn vm_intl_proto(&mut self,method:&str)->Option<ObjectRef>{
        Some(match method {
            "Intl.Locale"=>self.intl_locale_proto(),
            "Intl.NumberFormat"=>self.intl_number_proto(),
            "Intl.DateTimeFormat"=>self.intl_datetime_proto(),
            "Intl.Collator"=>self.intl_collator_proto(),
            "Intl.PluralRules"=>self.intl_plural_proto(),
            "Intl.ListFormat"=>self.intl_list_proto(),
            "Intl.RelativeTimeFormat"=>self.intl_relatime_proto(),
            "Intl.Segmenter"=>self.segmenter_proto(),
            "Intl.DisplayNames"=>self.intl_display_proto(),
            "Intl.DurationFormat"=>self.intl_duration_proto(),
            _=>return None,
        })
    }
    /// Install real ECMA-402 intrinsic namespace on the VM realm global.
    /// Functions are tagged as VM-callable builtins and constructed in the VM.
    pub(crate) fn vm_install_intl_global(&mut self,global:Value)->Result<(),String>{
        let namespace=self.vm_new_object()?;
        let Value::Object(o)=namespace else{return Err("Intl namespace allocation failed".into())};
        for name in INTL_CONSTRUCTORS {
            self.shape_transition_add(o,name,Value::BuiltinMethod{
                receiver:Box::new(Value::Null),method:format!("Intl.{name}")
            })?;
            self.property_attrs.insert((o.0,(*name).into()),(true,false,true));
        }
        for name in ["getCanonicalLocales","supportedValuesOf"]{
            self.shape_transition_add(o,name,Value::BuiltinMethod{
                receiver:Box::new(Value::Null),method:format!("Intl.{name}")
            })?;
            self.property_attrs.insert((o.0,name.into()),(true,false,true));
        }
        let tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").unwrap());
        self.shape_transition_add(o,&tag,Value::String("Intl".into()))?;
        self.property_attrs.insert((o.0,tag),(false,false,true));
        self.vm_set_prop(global.clone(),Value::String("Intl".into()),namespace)?;
        if let Value::Object(go)=global{
            self.property_attrs.insert((go.0,"Intl".into()),(true,false,true));
        }
        Ok(())
    }
}


#[cfg(test)]
mod weak_intl_metadata_gc_tests {
    use super::*;
    use crate::vm::helpers::PropKey;

    fn formatter_bound(vm: &mut Interpreter) -> Value {
        let owner=vm.intl_number_construct(&[])
            .expect("ICU4X NumberFormat constructor");
        Value::BuiltinMethod{
            receiver:Box::new(owner),
            method:"Intl.NumberFormat.boundFormat".to_owned(),
        }
    }

    fn metadata_owner(vm: &mut Interpreter, f: &Value) -> ObjectRef {
        vm.native_static_storage(f,&PropKey::Name("length".to_owned()))
            .expect("VM-native bound metadata lookup")
            .expect("Intl bound method has metadata")
    }

    fn allocate_unreachable(vm:&mut Interpreter, count:usize) {
        let shape=vm.object_shape();
        for i in 0..count {
            let o=vm.heap.allocate(shape,1);
            vm.heap.get_mut(o).fields[0]=Value::Int(i as i32);
        }
    }

    #[test]
    fn ephemeron_gc_traces_transitive_live_bound_methods_without_leaking_dead_keys() {
        let mut vm=Interpreter::new();
        let a=formatter_bound(&mut vm);
        let b=formatter_bound(&mut vm);
        let sa=metadata_owner(&mut vm,&a);
        let sb=metadata_owner(&mut vm,&b);
        assert_ne!(sa,sb,"distinct Intl formatters must have distinct metadata");
        assert_eq!(vm.intl_bound_function_objects.len(),2);

        // The first sidecar has an ordinary user-added property containing the
        // second bound native callable. That second receiver only becomes
        // reachable after the first sidecar is conditionally marked: the
        // ephemeron tracing algorithm therefore needs a fixed point.
        vm.shape_transition_add(sa,"linkedBoundFormat",b)
            .expect("add user property to bound format function metadata");
        vm.global_env=Some(a);
        allocate_unreachable(&mut vm,3_000);

        let stats=vm.collect_garbage(&[]);
        assert!(stats.compacted,"force a genuine moving compacting collection");
        assert!(stats.dead>=3_000);
        assert_eq!(vm.intl_bound_function_objects.len(),2,
            "transitively referenced formatter metadata must survive");

        let a_new=vm.global_env.clone().expect("remapped native callable root");
        let sa_new=metadata_owner(&mut vm,&a_new);
        let f_b_new=vm.heap.get(sa_new).fields.last().cloned()
            .expect("sidecar user property survived");
        let sb_new=metadata_owner(&mut vm,&f_b_new);
        assert!(vm.heap.get(sb_new).fields.iter().any(|v|*v==Value::Int(1)),
            "second bound callable length remains intact after remap");

        // A GC weak-key table must not root formatters once all ECMAScript
        // references are gone: dropping the last callable root should reclaim
        // both formatter receivers and both sidecar descriptor owners.
        vm.global_env=None;
        allocate_unreachable(&mut vm,3_000);
        let stats=vm.collect_garbage(&[]);
        assert!(stats.dead>=3_000);
        assert!(vm.intl_bound_function_objects.is_empty(),
            "dead Intl formatter keys must be purged on compact/sweep");
    }

    #[test]
    fn bound_native_metadata_is_not_a_public_formatter_property() {
        let mut vm=Interpreter::new();
        let f=formatter_bound(&mut vm);
        let Value::BuiltinMethod{receiver,..}=&f else {unreachable!()};
        let instance=(**receiver).clone();
        metadata_owner(&mut vm,&f);
        let hidden=vm.vm_get_prop(instance.clone(),
            Value::String("«intlBoundMetadata»".to_owned().into()))
            .expect("get virtual property");
        assert_eq!(hidden,Value::Undefined);
        let own=vm.vm_object_get_own_property_descriptor(instance,
            Value::String("«intlBoundMetadata»".to_owned().into()))
            .expect("query own descriptor");
        assert_eq!(own,Value::Undefined);
    }
}
