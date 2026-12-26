//! Shared object representation and callback-free descriptor operations.
use crate::runtime::value::{HeapObject,ObjectRef};
/// `aux` slot encoding of the prototype link: 0 = null proto, else the proto's
/// heap index + 1 (so a real index 0 is representable).
pub fn proto_of(obj: &HeapObject) -> Option<ObjectRef> {
    if obj.aux == 0 {
        None
    } else {
        Some(ObjectRef((obj.aux - 1) as usize))
    }
}

pub fn set_proto_link(obj: &mut HeapObject, proto: Option<ObjectRef>) {
    obj.aux = match proto {
        None => 0,
        Some(p) => p.0.checked_add(1)
            .and_then(|v| u32::try_from(v).ok())
            .expect("prototype object index exceeds the encoded range"),
    };
}


#[cfg(test)]
mod prototype_index_tests {
    use super::*;

    #[test]
    fn prototype_index_zero_remains_distinct_from_null() {
        let mut obj = HeapObject {shape_id:1,flags:0,aux:0,fields:vec![],identity:Default::default()};
        set_proto_link(&mut obj, Some(ObjectRef(0)));
        assert_eq!(obj.aux,1);
        assert_eq!(proto_of(&obj),Some(ObjectRef(0)));
        set_proto_link(&mut obj, None);
        assert_eq!(obj.aux,0);
        assert_eq!(proto_of(&obj),None);
    }

    #[test]
    #[should_panic(expected = "prototype object index exceeds the encoded range")]
    fn prototype_reference_must_not_truncate_or_wrap() {
        let mut obj = HeapObject {shape_id:1,flags:0,aux:0,fields:vec![],identity:Default::default()};
        set_proto_link(&mut obj,Some(ObjectRef(u32::MAX as usize)));
    }
}

use crate::runtime::value::Value;

/// Descriptor fields distinguish absence from an explicit undefined value.
#[derive(Default,Clone,Debug)]
pub struct PropertyDesc {
    pub enumerable:Option<bool>,
    pub configurable:Option<bool>,
    pub value:Option<Value>,
    pub writable:Option<bool>,
    pub get:Option<Value>,
    pub set:Option<Value>,
}
impl PropertyDesc {
    pub fn accessor(&self)->bool{self.get.is_some()||self.set.is_some()}
    pub fn data(&self)->bool{self.value.is_some()||self.writable.is_some()}
    pub fn generic(&self)->bool{!self.data()&&!self.accessor()}
    pub fn complete(&mut self){
        self.enumerable.get_or_insert(false);self.configurable.get_or_insert(false);
        if self.accessor(){self.get.get_or_insert(Value::Undefined);self.set.get_or_insert(Value::Undefined);}
        else{self.value.get_or_insert(Value::Undefined);self.writable.get_or_insert(false);}
    }
}

    /// IsCompatiblePropertyDescriptor, without altering the target.
pub fn property_compatible(extensible:bool,d:&PropertyDesc,old:Option<&PropertyDesc>,same_value:impl Fn(&Value,&Value)->bool)->bool{
        let Some(old)=old else{return extensible;};
        if old.configurable==Some(false){
            if d.configurable==Some(true)||d.enumerable.is_some_and(|e|Some(e)!=old.enumerable){return false;}
            if !d.generic()&&d.accessor()!=old.accessor(){return false;}
            if old.data()&&d.data()&&old.writable==Some(false){
                if d.writable==Some(true){return false;}
                if let Some(v)=&d.value{if !same_value(v,old.value.as_ref().unwrap_or(&Value::Undefined)){return false;}}
            }
            if old.accessor()&&d.accessor(){
                for (n,o) in [(&d.get,&old.get),(&d.set,&old.set)]{
                    if let Some(n)=n{if !same_value(n,o.as_ref().unwrap_or(&Value::Undefined)){return false;}}
                }
            }
        }
        true
    }
pub fn property_merge(d:&PropertyDesc,old:Option<PropertyDesc>)->PropertyDesc{
        let mut out=old.unwrap_or_default();
        if !d.generic() && !out.generic() && d.accessor()!=out.accessor(){
            out=PropertyDesc{enumerable:out.enumerable,configurable:out.configurable,..Default::default()};
        }
        if d.value.is_some(){out.value=d.value.clone();}
        if d.writable.is_some(){out.writable=d.writable;}
        if d.get.is_some(){out.get=d.get.clone();}
        if d.set.is_some(){out.set=d.set.clone();}
        if d.enumerable.is_some(){out.enumerable=d.enumerable;}
        if d.configurable.is_some(){out.configurable=d.configurable;}
        out.complete();out
    }

#[cfg(test)]
mod descriptor_tests {
    use super::*;
    fn same(a: &Value, b: &Value) -> bool {
        crate::runtime::coercion::numeric_same_value(a,b,false).unwrap_or_else(|| a == b)
    }
    #[test]
    fn frozen_descriptor_uses_same_value() {
        let old = PropertyDesc { value: Some(Value::Float(-0.0)), writable: Some(false),
            configurable: Some(false), enumerable: Some(true), ..Default::default() };
        let update = |v| PropertyDesc { value: Some(v), ..Default::default() };
        assert!(property_compatible(false, &update(Value::Number(-0.0)), Some(&old), same));
        assert!(!property_compatible(false, &update(Value::Int(0)), Some(&old), same));
        assert!(!property_compatible(false, &update(Value::Int(0)), None, same));
    }
    #[test]
    fn descriptor_kind_transition_preserves_attributes() {
        let old = PropertyDesc { value: Some(Value::Int(1)), writable: Some(true),
            configurable: Some(true), enumerable: Some(true), ..Default::default() };
        let d = PropertyDesc { get: Some(Value::Undefined), ..Default::default() };
        let next = property_merge(&d, Some(old));
        assert!(next.accessor() && !next.data());
        assert_eq!(next.set, Some(Value::Undefined));
        assert_eq!(next.enumerable, Some(true));
        assert_eq!(next.configurable, Some(true));
    }
}

/// Validate an ordinary prototype chain before mutating it. No JS callbacks
/// are permitted here; exotic/proxy prototype operations require dispatch.
pub fn ordinary_proto_change_is_acyclic(heap: &crate::runtime::value::Heap, target: ObjectRef, mut proposed: Option<ObjectRef>) -> bool {
    for _ in 0..=heap.object_count() {
        let Some(next) = proposed else { return true; };
        if next == target || next.0 >= heap.object_count() { return false; }
        proposed = proto_of(heap.get(next));
    }
    false
}

/// Per-object integrity state, independent of shared shape flags.
/// Existing relocation copies HeapObject.flags along with the fields.
const NON_EXTENSIBLE: u16 = 0x0001;

#[inline]
pub fn is_extensible(obj: &HeapObject) -> bool {
    obj.flags & NON_EXTENSIBLE == 0
}

#[inline]
pub fn prevent_extensions(obj: &mut HeapObject) {
    obj.flags |= NON_EXTENSIBLE;
}

#[cfg(test)]
mod integrity_state_tests {
    use super::*;
    #[test]
    fn extensibility_is_per_object() {
        let mut a = HeapObject {shape_id:1, flags:0, aux:0, fields:vec![], identity:Default::default()};
        let b = a.clone();
        prevent_extensions(&mut a);
        assert!(!is_extensible(&a));
        assert!(is_extensible(&b));
        assert_eq!(a.shape_id,b.shape_id);
        assert!(!is_extensible(&a.clone()));
    }
}

/// Arrays with explicitly defined index/length descriptors must leave the
/// unchecked bulk-mutation path. This conservative bit survives relocation.
const INDEXED_DESCRIPTORS: u16 = 0x0002;
#[inline]
pub fn has_indexed_descriptors(obj: &HeapObject) -> bool {
    obj.flags & INDEXED_DESCRIPTORS != 0
}
#[inline]
pub fn mark_indexed_descriptors(obj: &mut HeapObject) {
    obj.flags |= INDEXED_DESCRIPTORS;
}

// Internal capabilities are independent of the visible property shape.
const PROXY_REVOKER: u16 = 0x0004;
#[inline] pub fn is_proxy_revoker(o:&HeapObject)->bool{o.flags&PROXY_REVOKER!=0}
#[inline] pub fn mark_proxy_revoker(o:&mut HeapObject){o.flags|=PROXY_REVOKER;}

// Store Proxy [[Call]] capability independently of its revoked target slots.
const PROXY_CALLABLE:u16=0x0008;
#[inline] pub fn is_proxy_callable(o:&HeapObject)->bool{o.flags&PROXY_CALLABLE!=0}
#[inline] pub fn mark_proxy_callable(o:&mut HeapObject){o.flags|=PROXY_CALLABLE;}

const PROXY_CONSTRUCTIBLE:u16=0x0010;
#[inline] pub fn is_proxy_constructible(o:&HeapObject)->bool{o.flags&PROXY_CONSTRUCTIBLE!=0}
#[inline] pub fn mark_proxy_constructible(o:&mut HeapObject){o.flags|=PROXY_CONSTRUCTIBLE;}

/// FunctionDeclarationInstantiation: map the last occurrence of each simple
/// parameter name, only when an actual argument exists at that index.
/// Earlier duplicate parameters must not be mapped, even if the last one
/// was not supplied by the caller.
pub fn mapped_argument_names<'a>(params: impl DoubleEndedIterator<Item = (usize, &'a str)>, argc: usize) -> std::collections::HashMap<usize, String> {
    let mut names = std::collections::HashMap::new();
    let mut seen = std::collections::HashSet::new();
    for (i, name) in params.rev() {
        if seen.insert(name) && i < argc { names.insert(i, name.to_owned()); }
    }
    names
}

// Presence guards belong to the heap object, not its shared shape.
// These bits avoid hash/shape lookup on ordinary hot paths.
pub(crate) const PROXY_INSTANCE:u16=0x0020;
pub(crate) const ARRAY_LENGTH_OVERRIDE:u16=0x0040;
pub(crate) const ARRAY_NAMED_PROPERTIES:u16=0x0080;
