//! Canonical semantic values and current indexed object arena.
//! Extracted from the reference interpreter without a representation change.
//! The generational heap integration is a separate, not-yet-completed migration.
use crate::ir::types::{Type, ElemKind};
use std::collections::HashMap;
use std::hash::BuildHasher;

/// JS runtime value. Mirrors the type lattice at the value level.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Value {
    Undefined,
    Null,
    Bool(bool),
    Int(i32),        // 32-bit signed integer (for bytecode/VM compatibility)
    Float(f64),      // IEEE 754 double (for bytecode/VM compatibility)
    Number(f64),     // IEEE 754 double — exact integers up to 2^53-1 (generic path)
    String(String),
    /// Ill-formed ECMAScript String, retaining every original code unit.
    Utf16String(Vec<u16>),
    Object(ObjectRef),
    Symbol(u64),
    /// A closure: a function together with the environment it was created in.
    /// `env` indexes the interpreter's environment arena; the VM (which has no
    /// environment model) always uses 0.
    Closure { func: usize, env: usize },
    /// Builtin method bound to a receiver (e.g., "foo".toUpperCase)
    BuiltinMethod { receiver: Box<Value>, method: String },
    /// TDZ sentinel — the marker for an uninitialized `let`/`const` binding
    /// (pc_ssa.md §5.3, erratum E; `ir/pcssa/tdz.rs` `TDZ_SENTINEL_DESC`).
    /// Never a normal JavaScript value: the VM's `CheckTDZ` opcode throws a
    /// `ReferenceError` on it and the bytecode lowerer guards every lexical
    /// read with `CheckTDZ`, so it is never observable. The reference
    /// interpreter never constructs it (it does not implement TDZ); the
    /// match arms below that mention it are unreachable there.
    TdzSentinel,
}

impl Value {
    pub fn from_utf16_units(units:Vec<u16>)->Self{
        match String::from_utf16(&units){Ok(s)=>Self::String(s),Err(_)=>Self::Utf16String(units)}
    }
    pub(crate) fn string_units(&self)->Option<Vec<u16>>{
        match self{Self::String(s)=>Some(s.encode_utf16().collect()),Self::Utf16String(u)=>Some(u.clone()),_=>None}
    }
    /// Visit directly embedded heap references, including bound receivers.
    /// Closure environment arenas and suspended frames are backend roots.
    pub fn visit_object_refs(&self, visit: &mut impl FnMut(ObjectRef)) {
        // A bound BuiltinMethod has one receiver, not a branching tree.
        // Follow the chain iteratively so deep guest-created wrappers cannot
        // exhaust the native stack during GC root enumeration.
        let mut value = self;
        loop {
            match value {
                Self::Object(o) => { visit(*o); return; }
                Self::BuiltinMethod { receiver, .. } => value = receiver,
                _ => return,
            }
        }
    }

    /// Rewrite embedded references after a successful relocation plan.
    pub fn remap_object_refs(&mut self, remap: &[usize]) -> bool {
        let mut value = self;
        loop {
            match value {
                Self::Object(o) => {
                    let Some(&next) = remap.get(o.0) else { return false; };
                    if next == usize::MAX { return false; }
                    o.0 = next;
                    return true;
                }
                Self::BuiltinMethod { receiver, .. } => value = receiver,
                _ => return true,
            }
        }
    }

    /// Returns `Some(ObjectRef)` if this value is an `Object`, `None` otherwise.
    pub fn as_object(&self) -> Option<ObjectRef> {
        match self {
            Value::Object(o) => Some(*o),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ObjectRef(pub usize); // Index into heap

#[derive(Debug, Clone)]
pub struct HeapObject {
    pub shape_id: u32,
    pub flags: u16,
    pub aux: u32,
    pub fields: Vec<Value>, // Inline fields, unboxed where possible
}

/// Sparse storage for accessor pairs, separate from dense element values.
#[derive(Debug, Clone)]
pub struct IndexedAccessor {
    pub get: Value,
    pub set: Value,
}

/// A mapped arguments object retains its parameter environment even after
/// the original activation returns. Keys are canonical argument indices.
#[derive(Clone, Debug)]
pub struct MappedArguments {
    pub env: ObjectRef,
    pub names: std::collections::HashMap<usize, String>,
}

const FIRST_COLLECTION_AT: usize = 1 << 16;

pub struct Heap {
    objects: Vec<HeapObject>,
    collection_threshold: usize,
    shapes: Vec<Shape>,
    next_shape_id: u32,
    // Lazily indexed: retain the tiny linear-search fast path for small
    // heaps; larger heaps use a hash to find a candidate immutable shape.
    shape_index: Option<HashMap<u64, u32>>,
    array_logical_lengths: std::collections::HashMap<usize, usize>,
    array_named: std::collections::HashMap<usize, Vec<(String, crate::runtime::object::PropertyDesc)>>,
    indexed_accessors: std::collections::HashMap<usize, std::collections::BTreeMap<usize, IndexedAccessor>>,
    arguments_maps: std::collections::HashMap<usize, MappedArguments>,
}

#[derive(Debug, Clone)]
pub struct Shape {
    pub id: u32,
    pub name: String,
    pub field_names: Vec<String>,
    pub field_types: Vec<Type>, // For proof carrying
    pub flags: u16,
    pub elem_kind: ElemKind,
}

impl Heap {
    pub fn new() -> Self {
        Self { objects: Vec::new(), collection_threshold: FIRST_COLLECTION_AT, shapes: Vec::new(), next_shape_id: 1, shape_index: None, array_logical_lengths: Default::default(), array_named: Default::default(), indexed_accessors: Default::default(), arguments_maps: Default::default() }
    }

    pub fn allocate(&mut self, shape_id: u32, field_count: usize) -> ObjectRef {
        let obj = HeapObject {
            shape_id,
            flags: 0,
            aux: 0,
            fields: vec![Value::Undefined; field_count],
        };
        let idx = self.objects.len();
        self.objects.push(obj);
        ObjectRef(idx)
    }

    /// Fallible allocation for guest-controlled, potentially large objects.
    pub fn try_allocate(&mut self, shape_id: u32, field_count: usize) -> Result<ObjectRef, String> {
        let mut fields = Vec::new();
        fields.try_reserve_exact(field_count).map_err(|_| "RangeError: object allocation failed".to_owned())?;
        self.objects.try_reserve(1).map_err(|_| "RangeError: heap allocation failed".to_owned())?;
        fields.resize(field_count, Value::Undefined);
        let idx = self.objects.len();
        self.objects.push(HeapObject { shape_id, flags: 0, aux: 0, fields });
        Ok(ObjectRef(idx))
    }

    pub(crate) fn allocate_fields(&mut self,shape_id:u32,fields:Vec<Value>)->ObjectRef{
        let idx=self.objects.len();
        self.objects.push(HeapObject{shape_id,flags:0,aux:0,fields});
        ObjectRef(idx)
    }

    pub fn get(&self, obj: ObjectRef) -> &HeapObject {
        &self.objects[obj.0]
    }

    pub fn get_mut(&mut self, obj: ObjectRef) -> &mut HeapObject {
        &mut self.objects[obj.0]
    }

    /// Read a boxed primitive from this heap only. ObjectRef is an arena
    /// index, not a globally unique object identity; consulting a global
    /// index-keyed cache before this check can read another isolate's value.
    pub(crate) fn wrapped_primitive(&self, obj: ObjectRef) -> Option<Value> {
        let h = self.objects.get(obj.0)?;
        let shape = self.get_shape(h.shape_id)?;
        if !matches!(shape.name.as_str(),
            "StringObj" | "NumberObj" | "BooleanObj" | "SymbolObj" | "BigIntObj") {
            return None;
        }
        let idx = shape.field_names.iter().position(|n| n == "«prim»")?;
        h.fields.get(idx).cloned()
    }

    /// Only arrays whose logical length differs from the dense prefix need
    /// an override. Sparse descriptors share the ordered property sidecar.
    pub fn array_length_override(&self,o:ObjectRef)->Option<usize>{
        if self.get(o).flags&crate::runtime::object::ARRAY_LENGTH_OVERRIDE==0{return None;}
        self.array_logical_lengths.get(&o.0).copied()
    }
    pub fn array_length(&self,o:ObjectRef)->usize{
        self.array_length_override(o).unwrap_or_else(||self.get(o).fields.len())
    }
    pub fn set_array_logical_length(&mut self,o:ObjectRef,len:usize){
        if len==self.get(o).fields.len(){self.clear_array_logical_length(o);}
        else{
            self.array_logical_lengths.insert(o.0,len);
            self.get_mut(o).flags|=crate::runtime::object::ARRAY_LENGTH_OVERRIDE;
        }
    }
    pub fn clear_array_logical_length(&mut self,o:ObjectRef){
        self.array_logical_lengths.remove(&o.0);
        self.get_mut(o).flags&=!crate::runtime::object::ARRAY_LENGTH_OVERRIDE;
    }
    // Named array properties retain insertion order and never occupy dense slots.
    pub fn array_named(&self,o:ObjectRef)->Option<&[(String,crate::runtime::object::PropertyDesc)]>{
        if self.get(o).flags&crate::runtime::object::ARRAY_NAMED_PROPERTIES==0{return None;}
        self.array_named.get(&o.0).map(Vec::as_slice)
    }
    pub fn array_named_property(&self,o:ObjectRef,key:&str)->Option<&crate::runtime::object::PropertyDesc>{
        self.array_named(o)?.iter().find(|(k,_)|k==key).map(|(_,d)|d)
    }
    pub fn set_array_named_property(&mut self,o:ObjectRef,key:String,d:crate::runtime::object::PropertyDesc){
        self.get_mut(o).flags|=crate::runtime::object::ARRAY_NAMED_PROPERTIES;
        let entries=self.array_named.entry(o.0).or_default();
        if let Some((_,old))=entries.iter_mut().find(|(k,_)|k==&key){*old=d;}
        else{entries.push((key,d));}
    }
    pub fn remove_array_named_property(&mut self,o:ObjectRef,key:&str){
        if let Some(entries)=self.array_named.get_mut(&o.0){
            entries.retain(|(k,_)|k!=key);
            if entries.is_empty(){self.clear_array_named(o);}
        }
    }
    pub fn clear_array_named(&mut self,o:ObjectRef){
        self.array_named.remove(&o.0);
        self.get_mut(o).flags&=!crate::runtime::object::ARRAY_NAMED_PROPERTIES;
    }
    pub fn indexed_accessor(&self,o:ObjectRef,i:usize)->Option<&IndexedAccessor>{
        self.indexed_accessors.get(&o.0)?.get(&i)
    }
    pub fn indexed_accessors(&self,o:ObjectRef)->Option<&std::collections::BTreeMap<usize,IndexedAccessor>>{
        self.indexed_accessors.get(&o.0)
    }
    pub fn set_indexed_accessor(&mut self,o:ObjectRef,i:usize,pair:IndexedAccessor){
        self.indexed_accessors.entry(o.0).or_default().insert(i,pair);
    }
    pub fn remove_indexed_accessor(&mut self,o:ObjectRef,i:usize){
        if let Some(m)=self.indexed_accessors.get_mut(&o.0){
            m.remove(&i);
            if m.is_empty(){self.indexed_accessors.remove(&o.0);}
        }
    }
    pub fn clear_indexed_accessors(&mut self,o:ObjectRef){
        self.indexed_accessors.remove(&o.0);
    }

    pub fn arguments_map(&self, o: ObjectRef) -> Option<&MappedArguments> {
        self.arguments_maps.get(&o.0)
    }
    pub fn set_arguments_map(&mut self, o: ObjectRef, map: MappedArguments) {
        if !map.names.is_empty() { self.arguments_maps.insert(o.0, map); }
    }
    pub fn clear_arguments_map(&mut self, o: ObjectRef) {
        self.arguments_maps.remove(&o.0);
    }
    fn mapped_argument_slot(&self, o: ObjectRef, key: &str) -> Option<(ObjectRef, usize)> {
        let map = self.arguments_map(o)?;
        let name = map.names.get(&crate::runtime::property_key::canonical_index(key)?)?;
        let env = self.objects.get(map.env.0)?;
        let slot = self.get_shape(env.shape_id)?.field_names.iter().position(|n| n == name)?;
        Some((map.env, slot))
    }
    pub fn mapped_argument_value(&self, o: ObjectRef, key: &str) -> Option<Value> {
        let (env, slot) = self.mapped_argument_slot(o, key)?;
        self.objects.get(env.0)?.fields.get(slot).cloned()
    }
    pub fn set_mapped_argument_value(&mut self, o: ObjectRef, key: &str, value: &Value) {
        if let Some((env, slot)) = self.mapped_argument_slot(o, key) {
            if let Some(v) = self.objects.get_mut(env.0).and_then(|h| h.fields.get_mut(slot)) {
                *v = value.clone();
            }
        }
    }
    pub fn unmap_argument(&mut self, o: ObjectRef, key: &str) {
        if let Some(map) = self.arguments_maps.get_mut(&o.0) {
            if let Some(i) = crate::runtime::property_key::canonical_index(key) { map.names.remove(&i); }
            if map.names.is_empty() { self.arguments_maps.remove(&o.0); }
        }
    }

    pub fn create_shape(
        &mut self,
        name: String,
        field_names: Vec<String>,
        field_types: Vec<Type>,
        flags: u16,
        elem_kind: ElemKind,
    ) -> u32 {
        // Only immutable descriptor contents participate in interning.
        // Hash equality is never accepted as descriptor equality.
        const INDEX_THRESHOLD: usize = 16;
        // Keep the common small-table path identical to linear interning:
        // it never computes a digest or examines the hash table.
        if self.shapes.len() < INDEX_THRESHOLD {
            if let Some(existing) = self.shapes.iter().find(|s| {
                s.name == name && s.field_names == field_names
                    && s.field_types == field_types && s.flags == flags
                    && s.elem_kind == elem_kind
            }) {
                return existing.id;
            }
            let id = self.next_shape_id;
            self.next_shape_id = id.checked_add(1).expect("semantic shape IDs exhausted");
            self.shapes.push(Shape { id, name, field_names, field_types, flags, elem_kind });
            return id;
        }
        self.create_shape_indexed(name, field_names, field_types, flags, elem_kind)
    }

    #[inline(never)]
    fn create_shape_indexed(
        &mut self,
        name: String,
        field_names: Vec<String>,
        field_types: Vec<Type>,
        flags: u16,
        elem_kind: ElemKind,
    ) -> u32 {
        if self.shape_index.is_none() {
            let mut index = HashMap::with_capacity(self.shapes.len());
            for shape in &self.shapes {
                let digest = index.hasher().hash_one((
                    &shape.name, &shape.field_names, &shape.field_types,
                    shape.flags, shape.elem_kind,
                ));
                index.entry(digest).or_insert(shape.id);
            }
            self.shape_index = Some(index);
        }
        let matches = |s: &Shape| {
            s.name == name
                && s.field_names == field_names
                && s.field_types == field_types
                && s.flags == flags
                && s.elem_kind == elem_kind
        };
        let digest = self.shape_index.as_ref().map(|index| {
            index.hasher().hash_one((&name, &field_names, &field_types, flags, elem_kind))
        });
        let existing = match (self.shape_index.as_ref(), digest) {
            (Some(index), Some(digest)) => match index.get(&digest) {
                None => None,
                Some(&id) => match self.get_shape(id) {
                    Some(s) if matches(s) => Some(s),
                    // An unrelated descriptor with the same hash must not
                    // alias this shape; search for full equality instead.
                    _ => self.shapes.iter().find(|s| matches(s)),
                },
            },
            _ => self.shapes.iter().find(|s| matches(s)),
        };
        if let Some(existing) = existing {
            return existing.id;
        }
        let id = self.next_shape_id;
        self.next_shape_id = id.checked_add(1).expect("semantic shape IDs exhausted");
        self.shapes.push(Shape { id, name, field_names, field_types, flags, elem_kind });
        if let (Some(index), Some(digest)) = (&mut self.shape_index, digest) {
            index.entry(digest).or_insert(id);
        }
        id
    }

    /// Shape transition: derive `shape_id` plus one new field `name`.
    ///
    /// This is the hidden-class transition that makes JavaScript objects
    /// extensible. The derived shape keeps the parent's fields in order and
    /// appends the new one, so an object that grows `a` then `b` lands on the
    /// same shape as a literal `{a, b}` — which is what lets the static paths
    /// (SSA lowering, ICs) still recognise it. Returns the new shape id.
    /// Transition an existing object to a new shape without changing
    /// its ObjectRef, property values, prototype, or identity metadata.
    pub fn transition_shape(
        &mut self,
        object: ObjectRef,
        new_shape: u32,
        additional_slots: usize,
    ) {
        let obj = self.get_mut(object);
        obj.shape_id = new_shape;
        let new_len = obj.fields.len() + additional_slots;
        obj.fields.resize(new_len, Value::Undefined);
    }

    pub fn extend_shape(&mut self, shape_id: u32, name: &str) -> u32 {
        let Some(parent) = self.get_shape(shape_id).cloned() else {
            // Unknown parent: start a fresh shape with just this field.
            return self.create_shape(
                "Object".to_string(),
                vec![name.to_string()],
                vec![],
                0,
                ElemKind::PackedObject,
            );
        };
        let mut field_names = parent.field_names;
        field_names.push(name.to_string());
        let mut field_types = parent.field_types;
        field_types.push(Type::JxValue);
        self.create_shape(parent.name, field_names, field_types, parent.flags, parent.elem_kind)
    }

    pub fn get_shape(&self, id: u32) -> Option<&Shape> {
        // Shapes are handed out densely from 1 — `create_shape` (which
        // `extend_shape` delegates to) pushes in id order — so the id indexes
        // the vector directly. The linear scan this replaces is O(shapes),
        // and a loop body that builds an array literal per iteration creates
        // a shape per iteration, so every element read paid for all of them.
        if id == 0 {
            return None;
        }
        let idx = (id - 1) as usize;
        match self.shapes.get(idx) {
            Some(s) if s.id == id => Some(s),
            _ => self.shapes.iter().find(|s| s.id == id),
        }
    }

    pub(crate) fn try_reserve_objects(&mut self, additional: usize) -> Result<(), std::collections::TryReserveError> {
        self.objects.try_reserve(additional)
    }

    pub fn object_count(&self) -> usize {
        self.objects.len()
    }

    /// Collection scheduling is isolate-local, not process-global.
    #[inline]
    pub(crate) fn collection_due(&self) -> bool {
        self.objects.len() >= self.collection_threshold
    }

    pub(crate) fn reset_collection_budget(&mut self) {
        self.collection_threshold = self.objects.len()
            .max(FIRST_COLLECTION_AT).saturating_mul(2);
    }

    #[cfg(test)]
    pub(crate) fn set_collection_threshold_for_test(&mut self, threshold: usize) {
        self.collection_threshold = threshold;
    }

    pub fn shape_count(&self) -> usize {
        self.shapes.len()
    }
}


impl Heap {
    /// Mark the object graph from backend-supplied roots. The runtime owns
    /// traversal of heap fields and sidecar edges; the execution backend owns
    /// stack, continuation, and host roots.
    pub(crate) fn mark_reachable(&self, roots: &[ObjectRef]) -> Vec<bool> {
        let n = self.object_count();
        let mut live = vec![false; n];
        let mut work = roots.to_vec();
        while let Some(r) = work.pop() {
            if r.0 >= n || live[r.0] {
                continue;
            }
            live[r.0] = true;
            let mut visit = |o| work.push(o);
            self.visit_object_edges(r, &mut visit);
        }
        live
    }

    /// Enumerate the strong heap edges owned by one object, independent of
    /// execution frames. All representations of a stored reference must use
    /// this routine when adding a new collector.
    fn visit_object_edges(&self, r: ObjectRef, visit: &mut impl FnMut(ObjectRef)) {
        let obj = self.get(r);
        for field in &obj.fields {
            field.visit_object_refs(visit);
        }
        if let Some(entries) = self.array_named(r) {
            for (_, descriptor) in entries {
                for value in [&descriptor.value, &descriptor.get, &descriptor.set].into_iter().flatten() {
                    value.visit_object_refs(visit);
                }
            }
        }
        if let Some(pairs) = self.indexed_accessors(r) {
            for pair in pairs.values() {
                pair.get.visit_object_refs(visit);
                pair.set.visit_object_refs(visit);
            }
        }
        if let Some(map) = self.arguments_map(r) {
            visit(map.env);
        }
        if let Some(proto) = crate::runtime::object::proto_of(obj) {
            visit(proto);
        }
    }

    /// Release dead field buffers and sidecars without changing object IDs.
    pub(crate) fn sweep_dead_fields(&mut self, live: &[bool]) -> usize {
        let mut freed = 0;
        for i in 0..self.object_count() {
            if live.get(i).copied().unwrap_or(false) {
                continue;
            }
            let r = ObjectRef(i);
            let obj = self.get_mut(r);
            freed += obj.fields.capacity();
            obj.fields = Vec::new();
            self.clear_indexed_accessors(r);
            self.clear_array_named(r);
            self.clear_array_logical_length(r);
            self.clear_arguments_map(r);
        }
        freed
    }

    /// Build a compacted heap and a complete old-to-new object-index map.
    /// Keep the original heap unchanged if a root or edge cannot be remapped.
    /// The backend must remap all external roots before installing the result.
    pub(crate) fn compact_live(
        &self,
        live: &[bool],
        roots: &[ObjectRef],
    ) -> Option<(Self, Vec<usize>)> {
        use crate::runtime::object::{proto_of, set_proto_link};
        let n = self.object_count();
        if live.len() != n || roots.iter().any(|r| r.0 >= n || !live[r.0]) {
            return None;
        }
        let mut fresh = Self::new();
        // Shape descriptors are immutable and their IDs stay stable. Copy
        // them directly instead of replaying interning on every collection.
        fresh.shapes = self.shapes.clone();
        fresh.next_shape_id = self.next_shape_id;
        fresh.shape_index = self.shape_index.clone();
        fresh.collection_threshold = self.collection_threshold;
        let mut remap = vec![usize::MAX; n];
        let live_count = live.iter().filter(|&&b| b).count();
        fresh.try_reserve_objects(live_count).ok()?;
        // Establish every destination index before remapping values.
        for (i, &keep) in live.iter().enumerate() {
            if keep {
                remap[i] = fresh.allocate(self.get(ObjectRef(i)).shape_id, 0).0;
            }
        }
        for (i, &keep) in live.iter().enumerate() {
            if !keep {
                continue;
            }
            let source = ObjectRef(i);
            let target = ObjectRef(remap[i]);
            let src = self.get(source);
            let mut fields = src.fields.clone();
            for field in &mut fields {
                if !field.remap_object_refs(&remap) {
                    return None;
                }
            }
            let proto = match proto_of(src) {
                Some(p) => {
                    let next = *remap.get(p.0)?;
                    if next == usize::MAX { return None; }
                    Some(ObjectRef(next))
                }
                None => None,
            };
            let dst = fresh.get_mut(target);
            dst.fields = fields;
            dst.flags = src.flags;
            set_proto_link(dst, proto);
            if let Some(len) = self.array_length_override(source) {
                fresh.set_array_logical_length(target, len);
            }
            if let Some(entries) = self.array_named(source) {
                for (key, descriptor) in entries {
                    let mut d = descriptor.clone();
                    for value in [&mut d.value, &mut d.get, &mut d.set].into_iter().flatten() {
                        if !value.remap_object_refs(&remap) {
                            return None;
                        }
                    }
                    fresh.set_array_named_property(target, key.clone(), d);
                }
            }
            if let Some(map) = self.arguments_map(source) {
                let mut map = map.clone();
                let next = *remap.get(map.env.0)?;
                if next == usize::MAX { return None; }
                map.env = ObjectRef(next);
                fresh.set_arguments_map(target, map);
            }
            if let Some(pairs) = self.indexed_accessors(source) {
                for (&index, pair) in pairs {
                    let mut pair = pair.clone();
                    if !pair.get.remap_object_refs(&remap) || !pair.set.remap_object_refs(&remap) {
                        return None;
                    }
                    fresh.set_indexed_accessor(target, index, pair);
                }
            }
        }
        Some((fresh, remap))
    }
}

#[cfg(test)]
mod canonical_collection_tests {
    use super::*;
    use crate::runtime::object::{PropertyDesc, proto_of, set_proto_link};

    #[test]
    fn canonical_heap_traces_and_compacts_all_owned_edges() {
        let mut heap = Heap::new();
        let shape = heap.create_shape("Object".into(), vec!["x".into()], vec![Type::JxValue], 0, ElemKind::PackedObject);
        let dead = heap.allocate(shape, 1);
        let root = heap.allocate(shape, 1);
        let field = heap.allocate(shape, 1);
        let proto = heap.allocate(shape, 0);
        let named = heap.allocate(shape, 0);
        let getter = heap.allocate(shape, 0);
        let setter = heap.allocate(shape, 0);
        let env = heap.allocate(shape, 1);
        heap.get_mut(root).fields[0] = Value::BuiltinMethod {
            receiver: Box::new(Value::Object(field)), method: "test".into(),
        };
        heap.get_mut(field).fields[0] = Value::Object(root);
        set_proto_link(heap.get_mut(root), Some(proto));
        heap.set_array_logical_length(root, 12);
        heap.set_array_named_property(root, "named".into(), PropertyDesc {
            value: Some(Value::Object(named)), ..Default::default()
        });
        heap.set_indexed_accessor(root, 3, IndexedAccessor {
            get: Value::Object(getter), set: Value::Object(setter),
        });
        heap.set_arguments_map(root, MappedArguments {
            env, names: [(0, "x".to_owned())].into_iter().collect(),
        });
        heap.get_mut(env).fields[0] = Value::Int(7);
        let live = heap.mark_reachable(&[root]);
        assert_eq!(live.iter().filter(|&&b| b).count(), 7);
        assert!(!live[dead.0]);
        let (fresh, remap) = heap.compact_live(&live, &[root]).expect("valid graph");
        let moved = |o: ObjectRef| ObjectRef(remap[o.0]);
        let new_root = moved(root);
        assert_eq!(fresh.object_count(), 7);
        assert_eq!(fresh.shape_count(), heap.shape_count());
        assert_eq!(fresh.get(new_root).shape_id, shape);
        assert_eq!(fresh.get_shape(shape).unwrap().field_names, vec!["x"]);
        assert_eq!(fresh.get(new_root).fields[0], Value::BuiltinMethod {
            receiver: Box::new(Value::Object(moved(field))), method: "test".into(),
        });
        assert_eq!(fresh.get(moved(field)).fields[0], Value::Object(new_root));
        assert_eq!(proto_of(fresh.get(new_root)), Some(moved(proto)));
        assert_eq!(fresh.array_length(new_root), 12);
        assert_eq!(fresh.array_named_property(new_root, "named").unwrap().value,
                   Some(Value::Object(moved(named))));
        let pair = fresh.indexed_accessor(new_root, 3).unwrap();
        assert_eq!(pair.get, Value::Object(moved(getter)));
        assert_eq!(pair.set, Value::Object(moved(setter)));
        assert_eq!(fresh.arguments_map(new_root).unwrap().env, moved(env));
        assert_eq!(fresh.mapped_argument_value(new_root, "0"), Some(Value::Int(7)));
        assert_eq!(heap.object_count(), 8, "source is unchanged");
    }

    #[test]
    fn shape_interner_preserves_descriptor_identity_after_compaction() {
        let mut heap = Heap::new();
        let intern = |h: &mut Heap, i: usize| h.create_shape(
            "Object".into(), vec![format!("key{i}")], vec![Type::JxValue],
            0, ElemKind::PackedObject,
        );
        for i in 0..48 {
            assert_eq!(intern(&mut heap, i), i as u32 + 1);
        }
        assert!(heap.shape_index.is_some());
        for i in (0..48).rev() {
            assert_eq!(intern(&mut heap, i), i as u32 + 1);
        }
        let distinct = heap.create_shape(
            "Object".into(), vec!["key0".into()], vec![Type::Bool],
            0, ElemKind::PackedObject,
        );
        assert_eq!(distinct, 49);
        let different_flags = heap.create_shape(
            "Object".into(), vec!["key0".into()], vec![Type::JxValue],
            1, ElemKind::PackedObject,
        );
        assert_eq!(different_flags, 50);
        let root = heap.allocate(1, 1);
        let live = heap.mark_reachable(&[root]);
        let (mut fresh, _) = heap.compact_live(&live, &[root]).unwrap();
        assert_eq!(fresh.shape_count(), 50);
        assert_eq!(intern(&mut fresh, 47), 48);
        assert_eq!(intern(&mut fresh, 0), 1);
        assert_eq!(intern(&mut fresh, 48), 51);
        assert_eq!(fresh.extend_shape(1, "other"), 52);
        assert_eq!(fresh.extend_shape(1, "other"), 52);
    }

    #[test]
    fn deep_builtin_receiver_roots_are_iterative_and_relocatable() {
        // This deliberately exceeds the recursion depth considered safe for
        // root walkers; dismantle it iteratively to avoid recursive Drop.
        let mut v = Value::Object(ObjectRef(3));
        for _ in 0..20_000 {
            v = Value::BuiltinMethod { receiver: Box::new(v), method: String::new() };
        }
        let mut seen = Vec::new();
        v.visit_object_refs(&mut |o| seen.push(o));
        assert_eq!(seen, vec![ObjectRef(3)]);
        let remap = [usize::MAX, usize::MAX, usize::MAX, 9];
        assert!(v.remap_object_refs(&remap));
        seen.clear();
        v.visit_object_refs(&mut |o| seen.push(o));
        assert_eq!(seen, vec![ObjectRef(9)]);
        // A dead target must not be rewritten to the invalid sentinel.
        assert!(!v.remap_object_refs(&remap));
        while let Value::BuiltinMethod { receiver, .. } = &mut v {
            v = std::mem::replace(receiver.as_mut(), Value::Undefined);
        }
        assert_eq!(v, Value::Object(ObjectRef(9)));
    }

    #[test]
    fn wrapper_primitive_is_owned_by_its_heap_not_object_index() {
        let mut first = Heap::new();
        let boxed = first.create_shape(
            "NumberObj".into(), vec!["«prim»".into()], vec![], 0, ElemKind::PackedObject
        );
        let one = first.allocate(boxed, 1);
        first.get_mut(one).fields[0] = Value::Int(17);

        let mut other = Heap::new();
        let plain = other.create_shape(
            "Object".into(), vec!["«prim»".into()], vec![], 0, ElemKind::PackedObject
        );
        let same_index = other.allocate(plain, 1);
        other.get_mut(same_index).fields[0] = Value::Int(99);
        assert_eq!(one.0, same_index.0);
        assert_eq!(first.wrapped_primitive(one), Some(Value::Int(17)));
        assert_eq!(other.wrapped_primitive(same_index), None);
        assert_eq!(first.wrapped_primitive(ObjectRef(5)), None);

        let second_box = other.create_shape(
            "BooleanObj".into(), vec!["«prim»".into()], vec![], 0, ElemKind::PackedObject
        );
        let another = other.allocate(second_box, 1);
        other.get_mut(another).fields[0] = Value::Bool(false);
        assert_eq!(other.wrapped_primitive(another), Some(Value::Bool(false)));
        let live = first.mark_reachable(&[one]);
        let (compacted, remap) = first.compact_live(&live, &[one]).unwrap();
        assert_eq!(compacted.wrapped_primitive(ObjectRef(remap[one.0])), Some(Value::Int(17)));
    }

    #[test]
    fn collection_budget_is_local_and_survives_compaction() {
        let mut a = Heap::new();
        let mut b = Heap::new();
        a.set_collection_threshold_for_test(1);
        b.set_collection_threshold_for_test(2);
        let root_a = a.allocate(0, 0);
        b.allocate(0, 0);
        assert!(a.collection_due());
        assert!(!b.collection_due());
        let live = a.mark_reachable(&[root_a]);
        let (mut fresh, _) = a.compact_live(&live, &[root_a]).unwrap();
        assert!(fresh.collection_due());
        fresh.reset_collection_budget();
        assert!(!fresh.collection_due());
        b.allocate(0, 0);
        assert!(b.collection_due());
        assert!(a.collection_due());
    }

    #[test]
    fn seeded_heap_graphs_match_independent_reachability_oracle() {
        use std::collections::VecDeque;
        fn next(seed: &mut u64) -> u64 {
            // Deterministic, noncryptographic generator; the seed is fixed so
            // a failing graph is reproducible without a fuzzing harness.
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            *seed
        }
        fn scan(value: &Value, to: &mut VecDeque<usize>) {
            let mut v = value;
            loop {
                match v {
                    Value::Object(r) => { to.push_back(r.0); return; }
                    Value::BuiltinMethod { receiver, .. } => v = receiver,
                    _ => return,
                }
            }
        }
        for &count in &[8usize, 32, 128] {
            for seed_no in 1..=12u64 {
                let mut seed = seed_no.wrapping_mul(0x9e3779b97f4a7c15);
                let mut heap = Heap::new();
                let shape = heap.create_shape(
                    "FuzzNode".into(), vec!["x".into(), "y".into(), "z".into()],
                    vec![Type::JxValue; 3], 0, ElemKind::PackedObject,
                );
                let objects: Vec<ObjectRef> = (0..count).map(|_| heap.allocate(shape, 3)).collect();
                for &o in &objects {
                    let child = objects[next(&mut seed) as usize % count];
                    let other = objects[next(&mut seed) as usize % count];
                    heap.get_mut(o).fields[0] = Value::Object(child);
                    heap.get_mut(o).fields[1] = Value::BuiltinMethod {
                        receiver: Box::new(Value::Object(other)), method: "m".into(),
                    };
                    heap.get_mut(o).fields[2] = Value::Int(o.0 as i32);
                    if next(&mut seed) % 3 == 0 {
                        heap.set_array_named_property(o, "owned".into(), PropertyDesc {
                            value: Some(Value::Object(objects[next(&mut seed) as usize % count])),
                            get: Some(Value::Object(objects[next(&mut seed) as usize % count])),
                            ..Default::default()
                        });
                    }
                    if next(&mut seed) % 4 == 0 {
                        heap.set_indexed_accessor(o, 0, IndexedAccessor {
                            get: Value::Object(objects[next(&mut seed) as usize % count]),
                            set: Value::Object(objects[next(&mut seed) as usize % count]),
                        });
                    }
                    if next(&mut seed) % 5 == 0 {
                        heap.set_arguments_map(o, MappedArguments {
                            env: objects[next(&mut seed) as usize % count],
                            names: [(0, "x".to_owned())].into_iter().collect(),
                        });
                    }
                    if next(&mut seed) % 7 == 0 {
                        // GC is required to survive cycles, even though a JS
                        // [[SetPrototypeOf]] operation would reject one.
                        let p = objects[next(&mut seed) as usize % count];
                        set_proto_link(heap.get_mut(o), Some(p));
                    }
                }
                let roots = [
                    objects[next(&mut seed) as usize % count],
                    objects[next(&mut seed) as usize % count],
                ];
                let mut oracle = vec![false; count];
                let mut queue: VecDeque<usize> = roots.iter().map(|r| r.0).collect();
                while let Some(i) = queue.pop_front() {
                    if oracle[i] { continue; }
                    oracle[i] = true;
                    let o = ObjectRef(i);
                    let obj = heap.get(o);
                    for v in &obj.fields { scan(v, &mut queue); }
                    if let Some(props) = heap.array_named(o) {
                        for (_, d) in props {
                            for v in [&d.value, &d.get, &d.set].into_iter().flatten() {
                                scan(v, &mut queue);
                            }
                        }
                    }
                    if let Some(pairs) = heap.indexed_accessors(o) {
                        for pair in pairs.values() {
                            scan(&pair.get, &mut queue);
                            scan(&pair.set, &mut queue);
                        }
                    }
                    if let Some(m) = heap.arguments_map(o) {
                        queue.push_back(m.env.0);
                    }
                    if let Some(p) = proto_of(obj) {
                        queue.push_back(p.0);
                    }
                }
                let live = heap.mark_reachable(&roots);
                assert_eq!(live, oracle, "seed {seed_no}, count {count}");
                let (fresh, remap) = heap.compact_live(&live, &roots)
                    .unwrap_or_else(|| panic!("compaction failed: seed {seed_no}, count {count}"));
                let nlive = live.iter().filter(|&&b| b).count();
                assert_eq!(fresh.object_count(), nlive);
                assert_eq!(fresh.shape_count(), heap.shape_count());
                let moved_roots: Vec<ObjectRef> = roots.iter().map(|r| ObjectRef(remap[r.0])).collect();
                let fresh_live = fresh.mark_reachable(&moved_roots);
                assert!(fresh_live.iter().all(|&b| b), "lost root edge after compaction");
                for (old, &was_live) in oracle.iter().enumerate() {
                    if !was_live {
                        assert_eq!(remap[old], usize::MAX);
                    } else {
                        let dst = fresh.get(ObjectRef(remap[old]));
                        assert_eq!(dst.shape_id, shape);
                        assert_eq!(dst.fields[2], Value::Int(old as i32));
                    }
                }
            }
        }
    }

    #[test]
    fn canonical_sweep_preserves_live_data_and_shape_ids() {
        let mut heap = Heap::new();
        let shape = heap.create_shape("Object".into(), vec![], vec![], 0, ElemKind::PackedObject);
        let dead = heap.allocate(shape, 4);
        let root = heap.allocate(shape, 1);
        heap.get_mut(root).fields[0] = Value::String("live".into());
        let live = heap.mark_reachable(&[root]);
        assert_eq!(heap.sweep_dead_fields(&live), 4);
        assert!(heap.get(dead).fields.is_empty());
        assert_eq!(heap.get(root).fields[0], Value::String("live".into()));
        assert_eq!(heap.get(root).shape_id, shape);
        assert_eq!(heap.object_count(), 2);
    }
}
