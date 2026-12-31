//! Map.groupBy and Object.groupBy use VM-suspended guest callbacks and the canonical
//! collection heap. The input IteratorRecord is closed on callback throws.
use crate::reference::interpreter::Value;
use crate::runtime::value::Heap;
use crate::vm::bytecode::BytecodeModule;
use crate::vm::ops_async::BuiltinOutcome;
use crate::vm::ops_classes::{CollectionCallback,PropOutcome};
use crate::vm::helpers::{heap_get,heap_get_mut};
use crate::vm::interpreter::Interpreter;

/// A key's hash, consistent with the SameValueZero relation the grouping
/// itself uses, or `None` when no such hash is available.
///
/// `coll_hash_heap` is the engine's canonical collection hash: `key_hash` for
/// every primitive plus the object's **relocation-safe** `Heap::identity_hash`
/// (a word stored in the object's own payload record, so a compacting
/// collection can move the object without losing the key). Its miss is a
/// proof of absence for every class it answers for.
///
/// BigInt primitives are the one class it declines: they are equal by DIGITS,
/// not by identity, so `key_hash_heap` fails closed on them. Their digits are
/// a string, and the engine's own equality (`helpers::same_value_heap`) is
/// exactly string equality of that string, so hashing the digits is a
/// refinement of the same relation — equal keys still hash equal, and a
/// bucket miss stays authoritative. Without this branch a BigInt-keyed
/// `groupBy` would keep the linear scan (and its O(n^2)).
fn group_key_hash(heap:&Heap,key:&Value)->Option<u64>{
    if let Some(digits)=crate::vm::helpers::bigint_digits(heap,key){
        use std::hash::Hasher;
        let mut h=crate::vm::fast_hash::FxHasher::default();
        // Domain tag 0x9: disjoint from every tag in `key_hash`/`key_hash_heap`.
        h.write_u64(0x9);
        h.write(digits.as_bytes());
        return Some(mix_key_hash(h.finish()));
    }
    crate::vm::ops_set_algebra::coll_hash_heap(heap,key)
}

/// Final avalanche for a hash this module built itself, so it distributes
/// like the mixed hashes `coll_hash_heap` returns.
#[inline]
fn mix_key_hash(mut x:u64)->u64{
    x^=x>>33;x=x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x^=x>>33;x=x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x^(x>>33)
}

/// Insertion-ordered index over the group keys, so recording one item is
/// amortised O(1) instead of a scan of every group seen so far.
///
/// The index stores **positions only** — never a `Value` — so it needs no GC
/// roots and stays valid across allocation; `groups` remains the single owner
/// of every key and item and the single source of first-seen order.
///
/// Fail-closed: a key whose hash is unavailable is never placed in the table,
/// and is found by the exact SameValueZero scan (`unhashable`, normally
/// empty). A lookup that cannot hash its own key scans `groups` itself. A
/// table miss is therefore only ever trusted for a key that hashed, whose
/// equal partner provably hashes to the same bucket.
#[derive(Clone,Debug,Default)]
pub struct GroupKeyIndex{
    /// Open-addressed table of `group position + 1` (0 = empty).
    table:Vec<u32>,
    mask:usize,
    /// Hash of each group key, parallel to `groups`; meaningful only where
    /// `hashed[pos]` is true.
    hashes:Vec<u64>,
    hashed:Vec<bool>,
    /// Positions whose key could not be hashed (or whose position the `u32`
    /// table cannot encode): matched by exact scan only.
    unhashable:Vec<usize>,
}

impl GroupKeyIndex{
    /// The group holding a SameValueZero-equal key, if any.
    fn find(&self,heap:&Heap,groups:&[(Value,Vec<Value>)],key:&Value,h:Option<u64>)->Option<usize>{
        match h{
            Some(h)=>{
                if !self.table.is_empty(){
                    let mut slot=(h as usize)&self.mask;
                    while self.table[slot]!=0{
                        let pos=(self.table[slot]-1) as usize;
                        if self.hashes[pos]==h
                            && crate::runtime::collections::same_value_zero(heap,&groups[pos].0,key)
                        {
                            return Some(pos);
                        }
                        slot=(slot+1)&self.mask;
                    }
                }
                self.scan_unhashable(heap,groups,key)
            }
            // No hash for this key: the only sound answer is the exact scan.
            None=>(0..groups.len())
                .find(|&pos|crate::runtime::collections::same_value_zero(heap,&groups[pos].0,key)),
        }
    }
    fn scan_unhashable(&self,heap:&Heap,groups:&[(Value,Vec<Value>)],key:&Value)->Option<usize>{
        self.unhashable.iter()
            .find(|&&p|crate::runtime::collections::same_value_zero(heap,&groups[p].0,key))
            .copied()
    }
    /// Record that `groups[pos]` was just appended with key hash `h`.
    fn push(&mut self,h:Option<u64>,pos:usize){
        debug_assert_eq!(self.hashes.len(),pos);
        match h{
            Some(h) if pos<u32::MAX as usize=>{
                if self.table.is_empty(){
                    self.table=vec![0u32;16];
                    self.mask=15;
                }else if (pos+1)*2>self.table.len(){
                    // Rehash the positions recorded so far — this one is not
                    // in `hashes` yet, so `grow` cannot place it twice.
                    self.grow();
                }
                self.hashes.push(h);
                self.hashed.push(true);
                self.place(h,pos);
            }
            // Unhashable, or a position the `u32` table cannot encode: keep
            // it on the exact scan rather than truncate it into a wrong
            // bucket (a truncated position could name another group).
            _=>{
                self.hashes.push(0);
                self.hashed.push(false);
                self.unhashable.push(pos);
            }
        }
    }
    fn place(&mut self,h:u64,pos:usize){
        let mut slot=(h as usize)&self.mask;
        while self.table[slot]!=0{slot=(slot+1)&self.mask;}
        self.table[slot]=pos as u32+1;
    }
    fn grow(&mut self){
        // `hashes.len()` is the number of entries placed so far; size for one
        // more and keep the table at most half full, so probing always
        // terminates on an empty slot.
        let want=((self.hashes.len()+1)*2).max(16).next_power_of_two();
        self.table=vec![0u32;want];
        self.mask=want-1;
        for pos in 0..self.hashes.len(){
            if self.hashed[pos]{let h=self.hashes[pos];self.place(h,pos);}
        }
    }
}

#[derive(Clone,Debug)]
pub struct GroupByState{
    pub map:bool,
    pub items:Value,
    pub callback:Value,
    pub iterator:Value,
    pub next:Value,
    pub result:Value,
    pub current:Value,
    pub groups:Vec<(Value,Vec<Value>)>,
    /// Hash index over `groups` (positions only — no GC roots).
    pub keyidx:GroupKeyIndex,
    pub index:u64,
    pub phase:u8,
    pub pending_throw:Option<Value>,
}
impl GroupByState{
    pub fn visit_values(&self,mut f:impl FnMut(&Value)){
        for v in [&self.items,&self.callback,&self.iterator,&self.next,&self.result,&self.current]{f(v);}
        if let Some(v)=&self.pending_throw{f(v);}
        for (key,items) in &self.groups{
            f(key);
            for item in items{f(item);}
        }
    }
    pub fn visit_values_mut(&mut self,mut f:impl FnMut(&mut Value)){
        for v in [&mut self.items,&mut self.callback,&mut self.iterator,&mut self.next,&mut self.result,&mut self.current]{f(v);}
        if let Some(v)=&mut self.pending_throw{f(v);}
        for (key,items) in &mut self.groups{
            f(key);
            for item in items{f(item);}
        }
    }
}
impl Interpreter{
    pub(crate) fn vm_map_group_by_start(&mut self,module:&BytecodeModule,args:Vec<Value>)
        ->Result<BuiltinOutcome,String>{
        self.vm_group_by_start(module,args,true)
    }
    pub(crate) fn vm_object_group_by_start(&mut self,module:&BytecodeModule,args:Vec<Value>)
        ->Result<BuiltinOutcome,String>{
        self.vm_group_by_start(module,args,false)
    }
    fn vm_group_by_start(&mut self,module:&BytecodeModule,args:Vec<Value>,map:bool)
        ->Result<BuiltinOutcome,String>{
        let items=args.first().cloned().unwrap_or(Value::Undefined);
        let callback=args.get(1).cloned().unwrap_or(Value::Undefined);
        if matches!(items,Value::Null|Value::Undefined){
            return Err("TypeError: Map.groupBy requires iterable items".into());
        }
        if !self.reflect_callable(&callback){
            return Err("TypeError: Map.groupBy callback must be callable".into());
        }
        let state=GroupByState{
            map,items,callback,iterator:Value::Undefined,next:Value::Undefined,
            result:Value::Undefined,current:Value::Undefined,groups:Vec::new(),
            keyidx:GroupKeyIndex::default(),
            index:0,phase:0,pending_throw:None
        };
        self.vm_map_group_by_drive(module,state,None)
    }
    fn vm_group_by_pop(&mut self)->Result<GroupByState,String>{
        match self.frames.last_mut().and_then(|f|f.pending_collection.pop()){
            Some(CollectionCallback::GroupBy(s))=>Ok(s),
            _=>Err("Map.groupBy continuation absent".into())
        }
    }
    pub(crate) fn vm_group_by_begin_close(&mut self,module:&BytecodeModule,
        mut state:GroupByState,error:Value)->Result<BuiltinOutcome,String>{
        if state.pending_throw.is_none(){state.pending_throw=Some(error);}
        // IteratorStepValue errors do not close the iterator on their own,
        // but callbacks, output coercions, and index overflow do.
        state.phase=90;
        self.vm_map_group_by_drive(module,state,None)
    }
    /// Append the current item to the group named by `key`, creating the
    /// group on first sight. O(1) amortised: the group is found through
    /// `GroupKeyIndex` (SameValueZero-consistent hashing, object identity by
    /// the relocation-safe identity word, BigInts by digits), and `groups`
    /// keeps first-seen order because a new group is only ever pushed.
    fn vm_group_by_record(&mut self,state:&mut GroupByState,key:Value){
        let item=state.current.clone();
        let hash=group_key_hash(&self.heap,&key);
        match state.keyidx.find(&self.heap,&state.groups,&key,hash){
            Some(i)=>state.groups[i].1.push(item),
            None=>{
                let pos=state.groups.len();
                state.groups.push((key,vec![item]));
                state.keyidx.push(hash,pos);
            }
        }
        state.index+=1;state.phase=4;
    }
    fn vm_group_by_finish(&mut self,state:GroupByState)->Result<BuiltinOutcome,String>{
        if let Some(e)=state.pending_throw{return Ok(BuiltinOutcome::Raise(e));}
        if state.map{
            let map=self.vm_construct_map_set("Map",&[])?;
            for (key,values) in state.groups{
                let items=self.make_array_value(values);
                self.vm_map_method(map.clone(),"set",&[key,items])?;
            }
            return Ok(BuiltinOutcome::Direct(map));
        }
        // Object.groupBy's result is a mutable ordinary null-prototype
        // object, not a Map and not an object inheriting __proto__.
        let out=self.vm_new_object()?;
        self.vm_set_proto(out.clone(),Value::Null)?;
        if self.vm_group_by_build_object(&out,&state.groups)?{
            return Ok(BuiltinOutcome::Direct(out));
        }
        for (key,values) in state.groups{
            let grouped=self.make_array_value(values);
            self.vm_set_prop(out.clone(),key,grouped)?;
        }
        Ok(BuiltinOutcome::Direct(out))
    }

    /// Build the whole `Object.groupBy` result with ONE shape transition.
    ///
    /// The incremental path (`vm_set_prop` per group) copies the receiver's
    /// entire descriptor on every added property — `shape_transition_add`
    /// clones `field_names`/`field_types` and re-interns a new shape — so a
    /// result with N distinct keys costs O(N^2) name copies (20 000 groups:
    /// 234 s, measured). Nothing observes the object while it is being
    /// filled, so the same final descriptor can be built once and installed:
    /// the object ends with exactly the shape the incremental path would have
    /// produced (`shape+<last key>`, the receiver's flags and element kind,
    /// every field `dynamic_field_type()`, default attributes — no
    /// `property_attrs` entry is recorded, exactly as a plain write records
    /// none).
    ///
    /// Returns `Ok(false)` — before mutating anything — when a key is not an
    /// ordinary property name, in which case the caller replays the per-key
    /// path and produces the historical answer. An engine-internal `«…»` name
    /// is a define with recorded attributes and a private name is a brand
    /// check, so neither is a plain field append. Keys are already property
    /// keys (`ToPropertyKey` ran in the driver), so the name is their storage
    /// spelling — including the `@@symbol:<id>` spelling a Symbol key uses.
    fn vm_group_by_build_object(&mut self,out:&Value,groups:&[(Value,Vec<Value>)])
        ->Result<bool,String>{
        if groups.is_empty(){return Ok(true);}
        let mut seen:crate::vm::fast_hash::FxHashSet<&str>=crate::vm::fast_hash::FxHashSet::default();
        for (key,_) in groups{
            let Value::String(s)=key else{return Ok(false);};
            // An engine-internal slot is not an ordinary property write: a
            // `«…»` name is a define with recorded attributes and a private
            // name is a brand check. Refuse rather than guess.
            if s.starts_with('«')||crate::vm::helpers::is_private_key(s.as_str()){return Ok(false);}
            // Two groups can never share a key (`SameValueZero` made them one
            // group), so a repeat means the keys are not what this path
            // assumes: never build a descriptor with a duplicate field.
            if !seen.insert(s.as_str()){return Ok(false);}
        }
        let Value::Object(o)=out else{return Err("Map.groupBy result is not an object".into());};
        let (flags,elem_kind,pristine)={
            let h=heap_get(&self.heap,*o)?;
            let elem=self.heap.get_shape(h.shape_id)
                .map(|s|s.elem_kind)
                .unwrap_or_else(crate::vm::helpers::object_elem_kind);
            (crate::vm::helpers::obj_flags(&self.heap,*o)?,elem,h.fields.is_empty())
        };
        if !pristine{return Ok(false);}
        let mut names:Vec<String>=Vec::with_capacity(groups.len());
        let mut values:Vec<Value>=Vec::with_capacity(groups.len());
        for (key,items) in groups{
            let Value::String(s)=key else{return Ok(false);};
            names.push(s.to_string());
            values.push(self.make_array_value(items.clone()));
        }
        let last=names.last().cloned().unwrap_or_default();
        let types=vec![crate::vm::helpers::dynamic_field_type();names.len()];
        let shape=self.heap.create_shape(format!("shape+{last}"),names,types,flags,elem_kind);
        let h=heap_get_mut(&mut self.heap,*o)?;
        h.shape_id=shape;
        h.fields=values;
        Ok(true)
    }
    /// The PropertyKey `Object.groupBy` groups on.
    ///
    /// `GroupBy` with property-key coercion keys the groups on
    /// `ToPropertyKey(callback(...))`, and a PropertyKey is a **String** or a
    /// Symbol — not the engine's internal numeric `Value`. Grouping on the
    /// raw value splits one property into two groups: `Object.groupBy([1,"1"],
    /// k=>k)` grouped `1` and `"1"` apart and then wrote both to the single
    /// property `"1"`, so one group's items were lost (node: one group with
    /// both). `prop_key_name(prop_key(..))` is exactly the storage spelling
    /// `vm_set_prop` would use, so grouping on it makes the group identity and
    /// the property identity the same thing.
    fn group_by_prop_key(key:Value)->Result<Value,String>{
        let converted=crate::vm::helpers::to_prop_key(key)?;
        let pk=crate::vm::helpers::prop_key(&converted)?;
        Ok(Value::String(crate::vm::helpers::prop_key_name(&pk).into()))
    }
    pub(crate) fn vm_map_group_by_drive(&mut self,module:&BytecodeModule,
        mut state:GroupByState,mut delivered:Option<Value>)->Result<BuiltinOutcome,String>{
        macro_rules! guest {($fun:expr,$this:expr,$args:expr,$resume:expr)=>{{
            state.phase=$resume;
            self.frames.last_mut().ok_or("Map.groupBy caller absent")?
                .pending_collection.push(CollectionCallback::GroupBy(state));
            let res=self.call_function_value(module,$fun,$this,$args);
            match res{
                Ok(BuiltinOutcome::Direct(v))=>{
                    state=self.vm_group_by_pop()?;delivered=Some(v);continue;
                }
                Ok(BuiltinOutcome::Pushed)=>return Ok(BuiltinOutcome::Pushed),
                Ok(BuiltinOutcome::Raise(e))=>{
                    state=self.vm_group_by_pop()?;
                    if state.pending_throw.is_some(){return Ok(BuiltinOutcome::Raise(state.pending_throw.unwrap()));}
                    if (9..=79).contains(&state.phase){return self.vm_group_by_begin_close(module,state,e);}
                    return Ok(BuiltinOutcome::Raise(e));
                }
                Err(e)=>{
                    state=self.vm_group_by_pop()?;
                    if state.pending_throw.is_some(){return Ok(BuiltinOutcome::Raise(state.pending_throw.unwrap()));}
                    if (9..=79).contains(&state.phase) {
                        if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                            let error=self.vm_make_error(kind,msg)?;
                            return self.vm_group_by_begin_close(module,state,error);
                        }
                    }
                    return Err(e);
                }
            }
        }};}
        macro_rules! get {($receiver:expr,$key:expr,$resume:expr)=>{{
            let receiver=$receiver;let key=$key;
            if self.vm_is_proxy(&receiver){
                // A Proxy `[[Get]]` is a guest `get` trap: it must run exactly
                // once. `Reflect.get` IS the engine's resumable `[[Get]]`, and
                // this builtin runs inside a real caller frame, so the states
                // it parks are chained by `finish_call`: the Reflect states are
                // resolved BEFORE this GroupBy callback (see the pre-drain in
                // `interpreter::finish_call`), so the drive receives the
                // property VALUE — invariant check included — not the trap's
                // raw return. Before this, the synchronous walk read the
                // Proxy's own `«proxyTarget»/«proxyHandler»` slots and answered
                // `undefined`, so `Map.groupBy(proxy)` refused with
                // "requires an iterable" and ran no trap at all.
                state.phase=$resume;
                self.frames.last_mut().ok_or("Map.groupBy caller absent")?
                    .pending_collection.push(CollectionCallback::GroupBy(state));
                match self.vm_reflect_call(module,"Reflect.get",&[receiver.clone(),key.clone()]){
                    Ok(BuiltinOutcome::Direct(v))=>{
                        state=self.vm_group_by_pop()?;delivered=Some(v);continue;
                    }
                    Ok(BuiltinOutcome::Pushed)=>return Ok(BuiltinOutcome::Pushed),
                    Ok(BuiltinOutcome::Raise(e))=>{
                        state=self.vm_group_by_pop()?;
                        if state.pending_throw.is_some(){return Ok(BuiltinOutcome::Raise(state.pending_throw.unwrap()));}
                        if (9..=79).contains(&state.phase){return self.vm_group_by_begin_close(module,state,e);}
                        return Ok(BuiltinOutcome::Raise(e));
                    }
                    Err(e)=>{
                        state=self.vm_group_by_pop()?;
                        if state.pending_throw.is_some(){return Ok(BuiltinOutcome::Raise(state.pending_throw.unwrap()));}
                        if (9..=79).contains(&state.phase){
                            if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                                let reason=self.vm_make_error(kind,msg)?;
                                return self.vm_group_by_begin_close(module,state,reason);
                            }
                        }
                        return Err(e);
                    }
                }
            }
            match self.vm_get_prop_or_accessor(receiver,key){
                Ok(PropOutcome::Value(v))=>{state.phase=$resume;delivered=Some(v);continue;}
                Ok(PropOutcome::Getter(f,recv))=>guest!(f,recv,Vec::new(),$resume),
                Err(e)=>{
                    if (9..=79).contains(&state.phase){
                        if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                            let reason=self.vm_make_error(kind,msg)?;
                            return self.vm_group_by_begin_close(module,state,reason);
                        }
                    }
                    return Err(e);
                }
            }
        }};}
        loop{
            match state.phase{
                0=>{
                    let items=state.items.clone();
                    get!(items,Value::Symbol(crate::vm::ops_iter::SYMBOL_ITERATOR),1);
                }
                1=>{
                    let method=delivered.take().ok_or("Map.groupBy iterator method missing")?;
                    if !self.reflect_callable(&method){
                        return Err("TypeError: Map.groupBy requires an iterable".into());
                    }
                    let items=state.items.clone();
                    guest!(method,items,Vec::new(),2);
                }
                2=>{
                    let iterator=delivered.take().ok_or("Map.groupBy iterator missing")?;
                    if !self.reflect_object(&iterator){
                        return Err("TypeError: Map.groupBy iterator must be object".into());
                    }
                    state.iterator=iterator;state.phase=3;continue;
                }
                3=>{
                    let iterator=state.iterator.clone();
                    get!(iterator,Value::String("next".into()),4);
                }
                4=>{
                    if let Some(next)=delivered.take(){state.next=next;}
                    if !self.reflect_callable(&state.next){
                        return Err("TypeError: Map.groupBy next must be callable".into());
                    }
                    let next=state.next.clone();let iterator=state.iterator.clone();
                    guest!(next,iterator,Vec::new(),5);
                }
                5=>{
                    let result=delivered.take().ok_or("Map.groupBy next result missing")?;
                    if !self.reflect_object(&result){
                        return Err("TypeError: Map.groupBy next must return object".into());
                    }
                    state.result=result.clone();
                    get!(result,Value::String("done".into()),6);
                }
                6=>{
                    let done=delivered.take().ok_or("Map.groupBy done missing")?;
                    if crate::vm::helpers::to_boolean_heap(&self.heap,&done){
                        return self.vm_group_by_finish(state);
                    }
                    let result=state.result.clone();
                    get!(result,Value::String("value".into()),7);
                }
                7=>{
                    state.current=delivered.take().ok_or("Map.groupBy value missing")?;
                    if state.index>=9007199254740991 {
                        let error=self.vm_make_error("TypeError","Map.groupBy maximum array index exceeded")?;
                        return self.vm_group_by_begin_close(module,state,error);
                    }
                    let cb=state.callback.clone();let value=state.current.clone();
                    let idx=state.index as f64;
                    guest!(cb,Value::Undefined,vec![value,Value::Number(idx)],9);
                }
                9=>{
                    let key=delivered.take().ok_or("groupBy callback result missing")?;
                    if state.map {
                        self.vm_group_by_record(&mut state,crate::runtime::collections::normalize_key(key));
                        continue;
                    }
                    if self.reflect_object(&key) {
                        // ToPropertyKey calls ToPrimitive with a string hint;
                        // guest getters and conversions suspend in the VM.
                        state.result=key;state.phase=70;continue;
                    }
                    let key=match Self::group_by_prop_key(key){
                        Ok(k)=>k,
                        Err(e)=>{
                            let reason=self.vm_make_error("TypeError",&e)?;
                            return self.vm_group_by_begin_close(module,state,reason);
                        }
                    };
                    self.vm_group_by_record(&mut state,key);continue;
                }
                70=>{
                    let candidate=state.result.clone();
                    get!(candidate,Value::Symbol(crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap()),71);
                }
                71=>{
                    let m=delivered.take().ok_or("missing groupBy @@toPrimitive")?;
                    if matches!(m,Value::Undefined|Value::Null){state.phase=73;continue;}
                    if !self.reflect_callable(&m){
                        let e=self.vm_make_error("TypeError","@@toPrimitive is not callable")?;
                        return self.vm_group_by_begin_close(module,state,e);
                    }
                    let this=state.result.clone();guest!(m,this,vec![Value::String("string".into())],72);
                }
                72=>{
                    let key=delivered.take().ok_or("missing @@toPrimitive result")?;
                    if self.reflect_object(&key){
                        let e=self.vm_make_error("TypeError","@@toPrimitive returned object")?;
                        return self.vm_group_by_begin_close(module,state,e);
                    }
                    let key=Self::group_by_prop_key(key)?;
                    self.vm_group_by_record(&mut state,key);continue;
                }
                73=>{
                    let candidate=state.result.clone();
                    get!(candidate,Value::String("toString".into()),74);
                }
                74=>{
                    let method=delivered.take().ok_or("missing groupBy toString")?;
                    if !self.reflect_callable(&method){state.phase=76;continue;}
                    let this=state.result.clone();guest!(method,this,Vec::new(),75);
                }
                75=>{
                    let key=delivered.take().ok_or("missing groupBy toString result")?;
                    if self.reflect_object(&key){state.phase=76;continue;}
                    let key=Self::group_by_prop_key(key)?;
                    self.vm_group_by_record(&mut state,key);continue;
                }
                76=>{
                    let candidate=state.result.clone();
                    get!(candidate,Value::String("valueOf".into()),77);
                }
                77=>{
                    let method=delivered.take().ok_or("missing groupBy valueOf")?;
                    if !self.reflect_callable(&method){
                        let e=self.vm_make_error("TypeError","cannot convert groupBy key to primitive")?;
                        return self.vm_group_by_begin_close(module,state,e);
                    }
                    let this=state.result.clone();guest!(method,this,Vec::new(),78);
                }
                78=>{
                    let key=delivered.take().ok_or("missing groupBy valueOf result")?;
                    if self.reflect_object(&key){
                        let e=self.vm_make_error("TypeError","cannot convert groupBy key to primitive")?;
                        return self.vm_group_by_begin_close(module,state,e);
                    }
                    let key=Self::group_by_prop_key(key)?;
                    self.vm_group_by_record(&mut state,key);continue;
                }
                90=>{
                    let iterator=state.iterator.clone();
                    if matches!(iterator,Value::Undefined){return self.vm_group_by_finish(state);}
                    get!(iterator,Value::String("return".into()),91);
                }
                91=>{
                    let method=delivered.take().ok_or("Map.groupBy return method missing")?;
                    if matches!(method,Value::Undefined|Value::Null){
                        return self.vm_group_by_finish(state);
                    }
                    if !self.reflect_callable(&method){
                        return self.vm_group_by_finish(state);
                    }
                    let iterator=state.iterator.clone();
                    guest!(method,iterator,Vec::new(),92);
                }
                92=>{
                    // A pending throw is dominant; do not inspect return's
                    // result object when the iterator is closing on throw.
                    return self.vm_group_by_finish(state);
                }
                _=>return Err("invalid Map.groupBy continuation phase".into())
            }
        }
    }
}


#[cfg(test)]
mod group_key_index_tests{
    use super::*;

    /// Exactly `vm_group_by_record`'s index step, without a callback or a
    /// guest frame: find the group holding `key`, else append a new one.
    fn record(heap:&Heap,groups:&mut Vec<(Value,Vec<Value>)>,idx:&mut GroupKeyIndex,key:Value)->usize{
        let h=group_key_hash(heap,&key);
        match idx.find(heap,groups,&key,h){
            Some(i)=>i,
            None=>{
                let pos=groups.len();
                groups.push((key,Vec::new()));
                idx.push(h,pos);
                pos
            }
        }
    }

    #[test]
    fn same_value_zero_classes_share_one_group(){
        let heap=Heap::new();
        let mut groups=Vec::new();
        let mut idx=GroupKeyIndex::default();
        assert_eq!(record(&heap,&mut groups,&mut idx,Value::Number(1.0)),0);
        assert_eq!(record(&heap,&mut groups,&mut idx,Value::Int(1)),0,
            "Int(1) and Number(1) are one SameValueZero class");
        assert_eq!(record(&heap,&mut groups,&mut idx,Value::Float(-0.0)),1);
        assert_eq!(record(&heap,&mut groups,&mut idx,Value::Float(0.0)),1,
            "-0 and +0 are one SameValueZero class");
        assert_eq!(record(&heap,&mut groups,&mut idx,Value::Float(f64::NAN)),2);
        assert_eq!(record(&heap,&mut groups,&mut idx,Value::Number(f64::NAN)),2,
            "every NaN payload is one SameValueZero class");
        assert_eq!(record(&heap,&mut groups,&mut idx,Value::String("1".into())),3,
            "the string key \"1\" is not the number 1");
        assert_eq!(groups.len(),4);
    }

    #[test]
    fn every_recorded_key_is_found_again_after_growth(){
        let heap=Heap::new();
        let mut groups=Vec::new();
        let mut idx=GroupKeyIndex::default();
        for i in 0..5000u32{
            let pos=record(&heap,&mut groups,&mut idx,Value::String(format!("k{i}").into()));
            assert_eq!(pos,i as usize,"a fresh key opens a new group in first-seen order");
        }
        for i in 0..5000u32{
            let pos=record(&heap,&mut groups,&mut idx,Value::String(format!("k{i}").into()));
            assert_eq!(pos,i as usize,"a repeated key finds its group across table growth");
        }
        assert_eq!(groups.len(),5000,"no group was duplicated");
    }
}
