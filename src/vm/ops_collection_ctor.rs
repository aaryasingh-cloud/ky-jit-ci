//! Resumable ECMAScript Map / Set / WeakMap / WeakSet constructors.
//!
//! Each observable Get and Call is run by the register VM; guest callbacks
//! can suspend without replaying effects. The entire state is rooted through
//! CollectionCallback::CollectionCtor and canonical GC remapping.
use crate::reference::interpreter::{Value,ObjectRef};
use crate::runtime::collections::{KeyIndex,same_value_zero};
use crate::vm::bytecode::BytecodeModule;
use crate::vm::helpers::{heap_get,heap_get_mut};
use crate::vm::interpreter::Interpreter;
use crate::vm::ops_async::BuiltinOutcome;
use crate::vm::ops_classes::{CollectionCallback,PropOutcome};
use crate::vm::ops_set_algebra::coll_hash_heap;

#[derive(Debug,Clone)]
pub struct CollectionCtorState {
    pub kind:String,
    pub iterable:Value,
    pub result:Value,
    pub adder:Value,
    pub iterator:Value,
    pub next:Value,
    pub step:Value,
    pub pair:Value,
    pub key:Value,
    pub phase:u8,
    pub pending_throw:Option<Value>,
    /// Hash index over the result collection's entries, active only on the
    /// native built-in-adder fast path (see `vm_ctor_fast_kind`). Holds
    /// positions only (no GC roots), so it stays valid across allocation;
    /// `None` keeps the fully resumable generic adder path.
    pub fast_idx:Option<KeyIndex>,
}

impl CollectionCtorState {
    pub fn visit_values(&self,mut f:impl FnMut(&Value)){
        for value in [&self.iterable,&self.result,&self.adder,&self.iterator,
            &self.next,&self.step,&self.pair,&self.key]{f(value);}
        if let Some(value)=&self.pending_throw{f(value);}
    }
    pub fn visit_values_mut(&mut self,mut f:impl FnMut(&mut Value)){
        for value in [&mut self.iterable,&mut self.result,&mut self.adder,&mut self.iterator,
            &mut self.next,&mut self.step,&mut self.pair,&mut self.key]{f(value);}
        if let Some(value)=&mut self.pending_throw{f(value);}
    }
}
impl Interpreter {
    pub(crate) fn vm_object_from_entries_start(&mut self,module:&BytecodeModule,
        args:Vec<Value>)->Result<BuiltinOutcome,String>{
        self.vm_collection_ctor_start(module,"ObjectEntries",args)
    }
    pub(crate) fn vm_collection_ctor_start(&mut self,module:&BytecodeModule,
        kind:&str,args:Vec<Value>)->Result<BuiltinOutcome,String>{
        let object_entries=kind=="ObjectEntries";
        let result=if object_entries{self.vm_new_object()?}
            else{self.vm_construct_map_set(kind,&[])?};
        let iterable=args.into_iter().next().unwrap_or(Value::Undefined);
        if matches!(iterable,Value::Null|Value::Undefined){
            if object_entries{
                return Err("TypeError: Object.fromEntries requires an iterable".into());
            }
            return Ok(BuiltinOutcome::Direct(result));
        }
        let state=CollectionCtorState{
            kind:kind.to_owned(),iterable,result,adder:Value::Undefined,
            iterator:Value::Undefined,next:Value::Undefined,step:Value::Undefined,
            pair:Value::Undefined,key:Value::Undefined,
            phase:if object_entries{2}else{0},pending_throw:None,fast_idx:None,
        };
        self.vm_collection_ctor_drive(module,state,None)
    }
    fn vm_collection_ctor_pop(&mut self)->Result<CollectionCtorState,String>{
        match self.frames.last_mut().and_then(|fr|fr.pending_collection.pop()){
            Some(CollectionCallback::CollectionCtor(s))=>Ok(s),
            _=>Err("Map/Set construction continuation missing".into()),
        }
    }
    fn vm_collection_ctor_finish(&mut self,s:CollectionCtorState)->Result<BuiltinOutcome,String>{
        // The fast path appends directly and never runs the built-in adder's
        // per-insert size bookkeeping, so publish the entry count once here.
        // The generic path already maintained the size via vm_map_method /
        // vm_set_method, so only the fast path writes it.
        if s.fast_idx.is_some(){
            if let Value::Object(o)=&s.result{
                let o=*o;
                if let Ok(entries)=self.vm_ctor_entries(o){
                    let count=heap_get(&self.heap,entries).map(|h|h.fields.len()).unwrap_or(0);
                    if let Ok(h)=heap_get_mut(&mut self.heap,o){
                        if h.fields.len()>1{
                            h.fields[1]=crate::vm::helpers::int_or_float(count as i64);
                        }
                    }
                }
            }
        }
        if let Some(err)=s.pending_throw{
            return Ok(BuiltinOutcome::Raise(err));
        }
        Ok(BuiltinOutcome::Direct(s.result))
    }
    pub(crate) fn vm_collection_ctor_begin_close(&mut self,module:&BytecodeModule,
        mut s:CollectionCtorState,error:Value)->Result<BuiltinOutcome,String>{
        if s.pending_throw.is_none(){s.pending_throw=Some(error);}
        s.phase=90;
        self.vm_collection_ctor_drive(module,s,None)
    }
    fn vm_collection_ctor_type_error(&mut self,module:&BytecodeModule,
        s:CollectionCtorState,message:&str,close:bool)->Result<BuiltinOutcome,String>{
        let e=self.vm_make_error("TypeError",message)?;
        if close{self.vm_collection_ctor_begin_close(module,s,e)}
        else{Ok(BuiltinOutcome::Raise(e))}
    }
    // Error from Get after iterator acquisition: IteratorClose is required
    // only when reading map entry fields or invoking the constructor's adder.
    fn vm_collection_ctor_get_error(&mut self,module:&BytecodeModule,
        s:CollectionCtorState,error:String,close:bool)->Result<BuiltinOutcome,String>{
        if close {
            if let Some((kind,message))=crate::vm::helpers::js_exception(&error) {
                let thrown=self.vm_make_error(kind,message)?;
                return self.vm_collection_ctor_begin_close(module,s,thrown);
            }
        }
        Err(error)
    }
    /// The native stepper discriminant for a Tier-0 collection-constructor
    /// iterator, or `None` when the fully resumable generic path must run.
    ///
    /// Admission requires BOTH the iterator's shape brand and its resolved
    /// `next` value to be the built-in stepper for that exact brand, so the
    /// call this licenses is precisely the call the generic path would make
    /// with the same receiver. Everything a guest can observe — a custom
    /// `next`, a prototype replacement, a Proxy-wrapped iterator, a
    /// generator that may suspend mid-body, a subclassed iterator — keeps
    /// the suspendable path.
    fn vm_collection_ctor_native_step(&self,iterator:&Value,next:&Value)->Option<u8>{
        let Value::Object(o)=iterator else{return None};
        let Value::BuiltinMethod{method,..}=next else{return None};
        // A realm-split builtin (`RE2.ArrayIterator.next`) still binds the
        // dynamic receiver, so compare the base name only.
        let base=crate::vm::realms::split_realm_builtin(method)
            .map(|(_,b)|b).unwrap_or(method.as_str());
        let h=heap_get(&self.heap,*o).ok()?;
        let brand=self.heap.get_shape(h.shape_id)?.name.as_str();
        let expected=match brand{
            "ArrayIterator"=>"ArrayIterator.next",
            "StringIterator"=>"StringIterator.next",
            "MapIterator"=>"MapIterator.next",
            "SetIterator"=>"SetIterator.next",
            _=>return None,
        };
        if base!=expected{return None;}
        // A Proxy `[[IteratedArrayLike]]` can only be stepped through a guest
        // `get` per element, which this synchronous reader cannot run: keep
        // the generic `next` call, which reaches the resumable stepper in
        // `Interpreter::call_function_value`. Only an ArrayIterator can stand
        // over a Proxy (a string/Map/Set iterator cannot).
        if matches!(brand,"ArrayIterator"){
            if let Some(Value::Object(t))=h.fields.first(){
                if self.heap.get(*t).flags & crate::runtime::object::PROXY_INSTANCE != 0 {
                    return None;
                }
            }
        }
        Some(match brand{
            "ArrayIterator"=>0,
            "StringIterator"=>1,
            _=>2,
        })
    }

    /// The fast-path insert kind for the current result+adder, or `None`.
    ///
    /// Active only for a native, non-weak Map/Set whose adder is EXACTLY the
    /// built-in `MapProto.set` / `SetProto.add`. Then the insertion this
    /// performs is precisely the call the generic guest path would make on
    /// the same receiver — a side-effect-free internal-slot update — so
    /// bypassing the suspendable call is observationally identical (the
    /// built-in adder runs no guest code and its return is ignored). A
    /// subclass adder (a Closure), a replaced prototype method, or a
    /// WeakMap/WeakSet (weak-key checks) all keep the generic path.
    fn vm_ctor_fast_kind(&self,s:&CollectionCtorState)->Option<&'static str>{
        let Value::Object(o)=&s.result else{return None};
        match self.collection_kind(*o)?{
            "Map"=>if matches!(&s.adder,Value::BuiltinMethod{method,..} if method=="MapProto.set"){Some("Map")}else{None},
            "Set"=>if matches!(&s.adder,Value::BuiltinMethod{method,..} if method=="SetProto.add"){Some("Set")}else{None},
            _=>None,
        }
    }

    /// Resolve a collection's `«entries»` handle (field 0). The handle is a
    /// stable GC identity; re-resolve it after any allocation.
    fn vm_ctor_entries(&self,o:ObjectRef)->Result<ObjectRef,String>{
        match heap_get(&self.heap,o)?.fields.first(){
            Some(Value::Object(e))=>Ok(*e),
            _=>Err("TypeError: incompatible collection entries".into()),
        }
    }

    /// SameValueZero membership over the indexed entries: O(1) expected for
    /// every key class, objects and BigInt primitives included (they bucket on
    /// their stable identity / digit hash), linear scan only for bound builtin
    /// methods — the exact answer `vm_map_method`/`vm_set_method`'s `map_find`
    /// gives, at index speed.
    fn vm_ctor_fast_find(&self,s:&CollectionCtorState,entries:ObjectRef,key:&Value)->Result<Option<usize>,String>{
        let Some(idx)=s.fast_idx.as_ref() else{return Ok(None)};
        match coll_hash_heap(&self.heap,key){
            Some(h)=>{
                for &slot in idx.bucket_slots(h){
                    let (eh,pos)=idx.slots()[slot as usize];
                    if eh==h{
                        if let Some(slot_v)=heap_get(&self.heap,entries)?.fields.get(pos).cloned(){
                            if let Value::Object(p)=slot_v{
                                if let Some(ek)=heap_get(&self.heap,p)?.fields.first(){
                                    if same_value_zero(&self.heap,ek,key){return Ok(Some(pos));}
                                }
                            }
                        }
                    }
                }
                Ok(None)
            }
            None=>{
                let slots=&heap_get(&self.heap,entries)?.fields;
                for (pos,slot) in slots.iter().enumerate(){
                    if let Value::Object(p)=slot{
                        if let Some(ek)=heap_get(&self.heap,*p)?.fields.first(){
                            if same_value_zero(&self.heap,ek,key){return Ok(Some(pos));}
                        }
                    }
                }
                Ok(None)
            }
        }
    }

    /// Fast-path insert into a native non-weak Map/Set on the built-in
    /// adder. Mirrors `vm_map_method`/`vm_set_method` exactly: normalize
    /// -0, SameValueZero dedup, append order, `[k,v]`/`[v,v]` pair layout.
    /// The size field is published once at finish (the built-in adder's
    /// per-insert size bookkeeping is skipped, so nothing else reads it).
    fn vm_ctor_fast_insert(&mut self,s:&mut CollectionCtorState,kind:&str,key:Value,value:Value)->Result<(),String>{
        let Value::Object(result_o)=s.result.clone() else{
            return Err("TypeError: incompatible collection result".into());
        };
        let key=crate::runtime::collections::normalize_key(key);
        let entries=self.vm_ctor_entries(result_o)?;
        if s.fast_idx.is_none(){
            // Build over whatever is already stored (empty on the first fast
            // insert; robust if the path is ever entered later).
            let mut idx=KeyIndex::with_capacity(heap_get(&self.heap,entries)?.fields.len());
            for (pos,slot) in heap_get(&self.heap,entries)?.fields.iter().enumerate(){
                if let Value::Object(p)=slot{
                    if let Some(k)=heap_get(&self.heap,*p)?.fields.first(){
                        if let Some(h)=coll_hash_heap(&self.heap,k){idx.insert(h,pos);}
                    }
                }
            }
            s.fast_idx=Some(idx);
        }
        if let Some(pos)=self.vm_ctor_fast_find(s,entries,&key)?{
            if kind=="Map"{
                let pair=match heap_get(&self.heap,entries)?.fields.get(pos).cloned(){
                    Some(Value::Object(p))=>p,
                    _=>return Err("TypeError: corrupt collection entry".into()),
                };
                if let Some(slot)=heap_get_mut(&mut self.heap,pair)?.fields.get_mut(1){*slot=value;}
            }
            // Set duplicate: no-op, exactly as Set.prototype.add.
            return Ok(());
        }
        // Append a fresh pair: [k,v] for Map, [v,v] for Set — the same
        // layout and proto `vm_construct_map_set`/`vm_set_method` produce.
        let pair=self.vm_new_array(2)?;
        {
            let Value::Object(pair_o)=pair else{return Err("TypeError: incompatible collection entry".into())};
            let h=heap_get_mut(&mut self.heap,pair_o)?;
            if h.fields.len()<2{return Err("TypeError: incompatible collection entry array".into());}
            h.fields[0]=key.clone();
            h.fields[1]=if kind=="Map"{value}else{key.clone()};
        }
        // The allocation above may have run a safepoint; re-resolve the handle.
        let entries=self.vm_ctor_entries(result_o)?;
        let pos=heap_get(&self.heap,entries)?.fields.len();
        heap_get_mut(&mut self.heap,entries)?.fields.push(pair);
        if let Some(h)=coll_hash_heap(&self.heap,&key){
            if let Some(idx)=s.fast_idx.as_mut(){idx.insert(h,pos);}
        }
        Ok(())
    }

    pub(crate) fn vm_collection_ctor_drive(&mut self,module:&BytecodeModule,
        mut s:CollectionCtorState,mut delivered:Option<Value>)->Result<BuiltinOutcome,String>{
        macro_rules! guest {($f:expr,$this:expr,$argv:expr,$resume:expr)=>{{
            s.phase=$resume;
            self.frames.last_mut().ok_or("collection constructor missing caller")?
                .pending_collection.push(CollectionCallback::CollectionCtor(s));
            match self.call_function_value(module,$f,$this,$argv){
                Ok(BuiltinOutcome::Direct(result))=>{
                    s=self.vm_collection_ctor_pop()?;
                    delivered=Some(result);
                    continue;
                }
                Ok(BuiltinOutcome::Pushed)=>return Ok(BuiltinOutcome::Pushed),
                Ok(BuiltinOutcome::Raise(error))=>{
                    s=self.vm_collection_ctor_pop()?;
                    if let Some(original)=s.pending_throw{
                        return Ok(BuiltinOutcome::Raise(original));
                    }
                    if matches!(s.phase,11|12|13|21|22|24|25|27|28){
                        return self.vm_collection_ctor_begin_close(module,s,error);
                    }
                    return Ok(BuiltinOutcome::Raise(error));
                }
                Err(error)=>{
                    s=self.vm_collection_ctor_pop()?;
                    if let Some(original)=s.pending_throw{
                        return Ok(BuiltinOutcome::Raise(original));
                    }
                    let should_close=matches!(s.phase,11|12|13|21|22|24|25|27|28);
                    return self.vm_collection_ctor_get_error(module,s,error,should_close);
                }
            }
        }};}
        macro_rules! get {($target:expr,$key:expr,$resume:expr,$close:expr)=>{{
            match self.vm_get_prop_or_accessor($target,$key){
                Ok(PropOutcome::Value(v))=>{s.phase=$resume;delivered=Some(v);continue;}
                Ok(PropOutcome::Getter(f,recv))=>guest!(f,recv,Vec::new(),$resume),
                Err(error)=>return self.vm_collection_ctor_get_error(module,s,error,$close),
            }
        }};}
        loop {
            match s.phase {
                // Get adder BEFORE GetIterator(iterable). If this getter
                // throws, the iterator must never be touched or closed.
                0=>{
                    let obj=s.result.clone();
                    let key=if matches!(s.kind.as_str(),"Map"|"WeakMap"){"set"}else{"add"};
                    get!(obj,Value::String(key.into()),1,false);
                }
                1=>{
                    let adder=delivered.take().ok_or("collection adder result missing")?;
                    if !self.reflect_callable(&adder){
                        return self.vm_collection_ctor_type_error(module,s,
                            "collection adder is not callable",false);
                    }
                    s.adder=adder;
                    s.phase=2;continue;
                }
                2=>{
                    let iterable=s.iterable.clone();
                    // `GetIterator(iterable)` is `Get(iterable, @@iterator)`.
                    // A Proxy answers that read through its `get` trap — guest
                    // code — so the read is the resumable internal method here
                    // and parks on this constructor's own continuation. Every
                    // other receiver keeps the unchanged synchronous read.
                    if self.vm_is_proxy(&iterable){
                        s.phase=3;
                        self.frames.last_mut().ok_or("collection constructor missing caller")?
                            .pending_collection.push(CollectionCallback::CollectionCtor(s));
                        match self.vm_reflect_call(module,"Reflect.get",
                            &[iterable,Value::Symbol(crate::vm::ops_iter::SYMBOL_ITERATOR)]){
                            Ok(BuiltinOutcome::Direct(v))=>{
                                s=self.vm_collection_ctor_pop()?;delivered=Some(v);continue;
                            }
                            Ok(BuiltinOutcome::Pushed)=>return Ok(BuiltinOutcome::Pushed),
                            Ok(BuiltinOutcome::Raise(error))=>{
                                s=self.vm_collection_ctor_pop()?;
                                if let Some(original)=s.pending_throw{
                                    return Ok(BuiltinOutcome::Raise(original));
                                }
                                return Ok(BuiltinOutcome::Raise(error));
                            }
                            Err(error)=>{
                                s=self.vm_collection_ctor_pop()?;
                                return self.vm_collection_ctor_get_error(module,s,error,false);
                            }
                        }
                    }
                    get!(iterable,Value::Symbol(crate::vm::ops_iter::SYMBOL_ITERATOR),3,false);
                }
                3=>{
                    let method=delivered.take().ok_or("collection iterator method missing")?;
                    if !self.reflect_callable(&method){
                        return self.vm_collection_ctor_type_error(module,s,
                            "collection initializer is not iterable",false);
                    }
                    let iterable=s.iterable.clone();
                    guest!(method,iterable,Vec::new(),4);
                }
                4=>{
                    let iterator=delivered.take().ok_or("collection iterator result missing")?;
                    if !self.reflect_object(&iterator){
                        return self.vm_collection_ctor_type_error(module,s,
                            "collection iterator is not object",false);
                    }
                    s.iterator=iterator; s.phase=5;continue;
                }
                5=>{
                    let iterator=s.iterator.clone();
                    get!(iterator,Value::String("next".into()),6,false);
                }
                6=>{
                    if let Some(value)=delivered.take(){s.next=value;}
                    if !self.reflect_callable(&s.next){
                        return self.vm_collection_ctor_type_error(module,s,
                            "iterator next must be callable",false);
                    }
                    // Tier-0 fast path for the native iterators (array,
                    // string, Map, Set): step the iterator directly instead
                    // of a guest call plus two observable property reads of
                    // the internal result object. The stepped object is the
                    // same receiver the generic call would bind, the result
                    // object is the same internal `{value, done}` pair, and
                    // any error propagates with the same no-close contract.
                    // The per-entry adder/entry reads below are untouched.
                    if let Some(stepper)=self.vm_collection_ctor_native_step(&s.iterator,&s.next){
                        let Value::Object(it)=s.iterator.clone() else{
                            return Err("TypeError: collection iterator is not object".into());
                        };
                        let result=match stepper{
                            0=>self.vm_array_iterator_next(it)?,
                            1=>self.vm_string_iterator_next(it)?,
                            _=>self.vm_map_iterator_next(it)?,
                        };
                        let (value,done)=match result{
                            Value::Object(r)=>{
                                let h=heap_get(&self.heap,r)?;
                                (h.fields.first().cloned().unwrap_or(Value::Undefined),
                                 matches!(h.fields.get(1),Some(Value::Bool(true))))
                            }
                            _=>return Err("TypeError: iterator result is not object".into()),
                        };
                        if done{return self.vm_collection_ctor_finish(s);}
                        s.phase=9;
                        delivered=Some(value);
                        continue;
                    }
                    let iterator=s.iterator.clone();let next=s.next.clone();
                    guest!(next,iterator,Vec::new(),7);
                }
                7=>{
                    let step=delivered.take().ok_or("collection iterator result missing")?;
                    if !self.reflect_object(&step){
                        return self.vm_collection_ctor_type_error(module,s,
                            "iterator next result is not object",false);
                    }
                    s.step=step.clone();
                    get!(step,Value::String("done".into()),8,false);
                }
                8=>{
                    let done=delivered.take().ok_or("collection iterator done missing")?;
                    if crate::vm::helpers::to_boolean_heap(&self.heap,&done){
                        return self.vm_collection_ctor_finish(s);
                    }
                    let step=s.step.clone();
                    get!(step,Value::String("value".into()),9,false);
                }
                9=>{
                    let entry=delivered.take().ok_or("collection item missing")?;
                    s.pair=entry.clone();
                    if matches!(s.kind.as_str(),"Map"|"WeakMap"|"ObjectEntries"){
                        if !self.reflect_object(&entry){
                            return self.vm_collection_ctor_type_error(module,s,
                                "Map iterator value is not an entry object",true);
                        }
                        s.phase=10;continue;
                    }
                    s.key=entry.clone();
                    if let Some("Set")=self.vm_ctor_fast_kind(&s){
                        self.vm_ctor_fast_insert(&mut s,"Set",entry,Value::Undefined)?;
                        s.key=Value::Undefined;s.pair=Value::Undefined;s.step=Value::Undefined;
                        s.phase=6;continue;
                    }
                    let adder=s.adder.clone();let this=s.result.clone();
                    guest!(adder,this,vec![entry],13);
                }
                10=>{
                    let entry=s.pair.clone();
                    get!(entry,Value::String("0".into()),11,true);
                }
                11=>{
                    s.key=delivered.take().ok_or("Map entry key missing")?;
                    let entry=s.pair.clone();
                    get!(entry,Value::String("1".into()),12,true);
                }
                12=>{
                    let value=delivered.take().ok_or("Map entry value missing")?;
                    if s.kind=="ObjectEntries"{
                        s.pair=value;
                        if self.reflect_object(&s.key){s.phase=20;continue;}
                        s.phase=29;continue;
                    }
                    if let Some("Map")=self.vm_ctor_fast_kind(&s){
                        let key=s.key.clone();
                        self.vm_ctor_fast_insert(&mut s,"Map",key,value)?;
                        s.key=Value::Undefined;s.pair=Value::Undefined;s.step=Value::Undefined;
                        s.phase=6;continue;
                    }
                    let adder=s.adder.clone();let this=s.result.clone();
                    let key=s.key.clone();
                    guest!(adder,this,vec![key,value],13);
                }
                13=>{
                    // Adder returns are ignored; never read a second time.
                    let _=delivered.take().ok_or("collection adder result missing")?;
                    s.key=Value::Undefined;s.pair=Value::Undefined;
                    s.step=Value::Undefined;s.phase=6;continue;
                }
                // Object.fromEntries's CreateDataPropertyOnObject adder uses
                // ToPropertyKey. An object key must run ToPrimitive(string)
                // through ordinary suspendable guest calls before insertion.
                // Reuse the same iterator closing contract as Map entry
                // getters and observable adders.
                20=>{
                    let obj=s.key.clone();
                    get!(obj,Value::Symbol(
                        crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap()
                    ),21,true);
                }
                21=>{
                    let method=delivered.take().ok_or("missing fromEntries @@toPrimitive")?;
                    if matches!(method,Value::Null|Value::Undefined){
                        s.phase=23;continue;
                    }
                    if !self.reflect_callable(&method){
                        return self.vm_collection_ctor_type_error(module,s,
                            "Object.fromEntries @@toPrimitive is not callable",true);
                    }
                    let obj=s.key.clone();
                    guest!(method,obj,vec![Value::String("string".into())],22);
                }
                22=>{
                    let primitive=delivered.take().ok_or("missing fromEntries primitive result")?;
                    if self.reflect_object(&primitive){
                        return self.vm_collection_ctor_type_error(module,s,
                            "Object.fromEntries @@toPrimitive returned object",true);
                    }
                    s.key=primitive;s.phase=29;continue;
                }
                23=>{
                    let obj=s.key.clone();
                    get!(obj,Value::String("toString".into()),24,true);
                }
                24=>{
                    let method=delivered.take().ok_or("missing fromEntries toString")?;
                    if !self.reflect_callable(&method){s.phase=26;continue;}
                    let obj=s.key.clone();guest!(method,obj,Vec::new(),25);
                }
                25=>{
                    let primitive=delivered.take().ok_or("missing fromEntries toString result")?;
                    if self.reflect_object(&primitive){s.phase=26;continue;}
                    s.key=primitive;s.phase=29;continue;
                }
                26=>{
                    let obj=s.key.clone();
                    get!(obj,Value::String("valueOf".into()),27,true);
                }
                27=>{
                    let method=delivered.take().ok_or("missing fromEntries valueOf")?;
                    if !self.reflect_callable(&method){
                        return self.vm_collection_ctor_type_error(module,s,
                            "Object.fromEntries cannot convert property key",true);
                    }
                    let obj=s.key.clone();guest!(method,obj,Vec::new(),28);
                }
                28=>{
                    let primitive=delivered.take().ok_or("missing fromEntries valueOf result")?;
                    if self.reflect_object(&primitive){
                        return self.vm_collection_ctor_type_error(module,s,
                            "Object.fromEntries cannot convert property key",true);
                    }
                    s.key=primitive;s.phase=29;continue;
                }
                29=>{
                    let key=match crate::vm::helpers::to_prop_key(s.key.clone()){
                        Ok(k)=>k,
                        Err(error)=>return self.vm_collection_ctor_get_error(
                            module,s,error,true),
                    };
                    if let Err(error)=self.vm_set_prop(s.result.clone(),key,s.pair.clone()){
                        return self.vm_collection_ctor_get_error(module,s,error,true);
                    }
                    s.key=Value::Undefined;s.pair=Value::Undefined;
                    s.step=Value::Undefined;s.phase=6;continue;
                }
                90=>{
                    // IteratorClose(error) returns the ORIGINAL abrupt
                    // completion even if reading/calling .return fails.
                    if matches!(s.iterator,Value::Undefined){
                        return self.vm_collection_ctor_finish(s);
                    }
                    let iterator=s.iterator.clone();
                    match self.vm_get_prop_or_accessor(iterator,Value::String("return".into())){
                        Ok(PropOutcome::Value(v))=>{s.phase=91;delivered=Some(v);continue;}
                        Ok(PropOutcome::Getter(f,this))=>guest!(f,this,Vec::new(),91),
                        Err(_)=>return self.vm_collection_ctor_finish(s),
                    }
                }
                91=>{
                    let method=delivered.take().ok_or("collection return method missing")?;
                    if matches!(method,Value::Undefined|Value::Null){
                        return self.vm_collection_ctor_finish(s);
                    }
                    if !self.reflect_callable(&method){
                        return self.vm_collection_ctor_finish(s);
                    }
                    let iterator=s.iterator.clone();
                    guest!(method,iterator,Vec::new(),92);
                }
                92=>{
                    // For a throw completion the return() result's shape is
                    // not inspected, and a failure to close is suppressed.
                    return self.vm_collection_ctor_finish(s);
                }
                _=>return Err("invalid Map/Set constructor continuation phase".into())
            }
        }
    }
}
