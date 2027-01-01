//! VM-only Set methods accepting arbitrary set-like objects. Guest
//! size/has/keys getters and functions suspend in canonical VM frames.
//! Native Set data remains owned by the collection heap, never an AST fallback.
use crate::reference::interpreter::Value;
use crate::runtime::collections::{KeyIndex,key_hash,same_value_zero};
use crate::vm::bytecode::BytecodeModule;
use crate::vm::helpers::{heap_get,heap_get_mut,to_boolean_heap};
use crate::vm::ops_async::BuiltinOutcome;
use crate::vm::ops_classes::{CollectionCallback,PropOutcome};
use crate::vm::interpreter::Interpreter;

/// Murmur3 finalizer. `runtime::collections::key_hash` is consistent with
/// SameValueZero equality (equal keys hash equal) but its LOW bits are
/// constant for integer-valued floats — an IEEE-754 artefact: a small
/// integer's f64 bit pattern has all-zero mantissa low bits, and FxHash's
/// final `* K` leaves `h & mask` unchanged. Every numeric key therefore
/// lands in one bucket and the [`KeyIndex`] degenerates to an O(n) linear
/// scan (Set algebra over number keys was O(n^2)/O(n^3)). Avalanching the
/// bits makes the bucket index uniform while preserving the equality
/// relation, so membership answers are identical — only the probe cost
/// drops from O(n) to O(1).
#[inline]
pub(crate) fn coll_mix(h: u64) -> u64 {
    let mut x = h;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8c_cd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^= x >> 33;
    x
}

/// Mixed key hash for the collection index (see [`coll_mix`]). `None` for
/// keys whose equality needs the heap (object identity, BigInt digits),
/// exactly as `key_hash` reports — those keep the linear SameValueZero scan.
#[inline]
pub(crate) fn coll_hash(v: &Value) -> Option<u64> {
    key_hash(v).map(coll_mix)
}

/// Mixed key hash **including object keys and BigInt primitives**, for
/// callers that hold the heap.
///
/// `coll_hash` declines every object (it has no heap to ask for an identity),
/// which is why an object-keyed `Map`/`Set` had to treat a bucket miss as
/// non-authoritative and therefore scanned the whole entries array on every
/// `set`/`add` of a fresh object (O(n^2) over n inserts). With the heap in
/// hand the object's stable identity hash is available, so an object key gets
/// the same "equal keys hash equal, and a miss is a proof of absence"
/// property primitives already had. `collections::key_hash_heap` carries the
/// relocation-safety argument.
///
/// BigInt primitives are the one object representation `key_hash_heap` still
/// declines: their SameValueZero relation is decimal-DIGIT equality, not
/// identity (`helpers::same_value_heap` compares the digits string). That
/// digits string therefore *is* the equality key, so hashing it under a
/// domain tag disjoint from `String` gives the same "equal keys hash equal"
/// property and turns a bucket miss into a proof of absence. Without it a
/// BigInt-keyed `Map`/`Set` scanned the whole entries array on every insert
/// (`Map.set(BigInt(i))` was O(n^2): 4 000 inserts took 668 ms vs node's
/// 2 ms, growing 4x per doubling). Boxed `BigInt` OBJECTS are not primitives
/// and keep their ordinary identity hash. This is the same refinement
/// `ops_group_by::group_key_hash` already applies locally; centralising it
/// here makes `Map`/`Set`/the collection constructor agree with it.
#[inline]
pub(crate) fn coll_hash_heap(heap: &crate::runtime::value::Heap, v: &Value) -> Option<u64> {
    if let Some(h) = crate::runtime::collections::key_hash_heap(heap, v) {
        return Some(coll_mix(h));
    }
    // BigInt primitive: `same_value_heap` equates two BigInts exactly when
    // their digits strings are equal, so hashing that string is consistent
    // with the equality relation. Domain tag 0x9 is disjoint from every tag
    // in `key_hash`/`key_hash_heap`.
    let digits = crate::vm::helpers::bigint_digits(heap, v)?;
    use std::hash::Hasher;
    let mut h = crate::vm::fast_hash::FxHasher::default();
    h.write_u64(0x9);
    h.write(digits.as_bytes());
    Some(coll_mix(h.finish()))
}

/// Build a [`KeyIndex`] over `items` keyed on the MIXED hash, so numeric and
/// string keys distribute uniformly across buckets. Equivalent to
/// `KeyIndex::build` for membership; only the bucket layout differs.
#[allow(dead_code)]
pub(crate) fn coll_index_build(items: &[Value]) -> KeyIndex {
    let mut idx = KeyIndex::with_capacity(items.len());
    for (pos, v) in items.iter().enumerate() {
        if let Some(h) = coll_hash(v) {
            idx.insert(h, pos);
        }
    }
    idx
}

/// Heap-aware [`coll_index_build`]: also buckets object keys (stable identity
/// hash) and BigInt primitives (digit hash) via [`coll_hash_heap`]. `coll_hash`
/// declines both, so a Set algebra over object/BigInt keys used to fall back to
/// a full SameValueZero scan per element — `union`/`intersection` of two
/// n-element object-keyed Sets grew ~4x per doubling (O(n^2)). The heap hash is
/// consistent with SameValueZero and stable for a key's lifetime, so a bucket
/// miss stays authoritative, exactly as for `map_find`'s key index.
pub(crate) fn coll_index_build_heap(heap: &crate::runtime::value::Heap, items: &[Value]) -> KeyIndex {
    let mut idx = KeyIndex::with_capacity(items.len());
    for (pos, v) in items.iter().enumerate() {
        if let Some(h) = coll_hash_heap(heap, v) {
            idx.insert(h, pos);
        }
    }
    idx
}

#[derive(Clone,Debug)]
pub struct SetAlgebraState {
    pub receiver:Value,
    pub other:Value,
    pub op:String,
    pub size:f64,
    pub has:Value,
    pub keys:Value,
    pub iter:Value,
    pub next:Value,
    pub current:Value,
    pub output:Vec<Value>,
    pub own:Vec<Value>,
    /// Hash bucket indexes over `own` / `output` (positions only — no GC
    /// roots). Entries whose key needs heap identity are absent from the
    /// buckets and matched by a linear SameValueZero scan instead.
    pub own_idx:KeyIndex,
    pub output_idx:KeyIndex,
    /// Tombstones for `output` removals (difference / symmetricDifference):
    /// positions stay valid for the index, so `output` keeps append-only
    /// order semantics without an O(n) `Vec::remove` per deletion.
    pub output_dead:Vec<bool>,
    pub cursor:usize,
    pub phase:u8,
    pub answer:Option<bool>,
    /// `true` when `other` is a pristine native Set (built-in size/has/keys,
    /// not a Proxy). Then no guest callback runs during the algebra, so
    /// neither operand can be mutated mid-iteration: membership is a direct
    /// index probe and the receiver is never re-snapshotted per step.
    pub pristine:bool,
    /// `other`'s [[SetData]] snapshot + hash index, built once when
    /// `pristine`. Used by the has-branch (intersection/difference/
    /// isSubsetOf/isDisjointFrom) to answer membership without a guest
    /// `has()` call. Empty unless `pristine`.
    pub other_snap:Vec<Value>,
    pub other_idx:KeyIndex,
}
impl SetAlgebraState {
    pub fn visit_values(&self,mut f:impl FnMut(&Value)){
        for v in [&self.receiver,&self.other,&self.has,&self.keys,&self.iter,&self.next,&self.current]{f(v);}
        for v in &self.own{f(v);}
        for v in &self.output{f(v);}
        for v in &self.other_snap{f(v);}
    }
    pub fn visit_values_mut(&mut self,mut f:impl FnMut(&mut Value)){
        for v in [&mut self.receiver,&mut self.other,&mut self.has,&mut self.keys,&mut self.iter,&mut self.next,&mut self.current]{f(v);}
        for v in &mut self.own{f(v);}
        for v in &mut self.output{f(v);}
        for v in &mut self.other_snap{f(v);}
    }
}

impl Interpreter {
    pub(crate) fn vm_set_algebra_start(&mut self,module:&BytecodeModule,
        receiver:Value,op:&str,other:Value)->Result<BuiltinOutcome,String>{
        let Value::Object(o)=&receiver else{
            return Err("TypeError: incompatible Set receiver".into());
        };
        if self.collection_kind(*o)!=Some("Set"){
            return Err("TypeError: incompatible Set receiver".into());
        }
        if !self.reflect_object(&other){
            return Err("TypeError: GetSetRecord needs an object".into());
        }
        // GetSetRecord(other) runs before the SetData snapshot is taken.
        // Its size/has/keys getters can mutate this Set and those mutations
        // must be reflected in the newly created result.
        let own=Vec::new();
        let output=Vec::new();
        let w=SetAlgebraState{
            receiver,other,op:op.into(),size:0.,has:Value::Undefined,keys:Value::Undefined,
            iter:Value::Undefined,next:Value::Undefined,current:Value::Undefined,
            own,output,own_idx:KeyIndex::new(),output_idx:KeyIndex::new(),
            output_dead:Vec::new(),cursor:0,phase:0,answer:None,
            pristine:false,other_snap:Vec::new(),other_idx:KeyIndex::new()
        };
        self.vm_set_algebra_drive(module,w,None)
    }

    fn vm_set_work_pop(&mut self)->Result<SetAlgebraState,String>{
        match self.frames.last_mut().and_then(|f|f.pending_collection.pop()){
            Some(CollectionCallback::SetAlgebra(s))=>Ok(s),
            _=>Err("missing Set algebra continuation".into())
        }
    }

    /// SameValueZero with a heap-free fast path: two primitive keys decide
/// without a single heap probe, which is the common case for Set members.
    fn vm_set_same_value(&self,a:&Value,b:&Value)->bool{
        same_value_zero(&self.heap,a,b)
    }

    /// Whether `other` is a pristine native Set: a real Set (not a Proxy)
    /// whose `has`/`keys` are the built-in methods. Then no guest callback
    /// runs during the algebra, so neither operand can be mutated
    /// mid-iteration and membership can be answered by a direct index probe
    /// over a single snapshot instead of a per-step re-snapshot plus a guest
    /// `has()` call. The size getter (already read by now) may still have
    /// been a one-shot accessor, but it ran before this snapshot, so the
    /// snapshot reflects its effects exactly as the generic path would.
    fn vm_set_other_pristine(&self,w:&SetAlgebraState)->bool{
        let Value::Object(o)=&w.other else{return false};
        if self.collection_kind(*o)!=Some("Set"){return false;}
        if self.vm_is_proxy(&w.other){return false;}
        let has_ok=matches!(&w.has,Value::BuiltinMethod{method,..} if method=="SetProto.has");
        let keys_ok=matches!(&w.keys,Value::BuiltinMethod{method,..} if method=="SetProto.values");
        has_ok&&keys_ok
    }

    /// Membership in an indexed Vec: O(1) expected for hashable keys
    /// (strings/numbers/symbols/...), linear SameValueZero scan otherwise.
    /// `dead` marks tombstoned positions, which never match.
    fn vm_set_index_contains(&self,items:&[Value],idx:&KeyIndex,v:&Value,dead:Option<&[bool]>)->bool{
        let alive=|pos:usize|dead.map_or(true,|d|!d[pos]);
        match coll_hash_heap(&self.heap, v){
            Some(h)=>{
                for &slot in idx.bucket_slots(h){
                    let (_,pos)=idx.slots()[slot as usize];
                    if alive(pos)&&self.vm_set_same_value(&items[pos],v){return true;}
                }
                false
            }
            // Object/BigInt keys: heap identity, not hashable. Their equality
            // is a full scan, exactly as before.
            None=>items.iter().enumerate()
                .any(|(pos,x)|alive(pos)&&self.vm_set_same_value(x,v)),
        }
    }

    /// Rebuild `own`'s index from its contents (positions only; no GC roots).
    fn vm_set_own_index(&self,w:&mut SetAlgebraState){
        w.own_idx=coll_index_build_heap(&self.heap,&w.own);
    }
    /// Rebuild `output`'s index and its tombstone vector.
    fn vm_set_output_index(&self,w:&mut SetAlgebraState){
        w.output_idx=coll_index_build_heap(&self.heap,&w.output);
        w.output_dead=vec![false;w.output.len()];
    }

    /// Append `v` to the output set unless an equal live member exists.
    fn vm_set_output_add(&mut self,w:&mut SetAlgebraState,candidate:Value){
        if self.vm_set_index_contains(&w.output,&w.output_idx,&candidate,w.output_dead.as_slice().into()){
            return;
        }
        if let Some(h)=coll_hash_heap(&self.heap,&candidate){
            w.output_idx.insert(h,w.output.len());
        }
        w.output_dead.push(false);
        w.output.push(candidate);
    }

    /// Drop `v` from the output set, preserving order for every other entry.
    fn vm_set_output_remove(&mut self,w:&mut SetAlgebraState,v:&Value){
        if self.vm_set_index_contains(&w.output,&w.output_idx,v,w.output_dead.as_slice().into()){
            if let Some(h)=coll_hash_heap(&self.heap,v){
                for &slot in w.output_idx.bucket_slots(h){
                    let (_,pos)=w.output_idx.slots()[slot as usize];
                    if !w.output_dead[pos]&&self.vm_set_same_value(&w.output[pos],v){
                        w.output_dead[pos]=true;
                        return;
                    }
                }
            } else {
                // No heap hash (released object / builtin method): such a key
                // is absent from the bucket index, so tombstone its first live
                // SameValueZero match by a linear scan rather than drop the
                // removal silently.
                for pos in 0..w.output.len(){
                    if !w.output_dead[pos]&&self.vm_set_same_value(&w.output[pos],v){
                        w.output_dead[pos]=true;
                        return;
                    }
                }
            }
        }
    }

    fn vm_set_algebra_finish(&mut self,w:SetAlgebraState)->Result<BuiltinOutcome,String>{
        if matches!(w.op.as_str(),"isSubsetOf"|"isSupersetOf"|"isDisjointFrom"){
            return Ok(BuiltinOutcome::Direct(Value::Bool(w.answer.unwrap_or(true))));
        }
        // Build the result Set's entries directly. Re-adding each item with
        // `Set.prototype.add` costs one membership probe over the whole
        // (linear) entry list per item, i.e. O(n^2) for an n-element union.
        // One heap resolution per entry keeps this a single pass. The stored
        // pair layout (`[v, v]`) and the size field are exactly the ones
        // `vm_construct_map_set` creates, so iteration, `has`, `size` and
        // snapshots are unchanged.
        let output=self.vm_construct_map_set("Set",&[])?;
        let Value::Object(out_o)=output else{
            return Err("TypeError: incompatible Set result".into());
        };
        let entries=match heap_get(&self.heap,out_o)?.fields.first(){
            Some(Value::Object(e))=>*e,
            _=>return Err("TypeError: incompatible Set entries".into()),
        };
        let mut count:usize=0;
        for (v,dead) in w.output.into_iter().zip(w.output_dead.into_iter()){
            if dead{continue;}
            // `Set.prototype.add` normalizes -0 to +0 on the way in, so the
            // stored key must be normalized exactly as the re-add path did.
            let v=crate::runtime::collections::normalize_key(v);
            let pair=self.vm_new_array(2)?;
            let Value::Object(pair_o)=pair else{
                return Err("TypeError: incompatible Set entry".into());
            };
            {
                let h=heap_get_mut(&mut self.heap,pair_o)?;
                h.fields[0]=v.clone();
                h.fields[1]=v;
            }
            // The entries handle is stable, but re-resolve the object: the
            // allocation above may have run a GC safepoint.
            heap_get_mut(&mut self.heap,entries)?.fields.push(pair);
            count+=1;
        }
        heap_get_mut(&mut self.heap,out_o)?.fields[1]=crate::vm::helpers::int_or_float(count as i64);
        Ok(BuiltinOutcome::Direct(output))
    }

    pub(crate) fn vm_set_algebra_drive(&mut self,module:&BytecodeModule,
        mut w:SetAlgebraState,mut delivered:Option<Value>)->Result<BuiltinOutcome,String>{
        macro_rules! guest {($fun:expr,$this:expr,$args:expr,$phase:expr)=>{{
            w.phase=$phase;
            self.frames.last_mut().ok_or("Set algebra caller absent")?
                .pending_collection.push(CollectionCallback::SetAlgebra(w));
            let outcome=self.call_function_value(module,$fun,$this,$args);
            match outcome {
                Ok(BuiltinOutcome::Direct(v))=>{
                    w=self.vm_set_work_pop()?;
                    delivered=Some(v);
                    continue;
                }
                Ok(BuiltinOutcome::Pushed)=>return Ok(BuiltinOutcome::Pushed),
                Ok(BuiltinOutcome::Raise(v))=>{
                    self.vm_set_work_pop()?;
                    return Ok(BuiltinOutcome::Raise(v));
                }
                Err(e)=>{self.vm_set_work_pop()?;return Err(e);}
            }
        }};}
        // GetSetRecord and iterator property accesses are observable [[Get]],
        // not raw proxy-shell slots. Use the existing resumable Reflect.get
        // guest path when the receiver is Proxy, so nested get traps, getter
        // callbacks and moving-GC roots are handled by the canonical VM ABI.
        // The ordinary, non-Proxy path remains unchanged.
        macro_rules! proxy_get {
            ($target:expr,$key:expr,$next:expr)=>{{
                let target=$target;
                if self.vm_is_proxy(&target){
                    let reflect_get=Value::BuiltinMethod{
                        method:"Reflect.get".into(),
                        receiver:Box::new(Value::Undefined),
                    };
                    guest!(reflect_get,Value::Undefined,
                        vec![target,Value::String($key.into())],$next);
                }
            }};
        }
        loop {
            match w.phase {
                0=>{
                    proxy_get!(w.other.clone(),"size",1);
                    match self.vm_get_prop_or_accessor(w.other.clone(),Value::String("size".into()))?{
                        PropOutcome::Value(v)=>{w.phase=1;delivered=Some(v);continue;}
                        PropOutcome::Getter(f,this_arg)=>guest!(f,this_arg,Vec::new(),1),
                    }
                }
                1=>{
                    let val=delivered.take().ok_or("Set-like size missing")?;
                    if crate::runtime::coercion::primitive_to_number(&val).is_some(){
                        w.phase=80;delivered=Some(val);continue;
                    }
                    if !self.reflect_object(&val){
                        return Err("TypeError: Set-like size needs numeric coercion".into());
                    }
                    // ToPrimitive(number): @@toPrimitive, valueOf, toString
                    // are guest-visible; never pretend a JS object's size is
                    // its native Set internal slot.
                    w.current=val;w.phase=70;continue;
                }
                70=>{
                    let obj=w.current.clone();
                    match self.vm_get_prop_or_accessor(obj,
                        Value::Symbol(crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap()))?{
                        PropOutcome::Value(v)=>{w.phase=71;delivered=Some(v);continue;}
                        PropOutcome::Getter(f,recv)=>guest!(f,recv,Vec::new(),71),
                    }
                }
                71=>{
                    let method=delivered.take().ok_or("missing @@toPrimitive method")?;
                    if matches!(method,Value::Null|Value::Undefined){w.phase=73;continue;}
                    if !self.reflect_callable(&method){return Err("TypeError: @@toPrimitive must be callable".into());}
                    let this=w.current.clone();
                    guest!(method,this,vec![Value::String("number".into())],72);
                }
                72=>{
                    let prim=delivered.take().ok_or("@@toPrimitive returned no value")?;
                    if self.reflect_object(&prim){return Err("TypeError: @@toPrimitive must return primitive".into());}
                    w.phase=80;delivered=Some(prim);continue;
                }
                73=>{
                    let obj=w.current.clone();
                    match self.vm_get_prop_or_accessor(obj,Value::String("valueOf".into()))?{
                        PropOutcome::Value(v)=>{w.phase=74;delivered=Some(v);continue;}
                        PropOutcome::Getter(f,recv)=>guest!(f,recv,Vec::new(),74),
                    }
                }
                74=>{
                    let method=delivered.take().ok_or("missing valueOf method")?;
                    if !self.reflect_callable(&method){w.phase=76;continue;}
                    let this=w.current.clone();guest!(method,this,Vec::new(),75);
                }
                75=>{
                    let result=delivered.take().ok_or("missing valueOf result")?;
                    if !self.reflect_object(&result){w.phase=80;delivered=Some(result);continue;}
                    w.phase=76;continue;
                }
                76=>{
                    let obj=w.current.clone();
                    match self.vm_get_prop_or_accessor(obj,Value::String("toString".into()))?{
                        PropOutcome::Value(v)=>{w.phase=77;delivered=Some(v);continue;}
                        PropOutcome::Getter(f,recv)=>guest!(f,recv,Vec::new(),77),
                    }
                }
                77=>{
                    let method=delivered.take().ok_or("missing toString method")?;
                    if !self.reflect_callable(&method){return Err("TypeError: cannot convert Set-like size to primitive".into());}
                    let this=w.current.clone();guest!(method,this,Vec::new(),78);
                }
                78=>{
                    let prim=delivered.take().ok_or("missing toString result")?;
                    if self.reflect_object(&prim){return Err("TypeError: cannot convert Set-like size to primitive".into());}
                    w.phase=80;delivered=Some(prim);continue;
                }
                80=>{
                    let primitive=delivered.take().ok_or("missing size primitive")?;
                    let n=crate::runtime::coercion::primitive_to_number(&primitive)
                        .ok_or("TypeError: Set-like size is not a primitive")??;
                    if n.is_nan(){return Err("TypeError: Set-like size is NaN".into());}
                    if n<0.{return Err("RangeError: Set-like size cannot be negative".into());}
                    w.current=Value::Undefined;
                    w.size=n.trunc();w.phase=2;continue;
                }
                2=>{
                    proxy_get!(w.other.clone(),"has",3);
                    match self.vm_get_prop_or_accessor(w.other.clone(),Value::String("has".into()))?{
                        PropOutcome::Value(v)=>{w.phase=3;delivered=Some(v);continue;}
                        PropOutcome::Getter(f,this_arg)=>guest!(f,this_arg,Vec::new(),3)
                    }
                }
                3=>{
                    let has=delivered.take().ok_or("Set-like has missing")?;
                    if !self.reflect_callable(&has){return Err("TypeError: Set-like has not callable".into());}
                    w.has=has;w.phase=4;continue;
                }
                4=>{
                    proxy_get!(w.other.clone(),"keys",5);
                    match self.vm_get_prop_or_accessor(w.other.clone(),Value::String("keys".into()))?{
                        PropOutcome::Value(v)=>{w.phase=5;delivered=Some(v);continue;}
                        PropOutcome::Getter(f,this_arg)=>guest!(f,this_arg,Vec::new(),5)
                    }
                }
                5=>{
                    let keys=delivered.take().ok_or("Set-like keys missing")?;
                    if !self.reflect_callable(&keys){return Err("TypeError: Set-like keys not callable".into());}
                    w.keys=keys;
                    let Value::Object(own_o)=&w.receiver else{
                        return Err("TypeError: incompatible Set receiver".into());
                    };
                    w.own=self.vm_set_snapshot(*own_o)?;
                    self.vm_set_own_index(&mut w);
                    // Pristine fast path: a native-Set `other` with built-in
                    // has/keys runs no guest callback, so neither operand can
                    // be mutated mid-iteration and membership is a direct
                    // index probe (no per-step re-snapshot, no guest has()).
                    w.pristine=self.vm_set_other_pristine(&w);
                    if matches!(w.op.as_str(),"union"|"symmetricDifference"){
                        w.output=w.own.clone();
                        self.vm_set_output_index(&mut w);
                    }
                    let own_len=w.own.len() as f64;
                    let no_scan=match w.op.as_str(){
                        "isSubsetOf" if own_len>w.size=>Some(false),
                        "isSupersetOf" if own_len<w.size=>Some(false),
                        _=>None
                    };
                    if let Some(answer)=no_scan{
                        w.answer=Some(answer);return self.vm_set_algebra_finish(w);
                    }
                    let has_branch=match w.op.as_str(){
                        "intersection"|"difference"|"isDisjointFrom"=>own_len<=w.size,
                        "isSubsetOf"=>true,
                        _=>false
                    };
                    if w.op=="difference" && !has_branch{
                        w.output=w.own.clone();
                        self.vm_set_output_index(&mut w);
                    }
                    // The has-branch answers "is own[k] in other?"; for a
                    // pristine other that is one index probe over a single
                    // snapshot, so build it now (the keys branch never needs
                    // it and leaves it empty).
                    if w.pristine && has_branch{
                        let Value::Object(other_o)=&w.other else{
                            return Err("TypeError: incompatible Set-like".into());
                        };
                        let other_o=*other_o;
                        w.other_snap=self.vm_set_snapshot(other_o)?;
                        w.other_idx=coll_index_build_heap(&self.heap,&w.other_snap);
                    }
                    w.phase=if has_branch{10}else{20};continue;
                }
                10=>{
                    if w.pristine{
                        // other is a pristine native Set: iterate the
                        // receiver snapshot directly (it cannot change) and
                        // answer membership with one index probe over other's
                        // snapshot — no per-step re-snapshot, no guest has().
                        if w.cursor>=w.own.len(){
                            w.answer=Some(true);
                            return self.vm_set_algebra_finish(w);
                        }
                        w.current=w.own[w.cursor].clone();
                        let present=self.vm_set_index_contains(&w.other_snap,&w.other_idx,&w.current,None);
                        delivered=Some(Value::Bool(present));
                        w.phase=11;continue;
                    }
                    // Set.prototype.difference iterates the COPY of this
                    // SetData, not the receiver Set that a guest has()
                    // callback is free to clear or refill. A snapshot made
                    // after GetSetRecord is already stored in `w.own`; visit
                    // all its original keys in order even when the receiver
                    // mutates. Intersection and predicate methods continue
                    // following live receiver SetData, as specified.
                    if w.op=="difference" {
                        if w.cursor>=w.own.len(){
                            w.answer=Some(true);
                            return self.vm_set_algebra_finish(w);
                        }
                        w.current=w.own[w.cursor].clone();
                        let func=w.has.clone();
                        let recv=w.other.clone();
                        let item=w.current.clone();
                        guest!(func,recv,vec![item],11);
                    }
                    // A Set iterator visits a live SetData sequence.
                    // A guest has() callback may delete values before the
                    // cursor reaches them, and may append new values. The VM
                    // retains identity and ordering for already observed
                    // entries while suppressing deleted upcoming entries.
                    // The merge and the cursor scan use a hash index over
                    // `live`, so one iteration costs O(|live| + skipped)
                    // instead of O(|own| * |live|).
                    let Value::Object(receiver)=&w.receiver else{
                        return Err("TypeError: incompatible Set receiver".into());
                    };
                    let live=self.vm_set_snapshot(*receiver)?;
                    let live_idx=coll_index_build_heap(&self.heap,&live);
                    for v in &live{
                        if !self.vm_set_index_contains(&w.own,&w.own_idx,v,None){
                            if let Some(h)=coll_hash_heap(&self.heap,v){w.own_idx.insert(h,w.own.len());}
                            w.own.push(v.clone());
                        }
                    }
                    while w.cursor<w.own.len() &&
                        !self.vm_set_index_contains(&live,&live_idx,&w.own[w.cursor],None){
                        w.cursor+=1;
                    }
                    if w.cursor>=w.own.len(){
                        w.answer=Some(true);
                        return self.vm_set_algebra_finish(w);
                    }
                    w.current=w.own[w.cursor].clone();
                    let func=w.has.clone();
                    let recv=w.other.clone();
                    let item=w.current.clone();
                    guest!(func,recv,vec![item],11);
                }
                11=>{
                    let present=to_boolean_heap(&self.heap,
                        &delivered.take().ok_or("Set-like has result missing")?);
                    match w.op.as_str(){
                        "intersection" if present=>{
                            let x=w.current.clone();self.vm_set_output_add(&mut w,x);
                        }
                        "difference" if !present=>{
                            let x=w.current.clone();self.vm_set_output_add(&mut w,x);
                        }
                        "isSubsetOf" if !present=>{
                            w.answer=Some(false);return self.vm_set_algebra_finish(w);
                        }
                        "isDisjointFrom" if present=>{
                            w.answer=Some(false);return self.vm_set_algebra_finish(w);
                        }
                        _=>{}
                    }
                    w.cursor+=1;w.phase=10;continue;
                }
                20=>{
                    let method=w.keys.clone();let recv=w.other.clone();
                    guest!(method,recv,Vec::new(),21);
                }
                21=>{
                    let iter=delivered.take().ok_or("Set-like keys result missing")?;
                    if !self.reflect_object(&iter){return Err("TypeError: Set-like keys did not return iterator object".into());}
                    w.iter=iter;w.phase=22;continue;
                }
                22=>{
                    proxy_get!(w.iter.clone(),"next",23);
                    match self.vm_get_prop_or_accessor(w.iter.clone(),Value::String("next".into()))?{
                        PropOutcome::Value(v)=>{w.phase=23;delivered=Some(v);continue;}
                        PropOutcome::Getter(f,recv)=>guest!(f,recv,Vec::new(),23)
                    }
                }
                23=>{
                    w.next=delivered.take().ok_or("Set-like iterator next missing")?;
                    // ECMAScript Set.prototype.union / symmetricDifference:
                    // snapshot the live receiver [[SetData]] AFTER acquiring
                    // the iterator's `next` method. The observable getter
                    // can clear/add receiver keys; an earlier snapshot would
                    // incorrectly preserve deleted entries. `difference` and
                    // the predicate methods retain their independent branch
                    // selection and iteration semantics unchanged.
                    if matches!(w.op.as_str(),"union"|"symmetricDifference") {
                        let Value::Object(receiver)=&w.receiver else {
                            return Err("TypeError: incompatible Set receiver".into());
                        };
                        w.own=self.vm_set_snapshot(*receiver)?;
                        self.vm_set_own_index(&mut w);
                        w.output=w.own.clone();
                        self.vm_set_output_index(&mut w);
                    }
                    w.phase=24;continue;
                }
                24=>{
                    if !self.reflect_callable(&w.next){return Err("TypeError: Set-like next not callable".into());}
                    let method=w.next.clone();let recv=w.iter.clone();
                    guest!(method,recv,Vec::new(),25);
                }
                25=>{
                    let res=delivered.take().ok_or("Set-like iterator result missing")?;
                    if !self.reflect_object(&res){return Err("TypeError: Set-like iterator result not object".into());}
                    w.current=res.clone();
                    proxy_get!(res.clone(),"done",26);
                    match self.vm_get_prop_or_accessor(res,Value::String("done".into()))?{
                        PropOutcome::Value(v)=>{w.phase=26;delivered=Some(v);continue;}
                        PropOutcome::Getter(f,recv)=>guest!(f,recv,Vec::new(),26)
                    }
                }
                26=>{
                    let done=delivered.take().ok_or("Set-like done missing")?;
                    if to_boolean_heap(&self.heap,&done){
                        w.answer=Some(true);return self.vm_set_algebra_finish(w);
                    }
                    let res=w.current.clone();
                    proxy_get!(res.clone(),"value",27);
                    match self.vm_get_prop_or_accessor(res,Value::String("value".into()))?{
                        PropOutcome::Value(v)=>{w.phase=27;delivered=Some(v);continue;}
                        PropOutcome::Getter(f,recv)=>guest!(f,recv,Vec::new(),27)
                    }
                }
                27=>{
                    let x=delivered.take().ok_or("Set-like value missing")?;
                    // The Set-like iterator may mutate the RECEIVER between
                    // yields. In the keys branch, membership-sensitive
                    // operations inspect live [[SetData]], not the copy
                    // created for their result. In particular deleting c
                    // from the receiver must not erase c from the fresh
                    // symmetricDifference result when the other iterator
                    // subsequently yields c.
                    let present=if w.pristine{
                        // pristine other: the receiver cannot be mutated by
                        // the iteration, so membership is one index probe
                        // over the stable receiver snapshot — no per-yield
                        // re-snapshot, no linear scan.
                        self.vm_set_index_contains(&w.own,&w.own_idx,&x,None)
                    }else if matches!(w.op.as_str(),"symmetricDifference"|"intersection"|
                        "isSupersetOf"|"isDisjointFrom"){
                        let Value::Object(o)=&w.receiver else{
                            return Err("TypeError: incompatible Set receiver".into());
                        };
                        // A fresh snapshot per yield: the guest callback may
                        // have mutated the receiver since the last one. One
                        // scan with the heap-free comparison; an index would
                        // cost as much to build as the scan it replaces.
                        let live=self.vm_set_snapshot(*o)?;
                        live.iter().any(|v|self.vm_set_same_value(v,&x))
                    }else{
                        self.vm_set_index_contains(&w.own,&w.own_idx,&x,None)
                    };
                    match w.op.as_str(){
                        "union"=>self.vm_set_output_add(&mut w,x),
                        "intersection" if present=>self.vm_set_output_add(&mut w,x),
                        "difference"=>self.vm_set_output_remove(&mut w,&x),
                        "symmetricDifference"=>{
                            // Duplicates from other.keys() must not toggle
                            // membership repeatedly: the membership test is
                            // against the original receiver SetData, not the
                            // evolving output Set.
                            if present{
                                self.vm_set_output_remove(&mut w,&x);
                            }else{
                                self.vm_set_output_add(&mut w,x);
                            }
                        }
                        "isSupersetOf" if !present=>{
                            w.answer=Some(false);w.phase=40;continue;
                        }
                        "isDisjointFrom" if present=>{
                            w.answer=Some(false);w.phase=40;continue;
                        }
                        _=>{}
                    }
                    w.phase=24;continue;
                }
                40=>{
                    proxy_get!(w.iter.clone(),"return",41);
                    match self.vm_get_prop_or_accessor(w.iter.clone(),Value::String("return".into()))?{
                        PropOutcome::Value(v)=>{w.phase=41;delivered=Some(v);continue;}
                        PropOutcome::Getter(f,recv)=>guest!(f,recv,Vec::new(),41)
                    }
                }
                41=>{
                    let ret=delivered.take().ok_or("Set-like return missing")?;
                    if matches!(ret,Value::Null|Value::Undefined){
                        return self.vm_set_algebra_finish(w);
                    }
                    if !self.reflect_callable(&ret){return Err("TypeError: Set-like return not callable".into());}
                    let recv=w.iter.clone();
                    guest!(ret,recv,Vec::new(),42);
                }
                42=>{
                    let res=delivered.take().ok_or("Set-like return result missing")?;
                    if !self.reflect_object(&res){return Err("TypeError: Set-like return must return object".into());}
                    return self.vm_set_algebra_finish(w);
                }
                _=>return Err("invalid Set-like continuation phase".into()),
            }
        }
    }
}

