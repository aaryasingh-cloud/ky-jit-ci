//! Shared collection key algorithms; ordered collection storage and iterators
//! still need a unified callback-capable protocol.
use crate::runtime::value::Value;
#[inline]
pub fn normalize_key(v:Value)->Value{
    match v{Value::Number(n)|Value::Float(n) if n==0.0=>Value::Number(0.),v=>v}
}

/// Deleted slots remain empty until collection storage can be compacted
/// without invalidating any live cursor.
pub fn next_live_index(slots: &[Value], cursor: usize) -> Option<usize> {
    slots.get(cursor..)?.iter().position(|v| !matches!(v, Value::TdzSentinel))
        .map(|offset| cursor + offset)
}

/// Raw index of the `skip`-th live entry at or after `start`, for an
/// insertion-ordered entry vector of `len` entries whose liveness is
/// `is_live(i)`. `None` when fewer than `skip + 1` live entries remain.
///
/// The native `Map.forEach`/iterator walk asks for the 0th, 1st, 2nd, … live
/// entry in turn. Resuming the previous answer (`start` just past it, `skip`
/// zero) turns the whole walk into one pass over the entries; re-scanning from
/// the front for every element made it quadratic in the entry count.
#[inline]
pub fn live_entry_after<F: Fn(usize) -> bool>(
    len: usize,
    start: usize,
    skip: usize,
    is_live: F,
) -> Option<usize> {
    let mut skip = skip;
    let mut i = start;
    while i < len {
        if is_live(i) {
            if skip == 0 {
                return Some(i);
            }
            skip -= 1;
        }
        i += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn live_cursor_skips_only_tombstones() {
        let slots=[Value::TdzSentinel,Value::Undefined,Value::TdzSentinel,Value::Int(2)];
        assert_eq!(next_live_index(&slots,0),Some(1));
        assert_eq!(next_live_index(&slots,2),Some(3));
        assert_eq!(next_live_index(&slots,4),None);
        assert_eq!(next_live_index(&slots,5),None);
    }
    #[test]
    fn live_entry_after_walks_in_order_and_resumes() {
        let live=[true,false,true,true,false,true];
        let walk=|j:usize|live_entry_after(live.len(),0,j,|i|live[i]);
        assert_eq!((0..4).map(walk).collect::<Vec<_>>(),vec![Some(0),Some(2),Some(3),Some(5)]);
        assert_eq!(walk(4),None);
        // Resuming from just past a hit answers the same entry a full scan would.
        assert_eq!(live_entry_after(live.len(),3,0,|i|live[i]),Some(3));
        assert_eq!(live_entry_after(live.len(),4,1,|i|live[i]),Some(5));
        assert_eq!(live_entry_after(live.len(),6,0,|i|live[i]),None);
    }
}

/// Spec-ordered source/destination index for splice movement. Coercion and
/// guest Has/Get/Set/Delete operations remain in the caller's continuation.
#[inline]
pub fn splice_move_pair(len:usize,start:usize,delete:usize,insert:usize,cursor:usize)->Option<(usize,usize)>{
    let extent=len.checked_sub(start)?.checked_sub(delete)?;
    if cursor>=extent||insert==delete{return None;}
    if insert<delete{
        let from=start.checked_add(delete)?.checked_add(cursor)?;
        let to=start.checked_add(insert)?.checked_add(cursor)?;
        Some((from,to))
    }else{
        let from=len.checked_sub(cursor)?.checked_sub(1)?;
        let to=from.checked_sub(delete)?.checked_add(insert)?;
        Some((from,to))
    }
}

/// Resolve splice deletion count after the caller has performed observable coercion.
/// Reused by the reference interpreter and the JX-VM continuation adapter.
pub fn splice_delete_count(len:usize,start:usize,argc:usize,number:f64)->usize{
    if argc==0{0}else if argc==1{len.saturating_sub(start)}else if number.is_nan(){0}
    else{number.trunc().max(0.0).min(len.saturating_sub(start) as f64) as usize}
}

/// The numeric view of a value for SameValueZero: exactly the operands
/// `runtime::coercion::numeric_same_value` can decide (Int/Float/Number),
/// with the i32 widened to f64 as that comparison does.
#[inline]
fn numeric(v:&Value)->Option<f64>{
    match v{
        Value::Int(i)=>Some(*i as f64),
        Value::Float(f)|Value::Number(f)=>Some(*f),
        _=>None,
    }
}

/// SameValueZero for the cases that never need the heap: two primitives, or
/// two closures with identical function/environment ids. Returns `None` when
/// heap resolution is required (object identity, BigInt digit equality, bound
/// builtin method receivers), leaving that decision to the caller.
///
/// The decisions mirror `vm::helpers::same_value_heap` exactly — that is
/// `numeric_same_value(a, b, zero_equal = true)` followed by `same_value`
/// (`numeric_same_value(a, b, false)` then `strict_eq`) — so a `Some(_)`
/// answer here is always the full answer, and this fast path can never
/// disagree with the heap-aware fallback.
#[inline]
pub fn same_value_zero_fast(a:&Value,b:&Value)->Option<bool>{
    use Value::*;
    // Both numeric: Int/Float/Number all live in one f64 equality class,
    // so -0 == +0 and NaN == NaN exactly as SameValueZero requires.
    if let (Some(x),Some(y))=(numeric(a),numeric(b)){
        return Some((x.is_nan()&&y.is_nan())||x==y);
    }
    match (a,b){
        (Bool(x),Bool(y))=>Some(x==y),
        (Null,Null)|(Undefined,Undefined)=>Some(true),
        (String(x),String(y))=>Some(x==y),
        (Utf16String(x),Utf16String(y))=>Some(x==y),
        (String(x),Utf16String(y))|(Utf16String(y),String(x))=>{
            Some(y.iter().copied().eq(x.encode_utf16()))
        }
        (Symbol(x),Symbol(y))=>Some(x==y),
        (Closure{func:x,env:xe},Closure{func:y,env:ye})=>Some(x==y&&xe==ye),
        // `strict_eq` has no TDZ arm, so a TDZ sentinel never equals itself;
        // a collection never stores one as a key, but keep the answer exact.
        (TdzSentinel,TdzSentinel)=>Some(false),
        // Two DIFFERENT primitive kinds are never SameValueZero-equal
        // (`strict_eq` answers false for every mixed pair), so this side of
        // the decision is also heap-free.
        (Int(_)|Float(_)|Number(_)|Bool(_)|Null|Undefined|String(_)|Utf16String(_)|Symbol(_),
         Int(_)|Float(_)|Number(_)|Bool(_)|Null|Undefined|String(_)|Utf16String(_)|Symbol(_))=>Some(false),
        // Object / BigInt / bound builtin methods: heap resolution required.
        _=>None,
    }
}

/// SameValueZero for collection keys, heap-aware: decides without touching
/// the heap whenever both operands are primitives (the hot case) and only
/// resolves heap-dependent identity (BigInt digit equality, object identity)
/// when at least one side is heap-resident. Semantics are exactly those of
/// the previous `numeric_same_value(.., true)` + `same_value_heap` pair.
#[inline]
pub fn same_value_zero(heap:&crate::runtime::value::Heap,a:&Value,b:&Value)->bool{
    if let Some(answer)=same_value_zero_fast(a,b){return answer;}
    crate::vm::helpers::same_value_heap(heap,a,b)
}

/// Hash of a collection key, consistent with SameValueZero equality: equal
/// keys hash equal. Returns `None` for keys whose equality needs the heap
/// (object identity, BigInt digits, bound builtin methods) — callers must
/// fall back to a linear SameValueZero scan for those.
///
/// Canonicalization matches the equality relation exactly:
///   * Int/Float/Number -> the f64 bits, with -0 unified to +0 and every
///     NaN payload collapsed to one canonical NaN (SameValueZero treats all
///     NaNs as equal, and -0 as equal to +0);
///   * String / Utf16String -> the UTF-16 code units, which is the
///     representation `strict_eq` compares, so equal strings in either
///     representation share one hash;
///   * Bool/Null/Undefined/Symbol/Closure -> their discriminant payload.
pub fn key_hash(v:&Value)->Option<u64>{
    use crate::vm::fast_hash::FxHasher;
    use std::hash::Hasher;
    let mut h=FxHasher::default();
    match v{
        Value::Int(i)=>{
            h.write_u64(0x1);h.write_u64((*i as f64).to_bits());
        }
        Value::Float(f)|Value::Number(f)=>{
            let bits=if *f==0.0{0.0f64.to_bits()}
                else if f.is_nan(){0x7ff8_0000_0000_0000}
                else{f.to_bits()};
            h.write_u64(0x1);h.write_u64(bits);
        }
        Value::String(s)=>{
            h.write_u64(0x2);
            for unit in s.encode_utf16(){h.write_u32(unit as u32);}
        }
        Value::Utf16String(u)=>{
            h.write_u64(0x2);
            for unit in u.iter(){h.write_u32(*unit as u32);}
        }
        Value::Bool(b)=>{h.write_u64(0x3);h.write_u64(*b as u64);}
        Value::Null=>{h.write_u64(0x4);}
        Value::Undefined=>{h.write_u64(0x5);}
        Value::Symbol(id)=>{h.write_u64(0x6);h.write_u64(*id);}
        Value::Closure{func,env}=>{h.write_u64(0x7);h.write_usize(*func);h.write_usize(*env);}
        // Object / BigInt / bound builtin methods: identity needs the heap.
        _=>return None,
    }
    Some(h.finish())
}

/// Hash of a collection key consistent with SameValueZero, **including object
/// keys**, for callers that hold the heap.
///
/// [`key_hash`] answers `None` for every object because it has no heap to ask
/// for an object's identity, so an object-keyed `Map`/`Set` fell back to a
/// linear SameValueZero scan for every lookup *and* — worse — could not treat
/// a bucket miss as authoritative, which made inserting `n` fresh object keys
/// O(n^2) (`Set.add({})` x 10 000 = 18 s on the pre-change binary).
///
/// The missing ingredient is a hash of an object that is (a) stable for the
/// object's lifetime and (b) unchanged when the compacting collector moves it.
/// `Heap::identity_hash` supplies exactly that: a lazily assigned word stored
/// in the object's own payload record, which travels with the object through
/// `compact_live` (a `Legacy` record is moved whole) and is untouched by a
/// `Gc` evacuation (the slot keeps its handle and payload). An address or an
/// arena index would NOT do — both are rewritten by compaction, and a hash
/// that changes after a collection is a **lost key**.
///
/// Completeness: `same_value_heap` equates two distinct `Value::Object`s only
/// when they are BigInt primitives with equal digits (`same_value` compares
/// the handle for every other object). BigInt primitives are therefore kept
/// out of the identity buckets — they answer `None` here and stay on the
/// exact linear scan, so a miss can never hide one. Every other class is
/// hashed by [`key_hash`], and cross-class pairs are never SameValueZero, so
/// "equal keys hash equal" holds for the whole relation.
pub fn key_hash_heap(heap:&crate::runtime::value::Heap,v:&Value)->Option<u64>{
    use crate::vm::fast_hash::FxHasher;
    use std::hash::Hasher;
    if let Value::Object(o)=v{
        // BigInt primitive: equality is by digits, not identity. Fail closed.
        if crate::vm::helpers::bigint_digits(heap,v).is_some(){return None;}
        let id=heap.identity_hash(*o)?;
        let mut h=FxHasher::default();
        // Domain tag 0x8: disjoint from every primitive tag in `key_hash`.
        h.write_u64(0x8);h.write_u64(id);
        return Some(h.finish());
    }
    key_hash(v)
}

/// Bucketed index over a `Vec<Value>` side table for SameValueZero
/// membership, keyed on `key_hash`. Non-hashable keys (objects, BigInts,
/// bound builtin methods) are excluded from the buckets and matched with a
/// linear scan by the caller via [`KeyIndex::find`] returning `None`.
///
/// Buckets store positions into the owning Vec; the index never holds a
/// `Value`, so it needs no GC roots and stays valid across allocation.
/// The owning Vec must be append-only: `own`/`output` in the Set algebra
/// continuation only ever push (removals are tombstoned by the caller).
#[derive(Clone,Debug)]
pub struct KeyIndex {
    slots:Vec<(u64,usize)>,
    buckets:Vec<Vec<u32>>,
    mask:usize,
}

impl Default for KeyIndex {
    fn default()->Self{Self::new()}
}

impl KeyIndex {
    pub fn new()->Self{Self{slots:Vec::new(),buckets:Vec::new(),mask:0}}

    /// Index every hashable entry of `items`.
    pub fn build(items:&[Value])->Self{
        let mut idx=Self::with_capacity(items.len());
        for (pos,v) in items.iter().enumerate(){
            if let Some(h)=key_hash(v){idx.insert(h,pos);}
        }
        idx
    }

    pub fn with_capacity(n:usize)->Self{
        let want=(n.saturating_mul(2)).max(8);
        let buckets=want.next_power_of_two();
        Self{slots:Vec::with_capacity(n),buckets:vec![Vec::new();buckets],mask:buckets-1}
    }

    pub fn len(&self)->usize{self.slots.len()}
    pub fn is_empty(&self)->bool{self.slots.is_empty()}

    /// Record that `items[pos]` has hash `h`. The caller must have already
    /// established that no equal key is present.
    pub fn insert(&mut self,h:u64,pos:usize){
        let slot=self.slots.len() as u32;
        self.slots.push((h,pos));
        if self.buckets.is_empty(){self.grow();}
        let b=(h as usize)&self.mask;
        self.buckets[b].push(slot);
        if self.slots.len()>self.buckets.len(){self.grow();}
    }

    /// A position whose key is *hash-equal* to `h`, if any. The caller must
    /// still confirm the full SameValueZero relation at that position (and
    /// scan the bucket for the other hash-equal entries).
    pub fn bucket_slots(&self,h:u64)->&[u32]{
        if self.buckets.is_empty(){return &[];}
        &self.buckets[(h as usize)&self.mask]
    }

    pub fn slots(&self)->&[(u64,usize)]{&self.slots}

    fn grow(&mut self){
        let want=(self.slots.len().saturating_mul(2)).max(8).next_power_of_two();
        self.buckets=vec![Vec::new();want];
        self.mask=want-1;
        for (i,(h,_)) in self.slots.iter().enumerate(){
            let b=(*h as usize)&self.mask;
            self.buckets[b].push(i as u32);
        }
    }
}

#[cfg(test)]
mod key_algo_tests{
    use super::*;
    use crate::runtime::value::Heap;

    /// Two keys that are SameValueZero-equal must share one hash, and two
    /// keys that are not equal must never be reported equal by the fast path.
    fn eq(a:&Value,b:&Value)->Option<bool>{same_value_zero_fast(a,b)}

    #[test]
    fn numeric_class_is_one_equality_class(){
        assert_eq!(eq(&Value::Int(1),&Value::Float(1.0)),Some(true));
        assert_eq!(eq(&Value::Int(1),&Value::Number(1.0)),Some(true));
        assert_eq!(eq(&Value::Float(-0.0),&Value::Int(0)),Some(true));
        assert_eq!(eq(&Value::Float(f64::NAN),&Value::Number(f64::NAN)),Some(true));
        // A signalling/quiet NaN distinction is NOT observable: all NaNs are
        // one SameValueZero class, so both must hash identically.
        assert_eq!(key_hash(&Value::Float(f64::NAN)),key_hash(&Value::Number(-f64::NAN)));
        assert_eq!(eq(&Value::Float(0.5),&Value::Int(1)),Some(false));
        assert_eq!(key_hash(&Value::Int(1)),key_hash(&Value::Float(1.0)));
        assert_eq!(key_hash(&Value::Float(-0.0)),key_hash(&Value::Float(0.0)));
    }

    #[test]
    fn strings_hash_by_utf16_units(){
        assert_eq!(eq(&Value::String("a".into()),&Value::Utf16String(vec![0x61].into())),Some(true));
        assert_eq!(key_hash(&Value::String("a".into())),key_hash(&Value::Utf16String(vec![0x61].into())));
        assert_ne!(key_hash(&Value::String("a".into())),key_hash(&Value::String("b".into())));
        assert_eq!(eq(&Value::String("1".into()),&Value::Int(1)),Some(false));
    }

    #[test]
    fn distinct_primitive_kinds_never_match(){
        assert_eq!(eq(&Value::Bool(true),&Value::Int(1)),Some(false));
        assert_eq!(eq(&Value::Null,&Value::Undefined),Some(false));
        assert_eq!(eq(&Value::String("x".into()),&Value::Symbol(7)),Some(false));
        assert_eq!(eq(&Value::String("x".into()),&Value::Null),Some(false));
        assert_eq!(eq(&Value::Undefined,&Value::Undefined),Some(true));
        assert_eq!(eq(&Value::Bool(true),&Value::Bool(true)),Some(true));
        assert_eq!(eq(&Value::TdzSentinel,&Value::TdzSentinel),Some(false));
    }

    #[test]
    fn heap_kinds_defer(){
        // Object identity and BigInt digits need the heap: never decided here.
        assert_eq!(eq(&Value::Int(0),&Value::Object(crate::runtime::value::ObjectRef(0))),None);
        assert_eq!(key_hash(&Value::Object(crate::runtime::value::ObjectRef(0))),None);
        assert_eq!(key_hash(&Value::Closure{func:1,env:0}),key_hash(&Value::Closure{func:1,env:0}));
        assert_ne!(key_hash(&Value::Closure{func:1,env:0}),key_hash(&Value::Closure{func:2,env:0}));
    }

    #[test]
    fn heap_fallback_matches_bigint_digits(){
        let mut heap=Heap::new();
        let mk=|heap:&mut Heap,digits:&str|->Value{
            let shape=heap.create_shape("BigInt".into(),vec!["«digits»".into()],vec![],0,crate::ir::types::ElemKind::PackedObject);
            let o=heap.allocate(shape,1);
            heap.get_mut(o).fields[0]=Value::String(digits.into());
            Value::Object(o)
        };
        let digits=mk(&mut heap,"42");
        let other=mk(&mut heap,"42");
        let plain={let shape=heap.create_shape("Obj".into(),vec![],vec![],0,crate::ir::types::ElemKind::PackedObject);
            Value::Object(heap.allocate(shape,0))};
        // Two distinct BigInt objects with equal digits ARE SameValueZero.
        assert!(same_value_zero(&heap,&digits,&other));
        assert!(!same_value_zero(&heap,&digits,&plain));
        // The fast path still decides primitive pairs without the heap.
        assert!(same_value_zero(&heap,&Value::String("k".into()),&Value::String("k".into())));
    }

    #[test]
    fn index_membership_is_exact(){
        let items=vec![
            Value::String("a".into()),
            Value::Int(1),
            Value::Float(-0.0),
            Value::Float(f64::NAN),
            Value::String("b".into()),
        ];
        let idx=KeyIndex::build(&items);
        let find=|v:&Value|->Option<usize>{
            let h=key_hash(v)?;
            for &slot in idx.bucket_slots(h){
                let (eh,pos)=idx.slots()[slot as usize];
                if eh==h && same_value_zero_fast(&items[pos],v)==Some(true){return Some(pos);}
            }
            None
        };
        assert_eq!(find(&Value::String("b".into())),Some(4));
        assert_eq!(find(&Value::Number(1.0)),Some(1));
        assert_eq!(find(&Value::Int(0)),Some(2));      // -0
        assert_eq!(find(&Value::Float(f64::NAN)),Some(3));
        assert_eq!(find(&Value::String("zz".into())),None);
        assert_eq!(idx.len(),5);
        // growth keeps every entry findable
        let mut many:Vec<Value>=(0..200).map(|i|Value::Int(i)).collect();
        let midx=KeyIndex::build(&many);
        for (pos,v) in many.iter().enumerate(){
            let h=key_hash(v).unwrap();
            let hit=midx.bucket_slots(h).iter().any(|&s|{
                let (eh,p)=midx.slots()[s as usize];
                eh==h&&p==pos&&same_value_zero_fast(&many[p],v)==Some(true)
            });
            assert!(hit,"missing {pos}");
        }
        many.push(Value::Int(200));
    }

    /// An object key hashes by IDENTITY: distinct objects differ, the same
    /// object repeats, and the heap-less [`key_hash`] still declines objects
    /// (the Set-algebra index keeps its exact linear path for them).
    #[test]
    fn object_keys_hash_by_identity(){
        let mut heap=Heap::new();
        let shape=heap.create_shape("K".into(),vec![],vec![],0,crate::ir::types::ElemKind::PackedObject);
        let a=Value::Object(heap.allocate(shape,0));
        let b=Value::Object(heap.allocate(shape,0));
        let ha=key_hash_heap(&heap,&a).expect("an object key must hash");
        let hb=key_hash_heap(&heap,&b).expect("an object key must hash");
        assert_ne!(ha,hb,"distinct objects must not share an identity hash");
        assert_eq!(ha,key_hash_heap(&heap,&a).unwrap(),"identity hash must be stable");
        // Domain tag 0x8 keeps object hashes out of every primitive bucket.
        assert_ne!(ha,key_hash(&Value::Int(0)).unwrap());
        assert_eq!(key_hash(&a),None,"heap-less hash must keep declining objects");
    }

    /// THE lost-key check. The identity hash must not move when the compacting
    /// collector relocates the object, and a bucket index built BEFORE the
    /// collection must still answer AFTER it. A hash that changed on
    /// relocation would silently lose the key (an authoritative bucket miss).
    ///
    /// The scenario is built so the relocation is *forced by construction*
    /// rather than assumed: two non-key pads bracket the keys and the
    /// **lowest-indexed** pad dies, so every key that sits above it must be
    /// renumbered downwards by `compact_live`. The earlier version of this
    /// test assumed `allocate` hands out 0,1,2… in call order and died on its
    /// own guard assertion the moment a snapshot caught it (it asserted the
    /// hash of a key that had not moved) — a test that cannot relocate proves
    /// nothing, so the guard is now derived from `remap` and its failure text
    /// says what to fix.
    #[test]
    fn object_identity_survives_compaction(){
        let mut heap=Heap::new();
        let shape=heap.create_shape("K".into(),vec![],vec![],0,crate::ir::types::ElemKind::PackedObject);
        let pad_lo=heap.allocate(shape,0);
        let o0=heap.allocate(shape,0);
        let o2=heap.allocate(shape,0);
        let pad_hi=heap.allocate(shape,0);
        let keys=vec![Value::Object(o0),Value::Object(o2)];
        let before:Vec<u64>=keys.iter().map(|k|key_hash_heap(&heap,k).unwrap()).collect();
        let mut idx=KeyIndex::with_capacity(keys.len());
        for (pos,h) in before.iter().enumerate(){idx.insert(*h,pos);}
        // Kill the lowest-indexed NON-KEY object that has a key above it, so a
        // key must move. Trying both pads keeps this independent of the order
        // `allocate` hands out indices in.
        let mut live=vec![true;heap.object_count()];
        let mut dead=pad_lo.0;
        if !keys.iter().any(|k|matches!(k,Value::Object(o) if o.0>dead)){ dead=pad_hi.0; }
        assert!(!keys.iter().any(|k|matches!(k,Value::Object(o) if o.0==dead)),"the victim must not be a key");
        // Construction check, separate from the policy check below: at least
        // one key must sit above the victim, otherwise nothing can move.
        let above:Vec<usize>=keys.iter().filter_map(|k|match k{
            Value::Object(o) if o.0>dead=>Some(o.0),_=>None}).collect();
        assert!(!above.is_empty(),"test construction: a pad must sit below a key");
        live[dead]=false;
        let (fresh,remap)=heap.compact_live(&live,&[]).expect("compaction must succeed");
        assert!(above.iter().any(|&i|remap[i]!=i),
            "compact_live did not renumber any survivor: it no longer compacts, so this test can no longer prove relocation safety");
        for (pos,k) in keys.iter().enumerate(){
            let mut moved=k.clone();
            assert!(moved.remap_object_refs(&remap),"live key must remap");
            let h=key_hash_heap(&fresh,&moved).unwrap();
            assert_eq!(h,before[pos],"identity hash moved with the object");
            let hit=idx.bucket_slots(h).iter().any(|&s|{
                let (eh,p)=idx.slots()[s as usize];
                eh==h&&p==pos
            });
            assert!(hit,"lost key at {pos} after compaction");
        }
    }

    /// A BigInt primitive compares by DIGITS, not identity, so it must never
    /// enter the identity buckets (fail-closed: exact linear scan).
    #[test]
    fn bigint_primitives_never_hash_by_identity(){
        let mut heap=Heap::new();
        let shape=heap.create_shape("BigInt".into(),vec!["«digits»".into()],vec![],0,crate::ir::types::ElemKind::PackedObject);
        let o=heap.allocate(shape,1);
        heap.get_mut(o).fields[0]=Value::String("42".into());
        assert_eq!(key_hash_heap(&heap,&Value::Object(o)),None);
    }
}

#[cfg(test)]
mod splice_shared_tests{
    use super::*;
    #[test]fn move_pairs_preserve_spec_observable_order(){
        let right=(0..3).map(|cursor|splice_move_pair(5,1,1,3,cursor).unwrap()).collect::<Vec<_>>();
        assert_eq!(right,vec![(4,6),(3,5),(2,4)]);
        let left=(0..2).map(|cursor|splice_move_pair(5,1,2,1,cursor).unwrap()).collect::<Vec<_>>();
        assert_eq!(left,vec![(3,2),(4,3)]);
        assert_eq!(splice_move_pair(5,1,1,1,0),None);
    }
    #[test]fn delete_count_boundaries(){
        assert_eq!(splice_delete_count(5,2,0,f64::NAN),0);
        assert_eq!(splice_delete_count(5,2,1,f64::NAN),3);
        assert_eq!(splice_delete_count(5,2,2,f64::NAN),0);
        assert_eq!(splice_delete_count(5,2,2,f64::INFINITY),3);
        assert_eq!(splice_delete_count(5,2,2,f64::NEG_INFINITY),0);
        assert_eq!(splice_delete_count(5,2,2,1.99),1);
    }
}
