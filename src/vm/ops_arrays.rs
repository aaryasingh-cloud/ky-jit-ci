// JX-VM Array Operations — Phase 2 (spec/bytecode-semantics.md §1.5)
//
// Arrays are heap objects with the FLAG_ARRAY flag; the backing store is the
// object's `fields` vector and the length is `fields.len()` (spec §1.5:
// `array_length` is zero-extended, never negative). Element writes may grow
// the backing store (alloc + safepoint); OOB reads are undefined (holes fall
// through to the prototype chain in vm_get_prop).
//
// M2 Core Built-ins (AGENTS.md §2.1): Array.prototype methods using shared
// guard recipes from vm_ic.rs (GuardArrayKind, GuardBounds, GuardWritableLength).

use crate::reference::interpreter::{ObjectRef, Value};
use crate::vm::helpers::{heap_get, heap_get_mut, obj_flags, FLAG_ARRAY};
use crate::vm::interpreter::Interpreter;

/// Maximum array length accepted by `new_array` (spec: RangeError above this).
pub const MAX_ARRAY_LENGTH: i64 = 4_294_967_295; // 2^32 - 1

/// Smallest dense array that takes the front-gap representation on `shift`.
///
/// Below this the `Vec` memmove copies a handful of 32-byte slots, i.e. less
/// work than the bookkeeping the gap needs, so short arrays keep the plain
/// path byte for byte (a 20 000-iteration drain of an 8-element array is
/// unaffected). The threshold is a representation choice, never a semantic
/// one: both arms compute the same guest-visible result.
pub const FRONT_GAP_MIN: usize = 64;

/// The resumable sort machine's receiver bound.
///
/// That machine parks on every indexed `HasProperty`/`Get`/`Set` (required for
/// a Proxy or an accessor element), so it refuses a longer receiver: parked
/// state is bounded work but unbounded *state*. The non-resumable plan
/// (`DenseSortPlan`) is admitted only **above** this bound, i.e. exactly where
/// the parked machine refuses and the operation used to abort. Below it the
/// parked machine already sorts the receiver, and it is node-identical on every
/// spelling there — including the implementation-defined ones (the
/// comparator's call order and count, and the element order an inconsistent
/// comparator produces), which a different algorithm is free to answer
/// differently. Keeping that region on the machine it was verified on is why
/// this one number exists; it is a *behavioural* gate, not a tuning knob.
pub const ARRAY_SORT_RESUMABLE_MAX: usize = 16384;

/// `JX_ARRAYS_ATTR_SCAN=1` restores the whole-table descriptor scan in the
/// dense `splice`/`sort` guards (the A/B arm of the O(1) predicate). Read
/// once; both arms compute the same one-bit answer — "does this receiver
/// carry any attribute row?" — so the flag only selects how it is obtained.
fn arrays_attr_scan_legacy()->bool{
    static LEGACY:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
    *LEGACY.get_or_init(||{
        std::env::var_os("JX_ARRAYS_ATTR_SCAN").as_deref()==Some(std::ffi::OsStr::new("1"))
    })
}

/// A resumable implementation of Array.prototype.forEach. Snapshot the
/// length once, but perform HasProperty/Get at each visit.
#[derive(Debug,Clone)]
pub struct ArrayForEachState {
    pub receiver:Value,
    pub callback:Value,
    pub this_arg:Value,
    pub length:u64,
    pub cursor:u64,
    pub stage:ArrayForEachStage,
    pub length_object:Option<Value>,
    pub mode:ArrayPredicate,
    pub current:Value,
    pub accumulator:Option<Value>,
    pub output:Option<Value>,
    pub output_pos:u64,
    pub flatten_source:Option<Value>,
    pub flatten_length:u64,
    pub flatten_index:u64,
    pub concat_items:Vec<Value>,
    pub concat_item:usize,
    pub fresh_output:bool,
    pub from_ctor:Value,
    pub from_method:Option<Value>,
    pub from_iterator:Option<Value>,
    pub from_next:Option<Value>,
    pub ta_coercing_element:bool,
    pub typed_callback:bool,
    pub typed_sort:Option<TypedSortState>,
    /// The defining Realm of a foreign native builtin whose guest callback
    /// may suspend on the actual JX-VM frame stack. No heap aliases here.
    pub native_realm:Option<u32>,
    /// Receiver shape already proven to be a plain packed array. `None` until
    /// the first dense element read; a shape change invalidates it.
    pub dense_shape:Option<u32>,
    /// Callback handle already proven to be an ordinary closure record whose
    /// generic dispatch pushed a frame for its own body. Re-proving it per
    /// element is a handle compare instead of the bound /
    /// `%Function.prototype%` / ShadowRealm probes: no guest operation rebrands
    /// an object into any of those, and a different callback takes the generic
    /// call.
    pub plain_callee:Option<usize>,
}
#[derive(Debug,Clone)]
pub struct TypedSortState{
    snapshot:Vec<u8>,
    merge:crate::runtime::buffer::StableMergeOrder,
}
#[derive(Debug,Clone,Copy)]
pub enum ArrayForEachStage { Length, CoerceGet(u8), CoerceCall(u8), CoerceResult(u8), BeginSpecies, SpeciesConstructor, SpeciesValue, SpeciesResult, Visit, Element, CallbackResult, FlattenVisit, FlattenElement, ConcatItem, ConcatSpread, ConcatLength, ConcatVisit, ConcatElement, ConcatDone, FromMethod, FromConstruct, FromConstructed, FromIterator, FromNextMethod, FromNext, FromStep, FromDone, FromVisit, FromValue, FromMapped, FromFinish, FromCloseGet, FromCloseCall, FromCloseDone, TypedConvert, TypedStore, DataViewArgument, DataViewConverted, BufferLength, BufferOptions, BufferMaximum, BufferAllocate, BufferMethodConverted, TypedMutationArgument, TypedMutationConverted, TypedMapStore, TypedFilterStore, TypedSetOffset, TypedSetSource, TypedSetLength, TypedSetVisit, TypedSetValue, TypedSetStore, TypedSortCompare, TypedSortResult, TypedStaticConstruct, TypedStaticConstructed, TypedStaticMap, TypedJoinSeparator, ArrayToStringJoin, EncodingAlphabet, EncodingOption, HtmlConvert, DatePrimGet, DatePrimCall, DatePrimResult, DateSetterArgument, DateSetterConverted, DateJsonPrimitive, DateJsonCall, DateJsonDone, DateConstructArgument, DateConstructConverted, DateParseValue, RegExpFlagGet, RegExpFlagValue,
    /// A Proxy `has` trap result is in flight. The payload selects the site
    /// whose HasProperty ran: 0 = the ordinary Visit loop, 1 = the `concat`
    /// spread loop, 2 = the `flatMap` flatten loop.
    ProxyHas(u8),
    /// LengthOfArrayLike of the array a `flatMap` callback returned: the Get
    /// itself, then the conversion of its value.
    FlattenStart,
    FlattenLength }
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum ArrayPredicate { ForEach, Some, Every, Find, FindIndex, FindLast, FindLastIndex, Reduce, ReduceRight, Map, Filter, FlatMap, Concat, From, Typed, DataView, Buffer, BufferMethod, TypedMutation, TypedSet, TypedSort, TypedStatic, TypedJoin, ToString, Uint8Encoding, Html, DatePrimitive, DateSetter, DateJson, DateConstruct, DateParse, RegExpFlags }
impl ArrayPredicate {
    fn visits_holes(self)->bool{matches!(self,Self::Find|Self::FindIndex|Self::FindLast|Self::FindLastIndex)}
    fn reverse(self)->bool{matches!(self,Self::FindLast|Self::FindLastIndex|Self::ReduceRight)}
    fn creates_array(self)->bool{matches!(self,Self::Map|Self::Filter|Self::FlatMap|Self::Concat)}
    fn reduces(self)->bool{matches!(self,Self::Reduce|Self::ReduceRight)}
    fn empty_result(self)->Value{match self{
        Self::Some=>Value::Bool(false),
        Self::Every=>Value::Bool(true),
        Self::FindIndex|Self::FindLastIndex=>Value::Int(-1),
        _=>Value::Undefined,
    }}
}

/// Outcome of ONE observably-resumable `[[Get]]` in an array continuation.
/// `Call(callee,this,args)` is either an accessor `get` or a Proxy `get` trap:
/// the continuation parks its own state and runs the call, so the value that
/// comes back is consumed by the stage the caller already selected. This is
/// what lets `map`/`filter`/`flatMap`/`concat`/`slice` read `length`,
/// `constructor`, `@@species`, `@@isConcatSpreadable` and indexed elements
/// through Proxy traps without ever inventing an `undefined`.
pub(crate) enum ArrayPropGet{Value(Value),Call(Value,Value,Vec<Value>)}

/// Outcome of ONE observably-resumable `[[HasProperty]]` (holes and the Proxy
/// `has` trap); the boolean `Present` is the answer when no guest call runs.
pub(crate) enum ArrayPropHas{Present(bool),Call(Value,Value,Vec<Value>)}

/// Dedicated, effect-preserving Array indexOf/lastIndexOf/includes search state.
/// Every user getter/coercion call parks on the ordinary VM callback stack.
#[derive(Debug,Clone)]
pub struct ArraySearchState {
    pub(crate) receiver:Value,
    method:String,
    pub(crate) wanted:Value,
    pub(crate) from:Value,
    from_omitted:bool,
    len:i64,
    cursor:i64,
    /// Limit actual HasProperty visits rather than refusing a huge logical
    /// length before even inspecting an early match.
    visited:u64,
    stage:ArraySearchStage,
    pub(crate) coercion_object:Option<Value>,
    coercion_target:u8, // 0 length, 1 fromIndex
}
#[derive(Debug,Clone,Copy)]
enum ArraySearchStage { Start, Length, From, Visit, Element,
    /// A Proxy `has` trap result for the indexed HasProperty of
    /// `indexOf`/`lastIndexOf`. Its truthiness decides whether the indexed
    /// Get runs at all, exactly as ES `HasProperty` then `Get` requires.
    ProxyHas,
    CoerceGet(u8), CoerceCall(u8), CoerceResult(u8) }

impl ArraySearchState {
    /// The property key of one visited index, spelled exactly as the generic
    /// property algorithm expects: an in-range int32 index keeps the integer
    /// representation (no `String` allocation on the hot path), a larger one
    /// uses its decimal spelling.
    fn index_key(cursor:i64)->Value{
        if cursor<=i32::MAX as i64{Value::Int(cursor as i32)}
        else{Value::String(cursor.to_string().into())}
    }
    /// Step to the next visited index in the search direction.
    fn advance(&mut self){
        self.cursor+=if self.method=="Array.lastIndexOf"{-1}else{1};
    }
}

/// An effect-aware Array.prototype.sort continuation. Getters, setters, and
/// user comparators run on the existing register-VM call stack. A stable
/// binary insertion order minimizes callback count while preserving ties.
#[derive(Debug, Clone)]
pub struct ArraySortState {
    pub(crate) receiver:Value,
    pub(crate) comparator:Option<Value>,
    pub(crate) elements:Vec<Value>,
    pub(crate) sorted:Vec<Value>,
    pub(crate) incoming:Option<Value>,
    pub(crate) conversion_object:Option<Value>,
    copying:bool, // non-mutating toSorted uses Get for holes and a fresh result
    /// A Proxy sits on the receiver or its prototype chain, so every indexed
    /// `HasProperty`/`Get`/`Set`/`Delete` runs the engine's resumable
    /// `Reflect.*` (Proxy traps, forwarded accessors) instead of the
    /// synchronous walk. `false` keeps the established path byte-identical.
    proxy:bool,
    conversion_target:u8, // 0 default-left ToString, 1 default-right ToString, 2 comparator ToNumber, 3 length ToNumber
    left_key:Option<Vec<u16>>,
    len:usize,
    visit:usize,
    next_item:usize,
    lo:usize,
    hi:usize,
    midpoint:usize,
    write:usize,
    /// A proven non-resumable collect/order plan (see `DenseSortPlan`). `Some`
    /// only while the fast path owns the operation: `resume_array_sort` hands
    /// control to `resume_dense_array_sort` for exactly as long as this is set,
    /// and the plan clears it when it hands the ordered values to the
    /// established `Write`/`Delete` stages.
    pub(crate) fast:Option<DenseSortPlan>,
    stage:ArraySortStage,
}
#[derive(Debug,Clone,Copy)]
enum ArraySortStage {
    Start,Length,Collect,CollectHas,GotElement,Sort,CompareResult,
    DefaultLeft,DefaultRight,CoerceGet(u8),CoerceCall(u8),CoerceResult(u8),AfterPrimitive,
    Write,WriteResult,AfterSetter,Delete,DeleteResult,
}

/// A **non-resumable** collect-and-order plan for `Array.prototype.sort` and
/// `Array.prototype.toSorted` over a receiver whose indexed reads cannot run
/// guest code: no Proxy anywhere on the prototype chain and no accessor
/// element (see `Interpreter::dense_sort_plan`, which proves the receiver's
/// shape before it builds one of these).
///
/// The resumable machine above parks on every indexed `HasProperty`/`Get`/
/// `Set`, which is exactly what a Proxy or an accessor element needs and why
/// it refuses very large receivers: parking per element is bounded work but
/// unbounded state. A plain dense array needs none of it, so the two steps
/// that provably cannot suspend — `SortIndexedProperties`' collect and the
/// ordering — run here in bulk, and the ordered values are then handed to the
/// established `Write`/`Delete` stages, which still park if a *write* turns
/// out to be observable (an inherited setter, a re-entrant mutation the
/// comparator performed).
///
/// The only guest code this plan invokes is the user comparator (and, for a
/// comparator result that is an object, its `@@toPrimitive`/`valueOf`/
/// `toString`), and it runs on the ordinary VM call stack: a guest closure
/// parks the plan once per comparison, while a synchronous builtin returns its
/// value in place, so a comparator never nests the Rust stack. The order is a
/// stable bottom-up merge sort — `O(n log n)` comparisons and `O(n log n)`
/// moves, where the resumable machine's binary insertion is `O(n)` moves per
/// element (`O(n²)` overall, the reason it could not be admitted above 16384).
#[derive(Debug,Clone)]
pub(crate) struct DenseSortPlan {
    /// Collected values in index order (holes skipped by `sort`, read through
    /// by `toSorted`), and — once the merge completes — the ordered values.
    items:Vec<Value>,
    /// Merge destination, swapped with `items` at each pass boundary. While a
    /// pass is in flight it holds an already-merged copy of a prefix of
    /// `items`; no value is ever reachable from only one of the two, so a plan
    /// parked at a comparator call keeps every collected value rooted.
    buf:Vec<Value>,
    /// The `LengthOfArrayLike` snapshot, taken once (`ArraySortState::len`).
    len:usize,
    /// `items.len()`: how many elements `SortIndexedProperties` collected.
    count:usize,
    width:usize,
    base:usize,
    left:usize,
    right:usize,
    mid:usize,
    hi:usize,
    out:usize,
    /// The comparator result being coerced to a number: ToNumber needs
    /// ToPrimitive, which can run guest code.
    conversion_object:Option<Value>,
    stage:DenseSortStage,
}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
enum DenseSortStage {
    /// The collected values still need ordering by the guest comparator.
    Merge,
    /// The comparator's value for `items[left]` vs `items[right]` is in hand.
    MergeCompare,
    /// A coerced comparator result: `ToNumber` it and place the element.
    MergeNumber,
    /// `@@toPrimitive`/`valueOf`/`toString` step `n` of a comparator result.
    CoerceGet(u8),
    CoerceCall(u8),
    CoerceResult(u8),
    /// The values are ordered: hand them to the `Write`/`Delete` stages.
    Sorted,
}
/// The merge's next demand: one comparator call, or completion.
enum DenseNext {
    Compare(Value,Value),
    Done,
}
/// One guest step of the fast path: the establishing contract is
/// `array_sort_call_guest`'s (park an `ArraySort` record carrying this plan),
/// with the synchronous case returned in place rather than re-entered.
enum DenseStep {
    Value(ArraySortState,Value),
    Parked,
    Raised(Value),
}
impl DenseSortPlan {
    // Every `Value` this plan keeps reachable while it is parked on a
    // comparator call. `ArraySortState`'s own root traversal (and its
    // relocation pass) call these, exactly as they do for `ArrayMutationState`.
    pub(crate) fn visit_values<F:FnMut(&Value)>(&self,mut f:F){
        for v in self.items.iter().chain(self.buf.iter()){f(v);}
        if let Some(v)=&self.conversion_object{f(v);}
    }
    pub(crate) fn visit_values_mut<F:FnMut(&mut Value)>(&mut self,mut f:F){
        for v in self.items.iter_mut().chain(self.buf.iter_mut()){f(v);}
        if let Some(v)=&mut self.conversion_object{f(v);}
    }
    /// Enter the merge window that starts at `base`.
    fn window(&mut self){
        self.left=self.base;
        self.mid=(self.base+self.width).min(self.count);
        self.right=self.mid;
        self.hi=self.base.saturating_add(self.width.saturating_mul(2)).min(self.count);
        self.out=self.base;
    }
    /// Take the next element from the left run (`right == false`) or the right
    /// one into the merge destination.
    fn take(&mut self,right:bool){
        if right{
            self.buf[self.out]=self.items[self.right].clone();
            self.right+=1;
        }else{
            self.buf[self.out]=self.items[self.left].clone();
            self.left+=1;
        }
        self.out+=1;
    }
    /// SortCompare's verdict for the pair that was just compared. ES turns a
    /// `NaN` result into `+0`, and `+0` keeps the collected order, so anything
    /// that is not `> 0` takes the left run: that is what makes the merge
    /// stable (equal keys keep collection order).
    fn place(&mut self,sign:f64){
        self.take(sign>0.0);
    }
    /// The next comparison the merge needs. Everything that needs no guest code
    /// — draining a finished run, advancing to the next window, finishing a
    /// pass — happens here, so `Compare` is returned only for a genuine
    /// comparator call.
    fn next(&mut self)->DenseNext{
        let n=self.count;
        loop{
            if self.width>=n{return DenseNext::Done;}
            if self.base>=n{
                // The pass is complete and its output is in `buf`.
                std::mem::swap(&mut self.items,&mut self.buf);
                self.width=self.width.saturating_mul(2);
                self.base=0;
                if self.width<n{self.window();}
                continue;
            }
            if self.left>=self.mid||self.right>=self.hi{
                while self.left<self.mid{
                    self.buf[self.out]=self.items[self.left].clone();
                    self.left+=1;
                    self.out+=1;
                }
                while self.right<self.hi{
                    self.buf[self.out]=self.items[self.right].clone();
                    self.right+=1;
                    self.out+=1;
                }
                self.base=self.base.saturating_add(self.width.saturating_mul(2));
                self.window();
                continue;
            }
            let left_undefined=matches!(self.items[self.left],Value::Undefined);
            let right_undefined=matches!(self.items[self.right],Value::Undefined);
            if left_undefined||right_undefined{
                // ES §23.1.3.30.2 SortCompare steps 2-4: `undefined` is ordered
                // last *before* the comparator is consulted, so the two never
                // reach the guest. `undefined` against `undefined` is a tie and
                // takes the left run, keeping collection order.
                self.take(left_undefined&&!right_undefined);
                continue;
            }
            return DenseNext::Compare(
                self.items[self.left].clone(),self.items[self.right].clone());
        }
    }
    /// The absent-comparator order: `ToString` both sides, then compare the
    /// UTF-16 code-unit sequences (stable). `None` when an element's `ToString`
    /// would need guest code (`@@toPrimitive`/`valueOf`/`toString`), which the
    /// resumable machine still owns. Nothing observable has happened when
    /// `None` is returned, so the caller can hand the whole operation back.
    fn sort_default(&mut self)->Result<Option<()>,String>{
        let mut keyed=Vec::with_capacity(self.items.len());
        for value in &self.items{
            let key=match value{
                Value::String(s)=>Some(s.encode_utf16().collect::<Vec<_>>()),
                Value::Utf16String(u)=>Some(u.to_vec()),
                Value::Undefined=>None,
                Value::Int(_)|Value::Float(_)|Value::Number(_)|Value::Bool(_)|Value::Null=>
                    Some(crate::vm::helpers::render(value).encode_utf16().collect::<Vec<_>>()),
                Value::Symbol(_)=>
                    return Err(crate::vm::helpers::SYMBOL_TO_STRING_ERROR.into()),
                _=>return Ok(None),
            };
            keyed.push((key,value.clone()));
        }
        keyed.sort_by(|(a,_),(b,_)|match(a,b){
            (Some(x),Some(y))=>x.cmp(y),
            (None,Some(_))=>std::cmp::Ordering::Greater,
            (Some(_),None)=>std::cmp::Ordering::Less,
            (None,None)=>std::cmp::Ordering::Equal,
        });
        self.items=keyed.into_iter().map(|(_,v)|v).collect();
        Ok(Some(()))
    }
}

/// Resumable Array.prototype.join: LengthOfArrayLike, separator conversion,
/// indexed Get, and element ToString all preserve guest callback ordering.
/// Its only allocations while suspended are rooted in the canonical VM.
#[derive(Debug,Clone)]
pub struct ArrayJoinState {
    pub(crate) receiver:Value,
    pub(crate) separator_arg:Value,
    pub(crate) conversion_object:Option<Value>,
    out:Vec<u16>,
    separator:Vec<u16>,
    len:usize,
    idx:usize,
    conversion_target:u8, // 0 separator, 1 element, 2 length
    stage:ArrayJoinStage,
}
#[derive(Debug,Clone,Copy)]
enum ArrayJoinStage {
    Start,Length,Separator,Visit,GotElement,
    CoerceGet(u8),CoerceCall(u8),CoerceResult(u8),AfterPrimitive,
}

/// Array.prototype.slice, with VM-native resumable argument coercion,
/// indexed getters and ArraySpeciesCreate. No AST execution or effects replay.
#[derive(Debug,Clone)]
pub struct ArraySliceState {
    pub(crate) receiver:Value,
    pub(crate) start_arg:Value,
    pub(crate) end_arg:Value,
    pub(crate) conversion_object:Option<Value>,
    pub(crate) output:Option<Value>,
    len:f64,
    start:f64,
    end:f64,
    count:usize,
    cursor:usize,
    output_index:usize,
    fresh_output:bool,
    conversion_target:u8, // 0 length, 1 start, 2 end
    stage:ArraySliceStage,
}
#[derive(Debug,Clone,Copy)]
enum ArraySliceStage {
    Start,Length,StartArg,EndArg,BeginSpecies,SpeciesCtor,SpeciesValue,
    SpeciesResult,Visit,Element,Finish,AfterLengthSetter,
    /// A Proxy `has` trap result for the indexed HasProperty of `slice`.
    ProxyHas,
    CoerceGet(u8),CoerceCall(u8),CoerceResult(u8),AfterPrimitive,
}

/// Live, effect-aware Array.prototype.copyWithin continuation.
/// Every callback returns to the original VM frame (never the AST interpreter),
/// and its owned values are visited by Frame's canonical GC root traversal.
#[derive(Debug,Clone)]
pub struct ArrayCopyWithinState {
    pub(crate) receiver:Value,
    pub(crate) target_arg:Value,
    pub(crate) start_arg:Value,
    pub(crate) end_arg:Value,
    pub(crate) conversion_object:Option<Value>,
    len:u64,
    target:u64,
    start:u64,
    end:u64,
    count:u64,
    cursor:u64,
    backward:bool,
    /// A Proxy sits on the receiver or its prototype chain, so the indexed
    /// `HasProperty`/`Get`/`Set`/`Delete` steps run the engine's resumable
    /// `Reflect.*` instead of the synchronous walk.
    proxy:bool,
    conversion_target:u8, // 0 length, 1 target, 2 start, 3 end
    stage:ArrayCopyWithinStage,
}
#[derive(Debug,Clone,Copy)]
enum ArrayCopyWithinStage {
    Start,Length,Target,From,End,Visit,VisitHas,GotElement,AfterSetter,
    DeleteResult,SetResult,
    CoerceGet(u8),CoerceCall(u8),CoerceResult(u8),AfterPrimitive,
}

/// The Array mutators whose algorithm is `LengthOfArrayLike` followed by
/// spec-ordered observable property steps (ES 23.1.3.20 `.pop`, .22 `.push`,
/// .24 `.shift`, .26 `.reverse`, .31 `.unshift`).
///
/// A Proxy receiver — or a Proxy anywhere on the receiver's prototype chain —
/// sees every one of those `[[Get]]`/`[[HasProperty]]`/`[[Set]]`/`[[Delete]]`
/// steps as a trap, in exactly the order the specification performs them, so
/// the whole method runs here as a parked VM continuation instead of the
/// synchronous walk the ordinary array-like lane uses. Each internal method is
/// the engine's own resumable `Reflect.*`, so a `get`/`has`/`set`/
/// `deleteProperty` trap, a forwarded accessor, a trap-free Proxy, a nested
/// Proxy and a revoked Proxy all answer and order exactly as they do for a
/// guest `Reflect.*` call, and every trap runs exactly once.
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum ArrayMutationKind{Push,Pop,Shift,Unshift,Reverse}

impl ArrayMutationKind{
    /// The kind for an Array mutator name, or `None` so the caller keeps every
    /// other receiver on its unchanged fast path.
    pub(crate) fn from_method(method:&str)->Option<Self>{
        match method{
            "Array.push"=>Some(Self::Push),
            "Array.pop"=>Some(Self::Pop),
            "Array.shift"=>Some(Self::Shift),
            "Array.unshift"=>Some(Self::Unshift),
            "Array.reverse"=>Some(Self::Reverse),
            _=>None,
        }
    }
    fn name(self)->&'static str{
        match self{
            Self::Push=>"push",Self::Pop=>"pop",Self::Shift=>"shift",
            Self::Unshift=>"unshift",Self::Reverse=>"reverse",
        }
    }
}

/// One step of a parked Array mutator. `Start`/`Length` are the prologue
/// (`LengthOfArrayLike`); every other variant is the instruction whose
/// observable internal method is in flight, so the resumed value is consumed
/// by the stage that asked for it. `*Res` variants consume an answer.
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
enum ArrayMutationStage{
    Start,Length,LengthNumber,
    Push,PushSet,PushLength,
    Pop,PopGet,PopDelete,PopLength,
    Shift,ShiftFirst,ShiftHas,ShiftHasRes,ShiftGetRes,ShiftSetRes,
    ShiftDeleteRes,ShiftTailDeleteRes,ShiftLength,
    Unshift,UnshiftHas,UnshiftHasRes,UnshiftGetRes,UnshiftSetRes,
    UnshiftDeleteRes,UnshiftInsert,UnshiftInsertRes,UnshiftLength,
    Reverse,ReverseHasLower,ReverseGetLower,ReverseHasUpper,ReverseGetUpper,
    ReverseSetLower,ReverseSetUpper,ReverseDeleteUpper,
    ReverseDeleteLower,ReverseSetUpperOnly,
}

/// A parked `push`/`pop`/`shift`/`unshift`/`reverse` over a receiver a Proxy
/// can observe. Holds every operand so a compacting collection relocates them
/// (`Frame::visit_values` carries an arm for this record).
#[derive(Debug,Clone)]
pub struct ArrayMutationState{
    pub(crate) kind:ArrayMutationKind,
    pub(crate) receiver:Value,
    pub(crate) args:Vec<Value>,
    len:u64,
    arg_count:u64,
    /// Generic loop cursor (the `k` of `.shift`/`.unshift`, the element index
    /// of `.push`).
    cursor:u64,
    /// The insert cursor of `.unshift` and the half-way index of `.reverse`.
    insert:u64,
    lower:u64,
    lower_present:bool,
    upper_present:bool,
    lower_value:Value,
    upper_value:Value,
    /// The element `.pop`/`.shift` returns: held across the trailing
    /// `[[Delete]]`/`[[Set]]` steps, which must never overwrite it.
    current:Value,
    /// The element `.shift`/`.unshift` read at `cursor` and are about to write
    /// at `cursor-1`/`cursor+argCount`. `HasProperty` and `Get` are separated
    /// by a guest trap, so this survives a park. Never the same slot as
    /// `current`.
    transfer:Value,
    /// A `length` (or index) value whose `ToLength` needs guest code.
    conversion_object:Option<Value>,
    stage:ArrayMutationStage,
}

impl ArrayMutationState{
    pub(crate) fn visit_values<F:FnMut(&Value)>(&self,mut f:F){
        f(&self.receiver);
        for v in &self.args{f(v);}
        for v in [&self.current,&self.transfer,&self.lower_value,&self.upper_value]{
            if !matches!(v,Value::Undefined){f(v);}
        }
        if let Some(v)=&self.conversion_object{f(v);}
    }
    pub(crate) fn visit_values_mut<F:FnMut(&mut Value)>(&mut self,mut f:F){
        f(&mut self.receiver);
        for v in &mut self.args{f(v);}
        for v in [&mut self.current,&mut self.transfer,&mut self.lower_value,
            &mut self.upper_value]{
            if !matches!(v,Value::Undefined){f(v);}
        }
        if let Some(v)=&mut self.conversion_object{f(v);}
    }
}

/// The answer of ONE observable step of a parked Array lane (`push`/`pop`/
/// `shift`/`unshift`/`reverse`, and the indexed steps of `sort`/`copyWithin`).
enum ArrayLaneStep{
    /// The internal method completed without running guest code.
    Now(Value),
    /// A guest trap/getter is running: the state is parked and the outcome is
    /// `BuiltinOutcome::Pushed`.
    Parked,
    /// The internal method raised a guest exception.
    Thrown(Value),
}

/// Canonical typed-array view probe (writer-tawire agent).
///
/// `%TypedArray%` element access goes through the Tier-0 fast element paths
/// (`ta_fast_get`/`ta_fast_set`, `vm/ops_typedarray.rs`) only when the receiver
/// carries the exact three-slot `«buffer»/«off»/«len»` layout that `ta_view`
/// reads. A TypedArray that has grown a named property keeps its TypedArray
/// shape *name* on a wider shape, and on such a view the canonical
/// `ta_get_elem`/`ta_set_elem` answer `undefined` for a read and silently
/// no-op a write (their `ta_length` is 0). Those objects therefore decline the
/// fast paths and keep the canonical answer exactly — the fast path is an
/// admissible optimisation, never a semantic decision.
#[inline]
fn ta_view_is_plain(h: &crate::runtime::value::HeapObject) -> bool {
    matches!(
        h.fields.as_slice(),
        [Value::Object(_), Value::Number(_), Value::Number(_) | Value::Undefined]
    )
}

impl Interpreter {
    /// Exact dense append shortcut for ordinary Array indexed assignments.
    /// A newly inserted index must observe inherited numeric setters and
    /// non-writable data properties. Only bypass [[Set]] after proving that
    /// the entire prototype chain has no indexed properties or proxy traps.
    /// No realm/global cache is used: arbitrary prototype mutation is seen
    /// on the next write, and exotic arrays take the existing continuation.
    pub(crate) fn vm_try_dense_array_append(
        &mut self, arr: &Value, key: &Value, value: &Value,
    ) -> Result<bool, String> {
        let Value::Object(o) = arr else { return Ok(false); };
        // ToPropertyKey(Number) canonicalizes integral finite numbers to
        // decimal array-index keys (including -0 -> "0"). The VM represents
        // numeric JS variables as Int, Float, OR Number: guards covering only
        // Int missed essentially every `codePoints[length++] = codePoint`
        // write in the generated Unicode property-escape stress suite.
        // Non-integral, NaN, Infinity and out-of-range values retain the
        // generic, observable ToPropertyKey / [[Set]] path unchanged.
        let index = match key {
            Value::Int(i) if *i >= 0 && *i < (1 << 22) => *i as usize,
            Value::Float(n) | Value::Number(n)
                if *n >= 0.0 && *n < (1 << 22) as f64 && n.fract() == 0.0 => *n as usize,
            _ => return Ok(false),
        };
        let own = heap_get(&self.heap, *o)?;
        let Some(own_shape) = self.heap.get_shape(own.shape_id) else {return Ok(false)};
        // obj_flags reads exactly own_shape.flags, and array_length() reads
        // fields.len() unless ARRAY_LENGTH_OVERRIDE is set. The sidecar
        // presence bits are conservative: rejecting an object with a stale
        // bit takes the original spec path; it never invents a successful
        // fast write. Eliminate duplicate arena lookups on EVERY append.
        if index != own.fields.len()
            || own_shape.flags & FLAG_ARRAY == 0
            || own_shape.name != "Array"
            || own.flags & (crate::runtime::object::ARRAY_LENGTH_OVERRIDE
                |crate::runtime::object::ARRAY_NAMED_PROPERTIES) != 0
            || crate::runtime::object::has_indexed_descriptors(own)
            || !crate::runtime::object::is_extensible(own)
        {
            // Any Array.length whose Writable is false MUST carry
            // INDEXED_DESCRIPTORS: `apply_dense_array_length` sets it, as
            // does freeze/seal. Thus the indexed-descriptor proof above
            // also proves writable length. Calling array_length_writable
            // here created a new String("length") and hash probe on every
            // `array[index++] = val`, even for pristine arrays.

            return Ok(false);
        }
        // Only completely index-free, ordinary intrinsic prototype chains
        // are admissible. Checking every time is intentional: guest code may
        // mutate Array.prototype/Object.prototype between adjacent writes.
        let mut p = crate::vm::helpers::proto_of(own);
        let mut hops = 0;
        while let Some(parent) = p {
            hops += 1;
            if hops > 256 { return Ok(false); }
            let h = heap_get(&self.heap, parent)?;
            let Some(sh) = self.heap.get_shape(h.shape_id) else { return Ok(false); };
            let sh_idx=h.shape_id as usize;
            let contains_numeric_shape_fields=match self.indexed_shape_name_cache.get(sh_idx).copied(){
                Some(1)=>false,
                Some(2)=>true,
                _=>{
                    // Hidden shapes are INTERNED and immutable; transitions
                    // allocate a new ID. Accessors and own numeric properties
                    // must be checked by exactly the same canonical routine.
                    let indexed=sh.field_names.iter().any(|name|{
                        let name=name.strip_prefix("«get»")
                            .or_else(||name.strip_prefix("«set»"))
                            .unwrap_or(name);
                        name.as_bytes().first().is_some_and(|b|b.is_ascii_digit())
                            && crate::runtime::property_key::canonical_index(name).is_some()
                    });
                    // Cap lookup cache space; out-of-range shape ids simply
                    // rescan, never accept an unsound fast path.
                    if sh_idx<65_536 {
                        if self.indexed_shape_name_cache.len()<=sh_idx {
                            self.indexed_shape_name_cache.resize(sh_idx+1,0);
                        }
                        self.indexed_shape_name_cache[sh_idx]=if indexed{2}else{1};
                    }
                    indexed
                }
            };
            if h.flags & crate::runtime::object::PROXY_INSTANCE != 0
                || !matches!(sh.name.as_str(), "ArrayPrototype" | "ObjectPrototype" | "Object")
                || crate::runtime::object::has_indexed_descriptors(h)
                || (sh.flags & FLAG_ARRAY != 0
                    && h.fields.iter().any(|v| !matches!(v, Value::TdzSentinel)))
                || contains_numeric_shape_fields
                // The named-sidecar bit is on the header already in hand, so
                // the (absent) sidecar costs one flag test instead of a second
                // `object_at` indirection per prototype hop. `Heap::array_named`
                // performs exactly this bit test before touching its map.
                || (h.flags & crate::runtime::object::ARRAY_NAMED_PROPERTIES != 0
                    && self.heap.array_named(parent).is_some_and(|entries| entries.iter().any(|(name, _)| {
                    name.as_bytes().first().is_some_and(|b| b.is_ascii_digit())
                        && crate::runtime::property_key::canonical_index(name).is_some()
                })))
            {
                return Ok(false);
            }
            p = crate::vm::helpers::proto_of(h);
        }
        // Same write barrier contract as vm_set_elem_index, including no
        // hidden allocation other than growing the traced fields vector.
        heap_get_mut(&mut self.heap, *o)?.fields.push(value.clone());
        Ok(true)
    }
    /// The reference TypedArray callback algorithms snapshot the internal
    /// view length, then visit every index even if a callback detaches or
    /// shrinks the backing buffer. Reuse the existing guest call loop.
    /// All six Uint8Array encoders share the reference algorithms. The
    /// VM adapter owns only guest property calls and canonical heap access.
    /// Reference Date.prototype.toJSON algorithm, with guest operations
    /// suspended on the verified VM call stack instead of AST fallback.
    pub(crate) fn start_regexp_getter(&mut self,module:&crate::vm::bytecode::BytecodeModule,receiver:Value,name:&str)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        if name!="flags"{return Ok(BuiltinOutcome::Direct(self.vm_regexp_getter(receiver,name)?));}
        if !matches!(receiver,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
            || crate::vm::helpers::bigint_digits(&self.heap,&receiver).is_some(){
            return Err("TypeError: RegExp.flags requires object".into());
        }
        if self.vm_is_proxy(&receiver){return Err("TypeError: RegExp.flags requires proxy property dispatch".into());}
        let state=ArrayForEachState{receiver,callback:Value::Undefined,this_arg:Value::Undefined,
            length:8,cursor:0,stage:ArrayForEachStage::RegExpFlagGet,length_object:None,
            mode:ArrayPredicate::RegExpFlags,current:Value::Undefined,accumulator:None,output:None,
            output_pos:0,flatten_source:None,flatten_length:0,flatten_index:0,concat_items:vec![],
            concat_item:0,fresh_output:false,from_ctor:Value::Undefined,from_method:None,from_iterator:None,
            from_next:None,ta_coercing_element:false,typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:None};
        self.resume_array_foreach(module,state,Value::Undefined)
    }

    pub(crate) fn start_date_parse(&mut self,module:&crate::vm::bytecode::BytecodeModule,arg:Value)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        let state=ArrayForEachState{receiver:Value::Undefined,callback:Value::Undefined,this_arg:Value::Undefined,
            length:0,cursor:0,stage:ArrayForEachStage::DateParseValue,length_object:None,
            mode:ArrayPredicate::DateParse,current:Value::Undefined,accumulator:None,output:None,output_pos:0,
            flatten_source:None,flatten_length:0,flatten_index:0,concat_items:vec![],concat_item:0,
            fresh_output:false,from_ctor:Value::Undefined,from_method:None,from_iterator:None,from_next:None,
            ta_coercing_element:false,typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:None};
        if matches!(arg,Value::Object(_))&&crate::vm::helpers::bigint_digits(&self.heap,&arg).is_none(){
            if self.vm_is_proxy(&arg){return Err("TypeError: Date.parse requires proxy string coercion dispatch".into());}
            let mut state=state;state.length_object=Some(arg);state.stage=ArrayForEachStage::CoerceGet(0);
            return self.resume_array_foreach(module,state,Value::Undefined);
        }
        self.resume_array_foreach(module,state,arg)
    }

    pub(crate) fn start_date_utc(&mut self,module:&crate::vm::bytecode::BytecodeModule,argv:Vec<Value>)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        let len=argv.len().min(7);
        if !argv.iter().take(len).any(|v|matches!(v,Value::Object(_))&&crate::vm::helpers::bigint_digits(&self.heap,v).is_none()){
            return Ok(BuiltinOutcome::Direct(Value::Number(crate::runtime::date::components_utc(
                &argv.iter().take(len).map(|v|crate::vm::helpers::as_f64(v)).collect::<Result<Vec<_>,_>>()?
            ))));
        }
        let mut inputs=argv;inputs.truncate(len);
        let state=ArrayForEachState{receiver:Value::Undefined,callback:Value::Undefined,this_arg:Value::Undefined,
            length:len as u64,cursor:0,stage:ArrayForEachStage::DateConstructArgument,length_object:None,
            mode:ArrayPredicate::DateConstruct,current:Value::String("UTC".into()),accumulator:None,output:None,
            output_pos:0,flatten_source:None,flatten_length:0,flatten_index:0,concat_items:inputs,concat_item:0,
            fresh_output:false,from_ctor:Value::Undefined,from_method:None,from_iterator:None,from_next:None,
            ta_coercing_element:false,typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:None};
        self.resume_array_foreach(module,state,Value::Undefined)
    }

    pub(crate) fn start_date_construct(&mut self,module:&crate::vm::bytecode::BytecodeModule,argv:Vec<Value>)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        if argv.is_empty(){return Ok(BuiltinOutcome::Direct(self.vm_construct_builtin("Date",&[])?));}
        // Date has a dedicated [[DateValue]] copy case before ToPrimitive.
        if argv.len()==1{
            if let Value::Object(o)=argv[0]{
                if crate::vm::helpers::shape_name_of(&self.heap,o).as_deref()==Some("Date"){
                    let t=self.vm_date_method(Value::Object(o),"getTime",&[])?;
                    return Ok(BuiltinOutcome::Direct(self.vm_construct_builtin("Date",&[t])?));
                }
            }
        }
        let general=argv.iter().any(|v|matches!(v,Value::Object(_))
            && crate::vm::helpers::bigint_digits(&self.heap,v).is_none());
        if !general{return Ok(BuiltinOutcome::Direct(self.vm_construct_builtin("Date",&argv)?));}
        let len=argv.len().min(7);
        let mut inputs=argv;inputs.truncate(len);
        let state=ArrayForEachState{receiver:Value::Undefined,callback:Value::Undefined,this_arg:Value::Undefined,
            length:len as u64,cursor:0,stage:ArrayForEachStage::DateConstructArgument,length_object:None,
            mode:ArrayPredicate::DateConstruct,current:Value::String("construct".into()),accumulator:None,output:None,
            output_pos:0,flatten_source:None,flatten_length:0,flatten_index:0,concat_items:inputs,
            concat_item:0,fresh_output:false,from_ctor:Value::Undefined,from_method:None,from_iterator:None,
            from_next:None,ta_coercing_element:false,typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:None};
        self.resume_array_foreach(module,state,Value::Undefined)
    }

    pub(crate) fn start_date_json(&mut self,module:&crate::vm::bytecode::BytecodeModule,receiver:Value)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        if matches!(receiver,Value::Null|Value::Undefined){return Err("TypeError: Date.toJSON on nullish receiver".into());}
        let receiver=if self.date_primitive_object(&receiver){receiver}else{self.vm_wrap_primitive(receiver)?};
        if self.vm_is_proxy(&receiver){return Err("TypeError: Date.toJSON requires proxy dispatch".into());}
        let state=ArrayForEachState{receiver:receiver.clone(),callback:Value::Undefined,this_arg:Value::Undefined,
            length:0,cursor:0,stage:ArrayForEachStage::CoerceGet(0),length_object:Some(receiver),
            mode:ArrayPredicate::DateJson,current:Value::Undefined,accumulator:None,output:None,
            output_pos:0,flatten_source:None,flatten_length:0,flatten_index:0,
            concat_items:vec![],concat_item:0,fresh_output:false,from_ctor:Value::Undefined,
            from_method:None,from_iterator:None,from_next:None,ta_coercing_element:false,
            typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:None};
        self.resume_array_foreach(module,state,Value::Undefined)
    }

    pub(crate) fn start_date_setter(&mut self,module:&crate::vm::bytecode::BytecodeModule,receiver:Value,m:&str,argv:Vec<Value>)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        let n=crate::runtime::date::setter_arity(m);
        let argc=argv.len().max(1).min(n);
        // Primitive numeric arguments stay on the optimized direct path.
        // Other kinds (including strings, booleans, Symbol and BigInt) use
        // the shared, observable ToNumber path in source order.
        let general=argv.iter().take(argc).any(|v|
            !matches!(v,Value::Number(_)|Value::Float(_)|Value::Int(_)|Value::Undefined));
        if !general{
            return Ok(BuiltinOutcome::Direct(self.vm_date_method(receiver,m,&argv)?));
        }
        let Value::Object(o)=receiver.clone() else{return Err("TypeError: incompatible Date receiver".into());};
        // Capture [[DateValue]] before the first observable ToNumber.
        let orig=self.vm_date_method(receiver.clone(),"getTime",&[])?;
        let t=crate::runtime::coercion::primitive_to_number(&orig).ok_or("invalid Date internal time")??;
        let mut inputs=argv;
        inputs.truncate(argc);
        while inputs.len()<argc{inputs.push(Value::Undefined);}
        let state=ArrayForEachState{receiver,callback:Value::Undefined,this_arg:Value::Undefined,
            length:argc as u64,cursor:0,stage:ArrayForEachStage::DateSetterArgument,length_object:None,
            mode:ArrayPredicate::DateSetter,current:Value::String(m.into()),accumulator:Some(Value::Number(t)),
            output:None,output_pos:0,flatten_source:None,flatten_length:0,flatten_index:0,
            concat_items:inputs,concat_item:0,fresh_output:false,from_ctor:Value::Undefined,
            from_method:None,from_iterator:None,from_next:None,ta_coercing_element:false,
            typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:None};
        // The receiver remains rooted by state.receiver even if the callback
        // allocates, reenters Date setters, or triggers a GC safepoint.
        let _=o;
        self.resume_array_foreach(module,state,Value::Undefined)
    }

    fn date_primitive_object(&self,v:&Value)->bool{
        matches!(v,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
            && crate::vm::helpers::bigint_digits(&self.heap,v).is_none()
    }

    pub(crate) fn start_date_primitive(&mut self,module:&crate::vm::bytecode::BytecodeModule,receiver:Value,args:Vec<Value>)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        if !self.date_primitive_object(&receiver){return Err("TypeError: Date @@toPrimitive requires object receiver".into());}
        let preferred=match args.first(){
            Some(Value::String(s)) if matches!(s.as_str(),"default"|"string")=>"string",
            Some(Value::String(s)) if s=="number"=>"number",
            _=>return Err("TypeError: invalid Date @@toPrimitive hint".into()),
        };
        if self.vm_is_proxy(&receiver){return Err("TypeError: Date @@toPrimitive requires proxy dispatch".into());}
        let state=ArrayForEachState{receiver,callback:Value::Undefined,this_arg:Value::Undefined,
            length:0,cursor:0,stage:ArrayForEachStage::DatePrimGet,length_object:None,mode:ArrayPredicate::DatePrimitive,
            current:Value::String(preferred.into()),accumulator:None,output:None,output_pos:0,flatten_source:None,
            flatten_length:0,flatten_index:0,concat_items:vec![],concat_item:0,fresh_output:false,
            from_ctor:Value::Undefined,from_method:None,from_iterator:None,from_next:None,
            ta_coercing_element:false,typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:None};
        self.resume_array_foreach(module,state,Value::Undefined)
    }

    pub(crate) fn start_string_html(&mut self,module:&crate::vm::bytecode::BytecodeModule,receiver:Value,method:&str,args:Vec<Value>)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        if matches!(receiver,Value::Null|Value::Undefined){return Err("TypeError: String HTML method called on null or undefined".into());}
        let state=ArrayForEachState{receiver:Value::Undefined,callback:args.first().cloned().unwrap_or(Value::Undefined),this_arg:Value::Undefined,
            length:0,cursor:0,stage:ArrayForEachStage::HtmlConvert,length_object:None,mode:ArrayPredicate::Html,
            current:Value::String(method.into()),accumulator:None,output:None,output_pos:0,flatten_source:None,flatten_length:0,flatten_index:0,
            concat_items:vec![],concat_item:0,fresh_output:false,from_ctor:Value::Undefined,from_method:None,from_iterator:None,from_next:None,
            ta_coercing_element:false,typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:None};
        self.resume_array_foreach(module,state,receiver)
    }

    pub(crate) fn start_uint8_encoding(&mut self,module:&crate::vm::bytecode::BytecodeModule,receiver:Value,method:&str,args:Vec<Value>)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::runtime::uint8_encoding::{EncodingOp,EncodingOptions};
        use crate::vm::ops_async::BuiltinOutcome;
        use crate::vm::ops_classes::{PropOutcome,CollectionCallback};
        let op=EncodingOp::parse(method)?;
        if !op.is_static(){
            let Value::Object(o)=receiver else{return Err("TypeError: incompatible Uint8Array receiver".into());};
            if crate::vm::helpers::shape_name_of(&self.heap,o).as_deref()!=Some("Uint8Array")||self.ta_view(o).is_none(){return Err("TypeError: incompatible Uint8Array receiver".into());}
            if !op.encode(){self.ta_validate_mutable(o)?;}
        }
        // Validate the input type before any observable options lookup.
        let input=if op.encode(){Value::Undefined}else{
            let v=args.first().cloned().unwrap_or(Value::Undefined);
            if !matches!(v,Value::String(_)|Value::Utf16String(_)){return Err("TypeError: encoding input must be String".into());}v
        };
        let options=args.get(if op.encode(){0}else{1}).cloned().unwrap_or(Value::Undefined);
        if !op.base64()||matches!(options,Value::Undefined){
            return Ok(BuiltinOutcome::Direct(self.vm_uint8_encoding_finish(receiver,op,&input,EncodingOptions::default())?));
        }
        if !matches!(options,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})||crate::vm::helpers::bigint_digits(&self.heap,&options).is_some(){return Err("TypeError: encoding options must be object".into());}
        if self.vm_is_proxy(&options){return Err("TypeError: encoding options require proxy dispatch".into());}
        let state=ArrayForEachState{receiver,callback:options.clone(),this_arg:Value::Undefined,
            length:0,cursor:0,stage:ArrayForEachStage::EncodingAlphabet,length_object:None,mode:ArrayPredicate::Uint8Encoding,
            current:Value::String(method.into()),accumulator:Some(input),output:None,output_pos:0,flatten_source:None,flatten_length:0,flatten_index:0,
            concat_items:vec![],concat_item:0,fresh_output:false,from_ctor:Value::Undefined,from_method:None,from_iterator:None,from_next:None,
            ta_coercing_element:false,typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:None};
        match self.vm_get_prop_or_accessor(options,Value::String("alphabet".into()))?{
            PropOutcome::Value(v)=>self.resume_array_foreach(module,state,v),
            PropOutcome::Getter(f,recv)=>{
                self.frames.last_mut().ok_or("missing encoding caller")?.pending_collection.push(CollectionCallback::ArrayForEach(state));
                match self.call_function_value(module,f,recv,vec![])?{
                    BuiltinOutcome::Direct(v)=>{
                        let Some(CollectionCallback::ArrayForEach(state))=self.frames.last_mut().and_then(|f|f.pending_collection.pop())else{return Err("missing encoding continuation".into());};
                        self.resume_array_foreach(module,state,v)
                    }
                    outcome=>Ok(outcome),
                }
            }
        }
    }

    pub(crate) fn start_array_to_string(&mut self,module:&crate::vm::bytecode::BytecodeModule,mut receiver:Value)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_classes::CollectionCallback;
        use crate::vm::ops_async::BuiltinOutcome;
        if matches!(receiver,Value::Null|Value::Undefined){return Err("TypeError: nullish Array.toString receiver".into());}
        if !matches!(receiver,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
            receiver=self.vm_wrap_primitive(receiver)?;
        }
        let state=ArrayForEachState{receiver:receiver.clone(),callback:Value::Undefined,this_arg:Value::Undefined,
            length:0,cursor:0,stage:ArrayForEachStage::ArrayToStringJoin,length_object:None,mode:ArrayPredicate::ToString,
            current:Value::Undefined,accumulator:None,output:None,output_pos:0,flatten_source:None,flatten_length:0,flatten_index:0,
            concat_items:vec![],concat_item:0,fresh_output:false,from_ctor:Value::Undefined,from_method:None,from_iterator:None,from_next:None,
            ta_coercing_element:false,typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:None};
        // ES Array.prototype.toString: Get(array, "join") is an ordinary
        // property read, so a Proxy array answers it through its `get` trap.
        match self.array_prop_get(&receiver,Value::String("join".into()))?{
            ArrayPropGet::Value(v)=>self.resume_array_foreach(module,state,v),
            ArrayPropGet::Call(f,recv,argv)=>{
                self.frames.last_mut().ok_or("missing Array.toString caller")?.pending_collection.push(CollectionCallback::ArrayForEach(state));
                match self.call_function_value(module,f,recv,argv)?{
                    BuiltinOutcome::Direct(v)=>{
                        let Some(CollectionCallback::ArrayForEach(state))=self.frames.last_mut().and_then(|f|f.pending_collection.pop())else{return Err("missing Array.toString continuation".into());};
                        self.resume_array_foreach(module,state,v)
                    }
                    outcome=>Ok(outcome),
                }
            }
        }
    }

    pub(crate) fn start_typed_join(&mut self,module:&crate::vm::bytecode::BytecodeModule,receiver:Value,args:Vec<Value>)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        let Value::Object(o)=receiver else{return Err("TypeError: incompatible TypedArray receiver".into());};
        let len=self.ta_valid_view_length(o)?;
        let sep=match args.first(){None|Some(Value::Undefined)=>Value::String(",".into()),Some(v)=>v.clone()};
        let state=ArrayForEachState{receiver:Value::Object(o),callback:Value::Undefined,this_arg:Value::Undefined,
            length:len as u64,cursor:0,stage:ArrayForEachStage::TypedJoinSeparator,length_object:None,mode:ArrayPredicate::TypedJoin,
            current:Value::Undefined,accumulator:None,output:None,output_pos:0,flatten_source:None,flatten_length:0,flatten_index:0,
            concat_items:vec![],concat_item:0,fresh_output:false,from_ctor:Value::Undefined,from_method:None,from_iterator:None,from_next:None,
            ta_coercing_element:false,typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:None};
        self.resume_array_foreach(module,state,sep)
    }

    pub(crate) fn start_typed_sort(&mut self,module:&crate::vm::bytecode::BytecodeModule,receiver:Value,method:&str,args:Vec<Value>)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        let compare=args.first().cloned().unwrap_or(Value::Undefined);
        if matches!(compare,Value::Undefined){return Ok(BuiltinOutcome::Direct(self.ta_default_sort(receiver,method,&args)?));}
        if !self.reflect_callable(&compare){return Err("TypeError: comparefn is not callable".into());}
        let Value::Object(src)=receiver else{return Err("TypeError: incompatible TypedArray receiver".into());};
        let len=self.ta_valid_view_length(src)?;
        if method=="sort"{self.ta_validate_mutable(src)?;}
        let name=crate::vm::helpers::shape_name_of(&self.heap,src).ok_or("TypeError: invalid TypedArray")?;
        let ty=crate::runtime::buffer::ElemType::from_ctor(&name).ok_or("TypeError: invalid TypedArray kind")?;
        let (b,off,_)=self.ta_view(src).ok_or("TypeError: invalid source view")?;
        let snapshot=self.buffers.read_range(b.0,off,len*ty.bpe()).ok_or("TypeError: invalid sort snapshot")?;
        let mut values=Vec::new();values.try_reserve_exact(len).map_err(|_|"RangeError: TypedArray sort allocation failed")?;
        for i in 0..len{values.push(self.ta_get_elem(src,i)?);}
        let state=ArrayForEachState{receiver:Value::Object(src),callback:compare,this_arg:Value::Undefined,
            length:len as u64,cursor:0,stage:ArrayForEachStage::TypedSortCompare,length_object:None,mode:ArrayPredicate::TypedSort,
            current:Value::String(method.into()),accumulator:None,output:None,output_pos:0,flatten_source:None,flatten_length:0,
            flatten_index:0,concat_items:values,concat_item:0,fresh_output:false,from_ctor:Value::Undefined,from_method:None,
            from_iterator:None,from_next:None,ta_coercing_element:false,typed_callback:false,
            typed_sort:Some(TypedSortState{snapshot,merge:crate::runtime::buffer::StableMergeOrder::new(len)?}),dense_shape:None,plain_callee:None,native_realm:None};
        self.resume_array_foreach(module,state,Value::Undefined)
    }

    pub(crate) fn start_typed_set(&mut self,module:&crate::vm::bytecode::BytecodeModule,receiver:Value,args:Vec<Value>)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        let Value::Object(o)=receiver else{return Err("TypeError: incompatible TypedArray receiver".into());};
        self.ta_valid_view_length(o)?;
        self.ta_validate_mutable(o)?;
        let source=args.first().cloned().unwrap_or(Value::Undefined);
        let offset=args.get(1).cloned().unwrap_or(Value::Undefined);
        let state=ArrayForEachState{receiver:Value::Object(o),callback:Value::Undefined,this_arg:Value::Undefined,
            length:0,cursor:0,stage:ArrayForEachStage::TypedSetOffset,length_object:None,mode:ArrayPredicate::TypedSet,
            current:source,accumulator:None,output:None,output_pos:0,flatten_source:None,flatten_length:0,
            flatten_index:0,concat_items:vec![],concat_item:0,fresh_output:false,from_ctor:Value::Undefined,
            from_method:None,from_iterator:None,from_next:None,ta_coercing_element:false,typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:None};
        self.resume_array_foreach(module,state,offset)
    }

    pub(crate) fn start_typed_mutation(&mut self,module:&crate::vm::bytecode::BytecodeModule,receiver:Value,method:&str,mut args:Vec<Value>)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        let Value::Object(o)=receiver else{return Err("TypeError: incompatible TypedArray receiver".into());};
        let len=if method=="subarray"{
            if !crate::vm::helpers::shape_name_of(&self.heap,o).is_some_and(|n|crate::vm::helpers::is_typed_array_name(&n)){return Err("TypeError: incompatible TypedArray receiver".into());}
            self.ta_length(o)
        }else{self.ta_valid_view_length(o)?};
        let search=matches!(method,"includes"|"indexOf"|"lastIndexOf");
        if !search&&!matches!(method,"at"|"slice"|"subarray"|"with"|"toReversed"){self.ta_validate_mutable(o)?;}
        if search&&len==0{return Ok(BuiltinOutcome::Direct(if method=="includes"{Value::Bool(false)}else{Value::Int(-1)}));}
        if method=="reverse"{return Ok(BuiltinOutcome::Direct(self.ta_finish_mutation(o,method,len,&[],0)?));}
        if method=="toReversed"{return Ok(BuiltinOutcome::Direct(self.ta_to_reversed(o,len)?));}
        let tracking=method=="subarray"&&self.ta_view(o).is_some_and(|(_,_,n)|n.is_none())&&matches!(args.get(1),None|Some(Value::Undefined));
        let seek=if search{args.first().cloned().unwrap_or(Value::Undefined)}else{Value::Undefined};
        if search{
            let from=args.get(1).cloned().unwrap_or_else(||if method=="lastIndexOf"{Value::Number((len-1) as f64)}else{Value::Undefined});
            args=vec![from];
        }
        let count=if method=="at"||search{1}else if matches!(method,"slice"|"subarray"|"with"){2}else{3};
        args.resize(count,Value::Undefined);
        let state=ArrayForEachState{receiver:Value::Object(o),callback:seek,this_arg:Value::Undefined,
            length:len as u64,cursor:0,stage:ArrayForEachStage::TypedMutationArgument,length_object:None,mode:ArrayPredicate::TypedMutation,
            current:Value::String(method.into()),accumulator:None,output:None,output_pos:0,flatten_source:None,flatten_length:0,
            flatten_index:0,concat_items:args,concat_item:0,fresh_output:tracking,from_ctor:Value::Undefined,from_method:None,
            from_iterator:None,from_next:None,ta_coercing_element:false,typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:None};
        self.resume_array_foreach(module,state,Value::Undefined)
    }

    pub(crate) fn start_typed_callback(&mut self,module:&crate::vm::bytecode::BytecodeModule,receiver:Value,mode:ArrayPredicate,args:Vec<Value>)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        let Value::Object(o)=receiver else{return Err("TypeError: incompatible TypedArray receiver".into());};
        let len=self.ta_valid_view_length(o)?;
        let callback=args.first().cloned().unwrap_or(Value::Undefined);
        if !self.vm_promise_callable(&callback)||matches!(&callback,Value::BuiltinMethod{method,..} if crate::vm::ops_objects::builtin_fn_name(method).is_none()){
            return Err("TypeError: TypedArray callback is not callable".into());
        }
        let initial=if mode.reduces(){args.get(1).cloned()}else{None};
        let state=ArrayForEachState{receiver:Value::Object(o),callback,this_arg:args.get(1).cloned().unwrap_or(Value::Undefined),
            length:len as u64,cursor:0,stage:if mode==ArrayPredicate::Map{ArrayForEachStage::BeginSpecies}else{ArrayForEachStage::Visit},length_object:None,mode,current:Value::Undefined,
            accumulator:initial,output:None,output_pos:0,flatten_source:None,flatten_length:0,flatten_index:0,
            concat_items:vec![],concat_item:0,fresh_output:false,from_ctor:Value::Undefined,from_method:None,
            from_iterator:None,from_next:None,ta_coercing_element:false,typed_callback:true,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:None};
        self.resume_array_foreach(module,state,Value::Undefined)
    }

    pub(crate) fn start_array_foreach(&mut self,module:&crate::vm::bytecode::BytecodeModule,receiver:Value,callback:Value,this_arg:Value,mode:ArrayPredicate,initial:Option<Value>)
        ->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_classes::CollectionCallback;
        use crate::vm::ops_async::BuiltinOutcome;
        if matches!(receiver,Value::Null|Value::Undefined){
            return Err("TypeError: Array.prototype.forEach on nullish receiver".into());
        }
        let receiver=if matches!(receiver,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){receiver}
            else{self.vm_wrap_primitive(receiver)?};
        let state=ArrayForEachState{receiver:receiver.clone(),callback,this_arg,length:0,cursor:0,stage:ArrayForEachStage::Length,length_object:None,mode,current:Value::Undefined,accumulator:initial,output:None,output_pos:0,flatten_source:None,flatten_length:0,flatten_index:0,concat_items:vec![],concat_item:0,fresh_output:false,from_ctor:Value::Undefined,from_method:None,from_iterator:None,from_next:None,ta_coercing_element:false,typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:self.native_call_realm};
        match self.array_prop_get(&receiver,Value::String("length".into()))?{
            ArrayPropGet::Value(v)=>self.resume_array_foreach(module,state,v),
            ArrayPropGet::Call(f,recv,argv)=>{
                self.frames.last_mut().ok_or("missing array caller")?.pending_collection.push(CollectionCallback::ArrayForEach(state));
                match self.call_function_value(module,f,recv,argv)?{
                    BuiltinOutcome::Direct(v)=>{
                        let Some(CollectionCallback::ArrayForEach(state))=self.frames.last_mut().and_then(|f|f.pending_collection.pop()) else{
                            return Err("missing array continuation".into());
                        };
                        self.resume_array_foreach(module,state,v)
                    }
                    outcome=>Ok(outcome),
                }
            }
        }
    }

    pub(crate) fn start_array_concat(&mut self,module:&crate::vm::bytecode::BytecodeModule,receiver:Value,args:Vec<Value>)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        if matches!(receiver,Value::Null|Value::Undefined){return Err("TypeError: Array.concat on nullish receiver".into());}
        let receiver=if matches!(receiver,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})&&crate::vm::helpers::bigint_digits(&self.heap,&receiver).is_none(){receiver}
            else{self.vm_wrap_primitive(receiver)?};
        let mut items=Vec::with_capacity(args.len()+1);
        items.push(receiver.clone());items.extend(args);
        let state=ArrayForEachState{receiver,callback:Value::Undefined,this_arg:Value::Undefined,length:0,cursor:0,
            stage:ArrayForEachStage::BeginSpecies,length_object:None,mode:ArrayPredicate::Concat,current:Value::Undefined,
            accumulator:None,output:None,output_pos:0,flatten_source:None,flatten_length:0,flatten_index:0,
            concat_items:items,concat_item:0,fresh_output:false,from_ctor:Value::Undefined,from_method:None,from_iterator:None,from_next:None,ta_coercing_element:false,typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:None};
        self.resume_array_foreach(module,state,Value::Undefined)
    }

    pub(crate) fn start_typed_static(&mut self,module:&crate::vm::bytecode::BytecodeModule,ctor:Value,method:&str,args:Vec<Value>)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        if !crate::vm::ops_classes::is_constructible_value(&self.heap,&ctor){return Err("TypeError: TypedArray static receiver is not a constructor".into());}
        if method=="from"{return self.start_array_from_mode(module,ctor,args,ArrayPredicate::TypedStatic);}
        let state=ArrayForEachState{receiver:Value::Undefined,callback:Value::Undefined,this_arg:Value::Undefined,
            length:args.len() as u64,cursor:0,stage:ArrayForEachStage::TypedStaticConstruct,length_object:None,mode:ArrayPredicate::TypedStatic,
            current:Value::Undefined,accumulator:None,output:None,output_pos:0,flatten_source:None,flatten_length:0,flatten_index:0,
            concat_items:args,concat_item:0,fresh_output:true,from_ctor:ctor,from_method:None,from_iterator:None,from_next:None,
            ta_coercing_element:false,typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:None};
        self.resume_array_foreach(module,state,Value::Undefined)
    }

    pub(crate) fn start_array_from(&mut self,module:&crate::vm::bytecode::BytecodeModule,ctor:Value,args:Vec<Value>)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        self.start_array_from_mode(module,ctor,args,ArrayPredicate::From)
    }

    // The primitive length and TypedArray-copy branches keep their direct
    // constructor path. Other object sources use the same GetMethod and
    // IteratorRecord machinery as Array.from, but collect iterable values
    // before converting, and interleave Get/conversion for array-like inputs.
    pub(crate) fn start_typed_array_ctor(&mut self,module:&crate::vm::bytecode::BytecodeModule,name:&str,args:Vec<Value>)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        let source=args.first().cloned().unwrap_or(Value::Undefined);
        if crate::vm::helpers::bigint_digits(&self.heap,&source).is_some(){
            return Err("TypeError: Cannot convert BigInt to index".into());
        }
        if let Value::Object(o)=&source{
            let sn=crate::vm::helpers::shape_name_of(&self.heap,*o).unwrap_or_default();
            if crate::vm::helpers::is_typed_array_name(&sn){
                return Ok(BuiltinOutcome::Direct(self.vm_typed_array_ctor(name,&args)?));
            }
            if self.buffers.get(o.0).is_some(){
                // Primitive fast path remains direct; only guest conversions
                // need the rooted number-hint continuation.
                if args.iter().skip(1).take(2).any(|v|self.reflect_object(v)){
                    return self.vm_typed_buffer_ctor_next(module,name,args,1);
                }
                return Ok(BuiltinOutcome::Direct(self.vm_typed_array_ctor(name,&args)?));
            }
        }else if !matches!(source,Value::Closure{..}|Value::BuiltinMethod{..}){
            return Ok(BuiltinOutcome::Direct(self.vm_typed_array_ctor(name,&args)?));
        }
        let ctor=Value::BuiltinMethod{receiver:Box::new(Value::Null),method:name.into()};
        self.start_array_from_mode(module,ctor,vec![source],ArrayPredicate::Typed)
    }

    fn start_array_from_mode(&mut self,module:&crate::vm::bytecode::BytecodeModule,ctor:Value,args:Vec<Value>,mode:ArrayPredicate)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_classes::CollectionCallback;
        use crate::vm::ops_async::BuiltinOutcome;
        let source=args.first().cloned().unwrap_or(Value::Undefined);
        let mapper=args.get(1).cloned().unwrap_or(Value::Undefined);
        if !matches!(mapper,Value::Undefined)&&!self.reflect_callable(&mapper){return Err("TypeError: Array.from mapper is not callable".into());}
        if matches!(source,Value::Null|Value::Undefined){return Err("TypeError: Array.from on nullish source".into());}
        let state=ArrayForEachState{receiver:source.clone(),callback:mapper,this_arg:args.get(2).cloned().unwrap_or(Value::Undefined),
            length:0,cursor:0,stage:ArrayForEachStage::FromMethod,length_object:None,mode,current:Value::Undefined,
            accumulator:None,output:None,output_pos:0,flatten_source:None,flatten_length:0,flatten_index:0,concat_items:vec![],concat_item:0,
            fresh_output:false,from_ctor:ctor,from_method:None,from_iterator:None,from_next:None,ta_coercing_element:false,typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:self.native_call_realm};
        // `GetMethod(items, @@iterator)` is an ordinary [[Get]]: a Proxy source
        // answers it through its `get` trap, so this read uses the same
        // Proxy-aware, resumable get as every element read below. A source
        // that merely *is* a Proxy is therefore no longer refused here — the
        // trap runs on the ordinary VM callback stack (see `array_prop_get`).
        match self.array_prop_get(&source,Value::Symbol(crate::vm::ops_iter::SYMBOL_ITERATOR))?{
            ArrayPropGet::Value(v)=>self.resume_array_foreach(module,state,v),
            ArrayPropGet::Call(f,recv,argv)=>{
                self.frames.last_mut().ok_or("missing Array.from caller")?.pending_collection.push(CollectionCallback::ArrayForEach(state));
                match self.call_function_value(module,f,recv,argv)?{
                    BuiltinOutcome::Direct(v)=>{
                        let Some(CollectionCallback::ArrayForEach(state))=self.frames.last_mut().and_then(|f|f.pending_collection.pop())else{return Err("missing Array.from continuation".into());};
                        self.resume_array_foreach(module,state,v)
                    }
                    outcome=>Ok(outcome),
                }
            }
        }
    }

    // ArrayBuffer construction shares the resumable number-hint coercion
    // path with Array.from and DataView. No guest callback executes while
    // a backing-store borrow is held.
    pub(crate) fn start_buffer_method(&mut self,module:&crate::vm::bytecode::BytecodeModule,receiver:Value,method:&str,args:Vec<Value>)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        let transfer=method.starts_with("ArrayBuffer.transfer");
        let shared=method=="SharedArrayBuffer.grow";
        let Some(v)=args.first()else{
            return Ok(BuiltinOutcome::Direct(if transfer{self.vm_transfer_buffer(receiver,method,&args)?}else{self.vm_resize_buffer(receiver,shared,&args)?}));
        };
        let object=matches!(v,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})&&crate::vm::helpers::bigint_digits(&self.heap,v).is_none();
        if !object{return Ok(BuiltinOutcome::Direct(if transfer{self.vm_transfer_buffer(receiver,method,&args)?}else{self.vm_resize_buffer(receiver,shared,&args)?}));}
        // Validate the receiver before running any guest conversion code.
        self.vm_validate_buffer_method(&receiver,transfer,shared)?;
        if self.vm_is_proxy(v){return Err("TypeError: buffer method requires proxy coercion dispatch".into());}
        let state=ArrayForEachState{receiver,callback:Value::Undefined,this_arg:Value::Undefined,
            length:0,cursor:0,stage:ArrayForEachStage::CoerceGet(0),length_object:Some(v.clone()),mode:ArrayPredicate::BufferMethod,
            current:Value::String(method.into()),accumulator:None,output:None,output_pos:0,flatten_source:None,flatten_length:0,
            flatten_index:0,concat_items:vec![],concat_item:0,fresh_output:false,from_ctor:Value::Undefined,from_method:None,
            from_iterator:None,from_next:None,ta_coercing_element:false,typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:None};
        self.resume_array_foreach(module,state,Value::Undefined)
    }

    pub(crate) fn start_buffer_ctor(&mut self,module:&crate::vm::bytecode::BytecodeModule,name:&str,args:Vec<Value>)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        let len=args.first().cloned().unwrap_or(Value::Undefined);
        let options=args.get(1).cloned().unwrap_or(Value::Undefined);
        let is_obj=|v:&Value|matches!(v,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})&&crate::vm::helpers::bigint_digits(&self.heap,v).is_none();
        if !is_obj(&len)&&!is_obj(&options){
            return Ok(crate::vm::ops_async::BuiltinOutcome::Direct(self.vm_construct_builtin(name,&args)?));
        }
        let state=ArrayForEachState{receiver:options,callback:Value::Undefined,this_arg:Value::Undefined,
            length:0,cursor:0,stage:ArrayForEachStage::BufferLength,length_object:None,mode:ArrayPredicate::Buffer,
            current:Value::String(name.into()),accumulator:None,output:None,output_pos:0,flatten_source:None,flatten_length:0,
            flatten_index:0,concat_items:vec![],concat_item:0,fresh_output:false,from_ctor:Value::Undefined,from_method:None,
            from_iterator:None,from_next:None,ta_coercing_element:false,typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:None};
        self.resume_array_foreach(module,state,len)
    }

    pub(crate) fn start_dataview_method(&mut self,module:&crate::vm::bytecode::BytecodeModule,receiver:Value,method:&str,mut args:Vec<Value>)->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        // Validate receiver and immutable setter guard before any conversion.
        self.vm_validate_dataview(&receiver,method.starts_with("set"))?;
        let count=if method.starts_with("set"){2}else{1};
        if args.len()<count{args.resize(count,Value::Undefined);}
        if !args[..count].iter().any(|v|matches!(v,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})&&crate::vm::helpers::bigint_digits(&self.heap,v).is_none()){
            return Ok(crate::vm::ops_async::BuiltinOutcome::Direct(self.vm_dataview_method(receiver,method,&args)?));
        }
        let state=ArrayForEachState{receiver,callback:Value::Undefined,this_arg:Value::Undefined,
            length:count as u64,cursor:0,stage:ArrayForEachStage::DataViewArgument,length_object:None,mode:ArrayPredicate::DataView,
            current:Value::String(method.into()),accumulator:None,output:None,output_pos:0,flatten_source:None,flatten_length:0,
            flatten_index:0,concat_items:args,concat_item:0,fresh_output:false,from_ctor:Value::Undefined,from_method:None,
            from_iterator:None,from_next:None,ta_coercing_element:false,typed_callback:false,typed_sort:None,dense_shape:None,plain_callee:None,native_realm:None};
        self.resume_array_foreach(module,state,Value::Undefined)
    }

    pub(crate) fn resume_array_foreach(&mut self,module:&crate::vm::bytecode::BytecodeModule,mut state:ArrayForEachState,mut value:Value)
        ->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_classes::{CollectionCallback,PropOutcome};
        use crate::vm::ops_async::BuiltinOutcome;
        loop {
            let (callee,this_arg,args)=match state.stage{
                ArrayForEachStage::Length=>{
                    // ToLength precedes IsCallable. Object coercion is
                    // still delegated to the existing conversion interface.
                    if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
                        return Err("TypeError: Cannot convert a BigInt value to a number".into());
                    }
                    let n=match crate::runtime::coercion::primitive_to_number(&value){
                        Some(n)=>n?,
                        None=>{
                            state.length_object=Some(value);
                            state.stage=ArrayForEachStage::CoerceGet(0);
                            value=Value::Undefined;
                            continue;
                        }
                    };
                    state.length=if n.is_nan()||n<=0.0{0}else{n.trunc().min(9007199254740991.0) as u64};
                    if matches!(state.mode,ArrayPredicate::From|ArrayPredicate::Typed|ArrayPredicate::TypedStatic){
                        state.stage=ArrayForEachStage::FromConstruct;
                        continue;
                    }
                    if state.mode==ArrayPredicate::Concat{
                        if state.output_pos.checked_add(state.length).is_none_or(|n|n>9007199254740991){
                            return Err("TypeError: array length overflow".into());
                        }
                        // O(total) spread: a provably plain dense source is
                        // appended with one backing-store copy instead of the
                        // per-element HasProperty/Get/CreateDataProperty loop.
                        if let Some(out)=state.output.clone(){
                            if let Some(next)=self.concat_dense_append(&out,state.fresh_output,state.output_pos,&state.current,state.length)?{
                                state.output_pos=next;
                                state.concat_item+=1;
                                state.stage=ArrayForEachStage::ConcatItem;
                                continue;
                            }
                        }
                        if state.fresh_output && state.length>(1<<22){
                            if let Some(indices)=self.concat_sparse_indices(&state.current,state.length)?{
                                for i in indices{
                                    let v=self.vm_get_prop(state.current.clone(),Value::String(i.to_string().into()))?;
                                    self.array_create_data_unbounded(state.output.as_ref().ok_or("missing concat result")?,state.fresh_output,state.output_pos+i,v)?;
                                }
                                state.output_pos+=state.length;
                                state.concat_item+=1;
                                state.stage=ArrayForEachStage::ConcatItem;
                                continue;
                            }
                        }
                        state.flatten_length=state.length;state.flatten_index=0;
                        state.stage=ArrayForEachStage::ConcatVisit;
                        continue;
                    }
                    if !self.vm_promise_callable(&state.callback) ||
                        matches!(&state.callback,Value::BuiltinMethod{method,..} if crate::vm::ops_objects::builtin_fn_name(method).is_none()){
                        return Err("TypeError: Array.forEach callback is not callable".into());
                    }
                    if state.mode.creates_array(){state.stage=ArrayForEachStage::BeginSpecies;}
                    else{state.stage=ArrayForEachStage::Visit;}
                    continue;
                }
                ArrayForEachStage::BeginSpecies=>{
                    // ES ArraySpeciesCreate(O, len): IsArray(O) decides whether
                    // `constructor` is read at all; a TypedArray result always
                    // takes the species path. A Proxy-wrapped array IS an array
                    // here (IsArray unwraps it), so it reads `constructor`
                    // through its `get` trap — no IsArray refusal remains.
                    let len=if state.mode==ArrayPredicate::Map{state.length}else{0};
                    if !state.typed_callback && !self.array_is_array(&state.receiver)?{
                        state.output=Some(self.vm_new_array_result(len)?);
                        state.fresh_output=true;
                        state.stage=if state.mode==ArrayPredicate::Concat{ArrayForEachStage::ConcatItem}else{ArrayForEachStage::Visit};
                        continue;
                    }
                    state.stage=ArrayForEachStage::SpeciesConstructor;
                    match self.array_prop_get(&state.receiver.clone(),Value::String("constructor".into()))?{
                        ArrayPropGet::Value(v)=>{value=v;continue;}
                        ArrayPropGet::Call(f,recv,argv)=>(f,recv,argv),
                    }
                }
                // OrdinaryToPrimitive(number), preceded by GetMethod(@@toPrimitive).
                // All getter and method calls use the same verified guest-call stack.
                //
                // Every one of these three reads is an ordinary [[Get]] on the
                // object being converted, so a Proxy value answers through its
                // `get` trap: `array_prop_get` hands the trap back as a call the
                // loop below parks on the ordinary VM frame stack. A Proxy
                // `{valueOf(){return 4}}` therefore coerces to 4 with exactly the
                // two `get` traps node counts (@@toPrimitive, valueOf) instead of
                // being refused, and the trap can never run twice.
                ArrayForEachStage::CoerceGet(step)=>{
                    if step>=3{return Err("TypeError: Cannot convert object to primitive value".into());}
                    let obj=state.length_object.clone().ok_or("missing length conversion receiver")?;
                    let key=match step{
                        0=>Value::Symbol(crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap()),
                        1 if matches!(state.mode,ArrayPredicate::TypedJoin|ArrayPredicate::Html|ArrayPredicate::DateParse)=>Value::String("toString".into()),
                        1=>Value::String("valueOf".into()),
                        _ if matches!(state.mode,ArrayPredicate::TypedJoin|ArrayPredicate::Html|ArrayPredicate::DateParse)=>Value::String("valueOf".into()),
                        _=>Value::String("toString".into()),
                    };
                    state.stage=ArrayForEachStage::CoerceCall(step);
                    match self.array_prop_get(&obj,key)?{
                        ArrayPropGet::Value(v)=>{value=v;continue;}
                        ArrayPropGet::Call(f,recv,argv)=>(f,recv,argv),
                    }
                }
                ArrayForEachStage::CoerceCall(step)=>{
                    let callable=self.vm_promise_callable(&value)
                        && !matches!(&value,Value::BuiltinMethod{method,..} if crate::vm::ops_objects::builtin_fn_name(method).is_none());
                    if !callable{
                        if step==0 && !matches!(value,Value::Undefined|Value::Null){
                            return Err("TypeError: @@toPrimitive is not callable".into());
                        }
                        state.stage=ArrayForEachStage::CoerceGet(step+1);
                        continue;
                    }
                    let recv=state.length_object.clone().ok_or("missing length conversion receiver")?;
                    state.stage=ArrayForEachStage::CoerceResult(step);
                    (value,recv,if step==0{
                        let hint=if matches!(state.mode,ArrayPredicate::TypedJoin|ArrayPredicate::Html|ArrayPredicate::DateParse){"string"}
                            else if state.mode==ArrayPredicate::DateConstruct&&state.length==1
                                && matches!(&state.current,Value::String(s) if s=="construct"){"default"}else{"number"};
                        vec![Value::String(hint.into())]
                    }else{vec![]})
                }
                ArrayForEachStage::CoerceResult(step)=>{
                    let object=matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
                        && crate::vm::helpers::bigint_digits(&self.heap,&value).is_none();
                    if object{
                        if step==0{return Err("TypeError: @@toPrimitive returned an object".into());}
                        state.stage=ArrayForEachStage::CoerceGet(step+1);
                    }else{
                        state.length_object=None;
                        state.stage=if state.mode==ArrayPredicate::DataView{ArrayForEachStage::DataViewConverted}
                            else if state.mode==ArrayPredicate::BufferMethod{ArrayForEachStage::BufferMethodConverted}
                            else if state.mode==ArrayPredicate::TypedSort{ArrayForEachStage::TypedSortResult}
                            else if state.mode==ArrayPredicate::DateSetter{ArrayForEachStage::DateSetterConverted}
                            else if state.mode==ArrayPredicate::DateConstruct{ArrayForEachStage::DateConstructConverted}
                            else if state.mode==ArrayPredicate::DateParse{ArrayForEachStage::DateParseValue}
                            else if state.mode==ArrayPredicate::DateJson{ArrayForEachStage::DateJsonPrimitive}
                            else if state.mode==ArrayPredicate::TypedJoin{ArrayForEachStage::TypedJoinSeparator}
                            else if state.mode==ArrayPredicate::Html{ArrayForEachStage::HtmlConvert}
                            else if state.mode==ArrayPredicate::TypedSet{
                                match state.concat_item{
                                    0=>ArrayForEachStage::TypedSetOffset,
                                    1=>ArrayForEachStage::TypedSetLength,
                                    _=>ArrayForEachStage::TypedSetStore,
                                }
                            }
                            else if state.mode==ArrayPredicate::TypedMutation{
                                if matches!(value,Value::Undefined)&&!matches!((&state.current,state.cursor),(Value::String(m),0) if m=="fill")&&!matches!((&state.current,state.cursor),(Value::String(m),1) if m=="with"){value=Value::Number(f64::NAN);}
                                ArrayForEachStage::TypedMutationConverted
                            }
                            else if state.mode==ArrayPredicate::Buffer{
                                if state.cursor==0{ArrayForEachStage::BufferLength}else{ArrayForEachStage::BufferAllocate}
                            }
                            else if state.typed_callback&&state.mode==ArrayPredicate::Map{ArrayForEachStage::TypedMapStore}
                            else if state.ta_coercing_element{ArrayForEachStage::TypedStore}else{ArrayForEachStage::Length};
                        if state.mode!=ArrayPredicate::Buffer{state.ta_coercing_element=false;}
                    }
                    continue;
                }
                // ArraySpeciesCreate: observable constructor lookup followed by
                // @@species lookup, both before visiting the first element.
                ArrayForEachStage::SpeciesConstructor=>{
                    if matches!(value,Value::Undefined){
                        state.stage=ArrayForEachStage::SpeciesValue;
                        continue;
                    }
                    // A non-Object `constructor` skips the @@species read and
                    // fails IsConstructor below, exactly like the reference.
                    if !matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
                        || crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
                        return Err("TypeError: array constructor is not an object".into());
                    }
                    let ctor=value.clone();
                    state.stage=ArrayForEachStage::SpeciesValue;
                    let key=Value::Symbol(crate::runtime::symbol::well_known_symbol("species").unwrap());
                    match self.array_prop_get(&ctor,key)?{
                        ArrayPropGet::Value(v)=>{
                            value=if self.array_species_is_receiver(&ctor,&v)?{ctor}else{v};
                            continue;
                        }
                        ArrayPropGet::Call(f,recv,argv)=>{
                            if Self::array_intrinsic_species(&f){value=ctor;continue;}
                            (f,recv,argv)
                        }
                    }
                }
                ArrayForEachStage::SpeciesValue=>{
                    let len=if state.mode==ArrayPredicate::Map{state.length}else if state.typed_callback{state.concat_items.len() as u64}else{0};
                    let argv=if state.typed_callback&&state.mode==ArrayPredicate::TypedMutation{state.concat_items.clone()}else{vec![Value::Number(len as f64)]};
                    if state.typed_callback&&matches!(value,Value::Undefined|Value::Null){
                        let Value::Object(src)=state.receiver else{return Err("missing TypedArray source".into());};
                        let name=crate::vm::helpers::shape_name_of(&self.heap,src).ok_or("missing TypedArray kind")?;
                        value=self.vm_typed_array_ctor(&name,&argv)?;
                        state.stage=ArrayForEachStage::SpeciesResult;continue;
                    }
                    if state.typed_callback&&matches!(&value,Value::BuiltinMethod{method,..} if method=="Array"){
                        // Ordinary Array is not an acceptable typed species result.
                        return Err("TypeError: incompatible TypedArray species result".into());
                    }
                    if matches!(value,Value::Undefined|Value::Null) || matches!(&value,Value::BuiltinMethod{method,..} if method=="Array"){
                        state.output=Some(self.vm_new_array_result(len)?);
                        state.fresh_output=true;
                        state.stage=if state.mode==ArrayPredicate::Concat{ArrayForEachStage::ConcatItem}else{ArrayForEachStage::Visit};
                        continue;
                    }
                    if !crate::vm::ops_classes::is_constructor_value(&self.heap,&value){
                        return Err("TypeError: array species is not a constructor".into());
                    }
                    state.stage=ArrayForEachStage::SpeciesResult;
                    self.frames.last_mut().ok_or("missing species caller")?.pending_collection.push(CollectionCallback::ArrayForEach(state));
                    match self.vm_construct_value(module,value.clone(),value,argv)?{
                        BuiltinOutcome::Direct(v)=>{
                            let Some(CollectionCallback::ArrayForEach(next))=self.frames.last_mut().and_then(|f|f.pending_collection.pop()) else{
                                return Err("missing species continuation".into());
                            };
                            state=next;value=v;continue;
                        }
                        outcome=>return Ok(outcome),
                    }
                }
                ArrayForEachStage::SpeciesResult=>{
                    if state.typed_callback{
                        let (Value::Object(src),Value::Object(dst))=(&state.receiver,&value)else{return Err("TypeError: species result is not a TypedArray".into());};
                        let kind=|o|crate::vm::helpers::shape_name_of(&self.heap,o).and_then(|n|crate::runtime::buffer::ElemType::from_ctor(&n));
                        if !matches!((kind(*src),kind(*dst)),(Some(a),Some(b)) if a.is_bigint()==b.is_bigint()){
                            return Err("TypeError: incompatible TypedArray species result".into());
                        }
                        if state.mode==ArrayPredicate::TypedMutation{
                            self.ta_valid_view_length(*dst)?;
                            if matches!(&state.current,Value::String(m) if m=="subarray"){return Ok(BuiltinOutcome::Direct(value));}
                            let count=state.flatten_length as usize;
                            if self.ta_valid_view_length(*dst)?<count{return Err("TypeError: undersized TypedArray species result".into());}
                            self.ta_validate_mutable(*dst)?;
                            self.ta_slice_copy(*src,*dst,state.flatten_index as usize,count)?;
                            return Ok(BuiltinOutcome::Direct(value));
                        }
                        let needed=if state.mode==ArrayPredicate::Map{state.length as usize}else{state.concat_items.len()};
                        if self.ta_valid_view_length(*dst)?<needed{return Err("TypeError: undersized TypedArray species result".into());}
                        self.ta_validate_mutable(*dst)?;
                        state.output=Some(value);
                        state.stage=if state.mode==ArrayPredicate::Filter{state.cursor=0;ArrayForEachStage::TypedFilterStore}else{ArrayForEachStage::Visit};
                        value=Value::Undefined;continue;
                    }
                    if !matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
                        return Err("TypeError: species constructor did not produce an object".into());
                    }
                    state.output=Some(std::mem::replace(&mut value,Value::Undefined));
                    // A species-constructed result is never the engine's own
                    // fresh dense array: element creation must go through the
                    // observable CreateDataPropertyOrThrow path.
                    state.fresh_output=false;
                    state.stage=if state.mode==ArrayPredicate::Concat{ArrayForEachStage::ConcatItem}else{ArrayForEachStage::Visit};
                    continue;
                }
                ArrayForEachStage::FromMethod=>{
                    if matches!(value,Value::Undefined|Value::Null){
                        if !matches!(state.receiver,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
                            state.receiver=self.vm_wrap_primitive(state.receiver.clone())?;
                        }
                        state.stage=ArrayForEachStage::Length;
                        // `LengthOfArrayLike` is `Get(items, "length")`: a Proxy
                        // array-like source answers through its `get` trap.
                        match self.array_prop_get(&state.receiver,Value::String("length".into()))?{
                            ArrayPropGet::Value(v)=>{value=v;continue;}
                            ArrayPropGet::Call(f,recv,argv)=>(f,recv,argv),
                        }
                    }else{
                        if !self.reflect_callable(&value){return Err("TypeError: Array.from iterator method is not callable".into());}
                        state.from_method=Some(std::mem::replace(&mut value,Value::Undefined));
                        state.stage=ArrayForEachStage::FromConstruct;
                        continue;
                    }
                }
                ArrayForEachStage::FromConstruct=>{
                    let len=if state.from_method.is_some(){0}else{state.length};
                    if state.mode==ArrayPredicate::TypedStatic{
                        if let Some(method)=state.from_method.clone(){
                            state.stage=ArrayForEachStage::FromIterator;
                            (method,state.receiver.clone(),vec![])
                        }else{state.stage=ArrayForEachStage::TypedStaticConstruct;continue;}
                    }else if state.mode==ArrayPredicate::Typed{
                        if let Some(method)=state.from_method.clone(){
                            state.stage=ArrayForEachStage::FromIterator;
                            (method,state.receiver.clone(),vec![])
                        }else{
                            let Value::BuiltinMethod{method,..}=&state.from_ctor else{return Err("missing typed constructor".into());};
                            state.output=Some(self.vm_typed_array_ctor(method,&[Value::Number(len as f64)])?);
                            state.stage=ArrayForEachStage::FromVisit;
                            continue;
                        }
                    }else{
                    if !crate::vm::ops_classes::is_constructible_value(&self.heap,&state.from_ctor)
                        || matches!(&state.from_ctor,Value::BuiltinMethod{method,..} if method=="Array"){
                        value=self.vm_new_array_holes(len as i64)?;
                        // Array.from's default %Array% is the *receiver*
                        // constructor's realm, not the JS mapper's realm.
                        // Only the actual foreign intrinsic Array is eligible;
                        // custom constructors and species keep their result.
                        if let Value::BuiltinMethod{method,..}=&state.from_ctor {
                            if let Some((home,"Array"))=crate::vm::realms::split_realm_builtin(method){
                                let proto=self.vm_realm_prototype(home,"Array")?;
                                if let Value::Object(o)=value{
                                    crate::vm::helpers::set_proto_link(
                                        heap_get_mut(&mut self.heap,o)?,Some(proto));
                                }
                            }
                        }
                        state.fresh_output=true;
                        state.stage=ArrayForEachStage::FromConstructed;
                        continue;
                    }
                    let ctor=state.from_ctor.clone();
                    let argv=if state.from_method.is_some(){vec![]}else{vec![Value::Number(len as f64)]};
                    state.stage=ArrayForEachStage::FromConstructed;
                    self.frames.last_mut().ok_or("missing Array.from constructor caller")?.pending_collection.push(CollectionCallback::ArrayForEach(state));
                    match self.vm_construct_value(module,ctor.clone(),ctor,argv)?{
                        BuiltinOutcome::Direct(v)=>{
                            let Some(CollectionCallback::ArrayForEach(next))=self.frames.last_mut().and_then(|f|f.pending_collection.pop())else{return Err("missing Array.from constructor continuation".into());};
                            state=next;value=v;continue;
                        }
                        outcome=>return Ok(outcome),
                    }
                    }
                }
                ArrayForEachStage::FromConstructed=>{
                    if !matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){return Err("TypeError: Array.from constructor result is not an object".into());}
                    state.output=Some(std::mem::replace(&mut value,Value::Undefined));
                    if let Some(method)=state.from_method.clone(){
                        state.stage=ArrayForEachStage::FromIterator;
                        (method,state.receiver.clone(),vec![])
                    }else{state.stage=ArrayForEachStage::FromVisit;continue;}
                }
                ArrayForEachStage::FromIterator=>{
                    if !matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})||crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){return Err("TypeError: Array.from iterator is not an object".into());}
                    // `GetIterator` / `IteratorNext` read `next`, `done` and
                    // `value` as ordinary [[Get]]s, so a Proxy iterator (or a
                    // Proxy iterator RESULT) answers through its `get` trap.
                    // `array_prop_get` parks the trap on the VM call stack, so
                    // the trap runs exactly once, in ES order.
                    state.from_iterator=Some(value.clone());
                    state.stage=ArrayForEachStage::FromNextMethod;
                    match self.array_prop_get(&value,Value::String("next".into()))?{
                        ArrayPropGet::Value(v)=>{value=v;continue;}
                        ArrayPropGet::Call(f,recv,argv)=>(f,recv,argv),
                    }
                }
                ArrayForEachStage::FromNextMethod=>{
                    if !self.reflect_callable(&value){return Err("TypeError: Array.from iterator next is not callable".into());}
                    state.from_next=Some(std::mem::replace(&mut value,Value::Undefined));
                    state.stage=ArrayForEachStage::FromNext;continue;
                }
                ArrayForEachStage::FromNext=>{
                    if state.cursor>=(1<<22){return Err("RangeError: Array.from iteration exceeds allocation limit".into());}
                    state.stage=ArrayForEachStage::FromStep;
                    (state.from_next.clone().ok_or("missing Array.from next")?,state.from_iterator.clone().ok_or("missing Array.from iterator")?,vec![])
                }
                ArrayForEachStage::FromStep=>{
                    if !matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})||crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){return Err("TypeError: iterator result is not an object".into());}
                    state.current=value.clone();state.stage=ArrayForEachStage::FromDone;
                    match self.array_prop_get(&value,Value::String("done".into()))?{
                        ArrayPropGet::Value(v)=>{value=v;continue;}
                        ArrayPropGet::Call(f,recv,argv)=>(f,recv,argv),
                    }
                }
                ArrayForEachStage::FromDone=>{
                    if crate::vm::helpers::to_boolean_heap(&self.heap,&value){
                        if state.mode==ArrayPredicate::TypedStatic{
                            state.length=state.concat_items.len() as u64;state.cursor=0;state.fresh_output=true;
                            state.from_method=None;state.from_iterator=None;state.from_next=None;
                            state.stage=ArrayForEachStage::TypedStaticConstruct;
                        }else if state.mode==ArrayPredicate::Typed{
                            let Value::BuiltinMethod{method,..}=&state.from_ctor else{return Err("missing typed constructor".into());};
                            state.length=state.concat_items.len() as u64;
                            state.output=Some(self.vm_typed_array_ctor(method,&[Value::Number(state.length as f64)])?);
                            state.cursor=0;
                            state.stage=ArrayForEachStage::TypedConvert;
                        }else{state.stage=ArrayForEachStage::FromFinish;}
                        continue;
                    }
                    state.stage=ArrayForEachStage::FromValue;
                    match self.array_prop_get(&state.current,Value::String("value".into()))?{
                        ArrayPropGet::Value(v)=>{value=v;continue;}
                        ArrayPropGet::Call(f,recv,argv)=>(f,recv,argv),
                    }
                }
                ArrayForEachStage::FromVisit=>{
                    if state.cursor>=state.length{state.stage=ArrayForEachStage::FromFinish;continue;}
                    if state.cursor>=(1<<22){return Err("RangeError: Array.from iteration exceeds allocation limit".into());}
                    state.stage=ArrayForEachStage::FromValue;
                    match self.array_prop_get(&state.receiver,Value::String(state.cursor.to_string().into()))?{
                        ArrayPropGet::Value(v)=>{value=v;continue;}
                        ArrayPropGet::Call(f,recv,argv)=>(f,recv,argv),
                    }
                }
                ArrayForEachStage::FromValue=>{
                    if state.mode==ArrayPredicate::TypedStatic{
                        if state.from_method.is_some(){
                            state.concat_items.push(std::mem::replace(&mut value,Value::Undefined));
                            state.cursor+=1;state.stage=ArrayForEachStage::FromNext;continue;
                        }
                        state.stage=ArrayForEachStage::TypedStaticMap;continue;
                    }
                    if state.mode==ArrayPredicate::Typed{
                        if state.from_method.is_some(){
                            state.concat_items.push(std::mem::replace(&mut value,Value::Undefined));
                            state.cursor+=1;state.stage=ArrayForEachStage::FromNext;continue;
                        }
                        state.stage=ArrayForEachStage::TypedStore;
                        continue;
                    }
                    state.stage=ArrayForEachStage::FromMapped;
                    if matches!(state.callback,Value::Undefined){continue;}
                    (state.callback.clone(),state.this_arg.clone(),vec![value,Value::Number(state.cursor as f64)])
                }
                ArrayForEachStage::HtmlConvert=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})&&crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        if self.vm_is_proxy(&value){return Err("TypeError: HTML conversion requires proxy dispatch".into());}
                        state.length_object=Some(std::mem::replace(&mut value,Value::Undefined));state.stage=ArrayForEachStage::CoerceGet(0);continue;
                    }
                    if matches!(value,Value::Symbol(_)){return Err(crate::vm::helpers::SYMBOL_TO_STRING_ERROR.into());}
                    let units=match value{Value::Utf16String(u)=>u,_=>self.render_val(&value).encode_utf16().collect()};
                    let Value::String(method)=&state.current else{return Err("missing HTML method".into());};
                    let (_,attr)=crate::runtime::annex_b_strings::tag_and_attr(method)?;
                    if state.cursor==0{
                        if attr.is_none(){return Ok(BuiltinOutcome::Direct(Value::from_utf16_units(crate::runtime::annex_b_strings::create_html(method,&units,None)?)));}
                        state.accumulator=Some(Value::Utf16String(units));state.cursor=1;value=state.callback.clone();continue;
                    }
                    let Some(Value::Utf16String(text))=state.accumulator.as_ref() else{return Err("missing HTML receiver string".into());};
                    return Ok(BuiltinOutcome::Direct(Value::from_utf16_units(crate::runtime::annex_b_strings::create_html(method,text,Some(&units))?)));
                }
                ArrayForEachStage::RegExpFlagGet=>{
                    if state.cursor>=8{
                        let values:[Value;8]=state.concat_items.try_into().map_err(|_|"invalid RegExp flags state")?;
                        return Ok(BuiltinOutcome::Direct(Value::String(crate::runtime::regexp_getters::flags_from_observed(&values).into())));
                    }
                    let prop=crate::runtime::regexp_getters::FLAG_READ[state.cursor as usize].0;
                    state.stage=ArrayForEachStage::RegExpFlagValue;
                    match self.vm_get_prop_or_accessor(state.receiver.clone(),Value::String(prop.into()))?{
                        PropOutcome::Value(v)=>{value=v;continue;}
                        PropOutcome::Getter(f,recv)=>(f,recv,vec![]),
                    }
                }
                ArrayForEachStage::RegExpFlagValue=>{
                    state.concat_items.push(std::mem::replace(&mut value,Value::Undefined));
                    state.cursor+=1;state.stage=ArrayForEachStage::RegExpFlagGet;continue;
                }
                ArrayForEachStage::DateParseValue=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
                        && crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        if self.vm_is_proxy(&value){return Err("TypeError: Date.parse requires proxy string coercion dispatch".into());}
                        state.length_object=Some(std::mem::replace(&mut value,Value::Undefined));
                        state.stage=ArrayForEachStage::CoerceGet(0);continue;
                    }
                    if matches!(value,Value::Symbol(_)){return Err("TypeError: Cannot convert a Symbol value to a string".into());}
                    let text=match value{
                        Value::String(s)=>Some(s.to_string()),
                        Value::Utf16String(u)=>String::from_utf16(&u).ok(),
                        other=>Some(self.render_val(&other)),
                    };
                    let ms=text.map_or(f64::NAN,|s|crate::runtime::date::date_parse(&s));
                    return Ok(BuiltinOutcome::Direct(Value::Number(ms)));
                }
                ArrayForEachStage::DateConstructArgument=>{
                    if state.cursor>=state.length{
                        if matches!(&state.current,Value::String(s) if s=="UTC"){
                            let nums=state.concat_items.iter().map(|v|crate::runtime::coercion::primitive_to_number(v).ok_or("incomplete Date.UTC coercion")?).collect::<Result<Vec<_>,_>>()?;
                            return Ok(BuiltinOutcome::Direct(Value::Number(crate::runtime::date::components_utc(&nums))));
                        }
                        return Ok(BuiltinOutcome::Direct(self.vm_construct_builtin("Date",&state.concat_items)?));
                    }
                    value=state.concat_items[state.cursor as usize].clone();
                    if matches!(value,Value::Object(_))&&crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        if self.vm_is_proxy(&value){return Err("TypeError: Date constructor requires proxy coercion dispatch".into());}
                        state.length_object=Some(std::mem::replace(&mut value,Value::Undefined));
                        state.stage=ArrayForEachStage::CoerceGet(0);continue;
                    }
                    state.stage=ArrayForEachStage::DateConstructConverted;continue;
                }
                ArrayForEachStage::DateConstructConverted=>{
                    if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){return Err("TypeError: Cannot convert BigInt to Number".into());}
                    if state.length==1&&matches!(&state.current,Value::String(s) if s=="construct"){
                        let out=match value{
                            Value::String(s)=>Value::Number(crate::runtime::date::date_parse(&s)),
                            Value::Utf16String(u)=>Value::Number(String::from_utf16(&u).map_or(f64::NAN,|s|crate::runtime::date::date_parse(&s))),
                            other=>Value::Number(crate::runtime::coercion::primitive_to_number(&other).ok_or("TypeError: Date constructor requires primitive")??),
                        };
                        return Ok(BuiltinOutcome::Direct(self.vm_construct_builtin("Date",&[out])?));
                    }
                    let n=crate::runtime::coercion::primitive_to_number(&value).ok_or("TypeError: Date constructor requires numeric primitive")??;
                    state.concat_items[state.cursor as usize]=Value::Number(n);
                    state.cursor+=1;state.stage=ArrayForEachStage::DateConstructArgument;continue;
                }
                ArrayForEachStage::DateJsonPrimitive=>{
                    if matches!(value,Value::Number(n)|Value::Float(n) if !n.is_finite()){
                        return Ok(BuiltinOutcome::Direct(Value::Null));
                    }
                    state.stage=ArrayForEachStage::DateJsonCall;
                    match self.vm_get_prop_or_accessor(state.receiver.clone(),Value::String("toISOString".into()))?{
                        PropOutcome::Value(v)=>{value=v;continue;}
                        PropOutcome::Getter(f,recv)=>(f,recv,vec![]),
                    }
                }
                ArrayForEachStage::DateJsonCall=>{
                    if !self.reflect_callable(&value){return Err("TypeError: toISOString is not callable".into());}
                    state.stage=ArrayForEachStage::DateJsonDone;
                    (value,state.receiver.clone(),vec![])
                }
                ArrayForEachStage::DateJsonDone=>return Ok(BuiltinOutcome::Direct(value)),
                ArrayForEachStage::DateSetterArgument=>{
                    if state.cursor>=state.length{
                        let Value::Object(o)=state.receiver else{return Err("missing Date setter receiver".into());};
                        let Value::String(m)=state.current else{return Err("missing Date setter method".into());};
                        let Some(Value::Number(t))=state.accumulator else{return Err("missing captured Date time".into());};
                        let mut numbers=Vec::new();
                        numbers.try_reserve_exact(state.concat_items.len()).map_err(|_|"RangeError: setter argument allocation failed")?;
                        for v in &state.concat_items{
                            numbers.push(crate::runtime::coercion::primitive_to_number(v).ok_or("incomplete Date setter coercion")??);
                        }
                        return Ok(BuiltinOutcome::Direct(self.vm_date_setter_complete(o,&m,t,&numbers)?));
                    }
                    value=state.concat_items[state.cursor as usize].clone();
                    if self.date_primitive_object(&value){
                        if self.vm_is_proxy(&value){return Err("TypeError: Date setter requires proxy coercion dispatch".into());}
                        state.length_object=Some(std::mem::replace(&mut value,Value::Undefined));
                        state.stage=ArrayForEachStage::CoerceGet(0);continue;
                    }
                    state.stage=ArrayForEachStage::DateSetterConverted;continue;
                }
                ArrayForEachStage::DateSetterConverted=>{
                    if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){return Err("TypeError: Cannot convert BigInt to Number".into());}
                    let n=crate::runtime::coercion::primitive_to_number(&value).ok_or("TypeError: Date setter requires numeric primitive")??;
                    state.concat_items[state.cursor as usize]=Value::Number(n);
                    state.cursor+=1;state.stage=ArrayForEachStage::DateSetterArgument;continue;
                }
                ArrayForEachStage::DatePrimGet=>{
                    if state.cursor>=2{return Err("TypeError: Cannot convert object to primitive value".into());}
                    let name=if matches!(&state.current,Value::String(s) if s=="string"){
                        if state.cursor==0{"toString"}else{"valueOf"}
                    }else if state.cursor==0{"valueOf"}else{"toString"};
                    state.stage=ArrayForEachStage::DatePrimCall;
                    match self.vm_get_prop_or_accessor(state.receiver.clone(),Value::String(name.into()))?{
                        PropOutcome::Value(v)=>{value=v;continue;}
                        PropOutcome::Getter(f,recv)=>(f,recv,vec![]),
                    }
                }
                ArrayForEachStage::DatePrimCall=>{
                    if !self.reflect_callable(&value){state.cursor+=1;state.stage=ArrayForEachStage::DatePrimGet;continue;}
                    state.stage=ArrayForEachStage::DatePrimResult;
                    (value,state.receiver.clone(),vec![])
                }
                ArrayForEachStage::DatePrimResult=>{
                    if self.date_primitive_object(&value){state.cursor+=1;state.stage=ArrayForEachStage::DatePrimGet;continue;}
                    return Ok(BuiltinOutcome::Direct(value));
                }
                ArrayForEachStage::EncodingAlphabet=>{
                    use crate::runtime::uint8_encoding::{self as encoding,EncodingOp};
                    let Value::String(method)=&state.current else{return Err("missing encoding method".into());};
                    let op=EncodingOp::parse(method)?;
                    state.fresh_output=encoding::alphabet(&value)?;
                    state.stage=ArrayForEachStage::EncodingOption;
                    let key=if op.encode(){"omitPadding"}else{"lastChunkHandling"};
                    match self.vm_get_prop_or_accessor(state.callback.clone(),Value::String(key.into()))?{
                        PropOutcome::Value(v)=>{value=v;continue;}
                        PropOutcome::Getter(f,recv)=>(f,recv,vec![]),
                    }
                }
                ArrayForEachStage::EncodingOption=>{
                    use crate::runtime::uint8_encoding::{self as encoding,EncodingOp,EncodingOptions};
                    let Value::String(method)=&state.current else{return Err("missing encoding method".into());};
                    let op=EncodingOp::parse(method)?;
                    let mut opts=EncodingOptions{url:state.fresh_output,..Default::default()};
                    if op.encode(){opts.omit=crate::vm::helpers::to_boolean_heap(&self.heap,&value);}
                    else{opts.mode=encoding::last_chunk(&value)?;}
                    return Ok(BuiltinOutcome::Direct(self.vm_uint8_encoding_finish(state.receiver,op,state.accumulator.as_ref().ok_or("missing encoding input")?,opts)?));
                }
                ArrayForEachStage::ArrayToStringJoin=>{
                    if self.reflect_callable(&value){
                        return self.call_function_value(module,value,state.receiver,vec![]);
                    }
                    return self.call_builtin(module,"ObjectProto.toString",state.receiver,vec![]);
                }
                ArrayForEachStage::TypedJoinSeparator=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})&&crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        if self.vm_is_proxy(&value){return Err("TypeError: TypedArray.join requires proxy coercion dispatch".into());}
                        state.length_object=Some(std::mem::replace(&mut value,Value::Undefined));
                        state.stage=ArrayForEachStage::CoerceGet(0);continue;
                    }
                    if matches!(value,Value::Symbol(_)){return Err("TypeError: Cannot convert a Symbol value to a string".into());}
                    let sep=match value{Value::Utf16String(u)=>u,_=>self.render_val(&value).encode_utf16().collect()};
                    let Value::Object(o)=state.receiver else{return Err("missing TypedArray receiver".into());};
                    return Ok(BuiltinOutcome::Direct(self.ta_join_units(o,state.length as usize,&sep)?));
                }
                ArrayForEachStage::TypedSortCompare=>{
                    let sort=state.typed_sort.as_mut().ok_or("missing sort state")?;
                    if let Some((i,j))=sort.merge.pair(){
                        state.stage=ArrayForEachStage::TypedSortResult;
                        (state.callback.clone(),Value::Undefined,vec![state.concat_items[i].clone(),state.concat_items[j].clone()])
                    }else{
                        let Value::Object(src)=state.receiver else{return Err("missing sort receiver".into());};
                        let Value::String(method)=state.current else{return Err("missing sort method".into());};
                        return Ok(BuiltinOutcome::Direct(self.ta_finish_custom_sort(src,&method,state.length as usize,&sort.snapshot,sort.merge.order())?));
                    }
                }
                ArrayForEachStage::TypedSortResult=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})&&crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        if self.vm_is_proxy(&value){return Err("TypeError: comparator result requires proxy coercion".into());}
                        state.length_object=Some(std::mem::replace(&mut value,Value::Undefined));state.stage=ArrayForEachStage::CoerceGet(0);continue;
                    }
                    if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){return Err("TypeError: Cannot convert BigInt to Number".into());}
                    let n=crate::runtime::coercion::primitive_to_number(&value).ok_or("TypeError: invalid comparator result")??;
                    state.typed_sort.as_mut().ok_or("missing sort state")?.merge.accept(n.is_nan()||n<=0.0);
                    state.stage=ArrayForEachStage::TypedSortCompare;continue;
                }
                ArrayForEachStage::TypedSetOffset|ArrayForEachStage::TypedSetLength|ArrayForEachStage::TypedSetValue=>{
                    let stage=state.stage;
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})&&crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        // `offset` and `length` are ToIntegerOrInfinity
                        // arguments of `%TypedArray%.prototype.set`, i.e. the
                        // same ToPrimitive(number) the coercion stage now runs
                        // Proxy-aware.
                        state.concat_item=match stage{ArrayForEachStage::TypedSetOffset=>0,ArrayForEachStage::TypedSetLength=>1,_=>2};
                        state.length_object=Some(std::mem::replace(&mut value,Value::Undefined));
                        state.stage=ArrayForEachStage::CoerceGet(0);continue;
                    }
                    match stage{
                        ArrayForEachStage::TypedSetOffset=>{
                            state.output_pos=self.vm_buffer_index(Some(&value))? as u64;
                            state.stage=ArrayForEachStage::TypedSetSource;
                        }
                        ArrayForEachStage::TypedSetLength=>{
                            if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){return Err("TypeError: Cannot convert BigInt to Number".into());}
                            let n=crate::runtime::coercion::primitive_to_number(&value).ok_or("TypeError: missing length conversion")??;
                            state.length=if n.is_nan()||n<=0.0{0}else{n.trunc().min(9007199254740991.0) as u64};
                            if state.output_pos.checked_add(state.length).is_none_or(|n|n>state.flatten_length){return Err("RangeError: source too large".into());}
                            state.stage=ArrayForEachStage::TypedSetVisit;
                        }
                        _=>state.stage=ArrayForEachStage::TypedSetStore,
                    }
                    continue;
                }
                ArrayForEachStage::TypedSetSource=>{
                    let Value::Object(dst)=state.receiver else{return Err("missing TypedArray destination".into());};
                    state.flatten_length=self.ta_valid_view_length(dst)? as u64;
                    if let Value::Object(src)=&state.current{
                        if crate::vm::helpers::shape_name_of(&self.heap,*src).is_some_and(|s|crate::vm::helpers::is_typed_array_name(&s)){
                            self.ta_set_from_typed(dst,*src,state.output_pos as usize)?;
                            return Ok(BuiltinOutcome::Direct(Value::Undefined));
                        }
                    }
                    if matches!(state.current,Value::Undefined|Value::Null){return Err("TypeError: nullish TypedArray.set source".into());}
                    if !matches!(state.current,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})||crate::vm::helpers::bigint_digits(&self.heap,&state.current).is_some(){
                        state.current=self.vm_wrap_primitive(state.current.clone())?;
                    }
                    // ES SetTypedArrayFromArrayLike: `LengthOfArrayLike(src)` and
                    // every indexed element are ordinary [[Get]]s, so a Proxy
                    // source answers through its `get` traps (and its
                    // @@iterator is deliberately NOT consulted — `set` is the
                    // array-like algorithm, not the iteration protocol). The
                    // traps run on the VM call stack via `array_prop_get`.
                    state.stage=ArrayForEachStage::TypedSetLength;
                    match self.array_prop_get(&state.current,Value::String("length".into()))?{
                        ArrayPropGet::Value(v)=>{value=v;continue;}
                        ArrayPropGet::Call(f,recv,argv)=>(f,recv,argv),
                    }
                }
                ArrayForEachStage::TypedSetVisit=>{
                    if state.cursor>=state.length{return Ok(BuiltinOutcome::Direct(Value::Undefined));}
                    state.stage=ArrayForEachStage::TypedSetValue;
                    match self.array_prop_get(&state.current,Value::String(state.cursor.to_string().into()))?{
                        ArrayPropGet::Value(v)=>{value=v;continue;}
                        ArrayPropGet::Call(f,recv,argv)=>(f,recv,argv),
                    }
                }
                ArrayForEachStage::TypedSetStore=>{
                    let Value::Object(dst)=state.receiver else{return Err("missing TypedArray destination".into());};
                    let name=crate::vm::helpers::shape_name_of(&self.heap,dst).ok_or("missing TypedArray kind")?;
                    self.ta_set_elem(&name,dst,(state.output_pos+state.cursor) as usize,std::mem::replace(&mut value,Value::Undefined))?;
                    state.cursor+=1;state.stage=ArrayForEachStage::TypedSetVisit;continue;
                }
                ArrayForEachStage::TypedMapStore=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})&&crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        if self.vm_is_proxy(&value){return Err("TypeError: TypedArray mapped value requires proxy conversion".into());}
                        state.length_object=Some(std::mem::replace(&mut value,Value::Undefined));
                        state.stage=ArrayForEachStage::CoerceGet(0);continue;
                    }
                    let Some(Value::Object(dst))=state.output.as_ref()else{return Err("missing mapped TypedArray".into());};
                    let name=crate::vm::helpers::shape_name_of(&self.heap,*dst).ok_or("missing species kind")?;
                    self.ta_set_elem(&name,*dst,state.cursor as usize,std::mem::replace(&mut value,Value::Undefined))?;
                    state.cursor+=1;state.stage=ArrayForEachStage::Visit;continue;
                }
                ArrayForEachStage::TypedFilterStore=>{
                    if state.cursor>=state.concat_items.len() as u64{
                        return Ok(BuiltinOutcome::Direct(state.output.take().ok_or("missing filtered TypedArray")?));
                    }
                    let Some(Value::Object(dst))=state.output.as_ref()else{return Err("missing filtered TypedArray".into());};
                    let name=crate::vm::helpers::shape_name_of(&self.heap,*dst).ok_or("missing species kind")?;
                    self.ta_set_elem(&name,*dst,state.cursor as usize,state.concat_items[state.cursor as usize].clone())?;
                    state.cursor+=1;continue;
                }
                ArrayForEachStage::TypedMutationArgument=>{
                    let Value::String(method)=&state.current else{return Err("missing TypedArray operation".into());};
                    if state.cursor>=state.concat_items.len() as u64{
                        let Value::Object(o)=state.receiver else{return Err("missing TypedArray receiver".into());};
                        if matches!(method.as_str(),"includes"|"indexOf"|"lastIndexOf"){
                            let Value::Number(n)=state.concat_items[0]else{return Err("missing TypedArray search index".into());};
                            return Ok(BuiltinOutcome::Direct(self.ta_search(o,method,state.length as usize,&state.callback,n)?));
                        }
                        if method=="at"{
                            let Value::Number(n)=state.concat_items[0]else{return Err("missing TypedArray index".into());};
                            let n=if n.is_nan(){0.0}else{n.trunc()};
                            let index=if n<0.0{state.length as f64+n}else{n};
                            return Ok(BuiltinOutcome::Direct(if index>=0.0&&index<state.length as f64{self.ta_get_elem(o,index as usize)?}else{Value::Undefined}));
                        }
                        if method=="with"{
                            let Value::Number(n)=state.concat_items[0]else{return Err("missing TypedArray replacement index".into());};
                            return Ok(BuiltinOutcome::Direct(self.ta_with(o,state.length as usize,n,state.output_pos)?));
                        }
                        if matches!(method.as_str(),"slice"|"subarray"){
                            let (Value::Number(a),Value::Number(b))=(&state.concat_items[0],&state.concat_items[1])else{return Err("missing TypedArray slice range".into());};
                            let start=*a as usize;let count=(*b as usize).saturating_sub(start);
                            state.flatten_index=start as u64;state.flatten_length=count as u64;
                            state.concat_items=if method=="subarray"{
                                let (buffer,off,_)=self.ta_view(o).ok_or("TypeError: invalid TypedArray view")?;
                                let bpe=crate::vm::helpers::shape_name_of(&self.heap,o).and_then(|n|crate::runtime::buffer::ElemType::from_ctor(&n)).ok_or("TypeError: invalid TypedArray kind")?.bpe();
                                let mut argv=vec![Value::Object(buffer),Value::Number((off+start*bpe) as f64)];
                                if !state.fresh_output{argv.push(Value::Number(count as f64));}argv
                            }else{vec![Value::Number(count as f64)]};
                            state.typed_callback=true;state.stage=ArrayForEachStage::BeginSpecies;continue;
                        }
                        let start=usize::from(method=="fill");
                        let indices=state.concat_items[start..].iter().map(|v|match v{Value::Number(n)=>Ok(*n as usize),_=>Err("missing TypedArray range")}).collect::<Result<Vec<_>,_>>()?;
                        return Ok(BuiltinOutcome::Direct(self.ta_finish_mutation(o,method,state.length as usize,&indices,state.output_pos)?));
                    }
                    value=state.concat_items[state.cursor as usize].clone();
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})&&crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        // `fill`/`with`/`copyWithin`/`slice`/`subarray`/`at`/
                        // `indexOf` arguments are converted with ToNumber, i.e.
                        // ToPrimitive(number), so a Proxy value answers through
                        // its `get` traps (@@toPrimitive, valueOf, toString) and
                        // those traps run on the VM call stack exactly once.
                        state.length_object=Some(std::mem::replace(&mut value,Value::Undefined));
                        state.stage=ArrayForEachStage::CoerceGet(0);
                    }else{state.stage=ArrayForEachStage::TypedMutationConverted;}
                    continue;
                }
                ArrayForEachStage::TypedMutationConverted=>{
                    let Value::String(method)=&state.current else{return Err("missing TypedArray operation".into());};
                    if (method=="fill"&&state.cursor==0)||(method=="with"&&state.cursor==1){
                        let Value::Object(o)=state.receiver else{return Err("missing TypedArray receiver".into());};
                        state.output_pos=self.ta_primitive_bits(o,std::mem::replace(&mut value,Value::Undefined))?;
                    }else{
                        if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){return Err("TypeError: Cannot convert BigInt to Number".into());}
                        let n=if matches!(value,Value::Undefined)&&(state.cursor==2||(state.cursor==1&&matches!(method.as_str(),"slice"|"subarray"))){state.length as f64}else{
                            crate::runtime::coercion::primitive_to_number(&value).ok_or("TypeError: missing primitive conversion")??
                        };
                        value=Value::Number(if matches!(method.as_str(),"at"|"includes"|"indexOf"|"lastIndexOf"|"with"){n}else{crate::runtime::number::relative_clamped_index(n,state.length as usize) as f64});
                    }
                    state.concat_items[state.cursor as usize]=std::mem::replace(&mut value,Value::Undefined);
                    state.cursor+=1;state.stage=ArrayForEachStage::TypedMutationArgument;continue;
                }
                ArrayForEachStage::BufferMethodConverted=>{
                    let Value::String(method)=state.current else{return Err("missing buffer operation".into());};
                    let len=Value::Number(self.vm_buffer_index(Some(&value))? as f64);
                    // Re-read backing-store state following observable conversion.
                    let result=if method.starts_with("ArrayBuffer.transfer"){
                        self.vm_transfer_buffer(state.receiver,&method,&[len])?
                    }else{self.vm_resize_buffer(state.receiver,method=="SharedArrayBuffer.grow",&[len])?};
                    return Ok(BuiltinOutcome::Direct(result));
                }
                ArrayForEachStage::BufferLength=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})&&crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        if self.vm_is_proxy(&value){return Err("TypeError: buffer length requires proxy coercion dispatch".into());}
                        state.length_object=Some(std::mem::replace(&mut value,Value::Undefined));
                        state.stage=ArrayForEachStage::CoerceGet(0);
                        continue;
                    }
                    state.length=self.vm_buffer_index(Some(&value))? as u64;
                    state.stage=ArrayForEachStage::BufferOptions;
                    continue;
                }
                ArrayForEachStage::BufferOptions=>{
                    state.cursor=1;
                    state.stage=ArrayForEachStage::BufferMaximum;
                    if matches!(state.receiver,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
                        &&crate::vm::helpers::bigint_digits(&self.heap,&state.receiver).is_none(){
                        if self.vm_is_proxy(&state.receiver){return Err("TypeError: buffer options require proxy dispatch".into());}
                        match self.vm_get_prop_or_accessor(state.receiver.clone(),Value::String("maxByteLength".into()))?{
                            PropOutcome::Value(v)=>{value=v;continue;}
                            PropOutcome::Getter(f,recv)=>(f,recv,vec![]),
                        }
                    }else{value=Value::Undefined;continue;}
                }
                ArrayForEachStage::BufferMaximum=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})&&crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        if self.vm_is_proxy(&value){return Err("TypeError: buffer maximum requires proxy coercion dispatch".into());}
                        // Undefined returned by ToPrimitive is a numeric zero,
                        // not the absent maxByteLength option.
                        state.ta_coercing_element=true;
                        state.length_object=Some(std::mem::replace(&mut value,Value::Undefined));
                        state.stage=ArrayForEachStage::CoerceGet(0);
                    }else{state.stage=ArrayForEachStage::BufferAllocate;}
                    continue;
                }
                ArrayForEachStage::BufferAllocate=>{
                    let max=if matches!(value,Value::Undefined)&&!state.ta_coercing_element{None}else{Some(self.vm_buffer_index(Some(&value))?)};
                    let Value::String(name)=state.current else{return Err("missing buffer constructor".into());};
                    return Ok(BuiltinOutcome::Direct(self.vm_alloc_buffer_max(&name,state.length as usize,max)?));
                }
                ArrayForEachStage::DataViewArgument=>{
                    if state.cursor>=state.length{
                        let Value::String(method)=state.current else{return Err("missing DataView operation".into());};
                        return Ok(BuiltinOutcome::Direct(self.vm_dataview_method(state.receiver,&method,&state.concat_items)?));
                    }
                    value=state.concat_items[state.cursor as usize].clone();
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})&&crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        // ToIndex(byteOffset) then ToNumber(value): both are
                        // ToPrimitive(number), so a Proxy argument answers
                        // through its `get` traps on the VM call stack.
                        state.length_object=Some(std::mem::replace(&mut value,Value::Undefined));
                        state.stage=ArrayForEachStage::CoerceGet(0);
                    }else{state.stage=ArrayForEachStage::DataViewConverted;}
                    continue;
                }
                ArrayForEachStage::DataViewConverted=>{
                    // ToIndex completes (including RangeError) before the
                    // setter's value conversion begins. Bounds checks follow
                    // both conversions, against the live backing store.
                    if state.cursor==0{value=Value::Number(self.vm_buffer_index(Some(&value))? as f64);}
                    state.concat_items[state.cursor as usize]=std::mem::replace(&mut value,Value::Undefined);
                    state.cursor+=1;state.stage=ArrayForEachStage::DataViewArgument;continue;
                }
                ArrayForEachStage::TypedStaticConstruct=>{
                    let ctor=state.from_ctor.clone();
                    let argv=vec![Value::Number(state.length as f64)];
                    state.stage=ArrayForEachStage::TypedStaticConstructed;
                    self.frames.last_mut().ok_or("missing TypedArray static caller")?.pending_collection.push(CollectionCallback::ArrayForEach(state));
                    match self.vm_construct_value(module,ctor.clone(),ctor,argv)?{
                        BuiltinOutcome::Direct(v)=>{
                            let Some(CollectionCallback::ArrayForEach(next))=self.frames.last_mut().and_then(|f|f.pending_collection.pop())else{return Err("missing TypedArray static continuation".into());};
                            state=next;value=v;continue;
                        }
                        outcome=>return Ok(outcome),
                    }
                }
                ArrayForEachStage::TypedStaticConstructed=>{
                    let Value::Object(o)=value else{return Err("TypeError: invalid TypedArray constructor result".into());};
                    if self.ta_valid_view_length(o)?<state.length as usize{return Err("TypeError: undersized TypedArray constructor result".into());}
                    self.ta_validate_mutable(o)?;
                    state.output=Some(Value::Object(o));state.cursor=0;
                    state.stage=if state.fresh_output{ArrayForEachStage::TypedConvert}else{ArrayForEachStage::FromVisit};
                    continue;
                }
                ArrayForEachStage::TypedStaticMap=>{
                    state.stage=ArrayForEachStage::TypedStore;
                    if matches!(state.callback,Value::Undefined){continue;}
                    (state.callback.clone(),state.this_arg.clone(),vec![value,Value::Number(state.cursor as f64)])
                }
                ArrayForEachStage::TypedConvert=>{
                    if state.cursor>=state.length{
                        return Ok(BuiltinOutcome::Direct(state.output.take().ok_or("missing TypedArray result")?));
                    }
                    value=state.concat_items[state.cursor as usize].clone();
                    state.stage=if state.mode==ArrayPredicate::TypedStatic{ArrayForEachStage::TypedStaticMap}else{ArrayForEachStage::TypedStore};
                    continue;
                }
                ArrayForEachStage::TypedStore=>{
                    let is_object=matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})&&crate::vm::helpers::bigint_digits(&self.heap,&value).is_none();
                    if is_object{
                        state.length_object=Some(std::mem::replace(&mut value,Value::Undefined));
                        state.ta_coercing_element=true;
                        state.stage=ArrayForEachStage::CoerceGet(0);
                        continue;
                    }
                    let Some(Value::Object(o))=state.output.as_ref()else{return Err("missing TypedArray result".into());};
                    let method=crate::vm::helpers::shape_name_of(&self.heap,*o).ok_or("missing TypedArray result kind")?;
                    self.ta_set_elem(&method,*o,state.cursor as usize,std::mem::replace(&mut value,Value::Undefined))?;
                    state.cursor+=1;
                    state.stage=if state.from_method.is_some()||(state.mode==ArrayPredicate::TypedStatic&&state.fresh_output){ArrayForEachStage::TypedConvert}else{ArrayForEachStage::FromVisit};
                    continue;
                }
                ArrayForEachStage::FromMapped=>{
                    if let Err(e)=self.array_callback_create_data(state.output.as_ref().ok_or("missing Array.from output")?,state.fresh_output,state.cursor,std::mem::replace(&mut value,Value::Undefined)){
                        if state.from_iterator.is_some(){
                            if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                                let reason=self.vm_make_error(kind,msg)?;
                                state.accumulator=Some(reason);
                                state.stage=ArrayForEachStage::FromCloseGet;
                                continue;
                            }
                        }
                        return Err(e);
                    }
                    state.cursor+=1;state.current=Value::Undefined;
                    state.stage=if state.from_method.is_some(){ArrayForEachStage::FromNext}else{ArrayForEachStage::FromVisit};
                    continue;
                }
                // IteratorClose on an abrupt mapper/CreateDataProperty
                // completion. The original exception wins over any error
                // during GetMethod(return) or Call(return).
                ArrayForEachStage::FromCloseGet=>{
                    let iterator=state.from_iterator.clone().ok_or("missing Array.from close iterator")?;
                    state.stage=ArrayForEachStage::FromCloseCall;
                    // `GetMethod(iterator, "return")` is an ordinary [[Get]]: a
                    // Proxy iterator answers through its `get` trap. Any error
                    // reading it (a revoked Proxy, a trap that throws) is
                    // superseded by the original exception, as the reference
                    // algorithm requires.
                    match self.array_prop_get(&iterator,Value::String("return".into())){
                        Ok(ArrayPropGet::Value(v))=>{value=v;continue;}
                        Ok(ArrayPropGet::Call(f,recv,argv))=>(f,recv,argv),
                        Err(_)=>return Ok(BuiltinOutcome::Raise(state.accumulator.take().ok_or("missing original Array.from exception")?)),
                    }
                }
                ArrayForEachStage::FromCloseCall=>{
                    if !self.reflect_callable(&value){
                        return Ok(BuiltinOutcome::Raise(state.accumulator.take().ok_or("missing original Array.from exception")?));
                    }
                    state.stage=ArrayForEachStage::FromCloseDone;
                    (value,state.from_iterator.clone().ok_or("missing Array.from close iterator")?,vec![])
                }
                ArrayForEachStage::FromCloseDone=>{
                    return Ok(BuiltinOutcome::Raise(state.accumulator.take().ok_or("missing original Array.from exception")?));
                }
                ArrayForEachStage::FromFinish=>{
                    if matches!(state.mode,ArrayPredicate::Typed|ArrayPredicate::TypedStatic){return Ok(BuiltinOutcome::Direct(state.output.take().ok_or("missing TypedArray result")?));}
                    let out=state.output.clone().ok_or("missing Array.from result")?;
                    state.stage=ArrayForEachStage::ConcatDone;
                    match self.vm_set_prop_or_accessor(out,Value::String("length".into()),Value::Number(state.cursor as f64))?{
                        crate::vm::ops_classes::SetOutcome::Done(true)=>continue,
                        crate::vm::ops_classes::SetOutcome::Done(false)=>return Err("TypeError: Array.from length write rejected".into()),
                        crate::vm::ops_classes::SetOutcome::Setter(f,recv,v)=>(f,recv,vec![v]),
                    }
                }
                ArrayForEachStage::ConcatItem=>{
                    if state.concat_item>=state.concat_items.len(){
                        let out=state.output.clone().ok_or("missing concat result")?;
                        let len=Value::Number(state.output_pos as f64);
                        state.stage=ArrayForEachStage::ConcatDone;
                        match self.vm_set_prop_or_accessor(out,Value::String("length".into()),len)?{
                            crate::vm::ops_classes::SetOutcome::Done(true)=>continue,
                            crate::vm::ops_classes::SetOutcome::Done(false)=>return Err("TypeError: concat length write rejected".into()),
                            crate::vm::ops_classes::SetOutcome::Setter(f,recv,v)=>(f,recv,vec![v]),
                        }
                    }else{
                        let item=state.concat_items[state.concat_item].clone();
                        state.current=item.clone();
                        state.stage=ArrayForEachStage::ConcatSpread;
                        if matches!(item,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})&&crate::vm::helpers::bigint_digits(&self.heap,&item).is_none(){
                            // `@@isConcatSpreadable` is an ordinary Get, so a
                            // Proxy item answers it through its trap; the
                            // IsArray fallback in ConcatSpread is Proxy-aware.
                            let key=Value::Symbol(crate::runtime::symbol::well_known_symbol("isConcatSpreadable").unwrap());
                            match self.array_prop_get(&item,key)?{
                                ArrayPropGet::Value(v)=>{value=v;continue;}
                                ArrayPropGet::Call(f,recv,argv)=>(f,recv,argv),
                            }
                        }else{value=Value::Bool(false);continue;}
                    }
                }
                ArrayForEachStage::ConcatSpread=>{
                    let spread=if matches!(value,Value::Undefined){
                        self.array_is_array(&state.current)?
                    }else{crate::vm::helpers::to_boolean_heap(&self.heap,&value)};
                    if spread{
                        state.stage=ArrayForEachStage::ConcatLength;
                        match self.array_prop_get(&state.current.clone(),Value::String("length".into()))?{
                            ArrayPropGet::Value(v)=>{value=v;continue;}
                            ArrayPropGet::Call(f,recv,argv)=>(f,recv,argv),
                        }
                    }else{
                        if state.output_pos>=9007199254740991{return Err("TypeError: array length overflow".into());}
                        self.array_create_data_unbounded(state.output.as_ref().ok_or("missing concat result")?,state.fresh_output,state.output_pos,state.current.clone())?;
                        state.output_pos+=1;state.concat_item+=1;state.stage=ArrayForEachStage::ConcatItem;
                        continue;
                    }
                }
                ArrayForEachStage::ConcatLength=>{
                    state.stage=ArrayForEachStage::Length;continue;
                }
                ArrayForEachStage::ConcatVisit=>{
                    if state.flatten_index>=state.flatten_length{
                        state.concat_item+=1;state.stage=ArrayForEachStage::ConcatItem;continue;
                    }
                    if state.flatten_index>(1<<22){return Err("RangeError: concat iteration exceeds allocation limit".into());}
                    let key=Value::String(state.flatten_index.to_string().into());
                    let mut pending=None;
                    match self.array_has_prop(&state.current.clone(),key.clone())?{
                        ArrayPropHas::Present(false)=>{
                            state.flatten_index+=1;state.output_pos+=1;continue;
                        }
                        ArrayPropHas::Present(true)=>{}
                        ArrayPropHas::Call(f,recv,argv)=>{
                            state.stage=ArrayForEachStage::ProxyHas(1);
                            pending=Some((f,recv,argv));
                        }
                    }
                    if let Some(call)=pending{call}else{
                        state.stage=ArrayForEachStage::ConcatElement;
                        match self.array_prop_get(&state.current.clone(),key)?{
                            ArrayPropGet::Value(v)=>{value=v;continue;}
                            ArrayPropGet::Call(f,recv,argv)=>(f,recv,argv),
                        }
                    }
                }
                ArrayForEachStage::ConcatElement=>{
                    self.array_create_data_unbounded(state.output.as_ref().ok_or("missing concat result")?,state.fresh_output,state.output_pos,std::mem::replace(&mut value,Value::Undefined))?;
                    state.output_pos+=1;state.flatten_index+=1;state.stage=ArrayForEachStage::ConcatVisit;continue;
                }
                ArrayForEachStage::ConcatDone=>return Ok(BuiltinOutcome::Direct(state.output.take().ok_or("missing concat result")?)),
                ArrayForEachStage::Visit=>{
                    if state.cursor>=state.length{
                        if state.typed_callback&&state.mode==ArrayPredicate::Filter{
                            state.stage=ArrayForEachStage::BeginSpecies;continue;
                        }
                        if state.mode.reduces(){
                            return Ok(BuiltinOutcome::Direct(state.accumulator.take()
                                .ok_or("TypeError: reduce of empty array without initial value")?));
                        }
                        if !state.mode.creates_array(){
                            return Ok(BuiltinOutcome::Direct(state.mode.empty_result()));
                        }
                        if state.typed_callback{
                            return Ok(BuiltinOutcome::Direct(state.output.take()
                                .ok_or("missing array species result")?));
                        }
                        // ES `map`/`filter`/`flatMap` finish with the result
                        // built only by CreateDataPropertyOrThrow: there is no
                        // closing length write, so a species constructor that
                        // produced its own length keeps it (node-verified).
                        let result=state.output.take()
                            .ok_or("missing array species result")?;
                        // `map`'s own result was built without the length
                        // override ArraySpeciesCreate(O, len) would carry
                        // (`vm_new_array_result`), so its length is restored
                        // here — once, not per created element.
                        if state.fresh_output && state.mode==ArrayPredicate::Map{
                            self.array_finish_fresh_result(&result,state.length);
                        }
                        return Ok(BuiltinOutcome::Direct(result));
                    }
                    // Preserve reference implementation's bounded work policy.
                    if state.cursor>(1<<22){return Err("RangeError: array operation exceeds allocation limit".into());}
                    let i=if state.mode.reverse(){state.length-1-state.cursor}else{state.cursor};
                    if state.typed_callback{
                        let Value::Object(o)=&state.receiver else{return Err("missing TypedArray receiver".into());};
                        value=self.ta_get_elem(*o,i as usize)?;
                        state.stage=ArrayForEachStage::Element;continue;
                    }
                    // Dense packed own-data fast path: no per-element key
                    // String allocation and no prototype-chain property walk.
                    // Semantics are preserved by re-reading every guard on
                    // each visit — a getter installed, a hole deleted, an
                    // element appended or popped by an earlier callback visit
                    // is all observed:
                    //   * FLAG_ARRAY on the interned shape (a Proxy, an
                    //     Arguments object, a TypedArray view and every
                    //     array-like carry a different shape/flags); the shape
                    //     probe is hoisted — a receiver shape already proven
                    //     plain is re-validated by identity alone and any
                    //     shape change re-runs the full shape/accessor probe,
                    //   * no logical-length override (the snapshot length
                    //     still describes the backing store),
                    //   * no ARRAY_NAMED_PROPERTIES sidecar (a named entry is
                    //     an own property that could shadow the element),
                    //   * no indexed descriptors and no indexed accessor
                    //     (describeProperty/freeze/seal/preventExtensions all
                    //     set the descriptor sidecar on arrays),
                    //   * i inside the backing store and not a hole.
                    // Under those guards the element is an own data property,
                    // so HasProperty is trivially true and Get cannot reach
                    // the prototype chain: the read is exactly fields[i].
                    let mut dense=None;
                    if !state.mode.visits_holes() && !state.mode.reverse() {
                        if let Value::Object(o)=&state.receiver {
                            let o=*o;
                            if let Ok(h)=heap_get(&self.heap,o){
                                let plain=match state.dense_shape{
                                    Some(sid)=>h.shape_id==sid,
                                    None=>self.heap.get_shape(h.shape_id)
                                            .is_some_and(|s|s.flags & FLAG_ARRAY != 0)
                                        && self.heap.indexed_accessors(o).is_none(),
                                };
                                if plain
                                    && h.flags & crate::runtime::object::ARRAY_LENGTH_OVERRIDE == 0
                                    && h.flags & crate::runtime::object::ARRAY_NAMED_PROPERTIES == 0
                                    && !crate::runtime::object::has_indexed_descriptors(h)
                                {
                                    if let Some(slot)=h.fields.get(i as usize){
                                        if !matches!(slot,Value::TdzSentinel){
                                            state.dense_shape=Some(h.shape_id);
                                            dense=Some(slot.clone());
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Some(slot)=dense{
                        // `reduce` consumes the element it just read, so its
                        // step is taken here instead of staging through
                        // `Element`: one pass over the stage match per
                        // element rather than two.
                        if state.mode.reduces(){
                            match state.accumulator.take(){
                                Some(acc)=>{
                                    state.stage=ArrayForEachStage::CallbackResult;
                                    let callee=state.callback.clone();
                                    let args=vec![acc,slot,Value::Number(i as f64),state.receiver.clone()];
                                    // Frame push for the callback already proven
                                    // to be an ordinary closure record: the park
                                    // stays ahead of the call, exactly as on the
                                    // generic path below.
                                    if matches!((state.plain_callee,&callee),(Some(h),Value::Object(o)) if h==o.0){
                                        self.frames.last_mut().ok_or("missing array caller")?
                                            .pending_collection.push(CollectionCallback::ArrayForEach(state));
                                        self.prepare_call(module,callee,Value::Undefined,None,args)?;
                                        return Ok(BuiltinOutcome::Pushed);
                                    }
                                    (callee,Value::Undefined,args)
                                }
                                None=>{
                                    state.accumulator=Some(slot);
                                    state.cursor+=1;
                                    state.stage=ArrayForEachStage::Visit;
                                    value=Value::Undefined;
                                    continue;
                                }
                            }
                        }else{
                            // Fused with `Element`: the dense read already
                            // produced the element, so the call is staged from
                            // here instead of looping once more through the
                            // stage match.
                            if matches!(state.mode,ArrayPredicate::Find|ArrayPredicate::FindLast|ArrayPredicate::Filter){
                                state.current=slot.clone();
                            }
                            state.stage=ArrayForEachStage::CallbackResult;
                            (state.callback.clone(),state.this_arg.clone(),
                                vec![slot,Value::Number(i as f64),state.receiver.clone()])
                        }
                    }else{
                        let key=Value::String(i.to_string().into());
                        let mut pending=None;
                        if !state.mode.visits_holes(){
                            // HasProperty(O, Pk) — a hole skips the indexed Get, and
                            // a Proxy answers through its `has` trap (forwarded to
                            // the target when it has none).
                            match self.array_has_prop(&state.receiver.clone(),key.clone())?{
                                ArrayPropHas::Present(false)=>{state.cursor+=1;continue;}
                                ArrayPropHas::Present(true)=>{}
                                ArrayPropHas::Call(f,recv,argv)=>{
                                    state.stage=ArrayForEachStage::ProxyHas(0);
                                    pending=Some((f,recv,argv));
                                }
                            }
                        }
                        if let Some(call)=pending{call}else{
                            state.stage=ArrayForEachStage::Element;
                            match self.array_prop_get(&state.receiver.clone(),key)?{
                                ArrayPropGet::Value(v)=>{value=v;continue;}
                                ArrayPropGet::Call(f,recv,argv)=>(f,recv,argv),
                            }
                        }
                    }
                }
                ArrayForEachStage::Element=>{
                    let i=if state.mode.reverse(){state.length-1-state.cursor}else{state.cursor};
                    if state.mode.reduces(){
                        if let Some(acc)=state.accumulator.take(){
                            state.stage=ArrayForEachStage::CallbackResult;
                            (state.callback.clone(),Value::Undefined,vec![acc,value,Value::Number(i as f64),state.receiver.clone()])
                        }else{
                            state.accumulator=Some(value);
                            state.cursor+=1;
                            state.stage=ArrayForEachStage::Visit;
                            value=Value::Undefined;
                            continue;
                        }
                    }else{
                        if matches!(state.mode,ArrayPredicate::Find|ArrayPredicate::FindLast|ArrayPredicate::Filter){state.current=value.clone();}
                        let args=vec![value,Value::Number(i as f64),state.receiver.clone()];
                        state.stage=ArrayForEachStage::CallbackResult;
                        (state.callback.clone(),state.this_arg.clone(),args)
                    }
                }
                // FlattenIntoArray at depth 1: snapshot the returned array's
                // length and visit only present elements, without recursing
                // into nested arrays.
                ArrayForEachStage::FlattenVisit=>{
                    if state.flatten_index>=state.flatten_length{
                        state.flatten_source=None;
                        state.cursor+=1;
                        state.stage=ArrayForEachStage::Visit;
                        continue;
                    }
                    let src=state.flatten_source.clone().ok_or("missing flatMap source")?;
                    let key=Value::String(state.flatten_index.to_string().into());
                    let mut pending=None;
                    match self.array_has_prop(&src,key.clone())?{
                        ArrayPropHas::Present(false)=>{state.flatten_index+=1;continue;}
                        ArrayPropHas::Present(true)=>{}
                        ArrayPropHas::Call(f,recv,argv)=>{
                            state.stage=ArrayForEachStage::ProxyHas(2);
                            pending=Some((f,recv,argv));
                        }
                    }
                    if let Some(call)=pending{call}else{
                        state.stage=ArrayForEachStage::FlattenElement;
                        match self.array_prop_get(&src,key)?{
                            ArrayPropGet::Value(v)=>{value=v;continue;}
                            ArrayPropGet::Call(f,recv,argv)=>(f,recv,argv),
                        }
                    }
                }
                ArrayForEachStage::FlattenElement=>{
                    self.array_callback_create_data(state.output.as_ref().ok_or("missing flatMap result")?,state.fresh_output,state.output_pos,std::mem::replace(&mut value,Value::Undefined))?;
                    state.output_pos+=1;
                    state.flatten_index+=1;
                    state.stage=ArrayForEachStage::FlattenVisit;
                    continue;
                }
                // A Proxy `has` trap answer. `false` is a hole: the site skips
                // its indexed Get and advances exactly as HasProperty-false
                // would; `true` runs the indexed Get of that same site.
                ArrayForEachStage::ProxyHas(site)=>{
                    let present=crate::vm::helpers::to_boolean_heap(&self.heap,&value);
                    if !present{
                        match site{
                            0=>state.cursor+=1,
                            1=>{state.flatten_index+=1;state.output_pos+=1;}
                            _=>state.flatten_index+=1,
                        }
                        state.stage=match site{
                            0=>ArrayForEachStage::Visit,
                            1=>ArrayForEachStage::ConcatVisit,
                            _=>ArrayForEachStage::FlattenVisit,
                        };
                        continue;
                    }
                    let (source,key)=match site{
                        0=>{
                            let i=if state.mode.reverse(){state.length-1-state.cursor}else{state.cursor};
                            (state.receiver.clone(),Value::String(i.to_string().into()))
                        }
                        1=>(state.current.clone(),Value::String(state.flatten_index.to_string().into())),
                        _=>(state.flatten_source.clone().ok_or("missing flatMap source")?,
                            Value::String(state.flatten_index.to_string().into())),
                    };
                    state.stage=match site{
                        0=>ArrayForEachStage::Element,
                        1=>ArrayForEachStage::ConcatElement,
                        _=>ArrayForEachStage::FlattenElement,
                    };
                    match self.array_prop_get(&source,key)?{
                        ArrayPropGet::Value(v)=>{value=v;continue;}
                        ArrayPropGet::Call(f,recv,argv)=>(f,recv,argv),
                    }
                }
                // LengthOfArrayLike of the array a flatMap callback returned.
                // The logical length is a real `Get`, so a Proxy flatten source
                // answers it through its trap and an override is honoured.
                ArrayForEachStage::FlattenStart=>{
                    let src=state.flatten_source.clone().ok_or("missing flatMap source")?;
                    state.stage=ArrayForEachStage::FlattenLength;
                    match self.array_prop_get(&src,Value::String("length".into()))?{
                        ArrayPropGet::Value(v)=>{value=v;continue;}
                        ArrayPropGet::Call(f,recv,argv)=>(f,recv,argv),
                    }
                }
                ArrayForEachStage::FlattenLength=>{
                    if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
                        return Err("TypeError: Cannot convert a BigInt value to a number".into());
                    }
                    let n=crate::runtime::coercion::primitive_to_number(&value)
                        .ok_or("TypeError: flatMap source length requires a primitive")??;
                    let len=if n.is_nan()||n<=0.0{0}
                        else{n.trunc().min(9_007_199_254_740_991.0) as u64};
                    if len>(1<<22){return Err("RangeError: array operation exceeds allocation limit".into());}
                    state.flatten_length=len;
                    state.flatten_index=0;
                    state.stage=ArrayForEachStage::FlattenVisit;
                    continue;
                }
                ArrayForEachStage::CallbackResult=>{
                    if state.mode.reduces(){
                        state.accumulator=Some(value);
                        state.cursor+=1;
                        state.stage=ArrayForEachStage::Visit;
                        value=Value::Undefined;
                        continue;
                    }
                    let yes=crate::vm::helpers::to_boolean_heap(&self.heap,&value);
                    match state.mode{
                        ArrayPredicate::Map=>{
                            if state.typed_callback{
                                state.stage=ArrayForEachStage::TypedMapStore;continue;
                            }
                            self.array_callback_create_data(state.output.as_ref().ok_or("missing map result")?,state.fresh_output,state.cursor,std::mem::replace(&mut value,Value::Undefined))?;
                        }
                        ArrayPredicate::FlatMap=>{
                            // IsArray(element) decides the flatten step; a
                            // Proxy-wrapped array unwraps here instead of being
                            // refused, and its length is read observably by the
                            // FlattenStart/FlattenLength stages.
                            if self.array_is_array(&value)?{
                                state.flatten_source=Some(std::mem::replace(&mut value,Value::Undefined));
                                state.stage=ArrayForEachStage::FlattenStart;
                                continue;
                            }else{
                                self.array_callback_create_data(state.output.as_ref().ok_or("missing flatMap result")?,state.fresh_output,state.output_pos,std::mem::replace(&mut value,Value::Undefined))?;
                                state.output_pos+=1;
                            }
                        }
                        ArrayPredicate::Filter if yes=>{
                            if state.typed_callback{
                                state.concat_items.push(state.current.clone());
                                state.current=Value::Undefined;state.cursor+=1;state.stage=ArrayForEachStage::Visit;continue;
                            }
                            self.array_callback_create_data(state.output.as_ref().ok_or("missing filter result")?,state.fresh_output,state.output_pos,state.current.clone())?;
                            state.output_pos+=1;
                        }
                        ArrayPredicate::Some if yes=>return Ok(BuiltinOutcome::Direct(Value::Bool(true))),
                        ArrayPredicate::Every if !yes=>return Ok(BuiltinOutcome::Direct(Value::Bool(false))),
                        ArrayPredicate::Find|ArrayPredicate::FindLast if yes=>return Ok(BuiltinOutcome::Direct(state.current)),
                        ArrayPredicate::FindIndex|ArrayPredicate::FindLastIndex if yes=>{
                            let i=if state.mode.reverse(){state.length-1-state.cursor}else{state.cursor};
                            return Ok(BuiltinOutcome::Direct(Value::Number(i as f64)));
                        }
                        _=>{}
                    }
                    state.current=Value::Undefined;
                    state.cursor+=1;
                    state.stage=ArrayForEachStage::Visit;
                    continue;
                }
            };
            // A callback already proven to be an ordinary closure record is
            // pushed straight away: the generic dispatch has nothing left to do
            // for it (its early return IS this `prepare_call`), so re-proving it
            // per element would only repeat the bound / `%Function.prototype%` /
            // ShadowRealm / Proxy probes.
            if matches!((state.plain_callee,&callee),(Some(h),Value::Object(o)) if h==o.0){
                let caller=self.frames.len().checked_sub(1).ok_or("missing array caller")?;
                self.frames.get_mut(caller).ok_or("missing array caller")?
                    .pending_collection.push(CollectionCallback::ArrayForEach(state));
                self.prepare_call(module,callee,this_arg,None,args)?;
                return Ok(BuiltinOutcome::Pushed);
            }
            let prove_callee=state.plain_callee.is_none();
            // The handle the proof needs outlives the call, which consumes
            // `callee` (Value is not Copy).
            let callee_obj=match &callee{Value::Object(o)=>Some(*o),_=>None};
            let caller=self.frames.len().checked_sub(1).ok_or("missing array caller")?;
            // `state` MOVES into the continuation: the `Direct` arm hands it
            // back and every other arm returns, so the machine never keeps (and
            // clones then drops) a second copy per element.
            self.frames.get_mut(caller).ok_or("missing array caller")?
                .pending_collection.push(CollectionCallback::ArrayForEach(state));
            match self.call_function_value(module,callee,this_arg,args){
                Ok(BuiltinOutcome::Direct(v))=>{
                    let Some(CollectionCallback::ArrayForEach(next))=
                        self.frames.get_mut(caller).and_then(|f|f.pending_collection.pop()) else{
                        return Err("missing array continuation".into());
                    };
                    state=next;value=v;
                }
                Ok(outcome)=>{
                    // First callback of this walk: when the generic dispatch
                    // pushed a frame for the callback's own body (its
                    // `[fid, env]` record resolved to that fid, no Proxy
                    // rebrand, no `%Function.prototype%`, no ShadowRealm
                    // wrapper), remember the handle so every remaining element
                    // pushes the frame directly.
                    if prove_callee {
                        if let BuiltinOutcome::Pushed=&outcome {
                            if let Some(o)=callee_obj {
                                let proven=if let Ok(h)=heap_get(&self.heap,o){
                                    let fid=match h.fields.first(){
                                        Some(Value::Int(i))=>Some(*i as u32),
                                        Some(Value::Float(f))=>Some(*f as u32),
                                        _=>None,
                                    };
                                    fid.is_some_and(|fid|self.frames.last().is_some_and(|f|f.func==fid))
                                        && h.flags & crate::runtime::object::PROXY_INSTANCE == 0
                                        && !self.vm_is_function_prototype(o)
                                        && !matches!(crate::vm::helpers::shape_name_ref(&self.heap,o),
                                            Some(crate::vm::ops_shadowrealm::CTOR_SHAPE)
                                            |Some(crate::vm::ops_shadowrealm::METHOD_SHAPE)
                                            |Some(crate::vm::ops_shadowrealm::WRAPPED_SHAPE))
                                }else{false};
                                if proven {
                                    // Stamp the CALLER's continuation. The frame
                                    // `call_function_value` just pushed is the
                                    // callee's and its `pending_collection` is
                                    // empty, so reading the top frame here never
                                    // recorded the proof and left the direct
                                    // dispatch above unreachable.
                                    if let Some(CollectionCallback::ArrayForEach(st))=
                                        self.frames.get_mut(caller).and_then(|f|f.pending_collection.last_mut()){
                                        st.plain_callee=Some(o.0);
                                    }
                                }
                            }
                        }
                    }
                    return Ok(outcome);
                }
                Err(e)=>return Err(e),
            }
        }
    }

    /// Bulk append for one spread source of `Array.prototype.concat`.
    ///
    /// Returns `Some(new_output_pos)` when `src[0..len]` was appended to the
    /// fresh default-species result `out` by copying the dense backing store,
    /// or `None` when the ordinary `HasProperty`/`Get`/`CreateDataProperty`
    /// loop in `ConcatVisit`/`ConcatElement` must run instead. That loop costs
    /// ~650 ns per element (one `String` index allocation, a property lookup,
    /// a `Value` clone), so a one-million-element spread takes seconds; the
    /// dense copy is one clone plus a memmove per element.
    ///
    /// Every condition below is a proof that the loop would perform exactly
    /// this write sequence: `fresh` means the result came from the *default*
    /// species (`ArrayCreate`), so no guest code ever holds it; neither side
    /// may be a Proxy nor carry an indexed accessor, an attribute row or a
    /// named descriptor; and when the source holds a hole, no index below
    /// `len` may be reachable through its prototype chain (`concat` only walks
    /// the chain for a hole, where `HasProperty(O,k)` decides between "skip"
    /// and `Get`). A hole is copied as the internal hole marker, which is
    /// exactly what "the loop never wrote index k" means everywhere else in
    /// this file.
    fn concat_dense_append(&mut self,out:&Value,fresh:bool,out_pos:u64,src:&Value,len:u64)->Result<Option<u64>,String>{
        if !fresh{return Ok(None);}
        let Value::Object(dst)=out else{return Ok(None);};
        let Value::Object(so)=src else{return Ok(None);};
        let (dst,so)=(*dst,*so);
        // The fresh result cannot be the source; a self-copy would need a
        // temporary and buys nothing (concat never reaches it).
        if dst==so{return Ok(None);}
        if self.vm_is_proxy(src){return Ok(None);}
        // The per-source element guard of `ConcatVisit` (`flatten_index >
        // 1<<22`) and the dense-store bound of
        // `array_create_data_unbounded` (`i < 1<<22`) keep their exact
        // meaning: beyond them the ordinary path runs unchanged.
        if len>(1<<22){return Ok(None);}
        let total=match out_pos.checked_add(len){Some(t)=>t,None=>return Ok(None)};
        if total>MAX_ARRAY_LENGTH as u64||total>(1<<22){return Ok(None);}
        // Destination: a plain dense Array whose dense prefix is at most
        // `out_pos` (a logical-length override would hide written slots in
        // the sidecar) with no attribute rows. `CreateDataProperty` never
        // consults setters, so the result's prototype chain is irrelevant
        // here. Any slot between the prefix and `out_pos` is a hole the
        // ordinary loop skipped; it is materialised as the hole marker, which
        // is what a later `array_create_data_unbounded` would do anyway.
        {
            let h=heap_get(&self.heap,dst)?;
            if h.fields.len() as u64>out_pos
                ||h.flags&crate::runtime::object::ARRAY_LENGTH_OVERRIDE!=0
                ||crate::runtime::object::has_indexed_descriptors(h){return Ok(None);}
            if h.flags&crate::runtime::object::ARRAY_NAMED_PROPERTIES!=0&&self.heap.array_named(dst).is_some(){return Ok(None);}
            if !self.heap.get_shape(h.shape_id).is_some_and(|s|s.name=="Array"&&s.field_names.is_empty()){return Ok(None);}
        }
        // Source: an ordinary dense Array whose `length` really is its dense
        // prefix (so the `Get(O,"length")` already performed needs no
        // prototype read) and whose elements are all own dense slots.
        let dense={
            let h=heap_get(&self.heap,so)?;
            if obj_flags(&self.heap,so)?&FLAG_ARRAY==0{return Ok(None);}
            if crate::runtime::object::has_indexed_descriptors(h){return Ok(None);}
            // A front gap makes `fields.len()` (the physical store) longer
            // than the logical length, so the `take`/`holes` arithmetic below
            // would read the dead prefix as elements. The ordinary path reads
            // through `Get(O, i)` and is gap-exact.
            if crate::runtime::object::array_head(h)!=0{return Ok(None);}
            if h.flags&crate::runtime::object::ARRAY_NAMED_PROPERTIES!=0&&self.heap.array_named(so).is_some(){return Ok(None);}
            if !self.heap.get_shape(h.shape_id).is_some_and(|s|s.name=="Array"&&s.field_names.is_empty()){return Ok(None);}
            if self.heap.array_length(so) as u64!=len{return Ok(None);}
            h.fields.len()
        };
        let take=((dense as u64).min(len)) as usize;
        let holes={
            let h=heap_get(&self.heap,so)?;
            h.fields[..take].iter().any(|v|matches!(v,Value::TdzSentinel))
        };
        if (holes||(dense as u64)<len)&&!self.concat_proto_index_free(so,len)?{return Ok(None);}
        let mut copied=Vec::new();
        copied.try_reserve_exact(take).map_err(|_|"RangeError: concat allocation failed".to_string())?;
        {
            let h=heap_get(&self.heap,so)?;
            copied.extend_from_slice(&h.fields[..take]);
        }
        let h=heap_get_mut(&mut self.heap,dst)?;
        h.fields.try_reserve((total as usize).saturating_sub(h.fields.len()))
            .map_err(|_|"RangeError: concat allocation failed".to_string())?;
        h.fields.resize(out_pos as usize,Value::TdzSentinel);
        h.fields.extend(copied);
        h.fields.resize(total as usize,Value::TdzSentinel);
        Ok(Some(total))
    }

    /// `true` when no object on `src`'s prototype chain answers an index below
    /// `len`: no dense element, no named/attribute row, no accessor. `concat`
    /// only walks the chain for a HOLE, where `HasProperty(O,k)` decides
    /// between "skip" and `Get`, so a clean chain keeps every hole a hole.
    /// Any shape this scan does not recognise answers `false`, and the exact
    /// per-element loop then runs.
    fn concat_proto_index_free(&self,src:ObjectRef,len:u64)->Result<bool,String>{
        let mut cur=crate::runtime::object::proto_of(heap_get(&self.heap,src)?);
        for _ in 0..256{
            let Some(r)=cur else{return Ok(true);};
            if self.vm_is_proxy(&Value::Object(r)){return Ok(false);}
            let h=heap_get(&self.heap,r)?;
            let Some(sh)=self.heap.get_shape(h.shape_id) else{return Ok(false);};
            if !matches!(sh.name.as_str(),"Object"|"ObjectPrototype"|"Array"|"ArrayPrototype"){return Ok(false);}
            if obj_flags(&self.heap,r)?&FLAG_ARRAY!=0&&!h.fields.is_empty(){return Ok(false);}
            if crate::runtime::object::has_indexed_descriptors(h){return Ok(false);}
            if sh.field_names.iter().any(|k|crate::runtime::property_key::sparse_sequence_index(k,len).is_some()){return Ok(false);}
            if let Some(rows)=self.heap.array_named(r){
                if rows.iter().any(|(k,_)|crate::runtime::property_key::sparse_sequence_index(k,len).is_some()){return Ok(false);}
            }
            cur=crate::runtime::object::proto_of(h);
        }
        Ok(false)
    }

    // Reference sparse_data_indices algorithm, conservatively restricted
    // to ordinary shape chains with no indexed getters. The fresh result
    // cannot alias any input, and no user callback can occur on this path.
    fn concat_sparse_indices(&self,source:&Value,len:u64)->Result<Option<Vec<u64>>,String>{
        let Value::Object(o)=source else{return Ok(None);};
        let mut cur=Some(*o);
        let mut keys=Vec::new();
        for _ in 0..256{
            let Some(r)=cur else{keys.sort_unstable();keys.dedup();return Ok(Some(keys));};
            if self.vm_is_proxy(&Value::Object(r)){return Ok(None);}
            let h=heap_get(&self.heap,r)?;
            let sh=self.heap.get_shape(h.shape_id).ok_or("missing sparse source shape")?;
            if !matches!(sh.name.as_str(),"Object"|"ObjectPrototype"|"Array"|"ArrayPrototype"){
                return Ok(None);
            }
            let array=obj_flags(&self.heap,r)? & FLAG_ARRAY!=0;
            if array{
                // Large dense arrays stay on the ordinary bounded path. A
                // front-gap store enumerates its dead prefix as indices too, so
                // it takes that path as well (`Get(O, i)` is gap-exact).
                if h.fields.len()>16384||crate::runtime::object::has_indexed_descriptors(h)
                    ||crate::runtime::object::array_head(h)!=0{return Ok(None);}
                for (i,v) in h.fields.iter().enumerate(){
                    if (i as u64)<len&&!matches!(v,Value::TdzSentinel){keys.push(i as u64);}
                }
            }
            for k in &sh.field_names{
                if let Some(k)=k.strip_prefix("«get»").or_else(||k.strip_prefix("«set»")){
                    if crate::runtime::property_key::sparse_sequence_index(k,len).is_some(){return Ok(None);}
                }
                if let Some(i)=crate::runtime::property_key::sparse_sequence_index(k,len){keys.push(i);}
            }
            if let Some(entries)=self.heap.array_named(r){
                for (k,d) in entries{
                    if let Some(i)=crate::runtime::property_key::sparse_sequence_index(k,len){
                        if d.accessor(){return Ok(None);}
                        keys.push(i);
                    }
                }
            }
            if keys.len()>(1<<22){return Ok(None);}
            cur=crate::vm::helpers::proto_of(h);
        }
        Ok(None)
    }

    fn array_callback_create_data(&mut self,out:&Value,fresh:bool,index:u64,value:Value)->Result<(),String>{
        if index>(1<<22){return Err("RangeError: array operation exceeds allocation limit".into());}
        self.array_create_data_unbounded(out,fresh,index,value)
    }

    fn array_create_data_unbounded(&mut self,out:&Value,fresh:bool,index:u64,value:Value)->Result<(),String>{
        let Value::Object(o)=out else{return Err("TypeError: unsupported species object representation".into());};
        // A default result cannot be exposed by a species constructor.
        // CreateDataProperty ignores inherited setters. Preserve a dense
        // prefix for small gaps without allocating an enormous sparse tail.
        if fresh && index < MAX_ARRAY_LENGTH as u64 {
            let i=index as usize;
            let h=heap_get(&self.heap,*o)?;
            let dense=h.fields.len();
            // `Heap::array_length` is exactly `array_length_override(..)
            // .unwrap_or(fields.len())`, and the override bit and the sidecar
            // map are written together, so a clear bit proves the dense prefix
            // and skips a whole object resolution on EVERY created element.
            let overridden=h.flags&crate::runtime::object::ARRAY_LENGTH_OVERRIDE!=0;
            let logical=if overridden{self.heap.array_length(*o)}else{dense};
            if self.heap.get_shape(h.shape_id).is_some_and(|s|s.name=="Array"&&s.field_names.is_empty())
                && !crate::runtime::object::has_indexed_descriptors(h)
                // `Heap::array_named` tests exactly this bit before touching
                // its map, so the flag short-circuits the resolution.
                && !(h.flags&crate::runtime::object::ARRAY_NAMED_PROPERTIES!=0
                    && self.heap.array_named(*o).is_some())
                && i.saturating_sub(dense)<=16384 && i < (1<<22) {
                // With the override bit clear the logical length IS the dense
                // prefix, so the canonical `set_array_logical_length(logical
                // .max(i+1))` call would only clear an already-clear bit and
                // drop a sidecar entry that cannot exist (`set_array_logical_
                // length` / `clear_array_logical_length` are the only writers
                // and always write bit and map together — the invariant the
                // relocation path at `runtime/value.rs:1749` also relies on).
                // Every reader (`array_length_override`, `array_length`) tests
                // the bit first, so skipping the call is observably identical
                // and saves the two further resolutions it performs per
                // created element.
                let mut logical_after=None;
                {
                    let h=heap_get_mut(&mut self.heap,*o)?;
                    if i>=dense{
                        h.fields.try_reserve(i+1-dense).map_err(|_|"RangeError: array allocation failed".to_string())?;
                        h.fields.resize(i+1,Value::TdzSentinel);
                    }
                    h.fields[i]=value;
                    if overridden{logical_after=Some(logical.max(i+1));}
                }
                if let Some(len)=logical_after{
                    self.heap.set_array_logical_length(*o,len);
                }
                return Ok(());
            }
        }
        let d=crate::runtime::object::PropertyDesc{value:Some(value),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()};
        match self.vm_apply_normalized_descriptor(*o,&index.to_string(),&d)?{
            Some(true)=>Ok(()),
            Some(false)=>Err("TypeError: cannot create array result property".into()),
            None=>Err("TypeError: species result needs exotic DefineOwnProperty dispatch".into()),
        }
    }

    // ------------------------------------------------------------------
    // ES §7.3.2 IsArray, §10.5.8 [[Get]]/[[HasProperty]] for the array
    // continuations, and §9.4.2.3 ArraySpeciesCreate support.
    //
    // Every one of these is Proxy-aware in *observable order*: a trap that
    // must run is handed back as `ArrayPropGet::Call`/`ArrayPropHas::Call` so
    // the caller can park its own continuation and reach the guest call on the
    // ordinary VM frame stack. Nothing here fabricates `undefined` for a Proxy
    // it cannot read: the unreadable cases (a revoked Proxy, a Proxy handler,
    // an accessor for the trap name) are catchable TypeErrors.
    // ------------------------------------------------------------------

    /// ES IsArray with Proxy unwrapping. A revoked Proxy throws the catchable
    /// TypeError node raises; a nested Proxy chain is walked within the
    /// engine's bounded hop budget. Anything that is not an Object is `false`.
    pub(crate) fn array_is_array(&self,v:&Value)->Result<bool,String>{
        let mut current=v.clone();
        for _ in 0..256{
            let o=match &current{Value::Object(o)=>*o,_=>return Ok(false)};
            if !self.vm_is_proxy(&Value::Object(o)){
                return Ok(crate::vm::helpers::is_array(&self.heap,o));
            }
            let h=heap_get(&self.heap,o)?;
            if !self.reflect_object(h.fields.get(1).unwrap_or(&Value::Null)){
                return Err("TypeError: Cannot perform 'IsArray' on a proxy that has been revoked".into());
            }
            current=h.fields.first().cloned().unwrap_or(Value::Null);
        }
        Err("RangeError: proxy chain too deep for Array species".into())
    }

    /// `GetMethod(handler, name)` for a Proxy trap, without running guest code.
    /// `Ok(None)` means the trap is absent, so the internal method forwards to
    /// the target; `Err` is a catchable TypeError for the cases a
    /// non-suspending read cannot honour (a Proxy handler, an accessor for the
    /// trap name, a non-callable trap).
    fn array_proxy_trap(&mut self,handler:&Value,name:&str)->Result<Option<Value>,String>{
        use crate::vm::ops_classes::PropOutcome;
        if self.vm_is_proxy(handler){
            return Err(format!("TypeError: Array method proxy handler {name} requires canonical dispatch"));
        }
        match self.vm_get_prop_or_accessor(handler.clone(),Value::String(name.into()))?{
            PropOutcome::Value(v)=>{
                if matches!(v,Value::Undefined|Value::Null){return Ok(None);}
                if !self.reflect_callable(&v){
                    return Err(format!("TypeError: proxy handler {name} is not a function"));
                }
                Ok(Some(v))
            }
            PropOutcome::Getter(..)=>
                Err(format!("TypeError: Array method proxy handler {name} accessor requires canonical dispatch")),
        }
    }

    /// The property key a Proxy trap must observe.
    ///
    /// ES property keys are strings or symbols, so an internal `Value::Int`
    /// index has to be spelled in decimal — the same normalization
    /// `proxy_property_start` applies to `GetProp` — and the VM's
    /// `@@symbol:<id>` storage encoding has to be decoded back into a real
    /// Symbol. Passing the internal representation through would make a trap
    /// see `1` where node sees `"1"`, which changes any strict comparison the
    /// guest performs on the key (`get(t,k){return k==="1"?42:…}`).
    fn proxy_trap_key(key:&Value)->Value{
        match key{
            Value::Int(i)=>Value::String(i.to_string().into()),
            Value::String(text) if text.starts_with("@@symbol:")=>text
                .strip_prefix("@@symbol:")
                .and_then(|n|n.parse().ok())
                .map(Value::Symbol)
                .unwrap_or_else(||key.clone()),
            other=>other.clone(),
        }
    }

    /// Proxy `[[Get]]`: forward to the target while the handler carries no
    /// `get` trap (ES [[Get]] step: GetMethod(handler,"get") is undefined),
    /// keeping the original Receiver down the whole chain.
    fn array_proxy_get(&mut self,first:ObjectRef,key:&Value,recv:Value)->Result<ArrayPropGet,String>{
        use crate::vm::ops_classes::PropOutcome;
        let mut proxy=first;
        for _ in 0..256{
            let (target,handler)={
                let h=heap_get(&self.heap,proxy)?;
                (h.fields.first().cloned().unwrap_or(Value::Undefined),
                 h.fields.get(1).cloned().unwrap_or(Value::Undefined))
            };
            if !self.reflect_object(&handler){
                return Err("TypeError: Cannot perform 'get' on a proxy that has been revoked".into());
            }
            if let Some(trap)=self.array_proxy_trap(&handler,"get")?{
                return Ok(ArrayPropGet::Call(trap,handler,vec![target,Self::proxy_trap_key(key),recv]));
            }
            match self.vm_get_until_proxy(target,key,recv.clone())?{
                Ok(PropOutcome::Value(v))=>return Ok(ArrayPropGet::Value(v)),
                Ok(PropOutcome::Getter(f,this))=>return Ok(ArrayPropGet::Call(f,this,vec![])),
                Err(next)=>proxy=next,
            }
        }
        Err("RangeError: proxy chain too deep for Array method".into())
    }

    /// Observably-resumable `[[Get]]` for the array continuations: an ordinary
    /// read, an accessor call, or a Proxy `get` trap, in ES order.
    pub(crate) fn array_prop_get(&mut self,obj:&Value,key:Value)->Result<ArrayPropGet,String>{
        use crate::vm::ops_classes::PropOutcome;
        match self.vm_get_until_proxy(obj.clone(),&key,obj.clone())?{
            Ok(PropOutcome::Value(v))=>Ok(ArrayPropGet::Value(v)),
            Ok(PropOutcome::Getter(f,this))=>Ok(ArrayPropGet::Call(f,this,vec![])),
            Err(proxy)=>self.array_proxy_get(proxy,&key,obj.clone()),
        }
    }

    /// Proxy `[[HasProperty]]`, forwarding to the target when the handler
    /// carries no `has` trap.
    fn array_proxy_has(&mut self,first:ObjectRef,key:&Value)->Result<ArrayPropHas,String>{
        let mut proxy=first;
        for _ in 0..256{
            let (target,handler)={
                let h=heap_get(&self.heap,proxy)?;
                (h.fields.first().cloned().unwrap_or(Value::Undefined),
                 h.fields.get(1).cloned().unwrap_or(Value::Undefined))
            };
            if !self.reflect_object(&handler){
                return Err("TypeError: Cannot perform 'has' on a proxy that has been revoked".into());
            }
            if let Some(trap)=self.array_proxy_trap(&handler,"has")?{
                return Ok(ArrayPropHas::Call(trap,handler,vec![target,Self::proxy_trap_key(key)]));
            }
            match self.vm_has_prop_until_proxy(target,key)?{
                Ok(present)=>return Ok(ArrayPropHas::Present(present)),
                Err(next)=>proxy=next,
            }
        }
        Err("RangeError: proxy chain too deep for Array method".into())
    }

    /// HasProperty for the array continuations (holes and the Proxy `has`
    /// trap). A false answer is a hole: `map`/`filter`/`slice`/`concat` skip
    /// the indexed Get exactly as the reference algorithm does.
    pub(crate) fn array_has_prop(&mut self,obj:&Value,key:Value)->Result<ArrayPropHas,String>{
        match self.vm_has_prop_until_proxy(obj.clone(),&key)?{
            Ok(present)=>Ok(ArrayPropHas::Present(present)),
            Err(proxy)=>self.array_proxy_has(proxy,&key),
        }
    }

    /// `true` for the intrinsic `%Ctor%[@@species]` accessor. Per spec it
    /// answers its receiver (`this`) and has no side effects, so a caller may
    /// use the receiver instead of invoking it.
    fn array_intrinsic_species(f:&Value)->bool{
        matches!(f,Value::BuiltinMethod{method,..} if method.ends_with("get [Symbol.species]"))
    }

    /// `true` when the `@@species` value `resolved` must be replaced by the
    /// constructor `ctor` itself.
    ///
    /// ES `SpeciesConstructor` reads `Get(C, @@species)`, and the *intrinsic*
    /// `%Ctor%[@@species]` accessor answers its receiver. This VM's
    /// constructor-property lookup serves an inherited native sidecar entry as
    /// a plain value owned by the prototype constructor, so `class A extends
    /// Array {}` currently reads `A[@@species] === Array` (node: `A`). When
    /// `ctor` owns no `@@species` of its own and the lookup produced a *native*
    /// constructor value, that value is the prototype owner the accessor sits
    /// on, not its receiver — so the reference answer is `ctor`. A constructor
    /// that owns `@@species` (data property, or a guest accessor which arrives
    /// as a call) is left untouched, and a Proxy `ctor` is never inspected
    /// (its own `[[GetOwnProperty]]` trap would become observable).
    fn array_species_is_receiver(&mut self,ctor:&Value,resolved:&Value)->Result<bool,String>{
        if !matches!(resolved,Value::BuiltinMethod{..}){return Ok(false);}
        if self.vm_is_proxy(ctor){return Ok(false);}
        let Some(species)=crate::runtime::symbol::well_known_symbol("species") else{return Ok(false);};
        let own=match self.vm_object_get_own_property_descriptor(
            ctor.clone(),Value::Symbol(species)){
            Ok(v)=>v,
            // An unreadable own-property answer never licenses a substitution.
            Err(_)=>return Ok(false),
        };
        Ok(matches!(own,Value::Undefined))
    }

    /// ES `Array.prototype.join` re-enters itself through
    /// `ToString(element)`: for an Array element that is `element.toString()`
    /// → `element.join()`, and for a built-in callee the VM runs that inline
    /// (`call_builtin`), i.e. on the **Rust** stack. A self-referential array
    /// (`var a=[1]; a[1]=a; a.join()`) therefore recursed until the process
    /// aborted with a stack overflow (SIGABRT, exit 134).
    ///
    /// The fix is the reference engine's **JoinStack**: the enclosing joins are
    /// exactly the `ArrayJoin` continuations parked on the VM frame stack while
    /// the nested join runs, so this returns how many are live and whether
    /// `receiver` is already one of them. Matching node (verified against
    /// v22.24.0): a cycle renders as the empty string (`[1, a].join(",")` is
    /// `"1,"`, `[a].join()` is `""`, `a=[],b=[];a[0]=b;b[0]=a` is `""`), and
    /// the identity test is on the *receiver*, not on "is an Array", because a
    /// self-referential array-like whose `toString` is `Array.prototype.toString`
    /// is guarded the same way (`"1,"`) while one that keeps
    /// `Object.prototype.toString` is not (`"1,[object Object]"`).
    fn array_join_stack(&self,receiver:&Value)->(usize,bool){
        let mut depth=0usize;
        let mut cyclic=false;
        for frame in &self.frames{
            for cb in &frame.pending_collection{
                if let crate::vm::ops_classes::CollectionCallback::ArrayJoin(state)=cb{
                    depth+=1;
                    if matches!((&state.receiver,receiver),(Value::Object(a),Value::Object(b)) if a==b){
                        cyclic=true;
                    }
                }
            }
        }
        (depth,cyclic)
    }

    /// ArraySpeciesCreate(O, len) is exactly %ArrayCreate(len) only when the
    /// receiver yields no constructor override: `IsArray(O)` false, or
    /// `Get(O,"constructor")` undefined, or `C[@@species]` undefined/null/
    /// %Array%. `Ok(false)` therefore means a *guest* constructor has to run,
    /// which a non-suspending copier cannot do — the caller decides whether to
    /// decline. `Err` is an unreadable case (a getter or a Proxy trap).
    fn array_species_is_default(&mut self,obj:&Value)->Result<bool,String>{
        use crate::vm::ops_classes::PropOutcome;
        if !self.array_is_array(obj)?{return Ok(true);}
        // A trap-free Proxy forwards `constructor` to its target; a handler
        // that owns a `get` trap declines instead of guessing.
        let ctor=self.vm_get_prop_proxy_aware(obj.clone(),Value::String("constructor".into()))?;
        if matches!(ctor,Value::Undefined){return Ok(true);}
        if !matches!(ctor,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
            || crate::vm::helpers::bigint_digits(&self.heap,&ctor).is_some(){
            // IsConstructor(C) is false: the algorithm throws TypeError, it
            // never silently produces a plain Array.
            return Err("TypeError: Array species is not a constructor".into());
        }
        let species_key=Value::Symbol(crate::runtime::symbol::well_known_symbol("species")
            .ok_or("missing @@species")?);
        if self.vm_is_proxy(&ctor){
            // Reading @@species through a Proxy needs its `get` trap.
            return Err("TypeError: Array species Proxy requires VM continuation".into());
        }
        let species=match self.vm_get_prop_or_accessor(ctor.clone(),species_key)?{
            PropOutcome::Value(v)=>v,
            // The intrinsic accessor answers its receiver, so an inherited
            // species is exactly `C` itself (a subclass constructor, which
            // needs a guest call); any other accessor is unreadable here.
            PropOutcome::Getter(f,_recv)=>{
                if Self::array_intrinsic_species(&f){
                    ctor.clone()
                }else{
                    return Err("TypeError: Array species accessor requires VM continuation".into());
                }
            }
        };
        // A native constructor value read off an inherited `@@species` is the
        // prototype owner, not its receiver: the species is `C` (see
        // `array_species_is_receiver`), i.e. a guest constructor this
        // non-suspending path must decline.
        if self.array_species_is_receiver(&ctor,&species)?{return Ok(false);}
        Ok(matches!(species,Value::Undefined|Value::Null)
            || matches!(&species,Value::BuiltinMethod{method,..} if method=="Array"))
    }

    /// The shared "Array" shape (created once, cached on the interpreter).
    pub fn array_shape(&mut self) -> u32 {
        if let Some(id) = self.array_shape_id {
            return id;
        }
        let id = self.heap.create_shape(
            "Array".into(),
            vec![],
            vec![],
            FLAG_ARRAY,
            crate::vm::helpers::object_elem_kind(),
        );
        self.array_shape_id = Some(id);
        id
    }

    /// Array-kind guard for every dense-array entry point (`push`, `pop`, the
    /// builtin gateway ahead of them). The cached dense-array shape id answers
    /// it with a register compare and no shape-table read; a descriptor this
    /// interpreter did not intern itself falls back to its own flags, so a
    /// receiver whose shape was reached some other way is still classified
    /// exactly as before. Shapes are immutable once created, so an id match
    /// cannot go stale.
    #[inline]
    pub(crate) fn is_array_shape(&self, shape_id: u32) -> bool {
        self.array_shape_id == Some(shape_id)
            || self.heap.get_shape(shape_id).is_some_and(|s| s.flags & FLAG_ARRAY != 0)
    }

    /// `new_array rd, rlen`: Array with `len` holes. RangeError if the length
    /// is negative or exceeds 2^32-1. Alloc: yes (safepoint).
    pub fn vm_new_array(&mut self, len: i64) -> Result<Value, String> {
        if len < 0 || len > MAX_ARRAY_LENGTH {
            return Err(format!("RangeError: invalid array length {len}"));
        }
        let shape = self.array_shape();
        let dense=if len>16384{0}else{len as usize};
        let obj = self.heap.try_allocate(shape,dense)?;
        self.heap.set_array_logical_length(obj,len as usize);
        // Set prototype to Array.prototype
        let home=self.vm_current_guest_realm();
        let proto=if home==0 {self.builtin_proto_for("Array")}
            else {self.vm_realm_prototype(home,"Array")?};
        crate::vm::helpers::set_proto_link(crate::vm::helpers::heap_get_mut(&mut self.heap, obj)?, Some(proto));
        Ok(Value::Object(obj))
    }

    /// `new_array_holes rd, rlen`: like `new_array`, but every slot is a
    /// HOLE (the internal hole marker — `Value::TdzSentinel`, which never
    /// appears in a legitimate array element because every lexical read is
    /// CheckTDZ-guarded before it can be stored). Reads of a hole yield
    /// `undefined`, `i in a` is false, for-in/Object.keys skip it.
    pub fn vm_new_array_holes(&mut self, len: i64) -> Result<Value, String> {
        if len < 0 || len > MAX_ARRAY_LENGTH {
            return Err(format!("RangeError: invalid array length {len}"));
        }
        let shape = self.array_shape();
        let dense=if len>16384{0}else{len as usize};
        let home=self.vm_current_guest_realm();
        let proto=if home==0 {self.builtin_proto_for("Array")}
            else {self.vm_realm_prototype(home,"Array")?};
        let obj = self.heap.try_allocate(shape,dense)?;
        self.heap.set_array_logical_length(obj,len as usize);
        {
            let h = heap_get_mut(&mut self.heap, obj)?;
            crate::vm::helpers::set_proto_link(h, Some(proto));
            for f in h.fields.iter_mut() {
                *f = Value::TdzSentinel;
            }
        }
        Ok(Value::Object(obj))
    }

    /// The engine's own result array for a `creates_array` mode, with the
    /// backing store pre-sized for the fill.
    ///
    /// `len` is what ES ArraySpeciesCreate(O, len) asks the constructor for;
    /// `map` is the only mode that asks for a non-zero one. The array is built
    /// with an EMPTY dense prefix and no logical-length override, which the
    /// spec-visible length of `new Array(len)` would otherwise install. That is
    /// observably identical because guest code cannot reach this array until
    /// the operation returns, and because the dense prefix grows into exactly
    /// the length CreateDataProperty would have produced at every step (a hole
    /// is an explicit `TdzSentinel` gap, not a shorter length). In exchange the
    /// per-element store carries no length bookkeeping at all: an override
    /// costs a sidecar insert (a SipHash probe plus a flag write) on EVERY
    /// created element.
    ///
    /// `map` restores its promised length once, at the end of the fill
    /// (`array_finish_fresh_result`); every other mode's result length IS its
    /// dense prefix.
    fn vm_new_array_result(&mut self,len:u64)->Result<Value,String>{
        // Same RangeError the `new Array(len)` spelling raised here before.
        if len>MAX_ARRAY_LENGTH as u64{
            return Err(format!("RangeError: invalid array length {len}"));
        }
        let out=self.vm_new_array_holes(0)?;
        // One capacity check for the whole fill instead of a growth step per
        // element. Above the bound the store grows geometrically: reserving a
        // huge length up front would commit memory for a sparse result that
        // never needs it.
        if len>0 && len<=(1<<20){
            if let Value::Object(o)=&out{
                heap_get_mut(&mut self.heap,*o)?
                    .fields
                    .try_reserve(len as usize)
                    .map_err(|_|"RangeError: array allocation failed".to_string())?;
            }
        }
        Ok(out)
    }

    /// Reconcile a fresh result's logical length once the fill is over.
    ///
    /// ES ArraySpeciesCreate(O, len) promised exactly `len`, and the dense
    /// prefix only reaches it when the source had no holes at the tail.
    /// `set_array_logical_length` drops the (now redundant) override when the
    /// dense prefix already says `len`, so a full dense fill ends on a plain
    /// packed array that every dense fast path in this file can still take.
    fn array_finish_fresh_result(&mut self,out:&Value,len:u64){
        let Value::Object(o)=out else{return;};
        self.heap.set_array_logical_length(*o,len as usize);
    }

    /// `get_elem rd, ra, ri`: element read. Arrays: in-range index → element;
    /// hole/OOB → undefined (prototype lookup happens in vm_get_prop for
    /// named keys). Non-array objects fall back to property semantics.
    // Only absent own dense elements need a prototype lookup.
    /// True when `key` does NOT name an own element slot: a canonical index
    /// beyond the dense store, or a stored hole. Called by the interpreter on
    /// every computed element access, so keep it a single flag-free probe.
    #[inline]
    pub(crate) fn vm_array_index_miss(&self,o:ObjectRef,key:&Value)->bool{
        let index=match key{
            Value::Int(i) if *i>=0=>Some(*i as usize),
            _=>crate::vm::helpers::prop_key(key).ok().and_then(|k|
                crate::runtime::property_key::canonical_index(&crate::vm::helpers::prop_key_name(&k))),
        };
        let Some(i)=index else{return false;};
        let h=self.heap.get(o);
        let i=i+crate::runtime::object::array_head(h);
        h.fields.get(i).is_none_or(|v|matches!(v,Value::TdzSentinel))
    }

    pub fn vm_get_elem(&mut self, arr: Value, idx: Value) -> Result<Value, String> {
        match (&arr, &idx) {
            (Value::Object(o), Value::Int(i)) => {
                let o = *o;
                let i = *i;
                // Per-shape element-kind facts, read once: FLAG_ARRAY lives on
                // the interned (immutable) shape, while the object's own flag
                // word carries the logical-length override and the indexed
                // descriptor sidecar. One heap resolution therefore answers
                // every guard this access needs — the previous three separate
                // lookups (shape flags, length override, object header) are gone.
                let h = heap_get(&self.heap, o)?;
                // ONE interned-shape lookup for the whole read: the same
                // borrow answers "ordinary Array?" (flags) and, on the
                // non-Array branch, "TypedArray view?" (name).
                let shape = self.heap.get_shape(h.shape_id);
                let shape_flags = shape.map(|s| s.flags).unwrap_or(0);
                if shape_flags & FLAG_ARRAY != 0 && i >= 0 {
                    let index = i as usize;
                    // A descriptor-carrying array needs the observable checks
                    // below; a sparse one must consult the length override.
                    // Reading both facts here ends the header borrow before any
                    // &mut self call (getter continuations run guest code).
                    let desc = crate::runtime::object::has_indexed_descriptors(h);
                    let slot = h.fields.get(index).cloned();
                    if h.flags & crate::runtime::object::ARRAY_LENGTH_OVERRIDE == 0 && !desc {
                        // PACKED: no logical length override and no indexed
                        // descriptors. One bounds check and one clone, with no
                        // branch beyond the hole test: a hole and an
                        // out-of-range index both read as undefined.
                        return Ok(match slot {
                            Some(Value::TdzSentinel) | None => Value::Undefined,
                            Some(f) => f,
                        });
                    }
                    if self.heap.array_length_override(o).is_some() {
                        return self.vm_get_prop(arr, idx);
                    }
                    if desc {
                        if let Some(pair) = self.heap.indexed_accessor(o, index) {
                            return if matches!(pair.get, Value::Undefined) { Ok(Value::Undefined) }
                                else { Err("TypeError: indexed getter requires callback dispatch".into()) };
                        }
                    }
                    return Ok(match slot {
                        Some(Value::TdzSentinel) | None => Value::Undefined,
                        Some(f) => f,
                    });
                }
                // Ordinary arrays have no TypedArray capability: the interned
                // shape is already in hand, so the name test reuses the ONE
                // shape lookup above instead of resolving it a second time on
                // every non-Array indexed read.
                let ta = i >= 0
                    && shape.is_some_and(|s| crate::vm::helpers::is_typed_array_name(&s.name));
                if ta {
                    // TypedArray receiver: a canonical view takes the Tier-0
                    // element reader (one header fetch, one shape fetch, one
                    // bounded buffer read — same bound check and same decode
                    // primitive as `ta_get_elem`); anything else declines and
                    // keeps the canonical reader byte for byte.
                    if ta_view_is_plain(h) {
                        return self.ta_fast_get(o, i as usize);
                    }
                    return self.ta_get_elem(o, i as usize);
                }
                self.vm_get_prop(arr, idx)
            }
            (Value::Object(_), _) => self.vm_get_prop(arr, idx),
            (Value::BuiltinMethod{..}|Value::Closure{..},_)=>self.vm_get_prop(arr,idx),
            (Value::Null | Value::Undefined, _) => Err(format!(
                "TypeError: get_elem of {arr:?}"
            )),
            _ => Err(format!("TypeError: get_elem of {arr:?}: not an object")),
        }
    }

    /// `set_elem ra, ri, rv`: element write; may grow (alloc). Negative or
    /// non-integer indices degrade to named-property writes.
    pub fn vm_set_elem(&mut self, arr: Value, idx: Value, val: Value) -> Result<(), String> {
        match (&arr, &idx) {
            (Value::Object(o), Value::Int(i)) => {
                let o = *o;
                let i = *i;
                // One heap resolution and ONE interned-shape lookup for the
                // whole dispatch: the shape flags answer "ordinary Array?"
                // and the shape name answers "TypedArray view?" from the same
                // borrow. `ta_make_view` allocates its shapes with flags 0
                // and `array_shape` with FLAG_ARRAY, so the two families are
                // disjoint — the previous code cloned the shape name into a
                // fresh String on EVERY element write just to test for the
                // TypedArray family, and then looked the shape up a second
                // time to answer it. That allocation now happens only on the
                // (uncommon) non-Array branch that actually needs the name.
                let h = heap_get(&self.heap, o)?;
                let shape = self.heap.get_shape(h.shape_id);
                let shape_flags = shape.map(|s| s.flags).unwrap_or(0);
                if i >= 0 {
                    if shape_flags & FLAG_ARRAY != 0 {
                        return vm_set_elem_index(self, o, i as i64, val).map(|_| ());
                    }
                    // Ordinary arrays have no TypedArray capability: the interned shape is
                    // already in hand (`h.shape_id`), so one borrowed name
                    // lookup answers the typed-array question without a String
                    // clone on every element write.
                    let ta = shape
                        .is_some_and(|s| crate::vm::helpers::is_typed_array_name(&s.name));
                    if ta {
                        // TypedArray indexed write (with per-type clamping).
                        // A canonical view takes the Tier-0 element writer,
                        // which follows the same ES IntegerIndexedElementSet
                        // order — observable ToNumber/ToBigInt conversion
                        // first, then the view re-resolved, then the write.
                        // Anything else declines to the canonical writer.
                        if ta_view_is_plain(h) {
                            return self.ta_fast_set(o, i as usize, val);
                        }
                        let sn = crate::vm::helpers::shape_name_of(&self.heap, o)
                            .unwrap_or_default();
                        return self.ta_set_elem(&sn, o, i as usize, val);
                    }
                }
                self.vm_set_prop(arr, idx, val).map(|_| ())
            }
            (Value::Object(_), _) => self.vm_set_prop(arr, idx, val).map(|_| ()),
            // A computed write to a native/bound/closure function is still
            // [[Set]], not an indexed-array store. Preserve canonical native
            // function descriptors (including Temporal and RegExp statics).
            (Value::BuiltinMethod{..}|Value::Closure{..},_)=>
                self.vm_set_prop(arr,idx,val).map(|_|()),
            (Value::Null | Value::Undefined, _) => Err(format!(
                "TypeError: set_elem of {arr:?}"
            )),
            // A PRIMITIVE receiver is not a failure. ES §10.1.9 +
            // §6.2.5.6 (`PutValue`): the write is `[[Set]]` on the transient
            // wrapper, whose own properties (`length`, in-range indices) are
            // non-writable and which cannot be extended — a silent no-op in
            // sloppy code and a `TypeError` in strict code. That split (and
            // node's exact wording, including the read-only spelling for a
            // String's own `length`/indices) is owned by the shared `[[Set]]`
            // walker, so route through it instead of raising here: the old
            // raise made `var s = "abc"; s[0] = "z"` throw in SLOPPY code,
            // where node performs the no-op, and gave strict code a
            // non-node message.
            //
            // Every arm above already claimed heap objects, functions and the
            // null/undefined bases, so only primitive values arrive here. The
            // walker cannot produce a setter for one (every `Setter` exit of
            // `vm_set_prop_walk` requires a heap receiver), so that arm is
            // unreachable; it declines rather than silently dropping a call.
            _ => {
                use crate::vm::ops_classes::SetOutcome;
                match self.vm_set_prop_or_accessor(arr.clone(), idx, val)? {
                    SetOutcome::Done(_) => Ok(()),
                    SetOutcome::Setter(..) =>
                        Err("VM continuation required for primitive element setter".into()),
                }
            }
        }
    }

    /// `array_length rd, ra`: the length (fields.len(), zero-extended).
    pub fn vm_array_length(&mut self, arr: Value) -> Result<Value, String> {
        match &arr {
            Value::Object(o) => {
                let o = *o;
                // ONE object resolution. `Heap::array_length` resolves the
                // object twice — once for the ARRAY_LENGTH_OVERRIDE bit and
                // once for the dense prefix length — and `Heap::object_at` is
                // a two-level indirection (slot enum → handle → native slot).
                // The bit is the authoritative "logical length differs from
                // the dense prefix" signal (`set_array_logical_length` /
                // `clear_array_logical_length` maintain bit and sidecar
                // together), so a clear bit proves the dense length with the
                // header already in hand. A set bit still defers to the
                // canonical reader, which also covers a stale bit.
                let h = heap_get(&self.heap, o)?;
                let len = if h.flags & crate::runtime::object::ARRAY_LENGTH_OVERRIDE == 0 {
                    h.fields.len()
                } else {
                    self.heap.array_length(o)
                };
                Ok(crate::vm::helpers::int_or_float(len as i64))
            }
            Value::String(s) => Ok(Value::Int(s.encode_utf16().count() as i32)),
            Value::Null | Value::Undefined => {
                Err(format!("TypeError: array_length of {arr:?}"))
            }
            _ => Err(format!("TypeError: array_length of {arr:?}: not an object")),
        }
    }

    /// `array_push rd, ra, rv`: append; rd = new length. Alloc: yes.
    pub fn vm_array_push(&mut self, arr: Value, val: Value) -> Result<Value, String> {
        match &arr {
            Value::Object(o) => {
                let o = *o;
                // Single-resolution fast path: a shape already proven to be
                // the cached array shape needs no shape-table read, so the
                // header taken for the guard is the header the store mutates —
                // one arena resolution per push instead of two.
                {
                    let h = heap_get_mut(&mut self.heap, o)?;
                    if self.array_shape_id == Some(h.shape_id)
                        && h.flags
                            & (crate::runtime::object::ARRAY_LENGTH_OVERRIDE
                                | crate::runtime::object::INDEXED_DESCRIPTORS)
                            == 0
                        && crate::runtime::object::is_extensible(h)
                    {
                        h.fields.push(val);
                        return Ok(Value::Int(h.fields.len() as i32));
                    }
                }
                // ONE object header serves the array-kind guard, the length
                // override probe, the indexed-descriptor test and the
                // extensibility test. The old shape resolved each of them with
                // its own arena lookup (three extra reads per push).
                let h = heap_get(&self.heap, o)?;
                if !self.is_array_shape(h.shape_id) {
                    return Err("TypeError: array_push of non-array object".into());
                }
                // The override bit is read off the header already in hand
                // instead of re-resolving the object through
                // `array_length_override` (a second `object_at` indirection
                // per push). A set bit only ever sends the push down the
                // canonical path below, which re-reads the real value.
                let has_override = h.flags & crate::runtime::object::ARRAY_LENGTH_OVERRIDE != 0;
                let desc = crate::runtime::object::has_indexed_descriptors(h);
                let extensible = crate::runtime::object::is_extensible(h);
                if !has_override && !desc && extensible {
                    let h = heap_get_mut(&mut self.heap, o)?;
                    h.fields.push(val);
                    return Ok(Value::Int(h.fields.len() as i32));
                }
                // Front-gap append: the logical end is the physical end, so a
                // push is one slot on the backing store plus the length
                // bookkeeping — no materialization.
                let head = crate::runtime::object::array_head(heap_get(&self.heap, o)?);
                if head > 0 && !desc && extensible {
                    let len = heap_get(&self.heap, o)?.fields.len() - head;
                    if len >= MAX_ARRAY_LENGTH as usize{return Err("RangeError: invalid array length".into());}
                    let new_len = len + 1;
                    {
                        let h = heap_get_mut(&mut self.heap, o)?;
                        h.fields.try_reserve(1).map_err(|_|"RangeError: array allocation failed".to_string())?;
                        h.fields.push(val);
                    }
                    self.heap.set_array_logical_length(o, new_len);
                    return Ok(crate::vm::helpers::int_or_float(new_len as i64));
                }
                if !self.array_length_writable(o) {return Err("TypeError: read-only array length".into());}
                let n=self.heap.array_length(o);
                if n>=MAX_ARRAY_LENGTH as usize{return Err("RangeError: invalid array length".into());}
                if !vm_set_elem_index(self,o,n as i64,val)?{return Err("TypeError: array push rejected".into());}
                return Ok(crate::vm::helpers::int_or_float(self.heap.array_length(o) as i64));
            }
            Value::Null | Value::Undefined => {
                Err(format!("TypeError: array_push of {arr:?}"))
            }
            _ => Err(format!("TypeError: array_push of {arr:?}: not an object")),
        }
    }

    /// `Array.prototype.push(...items)` — appends items to the array.
    /// Guard recipe: GuardArrayKind → GuardWritableLength → GrowIfNeeded → StoreElements → UpdateLength.

    // Generic four Array mutators. Only non-array receivers come here:
    // preserve all existing dense-array fast paths without modification.
    // Observable property reads/writes use the canonical VM descriptors;
    // guest getters and setters fail closed until resumable support lands.
    // Existing entry remains for internal callers. Observable generic
    // length-getter/ToPrimitive uses the resumable entry in ops_async.rs.
    pub(crate) fn vm_array_generic_mutation(
        &mut self,method:&str,receiver:Value,args:&[Value]
    )->Result<Value,String>{
        self.vm_array_generic_mutation_impl(method,receiver,args,None)
    }

    pub(crate) fn vm_array_generic_mutation_preconverted(
        &mut self,method:&str,receiver:Value,args:&[Value],length:Value
    )->Result<Value,String>{
        self.vm_array_generic_mutation_impl(method,receiver,args,Some(length))
    }

    fn vm_array_generic_mutation_impl(
        &mut self,method:&str,receiver:Value,args:&[Value],
        preconverted_length:Option<Value>
    )->Result<Value,String>{
        use crate::vm::ops_classes::{PropOutcome,SetOutcome};
        if matches!(receiver,Value::Null|Value::Undefined){
            return Err("TypeError: Cannot convert nullish Array receiver".into());
        }
        let obj=if matches!(receiver,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
            receiver
        }else{self.vm_wrap_primitive(receiver)?};
        if self.vm_is_proxy(&obj){
            // Unreachable through the builtin gateway, which redirects a
            // Proxy receiver to `start_array_mutation_lane`. Fail CLOSED and
            // catchably if a future caller reaches it directly.
            return Err("TypeError: Array mutation on a Proxy requires the resumable lane".into());
        }
        fn get(vm:&mut Interpreter,obj:&Value,key:Value)->Result<Value,String>{
            match vm.vm_get_prop_or_accessor(obj.clone(),key)?{
                PropOutcome::Value(v)=>Ok(v),
                PropOutcome::Getter(..)=>Err("VM continuation required for array mutation getter".into()),
            }
        }
        fn set(vm:&mut Interpreter,obj:&Value,key:Value,val:Value)->Result<(),String>{
            // Set(O,P,V,true) throws for a getter-only own/inherited
            // descriptor. The ordinary sloppy-mode VM adapter reports that
            // ignored [[Set]] as Done(true), so check the chain explicitly.
            if let Value::Object(o)=obj{
                let key_name=match &key{
                    Value::String(s)=>s.clone(),
                    Value::Int(n)=>n.to_string().into(),
                    _=>String::new().into(),
                };
                if !key_name.is_empty(){
                    let mut cur=Some(*o);
                    for _ in 0..256{
                        let Some(c)=cur else{break};
                        let h=heap_get(&vm.heap,c)?;
                        let shape=vm.heap.get_shape(h.shape_id).ok_or("missing mutation shape")?;
                        let get=shape.field_names.iter().any(|n|crate::vm::ops_classes::slot_matches(
                            n,crate::vm::ops_classes::GETTER_PREFIX,&key_name));
                        let setter=shape.field_names.iter().any(|n|crate::vm::ops_classes::slot_matches(
                            n,crate::vm::ops_classes::SETTER_PREFIX,&key_name));
                        if get&&!setter{return Err("TypeError: cannot write getter-only Array property".into());}
                        if setter||shape.field_names.iter().any(|n|n==&key_name){break;}
                        cur=crate::vm::helpers::proto_of(h);
                    }
                }
            }
            match vm.vm_set_prop_or_accessor(obj.clone(),key,val)?{
                SetOutcome::Done(true)=>Ok(()),
                SetOutcome::Done(false)=>Err("TypeError: array mutation write rejected".into()),
                SetOutcome::Setter(..)=>Err("VM continuation required for array mutation setter".into()),
            }
        }
        fn del(vm:&mut Interpreter,obj:&Value,key:Value)->Result<(),String>{
            if vm.vm_del_prop(obj.clone(),key)?{Ok(())}
            else{Err("TypeError: array mutation delete rejected".into())}
        }
        fn idx(i:u64)->Value{Value::String(i.to_string().into())}
        fn count(i:u64)->Value{Value::Number(i as f64)}
        // The VM callback path already did Get(O,"length") and
        // ToPrimitive(Number), with original object/args GC-rooted.
        // Do not rerun an observable getter or valueOf.
        let length=match preconverted_length{
            Some(v)=>v,
            None=>get(self,&obj,Value::String("length".into()))?,
        };
        if crate::vm::helpers::bigint_digits(&self.heap,&length).is_some(){
            return Err("TypeError: BigInt array length".into());
        }
        let raw=crate::runtime::coercion::primitive_to_number(&length)
            .ok_or("VM continuation required for array length coercion")??;
        const MAX:u64=9_007_199_254_740_991;
        let len=if raw.is_nan()||raw<=0.0{0}else{raw.trunc().min(MAX as f64) as u64};
        match method{
            "Array.push"=>{
                if args.len() as u64>MAX-len{return Err("TypeError: push exceeds MAX_SAFE_INTEGER".into());}
                for (j,v) in args.iter().enumerate(){set(self,&obj,idx(len+j as u64),v.clone())?;}
                let n=len+args.len() as u64;
                set(self,&obj,Value::String("length".into()),count(n))?;
                Ok(count(n))
            },
            "Array.pop"=>{
                if len==0{
                    set(self,&obj,Value::String("length".into()),count(0))?;
                    return Ok(Value::Undefined);
                }
                let v=get(self,&obj,idx(len-1))?;
                del(self,&obj,idx(len-1))?;
                set(self,&obj,Value::String("length".into()),count(len-1))?;
                Ok(v)
            },
            "Array.shift"=>{
                if len==0{
                    set(self,&obj,Value::String("length".into()),count(0))?;
                    return Ok(Value::Undefined);
                }
                if len>1_048_576{return Err("VM continuation required for large shift".into());}
                let result=get(self,&obj,idx(0))?;
                for k in 1..len{
                    let source=idx(k);
                    if self.vm_has_prop(obj.clone(),source.clone())?{
                        let v=get(self,&obj,source)?;
                        set(self,&obj,idx(k-1),v)?;
                    }else{del(self,&obj,idx(k-1))?;}
                }
                del(self,&obj,idx(len-1))?;
                set(self,&obj,Value::String("length".into()),count(len-1))?;
                Ok(result)
            },
            "Array.unshift"=>{
                if args.len() as u64>MAX-len{return Err("TypeError: unshift exceeds MAX_SAFE_INTEGER".into());}
                let add=args.len() as u64;
                if add>0{
                    if len>1_048_576{return Err("VM continuation required for large unshift".into());}
                    for k in (1..=len).rev(){
                        let source=idx(k-1);
                        let destination=idx(k+add-1);
                        if self.vm_has_prop(obj.clone(),source.clone())?{
                            let v=get(self,&obj,source)?;
                            set(self,&obj,destination,v)?;
                        }else{del(self,&obj,destination)?;}
                    }
                    for (j,v) in args.iter().enumerate(){set(self,&obj,idx(j as u64),v.clone())?;}
                }
                let n=len+add;
                set(self,&obj,Value::String("length".into()),count(n))?;
                Ok(count(n))
            },
            _=>Err("InternalError: unknown generic mutation".into()),
        }
    }

    pub fn vm_array_push_multi(&mut self, arr: Value, items: Vec<Value>) -> Result<Value, String> {
        match &arr {
            Value::Object(o) => {
                let o = *o;
                // Single-resolution dense append (see `vm_array_push`).
                {
                    let h = heap_get_mut(&mut self.heap, o)?;
                    if self.array_shape_id == Some(h.shape_id)
                        && h.flags
                            & (crate::runtime::object::ARRAY_LENGTH_OVERRIDE
                                | crate::runtime::object::INDEXED_DESCRIPTORS)
                            == 0
                        && crate::runtime::object::is_extensible(h)
                    {
                        let new_len = h
                            .fields
                            .len()
                            .checked_add(items.len())
                            .filter(|len| *len <= MAX_ARRAY_LENGTH as usize)
                            .ok_or("RangeError: invalid array length")?;
                        h.fields
                            .try_reserve(items.len())
                            .map_err(|_| "RangeError: array allocation failed".to_string())?;
                        if items.len() == 1 {
                            h.fields.push(items.into_iter().next().unwrap());
                        } else {
                            h.fields.extend(items);
                        }
                        return Ok(crate::vm::helpers::int_or_float(new_len as i64));
                    }
                }
                let h = heap_get(&self.heap, o)?;
                if !self.is_array_shape(h.shape_id) {
                    return Err("TypeError: Array.prototype.push on non-array".into());
                }
                let has_override = h.flags & crate::runtime::object::ARRAY_LENGTH_OVERRIDE != 0;
                let desc = crate::runtime::object::has_indexed_descriptors(h);
                let extensible = crate::runtime::object::is_extensible(h);
                if has_override || desc || !extensible {
                    // Front-gap append: the logical end is the physical end, so
                    // a push is one bulk store at the tail plus the length
                    // bookkeeping — no materialization.
                    let head = crate::runtime::object::array_head(heap_get(&self.heap, o)?);
                    if head > 0 && !desc && extensible {
                        let len = heap_get(&self.heap, o)?.fields.len() - head;
                        let new_len = len.checked_add(items.len())
                            .filter(|n|*n<=MAX_ARRAY_LENGTH as usize)
                            .ok_or("RangeError: invalid array length")?;
                        {
                            let h = heap_get_mut(&mut self.heap, o)?;
                            h.fields.try_reserve(items.len())
                                .map_err(|_|"RangeError: array allocation failed".to_string())?;
                            h.fields.extend(items);
                        }
                        self.heap.set_array_logical_length(o, new_len);
                        return Ok(crate::vm::helpers::int_or_float(new_len as i64));
                    }
                    if !self.array_length_writable(o) {return Err("TypeError: read-only array length".into());}
                    for item in items {
                        let n=self.heap.array_length(o);
                        if n>=MAX_ARRAY_LENGTH as usize{return Err("RangeError: invalid array length".into());}
                        if !vm_set_elem_index(self,o,n as i64,item)?{return Err("TypeError: array push rejected".into());}
                    }
                    return Ok(crate::vm::helpers::int_or_float(self.heap.array_length(o) as i64));
                }
                let h = heap_get_mut(&mut self.heap, o)?;
                let new_len=h.fields.len().checked_add(items.len())
                    .filter(|len|*len<=MAX_ARRAY_LENGTH as usize)
                    .ok_or("RangeError: invalid array length")?;
                h.fields.try_reserve(items.len())
                    .map_err(|_|"RangeError: array allocation failed".to_string())?;
                // `a.push(x)` — the single-argument case, i.e. every push a
                // guest writes — is one slot store, not a bulk `extend` over a
                // one-element iterator. `try_reserve` above already proved the
                // capacity, so `push` cannot allocate.
                if items.len()==1 {
                    h.fields.push(items.into_iter().next().unwrap());
                } else {
                    h.fields.extend(items);
                }
                Ok(crate::vm::helpers::int_or_float(new_len as i64))
            }
            Value::Null | Value::Undefined => Err(format!("TypeError: Array.prototype.push on {arr:?}")),
            _ => Err(format!("TypeError: Array.prototype.push on {arr:?}: not an object")),
        }
    }

    /// `Array.prototype.pop()` — removes and returns the last element.
    /// Guard recipe: GuardArrayKind → CheckLength → LoadElement → UpdateLength.
    pub fn vm_array_pop(&mut self, arr: Value) -> Result<Value, String> {
        match &arr {
            Value::Object(o) => {
                let o = *o;
                // Single-resolution fast path (see `vm_array_push`): the cached
                // array shape proves the array-kind guard, so the header taken
                // for it is the header the store shrinks.
                let hole = {
                    let h = heap_get_mut(&mut self.heap, o)?;
                    if self.array_shape_id == Some(h.shape_id)
                        && h.flags
                            & (crate::runtime::object::ARRAY_LENGTH_OVERRIDE
                                | crate::runtime::object::INDEXED_DESCRIPTORS)
                            == 0
                        && crate::runtime::object::is_extensible(h)
                    {
                        if h.fields.is_empty() {
                            return Ok(Value::Undefined);
                        }
                        let val = h.fields.pop().unwrap();
                        if matches!(val, Value::TdzSentinel) {
                            true
                        } else {
                            return Ok(val);
                        }
                    } else {
                        false
                    }
                };
                if hole {
                    // The dense store has already shrunk, which is exactly the
                    // own-miss `Get(O, len-1)` below needs; answer it the same
                    // way the dense arm does.
                    let key = Value::String(
                        (heap_get(&self.heap, o)?.fields.len()).to_string().into());
                    let found = self.vm_get_until_proxy(
                        Value::Object(o), &key, Value::Object(o))?;
                    return Ok(match found {
                        Ok(crate::vm::ops_classes::PropOutcome::Value(v)) => v,
                        _ => Value::Undefined,
                    });
                }
            Value::Object(o) => {
                let o = *o;
                // One object header serves the array-kind guard, the length
                // override probe, the indexed-descriptor test and the
                // extensibility test (previously four arena lookups).
                let h = heap_get(&self.heap, o)?;
                if !self.is_array_shape(h.shape_id) {
                    return Err("TypeError: Array.prototype.pop on non-array".into());
                }
                let has_override = h.flags & crate::runtime::object::ARRAY_LENGTH_OVERRIDE != 0;
                let desc = crate::runtime::object::has_indexed_descriptors(h);
                let extensible = crate::runtime::object::is_extensible(h);
                if !has_override && !desc && extensible {
                    let h = heap_get_mut(&mut self.heap, o)?;
                    if h.fields.is_empty() {
                        return Ok(Value::Undefined);
                    }
                    let val = h.fields.pop().unwrap();
                    if matches!(val, Value::TdzSentinel) {
                        // A hole is not an own element: ES `Get(O, len-1)` walks
                        // the prototype chain, so an element the receiver only
                        // INHERITS answers the pop (`[1,2].length=3` with
                        // `Array.prototype[2]===9` pops `9`, not `undefined`).
                        // The dense store has already shrunk, which is exactly
                        // the own-miss the walk needs. An inherited accessor
                        // still cannot be run here (no resumable lane in this
                        // entry), so it keeps the previous `undefined` answer.
                        let key = Value::String(
                            (heap_get(&self.heap, o)?.fields.len()).to_string().into());
                        let found = self.vm_get_until_proxy(
                            Value::Object(o), &key, Value::Object(o))?;
                        return Ok(match found {
                            Ok(crate::vm::ops_classes::PropOutcome::Value(v)) => v,
                            _ => Value::Undefined,
                        });
                    }
                    return Ok(val);
                }
                // Front-gap pop: the last logical element is the last physical
                // one, so the store only shrinks.
                let head = crate::runtime::object::array_head(heap_get(&self.heap, o)?);
                if head > 0 && !desc && extensible {
                    let (live, val) = {
                        let h = heap_get(&self.heap, o)?;
                        let live = h.fields.len() - head;
                        if live == 0 {
                            (0, Value::Undefined)
                        } else {
                            (live, h.fields[head + live - 1].clone())
                        }
                    };
                    if live == 0 {
                        let h = heap_get_mut(&mut self.heap, o)?;
                        h.fields.clear();
                        crate::runtime::object::set_array_head(h, 0);
                        self.heap.set_array_logical_length(o, 0);
                        return Ok(Value::Undefined);
                    }
                    {
                        let h = heap_get_mut(&mut self.heap, o)?;
                        if live == 1 {
                            // Release the dead prefix too: an emptied array
                            // must not pin its whole backing store.
                            h.fields.clear();
                            crate::runtime::object::set_array_head(h, 0);
                        } else {
                            h.fields.truncate(head + live - 1);
                        }
                    }
                    self.heap.set_array_logical_length(o, live - 1);
                    return Ok(if matches!(val, Value::TdzSentinel) { Value::Undefined } else { val });
                }
                let override_len = if has_override { self.heap.array_length_override(o) } else { None };
                if let Some(n) = override_len {
                    if n==0 {return Ok(Value::Undefined);}
                    let key=Value::String((n-1).to_string().into());
                    let v=self.vm_get_prop(Value::Object(o),key.clone())?;
                    if !self.vm_del_prop(Value::Object(o),key)?{return Err("TypeError: array pop deletion rejected".into());}
                    if !self.array_length_writable(o){return Err("TypeError: read-only array length".into());}
                    let dense=heap_get(&self.heap,o)?.fields.len();
                    if n-1<dense{heap_get_mut(&mut self.heap,o)?.fields.truncate(n-1);}
                    self.heap.set_array_logical_length(o,n-1);
                    return Ok(v);
                }
                if crate::runtime::object::has_indexed_descriptors(heap_get(&self.heap,o)?) || !crate::runtime::object::is_extensible(heap_get(&self.heap,o)?) {
                    let n=heap_get(&self.heap,o)?.fields.len();
                    if n>0 {
                        if self.heap.indexed_accessor(o,n-1).is_some(){
                            return Err("TypeError: indexed pop getter continuation required".into());
                        }
                        let k=(o.0,(n-1).to_string());
                        if self.property_attrs.get(&k).is_some_and(|a|!a.2){return Err("TypeError: array pop deletion rejected".into());}
                        let v=heap_get(&self.heap,o)?.fields[n-1].clone();
                        self.property_attrs.remove(&k);
                        if !self.array_length_writable(o){
                            heap_get_mut(&mut self.heap,o)?.fields[n-1]=Value::TdzSentinel;
                            return Err("TypeError: read-only array length".into());
                        }
                        heap_get_mut(&mut self.heap,o)?.fields.pop();
                        return Ok(if matches!(v,Value::TdzSentinel){Value::Undefined}else{v});
                    }
                    if !self.array_length_writable(o){return Err("TypeError: read-only array length".into());}
                    return Ok(Value::Undefined);
                }
                let h = heap_get_mut(&mut self.heap, o)?;
                if h.fields.is_empty() {
                    return Ok(Value::Undefined);
                }
                let val = h.fields.pop().unwrap();
                Ok(if matches!(val, Value::TdzSentinel) { Value::Undefined } else { val })
            }
            Value::Null | Value::Undefined => Err(format!("TypeError: Array.prototype.pop on {arr:?}")),
            _ => Err(format!("TypeError: Array.prototype.pop on {arr:?}: not an object")),
        }
    }

    /// `Array.prototype.shift()` — removes and returns the first element.
    /// Guard recipe: GuardArrayKind → CheckLength → LoadElement → ShiftElements → UpdateLength.
    ///
    /// FRONT GAP. A plain dense array of at least `FRONT_GAP_MIN` elements
    /// takes the front-gap representation (see `runtime::object::array_head`)
    /// instead of the `Vec::remove(0)` memmove: the consumed element's slot
    /// stays behind as a hole and the gap advances. A drain of n elements by
    /// shift is then O(1) per element with one materialization per
    /// `ARRAY_HEAD_MAX` shifts, instead of n²/2 element moves. Every other
    /// reader either adds the gap (indexed access) or calls
    /// `array_head_flush`; the guard set below is *identical* to the memmove
    /// path's, so the representation is invisible to the guest.
    pub fn vm_array_shift(&mut self, arr: Value) -> Result<Value, String> {
        match &arr {
            Value::Object(o) => {
                let o = *o;
                // Single-resolution guard set: array kind, length override,
                // indexed descriptors, extensibility.
                let h = heap_get(&self.heap, o)?;
                if !self.is_array_shape(h.shape_id) {
                    return Err("TypeError: Array.prototype.shift on non-array".into());
                }
                let head = crate::runtime::object::array_head(h);
                let desc = crate::runtime::object::has_indexed_descriptors(h);
                let extensible = crate::runtime::object::is_extensible(h);
                if head > 0 {
                    // The front gap is only ever published by this file, so a
                    // non-zero head proves the override sidecar is ours. An
                    // array that grew indexed descriptors (freeze/seal) or lost
                    // extensibility since keeps the canonical failure: retire
                    // the gap first so no later reader sees a half-materialized
                    // store.
                    if desc || !extensible {
                        self.array_head_flush(o)?;
                        return Err("TypeError: descriptor-aware array mutation continuation required".into());
                    }
                    return self.shift_front_gap(o, head);
                }
                let override_len = self.heap.array_length_override(o);
                if override_len.is_some() || desc || !extensible {
                    return Err("TypeError: descriptor-aware array mutation continuation required".into());
                }
                // Dense and exact: long arrays take the gap, short ones keep
                // the memmove (the copy is cheaper than the representation).
                if h.fields.len() >= FRONT_GAP_MIN && self.dense_front_gap_ok(h) {
                    return self.shift_front_gap(o, 0);
                }
                let h = heap_get_mut(&mut self.heap, o)?;
                if h.fields.is_empty() {
                    return Ok(Value::Undefined);
                }
                let val = h.fields.remove(0);
                if matches!(val, Value::TdzSentinel) {
                    return Ok(Value::Undefined); // hole
                }
                Ok(val)
            }
            Value::Null | Value::Undefined => Err(format!("TypeError: Array.prototype.shift on {arr:?}")),
            _ => Err(format!("TypeError: Array.prototype.shift on {arr:?}: not an object")),
        }
    }

    /// Materialize a dense array's front gap (O(n), once).
    ///
    /// Every path that observes the backing store as a *slice* — key
    /// enumeration, descriptor operations, the copying built-ins, printing —
    /// calls this first, which restores the plain dense representation
    /// (`head == 0`, logical length == `fields.len()`) the rest of the engine
    /// assumes. Indexed access never calls it: that path adds the gap itself.
    pub(crate) fn array_head_flush(&mut self, o: ObjectRef) -> Result<(), String> {
        let head = crate::runtime::object::array_head(heap_get(&self.heap, o)?);
        if head == 0 {
            return Ok(());
        }
        let live = {
            let h = heap_get_mut(&mut self.heap, o)?;
            h.fields.drain(..head);
            crate::runtime::object::set_array_head(h, 0);
            h.fields.len()
        };
        // Catching the dense prefix up with its own length retires the
        // override (`set_array_logical_length` clears the bit), restoring the
        // fully dense representation.
        self.heap.set_array_logical_length(o, live);
        Ok(())
    }

    /// `true` when a dense array may *enter* the front-gap representation: a
    /// plain `Array` shape with no slot fields, no named-property sidecar, no
    /// indexed descriptors, no logical-length override and extensible. An
    /// array that already has a gap is never re-checked — only this file
    /// publishes one, and every mutation that could invalidate the shape calls
    /// `array_head_flush` first.
    fn dense_front_gap_ok(&self, h: &crate::runtime::value::HeapObject) -> bool {
        use crate::runtime::object as obj;
        h.flags & (obj::ARRAY_LENGTH_OVERRIDE | obj::ARRAY_NAMED_PROPERTIES) == 0
            && !obj::has_indexed_descriptors(h)
            && obj::is_extensible(h)
            && self.heap.get_shape(h.shape_id)
                .is_some_and(|s| s.name == "Array" && s.field_names.is_empty())
    }

    /// Remove element 0 of a dense array whose backing store already carries a
    /// `head`-sized dead prefix (or is about to: `head == 0`).
    ///
    /// Steady state is one hole store plus one head bump. When the seven-bit
    /// gap field is full, the consumed prefix is dropped with ONE memmove —
    /// the same copy the plain path performs on *every* shift, amortized now
    /// over `ARRAY_HEAD_MAX` of them.
    fn shift_front_gap(&mut self, o: ObjectRef, head: usize) -> Result<Value, String> {
        let (val, live) = {
            let h = heap_get(&self.heap, o)?;
            let live = h.fields.len() - head;
            if live == 0 {
                (Value::TdzSentinel, 0)
            } else {
                (h.fields[head].clone(), live)
            }
        };
        if live == 0 {
            // Every element is gone: release the dead prefix as well, so an
            // emptied array never pins its whole backing store.
            let h = heap_get_mut(&mut self.heap, o)?;
            h.fields.clear();
            crate::runtime::object::set_array_head(h, 0);
            self.heap.set_array_logical_length(o, 0);
            return Ok(Value::Undefined);
        }
        if live == 1 || head + 1 > crate::runtime::object::ARRAY_HEAD_MAX {
            let newlen = {
                let h = heap_get_mut(&mut self.heap, o)?;
                h.fields.drain(..head + 1);
                crate::runtime::object::set_array_head(h, 0);
                h.fields.len()
            };
            self.heap.set_array_logical_length(o, newlen);
            return Ok(if matches!(val, Value::TdzSentinel) { Value::Undefined } else { val });
        }
        {
            let h = heap_get_mut(&mut self.heap, o)?;
            // The slot is retired as a hole: a dead slot must never keep a
            // heap value (or a raw element) reachable.
            h.fields[head] = Value::TdzSentinel;
            crate::runtime::object::set_array_head(h, head + 1);
        }
        self.heap.set_array_logical_length(o, live - 1);
        Ok(if matches!(val, Value::TdzSentinel) { Value::Undefined } else { val })
    }

    /// `Array.prototype.unshift(...items)` — prepends items to the array.
    /// Guard recipe: GuardArrayKind → GrowIfNeeded → ShiftElements → StoreElements → UpdateLength.
    pub fn vm_array_unshift(&mut self, arr: Value, items: Vec<Value>) -> Result<Value, String> {
        match &arr {
            Value::Object(o) => {
                let o = *o;
                // Single-resolution guard set (see vm_array_shift).
                let h = heap_get(&self.heap, o)?;
                if !self.is_array_shape(h.shape_id) {
                    return Err("TypeError: Array.prototype.unshift on non-array".into());
                }
                let head = crate::runtime::object::array_head(h);
                let desc = crate::runtime::object::has_indexed_descriptors(h);
                let extensible = crate::runtime::object::is_extensible(h);
                let gap = head;
                if head > 0 {
                    if desc || !extensible {
                        self.array_head_flush(o)?;
                        return Err("TypeError: descriptor-aware array mutation continuation required".into());
                    }
                } else {
                    let override_len = self.heap.array_length_override(o);
                    if override_len.is_some() || desc || !extensible {
                        return Err("TypeError: descriptor-aware array mutation continuation required".into());
                    }
                    if h.fields.len() < FRONT_GAP_MIN || !self.dense_front_gap_ok(h) {
                        if !self.array_length_writable(o){return Err("TypeError: read-only array length".into());}
                        let h = heap_get_mut(&mut self.heap, o)?;
                        // Shift the tail once, preserving argument order.
                        h.fields.splice(0..0, items);
                        return Ok(Value::Int(h.fields.len() as i32));
                    }
                }
                if !self.array_length_writable(o){return Err("TypeError: read-only array length".into());}
                let k = items.len();
                let live = {
                    let h = heap_get(&self.heap, o)?;
                    h.fields.len() - gap
                };
                if k == 0 {
                    return Ok(crate::vm::helpers::int_or_float(live as i64));
                }
                if gap >= k {
                    // Prepend straight into the dead prefix: no element moves,
                    // the gap simply shrinks by `k`.
                    let new_head = gap - k;
                    {
                        let h = heap_get_mut(&mut self.heap, o)?;
                        for (j, v) in items.into_iter().enumerate() {
                            h.fields[new_head + j] = v;
                        }
                        crate::runtime::object::set_array_head(h, new_head);
                    }
                    self.heap.set_array_logical_length(o, live + k);
                    return Ok(crate::vm::helpers::int_or_float((live + k) as i64));
                }
                // Not enough gap: rebuild the store once with a fresh
                // `ARRAY_HEAD_MAX`-sized prefix so the next 127 shifts (or
                // prepends) stay O(1). Same element order, same one copy the
                // canonical `splice` performs.
                let slack = crate::runtime::object::ARRAY_HEAD_MAX;
                let mut rebuilt = Vec::new();
                rebuilt.try_reserve(slack.saturating_add(live).saturating_add(k))
                    .map_err(|_|"RangeError: unshift allocation failed".to_string())?;
                rebuilt.resize(slack, Value::TdzSentinel);
                rebuilt.extend(items);
                {
                    let h = heap_get(&self.heap, o)?;
                    rebuilt.extend_from_slice(&h.fields[gap..]);
                }
                {
                    let h = heap_get_mut(&mut self.heap, o)?;
                    h.fields = rebuilt;
                    crate::runtime::object::set_array_head(h, slack);
                }
                self.heap.set_array_logical_length(o, live + k);
                Ok(crate::vm::helpers::int_or_float((live + k) as i64))
            }
            Value::Null | Value::Undefined => Err(format!("TypeError: Array.prototype.unshift on {arr:?}")),
            _ => Err(format!("TypeError: Array.prototype.unshift on {arr:?}: not an object")),
        }
    }

    /// `true` when no level above `o` can own a canonical array index, so a
    /// hole in `o`'s dense store is a hole for `Get`/`HasProperty` as well.
    ///
    /// ES `splice` asks `HasProperty(from)` before it moves an element and
    /// before it fills the removed array. With no inherited index both answers
    /// are false for a hole, which is exactly what the dense store already
    /// says: the hole moves as a hole, i.e. the `Delete` the spec performs,
    /// and the removed array keeps the hole. Anything this walk cannot prove —
    /// a proxy that answers `ownKeys` with guest code, an exotic store, a
    /// canonical-index field or named entry, an array level with a live
    /// element — is a refusal, and the caller keeps the generic continuation,
    /// which is the correctness floor.
    fn splice_chain_index_free(&self, o: ObjectRef) -> Result<bool, String> {
        let mut cur = crate::vm::helpers::proto_of(heap_get(&self.heap, o)?);
        let mut hops = 0;
        while let Some(p) = cur {
            hops += 1;
            if hops > 256 { return Ok(false); }
            if self.vm_is_proxy(&Value::Object(p)) || self.string_exotic_primitive(p).is_some() {
                return Ok(false);
            }
            if self.heap.indexed_accessors(p).is_some() { return Ok(false); }
            let h = heap_get(&self.heap, p)?;
            let sh = self.heap.get_shape(h.shape_id).ok_or("Array.splice prototype shape")?;
            if crate::vm::helpers::is_typed_array_name(&sh.name) { return Ok(false); }
            if sh.field_names.iter().any(|k|crate::runtime::property_key::canonical_index(
                k.trim_start_matches("«get»").trim_start_matches("«set»")).is_some()) { return Ok(false); }
            if self.heap.array_named(p).is_some_and(|entries| entries
                .iter().any(|(k,_)| crate::runtime::property_key::canonical_index(k).is_some())) {
                return Ok(false);
            }
            // An array level owns its indices through its live slots, not
            // through a name: one value anywhere there answers `HasProperty`
            // for the hole this walk exists for.
            if crate::vm::helpers::is_array(&self.heap, p)
                && crate::runtime::object::array_live_fields(h)
                    .iter().any(|v| !matches!(v, Value::TdzSentinel)) {
                return Ok(false);
            }
            cur = crate::vm::helpers::proto_of(h);
        }
        Ok(true)
    }

    /// Proof that a dense `splice` removal is ONE memmove.
    ///
    /// The generic algorithm reads and writes every index in `[start, len)`, so
    /// the memmove is only equivalent when nothing it could observe differs
    /// from the backing store:
    ///
    ///  * `dense_front_gap_ok` — a plain `Array` shape with no slot fields, no
    ///    named sidecar, no indexed descriptors, no logical-length override and
    ///    an extensible receiver, so no `Set`/`Delete` can be refused;
    ///  * no attribute row for the receiver — a row is what records a
    ///    non-writable index, a non-writable `length` or an accessor slot, and
    ///    each of those changes the answer;
    ///  * NO INHERITED INDEX — a hole is the only way an element read can reach
    ///    the prototype chain, and `splice` copies whatever it finds there into
    ///    both the receiver and the removed array. A hole-free store therefore
    ///    needs no chain walk at all; a store WITH holes needs the chain to own
    ///    no canonical index (`splice_chain_index_free`), and then the memmove
    ///    still performs exactly the spec's walk: a hole moves as a hole, which
    ///    is the `Delete` a `HasProperty` that answered false performs, and the
    ///    removed array keeps it as a hole;
    ///  * the DEFAULT species — the removed array is created here, so a custom
    ///    `constructor`/`@@species` must get its own object back. These are the
    ///    same two reads the generic path performs, in the same order, so the
    ///    observable read count does not change.
    fn splice_dense_ok(&mut self, o: ObjectRef, arr: &Value) -> Result<bool, String> {
        use crate::vm::ops_classes::PropOutcome;
        {
            let h=heap_get(&self.heap,o)?;
            if !self.dense_front_gap_ok(h) { return Ok(false); }
            // A hole is observable only through `Get`/`HasProperty`, and those
            // reach the prototype — so the chain walk is required exactly when
            // the store has one. A hole-free store (the common case) skips it
            // and pays nothing for the rule.
            if h.fields.iter().any(|v|matches!(v,Value::TdzSentinel))
                && !self.splice_chain_index_free(o)? { return Ok(false); }
        }
        if self.property_attrs.has_rows_for(o.0) { return Ok(false); }
        let ctor=match self.vm_get_prop_or_accessor(arr.clone(),Value::String("constructor".into()))?{
            PropOutcome::Value(v)=>v,_=>return Ok(false),
        };
        if !matches!(ctor,Value::Undefined){
            if !matches!(&ctor,Value::BuiltinMethod{method,..} if method=="Array"){return Ok(false);}
            let species=Value::Symbol(crate::runtime::symbol::well_known_symbol("species")
                .ok_or("Array.splice missing @@species")?);
            match self.vm_get_prop_or_accessor(ctor,species)?{
                PropOutcome::Value(Value::Undefined|Value::Null)=>{},
                PropOutcome::Value(Value::BuiltinMethod{method,..}) if method=="Array"=>{},
                // The intrinsic `%Array%[@@species]` accessor answers its
                // receiver, so calling it yields `Array` itself: the default
                // species, i.e. a plain array — exactly what this path builds.
                PropOutcome::Getter(g,_) if Self::array_intrinsic_species(&g)=>{},
                _=>return Ok(false),
            }
        }
        Ok(true)
    }

    /// Guarded ordinary-array splice fast path. All effectful/exotic
    /// cases must use a future descriptor-aware guest continuation.
    pub(crate) fn vm_array_splice_dense(&mut self,arr:Value,args:Vec<Value>)->Result<Value,String>{
        use crate::vm::ops_classes::PropOutcome;
        let Value::Object(o)=arr.clone() else{return Err("Array.splice generic receiver requires continuation (clean refusal)".into());};
        // Dense removal: `splice(start, deleteCount, ...items)` on a plain
        // dense array is ONE memmove instead of the generic per-element
        // `Get`/`Set`/`Delete` walk (~13us/element). `splice_dense_ok` is the
        // proof that the walk would perform exactly this move; anything it
        // cannot prove keeps the generic path, which is the correctness floor.
        if args.len()>=2 {
            let start_i = match args.first() {
                Some(Value::Int(s)) => Some(*s as i64),
                Some(Value::Number(n)) if n.is_finite() && n.fract()==0.0 && n.abs()<=MAX_ARRAY_LENGTH as f64 => Some(*n as i64),
                _ => None,
            };
            let del = match args.get(1) {
                Some(Value::Int(k)) if *k>=0 => Some(*k as usize),
                Some(Value::Number(n)) if *n>=0.0 && n.fract()==0.0 && *n<=MAX_ARRAY_LENGTH as f64 => Some(*n as usize),
                _ => None,
            };
            if let (Some(st), Some(k)) = (start_i, del) {
                // The front gap is materialized BEFORE the proof: it is a
                // representation change no guest can observe, and the proof
                // below reads the backing store as a slice.
                self.array_head_flush(o)?;
                if self.splice_dense_ok(o, &arr)? {
                    let len=heap_get(&self.heap,o)?.fields.len();
                    let start = if st < 0 { (len as i64 + st).max(0) as usize } else { (st as usize).min(len) };
                    let del = k.min(len - start);
                    let removed:Vec<Value>=heap_get(&self.heap,o)?.fields[start..start+del].to_vec();
                    let result=self.vm_array_from_values(removed)?;
                    // Inserted items are the tail of the argument list; they
                    // ride the same memmove as the removal, so
                    // `splice(i, 1, x)` costs one shift rather than a
                    // per-element generic path.
                    let ins:Vec<Value>=args[2..].to_vec();
                    let ins_len=ins.len();
                    let h=heap_get_mut(&mut self.heap,o)?;
                    if ins_len==0 {
                        h.fields.drain(start..start+del);
                    } else {
                        h.fields.splice(start..start+del, ins);
                    }
                    self.heap.set_array_logical_length(o,len-del+ins_len);
                    return Ok(result);
                }
            }
        }
        // Materialize a front gap first: the dense body below slices the
        // backing store directly and the guards it re-checks
        // (`array_length_override`, holes, the prototype scan) describe a
        // store whose logical index is its physical index.
        self.array_head_flush(o)?;
        let proto=self.builtin_proto_for("Array");
        let h=heap_get(&self.heap,o)?;
        let shape=self.heap.get_shape(h.shape_id).ok_or("Array.splice missing shape")?;
        // "Does this receiver carry any attribute row?" is answered in O(1)
        // (`AttrTable::has_rows_for`, exact — see its contract); the whole-table
        // scan it replaces grew with every descriptor row ever recorded.
        let attr_rows=if arrays_attr_scan_legacy(){
            self.property_attrs.keys().any(|(id,_)|*id==o.0)
        }else{
            self.property_attrs.has_rows_for(o.0)
        };
        if shape.name!="Array"||!shape.field_names.is_empty()||crate::vm::helpers::proto_of(h)!=Some(proto)
            ||self.heap.array_length_override(o).is_some()||crate::runtime::object::has_indexed_descriptors(h)
            ||self.heap.array_named(o).is_some()||!crate::runtime::object::is_extensible(h)
            ||h.fields.iter().any(|v|matches!(v,Value::TdzSentinel))
            ||attr_rows{
            return Err("Array.splice descriptor-aware path required (clean refusal)".into());
        }
        let len=h.fields.len();
        // Reject indexed prototype properties before the dense movement;
        // holes and growth can otherwise invoke observable inherited access.
        let mut cur=Some(proto);let mut hops=0;
        while let Some(p)=cur{
            hops+=1;if hops>256{return Err("Array.splice prototype chain requires continuation".into());}
            let h=heap_get(&self.heap,p)?;let sh=self.heap.get_shape(h.shape_id).ok_or("Array.splice prototype shape")?;
            if !matches!(sh.name.as_str(),"ArrayPrototype"|"Object"|"ObjectPrototype")
                ||crate::runtime::object::has_indexed_descriptors(h)
                ||sh.field_names.iter().any(|k|crate::runtime::property_key::canonical_index(k.trim_start_matches("«get»").trim_start_matches("«set»")).is_some())
                ||self.heap.array_named(p).is_some_and(|entries|entries.iter().any(|(k,_)|crate::runtime::property_key::canonical_index(k).is_some())){
                return Err("Array.splice indexed prototype requires continuation (clean refusal)".into());
            }
            cur=crate::vm::helpers::proto_of(h);
        }
        let number=|v:&Value|->Result<f64,String>{
            if crate::vm::helpers::bigint_digits(&self.heap,v).is_some(){return Err("TypeError: BigInt splice argument".into());}
            if let Value::Utf16String(u)=v{return Ok(String::from_utf16(u).ok().map(|s|crate::runtime::number::string_to_number(&s)).unwrap_or(f64::NAN));}
            crate::runtime::coercion::primitive_to_number(v).ok_or("Array.splice effectful argument requires continuation (clean refusal)")?
        };
        let raw=args.first().map(&number).transpose()?.unwrap_or(0.0);
        let raw=if raw.is_nan(){0.0}else{raw.trunc()};
        let start=if raw<0.0{(len as f64+raw).max(0.0)}else{raw.min(len as f64)} as usize;
        let count=if args.len()>1{number(&args[1])?}else{0.0};
        let delete=crate::runtime::collections::splice_delete_count(len,start,args.len(),count);
        let insert=args.len().saturating_sub(2);
        let total=(len-delete).checked_add(insert).filter(|n|*n<=MAX_ARRAY_LENGTH as usize).ok_or("RangeError: invalid array length")?;
        let ctor=match self.vm_get_prop_or_accessor(arr,Value::String("constructor".into()))?{
            PropOutcome::Value(v)=>v,_=>return Err("Array.splice constructor getter requires continuation (clean refusal)".into()),
        };
        if !matches!(&ctor,Value::Undefined) && !matches!(&ctor,Value::BuiltinMethod{method,..} if method=="Array"){
            return Err("Array.splice custom species requires continuation (clean refusal)".into());
        }
        if !matches!(ctor,Value::Undefined){
            let species=Value::Symbol(crate::runtime::symbol::well_known_symbol("species").unwrap());
            match self.vm_get_prop_or_accessor(ctor,species)?{
                PropOutcome::Value(Value::Undefined|Value::Null)=>{},
                PropOutcome::Value(Value::BuiltinMethod{method,..}) if method=="Array"=>{},
                // `%Array%[@@species]` is an ACCESSOR: the intrinsic getter
                // answers its receiver, so it yields `Array` — the default
                // species, not a custom one.
                PropOutcome::Getter(g,_) if Self::array_intrinsic_species(&g)=>{},
                _=>return Err("Array.splice custom species requires continuation (clean refusal)".into()),
            }
        }
        let removed=heap_get(&self.heap,o)?.fields[start..start+delete].to_vec();
        let result=self.vm_array_from_values(removed)?;
        let h=heap_get_mut(&mut self.heap,o)?;
        h.fields.try_reserve(total.saturating_sub(len)).map_err(|_|"RangeError: splice allocation failed")?;
        h.fields.splice(start..start+delete,args.into_iter().skip(2));
        self.heap.set_array_logical_length(o,total);
        Ok(result)
    }

    /// `Array.prototype.slice(start, end)` — returns a shallow copy of a portion.
    /// Guard recipe: GuardArrayKind → BoundsCheck → CopyElements.
    pub fn vm_array_slice(&mut self, arr: Value, start: Value, end: Value) -> Result<Value, String> {
        use crate::vm::ops_classes::PropOutcome;
        let units=arr.string_units();
        if let Some(u)=units{
            let a=crate::vm::helpers::to_number(&start)? as i64;
            let b=if matches!(end,Value::Undefined){u.len() as i64}else{crate::vm::helpers::to_number(&end)? as i64};
            let range=crate::runtime::string::slice_range(u.len(),a,b,crate::runtime::string::SliceKind::Slice);
            let values=u[range].iter().map(|&c|Value::from_utf16_units(vec![c])).collect();
            return self.vm_array_from_values(values);
        }
        match &arr {
            Value::Object(o) => {
                let o = *o;
                // Materialize a front gap first: this path reads the backing
                // store as a slice (length snapshot + range copy), and both
                // the sparse branch and the dense copy below are written
                // against a store whose logical index is its physical index.
                self.array_head_flush(o)?;
                // ONE object resolution and ONE shape lookup for the whole
                // kind decision: `obj_flags` (a second resolution) and the
                // shape re-reads below are gone. `flags`/`shape_id` are copied
                // out so the borrow ends before any `&mut self` call in the
                // non-Array branch.
                let (shape_id, obj_flags_word) = {
                    let h = heap_get(&self.heap, o)?;
                    (h.shape_id, h.flags)
                };
                let is_array = self
                    .heap
                    .get_shape(shape_id)
                    .is_some_and(|s| s.flags & FLAG_ARRAY != 0);
                if !is_array {
                    // ArraySpeciesCreate is ordinary ArrayCreate for a
                    // non-array receiver. Restrict this migration to ordinary
                    // objects until proxy/typed-array callbacks are available.
                    let shape=crate::vm::helpers::shape_name_of(&self.heap,o).unwrap_or_default();
                    let plain_proto=self.object_prototype();
                    let proto=crate::vm::helpers::proto_of(heap_get(&self.heap,o)?);
                    let ordinary=shape=="Object" || ((shape.starts_with("shape+") || shape.starts_with("shape-"))
                        && (proto==Some(plain_proto) || proto.is_none()));
                    if !ordinary{
                        return Err("TypeError: Array.slice exotic receiver requires continuation".into());
                    }
                    let len=match self.vm_get_prop_or_accessor(arr.clone(),Value::String("length".into()))?{
                        PropOutcome::Value(v)=>crate::vm::helpers::to_number(&v)?,
                        PropOutcome::Getter(..)=>return Err("Array.slice length getter requires continuation".into()),
                    };
                    let len=if len.is_nan()||len<=0. {0}else{len.trunc().min(9007199254740991.) as usize};
                    let a=crate::vm::helpers::to_number(&start)? as i64;
                    let b=if matches!(end,Value::Undefined){len as i64}else{crate::vm::helpers::to_number(&end)? as i64};
                    let range=crate::runtime::string::slice_range(len,a,b,crate::runtime::string::SliceKind::Slice);
                    if range.len()>16_777_216{return Err("RangeError: Array.slice allocation limit".into());}
                    let mut values=Vec::with_capacity(range.len());
                    for i in range{
                        let key=Value::String(i.to_string().into());
                        let v=if self.vm_has_prop(arr.clone(),key.clone())?{
                            match self.vm_get_prop_or_accessor(arr.clone(),key)?{
                                PropOutcome::Value(v)=>v,
                                PropOutcome::Getter(..)=>return Err("TypeError: Array.slice indexed getter requires continuation".into()),
                            }
                        }else{Value::TdzSentinel};
                        values.push(v);
                    }
                    return self.vm_array_from_values(values);
                }
                // NOTE (species lane): ArraySpeciesCreate is NOT applied on
                // this dense/sparse copier. `vm_array_slice` is entered from
                // the non-suspending fast-path dispatch in
                // `src/vm/ops_async.rs` (`"Array.slice"` arm), which has no
                // continuation, so a species constructor cannot be invoked
                // here. Declining would turn a pinned pre-existing deviation
                // (`tests/async2_fast.rs` `subclass_species`,
                // `tests/arrays_hot2.rs` `species-slice` both expect the plain
                // Array) into an error without ever producing the reference
                // answer; the exact species path lives in
                // `start_array_slice`/`resume_array_slice` above and is used
                // for every receiver the fast path declines.
                // The header bit is the authoritative sparse signal
                // (`set_array_logical_length`/`clear_array_logical_length`
                // maintain bit and sidecar together). A clear bit therefore
                // proves the dense prefix with the flags already in hand and
                // skips `array_length_override`'s second object resolution; a
                // set bit still reads the canonical value, so even a stale bit
                // behaves exactly as before.
                let sparse_len = if obj_flags_word & crate::runtime::object::ARRAY_LENGTH_OVERRIDE != 0 {
                    self.heap.array_length_override(o)
                } else { None };
                if let Some(len) = sparse_len {
                    let a=crate::vm::helpers::to_number(&start)? as i64;
                    let b=if matches!(end,Value::Undefined){len as i64}else{crate::vm::helpers::to_number(&end)? as i64};
                    let range=crate::runtime::string::slice_range(len,a,b,crate::runtime::string::SliceKind::Slice);
                    if range.len()>16384{return Err("RangeError: sparse slice continuation required".into());}
                    let mut values=Vec::with_capacity(range.len());
                    for i in range{
                        let key=Value::String(i.to_string().into());
                        let v=if self.vm_has_prop(arr.clone(),key.clone())?{
                            match self.vm_get_prop_or_accessor(arr.clone(),key)?{
                                PropOutcome::Value(v)=>v,
                                PropOutcome::Getter(..)=>return Err("TypeError: Array.slice indexed getter requires continuation".into()),
                            }
                        }else{Value::TdzSentinel};
                        values.push(v);
                    }
                    return self.vm_array_from_values(values);
                }
                if self.heap.indexed_accessors(o).is_some(){
                    return Err("TypeError: Array.slice indexed getter continuation required".into());
                }
                // A dense slice only needs to clone the requested range.
                // Previous code cloned the *entire* array first, doubling
                // Value traffic and making tiny slices of large arrays O(len).
                // This path accepts only primitive numeric conversions, so
                // no guest callback can mutate the backing store between the
                // length snapshot and the indexed copy. ONE borrow serves both
                // the length snapshot and the range copy (the second
                // resolution is gone).
                let h = heap_get(&self.heap, o)?;
                let len = h.fields.len();
                let start_i = crate::vm::helpers::to_number(&start)? as i64;
                let end_i = if matches!(end, Value::Undefined) { len as i64 }
                    else { crate::vm::helpers::to_number(&end)? as i64 };
                let range = crate::runtime::string::slice_range(len, start_i, end_i,
                    crate::runtime::string::SliceKind::Slice);
                let values = h.fields[range].to_vec();
                self.vm_array_from_values(values)
            }
            Value::Null | Value::Undefined => Err(format!("TypeError: Array.prototype.slice on {arr:?}")),
            _ => Err(format!("TypeError: Array.prototype.slice on {arr:?}: not an object")),
        }
    }


    /// Search builtins must suspend when Length/Get or ToIntegerOrInfinity
    /// invokes user JavaScript. This is the canonical VM continuation path;
    /// no AST execution and no effect replay.
    pub(crate) fn start_array_search(
        &mut self,module:&crate::vm::bytecode::BytecodeModule,
        method:&str,receiver:Value,args:Vec<Value>
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        if matches!(receiver,Value::Null|Value::Undefined){
            return Err("TypeError: Cannot convert undefined or null to object".into());
        }
        // String's indexed own properties are represented as UTF-16 code
        // units, without allocating an ordinary String wrapper.
        if matches!(receiver,Value::String(_)|Value::Utf16String(_)){
            return Ok(BuiltinOutcome::Direct(self.vm_array_search(method,receiver,&args)?));
        }
        let receiver=if matches!(receiver,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
            receiver
        }else{self.vm_wrap_primitive(receiver)?};
        let state=ArraySearchState{receiver,method:method.into(),
            wanted:args.first().cloned().unwrap_or(Value::Undefined),
            from:args.get(1).cloned().unwrap_or(Value::Undefined),
            from_omitted:args.len()<2,
            len:0,cursor:0,visited:0,stage:ArraySearchStage::Start,
            coercion_object:None,coercion_target:0};
        self.resume_array_search(module,state,Value::Undefined)
    }

    fn array_search_guest_call(
        &mut self,module:&crate::vm::bytecode::BytecodeModule,state:ArraySearchState,
        callee:Value,this_arg:Value,args:Vec<Value>,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        use crate::vm::ops_classes::CollectionCallback;
        self.frames.last_mut().ok_or("missing array search caller")?
            .pending_collection.push(CollectionCallback::ArraySearch(state));
        match self.call_function_value(module,callee,this_arg,args){
            Ok(BuiltinOutcome::Direct(v))=>{
                let Some(CollectionCallback::ArraySearch(next))=
                    self.frames.last_mut().and_then(|f|f.pending_collection.pop())
                else{return Err("missing array search continuation".into());};
                self.resume_array_search(module,next,v)
            },
            other=>other,
        }
    }
    pub(crate) fn resume_array_search(
        &mut self,module:&crate::vm::bytecode::BytecodeModule,
        mut state:ArraySearchState,mut value:Value
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        use crate::vm::ops_classes::PropOutcome;
        loop {
            match state.stage {
                ArraySearchStage::Start=>{
                    state.stage=ArraySearchStage::Length;
                    // `LengthOfArrayLike` is an observable [[Get]]: a Proxy
                    // receiver must run its `get` trap (and an accessor its
                    // getter) instead of being read as an ordinary object,
                    // which is what the plain `vm_get_prop_or_accessor` walk
                    // does — it answers `undefined` for a Proxy, so every
                    // search over a Proxy used to stop at length 0.
                    match self.array_prop_get(&state.receiver.clone(),Value::String("length".into()))?{
                        ArrayPropGet::Value(v)=>{value=v;continue;},
                        ArrayPropGet::Call(f,this,argv)=>
                            return self.array_search_guest_call(module,state,f,this,argv),
                    }
                },
                ArraySearchStage::Length|ArraySearchStage::From=>{
                    let is_length=matches!(state.stage,ArraySearchStage::Length);
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
                        && crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        state.coercion_target=if is_length{0}else{1};
                        state.coercion_object=Some(value.clone());
                        state.stage=ArraySearchStage::CoerceGet(0);continue;
                    }
                    if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
                        return Err("TypeError: Cannot convert BigInt to number".into());
                    }
                    let n=crate::runtime::coercion::primitive_to_number(&value)
                        .ok_or("TypeError: Cannot convert to number")??;
                    if is_length{
                        state.len=if n.is_nan()||n<=0.0{0}
                            else{n.trunc().min(9_007_199_254_740_991.0) as i64};
                        if state.len==0{return Ok(BuiltinOutcome::Direct(
                            if state.method=="Array.includes"{Value::Bool(false)}else{Value::Int(-1)}));}
                        value=if state.method=="Array.lastIndexOf"&&state.from_omitted{Value::Number((state.len-1) as f64)}
                            else{state.from.clone()};
                        // Distinguish omitted lastIndexOf from explicitly passed
                        // undefined: only omission defaults to len-1.
                        if state.method=="Array.lastIndexOf" && state.from_omitted{
                            state.from=Value::Number((state.len-1) as f64);
                        }
                        state.stage=ArraySearchStage::From;continue;
                    }
                    let from=if n.is_nan(){0.0}else{n.trunc()};
                    let from=if from<0.0{from+state.len as f64}else{from};
                    let reverse=state.method=="Array.lastIndexOf";
                    let not_found=if state.method=="Array.includes"{Value::Bool(false)}else{Value::Int(-1)};
                    if (reverse&&from<0.0)||(!reverse&&from>=state.len as f64){
                        return Ok(BuiltinOutcome::Direct(not_found));
                    }
                    state.cursor=if reverse{
                        from.min((state.len-1) as f64) as i64
                    }else{from.max(0.0) as i64};
                    // A large length is not itself costly: `indexOf` may find
                    // the element at zero, or `lastIndexOf` at the final index.
                    // Charge only indices actually probed. No callbacks or
                    // observable property checks are skipped.
                    state.stage=ArraySearchStage::Visit;continue;
                },
                ArraySearchStage::CoerceGet(step)=>{
                    if step>2{return Err("TypeError: Cannot convert object to primitive value".into());}
                    let object=state.coercion_object.clone().ok_or("missing search number object")?;
                    let key=match step{
                        0=>Value::Symbol(crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap()),
                        1=>Value::String("valueOf".into()),
                        _=>Value::String("toString".into()),
                    };
                    state.stage=ArraySearchStage::CoerceCall(step);
                    match self.vm_get_prop_or_accessor(object,key)?{
                        PropOutcome::Value(v)=>{value=v;continue;},
                        PropOutcome::Getter(f,recv)=>return self.array_search_guest_call(module,state,f,recv,vec![]),
                    }
                },
                ArraySearchStage::CoerceCall(step)=>{
                    let callable=self.vm_promise_callable(&value);
                    if !callable{
                        if step==0&&!matches!(value,Value::Undefined|Value::Null){
                            return Err("TypeError: @@toPrimitive must be callable".into());
                        }
                        state.stage=ArraySearchStage::CoerceGet(step+1);continue;
                    }
                    let recv=state.coercion_object.clone().ok_or("missing search number object")?;
                    state.stage=ArraySearchStage::CoerceResult(step);
                    return self.array_search_guest_call(module,state,value,recv,
                        if step==0{vec![Value::String("number".into())]}else{vec![]});
                },
                ArraySearchStage::CoerceResult(step)=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
                        && crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        if step==0{return Err("TypeError: @@toPrimitive returned an object".into());}
                        state.stage=ArraySearchStage::CoerceGet(step+1);continue;
                    }
                    state.coercion_object=None;
                    state.stage=if state.coercion_target==0{ArraySearchStage::Length}else{ArraySearchStage::From};
                    continue;
                },
                ArraySearchStage::Visit=>{
                    // Length and fromIndex coercions are complete. A packed
                    // own-data Array has no indexed getters or holes, so its
                    // remaining visit sequence is pure. Fail closed and keep
                    // the ordinary resumable path for every exotic receiver.
                    if state.visited==0 {
                        if let Some(result)=self.vm_packed_array_search_from(
                            &state.method,&state.receiver,&state.wanted,
                            state.len,state.cursor
                        ){
                            return Ok(BuiltinOutcome::Direct(result?));
                        }
                    }
                    if state.cursor<0||state.cursor>=state.len{
                        return Ok(BuiltinOutcome::Direct(if state.method=="Array.includes"{
                            Value::Bool(false)}else{Value::Int(-1)}));
                    }
                    if state.visited>=16_777_216 {
                        return Err("RangeError: array-like search exceeds supported iteration budget".into());
                    }
                    state.visited+=1;
                    let key=ArraySearchState::index_key(state.cursor);
                    // `indexOf`/`lastIndexOf` are `HasProperty` then `Get`
                    // (ES §23.1.3.13/§23.1.3.17); `includes` is `Get` only
                    // (ES §23.1.3.11). Both steps are observable, so they run
                    // through the resumable helpers: a Proxy `has`/`get` trap
                    // and an indexed accessor both park on the VM callback
                    // stack and are counted exactly once.
                    if state.method!="Array.includes"{
                        match self.array_has_prop(&state.receiver.clone(),key.clone())?{
                            ArrayPropHas::Present(false)=>{state.advance();continue;},
                            ArrayPropHas::Present(true)=>{}
                            ArrayPropHas::Call(trap,handler,argv)=>{
                                state.stage=ArraySearchStage::ProxyHas;
                                return self.array_search_guest_call(module,state,trap,handler,argv);
                            }
                        }
                    }
                    state.stage=ArraySearchStage::Element;
                    match self.array_prop_get(&state.receiver.clone(),key)?{
                        ArrayPropGet::Value(v)=>{value=v;continue;},
                        ArrayPropGet::Call(f,this,argv)=>
                            return self.array_search_guest_call(module,state,f,this,argv),
                    }
                },
                ArraySearchStage::ProxyHas=>{
                    // ES ToBoolean of the trap result. A falsy result is the
                    // hole case: no indexed Get may run.
                    if !crate::vm::helpers::to_boolean_heap(&self.heap,&value){
                        state.advance();
                        state.stage=ArraySearchStage::Visit;
                        continue;
                    }
                    let key=ArraySearchState::index_key(state.cursor);
                    state.stage=ArraySearchStage::Element;
                    match self.array_prop_get(&state.receiver.clone(),key)?{
                        ArrayPropGet::Value(v)=>{value=v;continue;},
                        ArrayPropGet::Call(f,this,argv)=>
                            return self.array_search_guest_call(module,state,f,this,argv),
                    }
                },
                ArraySearchStage::Element=>{
                    let want=&state.wanted;
                    let eq=match(crate::vm::helpers::bigint_digits(&self.heap,&value),
                        crate::vm::helpers::bigint_digits(&self.heap,want)){
                        (Some(a),Some(b))=>a==b,
                        (Some(_),None)|(None,Some(_))=>false,
                        _=>if state.method=="Array.includes"{
                            crate::runtime::coercion::numeric_same_value(&value,want,true)
                                .unwrap_or_else(||crate::vm::helpers::strict_eq(&value,want))
                        }else{crate::vm::helpers::strict_eq(&value,want)}
                    };
                    if eq{
                        return Ok(BuiltinOutcome::Direct(if state.method=="Array.includes"{
                            Value::Bool(true)}else{crate::vm::helpers::num_value(state.cursor as f64)}));
                    }
                    state.cursor+=if state.method=="Array.lastIndexOf"{-1}else{1};
                    state.stage=ArraySearchStage::Visit;
                    continue;
                }
            }
        }
    }

    /// Search the present own-data prefix of an ordinary Array without
    /// per-index VM property dispatch. Returns None at the first hole or on
    /// any unproven receiver, so inherited property effects are never skipped.
    /// indexed descriptors/accessors, shadowed length, Proxy and exotic
    /// objects. Only read-only comparisons occur after the length and
    /// fromIndex conversions performed by the caller; no guest code,
    /// allocation, safepoint, or mutation can interleave with the scan.
    ///
    /// Preserves the generic continuation's visit budget, especially when a
    /// match would occur only beyond the 16M-element safety limit.
    fn vm_packed_array_search_from(
        &self, method:&str, receiver:&Value, want:&Value, len:i64, cursor:i64
    )->Option<Result<Value,String>>{
        if len<=0 || cursor<0 || cursor>=len{return None;}
        let Value::Object(o)=receiver else{return None};
        let h=heap_get(&self.heap,*o).ok()?;
        // Single-resolution packed-array facts: the interned shape supplies
        // FLAG_ARRAY and the "no named field" proof, the object's own flag
        // word supplies the length override / named sidecar / descriptor
        // sidecar bits. (is_array + get_shape used to resolve the shape a
        // second time here.)
        let packed_shape=self.heap.get_shape(h.shape_id)
            .is_some_and(|s|s.flags & FLAG_ARRAY != 0 && s.field_names.is_empty());
        if !packed_shape
            || h.flags & crate::runtime::object::ARRAY_LENGTH_OVERRIDE != 0
            || h.flags & crate::runtime::object::ARRAY_NAMED_PROPERTIES != 0
            || crate::runtime::object::has_indexed_descriptors(h)
            || self.heap.indexed_accessors(*o).is_some()
            || h.fields.len()!=len as usize
        {return None;}
        let fields=h.fields.as_slice();
        let includes=method=="Array.includes";
        let reverse=method=="Array.lastIndexOf";
        let not_found=if includes{Value::Bool(false)}else{Value::Int(-1)};
        let mut i=cursor;
        let mut visited=0u64;
        while i>=0&&i<len {
            if visited>=16_777_216 {
                return Some(Err("RangeError: array-like search exceeds supported iteration budget".into()));
            }
            visited+=1;
            let v=&fields[i as usize];
            // A hole is not an own property. Restart the original rooted
            // continuation at its initial index before any inherited
            // getter/Proxy can become observable. Previously scanned own
            // values required no guest calls or writes, so replay is safe.
            if matches!(v,Value::TdzSentinel){return None;}
            // Most packed search elements are plain Int32/Number or primitive
            // strings. Compare those directly, without two BigInt heap/shape
            // probes and a generic value-dispatch per element. The shared
            // fallback still handles BigInt objects, UTF-16 strings, symbols,
            // closures and all other uncommon value representations.
            let eq=match(v,want){
                (Value::Int(a),Value::Int(b))=>a==b,
                (Value::Int(a),Value::Float(b)|Value::Number(b))
                    |(Value::Float(b)|Value::Number(b),Value::Int(a))=>(*a as f64)==*b,
                (Value::Float(a)|Value::Number(a),Value::Float(b)|Value::Number(b))=>
                    a==b||(includes&&a.is_nan()&&b.is_nan()),
                (Value::String(a),Value::String(b))=>a==b,
                (Value::Bool(a),Value::Bool(b))=>a==b,
                _=>match(crate::vm::helpers::bigint_digits(&self.heap,v),
                    crate::vm::helpers::bigint_digits(&self.heap,want)){
                    (Some(a),Some(b))=>a==b,
                    (Some(_),None)|(None,Some(_))=>false,
                    _=>if includes {
                        crate::runtime::coercion::numeric_same_value(v,want,true)
                            .unwrap_or_else(||crate::vm::helpers::strict_eq(v,want))
                    }else{crate::vm::helpers::strict_eq(v,want)}
                }
            };
            if eq {
                return Some(Ok(if includes{Value::Bool(true)}
                    else{crate::vm::helpers::num_value(i as f64)}));
            }
            i+=if reverse{-1}else{1};
        }
        Some(Ok(not_found))
    }

    /// Read-only array-like operations. Use actual property lookup (including
    /// prototypes and holes), not a snapshot of fields. Accessor calls need
    /// a continuation and are refused rather than skipped.
    pub fn vm_array_search(&mut self,method:&str,arr:Value,args:&[Value])->Result<Value,String>{
        use crate::vm::ops_classes::PropOutcome;
        // String exotic wrappers have an immutable own length and a
        // present own property at every in-range UTF-16 code-unit index.
        // No wrapper allocation is needed for these read-only methods.
        let string_receiver=matches!(&arr,Value::String(_)|Value::Utf16String(_));
        if !string_receiver && !matches!(arr,Value::Object(_)){
            return Err("TypeError: array-like receiver not implemented for primitive (clean refusal)".into());
        }
        let arr=match arr{
            Value::String(s)=>Value::Utf16String(s.encode_utf16().collect()),
            other=>other,
        };
        let string_units=match &arr { Value::Utf16String(u)=>Some(u.as_slice()), _=>None };
        let len=if let Some(u)=string_units { u.len() as i64 } else {
            let len_v=match self.vm_get_prop_or_accessor(arr.clone(),Value::String("length".into()))?{
                PropOutcome::Value(v)=>v,
                PropOutcome::Getter(..)=>return Err("array length getter continuation unavailable".into()),
            };
            let n=crate::vm::helpers::as_f64(&len_v)?;
            if n.is_nan()||n<=0.0{0}else{n.trunc().min(9007199254740991.0) as i64}
        };
        if method=="Array.at"{
            let raw=crate::vm::helpers::as_f64(args.first().unwrap_or(&Value::Undefined))?;
            let i=if raw.is_nan(){0.0}else{raw.trunc()};
            let i=if i<0.0{i+len as f64}else{i};
            if i<0.0||i>=len as f64{return Ok(Value::Undefined);}
            if let Some(u)=string_units{
                return Ok(Value::from_utf16_units(vec![u[i as usize]]));
            }
            return match self.vm_get_prop_or_accessor(arr,Value::String((i as i64).to_string().into()))?{
                PropOutcome::Value(v)=>Ok(v),
                PropOutcome::Getter(..)=>Err("Array.at getter continuation unavailable".into()),
            };
        }
        let includes=method=="Array.includes";
        let reverse=method=="Array.lastIndexOf";
        let not_found=if includes{Value::Bool(false)}else{Value::Int(-1)};
        if len==0{return Ok(not_found);}
        let raw=match args.get(1){
            None=>if reverse{(len-1) as f64}else{0.0},
            Some(v)=>crate::vm::helpers::as_f64(v)?,
        };
        let from=if raw.is_nan(){0.0}else{raw.trunc()};
        let from=if from<0.0{from+len as f64}else{from};
        let mut i=if reverse{
            if from<0.0{return Ok(not_found);}
            from.min((len-1) as f64) as i64
        }else{
            if from>=len as f64{return Ok(not_found);}
            from.max(0.0) as i64
        };
        let remaining=if reverse{i+1}else{len-i};
        if remaining>16_777_216{return Err("RangeError: array-like search exceeds supported iteration budget".into());}
        let want=args.first().unwrap_or(&Value::Undefined);
        while i>=0&&i<len{
            let key=if i<=i32::MAX as i64{Value::Int(i as i32)}else{Value::String(i.to_string().into())};
            if includes||string_receiver||self.vm_has_prop(arr.clone(),key.clone())?{
                let v=if let Some(u)=string_units{
                    Value::from_utf16_units(vec![u[i as usize]])
                }else{match self.vm_get_prop_or_accessor(arr.clone(),key)?{
                    PropOutcome::Value(v)=>v,
                    PropOutcome::Getter(..)=>return Err("array search getter continuation unavailable".into()),
                }};
                let eq=match(crate::vm::helpers::bigint_digits(&self.heap,&v),crate::vm::helpers::bigint_digits(&self.heap,want)){
                    (Some(a),Some(b))=>a==b,
                    (Some(_),None)|(None,Some(_))=>false,
                    _=>if includes {
                        crate::runtime::coercion::numeric_same_value(&v,want,true)
                            .unwrap_or_else(||crate::vm::helpers::strict_eq(&v,want))
                    } else {crate::vm::helpers::strict_eq(&v,want)}
                };
                if eq{return Ok(if includes{Value::Bool(true)}else{crate::vm::helpers::num_value(i as f64)});}
            }
            if reverse{i-=1;}else{i+=1;}
        }
        Ok(not_found)
    }



    /// True when `receiver` is an ordinary dense Array whose backing store
    /// holds a real own slot for every index in `[0, len)`.
    ///
    /// Under that condition no property operation the reverse/fill/copyWithin
    /// fast path performs can walk past the receiver: `HasProperty`,
    /// `Get`, `Set` and `Delete` all stop at the receiver's own index, so an
    /// object further up the prototype chain — a Proxy included — is never
    /// consulted and its traps never run. This is what lets the fast path
    /// skip the prototype-chain Proxy scan below.
    ///
    /// Every exclusion is load-bearing. A hole (stored as the TDZ sentinel)
    /// is NOT an own property, so `HasProperty` falls through to the chain;
    /// a length override means the logical length exceeds the backing store,
    /// so out-of-store indices reach the chain; indexed descriptors, named
    /// properties and non-empty shapes can carry accessors that observe the
    /// write. When any of those hold the caller must keep refusing (or take
    /// the rooted continuation) rather than guessing.
    fn dense_array_covers_indices(&self,receiver:&Value,len:usize)->bool{
        let Value::Object(o)=receiver else{return false};
        let Ok(h)=heap_get(&self.heap,*o) else{return false};
        // Single-resolution packed facts (see vm_packed_array_search_from).
        let packed_shape=self.heap.get_shape(h.shape_id)
            .is_some_and(|s|s.flags & FLAG_ARRAY != 0 && s.field_names.is_empty());
        if !packed_shape
            || h.flags & crate::runtime::object::ARRAY_LENGTH_OVERRIDE != 0
            || h.flags & crate::runtime::object::ARRAY_NAMED_PROPERTIES != 0
            || crate::runtime::object::has_indexed_descriptors(h)
            || h.fields.len()!=len
            || h.fields.iter().any(|v|matches!(v,Value::TdzSentinel))
        {
            return false;
        }
        true
    }

    /// Array.prototype reverse/fill/copyWithin on any array-like receiver.
    ///
    /// The fast path uses the spec's HasProperty/Get/Set/Delete order over
    /// generic objects; holes and inherited indexed *data* properties are
    /// not flattened into an Array backing store. A proxy or guest accessor
    /// requires a parked, rooted guest continuation and is deliberately
    /// refused rather than being silently ignored or invoked twice.
    pub(crate) fn vm_array_mutating_method(
        &mut self,method:&str,receiver:Value,argv:&[Value]
    )->Result<Value,String>{
        use crate::vm::ops_classes::{PropOutcome,SetOutcome};
        if matches!(receiver,Value::Null|Value::Undefined){
            return Err("TypeError: Array method called on nullish receiver".into());
        }
        let object=match receiver{
            Value::Object(_)=>receiver,
            scalar=>self.vm_wrap_primitive(scalar)?,
        };
        if self.vm_is_proxy(&object){
            // The builtin gateway sends a Proxy receiver (or one whose chain
            // carries a Proxy) to `start_array_mutation_lane`; fail CLOSED and
            // catchably rather than through a VM-level abort if a future
            // caller reaches this synchronous walker directly.
            return Err("TypeError: Array method on a Proxy requires the resumable lane".into());
        }
        let len_value=match self.vm_get_prop_or_accessor(
            object.clone(),Value::String("length".into())
        )?{
            PropOutcome::Value(v)=>v,
            PropOutcome::Getter(..)=>
                return Err("VM continuation required for Array length getter".into())
        };
        if crate::vm::helpers::bigint_digits(&self.heap,&len_value).is_some(){
            return Err("TypeError: Cannot convert BigInt to number".into());
        }
        let n=crate::runtime::coercion::primitive_to_number(&len_value)
            .ok_or("VM continuation required for Array length ToNumber")??;
        let len=if n.is_nan()||n<=0.0{0usize}else{
            n.trunc().min(9_007_199_254_740_991.0) as usize
        };
        fn relative(len:usize,n:f64)->usize{
            if n.is_nan(){return 0;}
            if n.is_sign_negative(){
                // -Infinity is before index zero; sign -0 returns 0.
                if n.is_infinite(){return 0;}
                (len as f64+n.trunc()).max(0.0) as usize
            }else{
                if n.is_infinite(){return len;}
                n.trunc().min(len as f64) as usize
            }
        }
        let to_number=|value:&Value|->Result<f64,String>{
            if crate::vm::helpers::bigint_digits(&self.heap,value).is_some(){
                return Err("TypeError: Cannot convert BigInt to number".into());
            }
            crate::runtime::coercion::primitive_to_number(value)
                .ok_or("VM continuation required for Array index ToNumber")?
        };
        let mut target=0usize;
        let mut from=0usize;
        let mut end=len;
        if method=="Array.fill" {
            if let Some(v)=argv.get(1){target=relative(len,to_number(v)?);}
            if let Some(v)=argv.get(2){end=relative(len,to_number(v)?);}
        }else if method=="Array.copyWithin"{
            target=relative(len,to_number(argv.first().unwrap_or(&Value::Undefined))?);
            from=relative(len,to_number(argv.get(1).unwrap_or(&Value::Undefined))?);
            if let Some(v)=argv.get(2){end=relative(len,to_number(v)?);}
        }
        // The limit applies to executed mutations, never to a logical
        // length that can be sparse or near 2^53-1.
        let iterations=match method{
            "Array.reverse"=>len/2,
            "Array.fill"=>end.saturating_sub(target),
            "Array.copyWithin"=>end.saturating_sub(from).min(len.saturating_sub(target)),
            _=>return Err("InternalError: invalid Array mutator".into()),
        };
        if iterations>1<<22 {
            return Err("VM continuation required for large generic Array mutation".into());
        }
        // All length and index conversions are complete. Apply the same
        // guarded bulk store used by the resumable path before entering
        // generic per-index property dispatch. On refusal retain the old
        // behavior without repeating coercions or partially replaying writes.
        if method=="Array.fill" {
            let value=argv.first().unwrap_or(&Value::Undefined);
            if self.vm_array_fill_coerced_bulk(&object,value,len,target,end)?{
                return Ok(object);
            }
        }
        // A packed ordinary Array already owns every affected index, so
        // reverse/copyWithin need neither HasProperty nor per-index
        // Get/Set dispatch. This uses the same dense-own-data proof as the
        // copying methods, but mutation is additionally limited to
        // extensible receivers with writable length and no indexed accessor
        // sidecars. Non-extensible, frozen/sealed, descriptor-bearing, holey
        // and exotic arrays retain the existing ordered property path.
        //
        // The full argument/length coercion has already happened above; the
        // bulk operation invokes no guest code and does not allocate GC
        // objects. Clone values in the spec's copyWithin direction to handle
        // overlapping source and destination without a second buffer.
        if matches!(method, "Array.reverse" | "Array.copyWithin")
            && self.dense_array_covers_indices(&object,len)
        {
            let Value::Object(o)=&object else { unreachable!("dense Array guard") };
            let can_bulk={
                let h=heap_get(&self.heap,*o)?;
                crate::runtime::object::is_extensible(h)
                    &&self.heap.indexed_accessors(*o).is_none()
                    &&self.array_length_writable(*o)
            };
            if can_bulk {
                let h=heap_get_mut(&mut self.heap,*o)?;
                if method=="Array.reverse" {
                    h.fields.reverse();
                }else{
                    let backwards=from<target&&target<from.saturating_add(iterations);
                    for j in 0..iterations {
                        let offset=if backwards {iterations-1-j}else{j};
                        let value=h.fields[from+offset].clone();
                        h.fields[target+offset]=value;
                    }
                }
                return Ok(object);
            }
        }
        // A Proxy on the receiver's prototype chain is observable only
        // through an *inherited* HasProperty/Get/Set/Delete. Every key this
        // fast path touches is an own index of the receiver, so when the
        // receiver is an ordinary dense Array whose backing store holds a
        // real (non-hole, non-TDZ) slot for every index in `[0, len)`, each
        // property operation stops at the receiver and the chain — proxy
        // included — is never walked. node confirms this: with a trapping
        // Proxy installed on a dense array's chain, fill/reverse/copyWithin
        // fire no trap at all (only the `a.fill` method lookup itself does,
        // and that happens at the call site before this code runs).
        //
        // Prove that here instead of refusing. A sparse array (holes are the
        // TDZ sentinel), a length-overridden array, an array carrying indexed
        // descriptors or named properties, and any array-like object really
        // can reach the chain on an absent index — node's `has`/`set` traps
        // fire for those — so they keep taking the rooted continuation.
        if !self.dense_array_covers_indices(&object,len) {
            let mut own=match &object{Value::Object(o)=>Some(*o),_=>None};
            for _ in 0..256{
                let Some(o)=own else{break};
                if self.vm_is_proxy(&Value::Object(o)){
                    return Err("VM continuation required for Array prototype proxy".into());
                }
                own=crate::vm::helpers::proto_of(crate::vm::helpers::heap_get(&self.heap,o)?);
            }
        }
        if method=="Array.reverse"{
            for low in 0..iterations{
                let high=len-1-low;
                let lo_key=Value::String(low.to_string().into());
                let hi_key=Value::String(high.to_string().into());
                let lo_has=self.vm_has_prop(object.clone(),lo_key.clone())?;
                let hi_has=self.vm_has_prop(object.clone(),hi_key.clone())?;
                // Spec order: Has lower, Has upper, Get lower, Get upper.
                let low_value=if lo_has{
                    match self.vm_get_prop_or_accessor(object.clone(),lo_key.clone())?{
                        PropOutcome::Value(v)=>Some(v),
                        PropOutcome::Getter(..)=>
                            return Err("VM continuation required for Array reverse getter".into())
                    }
                }else{None};
                let high_value=if hi_has{
                    match self.vm_get_prop_or_accessor(object.clone(),hi_key.clone())?{
                        PropOutcome::Value(v)=>Some(v),
                        PropOutcome::Getter(..)=>
                            return Err("VM continuation required for Array reverse getter".into())
                    }
                }else{None};
                match (low_value,high_value){
                    (Some(low_v),Some(high_v))=>{
                        match self.vm_set_prop_or_accessor(object.clone(),lo_key,high_v)?{
                            SetOutcome::Done(true)=>{},
                            SetOutcome::Done(false)=>return Err("TypeError: Array reverse lower write rejected".into()),
                            SetOutcome::Setter(..)=>return Err("VM continuation required for Array reverse setter".into())
                        }
                        match self.vm_set_prop_or_accessor(object.clone(),hi_key,low_v)?{
                            SetOutcome::Done(true)=>{},
                            SetOutcome::Done(false)=>return Err("TypeError: Array reverse upper write rejected".into()),
                            SetOutcome::Setter(..)=>return Err("VM continuation required for Array reverse setter".into())
                        }
                    }
                    (None,Some(high_v))=>{
                        match self.vm_set_prop_or_accessor(object.clone(),lo_key,high_v)?{
                            SetOutcome::Done(true)=>{},
                            SetOutcome::Done(false)=>return Err("TypeError: Array reverse lower write rejected".into()),
                            SetOutcome::Setter(..)=>return Err("VM continuation required for Array reverse setter".into())
                        }
                        if !self.vm_del_prop(object.clone(),hi_key)?{
                            return Err("TypeError: Array reverse cannot delete upper index".into());
                        }
                    }
                    (Some(low_v),None)=>{
                        if !self.vm_del_prop(object.clone(),lo_key)?{
                            return Err("TypeError: Array reverse cannot delete lower index".into());
                        }
                        match self.vm_set_prop_or_accessor(object.clone(),hi_key,low_v)?{
                            SetOutcome::Done(true)=>{},
                            SetOutcome::Done(false)=>return Err("TypeError: Array reverse upper write rejected".into()),
                            SetOutcome::Setter(..)=>return Err("VM continuation required for Array reverse setter".into())
                        }
                    }
                    (None,None)=>{}
                }
            }
            return Ok(object);
        }
        if method=="Array.fill"{
            let value=argv.first().cloned().unwrap_or(Value::Undefined);
            for i in target..end{
                match self.vm_set_prop_or_accessor(
                    object.clone(),Value::String(i.to_string().into()),value.clone()
                )?{
                    SetOutcome::Done(true)=>{},
                    SetOutcome::Done(false)=>return Err("TypeError: Array fill write rejected".into()),
                    SetOutcome::Setter(..)=>return Err("VM continuation required for Array fill setter".into())
                }
            }
            return Ok(object);
        }
        // CopyWithin chooses a backwards direction when the destination
        // overlaps the source range. Absence is propagated with DeleteProperty.
        let backwards=from<target&&target<from.saturating_add(iterations);
        for j in 0..iterations{
            let offset=if backwards{iterations-1-j}else{j};
            let src=Value::String((from+offset).to_string().into());
            let dst=Value::String((target+offset).to_string().into());
            if self.vm_has_prop(object.clone(),src.clone())? {
                let value=match self.vm_get_prop_or_accessor(object.clone(),src)?{
                    PropOutcome::Value(v)=>v,
                    PropOutcome::Getter(..)=>
                        return Err("VM continuation required for Array copyWithin getter".into())
                };
                match self.vm_set_prop_or_accessor(object.clone(),dst,value)?{
                    SetOutcome::Done(true)=>{},
                    SetOutcome::Done(false)=>return Err("TypeError: Array copyWithin write rejected".into()),
                    SetOutcome::Setter(..)=>return Err("VM continuation required for Array copyWithin setter".into())
                }
            }else if !self.vm_del_prop(object.clone(),dst)?{
                return Err("TypeError: Array copyWithin cannot delete index".into());
            }
        }
        Ok(object)
    }

    /// ES2023 non-mutating Array methods, generic over array-like receivers.
    /// All indexed reads are observable through the VM property model. Guest
    /// accessors and proxies are refused until their continuation is wired.
    pub(crate) fn vm_array_copying_method(
        &mut self, method: &str, receiver: Value, argv: &[Value],
    ) -> Result<Value, String> {
        use crate::vm::ops_classes::PropOutcome;
        if matches!(receiver, Value::Null | Value::Undefined) {
            return Err("TypeError: nullish Array copying receiver".into());
        }
        if self.vm_is_proxy(&receiver) {
            return Err("VM continuation required for Array proxy".into());
        }
        // IsCallable(compareFn) is checked before LengthOfArrayLike, including
        // observable length getters and proxies.
        if method=="Array.toSorted" {
            if let Some(v)=argv.first().filter(|v|!matches!(v,Value::Undefined)){
                if !self.reflect_callable(v){
                    return Err("TypeError: Array sort comparator must be callable".into());
                }
                return Err("VM continuation required for Array comparator".into());
            }
        }
        let length_value = match self.vm_get_prop_or_accessor(
            receiver.clone(), Value::String("length".into()),
        )? {
            PropOutcome::Value(v) => v,
            PropOutcome::Getter(..) => {
                return Err("VM continuation required for Array length getter".into());
            }
        };
        if crate::vm::helpers::bigint_digits(&self.heap, &length_value).is_some() {
            return Err("TypeError: Cannot convert BigInt to number".into());
        }
        let raw = crate::runtime::coercion::primitive_to_number(&length_value)
            .ok_or("VM continuation required for Array length ToNumber")??;
        let len = if raw.is_nan() || raw < 0.0 {
            0_usize
        } else {
            raw.trunc().min(9007199254740991.0) as usize
        };
        // Limit only the amount of work and allocation in this fast path.
        // Huge lengths require a sparse/streaming continuation; never
        // truncate the observable length.
        const MAX_COPY: usize = 1 << 24;
        if len > MAX_COPY {
            return Err("VM continuation required for large Array copying".into());
        }
        let to_integer = |v: &Value| -> Result<f64, String> {
            if crate::vm::helpers::bigint_digits(&self.heap, v).is_some() {
                return Err("TypeError: Cannot convert BigInt to number".into());
            }
            let num = crate::runtime::coercion::primitive_to_number(v)
                .ok_or("VM continuation required for Array index ToNumber")??;
            Ok(if num.is_nan() { 0.0 } else { num.trunc() })
        };
        let relative = |raw: f64| -> usize {
            if raw < 0.0 {
                (len as f64 + raw).max(0.0) as usize
            } else {
                raw.min(len as f64) as usize
            }
        };
        let mut with_index = None;
        let mut spliced = None;
        match method {
            "Array.with" => {
                let raw = to_integer(argv.first().unwrap_or(&Value::Undefined))?;
                let index = if raw < 0.0 { raw + len as f64 } else { raw };
                if index < 0.0 || index >= len as f64 {
                    return Err("RangeError: Array.with index out of bounds".into());
                }
                with_index = Some(index as usize);
            }
            "Array.toSpliced" => {
                let start = relative(to_integer(argv.first().unwrap_or(&Value::Undefined))?);
                // A missing start means no deletions; a PRESENT start
                // with missing deleteCount deletes the full remaining tail.
                // Explicit undefined deleteCount is present and converts
                // to zero. Preserve the dense fast path without callbacks.
                let delete = if argv.is_empty() {
                    0
                } else if argv.len() == 1 {
                    len - start
                } else {
                    to_integer(&argv[1])?.max(0.0).min((len - start) as f64) as usize
                };
                let insert = argv.len().saturating_sub(2);
                let new_len = len.saturating_sub(delete).checked_add(insert)
                    .ok_or("RangeError: Array length overflow")?;
                if new_len > MAX_COPY {
                    return Err("VM continuation required for large Array copying".into());
                }
                spliced = Some((start, delete));
            }
            "Array.toSorted" => {}
            "Array.toReversed" => {}
            _ => return Err("InternalError: unknown Array copying method".into()),
        }
        // Array.toSorted without a comparator is pure for an ordinary
        // packed Array containing only own ASCII strings or undefined.
        // UTF-16 lexicographic order agrees with UTF-8 byte order for ASCII,
        // and undefined must sort after all defined strings. No ToString,
        // prototype trap, species constructor or guest callback occurs on
        // these slots. Skip the generic indexed Get and per-element
        // allocated UTF-16 sort keys entirely.
        //
        // Keep the minimum length to avoid guard/scan overhead for very
        // small arrays; all unproven cases retain the canonical path.
        if method=="Array.toSorted" && len>=16
            && self.dense_array_covers_indices(&receiver,len)
        {
            let Value::Object(o)=&receiver else { unreachable!("packed array proof") };
            let fields=&heap_get(&self.heap,*o)?.fields;
            if fields.iter().all(|v|match v{
                Value::String(s)=>s.is_ascii(),
                Value::Undefined=>true,
                _=>false,
            }) {
                let mut sorted=fields.clone();
                // Rust slice::sort_by is stable; unlike sort_unstable_by it
                // preserves the ordering of identical string elements.
                sorted.sort_by(|a,b|match (a,b){
                    (Value::Undefined,Value::Undefined)=>std::cmp::Ordering::Equal,
                    (Value::Undefined,_)=>std::cmp::Ordering::Greater,
                    (_,Value::Undefined)=>std::cmp::Ordering::Less,
                    (Value::String(a),Value::String(b))=>a.cmp(b),
                    _=>unreachable!("ASCII sort proof"),
                });
                return self.vm_array_from_values(sorted);
            }
        }
        let capacity = spliced.map_or(len, |(_, d)| len - d + argv.len().saturating_sub(2));
        // These ES2023 copying methods always create a fresh ordinary Array:
        // unlike slice they never consult @@species. When all source indices
        // are own dense data slots, Get(O, index) cannot invoke an inherited
        // accessor or Proxy, so the property-by-property loop is redundant.
        // All observable argument conversions are complete above. Holey,
        // sparse, indexed-descriptor and exotic receivers retain the generic
        // path, including its exact Get ordering.
        if matches!(method, "Array.toReversed" | "Array.with" | "Array.toSpliced")
            && self.dense_array_covers_indices(&receiver, len)
        {
            let Value::Object(object_ref) = &receiver else { unreachable!("dense array guard") };
            let fields = &heap_get(&self.heap, *object_ref)?.fields;
            let values = match method {
                "Array.toReversed" => fields.iter().rev().cloned().collect(),
                "Array.with" => {
                    let mut values = fields.clone();
                    values[with_index.expect("Array.with index validated")] =
                        argv.get(1).cloned().unwrap_or(Value::Undefined);
                    values
                }
                "Array.toSpliced" => {
                    let (start, delete) = spliced.expect("Array.toSpliced plan validated");
                    let mut values = Vec::with_capacity(capacity);
                    values.extend_from_slice(&fields[..start]);
                    values.extend(argv.iter().skip(2).cloned());
                    values.extend_from_slice(&fields[start + delete..]);
                    values
                }
                _ => unreachable!(),
            };
            return self.vm_array_from_values(values);
        }
        let mut output = Vec::with_capacity(capacity);
        let mut get = |index: usize, values: &mut Vec<Value>| -> Result<(), String> {
            let value = match self.vm_get_prop_or_accessor(
                receiver.clone(), Value::String(index.to_string().into()),
            )? {
                PropOutcome::Value(v) => v,
                PropOutcome::Getter(..) => {
                    return Err("VM continuation required for Array indexed getter".into());
                }
            };
            values.push(value);
            Ok(())
        };
        match method {
            "Array.toReversed" => {
                for i in (0..len).rev() { get(i, &mut output)?; }
            }
            "Array.with" => {
                for i in 0..len {
                    if with_index == Some(i) {
                        output.push(argv.get(1).cloned().unwrap_or(Value::Undefined));
                    } else {
                        get(i, &mut output)?;
                    }
                }
            }
            "Array.toSpliced" => {
                let (start, delete) = spliced.expect("splice plan initialized");
                for i in 0..start { get(i, &mut output)?; }
                output.extend(argv.iter().skip(2).cloned());
                for i in (start + delete)..len { get(i, &mut output)?; }
            }
            "Array.toSorted" => {
                for i in 0..len { get(i, &mut output)?; }
            }
            _ => unreachable!(),
        }
        if method == "Array.toSorted" && output.len() > 1 {
            // Stable UTF-16 lexicographic comparison; undefined is always
            // sorted after all defined values. A Symbol and an object are
            // converted only when comparison actually occurs.
            let mut sortable = Vec::with_capacity(output.len());
            for v in output {
                let key = match &v {
                    Value::Undefined => None,
                    Value::String(s) => Some(s.encode_utf16().collect::<Vec<_>>()),
                    Value::Utf16String(u) => Some(u.to_vec()),
                    Value::Int(_) | Value::Float(_) | Value::Number(_)
                    | Value::Bool(_) | Value::Null =>
                        Some(crate::vm::helpers::render(&v).encode_utf16().collect()),
                    Value::Symbol(_) =>
                        return Err(crate::vm::helpers::SYMBOL_TO_STRING_ERROR.into()),
                    _ => return Err("VM continuation required for Array sort ToString".into()),
                };
                sortable.push((key, v));
            }
            sortable.sort_by(|(a, _), (b, _)| match (a, b) {
                (None, None) => std::cmp::Ordering::Equal,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (Some(_), None) => std::cmp::Ordering::Less,
                (Some(a), Some(b)) => a.cmp(b),
            });
            output = sortable.into_iter().map(|(_, v)| v).collect();
        }
        self.vm_array_from_values(output)
    }

    /// Bounded, genuine Array.prototype.flat(depth) for ordinary arrays and
    /// array-likes. FlattenIntoArray reads live indexed properties and skips
    /// holes; nested arrays recurse only while depth is positive. Guest
    /// accessors and species constructors require a resumable VM path and
    /// cleanly refuse instead of treating effects as absent.
    pub(crate) fn vm_array_flat(&mut self, receiver:Value, args:&[Value])->Result<Value,String>{
        if matches!(receiver,Value::Null|Value::Undefined){
            return Err("TypeError: Array.flat requires object-coercible receiver".into());
        }
        let object=if matches!(receiver,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
            receiver
        }else{self.vm_wrap_primitive(receiver)?};
        let depth=match args.first(){
            None|Some(Value::Undefined)=>1i64,
            Some(arg)=>{
                if crate::vm::helpers::bigint_digits(&self.heap,arg).is_some(){
                    return Err("TypeError: BigInt flat depth".into());
                }
                let raw=crate::runtime::coercion::primitive_to_number(arg)
                    .ok_or("TypeError: Array.flat depth requires VM continuation")??;
                if raw.is_nan(){0}else if raw.is_infinite(){if raw.is_sign_positive(){i64::MAX}else{0}}
                else{raw.trunc().max(0.0).min(i64::MAX as f64) as i64}
            }
        };
        // ArraySpeciesCreate(O, 0): only the intrinsic %ArrayCreate(0) result is
        // reproducible without running a guest constructor. IsArray unwraps a
        // Proxy, and a trap-free Proxy forwards `constructor`/`@@species`, so
        // `new Proxy([1,[2]], {})` still flattens to a plain Array. Anything
        // else declines with a catchable TypeError rather than fabricating a
        // plain Array of the wrong class.
        if !self.array_species_is_default(&object)?{
            return Err("TypeError: Array.flat custom species requires VM continuation".into());
        }
        fn read(vm:&mut Interpreter,obj:Value,key:Value)->Result<Value,String>{
            // Proxy-aware and never fabricated: a handler that owns a `get`
            // trap (or a forwarded accessor) declines with a catchable
            // TypeError from the synchronous reader instead of answering
            // `undefined` for a Proxy it treated as an ordinary object.
            vm.vm_get_prop_proxy_aware(obj,key)
        }
        /// LengthOfArrayLike of one source, as the walker reads it.
        fn source_len(vm:&mut Interpreter,source:&Value)->Result<u64,String>{
            let lenval=read(vm,source.clone(),Value::String("length".into()))?;
            if crate::vm::helpers::bigint_digits(&vm.heap,&lenval).is_some(){
                return Err("TypeError: BigInt flat length".into());
            }
            let raw=crate::runtime::coercion::primitive_to_number(&lenval)
                .ok_or("TypeError: Array.flat length requires VM continuation")??;
            Ok(if raw.is_nan()||raw<=0.0{0}else{
                raw.trunc().min(9_007_199_254_740_991.0) as u64
            })
        }
        // FlattenIntoArray as an explicit heap work list (ES §23.1.3.10.2).
        //
        // The walk used to be a Rust recursion bounded by `nest > 256`, so
        // `[..].flat(Infinity)` on a 300-deep array threw `RangeError` where
        // node returns a flat array, and *removing* that bound without
        // changing the shape would have overflowed the Rust stack (SIGABRT)
        // on a deep or cyclic input. The parent frame now stays on this
        // vector while a child is flattened, so nesting costs heap memory
        // only and `nest` is a pure policy bound.
        //
        // `MAX_FLAT_NEST` is node's own limit with a 2x margin: node v22.24.0
        // recurses in C++ and throws `RangeError: Maximum call stack size
        // exceeded` at 7828 levels (measured), so every depth node accepts is
        // accepted here, and beyond the cap the failure is node's catchable
        // `RangeError` — never a crash and never a silently truncated array.
        const MAX_FLAT_NEST:usize=16_384;
        const MAX_FLATTEN:usize=1<<22;
        struct FlatFrame{source:Value,index:u64,len:u64,depth:i64}
        /// One source's iteration budget: an array-like whose `length` exceeds
        /// it is a RangeError rather than an unbounded key list.
        fn checked_len(vm:&mut Interpreter,source:&Value)->Result<u64,String>{
            let len=source_len(vm,source)?;
            if len>MAX_FLATTEN as u64{
                return Err("RangeError: Array.flat source exceeds bounded iteration budget".into());
            }
            Ok(len)
        }
        let root_len=checked_len(self,&object)?;
        let mut stack:Vec<FlatFrame>=vec![FlatFrame{source:object,index:0,len:root_len,depth}];
        let mut result:Vec<Value>=Vec::new();
        loop{
            let exhausted=match stack.last(){
                None=>break,
                Some(top)=>top.index>=top.len,
            };
            if exhausted{
                stack.pop();
                continue;
            }
            let Some(top)=stack.last_mut() else{break;};
            let i=top.index;
            top.index+=1;
            let source=top.source.clone();
            let depth=top.depth;
            let key=Value::String(i.to_string().into());
            // HasProperty(O, Pk): a trap-free Proxy forwards to its target
            // (`array_has_prop`), and only a handler that actually owns a
            // `has` trap has to run guest code — which this non-suspending
            // walker declines with a catchable TypeError.
            match self.array_has_prop(&source,key.clone())?{
                ArrayPropHas::Present(true)=>{},
                ArrayPropHas::Present(false)=>continue,
                ArrayPropHas::Call(..)=>
                    return Err("TypeError: Array.flat Proxy has trap requires VM continuation".into()),
            }
            let v=read(self,source,key)?;
            if depth>0 && self.array_is_array(&v)? {
                if stack.len()>=MAX_FLAT_NEST{
                    return Err("RangeError: Maximum call stack size exceeded".into());
                }
                let len=checked_len(self,&v)?;
                stack.push(FlatFrame{source:v,index:0,len,depth:depth-1});
                continue;
            }
            if result.len()>=MAX_FLATTEN{
                return Err("RangeError: Array.flat output allocation limit".into());
            }
            result.push(v);
        }
        self.vm_array_from_values(result)
    }

    pub(crate) fn start_array_sort(
        &mut self, module:&crate::vm::bytecode::BytecodeModule,
        receiver:Value, argv:Vec<Value>,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        let comparator=argv.first().filter(|v|!matches!(v,Value::Undefined)).cloned();
        // The comparefn is checked before reading length: even an empty
        // array throws for a present non-callable comparator.
        if let Some(f)=&comparator{
            if !self.reflect_callable(f){
                return Err("TypeError: Array.sort comparator must be callable".into());
            }
        }
        if matches!(receiver,Value::Null|Value::Undefined){
            return Err("TypeError: Cannot convert null or undefined to object".into());
        }
        if comparator.is_none(){
            // Proven dense primitive fast path is left byte-for-byte intact.
            // It performs no guest effects before signalling its limitations.
            match self.vm_array_sort_default(receiver.clone(),&argv){
                Ok(v)=>return Ok(BuiltinOutcome::Direct(v)),
                Err(e) if e.contains("clean refusal")=>{},
                Err(e)=>return Err(e),
            }
        }
        let receiver=if matches!(receiver,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
            receiver
        }else{self.vm_wrap_primitive(receiver)?};
        // A Proxy on the receiver or its prototype chain observes every
        // indexed HasProperty/Get/Set/Delete, so those steps use the engine's
        // resumable `Reflect.*`; every other receiver keeps the synchronous
        // walk unchanged.
        let proxy=self.array_chain_has_proxy(&receiver);
        if !proxy{
            // No Proxy anywhere on the chain: try the non-resumable
            // collect-and-order plan. It refuses (leaving nothing observable
            // behind) whenever a read could suspend, and the resumable machine
            // below then owns the operation exactly as it always did.
            if let Some(plan)=self.dense_sort_plan(&receiver,comparator.as_ref(),false)?{
                let len=plan.len;
                let state=ArraySortState{
                    receiver,comparator,elements:Vec::new(),sorted:Vec::new(),incoming:None,
                    conversion_object:None,copying:false,proxy:false,conversion_target:0,
                    left_key:None,len,visit:0,next_item:0,lo:0,hi:0,midpoint:0,write:0,
                    fast:Some(plan),stage:ArraySortStage::Start,
                };
                return self.resume_array_sort(module,state,Value::Undefined);
            }
        }
        let state=ArraySortState{
            receiver,comparator,elements:Vec::new(),sorted:Vec::new(),incoming:None,
            conversion_object:None,copying:false,proxy,conversion_target:0,left_key:None,
            len:0,visit:0,next_item:0,lo:0,hi:0,midpoint:0,write:0,
            fast:None,stage:ArraySortStage::Start,
        };
        self.resume_array_sort(module,state,Value::Undefined)
    }

    /// Array.prototype.toSorted: share the established stable, observable
    /// comparator continuation with sort, but read each indexed property
    /// (holes -> undefined) and write only to a fresh Array, never the input.
    pub(crate) fn start_array_to_sorted(
        &mut self,module:&crate::vm::bytecode::BytecodeModule,
        receiver:Value,args:Vec<Value>,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        if matches!(receiver,Value::Null|Value::Undefined){
            return Err("TypeError: Array.toSorted on nullish receiver".into());
        }
        let compare=args.first().filter(|v|!matches!(v,Value::Undefined)).cloned();
        if let Some(f)=&compare{
            if !self.reflect_callable(f){
                return Err("TypeError: Array.toSorted comparator must be callable".into());
            }
        }
        let receiver=if matches!(receiver,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
            receiver
        }else{self.vm_wrap_primitive(receiver)?};
        let proxy=self.array_chain_has_proxy(&receiver);
        if !proxy{
            // Same fast path as `sort`: `toSorted` reads every index (holes
            // read through as `undefined`, ES `read-through-holes`) and writes
            // only a fresh Array, so the collect/order plan applies unchanged.
            if let Some(plan)=self.dense_sort_plan(&receiver,compare.as_ref(),true)?{
                let len=plan.len;
                let state=ArraySortState{
                    receiver,comparator:compare,elements:Vec::new(),sorted:Vec::new(),
                    incoming:None,conversion_object:None,copying:true,proxy:false,
                    conversion_target:0,left_key:None,len,visit:0,next_item:0,lo:0,hi:0,
                    midpoint:0,write:0,fast:Some(plan),stage:ArraySortStage::Start,
                };
                return self.resume_array_sort(module,state,Value::Undefined);
            }
        }
        let state=ArraySortState{
            receiver,comparator:compare,elements:Vec::new(),sorted:Vec::new(),
            incoming:None,conversion_object:None,copying:true,proxy,conversion_target:0,
            left_key:None,len:0,visit:0,next_item:0,lo:0,hi:0,midpoint:0,
            write:0,fast:None,stage:ArraySortStage::Start,
        };
        self.resume_array_sort(module,state,Value::Undefined)
    }

    fn array_sort_call_guest(
        &mut self,module:&crate::vm::bytecode::BytecodeModule,
        state:ArraySortState,callee:Value,this_arg:Value,argv:Vec<Value>
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        use crate::vm::ops_classes::CollectionCallback;
        self.frames.last_mut().ok_or("Array.sort missing VM caller frame")?
            .pending_collection.push(CollectionCallback::ArraySort(state));
        match self.call_function_value(module,callee,this_arg,argv){
            Ok(BuiltinOutcome::Direct(v))=>{
                let Some(CollectionCallback::ArraySort(next))=
                    self.frames.last_mut().and_then(|f|f.pending_collection.pop())
                else{return Err("Array.sort callback continuation missing".into());};
                self.resume_array_sort(module,next,v)
            },
            other=>other,
        }
    }

    pub(crate) fn resume_array_sort(
        &mut self,module:&crate::vm::bytecode::BytecodeModule,
        mut state:ArraySortState,mut value:Value
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        use crate::vm::ops_classes::{PropOutcome,SetOutcome};
        if state.fast.is_some(){
            return self.resume_dense_array_sort(module,state,value);
        }
        loop{
            match state.stage{
                ArraySortStage::Start=>{
                    state.stage=ArraySortStage::Length;
                    if state.proxy{
                        let target=state.receiver.clone();
                        let args=vec![target,Value::String("length".into())];
                        match self.array_sort_step(module,&state,"Reflect.get",args)?{
                            ArrayLaneStep::Now(v)=>{value=v;continue;}
                            ArrayLaneStep::Parked=>return Ok(BuiltinOutcome::Pushed),
                            ArrayLaneStep::Thrown(reason)=>
                                return Ok(BuiltinOutcome::Raise(reason)),
                        }
                    }
                    match self.vm_get_prop_or_accessor(
                        state.receiver.clone(),Value::String("length".into())
                    )?{
                        PropOutcome::Value(v)=>{value=v;continue;},
                        PropOutcome::Getter(f,this)=>return self.array_sort_call_guest(module,state,f,this,vec![]),
                    }
                },
                ArraySortStage::Length=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
                        && crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        state.conversion_target=3;
                        state.conversion_object=Some(value.clone());
                        state.stage=ArraySortStage::CoerceGet(0);
                        continue;
                    }
                    if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
                        return Err("TypeError: Cannot convert BigInt length to number".into());
                    }
                    let n=crate::runtime::coercion::primitive_to_number(&value)
                        .ok_or("Array.sort effectful length coercion requires continuation")??;
                    let len=if n.is_nan()||n<=0.0{0usize}
                            else{n.trunc().min(9_007_199_254_740_991.0) as usize};
                    // A Proxy anywhere on the receiver's chain, or an accessor
                    // element, makes every indexed HasProperty/Get/Set an
                    // observable step, so this machine must park on each one:
                    // the parked state is bounded work but unbounded *state*,
                    // which is why it is capped. A receiver whose reads cannot
                    // suspend never reaches this arm — it takes the
                    // non-resumable plan in `dense_sort_plan` instead.
                    if len>ARRAY_SORT_RESUMABLE_MAX{
                        return Err(
                            "Array.sort over a Proxy/accessor receiver above 16384 elements requires the sparse continuation"
                                .into());
                    }
                    state.len=len;
                    if state.proxy && !state.copying && len<2{
                        // node (V8) returns as soon as LengthOfArrayLike is
                        // below 2, before any indexed HasProperty/Get/Set, so
                        // no trap fires at all beyond `length`. Observable
                        // only through a Proxy, so every other receiver keeps
                        // the established path.
                        return Ok(BuiltinOutcome::Direct(state.receiver));
                    }
                    state.elements.reserve(len.min(1024));
                    state.stage=ArraySortStage::Collect;continue;
                },
                ArraySortStage::Collect=>{
                    if state.visit>=state.len{
                        state.stage=ArraySortStage::Sort;continue;
                    }
                    let key=Value::String(state.visit.to_string().into());
                    if state.proxy && !state.copying{
                        // ES §23.1.3.30 SortIndexedProperties step 4:
                        // HasProperty, then Get, each through the Proxy.
                        // `toSorted` (copying) reads every index without
                        // HasProperty, exactly as node does.
                        state.stage=ArraySortStage::CollectHas;
                        let target=state.receiver.clone();
                        let args=vec![target,key];
                        match self.array_sort_step(module,&state,"Reflect.has",args)?{
                            ArrayLaneStep::Now(v)=>{value=v;continue;}
                            ArrayLaneStep::Parked=>return Ok(BuiltinOutcome::Pushed),
                            ArrayLaneStep::Thrown(reason)=>
                                return Ok(BuiltinOutcome::Raise(reason)),
                        }
                    }
                    if !state.copying&&!self.vm_has_prop(state.receiver.clone(),key.clone())?{
                        state.visit+=1;continue;
                    }
                    state.stage=ArraySortStage::GotElement;
                    if state.proxy{
                        let target=state.receiver.clone();
                        let args=vec![target,key];
                        match self.array_sort_step(module,&state,"Reflect.get",args)?{
                            ArrayLaneStep::Now(v)=>{value=v;continue;}
                            ArrayLaneStep::Parked=>return Ok(BuiltinOutcome::Pushed),
                            ArrayLaneStep::Thrown(reason)=>
                                return Ok(BuiltinOutcome::Raise(reason)),
                        }
                    }
                    match self.vm_get_prop_or_accessor(state.receiver.clone(),key)?{
                        PropOutcome::Value(v)=>{value=v;continue;},
                        PropOutcome::Getter(f,this)=>return self.array_sort_call_guest(module,state,f,this,vec![]),
                    }
                },
                ArraySortStage::CollectHas=>{
                    if value==Value::Bool(true){
                        state.stage=ArraySortStage::GotElement;
                        let target=state.receiver.clone();
                        let key=Value::String(state.visit.to_string().into());
                        let args=vec![target,key];
                        match self.array_sort_step(module,&state,"Reflect.get",args)?{
                            ArrayLaneStep::Now(v)=>{value=v;continue;}
                            ArrayLaneStep::Parked=>return Ok(BuiltinOutcome::Pushed),
                            ArrayLaneStep::Thrown(reason)=>
                                return Ok(BuiltinOutcome::Raise(reason)),
                        }
                    }
                    // A hole is not collected (only `toSorted` keeps it).
                    state.visit+=1;
                    state.stage=ArraySortStage::Collect;
                    continue;
                },
                ArraySortStage::GotElement=>{
                    state.elements.push(value.clone());
                    state.visit+=1;
                    state.stage=ArraySortStage::Collect;continue;
                },
                ArraySortStage::Sort=>{
                    if state.incoming.is_none(){
                        if state.next_item==state.elements.len(){
                            state.stage=ArraySortStage::Write;continue;
                        }
                        state.incoming=Some(state.elements[state.next_item].clone());
                        state.lo=0;
                        state.hi=state.sorted.len();
                    }
                    if state.lo>=state.hi{
                        let incoming=state.incoming.take().ok_or("sort incoming missing")?;
                        state.sorted.insert(state.lo,incoming);
                        state.next_item+=1;continue;
                    }
                    state.midpoint=state.lo+(state.hi-state.lo)/2;
                    let incoming=state.incoming.as_ref().ok_or("sort incoming missing")?;
                    let existing=&state.sorted[state.midpoint];
                    let order=if matches!(incoming,Value::Undefined) {
                        Some(if matches!(existing,Value::Undefined){0.0}else{1.0})
                    } else if matches!(existing,Value::Undefined) {
                        Some(-1.0)
                    } else {None};
                    if let Some(sign)=order{
                        value=Value::Number(sign);
                        state.stage=ArraySortStage::CompareResult;continue;
                    }
                    if let Some(cmp)=state.comparator.clone(){
                        let a=incoming.clone();
                        let b=existing.clone();
                        state.stage=ArraySortStage::CompareResult;
                        return self.array_sort_call_guest(module,state,cmp,Value::Undefined,vec![a,b]);
                    }
                    state.stage=ArraySortStage::DefaultLeft;continue;
                },
                ArraySortStage::DefaultLeft=>{
                    let v=state.incoming.clone().ok_or("Array.sort comparison missing left value")?;
                    state.conversion_target=0;
                    if matches!(v,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
                        state.conversion_object=Some(v);
                        state.stage=ArraySortStage::CoerceGet(0);
                    }else{
                        value=v;
                        state.stage=ArraySortStage::AfterPrimitive;
                    }
                    continue;
                },
                ArraySortStage::DefaultRight=>{
                    let v=state.sorted[state.midpoint].clone();
                    state.conversion_target=1;
                    if matches!(v,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
                        state.conversion_object=Some(v);
                        state.stage=ArraySortStage::CoerceGet(0);
                    }else{
                        value=v;
                        state.stage=ArraySortStage::AfterPrimitive;
                    }
                    continue;
                },
                ArraySortStage::CoerceGet(step)=>{
                    if step>2{
                        return Err("TypeError: Cannot convert object to primitive value".into());
                    }
                    let object=state.conversion_object.clone().ok_or("Array.sort conversion object missing")?;
                    let key=match step{
                        0=>Value::Symbol(crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap()),
                        1=>Value::String(if state.conversion_target>=2{"valueOf"}else{"toString"}.into()),
                        _=>Value::String(if state.conversion_target>=2{"toString"}else{"valueOf"}.into()),
                    };
                    state.stage=ArraySortStage::CoerceCall(step);
                    match self.vm_get_prop_or_accessor(object,key)?{
                        PropOutcome::Value(v)=>{value=v;continue;},
                        PropOutcome::Getter(f,this)=>return self.array_sort_call_guest(module,state,f,this,vec![]),
                    }
                },
                ArraySortStage::CoerceCall(step)=>{
                    if !self.vm_promise_callable(&value){
                        if step==0&&!matches!(value,Value::Undefined|Value::Null){
                            return Err("TypeError: @@toPrimitive must be callable".into());
                        }
                        state.stage=ArraySortStage::CoerceGet(step+1);continue;
                    }
                    let object=state.conversion_object.clone().ok_or("Array.sort conversion object missing")?;
                    let args=if step==0{
                        vec![Value::String(if state.conversion_target>=2{"number"}else{"string"}.into())]
                    }else{vec![]};
                    state.stage=ArraySortStage::CoerceResult(step);
                    return self.array_sort_call_guest(module,state,value,object,args);
                },
                ArraySortStage::CoerceResult(step)=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
                        if step==0{
                            return Err("TypeError: @@toPrimitive returned an object".into());
                        }
                        state.stage=ArraySortStage::CoerceGet(step+1);continue;
                    }
                    state.conversion_object=None;
                    state.stage=ArraySortStage::AfterPrimitive;continue;
                },
                ArraySortStage::AfterPrimitive=>{
                    if state.conversion_target==3{
                        state.stage=ArraySortStage::Length;continue;
                    }
                    if state.conversion_target==2{
                        // The user comparator returned an object. ToNumber
                        // occurs AFTER its ordered @@toPrimitive/valueOf/
                        // toString lookups, and the comparison is then applied.
                        if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
                            return Err("TypeError: Cannot convert BigInt comparator result".into());
                        }
                        let n=crate::runtime::coercion::primitive_to_number(&value)
                            .ok_or("TypeError: Array.sort comparison is not numeric")??;
                        if n<0.0{state.hi=state.midpoint;}
                        else{state.lo=state.midpoint+1;}
                        state.stage=ArraySortStage::Sort;continue;
                    }
                    let key=match &value{
                        Value::String(s)=>s.encode_utf16().collect::<Vec<_>>(),
                        Value::Utf16String(u)=>u.to_vec(),
                        Value::Int(_)|Value::Float(_)|Value::Number(_)|Value::Null|Value::Bool(_)=>
                            crate::vm::helpers::render(&value).encode_utf16().collect::<Vec<_>>(),
                        Value::Symbol(_)=>return Err(crate::vm::helpers::SYMBOL_TO_STRING_ERROR.into()),
                        _=>return Err("TypeError: Array.sort ToString needs primitive".into()),
                    };
                    if state.conversion_target==0{
                        state.left_key=Some(key);
                        state.stage=ArraySortStage::DefaultRight;continue;
                    }
                    let left=state.left_key.take().ok_or("Array.sort left key missing")?;
                    value=Value::Number(if left<key{-1.0}else if left>key{1.0}else{0.0});
                    state.stage=ArraySortStage::CompareResult;continue;
                },
                ArraySortStage::CompareResult=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
                        state.conversion_target=2;
                        state.conversion_object=Some(value.clone());
                        state.stage=ArraySortStage::CoerceGet(0);continue;
                    }
                    if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
                        return Err("TypeError: Cannot convert BigInt comparator result".into());
                    }
                    let n=crate::runtime::coercion::primitive_to_number(&value)
                        .ok_or("Array.sort comparator result coercion requires continuation")??;
                    if n<0.0{state.hi=state.midpoint;}
                    else{state.lo=state.midpoint+1;}
                    state.stage=ArraySortStage::Sort;continue;
                },
                ArraySortStage::Write=>{
                    if state.copying{
                        // toSorted never calls Set on O. All indexed Get and
                        // comparator effects happened before fresh allocation.
                        return Ok(BuiltinOutcome::Direct(
                            self.vm_array_from_values(std::mem::take(&mut state.sorted))?
                        ));
                    }
                    if state.write>=state.sorted.len(){
                        state.stage=ArraySortStage::Delete;continue;
                    }
                    let key=Value::String(state.write.to_string().into());
                    let item=state.sorted[state.write].clone();
                    if state.proxy{
                        state.stage=ArraySortStage::WriteResult;
                        let target=state.receiver.clone();
                        let args=vec![target,key,item];
                        match self.array_sort_step(module,&state,"Reflect.set",args)?{
                            ArrayLaneStep::Now(v)=>{value=v;continue;}
                            ArrayLaneStep::Parked=>return Ok(BuiltinOutcome::Pushed),
                            ArrayLaneStep::Thrown(reason)=>
                                return Ok(BuiltinOutcome::Raise(reason)),
                        }
                    }
                    match self.vm_set_prop_or_accessor(state.receiver.clone(),key,item)?{
                        SetOutcome::Done(true)=>{state.write+=1;continue;},
                        SetOutcome::Done(false)=>return Err("TypeError: Array.sort cannot write indexed property".into()),
                        SetOutcome::Setter(f,this,arg)=>{
                            state.stage=ArraySortStage::AfterSetter;
                            return self.array_sort_call_guest(module,state,f,this,vec![arg]);
                        }
                    }
                },
                ArraySortStage::WriteResult=>{
                    if value==Value::Bool(false){
                        return Err("TypeError: Array.sort cannot write indexed property".into());
                    }
                    state.write+=1;
                    state.stage=ArraySortStage::Write;continue;
                },
                ArraySortStage::AfterSetter=>{
                    state.write+=1;
                    state.stage=ArraySortStage::Write;continue;
                },
                ArraySortStage::Delete=>{
                    if state.write>=state.len{return Ok(BuiltinOutcome::Direct(state.receiver));}
                    let key=Value::String(state.write.to_string().into());
                    if state.proxy{
                        state.stage=ArraySortStage::DeleteResult;
                        let target=state.receiver.clone();
                        let args=vec![target,key];
                        match self.array_sort_step(module,&state,"Reflect.deleteProperty",args)?{
                            ArrayLaneStep::Now(v)=>{value=v;continue;}
                            ArrayLaneStep::Parked=>return Ok(BuiltinOutcome::Pushed),
                            ArrayLaneStep::Thrown(reason)=>
                                return Ok(BuiltinOutcome::Raise(reason)),
                        }
                    }
                    if !self.vm_del_prop(state.receiver.clone(),key)?{
                        return Err("TypeError: Array.sort cannot delete indexed property".into());
                    }
                    state.write+=1;continue;
                },
                ArraySortStage::DeleteResult=>{
                    if value==Value::Bool(false){
                        return Err("TypeError: Array.sort cannot delete indexed property".into());
                    }
                    state.write+=1;
                    state.stage=ArraySortStage::Delete;continue;
                }
            }
        }
    }

    /// Collect and order a `sort`/`toSorted` receiver **without** a resumable
    /// indexed step, or refuse before anything observable has happened.
    ///
    /// `None` means "not provable here": a `length` or element accessor, a
    /// length or element whose `ToString`/`ToNumber` needs a guest
    /// `ToPrimitive`, an element that is a `Symbol`, or a receiving shape the
    /// collect would have to read through a Proxy. **No guest code runs before
    /// a refusal** — the length `Get`, the presence probes and the element
    /// `Get`s of the collect are all data-property reads — so the caller can
    /// restart the whole operation on the resumable machine with exactly the
    /// same observable behaviour. The refusal is free, not a replay.
    ///
    /// The collect is `SortIndexedProperties` (§23.1.3.30 step 5): one
    /// `HasProperty`/`Get` pair per index below the `length` snapshot for
    /// `sort` (a hole is skipped), every index for `toSorted` (§23.1.3.34 step
    /// 5 passes `read-through-holes`, so a hole is read as `undefined` and the
    /// result keeps the full length).
    fn dense_sort_plan(
        &mut self,receiver:&Value,comparator:Option<&Value>,copying:bool,
    )->Result<Option<DenseSortPlan>,String>{
        use crate::vm::ops_classes::PropOutcome;
        // LengthOfArrayLike: one `Get`. A length accessor is guest code.
        let length_value=match self.vm_get_prop_or_accessor(
            receiver.clone(),Value::String("length".into()))?{
            PropOutcome::Value(v)=>v,
            PropOutcome::Getter(_,_)=>return Ok(None),
        };
        if matches!(length_value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
            // An object `length` needs ToPrimitive (guest code) first.
            return Ok(None);
        }
        if crate::vm::helpers::bigint_digits(&self.heap,&length_value).is_some(){
            return Err("TypeError: Cannot convert BigInt length to number".into());
        }
        let Some(number)=crate::runtime::coercion::primitive_to_number(&length_value) else{
            return Ok(None);
        };
        let number=number?;
        let len=if number.is_nan()||number<=0.0{0usize}
                else{number.trunc().min(9_007_199_254_740_991.0) as usize};
        // This plan exists for exactly the receivers the parked machine
        // refuses (see `ARRAY_SORT_RESUMABLE_MAX`). At or below that bound the
        // parked machine sorts them already, and it is node-identical there on
        // every spelling — including the implementation-defined ones a
        // different algorithm may answer differently (comparator call
        // order/count, the element order of an inconsistent comparator) — so it
        // keeps them and this one changes nothing that already worked.
        if len<=ARRAY_SORT_RESUMABLE_MAX{
            return Ok(None);
        }
        // COLLECT.
        let items=if let Some(exact)=self.dense_sort_exact_fields(receiver,len)?{
            // The exact dense form: one clone of the store replaces the whole
            // per-index HasProperty/Get walk, which cannot differ because every
            // index below `length` is an own data slot.
            exact
        }else{
            let mut items=Vec::new();
            items.reserve(len.min(1024));
            for index in 0..len{
                let key=dense_index_key(index);
                if !copying&&!self.vm_has_prop(receiver.clone(),key.clone())?{continue;}
                match self.vm_get_prop_or_accessor(receiver.clone(),key)?{
                    PropOutcome::Value(v)=>items.push(v),
                    // An accessor element (own or inherited) would run guest
                    // code: decline, and let the resumable machine run the same
                    // walk with the same (so far: no) effects.
                    PropOutcome::Getter(_,_)=>return Ok(None),
                }
            }
            items
        };
        let count=items.len();
        let mut plan=DenseSortPlan{
            items,buf:Vec::new(),len,count,width:1,base:0,left:0,right:0,mid:0,hi:0,out:0,
            conversion_object:None,stage:DenseSortStage::Sorted,
        };
        if comparator.is_some(){
            // ORDERING is the guest comparator's: the merge drives it.
            if count>1{
                plan.buf=vec![Value::Undefined;count];
                plan.width=1;
                plan.base=0;
                plan.window();
                plan.stage=DenseSortStage::Merge;
            }
        }else if plan.sort_default()?.is_none(){
            // An element's ToString needs guest code: not provable here.
            return Ok(None);
        }
        Ok(Some(plan))
    }

    /// The exact dense form of `receiver`: a plain `Array` whose backing store
    /// *is* every index below `len`, with no hole and no accessor element. The
    /// `HasProperty`/`Get` pair of the collect is then answered by the store
    /// itself (the index is in range, so `HasProperty` is true and `Get` is the
    /// slot), with no prototype lookup to perform and no way to suspend.
    fn dense_sort_exact_fields(
        &mut self,receiver:&Value,len:usize,
    )->Result<Option<Vec<Value>>,String>{
        let Value::Object(o)=receiver else{return Ok(None);};
        let o=*o;
        // A front gap makes the store a *slice* of the array, not the whole of
        // it. The representation's own materialiser retires it (one memmove,
        // amortised over the shifts that produced it) so an array sorted after
        // `shift` still takes this path; `head == 0` is a no-op.
        if crate::runtime::object::array_head(heap_get(&self.heap,o)?)!=0{
            self.array_head_flush(o)?;
        }
        let exact={
            let h=heap_get(&self.heap,o)?;
            h.flags&crate::runtime::object::ARRAY_LENGTH_OVERRIDE==0
                && h.fields.len()==len
                && !crate::runtime::object::has_indexed_descriptors(h)
                && self.heap.indexed_accessors(o).is_none()
                && self.heap.get_shape(h.shape_id).is_some_and(|s|s.flags&FLAG_ARRAY!=0)
                && !h.fields.iter().any(|v|matches!(v,Value::TdzSentinel))
        };
        if !exact{return Ok(None);}
        Ok(Some(heap_get(&self.heap,o)?.fields.clone()))
    }

    /// Drive a `DenseSortPlan`. The user comparator (and the
    /// `@@toPrimitive`/`valueOf`/`toString` of a comparator result that is an
    /// object) are the only steps that can park; a synchronous builtin returns
    /// its value in place, so this loop never recurses.
    fn resume_dense_array_sort(
        &mut self,module:&crate::vm::bytecode::BytecodeModule,
        mut state:ArraySortState,mut value:Value,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        use crate::vm::ops_classes::PropOutcome;
        use DenseSortStage as S;
        let mut plan=state.fast.take().ok_or("Array.sort fast path state missing")?;
        loop{
            // DECIDE: make every step that needs no guest code, and name the
            // one call (if any) that does.
            let call=match plan.stage{
                S::Merge=>match plan.next(){
                    DenseNext::Compare(a,b)=>{
                        let comparator=state.comparator.clone()
                            .ok_or("Array.sort comparator missing for merge")?;
                        plan.stage=S::MergeCompare;
                        (comparator,Value::Undefined,vec![a,b])
                    }
                    DenseNext::Done=>{plan.stage=S::Sorted;continue;}
                },
                S::MergeCompare=>{
                    // ES §23.1.3.30.2 step 6: `ToNumber(Call(comparefn, ...))`.
                    // A BigInt is rejected before the coercion, and an object
                    // runs its ordered ToPrimitive first.
                    if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
                        return Err("TypeError: Cannot convert BigInt comparator result".into());
                    }
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
                        plan.conversion_object=Some(value.clone());
                        plan.stage=S::CoerceGet(0);
                        continue;
                    }
                    plan.stage=S::MergeNumber;
                    continue;
                },
                S::MergeNumber=>{
                    let Some(number)=crate::runtime::coercion::primitive_to_number(&value) else{
                        return Err("TypeError: Array.sort comparison is not numeric".into());
                    };
                    plan.place(number?);
                    plan.stage=S::Merge;
                    continue;
                },
                S::CoerceGet(step)=>{
                    if step>2{
                        return Err("TypeError: Cannot convert object to primitive value".into());
                    }
                    let object=plan.conversion_object.clone()
                        .ok_or("Array.sort comparator result missing")?;
                    // ToNumber hints `number`, so the order is
                    // @@toPrimitive("number") then `valueOf` then `toString`.
                    let symbol=crate::runtime::symbol::well_known_symbol("toPrimitive")
                        .ok_or("missing @@toPrimitive")?;
                    let key=match step{
                        0=>Value::Symbol(symbol),
                        1=>Value::String("valueOf".into()),
                        _=>Value::String("toString".into()),
                    };
                    plan.stage=S::CoerceCall(step);
                    match self.vm_get_prop_or_accessor(object,key)?{
                        PropOutcome::Value(v)=>{value=v;continue;}
                        PropOutcome::Getter(f,this)=>(f,this,vec![]),
                    }
                },
                S::CoerceCall(step)=>{
                    if !self.vm_promise_callable(&value){
                        if step==0&&!matches!(value,Value::Undefined|Value::Null){
                            return Err("TypeError: @@toPrimitive must be callable".into());
                        }
                        plan.stage=S::CoerceGet(step+1);
                        continue;
                    }
                    let object=plan.conversion_object.clone()
                        .ok_or("Array.sort comparator result missing")?;
                    let args=if step==0{vec![Value::String("number".into())]}else{vec![]};
                    plan.stage=S::CoerceResult(step);
                    (value.clone(),object,args)
                },
                S::CoerceResult(step)=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
                        if step==0{
                            return Err("TypeError: @@toPrimitive returned an object".into());
                        }
                        plan.stage=S::CoerceGet(step+1);
                        continue;
                    }
                    plan.conversion_object=None;
                    plan.stage=S::MergeNumber;
                    continue;
                },
                S::Sorted=>{
                    // ORDERED: the established write-back. Set/Delete over the
                    // receiver is still fully observable (an inherited setter,
                    // a non-extensible receiver, a comparator that reshaped
                    // its own array), and those stages park for it.
                    state.fast=None;
                    state.sorted=std::mem::take(&mut plan.items);
                    state.stage=ArraySortStage::Write;
                    return self.resume_array_sort(module,state,value);
                }
            };
            // RUN the one guest call the decision named.
            let (callee,this_arg,argv)=call;
            state.fast=Some(plan);
            match self.dense_sort_guest_step(module,state,callee,this_arg,argv)?{
                DenseStep::Value(next,v)=>{
                    state=next;
                    plan=state.fast.take().ok_or("Array.sort fast path state missing")?;
                    value=v;
                }
                DenseStep::Parked=>return Ok(BuiltinOutcome::Pushed),
                DenseStep::Raised(reason)=>return Ok(BuiltinOutcome::Raise(reason)),
            }
        }
    }

    /// One guest call of the fast sort, with `array_sort_call_guest`'s contract:
    /// the plan is parked on the caller frame as an `ArraySort` record (so a
    /// guest closure's value arrives through `resume_array_sort`), and a call
    /// that completes synchronously is returned in place instead of re-entering
    /// this file's loop.
    fn dense_sort_guest_step(
        &mut self,module:&crate::vm::bytecode::BytecodeModule,
        state:ArraySortState,callee:Value,this_arg:Value,argv:Vec<Value>,
    )->Result<DenseStep,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        use crate::vm::ops_classes::CollectionCallback;
        self.frames.last_mut().ok_or("Array.sort fast path missing VM caller frame")?
            .pending_collection.push(CollectionCallback::ArraySort(state));
        match self.call_function_value(module,callee,this_arg,argv){
            Ok(BuiltinOutcome::Direct(v))=>{
                let Some(CollectionCallback::ArraySort(next))=
                    self.frames.last_mut().and_then(|f|f.pending_collection.pop())
                else{return Err("Array.sort fast path continuation missing".into());};
                Ok(DenseStep::Value(next,v))
            }
            Ok(BuiltinOutcome::Pushed)=>Ok(DenseStep::Parked),
            Ok(BuiltinOutcome::Raise(reason))=>Ok(DenseStep::Raised(reason)),
            Err(e)=>Err(e),
        }
    }

    /// Join a proven ordinary own-data Array of primitive elements without
    /// a resumable indexed Get/ToString transition for every slot. This runs
    /// only after the caller has proved the ordinary Array's own length
    /// and converted a primitive separator without guest callbacks. Any hole,
    /// object requiring guest ToPrimitive, Symbol or
    /// other unsupported value returns None to replay the original ordered
    /// continuation. The prefix work is pure and does not invoke guest code.
    ///
    /// A non-null result owns its UTF-16 buffer; no heap reference is kept
    /// while the Value is constructed. This helper is invoked by the
    /// pre-existing direct primitive dispatch, which historically accepted
    /// outputs beyond the resumable path's 8Mi UTF-16-unit safety bound.
    /// Preserve that behavior up to the platform allocation limit.
    pub(crate) fn vm_join_packed_primitive(
        &self,receiver:&Value,len:usize,separator:&[u16],
    )->Option<Result<Value,String>>{
        const MAX_OUTPUT:usize=isize::MAX as usize;
        let Value::Object(o)=receiver else{return None};
        let h=heap_get(&self.heap,*o).ok()?;
        // ONE object resolution and ONE shape lookup for the whole guard set.
        // `is_array` (itself an `obj_flags` resolution), `array_length_override`
        // (a second resolution) and `array_named` (a third, and a bit test that
        // is already on this header) all collapse into reads of the header and
        // interned shape in hand. `is_array` is exactly
        // `get_shape(h.shape_id).flags & FLAG_ARRAY`, and `array_named`
        // returns None whenever the sidecar bit is clear, so the substituted
        // tests are the same tests.
        let shape=self.heap.get_shape(h.shape_id);
        if shape.map(|s|s.flags).unwrap_or(0) & FLAG_ARRAY == 0
            || h.flags & crate::runtime::object::ARRAY_LENGTH_OVERRIDE != 0
            || crate::runtime::object::has_indexed_descriptors(h)
            || (h.flags & crate::runtime::object::ARRAY_NAMED_PROPERTIES != 0
                && self.heap.array_named(*o).is_some())
            || self.heap.indexed_accessors(*o).is_some()
            || h.fields.len()!=len
            || !shape.is_some_and(|s|s.field_names.is_empty())
        {return None;}
        let mut out=Vec::<u16>::new();
        for (index,value) in h.fields.iter().enumerate(){
            if index!=0{
                if separator.len()>MAX_OUTPUT-out.len(){
                    return Some(Err("RangeError: Array.join output allocation bound".into()));
                }
                out.extend_from_slice(separator);
            }
            match value{
                Value::Null|Value::Undefined=>{},
                Value::String(s)=>{
                    // Every valid UTF-8 scalar uses at least as many bytes as
                    // UTF-16 code units (ASCII 1:1; astral 4:2). For ordinary
                    // output budgets, s.len() proves the final bound without
                    // decoding the string twice. Only near the max allocation
                    // bound do we count the exact UTF-16 units.
                    let remaining=MAX_OUTPUT-out.len();
                    if s.len()>remaining && s.encode_utf16().count()>remaining{
                        return Some(Err("RangeError: Array.join output allocation bound".into()));
                    }
                    if s.is_ascii(){
                        // ASCII bytes equal UTF-16 code units; bypass the
                        // UTF-8 char decoder and emit directly.
                        out.extend(s.as_bytes().iter().map(|byte|u16::from(*byte)));
                    }else{
                        // UTF-16's surrogate pairs and combining marks remain
                        // exactly preserved by a single encoding pass.
                        out.extend(s.encode_utf16());
                    }
                },
                Value::Utf16String(units)=>{
                    if units.len()>MAX_OUTPUT-out.len(){
                        return Some(Err("RangeError: Array.join output allocation bound".into()));
                    }
                    out.extend_from_slice(units);
                },
                Value::Int(integer)=>{
                    // Signed Int32 -> ASCII decimal UTF-16 without allocating
                    // a temporary Rust String or a temporary digits vector.
                    // Using unsigned_abs() also handles i32::MIN exactly.
                    let mut n=integer.unsigned_abs();
                    let negative=*integer<0;
                    let mut reversed=[0u16;10];
                    let mut count=0;
                    loop {
                        reversed[count]=b'0' as u16+(n%10) as u16;
                        count+=1;
                        n/=10;
                        if n==0{break;}
                    }
                    let needed=count+usize::from(negative);
                    if needed>MAX_OUTPUT-out.len(){
                        return Some(Err("RangeError: Array.join output allocation bound".into()));
                    }
                    if negative{out.push(b'-' as u16);}
                    out.extend(reversed[..count].iter().rev().copied());
                },
                Value::Bool(value)=>{
                    let units:&[u16]=if *value {
                        &[116,114,117,101] // true
                    }else{
                        &[102,97,108,115,101] // false
                    };
                    if units.len()>MAX_OUTPUT-out.len(){
                        return Some(Err("RangeError: Array.join output allocation bound".into()));
                    }
                    out.extend_from_slice(units);
                },
                Value::Number(_)|Value::Float(_)=>{
                    let rendered=crate::vm::helpers::render(value);
                    let needed=rendered.encode_utf16().count();
                    if needed>MAX_OUTPUT-out.len(){
                        return Some(Err("RangeError: Array.join output allocation bound".into()));
                    }
                    out.extend(rendered.encode_utf16());
                },
                _=>return None,
            }
        }
        Some(Ok(Value::from_utf16_units(out)))
    }

    pub(crate) fn start_array_join(
        &mut self,module:&crate::vm::bytecode::BytecodeModule,
        receiver:Value,argv:Vec<Value>
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        if matches!(receiver,Value::Null|Value::Undefined){
            return Err("TypeError: Cannot convert null or undefined to object".into());
        }
        let receiver=if matches!(receiver,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
            receiver
        }else{self.vm_wrap_primitive(receiver)?};
        // JoinStack (see `array_join_stack`): a cycle contributes the empty
        // string instead of recursing forever, and the nesting depth is bounded
        // well below the Rust stack limit so a pathological structure ends in
        // the same catchable RangeError ordinary guest recursion produces —
        // never a stack overflow / SIGABRT. `MAX_JOIN_DEPTH` is 2048: node
        // (v22.24.0) succeeds up to ~3000 nesting levels and throws
        // `Maximum call stack size exceeded` from ~3200, while the release
        // binary only overflows past ~25000 levels, so this keeps a >10x
        // release margin (and >2x for an unoptimized build).
        const MAX_JOIN_DEPTH:usize=2048;
        let (depth,cyclic)=self.array_join_stack(&receiver);
        if cyclic{return Ok(BuiltinOutcome::Direct(Value::String("".into())));}
        if depth>=MAX_JOIN_DEPTH{
            return Err("RangeError: Maximum call stack size exceeded".into());
        }
        self.resume_array_join(module,ArrayJoinState{
            receiver,
            separator_arg:argv.first().cloned().unwrap_or(Value::Undefined),
            conversion_object:None,
            out:Vec::new(),separator:Vec::new(),len:0,idx:0,
            conversion_target:0,stage:ArrayJoinStage::Start,
        },Value::Undefined)
    }

    fn array_join_call_guest(
        &mut self,module:&crate::vm::bytecode::BytecodeModule,state:ArrayJoinState,
        callee:Value,this_arg:Value,args:Vec<Value>,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        use crate::vm::ops_classes::CollectionCallback;
        self.frames.last_mut().ok_or("Array.join missing VM caller")?
            .pending_collection.push(CollectionCallback::ArrayJoin(state));
        match self.call_function_value(module,callee,this_arg,args){
            Ok(BuiltinOutcome::Direct(v))=>{
                let Some(CollectionCallback::ArrayJoin(next))=
                    self.frames.last_mut().and_then(|f|f.pending_collection.pop())
                else{return Err("Array.join callback state missing".into());};
                self.resume_array_join(module,next,v)
            },
            other=>other,
        }
    }
    pub(crate) fn resume_array_join(
        &mut self,module:&crate::vm::bytecode::BytecodeModule,
        mut state:ArrayJoinState,mut value:Value,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        const MAX_ITER:usize=1<<18;
        const MAX_OUTPUT:usize=1<<23;
        loop{
            match state.stage{
                ArrayJoinStage::Start=>{
                    state.stage=ArrayJoinStage::Length;
                    match self.array_prop_get(&state.receiver.clone(),Value::String("length".into()))?{
                        ArrayPropGet::Value(v)=>{value=v;continue;},
                        ArrayPropGet::Call(f,this,argv)=>return self.array_join_call_guest(module,state,f,this,argv),
                    }
                },
                ArrayJoinStage::Length=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
                        state.conversion_target=2;
                        state.conversion_object=Some(value.clone());
                        state.stage=ArrayJoinStage::CoerceGet(0);continue;
                    }
                    if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
                        return Err("TypeError: Cannot convert BigInt Array.join length".into());
                    }
                    let n=crate::runtime::coercion::primitive_to_number(&value)
                        .ok_or("TypeError: Cannot convert Array.join length to number")??;
                    let len=if n.is_nan()||n<=0.0{0}else{n.trunc().min(9_007_199_254_740_991.0) as usize};
                    // Even length=0 still performs ToString(separator) when
                    // a separator was supplied. Only the indexed Get loop
                    // is skipped. (ES Array.prototype.join, steps 3-7.)
                    if len>MAX_ITER{return Err("RangeError: Array.join length exceeds the supported bound".into());}
                    state.len=len;
                    state.stage=ArrayJoinStage::Separator;continue;
                },
                ArrayJoinStage::Separator=>{
                    let v=state.separator_arg.clone();
                    if matches!(v,Value::Undefined){
                        state.separator=vec![44];
                        state.stage=ArrayJoinStage::Visit;continue;
                    }
                    state.conversion_target=0;
                    if matches!(v,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
                        state.conversion_object=Some(v);
                        state.stage=ArrayJoinStage::CoerceGet(0);
                    }else{
                        value=v;state.stage=ArrayJoinStage::AfterPrimitive;
                    }
                    continue;
                },
                ArrayJoinStage::Visit=>{
                    if state.idx>=state.len{
                        return Ok(BuiltinOutcome::Direct(Value::from_utf16_units(state.out)));
                    }
                    if state.idx>0{
                        if state.out.len()+state.separator.len()>MAX_OUTPUT{
                            return Err("RangeError: Array.join output allocation bound".into());
                        }
                        state.out.extend_from_slice(&state.separator);
                    }
                    let key=Value::String(state.idx.to_string().into());
                    state.stage=ArrayJoinStage::GotElement;
                    match self.array_prop_get(&state.receiver.clone(),key)?{
                        ArrayPropGet::Value(v)=>{value=v;continue;},
                        ArrayPropGet::Call(f,this,argv)=>return self.array_join_call_guest(module,state,f,this,argv),
                    }
                },
                ArrayJoinStage::GotElement=>{
                    if matches!(value,Value::Undefined|Value::Null|Value::TdzSentinel){
                        state.idx+=1;state.stage=ArrayJoinStage::Visit;continue;
                    }
                    state.conversion_target=1;
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
                        state.conversion_object=Some(value.clone());
                        state.stage=ArrayJoinStage::CoerceGet(0);
                    }else{state.stage=ArrayJoinStage::AfterPrimitive;}
                    continue;
                },
                ArrayJoinStage::CoerceGet(step)=>{
                    if step>2{return Err("TypeError: Cannot convert object to primitive value".into());}
                    let object=state.conversion_object.clone().ok_or("Array.join conversion object missing")?;
                    let key=match step{
                        0=>Value::Symbol(crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap()),
                        1=>Value::String(if state.conversion_target==2{"valueOf"}else{"toString"}.into()),
                        _=>Value::String(if state.conversion_target==2{"toString"}else{"valueOf"}.into()),
                    };
                    state.stage=ArrayJoinStage::CoerceCall(step);
                    match self.array_prop_get(&object,key)?{
                        ArrayPropGet::Value(v)=>{value=v;continue;},
                        ArrayPropGet::Call(f,this,argv)=>return self.array_join_call_guest(module,state,f,this,argv),
                    }
                },
                ArrayJoinStage::CoerceCall(step)=>{
                    if !self.vm_promise_callable(&value){
                        if step==0&&!matches!(value,Value::Undefined|Value::Null){
                            return Err("TypeError: @@toPrimitive is not callable".into());
                        }
                        state.stage=ArrayJoinStage::CoerceGet(step+1);continue;
                    }
                    let object=state.conversion_object.clone().ok_or("Array.join conversion object missing")?;
                    let args=if step==0{vec![Value::String(if state.conversion_target==2{"number"}else{"string"}.into())]}else{vec![]};
                    state.stage=ArrayJoinStage::CoerceResult(step);
                    return self.array_join_call_guest(module,state,value,object,args);
                },
                ArrayJoinStage::CoerceResult(step)=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
                        if step==0{return Err("TypeError: @@toPrimitive must return a primitive".into());}
                        state.stage=ArrayJoinStage::CoerceGet(step+1);continue;
                    }
                    state.conversion_object=None;
                    state.stage=ArrayJoinStage::AfterPrimitive;continue;
                },
                ArrayJoinStage::AfterPrimitive=>{
                    if state.conversion_target==2{
                        state.stage=ArrayJoinStage::Length;continue;
                    }
                    let units=match &value{
                        Value::String(s)=>s.encode_utf16().collect::<Vec<_>>(),
                        Value::Utf16String(u)=>u.to_vec(),
                        Value::Int(_)|Value::Number(_)|Value::Float(_)|Value::Bool(_)|Value::Null=>
                            crate::vm::helpers::render(&value).encode_utf16().collect(),
                        Value::Symbol(_)=>return Err(crate::vm::helpers::SYMBOL_TO_STRING_ERROR.into()),
                        _=>return Err("TypeError: Array.join ToString requires primitive".into()),
                    };
                    if state.conversion_target==0{
                        state.separator=units;
                        state.stage=ArrayJoinStage::Visit;
                    }else{
                        if state.out.len()+units.len()>MAX_OUTPUT{
                            return Err("RangeError: Array.join output allocation bound".into());
                        }
                        state.out.extend_from_slice(&units);
                        state.idx+=1;
                        state.stage=ArrayJoinStage::Visit;
                    }
                    continue;
                }
            }
        }
    }

    /// Slow path for Array.prototype.slice. Existing proven dense-array
    /// copying fast paths are selected at dispatch and remain unchanged.
    pub(crate) fn start_array_slice(
        &mut self,module:&crate::vm::bytecode::BytecodeModule,
        receiver:Value,args:Vec<Value>,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        if matches!(receiver,Value::Null|Value::Undefined){
            return Err("TypeError: Cannot convert null or undefined to object".into());
        }
        let receiver=if matches!(receiver,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
            receiver
        }else{self.vm_wrap_primitive(receiver)?};
        // A Proxy receiver is handled by the continuation itself: Length, the
        // ArraySpeciesCreate `constructor`/`@@species` reads and every indexed
        // HasProperty/Get run their traps on the ordinary VM frame stack.
        let state=ArraySliceState{
            receiver,start_arg:args.first().cloned().unwrap_or(Value::Undefined),
            end_arg:args.get(1).cloned().unwrap_or(Value::Undefined),
            conversion_object:None,output:None,
            len:0.0,start:0.0,end:0.0,count:0,cursor:0,output_index:0,
            fresh_output:false,conversion_target:0,stage:ArraySliceStage::Start,
        };
        self.resume_array_slice(module,state,Value::Undefined)
    }

    fn array_slice_call_guest(
        &mut self,module:&crate::vm::bytecode::BytecodeModule,
        state:ArraySliceState,callee:Value,this_arg:Value,args:Vec<Value>,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        use crate::vm::ops_classes::CollectionCallback;
        self.frames.last_mut().ok_or("Array.slice VM caller missing")?
            .pending_collection.push(CollectionCallback::ArraySlice(state));
        match self.call_function_value(module,callee,this_arg,args){
            Ok(BuiltinOutcome::Direct(v))=>{
                let Some(CollectionCallback::ArraySlice(next))=
                    self.frames.last_mut().and_then(|f|f.pending_collection.pop())
                else{return Err("Array.slice callback state missing".into());};
                self.resume_array_slice(module,next,v)
            },
            other=>other,
        }
    }

    pub(crate) fn resume_array_slice(
        &mut self,module:&crate::vm::bytecode::BytecodeModule,
        mut state:ArraySliceState,mut value:Value,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        use crate::vm::ops_classes::{PropOutcome,SetOutcome};
        fn to_number(vm:&Interpreter,value:&Value)->Result<f64,String>{
            if crate::vm::helpers::bigint_digits(&vm.heap,value).is_some(){
                return Err("TypeError: Cannot convert BigInt to number".into());
            }
            crate::runtime::coercion::primitive_to_number(value)
                .ok_or("TypeError: slice argument requires primitive")?
        }
        fn relative(n:f64,len:f64)->f64{
            let n=if n.is_nan(){0.0}else{n.trunc()};
            if n<0.0{(len+n).max(0.0)}else{n.min(len)}
        }
        const MAX_RESULT:usize=1<<18;
        loop{
            match state.stage{
                ArraySliceStage::Start=>{
                    state.stage=ArraySliceStage::Length;
                    match self.array_prop_get(&state.receiver.clone(),Value::String("length".into()))?{
                        ArrayPropGet::Value(v)=>{value=v;continue;},
                        ArrayPropGet::Call(f,this,argv)=>return self.array_slice_call_guest(module,state,f,this,argv),
                    }
                },
                ArraySliceStage::Length=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
                        && crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        state.conversion_target=0;
                        state.conversion_object=Some(value.clone());
                        state.stage=ArraySliceStage::CoerceGet(0);continue;
                    }
                    let n=to_number(self,&value)?;
                    state.len=if n.is_nan()||n<=0.0{0.0}else{n.trunc().min(9_007_199_254_740_991.0)};
                    state.stage=ArraySliceStage::StartArg;value=state.start_arg.clone();continue;
                },
                ArraySliceStage::StartArg=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
                        && crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        state.conversion_target=1;
                        state.conversion_object=Some(value.clone());
                        state.stage=ArraySliceStage::CoerceGet(0);continue;
                    }
                    let n=to_number(self,&value)?;
                    state.start=relative(n,state.len);
                    state.stage=ArraySliceStage::EndArg;value=state.end_arg.clone();continue;
                },
                ArraySliceStage::EndArg=>{
                    if matches!(value,Value::Undefined){
                        state.end=state.len;
                    }else{
                        if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
                            && crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                            state.conversion_target=2;
                            state.conversion_object=Some(value.clone());
                            state.stage=ArraySliceStage::CoerceGet(0);continue;
                        }
                        state.end=relative(to_number(self,&value)?,state.len);
                    }
                    let count=(state.end-state.start).max(0.0);
                    if count>MAX_RESULT as f64{return Err("RangeError: Array.slice large result requires sparse continuation".into());}
                    state.count=count as usize;
                    state.stage=ArraySliceStage::BeginSpecies;continue;
                },
                ArraySliceStage::BeginSpecies=>{
                    // ES ArraySpeciesCreate(O, count): IsArray decides whether
                    // `constructor` is read; a Proxy-wrapped array IS an array,
                    // so the read goes through its `get` trap.
                    if !self.array_is_array(&state.receiver)?{
                        state.output=Some(self.vm_new_array_holes(state.count as i64)?);
                        state.fresh_output=true;
                        state.cursor=0;state.stage=ArraySliceStage::Visit;continue;
                    }
                    state.stage=ArraySliceStage::SpeciesCtor;
                    match self.array_prop_get(&state.receiver.clone(),Value::String("constructor".into()))?{
                        ArrayPropGet::Value(v)=>{value=v;continue;},
                        ArrayPropGet::Call(f,this,argv)=>return self.array_slice_call_guest(module,state,f,this,argv),
                    }
                },
                ArraySliceStage::SpeciesCtor=>{
                    if matches!(value,Value::Undefined){
                        state.stage=ArraySliceStage::SpeciesValue;continue;
                    }
                    if !matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
                        ||crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
                        return Err("TypeError: Array.slice constructor is not an object".into());
                    }
                    let ctor=value.clone();
                    state.stage=ArraySliceStage::SpeciesValue;
                    let key=Value::Symbol(crate::runtime::symbol::well_known_symbol("species").unwrap());
                    match self.array_prop_get(&ctor,key)?{
                        ArrayPropGet::Value(v)=>{
                            value=if self.array_species_is_receiver(&ctor,&v)?{ctor}else{v};
                            continue;
                        }
                        ArrayPropGet::Call(f,this,argv)=>{
                            if Self::array_intrinsic_species(&f){value=ctor;continue;}
                            return self.array_slice_call_guest(module,state,f,this,argv);
                        }
                    }
                },
                ArraySliceStage::SpeciesValue=>{
                    if matches!(value,Value::Undefined|Value::Null)
                       || matches!(&value,Value::BuiltinMethod{method,..} if method=="Array"){
                        state.output=Some(self.vm_new_array_holes(state.count as i64)?);
                        state.fresh_output=true;
                        state.cursor=0;state.stage=ArraySliceStage::Visit;continue;
                    }
                    if !crate::vm::ops_classes::is_constructor_value(&self.heap,&value){
                        return Err("TypeError: Array.slice species is not constructor".into());
                    }
                    state.stage=ArraySliceStage::SpeciesResult;
                    let count=state.count as f64;
                    self.frames.last_mut().ok_or("Array.slice species caller missing")?
                        .pending_collection.push(crate::vm::ops_classes::CollectionCallback::ArraySlice(state));
                    match self.vm_construct_value(module,value.clone(),value,vec![Value::Number(count)])?{
                        BuiltinOutcome::Direct(v)=>{
                            let Some(crate::vm::ops_classes::CollectionCallback::ArraySlice(next))=
                                self.frames.last_mut().and_then(|f|f.pending_collection.pop())
                            else{return Err("Array.slice species resume missing".into());};
                            state=next;value=v;continue;
                        },
                        other=>return Ok(other),
                    }
                },
                ArraySliceStage::SpeciesResult=>{
                    if !matches!(value,Value::Object(_)){
                        return Err("TypeError: Array.slice species did not produce object".into());
                    }
                    state.output=Some(value.clone());
                    state.fresh_output=false;
                    state.cursor=0;state.stage=ArraySliceStage::Visit;continue;
                },
                ArraySliceStage::Visit=>{
                    if state.cursor>=state.count{
                        state.stage=ArraySliceStage::Finish;continue;
                    }
                    let index=state.start+state.cursor as f64;
                    let key=Value::String(format!("{index:.0}").into());
                    // HasProperty(O, Pk): a hole still advances the output index
                    // (`slice` numbers the result by source index), and a Proxy
                    // answers through its `has` trap.
                    match self.array_has_prop(&state.receiver.clone(),key.clone())?{
                        ArrayPropHas::Present(false)=>{
                            state.cursor+=1;state.output_index+=1;continue;
                        }
                        ArrayPropHas::Present(true)=>{}
                        ArrayPropHas::Call(f,this,argv)=>{
                            state.stage=ArraySliceStage::ProxyHas;
                            return self.array_slice_call_guest(module,state,f,this,argv);
                        }
                    }
                    state.stage=ArraySliceStage::Element;
                    match self.array_prop_get(&state.receiver.clone(),key)?{
                        ArrayPropGet::Value(v)=>{value=v;continue;},
                        ArrayPropGet::Call(f,this,argv)=>return self.array_slice_call_guest(module,state,f,this,argv),
                    }
                },
                ArraySliceStage::ProxyHas=>{
                    if !crate::vm::helpers::to_boolean_heap(&self.heap,&value){
                        state.cursor+=1;state.output_index+=1;
                        state.stage=ArraySliceStage::Visit;continue;
                    }
                    let index=state.start+state.cursor as f64;
                    let key=Value::String(format!("{index:.0}").into());
                    state.stage=ArraySliceStage::Element;
                    match self.array_prop_get(&state.receiver.clone(),key)?{
                        ArrayPropGet::Value(v)=>{value=v;continue;},
                        ArrayPropGet::Call(f,this,argv)=>return self.array_slice_call_guest(module,state,f,this,argv),
                    }
                },
                ArraySliceStage::Element=>{
                    let output=state.output.as_ref().ok_or("Array.slice result missing")?.clone();
                    self.array_create_data_unbounded(&output,state.fresh_output,state.output_index as u64,value.clone())?;
                    state.cursor+=1;state.output_index+=1;
                    state.stage=ArraySliceStage::Visit;continue;
                },
                ArraySliceStage::Finish=>{
                    let output=state.output.as_ref().ok_or("Array.slice result missing")?.clone();
                    state.stage=ArraySliceStage::AfterLengthSetter;
                    match self.vm_set_prop_or_accessor(output,Value::String("length".into()),Value::Number(state.count as f64))?{
                        SetOutcome::Done(true)=>continue,
                        SetOutcome::Done(false)=>return Err("TypeError: Array.slice cannot set result length".into()),
                        SetOutcome::Setter(f,this,arg)=>return self.array_slice_call_guest(module,state,f,this,vec![arg]),
                    }
                },
                ArraySliceStage::AfterLengthSetter=>{
                    return Ok(BuiltinOutcome::Direct(state.output.ok_or("Array.slice result missing")?));
                },
                ArraySliceStage::CoerceGet(step)=>{
                    if step>=3{return Err("TypeError: Cannot convert object to primitive".into());}
                    let obj=state.conversion_object.clone().ok_or("slice conversion receiver missing")?;
                    let key=match step{
                        0=>Value::Symbol(crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap()),
                        1=>Value::String("valueOf".into()),
                        _=>Value::String("toString".into()),
                    };
                    state.stage=ArraySliceStage::CoerceCall(step);
                    match self.vm_get_prop_or_accessor(obj,key)?{
                        PropOutcome::Value(v)=>{value=v;continue;},
                        PropOutcome::Getter(f,this)=>return self.array_slice_call_guest(module,state,f,this,vec![]),
                    }
                },
                ArraySliceStage::CoerceCall(step)=>{
                    if !self.vm_promise_callable(&value){
                        if step==0&&!matches!(value,Value::Undefined|Value::Null){
                            return Err("TypeError: @@toPrimitive is not callable".into());
                        }
                        state.stage=ArraySliceStage::CoerceGet(step+1);continue;
                    }
                    let obj=state.conversion_object.clone().ok_or("slice conversion receiver missing")?;
                    state.stage=ArraySliceStage::CoerceResult(step);
                    let argv=if step==0{vec![Value::String("number".into())]}else{vec![]};
                    return self.array_slice_call_guest(module,state,value,obj,argv);
                },
                ArraySliceStage::CoerceResult(step)=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
                        && crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        if step==0{return Err("TypeError: @@toPrimitive returned object".into());}
                        state.stage=ArraySliceStage::CoerceGet(step+1);continue;
                    }
                    state.conversion_object=None;state.stage=ArraySliceStage::AfterPrimitive;continue;
                },
                ArraySliceStage::AfterPrimitive=>{
                    state.stage=match state.conversion_target{
                        0=>ArraySliceStage::Length,
                        1=>ArraySliceStage::StartArg,
                        _=>ArraySliceStage::EndArg,
                    };
                    continue;
                },
            }
        }
    }

    pub(crate) fn start_array_copywithin(
        &mut self,module:&crate::vm::bytecode::BytecodeModule,
        receiver:Value,args:Vec<Value>,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        if matches!(receiver,Value::Null|Value::Undefined){
            return Err("TypeError: Array.copyWithin on nullish receiver".into());
        }
        let receiver=if matches!(receiver,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
            receiver
        }else{self.vm_wrap_primitive(receiver)?};
        // A Proxy on the receiver or its prototype chain observes every
        // indexed HasProperty/Get/Set/Delete; those steps then run the
        // engine's resumable `Reflect.*` (ES §23.1.3.4 order).
        let proxy=self.array_chain_has_proxy(&receiver);
        self.resume_array_copywithin(module,ArrayCopyWithinState{
            receiver,
            target_arg:args.first().cloned().unwrap_or(Value::Undefined),
            start_arg:args.get(1).cloned().unwrap_or(Value::Undefined),
            end_arg:args.get(2).cloned().unwrap_or(Value::Undefined),
            conversion_object:None,len:0,target:0,start:0,end:0,count:0,
            cursor:0,backward:false,proxy,conversion_target:0,
            stage:ArrayCopyWithinStage::Start,
        },Value::Undefined)
    }

    fn array_copywithin_call_guest(
        &mut self,module:&crate::vm::bytecode::BytecodeModule,
        state:ArrayCopyWithinState,callee:Value,this_arg:Value,args:Vec<Value>,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        use crate::vm::ops_classes::CollectionCallback;
        self.frames.last_mut().ok_or("Array.copyWithin VM caller missing")?
            .pending_collection.push(CollectionCallback::ArrayCopyWithin(state));
        match self.call_function_value(module,callee,this_arg,args){
            Ok(BuiltinOutcome::Direct(v))=>{
                let Some(CollectionCallback::ArrayCopyWithin(next))=
                    self.frames.last_mut().and_then(|f|f.pending_collection.pop())
                else{return Err("Array.copyWithin callback state missing".into());};
                self.resume_array_copywithin(module,next,v)
            },
            other=>other,
        }
    }

    pub(crate) fn resume_array_copywithin(
        &mut self,module:&crate::vm::bytecode::BytecodeModule,
        mut state:ArrayCopyWithinState,mut value:Value,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        use crate::vm::ops_classes::{PropOutcome,SetOutcome};
        const MAX_SAFE:u64=9_007_199_254_740_991;
        const MAX_MUTATION:u64=1<<22;
        fn number(vm:&Interpreter,v:&Value)->Result<f64,String>{
            if crate::vm::helpers::bigint_digits(&vm.heap,v).is_some(){
                return Err("TypeError: Cannot convert BigInt to number".into());
            }
            crate::runtime::coercion::primitive_to_number(v)
                .ok_or("TypeError: Array.copyWithin numeric coercion requires primitive")?
        }
        fn relative(len:u64,n:f64)->u64{
            let lenf=len as f64;
            let n=if n.is_nan(){0.0}else{n.trunc()};
            if n<0.0{(lenf+n).max(0.0) as u64}
            else{n.min(lenf) as u64}
        }
        loop{
            match state.stage{
                ArrayCopyWithinStage::Start=>{
                    state.stage=ArrayCopyWithinStage::Length;
                    // LengthOfArrayLike is a Get on the receiver, so a Proxy
                    // on its chain owns the `length` lookup too.
                    if state.proxy{
                        let target=state.receiver.clone();
                        let args=vec![target,Value::String("length".into())];
                        match self.array_copywithin_step(module,&state,"Reflect.get",args)?{
                            ArrayLaneStep::Now(v)=>{value=v;continue;}
                            ArrayLaneStep::Parked=>return Ok(BuiltinOutcome::Pushed),
                            ArrayLaneStep::Thrown(reason)=>
                                return Ok(BuiltinOutcome::Raise(reason)),
                        }
                    }
                    match self.vm_get_until_proxy(state.receiver.clone(),
                            &Value::String("length".into()),state.receiver.clone())?{
                        Ok(PropOutcome::Value(v))=>{value=v;continue;},
                        Ok(PropOutcome::Getter(f,this))=>
                            return self.array_copywithin_call_guest(module,state,f,this,vec![]),
                        Err(_)=>{
                            // A Proxy deeper in the chain: rerun the same read
                            // as the engine's resumable internal method, and
                            // keep this state on that lane.
                            state.proxy=true;
                            let target=state.receiver.clone();
                            let args=vec![target,Value::String("length".into())];
                            match self.array_copywithin_step(module,&state,"Reflect.get",args)?{
                                ArrayLaneStep::Parked=>return Ok(BuiltinOutcome::Pushed),
                                ArrayLaneStep::Thrown(reason)=>
                                    return Ok(BuiltinOutcome::Raise(reason)),
                                ArrayLaneStep::Now(v)=>{value=v;continue;}
                            }
                        }
                    }
                },
                ArrayCopyWithinStage::Length=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
                        && crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        state.conversion_object=Some(value.clone());
                        state.conversion_target=0;
                        state.stage=ArrayCopyWithinStage::CoerceGet(0);
                        continue;
                    }
                    let n=number(self,&value)?;
                    state.len=if n.is_nan()||n<=0.0{0}
                        else{n.trunc().min(MAX_SAFE as f64) as u64};
                    state.stage=ArrayCopyWithinStage::Target;
                    value=state.target_arg.clone();continue;
                },
                ArrayCopyWithinStage::Target=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
                        && crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        state.conversion_object=Some(value.clone());
                        state.conversion_target=1;
                        state.stage=ArrayCopyWithinStage::CoerceGet(0);
                        continue;
                    }
                    state.target=relative(state.len,number(self,&value)?);
                    state.stage=ArrayCopyWithinStage::From;
                    value=state.start_arg.clone();continue;
                },
                ArrayCopyWithinStage::From=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
                        && crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        state.conversion_object=Some(value.clone());
                        state.conversion_target=2;
                        state.stage=ArrayCopyWithinStage::CoerceGet(0);
                        continue;
                    }
                    state.start=relative(state.len,number(self,&value)?);
                    state.stage=ArrayCopyWithinStage::End;
                    value=state.end_arg.clone();continue;
                },
                ArrayCopyWithinStage::End=>{
                    if matches!(value,Value::Undefined){
                        state.end=state.len;
                    }else{
                        if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
                            && crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                            state.conversion_object=Some(value.clone());
                            state.conversion_target=3;
                            state.stage=ArrayCopyWithinStage::CoerceGet(0);
                            continue;
                        }
                        state.end=relative(state.len,number(self,&value)?);
                    }
                    // Compute once, after all observable index coercions.
                    // Subsequent guest mutations of length cannot affect count.
                    state.count=state.end.saturating_sub(state.start)
                        .min(state.len.saturating_sub(state.target));
                    state.backward=state.start<state.target
                        && state.target<state.start.saturating_add(state.count);
                    state.cursor=0;
                    if state.count>MAX_MUTATION {
                        return Err("Array.copyWithin huge mutation requires streaming VM continuation".into());
                    }
                    state.stage=ArrayCopyWithinStage::Visit;continue;
                },
                ArrayCopyWithinStage::Visit=>{
                    if state.cursor>=state.count {
                        return Ok(BuiltinOutcome::Direct(state.receiver));
                    }
                    let offset=if state.backward {state.count-1-state.cursor} else {state.cursor};
                    let from=Value::String((state.start+offset).to_string().into());
                    let to=Value::String((state.target+offset).to_string().into());
                    if state.proxy{
                        // ES §23.1.3.4 step 12.b: HasProperty, then Get of the
                        // source and Set (or Delete) of the destination, each
                        // observed by the receiver's traps exactly once.
                        state.stage=ArrayCopyWithinStage::VisitHas;
                        let target=state.receiver.clone();
                        let args=vec![target,from];
                        match self.array_copywithin_step(module,&state,"Reflect.has",args)?{
                            ArrayLaneStep::Now(v)=>{value=v;continue;}
                            ArrayLaneStep::Parked=>return Ok(BuiltinOutcome::Pushed),
                            ArrayLaneStep::Thrown(reason)=>
                                return Ok(BuiltinOutcome::Raise(reason)),
                        }
                    }
                    // HasProperty / Get / Set are only exact while they stop
                    // at the receiver. The `*_until_proxy` walkers report the
                    // Proxy they reached, so decline there instead of
                    // answering as though its traps had returned "absent" —
                    // which silently dropped the element and produced a wrong
                    // array (node throws a proxy invariant TypeError there).
                    let present=match self.vm_has_prop_until_proxy(state.receiver.clone(),&from)?{
                        Ok(b)=>b,
                        Err(_)=>{
                            state.proxy=true;
                            state.stage=ArrayCopyWithinStage::VisitHas;
                            let target=state.receiver.clone();
                            let args=vec![target,from];
                            match self.array_copywithin_step(module,&state,"Reflect.has",args)?{
                                ArrayLaneStep::Parked=>return Ok(BuiltinOutcome::Pushed),
                                ArrayLaneStep::Thrown(reason)=>
                                    return Ok(BuiltinOutcome::Raise(reason)),
                                ArrayLaneStep::Now(v)=>{value=v;continue;}
                            }
                        }
                    };
                    if !present {
                        // [[Delete]] on an absent own property never consults
                        // the prototype chain (node fires no deleteProperty
                        // trap), so vm_del_prop is exact on this branch.
                        if !self.vm_del_prop(state.receiver.clone(),to)?{
                            return Err("TypeError: Array.copyWithin cannot delete destination".into());
                        }
                        state.cursor+=1;continue;
                    }
                    state.stage=ArrayCopyWithinStage::GotElement;
                    match self.vm_get_until_proxy(state.receiver.clone(),&from,state.receiver.clone())?{
                        Ok(PropOutcome::Value(v))=>{value=v;continue;},
                        Ok(PropOutcome::Getter(f,this))=>
                            return self.array_copywithin_call_guest(module,state,f,this,vec![]),
                        Err(_)=>{
                            state.proxy=true;
                            let target=state.receiver.clone();
                            let args=vec![target,from];
                            match self.array_copywithin_step(module,&state,"Reflect.get",args)?{
                                ArrayLaneStep::Parked=>return Ok(BuiltinOutcome::Pushed),
                                ArrayLaneStep::Thrown(reason)=>
                                    return Ok(BuiltinOutcome::Raise(reason)),
                                ArrayLaneStep::Now(v)=>{value=v;continue;}
                            }
                        }
                    }
                },
                ArrayCopyWithinStage::VisitHas=>{
                    let offset=if state.backward {state.count-1-state.cursor} else {state.cursor};
                    let from=Value::String((state.start+offset).to_string().into());
                    let to=Value::String((state.target+offset).to_string().into());
                    if value!=Value::Bool(true){
                        state.stage=ArrayCopyWithinStage::DeleteResult;
                        let target=state.receiver.clone();
                        let args=vec![target,to];
                        match self.array_copywithin_step(module,&state,"Reflect.deleteProperty",args)?{
                            ArrayLaneStep::Now(v)=>{value=v;continue;}
                            ArrayLaneStep::Parked=>return Ok(BuiltinOutcome::Pushed),
                            ArrayLaneStep::Thrown(reason)=>
                                return Ok(BuiltinOutcome::Raise(reason)),
                        }
                    }
                    state.stage=ArrayCopyWithinStage::GotElement;
                    let target=state.receiver.clone();
                    let args=vec![target,from];
                    match self.array_copywithin_step(module,&state,"Reflect.get",args)?{
                        ArrayLaneStep::Now(v)=>{value=v;continue;}
                        ArrayLaneStep::Parked=>return Ok(BuiltinOutcome::Pushed),
                        ArrayLaneStep::Thrown(reason)=>
                            return Ok(BuiltinOutcome::Raise(reason)),
                    }
                },
                ArrayCopyWithinStage::DeleteResult=>{
                    if value==Value::Bool(false){
                        return Err("TypeError: Array.copyWithin cannot delete destination".into());
                    }
                    state.cursor+=1;
                    state.stage=ArrayCopyWithinStage::Visit;continue;
                },
                ArrayCopyWithinStage::SetResult=>{
                    if value==Value::Bool(false){
                        return Err("TypeError: Array.copyWithin indexed write rejected".into());
                    }
                    state.cursor+=1;
                    state.stage=ArrayCopyWithinStage::Visit;continue;
                },
                ArrayCopyWithinStage::GotElement=>{
                    let offset=if state.backward {state.count-1-state.cursor} else {state.cursor};
                    let key=Value::String((state.target+offset).to_string().into());
                    if state.proxy{
                        state.stage=ArrayCopyWithinStage::SetResult;
                        let target=state.receiver.clone();
                        let args=vec![target,key,value.clone()];
                        match self.array_copywithin_step(module,&state,"Reflect.set",args)?{
                            ArrayLaneStep::Now(v)=>{value=v;continue;}
                            ArrayLaneStep::Parked=>return Ok(BuiltinOutcome::Pushed),
                            ArrayLaneStep::Thrown(reason)=>
                                return Ok(BuiltinOutcome::Raise(reason)),
                        }
                    }
                    // Set(O,P,V,true): getter-only properties MUST reject a
                    // write, even though the ordinary sloppy-mode VM adapter
                    // may report an ignored [[Set]] as successful.
                    if let Value::Object(o)=&state.receiver{
                        let name=(state.target+offset).to_string();
                        let mut cur=Some(*o);
                        for _ in 0..256{
                            let Some(c)=cur else{break;};
                            let h=crate::vm::helpers::heap_get(&self.heap,c)?;
                            let shape=self.heap.get_shape(h.shape_id).ok_or("missing copyWithin shape")?;
                            let getter=shape.field_names.iter().any(|n|
                                crate::vm::ops_classes::slot_matches(n,crate::vm::ops_classes::GETTER_PREFIX,&name));
                            let setter=shape.field_names.iter().any(|n|
                                crate::vm::ops_classes::slot_matches(n,crate::vm::ops_classes::SETTER_PREFIX,&name));
                            if getter&&!setter{
                                return Err("TypeError: Array.copyWithin destination getter-only".into());
                            }
                            if setter||shape.field_names.iter().any(|n|n==&name){break;}
                            cur=crate::vm::helpers::proto_of(h);
                        }
                    }
                    match self.vm_set_until_proxy(state.receiver.clone(),&key,value.clone())?{
                        Ok(SetOutcome::Done(true))=>{state.cursor+=1;state.stage=ArrayCopyWithinStage::Visit;continue;},
                        Ok(SetOutcome::Done(false))=>return Err("TypeError: Array.copyWithin indexed write rejected".into()),
                        Ok(SetOutcome::Setter(f,this,arg))=>{
                            state.stage=ArrayCopyWithinStage::AfterSetter;
                            return self.array_copywithin_call_guest(module,state,f,this,vec![arg]);
                        }
                        Err(_)=>{
                            state.proxy=true;
                            state.stage=ArrayCopyWithinStage::SetResult;
                            let target=state.receiver.clone();
                            let args=vec![target,key,value.clone()];
                            match self.array_copywithin_step(module,&state,"Reflect.set",args)?{
                                ArrayLaneStep::Parked=>return Ok(BuiltinOutcome::Pushed),
                                ArrayLaneStep::Thrown(reason)=>
                                    return Ok(BuiltinOutcome::Raise(reason)),
                                ArrayLaneStep::Now(v)=>{value=v;continue;}
                            }
                        }
                    }
                },
                ArrayCopyWithinStage::AfterSetter=>{
                    state.cursor+=1;state.stage=ArrayCopyWithinStage::Visit;continue;
                },
                ArrayCopyWithinStage::CoerceGet(step)=>{
                    if step>=3{
                        return Err("TypeError: Cannot convert object to primitive".into());
                    }
                    let obj=state.conversion_object.clone().ok_or("copyWithin conversion object missing")?;
                    let key=match step{
                        0=>Value::Symbol(crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap()),
                        1=>Value::String("valueOf".into()),
                        _=>Value::String("toString".into()),
                    };
                    state.stage=ArrayCopyWithinStage::CoerceCall(step);
                    match self.vm_get_prop_or_accessor(obj,key)? {
                        PropOutcome::Value(v)=>{value=v;continue;},
                        PropOutcome::Getter(f,this)=>
                            return self.array_copywithin_call_guest(module,state,f,this,vec![]),
                    }
                },
                ArrayCopyWithinStage::CoerceCall(step)=>{
                    if !self.vm_promise_callable(&value){
                        if step==0&&!matches!(value,Value::Undefined|Value::Null){
                            return Err("TypeError: @@toPrimitive is not callable".into());
                        }
                        state.stage=ArrayCopyWithinStage::CoerceGet(step+1);continue;
                    }
                    let obj=state.conversion_object.clone().ok_or("copyWithin conversion object missing")?;
                    state.stage=ArrayCopyWithinStage::CoerceResult(step);
                    return self.array_copywithin_call_guest(
                        module,state,value,obj,
                        if step==0{vec![Value::String("number".into())]}else{vec![]}
                    );
                },
                ArrayCopyWithinStage::CoerceResult(step)=>{
                    if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
                        && crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        if step==0{return Err("TypeError: @@toPrimitive returned object".into());}
                        state.stage=ArrayCopyWithinStage::CoerceGet(step+1);continue;
                    }
                    state.conversion_object=None;
                    state.stage=ArrayCopyWithinStage::AfterPrimitive;continue;
                },
                ArrayCopyWithinStage::AfterPrimitive=>{
                    state.stage=match state.conversion_target{
                        0=>ArrayCopyWithinStage::Length,
                        1=>ArrayCopyWithinStage::Target,
                        2=>ArrayCopyWithinStage::From,
                        _=>ArrayCopyWithinStage::End,
                    };
                    continue;
                },
            }
        }
    }

    // -----------------------------------------------------------------
    // Resumable Array mutators over a Proxy-observable receiver
    // -----------------------------------------------------------------

    /// `true` when `v` or any object on its prototype chain is a Proxy, so an
    /// indexed `[[HasProperty]]`/`[[Get]]`/`[[Set]]`/`[[Delete]]` can run a
    /// guest trap and the synchronous walker would have to refuse.
    fn array_chain_has_proxy(&self,v:&Value)->bool{
        let Value::Object(start)=v else{return false};
        let mut cur=Some(*start);
        for _ in 0..256{
            let Some(o)=cur else{return false};
            let Ok(h)=heap_get(&self.heap,o) else{return false};
            if h.flags & crate::runtime::object::PROXY_INSTANCE != 0{return true;}
            cur=crate::vm::helpers::proto_of(h);
        }
        false
    }

    /// `true` when the builtin gateway must send this receiver to the
    /// resumable mutator lane. A Proxy receiver always must; a receiver whose
    /// prototype chain carries a Proxy must too (its traps are observable and
    /// the synchronous walker cannot run them). A real Array keeps its dense
    /// fast paths — a Proxy can only observe those through the receiver
    /// itself, which the first test already covers — so the hot kernel path
    /// pays one header read and one shape read and nothing else.
    pub(crate) fn array_mutation_lane_receiver(&self,v:&Value)->bool{
        let Value::Object(o)=v else{return false};
        let Ok(h)=heap_get(&self.heap,*o) else{return false};
        if h.flags & crate::runtime::object::PROXY_INSTANCE != 0{return true;}
        if self.is_array_shape(h.shape_id){
            return false;
        }
        self.array_chain_has_proxy(v)
    }

    /// The lane method set the interpreter's builtin gateway redirects here
    /// when the receiver is a Proxy: every one of these either aborted the
    /// process (`reverse`/`sort`/`copyWithin`) or refused with a `TypeError`
    /// (`push`/`pop`/`shift`/`unshift`) before this lane existed.
    pub(crate) fn array_mutation_lane_method(method:&str)->bool{
        ArrayMutationKind::from_method(method).is_some()
            || matches!(method,"Array.sort"|"Array.copyWithin")
    }

    /// The single entry the builtin gateway uses for a Proxy receiver.
    pub(crate) fn start_array_mutation_lane(&mut self,
        module:&crate::vm::bytecode::BytecodeModule,method:&str,
        receiver:Value,args:Vec<Value>,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        match method{
            "Array.sort"=>self.start_array_sort(module,receiver,args),
            "Array.copyWithin"=>self.start_array_copywithin(module,receiver,args),
            _=>self.start_array_mutation(module,method,receiver,args),
        }
    }

    /// `Array.prototype.push/pop/shift/unshift/reverse`: ES §23.1.3 in its own
    /// order, every internal method parked so the guest trap runs once.
    pub(crate) fn start_array_mutation(&mut self,
        module:&crate::vm::bytecode::BytecodeModule,method:&str,
        receiver:Value,args:Vec<Value>,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        let Some(kind)=ArrayMutationKind::from_method(method) else{
            return Err("InternalError: not an Array mutation lane method".into());
        };
        if matches!(receiver,Value::Null|Value::Undefined){
            // ES §23.1.3.22 step 1: ToObject throws for null/undefined, and
            // node spells it with the method name.
            return Err(format!(
                "TypeError: Array.prototype.{} called on null or undefined",kind.name()));
        }
        let receiver=if matches!(receiver,Value::Object(_)|Value::Closure{..}
            |Value::BuiltinMethod{..}){
            receiver
        }else{self.vm_wrap_primitive(receiver)?};
        let arg_count=args.len() as u64;
        let state=ArrayMutationState{
            kind,receiver,args,
            len:0,arg_count,cursor:0,insert:0,lower:0,
            lower_present:false,upper_present:false,
            lower_value:Value::Undefined,upper_value:Value::Undefined,
            current:Value::Undefined,transfer:Value::Undefined,
            conversion_object:None,
            stage:ArrayMutationStage::Start,
        };
        self.resume_array_mutation(module,state,Value::Undefined)
    }

    /// ONE observable step: the engine's own resumable internal method.
    fn array_mutation_step(&mut self,
        module:&crate::vm::bytecode::BytecodeModule,
        state:&ArrayMutationState,op:&str,args:Vec<Value>,
    )->Result<ArrayLaneStep,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        let caller=self.frames.len().checked_sub(1)
            .ok_or("missing Array mutator caller")?;
        match self.vm_reflect_call(module,op,&args){
            Ok(BuiltinOutcome::Direct(v))=>Ok(ArrayLaneStep::Now(v)),
            Ok(BuiltinOutcome::Raise(reason))=>Ok(ArrayLaneStep::Thrown(reason)),
            Ok(BuiltinOutcome::Pushed)=>{
                let frame=self.frames.get_mut(caller)
                    .ok_or("missing Array mutator frame")?;
                if frame.pending_collection.len()>=128{
                    return Err("RangeError: internal method nesting limit".into());
                }
                frame.pending_collection.push(
                    crate::vm::ops_classes::CollectionCallback::ArrayMutation(state.clone()));
                Ok(ArrayLaneStep::Parked)
            }
            Err(e)=>Err(e),
        }
    }

    /// ONE observable step of the `sort` lane (same contract as
    /// `array_mutation_step`, parking an `ArraySort` record).
    fn array_sort_step(&mut self,
        module:&crate::vm::bytecode::BytecodeModule,
        state:&ArraySortState,op:&str,args:Vec<Value>,
    )->Result<ArrayLaneStep,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        let caller=self.frames.len().checked_sub(1)
            .ok_or("missing Array.sort caller")?;
        match self.vm_reflect_call(module,op,&args){
            Ok(BuiltinOutcome::Direct(v))=>Ok(ArrayLaneStep::Now(v)),
            Ok(BuiltinOutcome::Raise(reason))=>Ok(ArrayLaneStep::Thrown(reason)),
            Ok(BuiltinOutcome::Pushed)=>{
                let frame=self.frames.get_mut(caller)
                    .ok_or("missing Array.sort frame")?;
                if frame.pending_collection.len()>=128{
                    return Err("RangeError: internal method nesting limit".into());
                }
                frame.pending_collection.push(
                    crate::vm::ops_classes::CollectionCallback::ArraySort(state.clone()));
                Ok(ArrayLaneStep::Parked)
            }
            Err(e)=>Err(e),
        }
    }

    /// ONE observable step of the `copyWithin` lane (same contract as
    /// `array_mutation_step`, parking an `ArrayCopyWithin` record).
    fn array_copywithin_step(&mut self,
        module:&crate::vm::bytecode::BytecodeModule,
        state:&ArrayCopyWithinState,op:&str,args:Vec<Value>,
    )->Result<ArrayLaneStep,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        let caller=self.frames.len().checked_sub(1)
            .ok_or("missing Array.copyWithin caller")?;
        match self.vm_reflect_call(module,op,&args){
            Ok(BuiltinOutcome::Direct(v))=>Ok(ArrayLaneStep::Now(v)),
            Ok(BuiltinOutcome::Raise(reason))=>Ok(ArrayLaneStep::Thrown(reason)),
            Ok(BuiltinOutcome::Pushed)=>{
                let frame=self.frames.get_mut(caller)
                    .ok_or("missing Array.copyWithin frame")?;
                if frame.pending_collection.len()>=128{
                    return Err("RangeError: internal method nesting limit".into());
                }
                frame.pending_collection.push(
                    crate::vm::ops_classes::CollectionCallback::ArrayCopyWithin(state.clone()));
                Ok(ArrayLaneStep::Parked)
            }
            Err(e)=>Err(e),
        }
    }

    /// Park `state` and run `f` (the engine's `ToNumber` builtin) so an
    /// object-valued operand runs its guest `@@toPrimitive`/`valueOf`.
    fn array_mutation_convert(&mut self,module:&crate::vm::bytecode::BytecodeModule,
        state:ArrayMutationState,value:Value,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        let caller=self.frames.len().checked_sub(1)
            .ok_or("missing Array mutator caller")?;
        let f=Value::BuiltinMethod{
            receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into(),
        };
        let frame=self.frames.get_mut(caller).ok_or("missing Array mutator frame")?;
        if frame.pending_collection.len()>=128{
            return Err("RangeError: internal method nesting limit".into());
        }
        frame.pending_collection.push(
            crate::vm::ops_classes::CollectionCallback::ArrayMutation(state));
        match self.call_function_value(module,f,Value::Undefined,vec![value]){
            Ok(BuiltinOutcome::Direct(v))=>{
                let Some(crate::vm::ops_classes::CollectionCallback::ArrayMutation(next))=
                    self.frames.last_mut().and_then(|fr|fr.pending_collection.pop())
                else{return Err("Array mutator conversion state missing".into());};
                self.resume_array_mutation(module,next,v)
            }
            other=>other,
        }
    }

    /// The spec `ToLength` of an already-primitive `length`.
    fn array_mutation_to_length(&self,value:&Value)->Result<u64,String>{
        if crate::vm::helpers::bigint_digits(&self.heap,value).is_some(){
            return Err("TypeError: Cannot convert a BigInt to a number".into());
        }
        let n=crate::runtime::coercion::primitive_to_number(value)
            .ok_or("TypeError: Array length coercion requires a primitive")??;
        Ok(if n.is_nan()||n<=0.0{0}
            else{n.trunc().min(9_007_199_254_740_991.0) as u64})
    }

    /// The drive of a parked `push`/`pop`/`shift`/`unshift`/`reverse`.
    pub(crate) fn resume_array_mutation(&mut self,
        module:&crate::vm::bytecode::BytecodeModule,
        mut state:ArrayMutationState,mut value:Value,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        macro_rules! step{
            ($op:expr,$args:expr)=>{
                match self.array_mutation_step(module,&state,$op,$args)?{
                    ArrayLaneStep::Now(v)=>v,
                    ArrayLaneStep::Parked=>return Ok(BuiltinOutcome::Pushed),
                    ArrayLaneStep::Thrown(reason)=>
                        return Ok(BuiltinOutcome::Raise(reason)),
                }
            };
        }
        const MAX_SAFE:u64=9_007_199_254_740_991;
        const MAX_MUTATION:u64=1<<22;
        fn key(i:u64)->Value{Value::String(i.to_string().into())}
        fn count(i:u64)->Value{crate::vm::helpers::int_or_float(i as i64)}
        fn length_key()->Value{Value::String("length".into())}
        fn rejected(what:&str)->String{format!("TypeError: {what}")}
        /// How many observable per-element steps the algorithm would run. A
        /// sequence longer than `MAX_MUTATION` cannot be driven element by
        /// element through parked guest traps without unbounded state, so the
        /// prologue refuses it (catchably) BEFORE the first write.
        fn array_mutation_too_large(kind:ArrayMutationKind,len:u64,args:u64)->bool{
            let steps=match kind{
                ArrayMutationKind::Push=>args,
                ArrayMutationKind::Pop=>1,
                ArrayMutationKind::Shift=>len,
                ArrayMutationKind::Unshift=>len.saturating_add(args),
                ArrayMutationKind::Reverse=>len/2,
            };
            steps>MAX_MUTATION
        }
        loop{
            match state.stage{
                ArrayMutationStage::Start=>{
                    // LengthOfArrayLike step 1: Get(O, "length").
                    state.stage=ArrayMutationStage::Length;
                    let receiver=state.receiver.clone();
                    value=step!("Reflect.get",vec![receiver,length_key()]);
                    continue;
                }
                ArrayMutationStage::Length=>{
                    if self.reflect_object(&value)
                        && crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        // ToLength is observably ToNumber here: park on the
                        // engine's own conversion so `valueOf` runs once.
                        state.conversion_object=Some(value.clone());
                        state.stage=ArrayMutationStage::LengthNumber;
                        return self.array_mutation_convert(module,state,value);
                    }
                    let len=self.array_mutation_to_length(&value)?;
                    state.conversion_object=None;
                    state.len=len;
                    // The `2^53-1` guards run AFTER LengthOfArrayLike, exactly
                    // as ES §23.1.3.22/.31 order them.
                    if matches!(state.kind,ArrayMutationKind::Push|ArrayMutationKind::Unshift){
                        // ES step 3 of .push/.unshift: the sum must stay inside
                        // the safe-integer range.
                        if state.arg_count>MAX_SAFE-len{
                            return Err(rejected("Invalid array length"));
                        }
                    }
                    if array_mutation_too_large(state.kind,len,state.arg_count){
                        // A per-element guest step sequence this long cannot be
                        // parked without unbounded state. Refuse catchably and
                        // BEFORE performing any write (never a partial mutation).
                        return Err(rejected(
                            "Array mutator receiver too large for the resumable Proxy lane"));
                    }
                    match state.kind{
                        ArrayMutationKind::Push=>state.stage=ArrayMutationStage::Push,
                        ArrayMutationKind::Pop=>state.stage=ArrayMutationStage::Pop,
                        ArrayMutationKind::Shift=>state.stage=ArrayMutationStage::Shift,
                        ArrayMutationKind::Unshift=>state.stage=ArrayMutationStage::Unshift,
                        ArrayMutationKind::Reverse=>state.stage=ArrayMutationStage::Reverse,
                    }
                    continue;
                }
                ArrayMutationStage::LengthNumber=>{
                    // The conversion builtin answered; ToLength of a number.
                    state.conversion_object=None;
                    let len=self.array_mutation_to_length(&value)?;
                    state.len=len;
                    if matches!(state.kind,ArrayMutationKind::Push|ArrayMutationKind::Unshift){
                        // ES step 3 of .push/.unshift: the sum must stay inside
                        // the safe-integer range.
                        if state.arg_count>MAX_SAFE-len{
                            return Err(rejected("Invalid array length"));
                        }
                    }
                    if array_mutation_too_large(state.kind,len,state.arg_count){
                        // A per-element guest step sequence this long cannot be
                        // parked without unbounded state. Refuse catchably and
                        // BEFORE performing any write (never a partial mutation).
                        return Err(rejected(
                            "Array mutator receiver too large for the resumable Proxy lane"));
                    }
                    match state.kind{
                        ArrayMutationKind::Push=>state.stage=ArrayMutationStage::Push,
                        ArrayMutationKind::Pop=>state.stage=ArrayMutationStage::Pop,
                        ArrayMutationKind::Shift=>state.stage=ArrayMutationStage::Shift,
                        ArrayMutationKind::Unshift=>state.stage=ArrayMutationStage::Unshift,
                        ArrayMutationKind::Reverse=>state.stage=ArrayMutationStage::Reverse,
                    }
                    continue;
                }

                // ---- push (ES §23.1.3.22) -------------------------------
                ArrayMutationStage::Push=>{
                    if state.cursor>=state.arg_count{
                        state.stage=ArrayMutationStage::PushLength;
                        let receiver=state.receiver.clone();
                        let n=count(state.len+state.arg_count);
                        value=step!("Reflect.set",vec![receiver,length_key(),n]);
                        continue;
                    }
                    let item=state.args[state.cursor as usize].clone();
                    let receiver=state.receiver.clone();
                    let k=key(state.len+state.cursor);
                    state.stage=ArrayMutationStage::PushSet;
                    value=step!("Reflect.set",vec![receiver,k,item]);
                    continue;
                }
                ArrayMutationStage::PushSet=>{
                    if value==Value::Bool(false){
                        return Err(rejected("Cannot add property to a Proxy Array receiver"));
                    }
                    state.cursor+=1;
                    state.stage=ArrayMutationStage::Push;
                    continue;
                }
                ArrayMutationStage::PushLength=>{
                    if value==Value::Bool(false){
                        return Err(rejected("Cannot assign to read only property 'length'"));
                    }
                    return Ok(BuiltinOutcome::Direct(count(state.len+state.arg_count)));
                }

                // ---- pop (ES §23.1.3.20) --------------------------------
                ArrayMutationStage::Pop=>{
                    if state.len==0{
                        state.stage=ArrayMutationStage::PopLength;
                        let receiver=state.receiver.clone();
                        value=step!("Reflect.set",vec![receiver,length_key(),count(0)]);
                        continue;
                    }
                    let receiver=state.receiver.clone();
                    let k=key(state.len-1);
                    state.stage=ArrayMutationStage::PopGet;
                    value=step!("Reflect.get",vec![receiver,k]);
                    continue;
                }
                ArrayMutationStage::PopGet=>{
                    state.current=value.clone();
                    let receiver=state.receiver.clone();
                    let k=key(state.len-1);
                    state.stage=ArrayMutationStage::PopDelete;
                    value=step!("Reflect.deleteProperty",vec![receiver,k]);
                    continue;
                }
                ArrayMutationStage::PopDelete=>{
                    if value==Value::Bool(false){
                        return Err(rejected(
                            "Cannot delete property of a Proxy Array receiver"));
                    }
                    state.stage=ArrayMutationStage::PopLength;
                    let receiver=state.receiver.clone();
                    let n=count(state.len-1);
                    value=step!("Reflect.set",vec![receiver,length_key(),n]);
                    continue;
                }
                ArrayMutationStage::PopLength=>{
                    if value==Value::Bool(false){
                        return Err(rejected("Cannot assign to read only property 'length'"));
                    }
                    if state.len==0{return Ok(BuiltinOutcome::Direct(Value::Undefined));}
                    return Ok(BuiltinOutcome::Direct(state.current.clone()));
                }

                // ---- shift (ES §23.1.3.24) ------------------------------
                ArrayMutationStage::Shift=>{
                    if state.len==0{
                        state.stage=ArrayMutationStage::ShiftLength;
                        let receiver=state.receiver.clone();
                        value=step!("Reflect.set",vec![receiver,length_key(),count(0)]);
                        continue;
                    }
                    state.stage=ArrayMutationStage::ShiftFirst;
                    let receiver=state.receiver.clone();
                    value=step!("Reflect.get",vec![receiver,key(0)]);
                    continue;
                }
                ArrayMutationStage::ShiftFirst=>{
                    state.current=value.clone();
                    state.cursor=1;
                    state.stage=ArrayMutationStage::ShiftHas;
                    continue;
                }
                ArrayMutationStage::ShiftHas=>{
                    let receiver=state.receiver.clone();
                    if state.cursor>=state.len{
                        // ES §23.1.3.24 step 8: DeletePropertyOrThrow(O,
                        // ToString(len-1)) — issued exactly once, and the
                        // resume stage below consumes its answer.
                        state.stage=ArrayMutationStage::ShiftTailDeleteRes;
                        value=step!("Reflect.deleteProperty",vec![receiver,key(state.len-1)]);
                        continue;
                    }
                    state.stage=ArrayMutationStage::ShiftHasRes;
                    let k=key(state.cursor);
                    value=step!("Reflect.has",vec![receiver,k]);
                    continue;
                }
                ArrayMutationStage::ShiftHasRes=>{
                    let receiver=state.receiver.clone();
                    if value==Value::Bool(true){
                        state.stage=ArrayMutationStage::ShiftGetRes;
                        let k=key(state.cursor);
                        value=step!("Reflect.get",vec![receiver,k]);
                        continue;
                    }
                    state.stage=ArrayMutationStage::ShiftDeleteRes;
                    let k=key(state.cursor-1);
                    value=step!("Reflect.deleteProperty",vec![receiver,k]);
                    continue;
                }
                ArrayMutationStage::ShiftGetRes=>{
                    // `current` still holds the element shift returns; the
                    // element being moved lives in `transfer`.
                    state.transfer=value.clone();
                    state.stage=ArrayMutationStage::ShiftSetRes;
                    let receiver=state.receiver.clone();
                    let k=key(state.cursor-1);
                    value=step!("Reflect.set",vec![receiver,k,state.transfer.clone()]);
                    continue;
                }
                ArrayMutationStage::ShiftSetRes=>{
                    if value==Value::Bool(false){
                        return Err(rejected("Cannot set property of a Proxy Array receiver"));
                    }
                    state.cursor+=1;
                    state.stage=ArrayMutationStage::ShiftHas;
                    continue;
                }
                ArrayMutationStage::ShiftDeleteRes=>{
                    if value==Value::Bool(false){
                        return Err(rejected(
                            "Cannot delete property of a Proxy Array receiver"));
                    }
                    state.cursor+=1;
                    state.stage=ArrayMutationStage::ShiftHas;
                    continue;
                }
                ArrayMutationStage::ShiftTailDeleteRes=>{
                    if value==Value::Bool(false){
                        return Err(rejected(
                            "Cannot delete property of a Proxy Array receiver"));
                    }
                    state.stage=ArrayMutationStage::ShiftLength;
                    let receiver=state.receiver.clone();
                    let n=count(state.len-1);
                    value=step!("Reflect.set",vec![receiver,length_key(),n]);
                    continue;
                }
                ArrayMutationStage::ShiftLength=>{
                    if value==Value::Bool(false){
                        return Err(rejected("Cannot assign to read only property 'length'"));
                    }
                    return Ok(BuiltinOutcome::Direct(state.current.clone()));
                }

                // ---- unshift (ES §23.1.3.31) ----------------------------
                ArrayMutationStage::Unshift=>{
                    if state.arg_count==0{
                        state.stage=ArrayMutationStage::UnshiftLength;
                        let receiver=state.receiver.clone();
                        let n=count(state.len);
                        value=step!("Reflect.set",vec![receiver,length_key(),n]);
                        continue;
                    }
                    state.cursor=state.len;
                    state.insert=0;
                    state.stage=ArrayMutationStage::UnshiftHas;
                    continue;
                }
                ArrayMutationStage::UnshiftHas=>{
                    let receiver=state.receiver.clone();
                    if state.cursor==0{
                        state.insert=0;
                        state.stage=ArrayMutationStage::UnshiftInsert;
                        continue;
                    }
                    state.stage=ArrayMutationStage::UnshiftHasRes;
                    let k=key(state.cursor-1);
                    value=step!("Reflect.has",vec![receiver,k]);
                    continue;
                }
                ArrayMutationStage::UnshiftHasRes=>{
                    let receiver=state.receiver.clone();
                    if value==Value::Bool(true){
                        state.stage=ArrayMutationStage::UnshiftGetRes;
                        let k=key(state.cursor-1);
                        value=step!("Reflect.get",vec![receiver,k]);
                        continue;
                    }
                    state.stage=ArrayMutationStage::UnshiftDeleteRes;
                    let k=key(state.cursor-1+state.arg_count);
                    value=step!("Reflect.deleteProperty",vec![receiver,k]);
                    continue;
                }
                ArrayMutationStage::UnshiftGetRes=>{
                    state.transfer=value.clone();
                    state.stage=ArrayMutationStage::UnshiftSetRes;
                    let receiver=state.receiver.clone();
                    let k=key(state.cursor-1+state.arg_count);
                    value=step!("Reflect.set",vec![receiver,k,state.transfer.clone()]);
                    continue;
                }
                ArrayMutationStage::UnshiftSetRes=>{
                    if value==Value::Bool(false){
                        return Err(rejected("Cannot set property of a Proxy Array receiver"));
                    }
                    state.cursor-=1;
                    state.stage=ArrayMutationStage::UnshiftHas;
                    continue;
                }
                ArrayMutationStage::UnshiftDeleteRes=>{
                    if value==Value::Bool(false){
                        return Err(rejected(
                            "Cannot delete property of a Proxy Array receiver"));
                    }
                    state.cursor-=1;
                    state.stage=ArrayMutationStage::UnshiftHas;
                    continue;
                }
                ArrayMutationStage::UnshiftInsert=>{
                    if state.insert>=state.arg_count{
                        state.stage=ArrayMutationStage::UnshiftLength;
                        let receiver=state.receiver.clone();
                        let n=count(state.len+state.arg_count);
                        value=step!("Reflect.set",vec![receiver,length_key(),n]);
                        continue;
                    }
                    let item=state.args[state.insert as usize].clone();
                    let receiver=state.receiver.clone();
                    let k=key(state.insert);
                    state.stage=ArrayMutationStage::UnshiftInsertRes;
                    value=step!("Reflect.set",vec![receiver,k,item]);
                    continue;
                }
                ArrayMutationStage::UnshiftInsertRes=>{
                    if value==Value::Bool(false){
                        return Err(rejected("Cannot add property to a Proxy Array receiver"));
                    }
                    state.insert+=1;
                    state.stage=ArrayMutationStage::UnshiftInsert;
                    continue;
                }
                ArrayMutationStage::UnshiftLength=>{
                    if value==Value::Bool(false){
                        return Err(rejected("Cannot assign to read only property 'length'"));
                    }
                    return Ok(BuiltinOutcome::Direct(count(state.len+state.arg_count)));
                }

                // ---- reverse (ES §23.1.3.26) ----------------------------
                ArrayMutationStage::Reverse=>{
                    // `lower < upper` with `upper = len - 1 - lower`.
                    if state.len==0 || state.lower.saturating_mul(2)>=state.len.saturating_sub(1){
                        return Ok(BuiltinOutcome::Direct(state.receiver.clone()));
                    }
                    if state.len>MAX_MUTATION{
                        return Err(rejected(
                            "Array mutator receiver too large for the resumable Proxy lane"));
                    }
                    state.stage=ArrayMutationStage::ReverseHasLower;
                    let receiver=state.receiver.clone();
                    let k=key(state.lower);
                    value=step!("Reflect.has",vec![receiver,k]);
                    continue;
                }
                ArrayMutationStage::ReverseHasLower=>{
                    state.lower_present=value==Value::Bool(true);
                    let receiver=state.receiver.clone();
                    if state.lower_present{
                        state.stage=ArrayMutationStage::ReverseGetLower;
                        let k=key(state.lower);
                        value=step!("Reflect.get",vec![receiver,k]);
                        continue;
                    }
                    state.stage=ArrayMutationStage::ReverseHasUpper;
                    let k=key(state.len-1-state.lower);
                    value=step!("Reflect.has",vec![receiver,k]);
                    continue;
                }
                ArrayMutationStage::ReverseGetLower=>{
                    state.lower_value=value.clone();
                    state.stage=ArrayMutationStage::ReverseHasUpper;
                    let receiver=state.receiver.clone();
                    let k=key(state.len-1-state.lower);
                    value=step!("Reflect.has",vec![receiver,k]);
                    continue;
                }
                ArrayMutationStage::ReverseHasUpper=>{
                    state.upper_present=value==Value::Bool(true);
                    let receiver=state.receiver.clone();
                    if state.upper_present{
                        state.stage=ArrayMutationStage::ReverseGetUpper;
                        let k=key(state.len-1-state.lower);
                        value=step!("Reflect.get",vec![receiver,k]);
                        continue;
                    }
                    if state.lower_present{
                        // ES §23.1.3.26 step 6.e: lowerExists && !upperExists
                        // -> DeletePropertyOrThrow(O, lowerP), then
                        // Set(O, upperP, lowerValue, true).
                        state.stage=ArrayMutationStage::ReverseDeleteLower;
                        let k=key(state.lower);
                        value=step!("Reflect.deleteProperty",vec![receiver,k]);
                        continue;
                    }
                    // Both are absent: step 6.f performs NO property operation.
                    state.lower+=1;
                    state.stage=ArrayMutationStage::Reverse;
                    continue;
                }
                ArrayMutationStage::ReverseGetUpper=>{
                    // Both step 6.c and step 6.d begin with
                    // Set(O, lowerP, upperValue, true); the resumed stage
                    // picks the second operation from `lower_present`.
                    state.upper_value=value.clone();
                    state.stage=ArrayMutationStage::ReverseSetLower;
                    let receiver=state.receiver.clone();
                    let k=key(state.lower);
                    value=step!("Reflect.set",vec![receiver,k,state.upper_value.clone()]);
                    continue;
                }
                ArrayMutationStage::ReverseSetLower=>{
                    if value==Value::Bool(false){
                        return Err(rejected("Cannot set property of a Proxy Array receiver"));
                    }
                    let receiver=state.receiver.clone();
                    let k=key(state.len-1-state.lower);
                    if state.lower_present{
                        // Step 6.c: Set(O, upperP, lowerValue, true).
                        state.stage=ArrayMutationStage::ReverseSetUpper;
                        value=step!("Reflect.set",vec![receiver,k,state.lower_value.clone()]);
                        continue;
                    }
                    // Step 6.d: DeletePropertyOrThrow(O, upperP).
                    state.stage=ArrayMutationStage::ReverseDeleteUpper;
                    value=step!("Reflect.deleteProperty",vec![receiver,k]);
                    continue;
                }
                ArrayMutationStage::ReverseSetUpper=>{
                    if value==Value::Bool(false){
                        return Err(rejected("Cannot set property of a Proxy Array receiver"));
                    }
                    state.lower+=1;
                    state.stage=ArrayMutationStage::Reverse;
                    continue;
                }
                ArrayMutationStage::ReverseDeleteUpper=>{
                    if value==Value::Bool(false){
                        return Err(rejected(
                            "Cannot delete property of a Proxy Array receiver"));
                    }
                    state.lower+=1;
                    state.stage=ArrayMutationStage::Reverse;
                    continue;
                }
                ArrayMutationStage::ReverseDeleteLower=>{
                    if value==Value::Bool(false){
                        return Err(rejected(
                            "Cannot delete property of a Proxy Array receiver"));
                    }
                    state.stage=ArrayMutationStage::ReverseSetUpperOnly;
                    let receiver=state.receiver.clone();
                    let k=key(state.len-1-state.lower);
                    value=step!("Reflect.set",vec![receiver,k,state.lower_value.clone()]);
                    continue;
                }
                ArrayMutationStage::ReverseSetUpperOnly=>{
                    if value==Value::Bool(false){
                        return Err(rejected("Cannot add property to a Proxy Array receiver"));
                    }
                    state.lower+=1;
                    state.stage=ArrayMutationStage::Reverse;
                    continue;
                }
            }
        }
    }

    /// Default Array.sort fast path: only dense own primitive elements with
    /// no indexed descriptors. String conversion cannot execute guest code
    /// here. Anything requiring callback/accessor/prototype behavior must
    /// use the future generic continuation implementation, never a stub.
    pub fn vm_array_sort_default(&mut self,arr:Value,args:&[Value])->Result<Value,String>{
        if args.first().is_some_and(|v|!matches!(v,Value::Undefined)){
            return Err("Array.sort comparator continuation unavailable (clean refusal)".into());
        }
        let Value::Object(o)=arr else{return Err("TypeError: Array.sort on non-array (clean refusal)".into());};
        if obj_flags(&self.heap,o)?&FLAG_ARRAY==0{
            return Err("Array.sort generic receiver unavailable (clean refusal)".into());
        }
        // A front gap is materialized here: the sort below reads the backing
        // store as a slice and refuses an overridden length, so a shifted array
        // would otherwise take the clean-refusal path instead of sorting.
        self.array_head_flush(o)?;
        let h=heap_get(&self.heap,o)?;
        let shape=self.heap.get_shape(h.shape_id).ok_or("Array.sort missing shape")?;
        // O(1) exact form of "any attribute row for this receiver"; the scan it
        // replaces was O(rows ever recorded) on every default sort.
        let attr_rows=if arrays_attr_scan_legacy(){
            self.property_attrs.keys().any(|(id,_)|*id==o.0)
        }else{
            self.property_attrs.has_rows_for(o.0)
        };
        if self.heap.array_length_override(o).is_some() || !shape.field_names.is_empty()||!crate::runtime::object::is_extensible(h)||attr_rows{
            return Err("Array.sort custom descriptors unavailable (clean refusal)".into());
        }
        let mut items=Vec::with_capacity(h.fields.len());
        for v in &h.fields{
            // Sort strings by UTF-16 code units, not UTF-8 bytes. Undefined
            // sorts last; holes and objects require the generic path.
            let key=match v{
                Value::String(s)=>Some(s.encode_utf16().collect::<Vec<_>>()),
                Value::Utf16String(u)=>Some(u.to_vec()),
                Value::Undefined=>None,
                Value::Int(_)|Value::Float(_)|Value::Number(_)|Value::Bool(_)|Value::Null=>
                    Some(crate::vm::helpers::render(v).encode_utf16().collect()),
                _=>return Err("Array.sort effectful or hole element unavailable (clean refusal)".into()),
            };
            items.push((key,v.clone()));
        }
        items.sort_by(|(a,_),(b,_)|match(a,b){
            (Some(x),Some(y))=>x.cmp(y),
            (None,Some(_))=>std::cmp::Ordering::Greater,
            (Some(_),None)=>std::cmp::Ordering::Less,
            (None,None)=>std::cmp::Ordering::Equal,
        });
        heap_get_mut(&mut self.heap,o)?.fields=items.into_iter().map(|(_,v)|v).collect();
        Ok(Value::Object(o))
    }


}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::interpreter::Value;
    use crate::vm::interpreter::Interpreter;

    fn make_interpreter() -> Interpreter {
        Interpreter::new()
    }

    fn make_array(vm: &mut Interpreter, elements: Vec<Value>) -> Value {
        let array_shape = vm.array_shape();
        let arr = vm.heap.allocate(array_shape, elements.len());
        {
            let h = vm.heap.get_mut(arr);
            for (i, elem) in elements.into_iter().enumerate() {
                h.fields[i] = elem;
            }
        }
        Value::Object(arr)
    }

    #[test]
    fn test_array_push_pop() {
        let mut vm = make_interpreter();
        let arr = make_array(&mut vm, vec![Value::Int(1), Value::Int(2)]);
        
        // Push
        let new_len = vm.vm_array_push_multi(arr.clone(), vec![Value::Int(3), Value::Int(4)]).unwrap();
        assert_eq!(new_len, Value::Int(4));
        
        // Pop
        let popped = vm.vm_array_pop(arr.clone()).unwrap();
        assert_eq!(popped, Value::Int(4));
        
        let popped = vm.vm_array_pop(arr.clone()).unwrap();
        assert_eq!(popped, Value::Int(3));
        
        let popped = vm.vm_array_pop(arr.clone()).unwrap();
        assert_eq!(popped, Value::Int(2));
        
        let popped = vm.vm_array_pop(arr.clone()).unwrap();
        assert_eq!(popped, Value::Int(1));
        
        // Pop from empty
        let popped = vm.vm_array_pop(arr).unwrap();
        assert_eq!(popped, Value::Undefined);
    }

    #[test]
    fn agent2_dense_elements_read_and_bulk_append() {
        let mut vm = make_interpreter();
        let arr = make_array(&mut vm, vec![Value::Int(1), Value::Int(2)]);
        assert_eq!(
            vm.vm_array_push_multi(arr.clone(), vec![]).unwrap(),
            Value::Int(2)
        );
        assert_eq!(
            vm.vm_array_push_multi(
                arr.clone(),
                vec![Value::Int(3), Value::Int(4), Value::Int(5)]
            ).unwrap(),
            Value::Int(5)
        );
        for (index, expected) in [1, 2, 3, 4, 5].iter().enumerate() {
            assert_eq!(
                vm.vm_get_elem(arr.clone(), Value::Int(index as i32)).unwrap(),
                Value::Int(*expected)
            );
        }
        assert_eq!(vm.vm_get_elem(arr, Value::Int(5)).unwrap(), Value::Undefined);
        // Indexed lookup on an ordinary object must still fall through to
        // canonical property semantics rather than reading Array storage.
        let plain = vm.vm_new_object().unwrap();
        vm.vm_set_prop(plain.clone(), Value::Int(1), Value::Int(71)).unwrap();
        assert_eq!(vm.vm_get_elem(plain, Value::Int(1)).unwrap(), Value::Int(71));
    }

    #[test]
    fn test_array_shift_unshift() {
        let mut vm = make_interpreter();
        let arr = make_array(&mut vm, vec![Value::Int(1), Value::Int(2), Value::Int(3)]);
        
        // Shift
        let shifted = vm.vm_array_shift(arr.clone()).unwrap();
        assert_eq!(shifted, Value::Int(1));
        
        let shifted = vm.vm_array_shift(arr.clone()).unwrap();
        assert_eq!(shifted, Value::Int(2));
        
        // Unshift
        let new_len = vm.vm_array_unshift(arr.clone(), vec![Value::Int(0), Value::Int(-1)]).unwrap();
        assert_eq!(new_len, Value::Int(3));
        
        // Check order: 0, -1, 3
        let elem0 = vm.vm_get_elem(arr.clone(), Value::Int(0)).unwrap();
        let elem1 = vm.vm_get_elem(arr.clone(), Value::Int(1)).unwrap();
        let elem2 = vm.vm_get_elem(arr.clone(), Value::Int(2)).unwrap();
        assert_eq!(elem0, Value::Int(0));
        assert_eq!(elem1, Value::Int(-1));
        assert_eq!(elem2, Value::Int(3));
    }

    /// Dense array of `n` ints, plain `Array` shape (the front-gap eligible
    /// representation).
    fn make_dense_int_array(vm: &mut Interpreter, n: usize) -> (Value, ObjectRef) {
        let shape = vm.array_shape();
        let arr = vm.heap.allocate(shape, n);
        {
            let h = vm.heap.get_mut(arr);
            for i in 0..n {
                h.fields[i] = Value::Int(i as i32);
            }
        }
        (Value::Object(arr), arr)
    }

    #[test]
    fn front_gap_drain_returns_every_element_in_order() {
        let mut vm = make_interpreter();
        let (arr, o) = make_dense_int_array(&mut vm, 300);
        for expect in 0..300 {
            let len = vm.vm_array_length(arr.clone()).unwrap();
            assert_eq!(len, Value::Int(300 - expect), "length before shift {expect}");
            let got = vm.vm_array_shift(arr.clone()).unwrap();
            assert_eq!(got, Value::Int(expect), "shifted element {expect}");
            assert_eq!(vm.heap.array_length(o), 300 - expect as usize - 1, "length after shift {expect}");
        }
        assert_eq!(vm.vm_array_length(arr.clone()).unwrap(), Value::Int(0));
        assert_eq!(vm.vm_array_shift(arr.clone()).unwrap(), Value::Undefined);
        assert_eq!(vm.heap.get(o).fields.len(), 0, "a drained array releases its store");
        assert_eq!(crate::runtime::object::array_head(vm.heap.get(o)), 0);
    }

    #[test]
    fn front_gap_keeps_index_reads_keys_and_element_identity() {
        let mut vm = make_interpreter();
        let (arr, o) = make_dense_int_array(&mut vm, 300);
        // 200 shifts cross the 127-shift materialization boundary once.
        for expect in 0..200 {
            assert_eq!(vm.vm_array_shift(arr.clone()).unwrap(), Value::Int(expect));
        }
        assert_eq!(vm.heap.array_length(o), 100);
        assert_eq!(vm.vm_array_length(arr.clone()).unwrap(), Value::Int(100));
        for i in 0..100 {
            assert_eq!(
                vm.vm_get_elem(arr.clone(), Value::Int(i)).unwrap(),
                Value::Int(200 + i),
                "index {i} after a front-gap drain"
            );
        }
        assert_eq!(vm.vm_get_elem(arr.clone(), Value::Int(100)).unwrap(), Value::Undefined);
        // Own keys are the live indices, numbered from zero — never the gap.
        let keys = vm.own_string_names(o, false).unwrap();
        let numeric: Vec<usize> = keys.iter().filter_map(|k| k.parse::<usize>().ok()).collect();
        assert_eq!(numeric, (0..100).collect::<Vec<usize>>(), "live indices only");
    }

    #[test]
    fn front_gap_is_transparent_to_objects_strings_and_holes() {
        let mut vm = make_interpreter();
        let shape = vm.array_shape();
        let arr = vm.heap.allocate(shape, 200);
        {
            let h = vm.heap.get_mut(arr);
            for i in 0..200 {
                h.fields[i] = match i % 4 {
                    0 => Value::Int(i as i32),
                    1 => Value::String(format!("s{i}").into()),
                    2 => Value::Bool(i % 8 == 2),
                    _ => Value::TdzSentinel,
                };
            }
        }
        let value = Value::Object(arr);
        for i in 0..200 {
            let got = vm.vm_array_shift(value.clone()).unwrap();
            let want = match i % 4 {
                0 => Value::Int(i as i32),
                1 => Value::String(format!("s{i}").into()),
                2 => Value::Bool(i % 8 == 2),
                _ => Value::Undefined,
            };
            assert_eq!(got, want, "shifted element {i}");
        }
        assert_eq!(vm.heap.array_length(arr), 0);
    }

    #[test]
    fn unshift_writes_into_the_gap_and_keeps_order() {
        let mut vm = make_interpreter();
        let (arr, o) = make_dense_int_array(&mut vm, 300);
        for _ in 0..60 {
            vm.vm_array_shift(arr.clone()).unwrap();
        }
        // Head is 60: two prepends fit in the gap with no element move.
        assert_eq!(
            vm.vm_array_unshift(arr.clone(), vec![Value::Int(-2), Value::Int(-1)]).unwrap(),
            Value::Int(242)
        );
        assert_eq!(vm.heap.array_length(o), 242);
        assert_eq!(vm.vm_get_elem(arr.clone(), Value::Int(0)).unwrap(), Value::Int(-2));
        assert_eq!(vm.vm_get_elem(arr.clone(), Value::Int(1)).unwrap(), Value::Int(-1));
        assert_eq!(vm.vm_get_elem(arr.clone(), Value::Int(2)).unwrap(), Value::Int(60));
        assert_eq!(vm.vm_get_elem(arr.clone(), Value::Int(241)).unwrap(), Value::Int(299));
        // A prepend wider than the gap rebuilds the store once, same order.
        let many: Vec<Value> = (0..150).map(|i| Value::Int(-1000 - i)).collect();
        assert_eq!(vm.vm_array_unshift(arr.clone(), many).unwrap(), Value::Int(392));
        assert_eq!(vm.vm_get_elem(arr.clone(), Value::Int(0)).unwrap(), Value::Int(-1000));
        assert_eq!(vm.vm_get_elem(arr.clone(), Value::Int(149)).unwrap(), Value::Int(-1149));
        assert_eq!(vm.vm_get_elem(arr.clone(), Value::Int(150)).unwrap(), Value::Int(-2));
        assert_eq!(vm.vm_get_elem(arr.clone(), Value::Int(391)).unwrap(), Value::Int(299));
        assert_eq!(vm.heap.array_length(o), 392);
        // Draining past the rebuilt gap keeps the same order.
        for expect in 0..392usize {
            let want = match expect {
                0..=149 => Value::Int(-1000 - expect as i32),
                150 => Value::Int(-2),
                151 => Value::Int(-1),
                _ => Value::Int((60 + expect - 152) as i32),
            };
            let got = vm.vm_array_shift(arr.clone()).unwrap();
            assert_eq!(got, want, "element {expect} of the rebuilt gap");
        }
        assert_eq!(vm.heap.array_length(o), 0);
    }

    #[test]
    fn push_and_pop_are_gap_aware() {
        let mut vm = make_interpreter();
        let (arr, o) = make_dense_int_array(&mut vm, 200);
        for _ in 0..100 {
            vm.vm_array_shift(arr.clone()).unwrap();
        }
        assert_eq!(vm.vm_array_push(arr.clone(), Value::Int(999)).unwrap(), Value::Int(101));
        assert_eq!(vm.heap.array_length(o), 101);
        assert_eq!(vm.vm_get_elem(arr.clone(), Value::Int(100)).unwrap(), Value::Int(999));
        assert_eq!(vm.vm_array_pop(arr.clone()).unwrap(), Value::Int(999));
        assert_eq!(vm.heap.array_length(o), 100);
        assert_eq!(vm.vm_get_elem(arr.clone(), Value::Int(99)).unwrap(), Value::Int(199));
        // Popping the whole rest empties the store and retires the gap.
        for expect in (100..200).rev() {
            assert_eq!(vm.vm_array_pop(arr.clone()).unwrap(), Value::Int(expect));
        }
        assert_eq!(vm.heap.array_length(o), 0);
        assert_eq!(crate::runtime::object::array_head(vm.heap.get(o)), 0);
        assert_eq!(vm.heap.get(o).fields.len(), 0);
    }

    #[test]
    fn front_gap_flush_materializes_and_retires_the_override() {
        let mut vm = make_interpreter();
        let (arr, o) = make_dense_int_array(&mut vm, 200);
        for _ in 0..90 {
            vm.vm_array_shift(arr.clone()).unwrap();
        }
        assert!(crate::runtime::object::array_head(vm.heap.get(o)) > 0, "a long array takes the gap");
        vm.array_head_flush(o).unwrap();
        let h = vm.heap.get(o);
        assert_eq!(crate::runtime::object::array_head(h), 0);
        assert_eq!(h.fields.len(), 110);
        assert_eq!(
            h.flags & crate::runtime::object::ARRAY_LENGTH_OVERRIDE,
            0,
            "the length override retires with the gap"
        );
        assert_eq!(h.fields[0], Value::Int(90));
        assert_eq!(h.fields[109], Value::Int(199));
    }

    #[test]
    fn splice_holes_stay_on_the_dense_path() {
        let mut vm = make_interpreter();
        let (arr, o) = make_dense_int_array(&mut vm, 200);
        vm.heap.get_mut(o).fields[5] = Value::TdzSentinel;
        assert!(
            vm.splice_dense_ok(o, &arr).unwrap(),
            "a hole with no inherited index is still one memmove"
        );
        let removed = vm.vm_array_splice_dense(arr.clone(), vec![Value::Int(0), Value::Int(6)]).unwrap();
        let Value::Object(r) = removed else { panic!("splice must return an array") };
        assert_eq!(
            vm.heap.get(r).fields,
            vec![
                Value::Int(0), Value::Int(1), Value::Int(2),
                Value::Int(3), Value::Int(4), Value::TdzSentinel,
            ],
            "the hole stays a hole in the removed array"
        );
        assert_eq!(vm.heap.array_length(o), 194);
        assert_eq!(vm.vm_get_elem(arr.clone(), Value::Int(0)).unwrap(), Value::Int(6));
        assert_eq!(vm.vm_get_elem(arr.clone(), Value::Int(194)).unwrap(), Value::Int(199));
        // A hole moved down stays a hole, and the tail is intact behind it.
        let after = vm.vm_array_splice_dense(arr.clone(), vec![Value::Int(3), Value::Int(1)]).unwrap();
        let Value::Object(r) = after else { panic!("splice must return an array") };
        assert_eq!(vm.heap.get(r).fields, vec![Value::Int(9)]);
        assert_eq!(vm.heap.array_length(o), 193);
    }

    #[test]
    fn splice_holes_decline_an_inherited_index() {
        let mut vm = make_interpreter();
        let (arr, o) = make_dense_int_array(&mut vm, 200);
        vm.heap.get_mut(o).fields[5] = Value::TdzSentinel;
        let proto = vm.builtin_proto_for("Array");
        crate::vm::helpers::set_proto_link(vm.heap.get_mut(o), Some(proto));
        {
            let h = vm.heap.get_mut(proto);
            h.fields.push(Value::TdzSentinel);
            h.fields.push(Value::Int(77));
        }
        assert!(
            !vm.splice_dense_ok(o, &arr).unwrap(),
            "an inherited index can answer a hole, so the dense move is unproven"
        );
    }

    #[test]
    fn short_arrays_keep_the_plain_dense_path() {
        let mut vm = make_interpreter();
        let (arr, o) = make_dense_int_array(&mut vm, (FRONT_GAP_MIN - 1) as usize);
        assert_eq!(vm.vm_array_shift(arr.clone()).unwrap(), Value::Int(0));
        assert_eq!(
            crate::runtime::object::array_head(vm.heap.get(o)),
            0,
            "an array below FRONT_GAP_MIN must not take the gap"
        );
        assert_eq!(vm.heap.get(o).fields.len(), FRONT_GAP_MIN - 1 - 1);
        let (big, big_o) = make_dense_int_array(&mut vm, FRONT_GAP_MIN as usize);
        assert_eq!(vm.vm_array_shift(big).unwrap(), Value::Int(0));
        assert!(crate::runtime::object::array_head(vm.heap.get(big_o)) > 0);
    }

    #[test]
    fn front_gap_never_changes_the_set_return_or_length() {
        let mut vm = make_interpreter();
        let (arr, o) = make_dense_int_array(&mut vm, 300);
        for _ in 0..50 {
            vm.vm_array_shift(arr.clone()).unwrap();
        }
        // An element write materializes the gap and must land on index 0.
        vm.vm_set_elem(arr.clone(), Value::Int(0), Value::Int(7)).unwrap();
        assert_eq!(vm.vm_get_elem(arr.clone(), Value::Int(0)).unwrap(), Value::Int(7));
        assert_eq!(vm.heap.array_length(o), 250);
        assert_eq!(crate::runtime::object::array_head(vm.heap.get(o)), 0);
        assert_eq!(vm.vm_get_elem(arr.clone(), Value::Int(249)).unwrap(), Value::Int(299));
        // A `length` shrink materializes first and stays exact.
        let _ = vm.vm_array_shift(arr.clone());
        vm.vm_set_prop(arr.clone(), Value::String("length".into()), Value::Int(3)).unwrap();
        assert_eq!(vm.heap.array_length(o), 3);
        assert_eq!(vm.vm_get_elem(arr.clone(), Value::Int(0)).unwrap(), Value::Int(51));
        assert_eq!(vm.vm_get_elem(arr.clone(), Value::Int(2)).unwrap(), Value::Int(53));
        assert_eq!(vm.vm_get_elem(arr.clone(), Value::Int(3)).unwrap(), Value::Undefined);
    }

    #[test]
    fn test_array_slice() {
        let mut vm = make_interpreter();
        let arr = make_array(&mut vm, vec![
            Value::Int(0), Value::Int(1), Value::Int(2), Value::Int(3), Value::Int(4)
        ]);
        
        // Slice 1..4
        let sliced = vm.vm_array_slice(arr.clone(), Value::Int(1), Value::Int(4)).unwrap();
        match sliced {
            Value::Object(o) => {
                let h = vm.heap.get(o);
                assert_eq!(h.fields.len(), 3);
                assert_eq!(h.fields[0], Value::Int(1));
                assert_eq!(h.fields[1], Value::Int(2));
                assert_eq!(h.fields[2], Value::Int(3));
            }
            _ => panic!("Expected array"),
        }
        
        // Slice with negative indices
        let sliced = vm.vm_array_slice(arr.clone(), Value::Int(-3), Value::Int(-1)).unwrap();
        match sliced {
            Value::Object(o) => {
                let h = vm.heap.get(o);
                assert_eq!(h.fields.len(), 2);
                assert_eq!(h.fields[0], Value::Int(2));
                assert_eq!(h.fields[1], Value::Int(3));
            }
            _ => panic!("Expected array"),
        }
    }

    #[test]
    fn agent2_packed_join_primitive_utf16_and_fallback() {
        let mut vm=make_interpreter();
        let arr=make_array(&mut vm,vec![
            Value::String("A".into()),Value::Int(2),
            Value::Null,Value::Undefined,Value::Bool(true),
            Value::Number(2.5),Value::Utf16String(vec![0xd800].into()),
        ]);
        let result=vm.vm_join_packed_primitive(&arr,7,&[b'|' as u16])
            .expect("primitive packed array").expect("join succeeds");
        let expected="A|2|||true|2.5|";
        let mut units:Vec<u16>=expected.encode_utf16().collect();
        units.push(0xd800);
        assert_eq!(result,Value::from_utf16_units(units));
        let ascii=make_array(&mut vm,vec![
            Value::String("ASCII-0123456789-".into()),
            Value::String("".into()),
            Value::String("quick brown fox".into()),
            Value::String("a\nb".into()),
        ]);
        assert_eq!(vm.vm_join_packed_primitive(&ascii,4,&[b'|' as u16])
            .unwrap().unwrap(),
            Value::String("ASCII-0123456789-||quick brown fox|a\nb".into()));
        let nonascii=make_array(&mut vm,vec![
            Value::String("é".into()),Value::String("😀".into()),
            Value::String("日本語".into())]);
        assert_eq!(vm.vm_join_packed_primitive(&nonascii,3,&[b'/' as u16])
            .unwrap().unwrap(),
            Value::String("é/😀/日本語".into()));
        let extremes=make_array(&mut vm,vec![
            Value::Int(i32::MIN),Value::Int(i32::MAX),
            Value::Int(-1),Value::Int(0),Value::Bool(false),
        ]);
        assert_eq!(vm.vm_join_packed_primitive(&extremes,5,&[44])
            .unwrap().unwrap(),
            Value::String("-2147483648,2147483647,-1,0,false".into()));
        let empty=make_array(&mut vm,vec![]);
        assert_eq!(vm.vm_join_packed_primitive(&empty,0,&[45])
            .unwrap().unwrap(),Value::String(String::new().into()));
        let holes=make_array(&mut vm,vec![
            Value::String("x".into()),Value::TdzSentinel]);
        assert!(vm.vm_join_packed_primitive(&holes,2,&[45]).is_none());
        let obj=vm.vm_new_object().unwrap();
        let mixed=make_array(&mut vm,vec![Value::Int(1),obj]);
        assert!(vm.vm_join_packed_primitive(&mixed,2,&[44]).is_none());
    }

    #[test]
    fn agent2_packed_search_respects_indices_and_holes() {
        let mut vm=make_interpreter();
        let arr=make_array(&mut vm,vec![
            Value::Int(1),Value::Int(2),Value::Int(3),Value::Int(2)]);
        let search=|vm:&Interpreter,method:&str,want:Value,cursor:i64|{
            vm.vm_packed_array_search_from(method,&arr,&want,4,cursor)
                .expect("packed array eligible").expect("search succeeds")
        };
        assert_eq!(search(&vm,"Array.indexOf",Value::Int(2),0),Value::Int(1));
        assert_eq!(search(&vm,"Array.indexOf",Value::Int(2),2),Value::Int(3));
        assert_eq!(search(&vm,"Array.lastIndexOf",Value::Int(2),3),Value::Int(3));
        assert_eq!(search(&vm,"Array.lastIndexOf",Value::Int(2),2),Value::Int(1));
        assert_eq!(search(&vm,"Array.includes",Value::Int(99),0),Value::Bool(false));
        assert_eq!(search(&vm,"Array.includes",Value::Int(3),2),Value::Bool(true));
        let nan=make_array(&mut vm,vec![Value::Number(f64::NAN)]);
        assert_eq!(vm.vm_packed_array_search_from("Array.includes",
            &nan,&Value::Number(f64::NAN),1,0).unwrap().unwrap(),Value::Bool(true));
        assert_eq!(vm.vm_packed_array_search_from("Array.indexOf",
            &nan,&Value::Number(f64::NAN),1,0).unwrap().unwrap(),Value::Int(-1));
        let mixed=make_array(&mut vm,vec![Value::Int(7),
            Value::Number(-0.0),Value::Float(2.5),Value::Number(f64::NAN)]);
        assert_eq!(vm.vm_packed_array_search_from("Array.indexOf",
            &mixed,&Value::Number(7.0),4,0).unwrap().unwrap(),Value::Int(0));
        assert_eq!(vm.vm_packed_array_search_from("Array.includes",
            &mixed,&Value::Int(0),4,0).unwrap().unwrap(),Value::Bool(true));
        assert_eq!(vm.vm_packed_array_search_from("Array.indexOf",
            &mixed,&Value::Number(2.5),4,0).unwrap().unwrap(),Value::Int(2));
        assert_eq!(vm.vm_packed_array_search_from("Array.includes",
            &mixed,&Value::Float(f64::NAN),4,0).unwrap().unwrap(),Value::Bool(true));
        assert_eq!(vm.vm_packed_array_search_from("Array.lastIndexOf",
            &mixed,&Value::Number(f64::NAN),4,3).unwrap().unwrap(),Value::Int(-1));
        let holey=make_array(&mut vm,vec![Value::Int(1),Value::TdzSentinel,Value::Int(3)]);
        assert!(vm.vm_packed_array_search_from("Array.includes",
            &holey,&Value::Undefined,3,0).is_none());
        // A hit before a later hole is pure and must not scan the tail.
        assert_eq!(vm.vm_packed_array_search_from("Array.indexOf",
            &holey,&Value::Int(1),3,0).unwrap().unwrap(),Value::Int(0));
    }

    #[test]
    fn agent2_packed_mutating_reverse_copywithin() {
        let mut vm=make_interpreter();
        let src=make_array(&mut vm,
            vec![Value::Int(1),Value::Int(2),Value::Int(3),
                 Value::Int(4),Value::Int(5)]);
        let reversed=vm.vm_array_mutating_method("Array.reverse",src.clone(),&[]).unwrap();
        assert_eq!(reversed,src);
        let Value::Object(o)=src.clone() else {panic!("expected Array")};
        assert_eq!(vm.heap.get(o).fields,
            vec![Value::Int(5),Value::Int(4),Value::Int(3),
                 Value::Int(2),Value::Int(1)]);
        vm.vm_array_mutating_method("Array.copyWithin",src.clone(),
            &[Value::Int(1),Value::Int(0),Value::Int(4)]).unwrap();
        assert_eq!(vm.heap.get(o).fields,
            vec![Value::Int(5),Value::Int(5),Value::Int(4),
                 Value::Int(3),Value::Int(2)]);
        vm.vm_array_mutating_method("Array.copyWithin",src,
            &[Value::Int(0),Value::Int(2),Value::Int(5)]).unwrap();
        assert_eq!(vm.heap.get(o).fields,
            vec![Value::Int(4),Value::Int(3),Value::Int(2),
                 Value::Int(3),Value::Int(2)]);
    }

    #[test]
    fn agent2_to_sorted_ascii_packed_undefined_and_fallback() {
        let mut vm=make_interpreter();
        let mut fields=(0..96).map(|i|Value::String(
            format!("key{:03}",(i*71)%89).into()
        )).collect::<Vec<_>>();
        fields[4]=Value::Undefined;
        fields[44]=Value::Undefined;
        let input=make_array(&mut vm,fields.clone());
        let sorted=vm.vm_array_copying_method("Array.toSorted",input.clone(),&[]).unwrap();
        let Value::Object(sorted_o)=sorted else{panic!("expected Array")};
        let Value::Object(source_o)=input else{panic!("expected source Array")};
        let data=&vm.heap.get(sorted_o).fields;
        assert_eq!(data.len(),96);
        assert!(data[..94].windows(2).all(|pair|match (&pair[0],&pair[1]){
            (Value::String(a),Value::String(b))=>a.as_str()<=b.as_str(),
            _=>false,
        }));
        assert_eq!(&data[94..],[Value::Undefined,Value::Undefined]);
        assert_eq!(vm.heap.get(source_o).fields,fields);

        let unicode=make_array(&mut vm,vec![
            Value::String("é".into()),Value::String("z".into()),
            Value::String("😀".into())]);
        let result=vm.vm_array_copying_method("Array.toSorted",unicode,&[]).unwrap();
        let Value::Object(o)=result else{panic!("expected Unicode Array")};
        assert_eq!(vm.heap.get(o).fields,vec![
            Value::String("z".into()),Value::String("é".into()),
            Value::String("😀".into()),
        ]);
    }

    #[test]
    fn agent2_es2023_packed_copy_methods_keep_source_and_holes() {
        let mut vm = make_interpreter();
        let src = make_array(&mut vm, vec![
            Value::Int(1), Value::Int(2), Value::Int(3), Value::Int(4)
        ]);
        let check = |vm: &Interpreter, value: Value, expected: &[Value]| {
            let Value::Object(o) = value else { panic!("expected array") };
            assert_eq!(vm.heap.get(o).fields.as_slice(), expected);
        };
        let reversed = vm.vm_array_copying_method("Array.toReversed", src.clone(), &[]).unwrap();
        check(&vm, reversed, &[Value::Int(4), Value::Int(3), Value::Int(2), Value::Int(1)]);
        let replaced = vm.vm_array_copying_method("Array.with", src.clone(),
            &[Value::Int(-2), Value::Int(99)]).unwrap();
        check(&vm, replaced, &[Value::Int(1), Value::Int(2), Value::Int(99), Value::Int(4)]);
        let spliced = vm.vm_array_copying_method("Array.toSpliced", src.clone(),
            &[Value::Int(1), Value::Int(2), Value::Int(8), Value::Int(9), Value::Int(10)]).unwrap();
        check(&vm, spliced, &[Value::Int(1), Value::Int(8), Value::Int(9), Value::Int(10), Value::Int(4)]);
        check(&vm, src, &[Value::Int(1), Value::Int(2), Value::Int(3), Value::Int(4)]);
        let hole = make_array(&mut vm, vec![Value::Int(1), Value::TdzSentinel, Value::Int(3)]);
        let reversed_hole = vm.vm_array_copying_method("Array.toReversed", hole, &[]).unwrap();
        check(&vm, reversed_hole, &[Value::Int(3), Value::Undefined, Value::Int(1)]);
    }

    #[test]
    fn agent2_dense_slice_copies_only_selected_range() {
        let mut vm = make_interpreter();
        let arr = make_array(&mut vm, (0..20000).map(Value::Int).collect());
        let sliced = vm.vm_array_slice(arr.clone(), Value::Int(19990), Value::Int(19995)).unwrap();
        let Value::Object(o) = sliced else { panic!("expected array") };
        assert_eq!(vm.heap.get(o).fields, vec![
            Value::Int(19990), Value::Int(19991), Value::Int(19992),
            Value::Int(19993), Value::Int(19994)
        ]);
        let Value::Object(source) = arr else { panic!("expected source array") };
        assert_eq!(vm.heap.get(source).fields.len(), 20000);
    }

    #[test]
    fn slice_string_and_ordinary_array_like() {
        let mut vm=make_interpreter();
        let v=vm.vm_array_slice(Value::String("A😀".into()),Value::Int(1),Value::Undefined).unwrap();
        let Value::Object(o)=v else{panic!("expected array")};
        assert_eq!(vm.heap.get(o).fields,vec![Value::Utf16String(vec![0xd83d].into()),Value::Utf16String(vec![0xde00].into())]);
        let obj=vm.vm_new_object().unwrap();
        vm.vm_set_prop(obj.clone(),Value::String("length".into()),Value::Int(3)).unwrap();
        vm.vm_set_prop(obj.clone(),Value::String("1".into()),Value::Int(7)).unwrap();
        let v=vm.vm_array_slice(obj,Value::Int(0),Value::Undefined).unwrap();
        let Value::Object(o)=v else{panic!("expected array")};
        assert_eq!(vm.heap.get(o).fields,vec![Value::TdzSentinel,Value::Int(7),Value::TdzSentinel]);
    }

    #[test]
    fn array_search_string_exotic_receiver() {
        let mut vm=make_interpreter();
        let s=Value::String("A😀A".into());
        assert_eq!(vm.vm_array_search("Array.at",s.clone(),&[Value::Int(1)]).unwrap(),Value::Utf16String(vec![0xd83d].into()));
        assert_eq!(vm.vm_array_search("Array.at",s.clone(),&[Value::Int(-2)]).unwrap(),Value::Utf16String(vec![0xde00].into()));
        assert_eq!(vm.vm_array_search("Array.includes",s.clone(),&[Value::Utf16String(vec![0xde00].into())]).unwrap(),Value::Bool(true));
        assert_eq!(vm.vm_array_search("Array.indexOf",s.clone(),&[Value::String("A".into()),Value::Int(1)]).unwrap(),Value::Int(3));
        assert_eq!(vm.vm_array_search("Array.lastIndexOf",s.clone(),&[Value::String("A".into())]).unwrap(),Value::Int(3));
        assert_eq!(vm.vm_array_search("Array.lastIndexOf",s,&[Value::String("A".into()),Value::Undefined]).unwrap(),Value::Int(0));
    }

    #[test]
    fn array_primitive_slice_bounds_and_hole_pop() {
        let mut vm = make_interpreter();
        let arr = make_array(&mut vm, vec![Value::Int(0), Value::Int(1), Value::Int(2), Value::TdzSentinel]);
        let sliced = vm.vm_array_slice(arr.clone(), Value::String("1".into()), Value::Number(3.)).unwrap();
        let Value::Object(o) = sliced else { panic!("expected array") };
        assert_eq!(vm.heap.get(o).fields, vec![Value::Int(1), Value::Int(2)]);
        let empty = vm.vm_array_slice(arr.clone(), Value::Int(1), Value::Null).unwrap();
        let Value::Object(o) = empty else { panic!("expected array") };
        assert!(vm.heap.get(o).fields.is_empty());
        assert!(vm.vm_array_slice(arr.clone(), Value::Symbol(1), Value::Undefined).is_err());
        assert_eq!(vm.vm_array_pop(arr).unwrap(), Value::Undefined);
    }

    // ---- holey arrays grow densely (the 16384 store cliff) -----------------
    //
    // `new Array(n)` for `n > 16384` is HOLEY: one empty dense prefix plus the
    // logical length in `ARRAY_LENGTH_OVERRIDE`, so nothing is materialised.
    // Element writes used to take the named-property body (a linear scan of
    // `Heap::array_named`), which is O(n²) to fill. These tests pin the
    // representation, not a clock: "no named sidecar entry" and "the dense
    // prefix grew by one" is exactly the structural proof that a write is O(1).

    fn holey(vm: &mut Interpreter, len: i64) -> ObjectRef {
        let Value::Object(o) = vm.vm_new_array(len).expect("new_array") else { panic!("expected array") };
        o
    }

    fn holey_flags(vm: &Interpreter, o: ObjectRef) -> u16 {
        vm.heap.get(o).flags
            & (crate::runtime::object::ARRAY_LENGTH_OVERRIDE
                | crate::runtime::object::ARRAY_NAMED_PROPERTIES)
    }

    #[test]
    fn holey_array_starts_empty_and_keeps_its_logical_length() {
        let mut vm = make_interpreter();
        let o = holey(&mut vm, 100000);
        assert!(vm.heap.get(o).fields.is_empty(), "new Array(1e5) must not materialise holes");
        assert!(vm.heap.array_named(o).is_none());
        assert_eq!(vm.heap.array_length(o), 100000);
        assert_eq!(holey_flags(&vm, o), crate::runtime::object::ARRAY_LENGTH_OVERRIDE);
        // Absent elements read as holes, not as stored `undefined`.
        assert!(vm.vm_array_index_miss(o, &Value::Int(0)));
        assert_eq!(vm.vm_get_elem(Value::Object(o), Value::Int(0)).unwrap(), Value::Undefined);
    }

    #[test]
    fn holey_array_sequential_store_grows_the_dense_prefix() {
        let mut vm = make_interpreter();
        let o = holey(&mut vm, 16385);
        for i in 0..10i64 {
            assert!(vm_set_elem_index(&mut vm, o, i, Value::Int(i as i32)).unwrap());
        }
        // Ten writes → ten dense slots, no named entry, logical length intact.
        assert_eq!(vm.heap.get(o).fields.len(), 10);
        assert!(vm.heap.array_named(o).is_none());
        assert_eq!(vm.heap.array_length(o), 16385);
        assert_eq!(holey_flags(&vm, o), crate::runtime::object::ARRAY_LENGTH_OVERRIDE);
        // Finishing the fill retires the override: the prefix now IS the length.
        for i in 10..16385i64 {
            assert!(vm_set_elem_index(&mut vm, o, i, Value::Int(i as i32)).unwrap());
        }
        assert_eq!(vm.heap.get(o).fields.len(), 16385);
        assert!(vm.heap.array_named(o).is_none(), "a sequential fill must never take the named representation");
        assert_eq!(holey_flags(&vm, o), 0, "the override retires when the prefix catches the length");
        assert_eq!(vm.heap.array_length(o), 16385);
        assert_eq!(vm.heap.get(o).fields[0], Value::Int(0));
        assert_eq!(vm.heap.get(o).fields[16384], Value::Int(16384));
    }

    #[test]
    fn holey_array_reverse_fill_is_dense() {
        let mut vm = make_interpreter();
        let o = holey(&mut vm, 16385);
        for i in (0..16385i64).rev() {
            assert!(vm_set_elem_index(&mut vm, o, i, Value::Int(i as i32)).unwrap());
        }
        assert!(vm.heap.array_named(o).is_none());
        assert_eq!(holey_flags(&vm, o), 0);
        assert_eq!(vm.heap.get(o).fields.len(), 16385);
        assert_eq!(vm.heap.array_length(o), 16385);
        assert_eq!(vm.heap.get(o).fields[16384], Value::Int(16384));
    }

    #[test]
    fn holey_array_far_write_stays_sparse() {
        let mut vm = make_interpreter();
        let o = holey(&mut vm, 1000000);
        // A far write must NOT materialise a million holes.
        assert!(vm_set_elem_index(&mut vm, o, 999999, Value::Int(7)).unwrap());
        assert!(vm.heap.get(o).fields.is_empty(), "a far write must not materialise the gap");
        assert_eq!(vm.heap.array_length(o), 1000000);
        assert_eq!(holey_flags(&vm, o),
            crate::runtime::object::ARRAY_LENGTH_OVERRIDE | crate::runtime::object::ARRAY_NAMED_PROPERTIES);
        assert_eq!(vm.heap.array_named_property(o, "999999").and_then(|d| d.value.clone()), Some(Value::Int(7)));
        assert_eq!(vm.heap.array_named(o).map(|e| e.len()), Some(1));
        assert_eq!(vm.vm_get_elem(Value::Object(o), Value::Int(999999)).unwrap(), Value::Int(7));
        // A later near write keeps the established named representation rather
        // than shadowing that entry with a dense slot.
        assert!(vm_set_elem_index(&mut vm, o, 0, Value::Int(1)).unwrap());
        assert_eq!(vm.vm_get_elem(Value::Object(o), Value::Int(0)).unwrap(), Value::Int(1));
        assert_eq!(vm.vm_get_elem(Value::Object(o), Value::Int(999999)).unwrap(), Value::Int(7));
        assert_eq!(vm.heap.array_length(o), 1000000);
    }

    #[test]
    fn holey_array_gap_inside_the_window_is_holes_not_undefined() {
        let mut vm = make_interpreter();
        let o = holey(&mut vm, 20000);
        assert!(vm_set_elem_index(&mut vm, o, 0, Value::Int(1)).unwrap());
        assert!(vm_set_elem_index(&mut vm, o, 5, Value::Int(6)).unwrap());
        assert_eq!(vm.heap.get(o).fields.len(), 6);
        for i in 1..5 {
            assert_eq!(vm.heap.get(o).fields[i], Value::TdzSentinel, "index {i} must stay a hole");
            assert!(vm.vm_array_index_miss(o, &Value::Int(i as i32)));
        }
        assert_eq!(vm.heap.array_length(o), 20000);
        assert_eq!(vm.vm_get_elem(Value::Object(o), Value::Int(3)).unwrap(), Value::Undefined);
        assert_eq!(vm.vm_get_elem(Value::Object(o), Value::Int(5)).unwrap(), Value::Int(6));
    }

    #[test]
    fn holey_array_non_extensible_never_grows_densely() {
        let mut vm = make_interpreter();
        let o = holey(&mut vm, 20000);
        crate::runtime::object::prevent_extensions(vm.heap.get_mut(o));
        // A non-extensible header keeps the observable [[Set]] body: the dense
        // fast path must not materialise a slot.
        let _ = vm_set_elem_index(&mut vm, o, 0, Value::Int(1));
        assert!(vm.heap.get(o).fields.is_empty(),
            "a non-extensible holey array must not take the dense fast path");
        assert_eq!(vm.heap.array_length(o), 20000);
    }

    // ---- O(total) concat: the dense bulk append ---------------------------
    //
    // `[].concat(a)` used the per-element HasProperty/Get/CreateDataProperty
    // loop: one `String` index allocation, one property lookup and one `Value`
    // clone per element (~650 ns). `concat_dense_append` copies the backing
    // store instead, but only under proofs that the loop would perform exactly
    // the same writes. These tests pin those proofs, not a clock.

    #[test]
    fn concat_dense_append_copies_a_plain_array() {
        let mut vm = make_interpreter();
        let src = make_array(&mut vm, vec![Value::Int(1), Value::Int(2), Value::Int(3)]);
        let out = vm.vm_new_array_holes(0).unwrap();
        assert_eq!(vm.concat_dense_append(&out, true, 0, &src, 3).unwrap(), Some(3));
        let Value::Object(o) = out else { panic!("expected array") };
        assert_eq!(vm.heap.get(o).fields, vec![Value::Int(1), Value::Int(2), Value::Int(3)]);
        assert_eq!(vm.heap.array_length(o), 3);
        assert!(vm.heap.array_named(o).is_none());
    }

    #[test]
    fn concat_dense_append_appends_after_a_previous_source() {
        let mut vm = make_interpreter();
        let first = make_array(&mut vm, vec![Value::Int(0)]);
        let second = make_array(&mut vm, vec![Value::Int(1), Value::Int(2)]);
        let out = vm.vm_new_array_holes(0).unwrap();
        assert_eq!(vm.concat_dense_append(&out, true, 0, &first, 1).unwrap(), Some(1));
        assert_eq!(vm.concat_dense_append(&out, true, 1, &second, 2).unwrap(), Some(3));
        let Value::Object(o) = out else { panic!("expected array") };
        assert_eq!(vm.heap.get(o).fields, vec![Value::Int(0), Value::Int(1), Value::Int(2)]);
        assert_eq!(vm.heap.array_length(o), 3);
    }

    #[test]
    fn concat_dense_append_keeps_holes() {
        let mut vm = make_interpreter();
        let src = make_array(&mut vm, vec![Value::Int(1), Value::TdzSentinel, Value::Int(3)]);
        let out = vm.vm_new_array_holes(0).unwrap();
        assert_eq!(vm.concat_dense_append(&out, true, 0, &src, 3).unwrap(), Some(3));
        let Value::Object(o) = out else { panic!("expected array") };
        assert_eq!(vm.heap.get(o).fields[1], Value::TdzSentinel);
        assert!(vm.vm_array_index_miss(o, &Value::Int(1)), "a copied hole must stay absent");
        assert_eq!(vm.heap.array_length(o), 3);
    }

    #[test]
    fn concat_dense_append_declines_where_the_loop_could_observe() {
        let mut vm = make_interpreter();
        let out = vm.vm_new_array_holes(0).unwrap();
        // An inherited element below the length answers HasProperty for a
        // hole, so the bulk copy must decline and let the loop read it.
        let proto = make_array(&mut vm, vec![Value::Int(9)]);
        let src = make_array(&mut vm, vec![Value::TdzSentinel]);
        let (Value::Object(s), Value::Object(p)) = (src.clone(), proto) else { panic!("expected arrays") };
        crate::vm::helpers::set_proto_link(vm.heap.get_mut(s), Some(p));
        assert_eq!(vm.concat_dense_append(&out, true, 0, &src, 1).unwrap(), None);
        // An indexed descriptor row defeats the dense read...
        let dense = make_array(&mut vm, vec![Value::Int(1)]);
        let Value::Object(d) = dense.clone() else { panic!("expected array") };
        crate::runtime::object::mark_indexed_descriptors(vm.heap.get_mut(d));
        assert_eq!(vm.concat_dense_append(&out, true, 0, &dense, 1).unwrap(), None);
        // ...`fresh == false` means a species result, which guest code holds...
        let plain = make_array(&mut vm, vec![Value::Int(7)]);
        assert_eq!(vm.concat_dense_append(&out, false, 0, &plain, 1).unwrap(), None);
        // ...a logical-length override hides written slots in the sidecar...
        let Value::Object(o) = out.clone() else { panic!("expected array") };
        vm.heap.set_array_logical_length(o, 2);
        assert_eq!(vm.concat_dense_append(&out, true, 0, &plain, 1).unwrap(), None);
        // ...and a non-object source never reaches the bulk path at all.
        assert_eq!(vm.concat_dense_append(&out, true, 0, &Value::Int(1), 1).unwrap(), None);
    }

    /// The non-resumable `sort` plan collects and orders a receiver the parked
    /// machine refuses (it is admitted only above `ARRAY_SORT_RESUMABLE_MAX`)
    /// with no guest code at all, which is what lets `sort` handle a receiver
    /// past that bound at all.
    #[test]
    fn dense_sort_plan_collects_and_orders_without_a_continuation() {
        let mut vm = make_interpreter();
        let big = ARRAY_SORT_RESUMABLE_MAX + 16;
        let (arr, o) = make_dense_int_array(&mut vm, big);
        // Reverse the backing store in place: the plan must come back ordered.
        vm.heap.get_mut(o).fields.reverse();
        let plan = vm.dense_sort_plan(&arr, None, false).unwrap().expect("dense plan");
        assert_eq!(plan.len, big, "the length snapshot is taken once");
        assert_eq!(plan.count, big);
        // The absent comparator orders by `ToString`, so the property is that
        // the collected values are exactly the string-sorted ones.
        let ordered = |items: &[Value]| -> Vec<String> {
            items.iter().map(|v| crate::vm::helpers::render(v)).collect()
        };
        let got = ordered(&plan.items);
        let mut want = got.clone();
        want.sort();
        assert_eq!(got, want, "a dense store must be collected and ordered in full");
        // Below the bound the parked machine keeps the receiver: this plan
        // must refuse, or it would answer the implementation-defined cases
        // (comparator call order, inconsistent comparators) differently.
        let (small, _) = make_dense_int_array(&mut vm, 8);
        assert!(vm.dense_sort_plan(&small, None, false).unwrap().is_none());
        // A hole is skipped by `sort` ...
        let holey = make_dense_int_array(&mut vm, big).0;
        let Value::Object(h) = &holey else { panic!("expected an array") };
        vm.heap.get_mut(*h).fields[1] = Value::TdzSentinel;
        let plan = vm.dense_sort_plan(&holey, None, false).unwrap().expect("holey plan");
        assert_eq!(plan.count, big - 1, "sort must skip the hole");
        assert!(
            plan.items.iter().all(|v| !matches!(v, Value::Undefined)),
            "a hole is not collected by sort"
        );
        // ... and read through as `undefined` by `toSorted`, which keeps the
        // full length (ES §23.1.3.34 passes `read-through-holes`) and orders
        // `undefined` last.
        let plan = vm.dense_sort_plan(&holey, None, true).unwrap().expect("holey plan");
        assert_eq!(plan.count, big, "toSorted must read through the hole");
        assert!(
            matches!(plan.items.last(), Some(Value::Undefined)),
            "the read-through hole sorts last"
        );
        assert_eq!(
            plan.items.iter().filter(|v| **v == Value::Undefined).count(),
            1,
            "exactly the one hole became undefined"
        );
        // A front gap is materialised, never read as a slice.
        let (gapped, g) = make_dense_int_array(&mut vm, big);
        for _ in 0..8 {
            vm.vm_array_shift(gapped.clone()).unwrap();
        }
        assert!(crate::runtime::object::array_head(vm.heap.get(g)) > 0);
        let plan = vm.dense_sort_plan(&gapped, None, false).unwrap().expect("gap plan");
        assert_eq!(plan.count, big - 8);
        assert_eq!(
            crate::runtime::object::array_head(vm.heap.get(g)),
            0,
            "the plan materialises the gap"
        );
        let got = ordered(&plan.items);
        let mut want: Vec<String> = (8..big).map(|i| i.to_string()).collect();
        want.sort();
        assert_eq!(got, want, "a gapped store is collected from its first live slot");
    }

    /// The merge driver: `O(n log n)`, stable, `undefined` last without ever
    /// consulting the comparator, and every pass/window/drain step correct.
    /// The comparator's verdict is supplied by the test, which is exactly what
    /// `resume_dense_array_sort` supplies from the guest call.
    #[test]
    fn dense_sort_merge_is_stable_and_puts_undefined_last() {
        // keys: 0,1,0,U,1,U — the two 0s and the two 1s must keep their
        // collected order, and both undefineds must follow them.
        let mut plan = DenseSortPlan {
            items: vec![
                Value::Int(0),
                Value::Int(1),
                Value::Int(0),
                Value::Undefined,
                Value::Int(1),
                Value::Undefined,
            ],
            buf: vec![Value::Undefined; 6],
            len: 6,
            count: 6,
            width: 1,
            base: 0,
            left: 0,
            right: 0,
            mid: 0,
            hi: 0,
            out: 0,
            conversion_object: None,
            stage: DenseSortStage::Merge,
            };
        plan.window();
        let key = |v: &Value| match v {
            Value::Int(i) => *i as f64,
            _ => panic!("the comparator must never see undefined"),
        };
        let mut comparisons = 0;
        loop {
            match plan.next() {
                DenseNext::Compare(a, b) => {
                    plan.place(key(&a) - key(&b));
                    comparisons += 1;
                }
                DenseNext::Done => break,
            }
            assert!(comparisons < 100, "the merge must terminate");
        }
        assert_eq!(
            plan.items,
            vec![
                Value::Int(0),
                Value::Int(0),
                Value::Int(1),
                Value::Int(1),
                Value::Undefined,
                Value::Undefined,
            ]
        );
        // 6 elements: at most 6 * ceil(log2 6) = 18 comparisons for a
        // bottom-up merge, and never the n²/2 an insertion path would need.
        assert!(comparisons <= 18, "merge used {comparisons} comparisons");
        // A single element and an empty collect never need a comparison.
        for count in [0usize, 1] {
            let mut plan = DenseSortPlan {
                items: (0..count).map(|i| Value::Int(i as i32)).collect(),
                buf: vec![Value::Undefined; count],
                len: count,
                count,
                width: 1,
                base: 0,
                left: 0,
                right: 0,
                mid: 0,
                hi: 0,
                out: 0,
                conversion_object: None,
                stage: DenseSortStage::Merge,
            };
            plan.window();
            assert!(matches!(plan.next(), DenseNext::Done));
            assert_eq!(plan.items.len(), count);
        }
    }

}

/// The canonical property key for an array index: an `Int` key is
/// `PropKey::Index` with no allocation, and only an index above `i32::MAX`
/// (impossible to collect, but legal as a length) falls back to the decimal
/// spelling.
fn dense_index_key(index:usize)->Value{
    match i32::try_from(index){
        Ok(i)=>Value::Int(i),
        Err(_)=>Value::String(index.to_string().into()),
    }
}

/// Shared element-write helper (also used by SetProp on arrays): in-range →
/// store; idx == len → append; idx > len → grow with holes; negative handled
/// by the caller as a named property.
pub fn vm_set_elem_index(vm: &mut Interpreter, o: ObjectRef, i: i64, val: Value) -> Result<bool, String> {
    if !(0..4_294_967_295).contains(&i) {
        return vm.vm_set_prop(Value::Object(o), Value::String(i.to_string().into()), val);
    }
    // A front-gap array is materialized before the canonical dense store runs:
    // every rule below (the dense prefix length, the 16384-slot growth window,
    // the holey bookkeeping) is written against a store whose logical index
    // *is* its physical index. One memmove here — amortized over the shifts
    // that produced the gap — keeps this body byte for byte unchanged and
    // every later write O(1).
    if crate::runtime::object::array_head(heap_get(&vm.heap, o)?) > 0 {
        vm.array_head_flush(o)?;
    }
    let idx=i as usize;
    // ONE object resolution for the whole dense store.
    //
    // `Heap::object_at` is a two-level chase (semantic slot table → handle →
    // payload), so this borrows the header ONCE and reads every fact the
    // dense store needs from it: the dense prefix length, the
    // `ARRAY_LENGTH_OVERRIDE` bit, the indexed-descriptor sidecar bit and
    // extensibility. The previous shape resolved the object once for the
    // guards and again for the store, paying two chases on EVERY in-range
    // element write and on every append inside the dense-growth window.
    //
    // The guard recipe is unchanged, and every case it does not prove still
    // runs the canonical body below byte for byte:
    //   * indexed descriptors or a non-extensible header → the observable
    //     `[[Set]]` denial checks below must run,
    //   * a HOLEY array (`ARRAY_LENGTH_OVERRIDE`: the logical length differs
    //     from the dense prefix) → the length may not absorb the growth, or a
    //     named sidecar entry may already own this index, so the checked
    //     holey-growth path below decides,
    //   * growth beyond `16384` dense slots → the ordered named-property
    //     store below.
    // When those bits are clear, an in-range store is exactly
    // `fields[idx] = val` and a growth of at most 16384 slots is exactly
    // `resize` + store: the same two writes the canonical body performs, in
    // the same order, with no guest-visible operation in between (no
    // allocation that can reach the collector, no callback, no getter).
    //
    // HOLEY ARRAYS GROW DENSELY. `vm_new_array` keeps `new Array(n)` holey for
    // `n > 16384` (one empty dense prefix + the logical length in
    // `ARRAY_LENGTH_OVERRIDE`) so that `new Array(1e9)` allocates nothing. That
    // representation used to send EVERY element write to the ordered body
    // below, whose store is a linear scan of `Heap::array_named`
    // (`Vec<(String, PropertyDesc)>`) — O(#named) per write, i.e. O(n²) to
    // fill a holey array: 8 339 ms at n = 16 385 against 33 ms at n = 16 380
    // (the "16384 cliff"). A write inside the same 16384-slot window this
    // path already uses is dense growth, never a sparse descriptor: the
    // prefix is extended, the length is bookkept (and the override retires as
    // soon as the prefix catches the logical length), and every far write
    // still takes the named body byte for byte.
    let mut holey_grow=false;
    {
        let h=heap_get_mut(&mut vm.heap,o)?;
        let n=h.fields.len();
        let override_len=h.flags&crate::runtime::object::ARRAY_LENGTH_OVERRIDE!=0;
        let custom=crate::runtime::object::has_indexed_descriptors(h)
            || !crate::runtime::object::is_extensible(h);
        if !custom {
            if idx<n {
                h.fields[idx]=val;
                return Ok(true);
            }
            if idx-n<=16384 {
                if !override_len {
                    h.fields.try_reserve(idx+1-n)
                        .map_err(|_|"RangeError: array allocation failed".to_string())?;
                    h.fields.resize(idx+1,Value::TdzSentinel);
                    h.fields[idx]=val;
                    return Ok(true);
                }
                // A named sidecar entry at or below this index would be
                // shadowed (and enumerated twice) by a dense slot, so a holey
                // array that has already taken the named representation keeps
                // it. `length` writability and indexed accessors need `vm`
                // itself, so the checked path below re-resolves the header
                // once — it is O(1) per write either way, against O(#named).
                if h.flags&crate::runtime::object::ARRAY_NAMED_PROPERTIES==0 {
                    holey_grow=true;
                }
            }
        }
    }
    if holey_grow {
        let logical=vm.heap.array_length(o);
        // Growing PAST the logical length is a `length` write: it needs a
        // writable length, exactly like the named body's own check.
        if idx<logical || vm.array_length_writable(o) {
            if vm.heap.indexed_accessor(o,idx).is_none() {
                let mut grew=false;
                if let Ok(h)=heap_get_mut(&mut vm.heap,o) {
                    let n=h.fields.len();
                    if idx>=n && idx-n<=16384
                        && h.flags&crate::runtime::object::ARRAY_LENGTH_OVERRIDE!=0
                        && h.flags&crate::runtime::object::ARRAY_NAMED_PROPERTIES==0
                        && !crate::runtime::object::has_indexed_descriptors(h)
                        && crate::runtime::object::is_extensible(h)
                    {
                        if h.fields.try_reserve(idx+1-n).is_ok() {
                            h.fields.resize(idx+1,Value::TdzSentinel);
                            h.fields[idx]=val.clone();
                            grew=true;
                        }
                    }
                }
                if grew {
                    // Never shortens the logical length; catching up with it
                    // retires the override (`set_array_logical_length` clears
                    // the bit), which restores the fully dense representation.
                    if idx+1>=logical {
                        vm.heap.set_array_logical_length(o,idx+1);
                    }
                    return Ok(true);
                }
            }
        }
        // Not provable here: fall through to the canonical body unchanged.
    }
    let h=heap_get(&vm.heap,o)?;
    let n=h.fields.len();
    // The ARRAY_LENGTH_OVERRIDE bit on the header already in hand is the
    // authoritative sparse signal: `set_array_logical_length` /
    // `clear_array_logical_length` maintain the bit and the sidecar map
    // together, so a clear bit proves the dense prefix. Reading it here
    // removes a second `object_at` indirection from EVERY element store
    // (`vm.heap.array_length_override` re-resolved the object).
    let sparse=h.flags&crate::runtime::object::ARRAY_LENGTH_OVERRIDE!=0;
    if idx>=n && (sparse || idx-n>16384){
        let len=vm.heap.array_length(o);
        let key=i.to_string();
        let old=vm.heap.array_named_property(o,&key);
        if old.is_some_and(|d|d.accessor()){
            return Err("TypeError: indexed setter requires callback dispatch".into());
        }
        if old.is_some_and(|d|d.writable==Some(false)) || (idx>=len && !vm.array_length_writable(o)){
            if vm.cur_strict(){return Err("TypeError: array element write rejected".into());}
            return Ok(false);
        }
        let d=if old.is_some(){
            crate::runtime::object::PropertyDesc{value:Some(val),..Default::default()}
        }else{
            crate::runtime::object::PropertyDesc{value:Some(val),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()}
        };
        if !vm.apply_array_named_descriptor(o,&key,&d)?{
            if vm.cur_strict(){return Err("TypeError: array element write rejected".into());}
            return Ok(false);
        }
        vm.heap.set_array_logical_length(o,len.max(idx+1));
        return Ok(true);
    }
    if crate::runtime::object::has_indexed_descriptors(h) || !crate::runtime::object::is_extensible(h) {
        if vm.heap.indexed_accessor(o,idx).is_some(){
            return Err("TypeError: indexed setter requires callback dispatch".into());
        }
        let exists=idx<n && !matches!(h.fields[idx],Value::TdzSentinel);
        let denied=if exists {
            vm.property_attrs.get(&(o.0,i.to_string())).is_some_and(|a|!a.0)
        }else{
            !crate::runtime::object::is_extensible(h) || (idx>=n && !vm.array_length_writable(o))
        };
        if denied {
            if vm.cur_strict(){return Err("TypeError: array element write rejected".into());}
            return Ok(false);
        }
    }
    let h=heap_get_mut(&mut vm.heap,o)?;
    if idx>=n {
        h.fields.try_reserve(idx+1-n).map_err(|_|"RangeError: array allocation failed".to_string())?;
        h.fields.resize(idx+1,Value::TdzSentinel);
    }
    h.fields[idx]=val;
    Ok(true)
}
}
