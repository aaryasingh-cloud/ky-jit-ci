// JX-IR Runtime — ArrayBuffer backing-store side table (M1 packaged path).
//
// Heap objects have a fixed field count, so the byte backing store of an
// ArrayBuffer (and the views over it) lives in a side table keyed by the
// buffer object's id (`ObjectRef.0`). TypedArray and DataView objects keep a
// link to the buffer id plus their byte offset/length; every element access
// goes through this table, so all views over one buffer observe the same
// bytes (subarray/set/slice sharing semantics).
//
// All multi-byte accesses are little-endian on the wire; the `little_endian`
// flag of DataView accessors selects the byte order at read/write time.

// The backing-store side table is probed once or twice per typed-array /
// DataView element access and is keyed by a VM object id (`usize`), so the
// default SipHash-1-3 hasher is pure overhead on the hottest numeric path:
// its output is never exposed, the key space is a dense internal id, and every
// probe still compares the full key for equality (see the FxHasher note in
// `vm/fast_hash.rs` — the hash is only an addressing hint, never an identity).
// `FxHashMap` is the same `std::collections::HashMap` with a multiplicative
// hasher, so iteration order semantics, `retain`/`take`/`into_iter` and the
// full-equality probe are unchanged; only the cost of hashing a `usize` drops.
use crate::vm::fast_hash::FxHashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::rc::Rc;

/// One waiter registered by a JS agent on a shared backing store
/// (`Atomics.wait` / `Atomics.waitAsync`). The waiter list lives in the
/// shared state so any agent's `Atomics.notify` can wake it.
#[derive(Debug)]
pub struct SharedWaiter {
    pub id: u64,
    /// Owning agent (`0` = the main/parent agent).
    pub agent: u64,
    /// Byte offset within the backing store.
    pub offset: usize,
    pub woken: bool,
}

#[derive(Debug)]
pub struct SharedState {
    pub bytes: Vec<u8>,
    pub waiters: Vec<SharedWaiter>,
    pub max: Option<usize>,
}

/// Cross-agent shared backing store of a `SharedArrayBuffer`. Every byte
/// access from any agent thread goes through the mutex, so agents observe
/// each other's `Atomics` writes; blocking waits park on the condvar.
#[derive(Debug)]
pub struct SharedBacking {
    pub state: Mutex<SharedState>,
    pub cond: Condvar,
    /// Set by host shutdown so blocked waiters unwind instead of hanging.
    pub dead: AtomicBool,
    next_waiter: AtomicU64,
}

impl SharedBacking {
    pub fn new(len: usize, max: Option<usize>) -> Arc<Self> {
        Self::from_bytes(vec![0;len],max)
    }
    pub fn from_bytes(bytes:Vec<u8>,max:Option<usize>)->Arc<Self>{
        Arc::new(Self {
            state: Mutex::new(SharedState { bytes, waiters: Vec::new(), max }),
            cond: Condvar::new(),
            dead: AtomicBool::new(false),
            next_waiter: AtomicU64::new(1),
        })
    }
    pub fn byte_len(&self) -> usize {
        self.state.lock().unwrap().bytes.len()
    }
    pub fn max(&self) -> Option<usize> {
        self.state.lock().unwrap().max
    }
    /// Little-endian read of `bpe` bytes at `off` (None when out of bounds).
    pub fn read_le(&self, off: usize, bpe: usize) -> Option<u64> {
        let st = self.state.lock().unwrap();
        let src = st.bytes.get(off..off.checked_add(bpe)?)?;
        let mut a = [0u8; 8];
        a[..bpe].copy_from_slice(src);
        Some(u64::from_le_bytes(a))
    }
    pub fn write_le(&self, off: usize, bpe: usize, bits: u64) -> bool {
        let mut st = self.state.lock().unwrap();
        let Some(dst) = st.bytes.get_mut(off..off.checked_add(bpe).unwrap_or(usize::MAX)) else { return false };
        dst.copy_from_slice(&bits.to_le_bytes()[..bpe]);
        true
    }
    pub fn add_waiter(&self, agent: u64, offset: usize) -> u64 {
        let id = self.next_waiter.fetch_add(1, Ordering::Relaxed);
        self.state.lock().unwrap().waiters.push(SharedWaiter { id, agent, offset, woken: false });
        id
    }
    /// Synchronously enqueue an async waiter while verifying the comparison
    /// under the SAME backing-store lock. This makes notification after the
    /// waitAsync call observable even if the VM's Promise checkpoint has not
    /// run yet. Returns None if a concurrent write made the comparison false.
    pub fn add_async_waiter_if_equal(
        &self,agent:u64,offset:usize,bpe:usize,expected:u64,mask:u64
    )->Option<u64>{
        let mut state=self.state.lock().unwrap();
        if self.dead.load(Ordering::SeqCst){return None;}
        let data=state.bytes.get(offset..offset.checked_add(bpe)?)?;
        let mut bits=[0u8;8];bits[..bpe].copy_from_slice(data);
        if u64::from_le_bytes(bits)&mask != expected&mask {return None;}
        let id=self.next_waiter.fetch_add(1,Ordering::Relaxed);
        state.waiters.push(SharedWaiter{id,agent,offset,woken:false});
        Some(id)
    }
    pub fn remove_waiter(&self, id: u64) {
        self.state.lock().unwrap().waiters.retain(|w| w.id != id);
    }
    pub fn waiter_woken(&self, id: u64) -> bool {
        self.state.lock().unwrap().waiters.iter().any(|w| w.id == id && w.woken)
    }
    /// Mark up to `count` waiters at `offset` woken (FIFO); returns how many.
    pub fn wake(&self, offset: usize, count: usize) -> usize {
        let mut woke = 0;
        {
            let mut st = self.state.lock().unwrap();
            for w in st.waiters.iter_mut() {
                if w.offset == offset && !w.woken && woke < count {
                    w.woken = true;
                    woke += 1;
                }
            }
        }
        self.cond.notify_all();
        woke
    }
    /// Atomic read-modify-write under a single lock hold: read `bpe` bytes
    /// at `off`, pass the old value through `f`, and write back when `f`
    /// returns `Some`. Returns the old value (None when out of bounds).
    /// This is what makes `Atomics.compareExchange`/`add`/etc. truly atomic
    /// across agent threads — a separate read then write would let two
    /// agents both observe the same old value.
    pub fn rmw_le(&self, off: usize, bpe: usize, f: impl FnOnce(u64) -> Option<u64>) -> Option<u64> {
        let mut st = self.state.lock().unwrap();
        let end = off.checked_add(bpe)?;
        let src = st.bytes.get(off..end)?;
        let mut a = [0u8; 8];
        a[..bpe].copy_from_slice(src);
        let old = u64::from_le_bytes(a);
        if let Some(new) = f(old) {
            let dst = st.bytes.get_mut(off..end).unwrap();
            dst.copy_from_slice(&new.to_le_bytes()[..bpe]);
        }
        Some(old)
    }

    /// Growable-SAB grow: never shrinks, bounded by max.
    pub fn grow(&self, new_len: usize) -> bool {
        let mut st = self.state.lock().unwrap();
        let Some(max) = st.max else { return false };
        if new_len > max || new_len < st.bytes.len() {
            return false;
        }
        let cur_len = st.bytes.len();
        if new_len > cur_len && st.bytes.try_reserve_exact(new_len - cur_len).is_err() {
            return false;
        }
        st.bytes.resize(new_len, 0);
        true
    }
    /// Host shutdown: wake every blocked waiter so threads can unwind.
    pub fn kill(&self) {
        self.dead.store(true, Ordering::SeqCst);
        self.cond.notify_all();
    }

    /// Blocking `Atomics.wait` on this shared location. Registers the waiter
    /// and rechecks the value under the same lock hold, so a concurrent
    /// `wake` can never be missed. Returns "not-equal" / "ok" / "timed-out".
    pub fn wait(&self, agent: u64, offset: usize, bpe: usize, expected: u64, mask: u64,
                timeout: Option<std::time::Duration>) -> &'static str {
        use std::time::Instant;
        let id = self.next_waiter.fetch_add(1, Ordering::Relaxed);
        let mut st = self.state.lock().unwrap();
        st.waiters.push(SharedWaiter { id, agent, offset, woken: false });
        let deadline = timeout.and_then(|d| Instant::now().checked_add(d));
        // Spec order: read the value BEFORE blocking; mismatch → "not-equal".
        // Registering the waiter under the same lock hold first only closes
        // the missed-wakeup window — it does not change this check.
        let got = match st.bytes.get(offset..offset.checked_add(bpe).unwrap_or(usize::MAX)) {
            Some(src) => {
                let mut a = [0u8; 8];
                a[..bpe].copy_from_slice(src);
                u64::from_le_bytes(a)
            }
            None => 0,
        };
        if (got & mask) != (expected & mask) {
            st.waiters.retain(|w| w.id != id);
            return "not-equal";
        }
        // Once parked, a value change without notify must NOT produce
        // "not-equal" (no-spurious-wakeup tests): only wake → "ok",
        // deadline/shutdown → "timed-out".
        let result = loop {
            if st.waiters.iter().any(|w| w.id == id && w.woken) { break "ok"; }
            if self.dead.load(Ordering::SeqCst) { break "timed-out"; }
            if let Some(dl) = deadline {
                let now = Instant::now();
                if dl <= now { break "timed-out"; }
                let (s2, res) = self.cond.wait_timeout(st, dl - now).unwrap();
                st = s2;
                if res.timed_out() { break "timed-out"; }
            } else {
                st = self.cond.wait(st).unwrap();
            }
        };
        st.waiters.retain(|w| w.id != id);
        result
    }
}

/// One buffer's backing store.
#[derive(Debug)]
pub struct BufferData {
    /// Plain (non-shared) bytes. Shared buffers keep their bytes inside
    /// `shared` and leave this empty.
    pub bytes: Vec<u8>,
    /// Detached buffers have no bytes; every view operation on them throws.
    pub detached: bool,
    pub immutable: bool,
    /// `Some(max)` for resizable buffers (`new ArrayBuffer(n, {maxByteLength})`).
    pub max_byte_length: Option<usize>,
    /// `Some` for SharedArrayBuffer: the cross-agent shared backing store.
    pub shared: Option<Arc<SharedBacking>>,
}

// Manual Clone: the shared backing is shared by Arc, never deep-copied.
impl Clone for BufferData {
    fn clone(&self) -> Self {
        Self {
            bytes: self.bytes.clone(),
            detached: self.detached,
            immutable: self.immutable,
            max_byte_length: self.max_byte_length,
            shared: self.shared.clone(),
        }
    }
}

/// Side table: buffer object id -> backing store.
#[derive(Debug, Default)]
pub struct BufferTable {
    map: FxHashMap<usize, BufferData>,
    /// Monotonic backing lifetime generation (nonzero after first mutation).
    backing_epoch: u64,
}


/// A *borrow-scoped* lease of a fixed, non-shared ArrayBuffer backing.
///
/// Holding `&mut BufferTable` for the entire lifetime is the stability
/// guard: safe Rust cannot detach, resize, transfer, remove, or GC-remap the
/// backing while the lease is live. The backing bytes live in a Vec, outside
/// moving-GC object memory, and the table's GC remapper requires the same
/// exclusive borrow. No raw native pointer may escape this lifetime.
///
/// This is deliberately !Send: parallel execution requires a separate
/// ownership and worker-lifetime protocol (P5B). A numerical epoch alone
/// does *not* pin memory, and cannot substitute for this exclusive borrow.
#[derive(Debug)]
pub struct BackingLease<'a> {
    pub buffer_identity: usize,
    pub backing_identity: usize,
    pub captured_epoch: u64,
    pub view_byte_offset: usize,
    pub view_length: usize,
    pub element_kind: ElemType,
    base_address: NonNull<u8>,
    backing: &'a mut [u8],
    _not_send: PhantomData<Rc<()>>,
}

/// Refusal is mandatory for a backing whose native lifetime cannot be proved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeaseError {
    Missing,
    Detached,
    Shared,
    Resizable,
    Immutable,
    Misaligned,
    Overflow,
    OutOfBounds,
}

impl<'a> BackingLease<'a> {
    /// Entire allocation byte length captured under exclusive ownership.
    pub fn byte_length(&self) -> usize { self.backing.len() }

    /// Borrow-scoped writable view; code that calls into JavaScript must
    /// relinquish this borrow and leave the native region first.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        let start = self.view_byte_offset;
        let end = start + self.view_length * self.element_kind.bpe();
        &mut self.backing[start..end]
    }

    /// Native pointer stays valid ONLY while this lease is held. Callers must
    /// not retain it across callback, GC, deopt, exception or lease release.
    pub fn base_address(&self) -> NonNull<u8> { self.base_address }

    /// Checked element-index extrema for s*i+offset, 0 <= i < trip_count.
    /// Returns inclusive (min,max) indices or an empty range for zero trips.
    /// All multiplication and additions use checked i128 arithmetic.
    pub fn affine_extrema(&self, stride: i128, offset: i128, trip_count: u64)
        -> Result<Option<(usize, usize)>, LeaseError>
    {
        if trip_count == 0 { return Ok(None); }
        let last = stride.checked_mul(i128::from(trip_count - 1))
            .and_then(|v| v.checked_add(offset)).ok_or(LeaseError::Overflow)?;
        let lo = offset.min(last);
        let hi = offset.max(last);
        if lo < 0 { return Err(LeaseError::OutOfBounds); }
        let lo = usize::try_from(lo).map_err(|_| LeaseError::Overflow)?;
        let hi = usize::try_from(hi).map_err(|_| LeaseError::Overflow)?;
        if hi >= self.view_length { return Err(LeaseError::OutOfBounds); }
        // Validate full element width and base offset, not just element index.
        let end = hi.checked_add(1).and_then(|v| v.checked_mul(self.element_kind.bpe()))
            .and_then(|v| v.checked_add(self.view_byte_offset)).ok_or(LeaseError::Overflow)?;
        if end > self.byte_length() { return Err(LeaseError::OutOfBounds); }
        Ok(Some((lo, hi)))
    }
}

/// TypedArray element type (ES §23.2): bytes-per-element and the
/// little-endian wire encoding of one element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElemType {
    I8,
    U8,
    U8C,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
    F16, // Float16Array (binary16 on the wire, converted at access time)
    I64, // BigInt64Array
    U64, // BigUint64Array
}

impl ElemType {
    /// The constructor name for this element type, if any.
    pub fn ctor_name(self) -> &'static str {
        match self {
            ElemType::I8 => "Int8Array",
            ElemType::U8 => "Uint8Array",
            ElemType::U8C => "Uint8ClampedArray",
            ElemType::I16 => "Int16Array",
            ElemType::U16 => "Uint16Array",
            ElemType::I32 => "Int32Array",
            ElemType::U32 => "Uint32Array",
            ElemType::F32 => "Float32Array",
            ElemType::F64 => "Float64Array",
            ElemType::F16 => "Float16Array",
            ElemType::I64 => "BigInt64Array",
            ElemType::U64 => "BigUint64Array",
        }
    }

    /// The element type for a TypedArray constructor name.
    pub fn from_ctor(name: &str) -> Option<ElemType> {
        Some(match name {
            "Int8Array" => ElemType::I8,
            "Uint8Array" => ElemType::U8,
            "Uint8ClampedArray" => ElemType::U8C,
            "Int16Array" => ElemType::I16,
            "Uint16Array" => ElemType::U16,
            "Int32Array" => ElemType::I32,
            "Uint32Array" => ElemType::U32,
            "Float32Array" => ElemType::F32,
            "Float64Array" => ElemType::F64,
            "Float16Array" => ElemType::F16,
            "BigInt64Array" => ElemType::I64,
            "BigUint64Array" => ElemType::U64,
            _ => return None,
        })
    }

    pub fn bpe(self) -> usize {
        match self {
            ElemType::I8 | ElemType::U8 | ElemType::U8C => 1,
            ElemType::I16 | ElemType::U16 => 2,
            ElemType::I32 | ElemType::U32 | ElemType::F32 => 4,
            ElemType::F16 => 2,
            ElemType::F64 | ElemType::I64 | ElemType::U64 => 8,
        }
    }

    pub fn from_dataview_suffix(s:&str)->Option<Self>{
        Self::from_ctor(&format!("{s}Array")).filter(|t|*t!=Self::U8C)
    }

    pub fn is_bigint(self) -> bool {
        matches!(self, ElemType::I64 | ElemType::U64)
    }
}

impl BufferTable {
    pub fn backing_epoch(&self) -> u64 { self.backing_epoch }

    fn bump_backing_epoch(&mut self) {
        self.backing_epoch = self.backing_epoch.checked_add(1)
            .expect("backing epoch exhausted; native leases must refuse");
    }

    /// Acquire exclusive storage stability and capture its generation.
    ///
    /// Reject resizable, growable, SharedArrayBuffer and detached stores.
    /// These cannot be exposed to P4/P5 native kernels until a separate
    /// mutation/concurrency protocol has been verified.
    pub fn acquire_backing_lease(&mut self, id: usize, offset: usize,
        len: usize, kind: ElemType) -> Result<BackingLease<'_>, LeaseError>
    {
        let captured_epoch = self.backing_epoch;
        let data = self.map.get_mut(&id).ok_or(LeaseError::Missing)?;
        if data.detached { return Err(LeaseError::Detached); }
        if data.shared.is_some() { return Err(LeaseError::Shared); }
        if data.immutable { return Err(LeaseError::Immutable); }
        if data.max_byte_length.is_some() { return Err(LeaseError::Resizable); }
        let elem_bytes = kind.bpe();
        if offset % elem_bytes != 0 { return Err(LeaseError::Misaligned); }
        let bytes = len.checked_mul(elem_bytes).ok_or(LeaseError::Overflow)?;
        let end = offset.checked_add(bytes).ok_or(LeaseError::Overflow)?;
        if end > data.bytes.len() { return Err(LeaseError::OutOfBounds); }
        let base = data.bytes.as_mut_ptr();
        // Zero-length backing is valid: Vec::as_mut_ptr is non-null and
        // the one-past pointer is never dereferenced.
        let view_base = unsafe { base.add(offset) };
        let base_address = NonNull::new(view_base).ok_or(LeaseError::Missing)?;
        Ok(BackingLease {
            buffer_identity: id,
            backing_identity: base as usize,
            captured_epoch,
            view_byte_offset: offset,
            view_length: len,
            element_kind: kind,
            base_address,
            backing: &mut data.bytes,
            _not_send: PhantomData,
        })
    }

    pub fn new() -> Self {
        Self { map: FxHashMap::default(), backing_epoch: 0 }
    }

    pub fn insert(&mut self, id: usize, bytes: Vec<u8>, max_byte_length: Option<usize>) {
        self.bump_backing_epoch();
        self.map.insert(
            id,
            BufferData { bytes, detached: false, immutable: false, max_byte_length, shared: None },
        );
    }

    /// Install a cross-agent shared backing store (SharedArrayBuffer).
    pub fn insert_shared(&mut self, id: usize, backing: Arc<SharedBacking>) {
        self.bump_backing_epoch();
        let max = backing.max();
        self.map.insert(
            id,
            BufferData { bytes: Vec::new(), detached: false, immutable: false, max_byte_length: max, shared: Some(backing) },
        );
    }

    pub fn get(&self, id: usize) -> Option<&BufferData> {
        self.map.get(&id)
    }

    pub fn get_mut(&mut self, id: usize) -> Option<&mut BufferData> {
        self.bump_backing_epoch();
        self.map.get_mut(&id)
    }

    /// The shared backing of a SharedArrayBuffer, if this id is one.
    pub fn shared_backing(&self, id: usize) -> Option<Arc<SharedBacking>> {
        self.map.get(&id).and_then(|b| b.shared.clone())
    }

    pub fn take(&mut self,id:usize)->Option<BufferData>{
        self.bump_backing_epoch();self.map.remove(&id)}

    /// Move a live backing store to a new object id. Used when a builtin
    /// superclass constructor installs its internal slots on the preallocated
    /// derived instance (ES OrdinaryCreateFromConstructor): the temporary
    /// object the builtin allocated is discarded, so its bytes/shared Arc
    /// must follow the instance that keeps them observable.
    pub fn rekey(&mut self, from: usize, to: usize) {
        self.bump_backing_epoch();
        if from == to || self.map.contains_key(&to) {
            return;
        }
        if let Some(data) = self.map.remove(&from) {
            self.map.insert(to, data);
        }
    }

    pub fn remove(&mut self, id: usize) {
        self.bump_backing_epoch();
        self.map.remove(&id);
    }

    /// Transfer a non-shared mutable backing store to a fresh buffer ID.
    /// Reserve before detaching so allocation failure leaves the source
    /// intact. Reuse the original byte allocation where possible.
    pub fn transfer(&mut self,source:usize,dest:usize,len:usize,preserve_max:bool,immutable:bool)->Result<(),String>{
        self.bump_backing_epoch();
        if source==dest || self.map.contains_key(&dest){return Err("invalid transfer destination".into());}
        let old=self.map.get_mut(&source).ok_or("TypeError: missing ArrayBuffer")?;
        if old.shared.is_some()||old.detached||old.immutable{return Err("TypeError: incompatible ArrayBuffer transfer".into());}
        let max=if preserve_max{old.max_byte_length}else{None};
        if max.is_some_and(|m|len>m){return Err("RangeError: transferred length exceeds maxByteLength".into());}
        if len>old.bytes.len(){
            old.bytes.try_reserve_exact(len-old.bytes.len()).map_err(|_|"RangeError: ArrayBuffer allocation failed".to_string())?;
        }
        let mut bytes=std::mem::take(&mut old.bytes);
        bytes.resize(len,0);
        old.detached=true;
        self.map.insert(dest,BufferData{bytes,detached:false,immutable,max_byte_length:max,shared:None});
        Ok(())
    }

    /// Re-key live backing stores after heap compaction. Move byte vectors
    /// and shared Arcs rather than cloning them; dead buffers are dropped.
    /// The collector must have traced every view's buffer reference first.
    pub fn remap_live(&mut self, remap: &[usize]) {
        self.bump_backing_epoch();
        let old=std::mem::take(&mut self.map);
        self.map=old.into_iter().filter_map(|(id,data)| {
            remap.get(id).copied().filter(|&id|id!=usize::MAX).map(|id|(id,data))
        }).collect();
    }

    /// Effective view length; None denotes detached or out-of-bounds.
    /// A valid zero-length view is distinct from an invalid view.
    pub fn view_length(&self,id:usize,offset:usize,length:usize,bpe:usize,tracking:bool)->Option<usize>{
        if bpe==0||self.get(id).is_none()||self.is_detached(id){return None;}
        let remaining=self.byte_len(id).checked_sub(offset)?;
        if tracking{return Some(remaining/bpe);}
        (length.checked_mul(bpe)?<=remaining).then_some(length)
    }

    /// The live byte length (0 when detached or unknown).
    pub fn byte_len(&self, id: usize) -> usize {
        match self.map.get(&id) {
            Some(b) if !b.detached => match &b.shared {
                Some(s) => s.byte_len(),
                None => b.bytes.len(),
            },
            _ => 0,
        }
    }

    pub fn is_detached(&self, id: usize) -> bool {
        matches!(self.map.get(&id), Some(b) if b.detached)
    }

    pub fn detach(&mut self, id: usize) {
        self.bump_backing_epoch();
        if let Some(b) = self.map.get_mut(&id) {
            if b.immutable {return;}
            b.detached = true;
            b.bytes = Vec::new();
            if let Some(s) = &b.shared {
                {
                    let mut st = s.state.lock().unwrap();
                    st.bytes.clear();
                    st.waiters.clear();
                }
                s.cond.notify_all();
            }
        }
    }

    /// Resize a resizable buffer (zero-fill on grow). Returns false when the
    /// buffer is not resizable or the new length exceeds maxByteLength.
    pub fn resize(&mut self, id: usize, new_len: usize) -> bool {
        self.bump_backing_epoch();
        let Some(b) = self.map.get_mut(&id) else { return false };
        if b.detached || b.immutable {
            return false;
        }
        if let Some(s) = &b.shared {
            let ok = s.grow(new_len);
            if ok { b.max_byte_length = s.max(); }
            return ok;
        }
        if let Some(max) = b.max_byte_length {
            if new_len > max {
                return false;
            }
        } else {
            return false;
        }
        if new_len > b.bytes.len() && b.bytes.try_reserve_exact(new_len - b.bytes.len()).is_err() {
            return false;
        }
        b.bytes.resize(new_len, 0);
        true
    }

    // ---- shared-aware bulk accessors (used by TypedArray/DataView bulk ops) ----

    /// Copy out `len` bytes at `off` (None when missing/detached/out-of-bounds).
    pub fn read_range(&self, id: usize, off: usize, len: usize) -> Option<Vec<u8>> {
        let b = self.map.get(&id)?;
        if b.detached { return None; }
        let end = off.checked_add(len)?;
        if let Some(s) = &b.shared {
            let st = s.state.lock().unwrap();
            return st.bytes.get(off..end).map(|s| s.to_vec());
        }
        b.bytes.get(off..end).map(|s| s.to_vec())
    }

    /// Write `data` at `off` (false when missing/detached/immutable/out-of-bounds).
    pub fn write_range(&mut self, id: usize, off: usize, data: &[u8]) -> bool {
        let Some(b) = self.map.get_mut(&id) else { return false };
        if b.detached || b.immutable { return false; }
        let Some(end) = off.checked_add(data.len()) else { return false };
        if let Some(s) = &b.shared {
            let mut st = s.state.lock().unwrap();
            if end > st.bytes.len() { return false; }
            st.bytes[off..end].copy_from_slice(data);
            return true;
        }
        if end > b.bytes.len() { return false; }
        b.bytes[off..end].copy_from_slice(data);
        true
    }

    /// Reverse fixed-width elements without decoding their numeric values.
    /// Validate the entire range before mutation, preserving NaN payloads.
    pub fn reverse_elements(&mut self,id:usize,offset:usize,len:usize,bpe:usize)->bool{
        if bpe==0||self.get(id).is_none_or(|b|b.immutable){return false;}
        self.with_bytes_mut(id,|data|{
            let Some(end)=len.checked_mul(bpe).and_then(|n|offset.checked_add(n))else{return false;};
            if end>data.len(){return false;}
            for i in 0..len/2{
                let a=offset+i*bpe;let b=offset+(len-1-i)*bpe;
                for j in 0..bpe{data.swap(a+j,b+j);}
            }
            true
        }).unwrap_or(false)
    }

    /// Fill an element range using one already-converted raw value.
    pub fn fill_elements(&mut self,id:usize,offset:usize,len:usize,bpe:usize,bits:u64)->bool{
        if !(1..=8).contains(&bpe)||self.get(id).is_none_or(|b|b.immutable){return false;}
        let pattern=bits.to_le_bytes();
        self.with_bytes_mut(id,|data|{
            let Some(end)=len.checked_mul(bpe).and_then(|n|offset.checked_add(n))else{return false;};
            let Some(dst)=data.get_mut(offset..end)else{return false;};
            for elem in dst.chunks_exact_mut(bpe){elem.copy_from_slice(&pattern[..bpe]);}
            true
        }).unwrap_or(false)
    }

    /// Copy raw bytes, preserving payload bits and overlapping-source semantics.
    pub fn copy_elements(&mut self,src:usize,src_off:usize,dst:usize,dst_off:usize,count:usize,bpe:usize)->bool{
        let Some(n)=count.checked_mul(bpe)else{return false;};
        if src==dst{return self.move_range(src,src_off,dst_off,n);}
        let Some(bytes)=self.read_range(src,src_off,n)else{return false;};
        self.write_range(dst,dst_off,&bytes)
    }

    /// In-buffer byte move (`copy_within`); false on any failure.
    pub fn move_range(&mut self, id: usize, src: usize, dst: usize, len: usize) -> bool {
        if self.get(id).is_none_or(|b|b.immutable){return false;}
        self.with_bytes_mut(id, |b| {
            let Some(end) = src.checked_add(len) else { return false };
            if end > b.len() || dst.checked_add(len).is_none_or(|e| e > b.len()) { return false; }
            b.copy_within(src..end, dst);
            true
        }).unwrap_or(false)
    }

    /// Run `f` with the live bytes (shared or plain); None when missing/detached.
    pub fn with_bytes<R>(&self, id: usize, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        let b = self.map.get(&id)?;
        if b.detached { return None; }
        if let Some(s) = &b.shared {
            let st = s.state.lock().unwrap();
            return Some(f(&st.bytes));
        }
        Some(f(&b.bytes))
    }

    /// Run `f` with mutable access to the live bytes; None when missing/detached.
    pub fn with_bytes_mut<R>(&mut self, id: usize, f: impl FnOnce(&mut [u8]) -> R) -> Option<R> {
        let b = self.map.get_mut(&id)?;
        if b.detached { return None; }
        if let Some(s) = &b.shared {
            let mut st = s.state.lock().unwrap();
            return Some(f(&mut st.bytes));
        }
        Some(f(&mut b.bytes))
    }

    /// Raw little-endian atomic read of `bpe` bytes at `off`.
    pub fn read_view_bits(&self,id:usize,off:usize,ty:ElemType,little:bool)->Option<u64>{
        let size=ty.bpe();
        let bits=self.read_raw_le(id,off,size)?;
        Some(if little{bits}else{bits.swap_bytes() >> (64-size*8)})
    }
    pub fn write_view_bits(&mut self,id:usize,off:usize,ty:ElemType,little:bool,bits:u64)->bool{
        let size=ty.bpe();
        let bits=if little{bits}else{(bits << (64-size*8)).swap_bytes()};
        self.write_raw_le(id,off,size,bits)
    }

    pub fn read_raw_le(&self, id: usize, off: usize, bpe: usize) -> Option<u64> {
        let b = self.map.get(&id)?;
        if b.detached { return None; }
        if let Some(s) = &b.shared {
            return s.read_le(off, bpe);
        }
        let src = b.bytes.get(off..off.checked_add(bpe)?)?;
        let mut a = [0u8; 8];
        a[..bpe].copy_from_slice(src);
        Some(u64::from_le_bytes(a))
    }

    /// Replace the plain (non-shared) bytes of a buffer (sliceToImmutable /
    /// transfer). False for shared or unknown buffers.
    pub fn replace_bytes(&mut self, id: usize, data: Vec<u8>, immutable: bool) -> bool {
        self.bump_backing_epoch();
        let Some(b) = self.map.get_mut(&id) else { return false };
        if b.shared.is_some() { return false; }
        b.bytes = data;
        b.immutable = immutable;
        true
    }

    /// Atomic read-modify-write of raw LE bytes. Shared buffers perform the
    /// read+write under one lock hold (true cross-agent atomicity); plain
    /// buffers are single-agent, so a separate read then write is equivalent.
    /// Returns the old value, or None when missing/detached/out-of-bounds.
    pub fn rmw_raw_le(&mut self, id: usize, off: usize, bpe: usize,
                      f: impl FnOnce(u64) -> Option<u64>) -> Option<u64> {
        let shared = self.map.get(&id).and_then(|b| if b.detached { None } else { b.shared.clone() });
        if let Some(s) = shared {
            return s.rmw_le(off, bpe, f);
        }
        let b = self.map.get(&id)?;
        if b.detached { return None; }
        let end = off.checked_add(bpe)?;
        let src = b.bytes.get(off..end)?;
        let mut a = [0u8; 8];
        a[..bpe].copy_from_slice(src);
        let old = u64::from_le_bytes(a);
        if let Some(new) = f(old) {
            let b = self.map.get_mut(&id).unwrap();
            if b.immutable { return None; }
            let dst = b.bytes.get_mut(off..end).unwrap();
            dst.copy_from_slice(&new.to_le_bytes()[..bpe]);
        }
        Some(old)
    }

    /// Raw little-endian atomic write of `bpe` bytes at `off`.
    pub fn write_raw_le(&mut self, id: usize, off: usize, bpe: usize, bits: u64) -> bool {
        let Some(b) = self.map.get_mut(&id) else { return false };
        if b.detached || b.immutable { return false; }
        if let Some(s) = &b.shared {
            return s.write_le(off, bpe, bits);
        }
        let Some(end) = off.checked_add(bpe) else { return false };
        let Some(dst) = b.bytes.get_mut(off..end) else { return false };
        dst.copy_from_slice(&bits.to_le_bytes()[..bpe]);
        true
    }

    // ---- raw little-endian accessors (None when out of bounds) ----

    fn rd<const N: usize>(&self, id: usize, off: usize, le: bool) -> Option<[u8; N]> {
        let b = self.map.get(&id)?;
        if b.detached {
            return None;
        }
        let end = off.checked_add(N)?;
        let mut a = [0u8; N];
        // The bytes are copied while the lock is held: the guard `st` is a
        // local of this block, so a slice borrowed from it cannot outlive it.
        if let Some(s) = &b.shared {
            let st = s.state.lock().unwrap();
            let src = st.bytes.get(off..end)?;
            if le {
                a.copy_from_slice(src);
            } else {
                for (i, byte) in src.iter().enumerate() {
                    a[N - 1 - i] = *byte;
                }
            }
        } else {
            let src = b.bytes.get(off..end)?;
            if le {
                a.copy_from_slice(src);
            } else {
                for (i, byte) in src.iter().enumerate() {
                    a[N - 1 - i] = *byte;
                }
            }
        }
        Some(a)
    }

    fn wr<const N: usize>(&mut self, id: usize, off: usize, bytes: [u8; N], le: bool) -> bool {
        let Some(b) = self.map.get_mut(&id) else { return false };
        if b.detached || b.immutable {
            return false;
        }
        let end = match off.checked_add(N) {
            Some(e) => e,
            None => return false,
        };
        if let Some(s) = &b.shared {
            let mut st = s.state.lock().unwrap();
            let Some(dst) = st.bytes.get_mut(off..end) else { return false };
            if le {
                dst.copy_from_slice(&bytes);
            } else {
                for (i, byte) in bytes.iter().enumerate() {
                    dst[i] = *byte;
                }
            }
            return true;
        }
        if end > b.bytes.len() {
            return false;
        }
        if le {
            b.bytes[off..end].copy_from_slice(&bytes);
        } else {
            for (i, byte) in bytes.iter().enumerate() {
                b.bytes[off + i] = *byte;
            }
        }
        true
    }

    pub fn read_i8(&self, id: usize, off: usize) -> Option<i8> {
        self.rd::<1>(id, off, true).map(|a| a[0] as i8)
    }
    pub fn read_u8(&self, id: usize, off: usize) -> Option<u8> {
        self.rd::<1>(id, off, true).map(|a| a[0])
    }
    pub fn read_i16(&self, id: usize, off: usize, le: bool) -> Option<i16> {
        self.rd::<2>(id, off, le).map(|a| i16::from_ne_bytes(a))
    }
    pub fn read_u16(&self, id: usize, off: usize, le: bool) -> Option<u16> {
        self.rd::<2>(id, off, le).map(|a| u16::from_ne_bytes(a))
    }
    pub fn read_i32(&self, id: usize, off: usize, le: bool) -> Option<i32> {
        self.rd::<4>(id, off, le).map(|a| i32::from_ne_bytes(a))
    }
    pub fn read_u32(&self, id: usize, off: usize, le: bool) -> Option<u32> {
        self.rd::<4>(id, off, le).map(|a| u32::from_ne_bytes(a))
    }
    pub fn read_i64(&self, id: usize, off: usize, le: bool) -> Option<i64> {
        self.rd::<8>(id, off, le).map(|a| i64::from_ne_bytes(a))
    }
    pub fn read_u64(&self, id: usize, off: usize, le: bool) -> Option<u64> {
        self.rd::<8>(id, off, le).map(|a| u64::from_ne_bytes(a))
    }
    pub fn read_f32(&self, id: usize, off: usize, le: bool) -> Option<f32> {
        self.rd::<4>(id, off, le).map(|a| f32::from_ne_bytes(a))
    }
    pub fn read_f64(&self, id: usize, off: usize, le: bool) -> Option<f64> {
        self.rd::<8>(id, off, le).map(|a| f64::from_ne_bytes(a))
    }

    pub fn write_i8(&mut self, id: usize, off: usize, v: i8) -> bool {
        self.wr::<1>(id, off, [v as u8], true)
    }
    pub fn write_u8(&mut self, id: usize, off: usize, v: u8) -> bool {
        self.wr::<1>(id, off, [v], true)
    }
    pub fn write_i16(&mut self, id: usize, off: usize, v: i16, le: bool) -> bool {
        self.wr::<2>(id, off, v.to_ne_bytes(), le)
    }
    pub fn write_u16(&mut self, id: usize, off: usize, v: u16, le: bool) -> bool {
        self.wr::<2>(id, off, v.to_ne_bytes(), le)
    }
    pub fn write_i32(&mut self, id: usize, off: usize, v: i32, le: bool) -> bool {
        self.wr::<4>(id, off, v.to_ne_bytes(), le)
    }
    pub fn write_u32(&mut self, id: usize, off: usize, v: u32, le: bool) -> bool {
        self.wr::<4>(id, off, v.to_ne_bytes(), le)
    }
    pub fn write_i64(&mut self, id: usize, off: usize, v: i64, le: bool) -> bool {
        self.wr::<8>(id, off, v.to_ne_bytes(), le)
    }
    pub fn write_u64(&mut self, id: usize, off: usize, v: u64, le: bool) -> bool {
        self.wr::<8>(id, off, v.to_ne_bytes(), le)
    }
    pub fn write_f32(&mut self, id: usize, off: usize, v: f32, le: bool) -> bool {
        self.wr::<4>(id, off, v.to_ne_bytes(), le)
    }
    pub fn write_f64(&mut self, id: usize, off: usize, v: f64, le: bool) -> bool {
        self.wr::<8>(id, off, v.to_ne_bytes(), le)
    }

    /// Read one element of `ty` at element index `i` of a view starting at
    /// `byte_offset`. Returns the raw little-endian bytes of the element.
    pub fn read_elem(&self, id: usize, byte_offset: usize, ty: ElemType, i: usize) -> Option<[u8;8]> {
        let bpe = ty.bpe();
        let off = byte_offset.checked_add(i.checked_mul(bpe)?)?;
        let b = self.map.get(&id)?;
        if b.detached {
            return None;
        }
        let end = off.checked_add(bpe)?;
        let mut raw = [0u8; 8];
        // Copy under the lock (the guard is block-local; see `rd`).
        if let Some(s) = &b.shared {
            let st = s.state.lock().unwrap();
            raw[..bpe].copy_from_slice(st.bytes.get(off..end)?);
        } else {
            raw[..bpe].copy_from_slice(b.bytes.get(off..end)?);
        }
        Some(raw)
    }

    /// Write one element (raw little-endian bytes) at element index `i`.
    pub fn write_elem(&mut self, id: usize, byte_offset: usize, ty: ElemType, i: usize, raw: &[u8]) -> bool {
        let bpe = ty.bpe();
        if raw.len() != bpe {
            return false;
        }
        let off = match i.checked_mul(bpe).and_then(|n| byte_offset.checked_add(n)) {
            Some(o) => o,
            None => return false,
        };
        let b = match self.map.get_mut(&id) {
            Some(b) => b,
            None => return false,
        };
        if b.detached || b.immutable {
            return false;
        }
        let end = match off.checked_add(bpe) {
            Some(e) => e,
            None => return false,
        };
        if let Some(s) = &b.shared {
            let mut st = s.state.lock().unwrap();
            let Some(dst) = st.bytes.get_mut(off..end) else { return false };
            dst.copy_from_slice(raw);
            return true;
        }
        if end > b.bytes.len() {
            return false;
        }
        b.bytes[off..end].copy_from_slice(raw);
        true
    }
}

/// ECMAScript ToUintN / ToIntN reduction of IEEE-754 Number values.
#[inline]
pub fn integer_modulo(n:f64,bits:u32)->u64 {
    if !n.is_finite() || n==0.0 { return 0; }
    n.trunc().rem_euclid(2f64.powi(bits as i32)) as u64
}

/// The reference TypedArray numeric element encoding; BigInt uses a
/// separate lossless conversion and must never pass through Number.
pub fn number_element_bits(ty:ElemType,n:f64)->Option<u64>{
    Some(match ty{
        ElemType::I8|ElemType::U8=>integer_modulo(n,8),
        ElemType::U8C=>if n.is_nan(){0}else{n.clamp(0.0,255.0).round_ties_even() as u64},
        ElemType::I16|ElemType::U16=>integer_modulo(n,16),
        ElemType::I32|ElemType::U32=>integer_modulo(n,32),
        ElemType::F32=>(n as f32).to_bits() as u64,
        ElemType::F64=>n.to_bits(),
        ElemType::F16=>crate::runtime::number::f64_to_f16(n) as u64,
        ElemType::I64|ElemType::U64=>return None,
    })
}
pub fn number_element_from_bits(ty:ElemType,bits:u64)->Option<f64>{
    Some(match ty{
        ElemType::I8=>bits as i8 as f64,
        ElemType::U8|ElemType::U8C=>bits as u8 as f64,
        ElemType::I16=>bits as i16 as f64,
        ElemType::U16=>bits as u16 as f64,
        ElemType::I32=>bits as i32 as f64,
        ElemType::U32=>bits as u32 as f64,
        ElemType::F32=>f32::from_bits(bits as u32) as f64,
        ElemType::F64=>f64::from_bits(bits),
        ElemType::F16=>crate::runtime::number::f16_to_f64(bits as u16),
        ElemType::I64|ElemType::U64=>return None,
    })
}
/// Stable bottom-up merge cursor shared by synchronous reference calls and
/// suspended VM guest comparisons. Stores indices only, never guest values.
#[derive(Debug,Clone)]
pub struct StableMergeOrder{
    order:Vec<usize>, next:Vec<usize>, width:usize,
    left:usize, i:usize, j:usize, mid:usize, end:usize,
}
impl StableMergeOrder{
    pub fn new(len:usize)->Result<Self,String>{
        let mut order=Vec::new();let mut next=Vec::new();
        order.try_reserve_exact(len).map_err(|_|"RangeError: sort allocation failed")?;
        next.try_reserve_exact(len).map_err(|_|"RangeError: sort allocation failed")?;
        order.extend(0..len);
        Ok(Self{order,next,width:1,left:0,i:0,j:1.min(len),mid:1.min(len),end:2.min(len)})
    }
    /// Advance exhausted runs automatically; otherwise request one comparison.
    pub fn pair(&mut self)->Option<(usize,usize)>{
        let len=self.order.len();
        while self.width<len{
            if self.left>=len{
                std::mem::swap(&mut self.order,&mut self.next);
                self.next.clear();self.width=self.width.saturating_mul(2);self.left=0;
                self.i=0;self.mid=self.width.min(len);self.j=self.mid;self.end=self.mid.saturating_add(self.width).min(len);
                continue;
            }
            if self.i==self.mid&&self.j==self.end{
                self.left=self.end;self.i=self.left;self.mid=self.left.saturating_add(self.width).min(len);self.j=self.mid;self.end=self.mid.saturating_add(self.width).min(len);
                continue;
            }
            if self.i==self.mid{self.accept(false);continue;}
            if self.j==self.end{self.accept(true);continue;}
            return Some((self.order[self.i],self.order[self.j]));
        }
        None
    }
    pub fn accept(&mut self,left:bool){
        let index=if left{let i=self.i;self.i+=1;i}else{let j=self.j;self.j+=1;j};
        self.next.push(self.order[index]);
    }
    pub fn order(&self)->&[usize]{&self.order}
}

/// Materialize a prefix of the sorted original bytes, preserving raw bits.
pub fn permute_typed_bytes(snapshot:&[u8],bpe:usize,order:&[usize],count:usize)->Result<Vec<u8>,String>{
    let count=count.min(order.len());
    let n=count.checked_mul(bpe).ok_or("RangeError: sort allocation failed")?;
    let mut out=Vec::new();out.try_reserve_exact(n).map_err(|_|"RangeError: sort allocation failed")?;
    for &i in order.iter().take(count){
        let start=i.checked_mul(bpe).ok_or("invalid sort index")?;
        let end=start.checked_add(bpe).ok_or("invalid sort index")?;
        out.extend_from_slice(snapshot.get(start..end).ok_or("invalid sort snapshot")?);
    }
    Ok(out)
}

/// Compare typed numeric elements without losing BigInt precision, signed
/// zero ordering, or the stable equivalence class of all NaN payloads.
pub fn compare_typed_bits(ty:ElemType,a:u64,b:u64)->std::cmp::Ordering{
    use std::cmp::Ordering;
    match ty{
        ElemType::I64=>(a as i64).cmp(&(b as i64)),
        ElemType::U64=>a.cmp(&b),
        _=>{
            let x=number_element_from_bits(ty,a).unwrap_or(f64::NAN);
            let y=number_element_from_bits(ty,b).unwrap_or(f64::NAN);
            if x.is_nan(){return if y.is_nan(){Ordering::Equal}else{Ordering::Greater};}
            if y.is_nan(){return Ordering::Less;}
            if x==0.0&&y==0.0{return y.is_sign_negative().cmp(&x.is_sign_negative());}
            x.partial_cmp(&y).unwrap_or(Ordering::Equal)
        }
    }
}

/// Stable default TypedArray sort of a byte snapshot. Keys retain their
/// original bits: comparing decoded numeric values never rewrites payloads.
pub fn typed_default_sort(snapshot:&[u8],ty:ElemType)->Result<Vec<u8>,String>{
    let bpe=ty.bpe();
    if snapshot.len()%bpe!=0{return Err("invalid TypedArray sort snapshot".into());}
    let mut bits=Vec::new();
    bits.try_reserve_exact(snapshot.len()/bpe).map_err(|_|"RangeError: TypedArray sort allocation failed")?;
    for chunk in snapshot.chunks_exact(bpe){
        let mut raw=[0u8;8];raw[..bpe].copy_from_slice(chunk);bits.push(u64::from_le_bytes(raw));
    }
    bits.sort_by(|a,b|compare_typed_bits(ty,*a,*b));
    let mut out=Vec::new();
    out.try_reserve_exact(snapshot.len()).map_err(|_|"RangeError: TypedArray sort allocation failed")?;
    for raw in bits{out.extend_from_slice(&raw.to_le_bytes()[..bpe]);}
    Ok(out)
}

#[cfg(test)]
mod number_element_conversion_tests {
    use super::*;
    fn cv(t:ElemType,x:f64)->f64{number_element_from_bits(t,number_element_bits(t,x).unwrap()).unwrap()}
    #[test]
    fn typed_numeric_conversion_edges(){
        assert_eq!(cv(ElemType::U8,-1.9),255.);
        assert_eq!(cv(ElemType::U8C,2.5),2.);
        assert_eq!(cv(ElemType::U8C,3.5),4.);
        assert_eq!(cv(ElemType::U32,-1.),4294967295.);
        assert_eq!(cv(ElemType::I32,4294967295.),-1.);
        assert_eq!(cv(ElemType::I16,f64::INFINITY),0.);
        assert_eq!(cv(ElemType::F32,16777217.),16777216.);
        assert_eq!(cv(ElemType::F16,2049.),2048.);
        assert!(cv(ElemType::F32,f64::NAN).is_nan());
        assert_eq!(cv(ElemType::F64,-0.).to_bits(),(-0.0f64).to_bits());
        assert!(number_element_bits(ElemType::I64,1.).is_none());
    }
}

#[cfg(test)]
mod view_storage_tests {
    use super::*;
    #[test]
    fn transfer_moves_storage_and_preserves_source_on_failure(){
        let mut t=BufferTable::new();
        t.insert(1,vec![1,2,3],Some(6));
        assert!(t.transfer(1,2,7,true,false).is_err());
        assert_eq!(t.read_range(1,0,3),Some(vec![1,2,3]));
        let ptr=t.get(1).unwrap().bytes.as_ptr();
        assert!(t.transfer(1,2,3,true,false).is_ok());
        assert!(t.is_detached(1));
        assert_eq!(t.get(2).unwrap().bytes.as_ptr(),ptr);
        assert_eq!(t.get(2).unwrap().max_byte_length,Some(6));
        assert!(t.transfer(2,3,5,false,true).is_ok());
        assert_eq!(t.read_range(3,0,5),Some(vec![1,2,3,0,0]));
        assert!(!t.write_raw_le(3,0,1,0));
        assert!(t.transfer(3,4,1,false,false).is_err());
    }
    #[test]
    fn view_bounds_remap_and_shared_identity(){
        let mut t=BufferTable::new();
        t.insert(3,vec![1,2,3,4,5,6,7,8],Some(32));
        t.insert(1,vec![9],None);
        let shared=SharedBacking::new(4,None);
        t.insert_shared(4,shared.clone());
        assert_eq!(t.view_length(3,2,3,2,false),Some(3));
        assert_eq!(t.view_length(3,8,0,2,true),Some(0));
        assert_eq!(t.view_length(3,9,0,2,true),None);
        assert_eq!(t.view_length(3,0,usize::MAX,8,false),None);
        assert!(t.resize(3,3));
        assert_eq!(t.view_length(3,2,3,2,false),None);
        assert_eq!(t.view_length(3,2,3,2,true),Some(0));
        t.remap_live(&[usize::MAX,usize::MAX,usize::MAX,0,1]);
        assert_eq!(t.read_range(0,0,3),Some(vec![1,2,3]));
        assert!(Arc::ptr_eq(&t.shared_backing(1).unwrap(),&shared));
        assert!(t.get(3).is_none());
        assert!(t.resize(0,8));
        assert_eq!(t.view_length(0,2,3,2,false),Some(3));
        t.detach(0);
        assert_eq!(t.view_length(0,0,0,1,false),None);
    }
}


#[cfg(test)]
mod backing_lease_p0_tests {
    use super::*;

    #[test]
    fn exclusive_lease_preserves_pointer_and_releases_on_scope_exit() {
        let mut table = BufferTable::new();
        table.insert(71, vec![0,1,2,3,4,5,6,7], None);
        let epoch = table.backing_epoch();
        {
            let mut lease = table.acquire_backing_lease(71, 2, 3, ElemType::U8).unwrap();
            assert_eq!(lease.buffer_identity, 71);
            assert_eq!(lease.captured_epoch, epoch);
            assert_eq!(lease.bytes_mut(), &[2,3,4]);
            assert_eq!(lease.affine_extrema(2, 0, 2), Ok(Some((0,2))));
            assert_eq!(lease.affine_extrema(2, 1, 2), Err(LeaseError::OutOfBounds));
            assert_eq!(lease.affine_extrema(2, 1, 0), Ok(None));
            lease.bytes_mut()[0] = 99;
        }
        table.detach(71);
        assert!(table.backing_epoch() > epoch);
        assert_eq!(table.acquire_backing_lease(71, 0, 0, ElemType::U8).unwrap_err(), LeaseError::Detached);
    }

    #[test]
    fn rejects_non_fixed_or_out_of_range_storage() {
        let mut table = BufferTable::new();
        table.insert(1, vec![0; 16], Some(32));
        assert_eq!(table.acquire_backing_lease(1, 0, 8, ElemType::U8).unwrap_err(), LeaseError::Resizable);
        table.insert_shared(2, SharedBacking::new(16, None));
        assert_eq!(table.acquire_backing_lease(2, 0, 8, ElemType::U8).unwrap_err(), LeaseError::Shared);
        table.insert(3, vec![0; 16], None);
        table.insert(4, vec![0; 16], None);
        table.get_mut(4).unwrap().immutable = true;
        assert_eq!(table.acquire_backing_lease(4, 0, 1, ElemType::U8).unwrap_err(), LeaseError::Immutable);
        assert_eq!(table.acquire_backing_lease(3, 1, 1, ElemType::F64).unwrap_err(), LeaseError::Misaligned);
        assert_eq!(table.acquire_backing_lease(3, 8, 2, ElemType::F64).unwrap_err(), LeaseError::OutOfBounds);
        assert_eq!(table.acquire_backing_lease(3, 0, usize::MAX, ElemType::F64).unwrap_err(), LeaseError::Overflow);
        let lease = table.acquire_backing_lease(3, 0, 2, ElemType::F64).unwrap();
        assert_eq!(lease.affine_extrema(i128::MAX, 0, 3), Err(LeaseError::Overflow));
        assert_eq!(lease.affine_extrema(-1, 0, 2), Err(LeaseError::OutOfBounds));
        assert_eq!(lease.affine_extrema(1, 0, 2), Ok(Some((0, 1))));
    }

    #[test]
    fn repeated_acquisition_and_unwind_releases_exclusive_borrow() {
        let mut table=BufferTable::new();
        table.insert(9, vec![0;16], None);
        for n in 0..512usize {
            let mut lease=table.acquire_backing_lease(9,0,16,ElemType::U8).unwrap();
            lease.bytes_mut()[0]=n as u8;
        }
        assert_eq!(table.read_range(9,0,1), Some(vec![511u16 as u8]));
        let outcome=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut lease=table.acquire_backing_lease(9,0,16,ElemType::U8).unwrap();
            lease.bytes_mut()[1]=42;
            panic!("synthetic native exception");
        }));
        assert!(outcome.is_err());
        assert_eq!(table.read_range(9,0,2),Some(vec![255,42]));
        table.detach(9);
        assert_eq!(table.acquire_backing_lease(9,0,0,ElemType::U8).unwrap_err(),LeaseError::Detached);
    }

    #[test]
    fn remap_after_lease_preserves_bytes_and_rejects_stale_id() {
        let mut table = BufferTable::new();
        table.insert(2, vec![3,4,5,6], None);
        { let mut lease = table.acquire_backing_lease(2, 0, 4, ElemType::U8).unwrap();
          lease.bytes_mut()[2] = 77; }
        table.remap_live(&[usize::MAX,usize::MAX,1]);
        assert_eq!(table.acquire_backing_lease(2, 0, 1, ElemType::U8).unwrap_err(), LeaseError::Missing);
        assert_eq!(table.read_range(1, 0, 4), Some(vec![3,4,77,6]));
    }
}

#[cfg(test)]
mod backing_table_hasher_tests {
    //! The backing-store side table (`BufferTable::map`) is probed on every
    //! typed-array / DataView element access, so it uses the VM's
    //! multiplicative `FxHashMap` instead of SipHash-1-3. These tests pin the
    //! two properties that make that swap admissible:
    //!
    //! 1. **Full equality, not a fingerprint.** The hasher only chooses a
    //!    bucket; every probe still compares the whole `usize` key. A dense id
    //!    sweep (including ids that share FxHash buckets) must therefore be
    //!    indistinguishable from a SipHash map: same hits, same misses, same
    //!    removals, same iteration set.
    //! 2. **Measured benefit.** `fx_vs_siphash_usize_probe_ab` times the two
    //!    maps over the same probe sequence (min-of-N, interleaved) and prints
    //!    ns/probe, so the swap is admitted on a number rather than a hunch.
    use super::*;

    /// Probe a key set through both maps and require identical answers.
    #[test]
    fn fx_map_matches_siphash_map_on_dense_and_colliding_keys() {
        // 0..4096 is the realistic id space; `usize::MAX`, `usize::MAX-1`
        // and the low bits of the multiplicative constant are the keys most
        // likely to collide under an Fx-style hash.
        let mut keys: Vec<usize> = (0..4096).collect();
        keys.extend([
            usize::MAX,
            usize::MAX - 1,
            usize::MAX / 2,
            0x51_7c_c1_b7_27_22_0a_95usize & 0xffff,
            1 << 32,
            (1 << 32) + 1,
            0,
        ]);
        let mut sip: std::collections::HashMap<usize, u64> = std::collections::HashMap::new();
        let mut fx: FxHashMap<usize, u64> = FxHashMap::default();
        for (n, &k) in keys.iter().enumerate() {
            let v = (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            assert_eq!(sip.insert(k, v), fx.insert(k, v), "insert {k}");
        }
        assert_eq!(sip.len(), fx.len());
        for &k in &keys {
            assert_eq!(sip.get(&k), fx.get(&k), "get {k}");
            assert_eq!(sip.contains_key(&k), fx.contains_key(&k), "contains {k}");
        }
        // Misses (never inserted) answer None on both.
        for k in [7usize, 4097, usize::MAX - 2, 123_456_789] {
            if keys.contains(&k) {
                continue;
            }
            assert_eq!(sip.get(&k), fx.get(&k), "miss {k}");
            assert_eq!(fx.get(&k), None, "miss must be None: {k}");
        }
        // Removals leave the same residue.
        for &k in keys.iter().step_by(3) {
            assert_eq!(sip.remove(&k), fx.remove(&k), "remove {k}");
        }
        assert_eq!(sip.len(), fx.len());
        let mut a: Vec<usize> = sip.keys().copied().collect();
        let mut b: Vec<usize> = fx.keys().copied().collect();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "iteration set after removals");
    }

    /// The same equality requirement through the real `BufferTable` surface
    /// (insert / get / write_raw_le / read_raw_le / remove / rekey): the
    /// swapped table must still find exactly the buffers it owns.
    #[test]
    fn buffer_table_probes_are_exact_after_hasher_swap() {
        let mut t = BufferTable::new();
        for id in [0usize, 1, 7, 1024, 65535, usize::MAX / 3] {
            t.insert(id, vec![0u8; 16], None);
        }
        for id in [0usize, 1, 7, 1024, 65535, usize::MAX / 3] {
            assert!(t.get(id).is_some(), "inserted id {id} must be found");
            assert!(t.write_raw_le(id, 8, 8, 0x0102_0304_0506_0708), "write {id}");
            assert_eq!(t.read_raw_le(id, 8, 8), Some(0x0102_0304_0506_0708), "read {id}");
        }
        // A never-inserted id is a clean miss, never a neighbour's buffer.
        for id in [2usize, 8, 1025, 65536] {
            assert!(t.get(id).is_none(), "id {id} must miss");
            assert_eq!(t.read_raw_le(id, 0, 1), None, "read miss {id}");
            assert!(!t.write_raw_le(id, 0, 1, 0xff), "write miss {id}");
        }
        // Removal + rekey keep the surviving ids addressable.
        t.remove(7);
        assert!(t.get(7).is_none());
        assert!(t.get(1024).is_some());
        t.rekey(1024, 1025);
        assert!(t.get(1024).is_none());
        assert_eq!(t.read_raw_le(1025, 8, 8), Some(0x0102_0304_0506_0708));
    }

    /// Timing A/B for the swapped component: `get` on a 16-entry id-keyed map
    /// (the live-buffer count of a real program) through SipHash vs FxHash.
    /// Not an assertion — prints min-of-N ns/probe for both, interleaved.
    #[test]
    fn fx_vs_siphash_usize_probe_ab() {
        use std::time::Instant;
        const IDS: usize = 16;
        const PROBES: usize = 200_000;
        let mut sip: std::collections::HashMap<usize, u64> = std::collections::HashMap::new();
        let mut fx: FxHashMap<usize, u64> = FxHashMap::default();
        for i in 0..IDS {
            sip.insert(i, i as u64);
            fx.insert(i, i as u64);
        }
        let order: Vec<usize> = (0..IDS).cycle().take(PROBES).collect();
        let mut sink = 0u64;
        // Interleave, 5 rounds each, keep the minimum.
        let (mut sip_min, mut fx_min) = (f64::MAX, f64::MAX);
        for _ in 0..5 {
            let t = Instant::now();
            for &k in &order {
                sink = sink.wrapping_add(*sip.get(&k).unwrap_or(&0));
            }
            sip_min = sip_min.min(t.elapsed().as_secs_f64());
            let t = Instant::now();
            for &k in &order {
                sink = sink.wrapping_add(*fx.get(&k).unwrap_or(&0));
            }
            fx_min = fx_min.min(t.elapsed().as_secs_f64());
        }
        // Same answers on both maps, so the timing compares equal work.
        for &k in &order {
            assert_eq!(sip.get(&k), fx.get(&k));
        }
        eprintln!(
            "AB usize map get min-of-5 ({} probes): siphash={:.2}ns fx={:.2}ns speedup={:.2}x (sink={sink})",
            PROBES,
            sip_min * 1e9 / PROBES as f64,
            fx_min * 1e9 / PROBES as f64,
            sip_min / fx_min,
        );
        assert!(sink > 0, "probe sink must be live so the loop is not elided");
    }
}
