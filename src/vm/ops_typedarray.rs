// JX-VM TypedArray iterator construction (writer-ta agent).
//
// %TypedArray%.prototype.{values,keys,entries} are specified as
// CreateArrayIterator(O, kind) (ES §23.2.3.30/31/32), so the returned object
// is an ordinary ARRAY iterator: its [[Prototype]] is %ArrayIteratorPrototype%
// — the very object `Object.getPrototypeOf([][Symbol.iterator]())` returns —
// not a TypedArray-specific iterator prototype. test262 pins this in
// `test/built-ins/TypedArray/prototype/{values,keys,entries}/iter-prototype.js`.
//
// The internal slots keep the TAIterator layout («target», «pos», «kind»,
// «done») and the "TAIterator" shape name, so the detached/resize-aware
// `vm_ta_iterator_next` keeps driving them and the intrinsic method table
// still resolves `next`/@@iterator through the TAIterator arm. Only the
// prototype link changes — which is exactly the observable difference the
// spec requires.
use crate::reference::interpreter::{ObjectRef, Value};
use crate::runtime::buffer::{number_element_bits, number_element_from_bits, ElemType};
use crate::runtime::coercion::primitive_to_number;
use crate::vm::helpers::{
    bigint_digits, dynamic_field_type, heap_get, heap_get_mut, int_or_float, object_elem_kind,
    set_proto_link,
};
use crate::vm::interpreter::Interpreter;

// Thread-local shape -> ElemType memo for the typed-array element lanes. A
// shape's name is immutable and its id is unique for a heap's lifetime, so
// (heap owner, shape id) -> Option<ElemType> is a pure, stable mapping: a hit
// skips the per-access `get_shape` + `from_ctor` string match (the 12-arm name
// compare the element resolve otherwise runs on every read and every write).
// The `u8` code is `0..=11` for a typed-array kind and `0xFF` for "not a typed
// array"; the outer `Option` distinguishes an unset slot.
const TA_ELEMTYPE_SLOTS: usize = 128;

#[inline]
fn ta_elemtype_code(t: ElemType) -> u8 {
    match t {
        ElemType::I8 => 0, ElemType::U8 => 1, ElemType::U8C => 2,
        ElemType::I16 => 3, ElemType::U16 => 4, ElemType::I32 => 5,
        ElemType::U32 => 6, ElemType::F32 => 7, ElemType::F64 => 8,
        ElemType::F16 => 9, ElemType::I64 => 10, ElemType::U64 => 11,
    }
}

#[inline]
fn ta_elemtype_from_code(c: u8) -> Option<ElemType> {
    Some(match c {
        0 => ElemType::I8, 1 => ElemType::U8, 2 => ElemType::U8C,
        3 => ElemType::I16, 4 => ElemType::U16, 5 => ElemType::I32,
        6 => ElemType::U32, 7 => ElemType::F32, 8 => ElemType::F64,
        9 => ElemType::F16, 10 => ElemType::I64, 11 => ElemType::U64,
        _ => return None,
    })
}

thread_local! {
    static TA_ELEMTYPE: [std::cell::Cell<Option<(u64, u32, u8)>>; TA_ELEMTYPE_SLOTS] =
        const { [const { std::cell::Cell::new(None) }; TA_ELEMTYPE_SLOTS] };
}

/// Kill switch for the element-lane receiver guard. `JX_TA_ELIG_FULL=1` restores
/// the historical guard that re-fetched the shape and re-parsed the typed-array
/// name inside [`Interpreter::ta_fast_elem_eligible`]; the default guard checks
/// only the canonical «buffer»/«off»/«len» field triple and lets the
/// authoritative resolve inside `ta_fast_set` decide the element kind (a
/// non-view answers `Err` there, so the caller declines to its unchanged park).
fn ta_elig_full() -> bool {
    use std::sync::OnceLock;
    static FULL: OnceLock<bool> = OnceLock::new();
    *FULL.get_or_init(|| std::env::var("JX_TA_ELIG_FULL").map(|v| v != "0").unwrap_or(false))
}

/// Kill switch for the fused single-lookup Tier-0 store. `JX_TA_FUSED=0`
/// restores the previous `ta_resolve` + `write_raw_le` two-lookup path in one
/// binary (in-binary A/B and rollback); both answer identically. Default on.
fn ta_fused() -> bool {
    use std::sync::OnceLock;
    static FUSED: OnceLock<bool> = OnceLock::new();
    *FUSED.get_or_init(|| std::env::var("JX_TA_FUSED").map(|v| v != "0").unwrap_or(true))
}

impl Interpreter {
    /// Create a %TypedArray% iterator object whose [[Prototype]] is
    /// %ArrayIteratorPrototype%. Same slots and shape as the legacy
    /// `make_ta_iterator`; only the prototype link differs.
    pub(crate) fn make_ta_iterator_array_proto(
        &mut self,
        target: Value,
        kind: &str,
    ) -> Result<Value, String> {
        let Value::Object(t) = target else {
            return Err("TypeError: incompatible TypedArray receiver".into());
        };
        // Validate the view exactly like the legacy constructor path: an
        // invalid/detached receiver is a clean TypeError, never a panic.
        self.ta_valid_view_length(t)?;
        let shape = self.heap.create_shape(
            "TAIterator".into(),
            vec![
                "«target»".into(),
                "«pos»".into(),
                "«kind»".into(),
                "«done»".into(),
            ],
            vec![dynamic_field_type(); 4],
            0,
            object_elem_kind(),
        );
        let obj = self.heap.try_allocate(shape, 4)?;
        let proto: ObjectRef = self.builtin_proto_for("ArrayIterator");
        {
            let h = heap_get_mut(&mut self.heap, obj)?;
            h.fields = vec![
                Value::Object(t),
                Value::Number(0.0),
                Value::String(kind.into()),
                Value::Bool(false),
            ];
            set_proto_link(h, Some(proto));
        }
        Ok(Value::Object(obj))
    }
}

/// An element key already classified by the element lane: an absolute index
/// (the `usize` entry point) or a numeric key that still has to pass
/// IsValidIntegerIndex against the live length (the value entry point).
#[derive(Clone, Copy, Debug)]
enum TaWant {
    Abs(usize),
    Num(f64),
}

// ---------------------------------------------------------------------------
// Tier-0 typed-array element hot paths (writer-ta agent).
//
// `%TypedArray%` element get/set is the hottest generic-path operation in
// numeric kernels. The canonical reader/writer pair in `ops_classes.rs`
// (`ta_get_elem`/`ta_set_elem`) resolves the *view* and the *element kind*
// several times per access and clones the interned shape name into a fresh
// `String` on every lookup. The routines below answer one element access
// from a single header fetch + a single shape fetch (borrowed name, no
// allocation) + one bounded buffer read/write, and reuse the exact same
// encode/decode primitives (`number_element_bits`/`number_element_from_bits`,
// `primitive_to_number`, `vm_make_bigint`, `ta_clamp`) so the produced value
// — including every NaN/±0/Infinity bit pattern, every wrap/clamp, and every
// BigInt64/BigUint64 conversion — is bit-identical to the canonical path.
//
// The dominant *remaining* per-op cost was the backing-store lookup:
// `BufferTable::view_length` performs three `self.map` lookups — `get`,
// `is_detached`, `byte_len` — and `read_raw_le`/`write_raw_le` add one more,
// so a single element access paid for four hashed lookups. `ta_view_len_1`
// reads the one `BufferData` (public fields) and derives the identical answer,
// and the read path fuses the length check and the byte read against that same
// snapshot, so a get is one lookup and a set is two (the write must still go
// through `write_raw_le`, whose `get_mut` bumps the backing epoch — and that
// bump must happen only on an in-range write, never on an out-of-range no-op).
// The table itself is now `FxHashMap`-hashed (`runtime/buffer.rs`), so each of
// those lookups is a multiplicative hash of a `usize` instead of SipHash-1-3;
// full key equality on every probe is unchanged.
//
// API (what a backend lane body calls — the four entry points are total, so
// the lane only has to prove the receiver is a typed array, not the bounds,
// the element kind, the detach state or the index form):
//   * `ta_fast_get(o, i: usize)`      — `arr[i]` for an already-validated
//                                       integer index; `undefined` OOB/detached.
//   * `ta_fast_get_index(o, &Value)`  — `arr[idx]` for a *value* index;
//                                       `None` = not a numeric key (the
//                                       ordinary property path owns it).
//   * `ta_fast_set(o, i, v)`          — `arr[i] = v`; OOB/detached is a no-op.
//   * `ta_fast_set_index(o, &Value, v)` — `arr[idx] = v`; `Ok(false)` = not a
//                                       numeric key / not a typed array, no
//                                       conversion performed.
//
// WIRED IN THE BASELINE BACKEND (default tier). The JX-Metal baseline emitter
// calls these bodies for a canonical typed-array view with an integer key,
// after the dense-`Array` lane misses:
//   * read  — `src/backend/baseline/emitter.rs::load_element` and the
//             `src/backend/baseline/mod.rs` value-key `GetProp` lane both call
//             `ta_fast_get_index` with the raw index value;
//   * write — `src/backend/baseline/mod.rs` (`SetElem`) calls
//             `ta_fast_elem_eligible` then `ta_fast_set` with the canonical
//             index.
// The JX-VM's own element dispatch (`src/vm/ops_arrays.rs::vm_get_elem`/
// `vm_set_elem`) and the typed-array `print` path (`src/vm/helpers.rs`) route
// a canonical view here through the `usize` entry points (`ta_fast_get`/
// `ta_fast_set`). `ta_fast_elem_eligible` is the same receiver guard the VM's
// element dispatch applies (TypedArray shape name + canonical
// «buffer»/«off»/«len» triple), so no hook can accept a receiver the VM would
// have handled differently; a `None`/`Err`/`Ok(false)` answer means "not mine"
// and the caller takes its unchanged canonical/park path.
//
// Everything below is correct standalone: `tests/vm_typedarray_fast.rs` +
// `tests/vm_tawire.rs` pin the answers against a node oracle, and the in-file
// `fast_diff` battery cross-checks every body against the canonical
// `ta_get_elem`/`ta_set_elem` pair.

//
// Safety contract (mirrors the canonical pair exactly):
//   * detach/OOB are re-checked *per access*: the read path reads
//     `BufferData::detached` and re-derives the live length from the same
//     snapshot it reads the bytes from, and the write path re-resolves the
//     live length after the observable conversion before writing;
//   * a resolved `&BufferData` is used only within one call and never across
//     a guest callback: on writes the observable ToNumber/ToBigInt conversion
//     (which may run user code and detach the buffer) happens *before* the
//     view is (re)resolved and written — the ES IntegerIndexedElementSet
//     ordering. The read path performs no allocation/callback between
//     resolving the length and reading, so the borrowed buffer is valid for
//     the whole access (the no-safepoint-epoch rule).
// ---------------------------------------------------------------------------
impl Interpreter {
    /// Cached element type of an interned shape: a thread-local memo of
    /// (heap owner, shape id) -> Option<ElemType> skips the per-access
    /// `get_shape` + `from_ctor` name compare. Sound because a shape's name is
    /// immutable and its id is unique for the heap's lifetime, so a memoised
    /// answer can never be stale; a miss recomputes from the live shape.
    #[inline]
    fn ta_elemtype_cached(&self, shape_id: u32) -> Option<ElemType> {
        let owner = self.heap.owner_id();
        let idx = (shape_id as usize) & (TA_ELEMTYPE_SLOTS - 1);
        if let Some((o, s, code)) = TA_ELEMTYPE.with(|c| c[idx].get()) {
            if o == owner && s == shape_id {
                return ta_elemtype_from_code(code);
            }
        }
        let ty = self
            .heap
            .get_shape(shape_id)
            .and_then(|s| ElemType::from_ctor(s.name.as_str()));
        TA_ELEMTYPE.with(|c| c[idx].set(Some((owner, shape_id, ty.map_or(0xFF, ta_elemtype_code)))));
        ty
    }

    /// The element type of a typed array, read off the interned shape name
    /// without cloning it. `Err` for a non-typed-array / unknown kind.
    #[inline]
    fn ta_elem_type(&self, o: ObjectRef) -> Result<ElemType, String> {
        let h = heap_get(&self.heap, o)?;
        self.ta_elemtype_cached(h.shape_id)
            .ok_or_else(|| "TypeError: invalid TypedArray kind".to_string())
    }

    /// Single-lookup equivalent of `BufferTable::view_length`. `view_length`
    /// performs three `self.map` (SipHash) lookups — `get`, `is_detached`,
    /// `byte_len` — on every element access; this reads the one `BufferData`
    /// and derives the same answer, so a hot element access pays for exactly
    /// one buffer lookup instead of three. Bit-identical result: `None` for a
    /// missing/detached buffer, an offset past the live bytes, a zero
    /// bytes-per-element, or a fixed length whose byte extent exceeds the
    /// buffer; `Some(len)` otherwise (tracking views return `remaining/bpe`).
    #[inline]
    fn ta_view_len_1(
        &self,
        id: usize,
        off: usize,
        len_field: usize,
        bpe: usize,
        tracking: bool,
    ) -> Option<usize> {
        if bpe == 0 {
            return None;
        }
        let b = self.buffers.get(id)?;
        if b.detached {
            return None;
        }
        let byte_len = match &b.shared {
            Some(s) => s.byte_len(),
            None => b.bytes.len(),
        };
        let remaining = byte_len.checked_sub(off)?;
        if tracking {
            return Some(remaining / bpe);
        }
        (len_field.checked_mul(bpe)? <= remaining).then_some(len_field)
    }

    /// One header fetch + one shape fetch + one `ta_view_len_1` resolves every
    /// fact an element access needs: the backing-store id, the byte offset,
    /// the element type, and the current element count (`0` when detached or
    /// an out-of-range fixed length, exactly as `ta_length` computes it).
    #[inline]
    fn ta_resolve(&self, o: ObjectRef) -> Result<(usize, usize, ElemType, usize), String> {
        let h = heap_get(&self.heap, o)?;
        let [Value::Object(b), Value::Number(off_v), len_f] = h.fields.as_slice() else {
            return Err("TypeError: invalid TypedArray".into());
        };
        let ty = self
            .ta_elemtype_cached(h.shape_id)
            .ok_or_else(|| "TypeError: invalid TypedArray kind".to_string())?;
        let (len_field, tracking) = match len_f {
            Value::Number(n) => (*n as usize, false),
            Value::Undefined => (0, true),
            _ => return Err("TypeError: invalid TypedArray".into()),
        };
        let off = *off_v as usize;
        let len = self
            .ta_view_len_1(b.0, off, len_field, ty.bpe(), tracking)
            .unwrap_or(0);
        Ok((b.0, off, ty, len))
    }

    /// Re-resolve just (buffer id, byte offset, element count) for a fixed,
    /// already-known element type — used on the write path *after* the
    /// observable value conversion, when a resize/detach may have happened.
    ///
    /// `None` for a receiver that is not a canonical typed-array view (a view
    /// that grew a named field keeps its TypedArray shape *name* on a wider
    /// shape). The canonical writer answers such a receiver with a silent
    /// no-op — `ta_length` is 0, so `i < length` fails and nothing is written —
    /// so the caller must not throw here either; it just skips the store.
    #[inline]
    fn ta_view_len(&self, ty: ElemType, o: ObjectRef) -> Option<(usize, usize, usize)> {
        let h = heap_get(&self.heap, o).ok()?;
        let [Value::Object(b), Value::Number(off_v), len_f] = h.fields.as_slice() else {
            return None;
        };
        let (len_field, tracking) = match len_f {
            Value::Number(n) => (*n as usize, false),
            Value::Undefined => (0, true),
            _ => return None,
        };
        let off = *off_v as usize;
        let len = self
            .ta_view_len_1(b.0, off, len_field, ty.bpe(), tracking)
            .unwrap_or(0);
        Some((b.0, off, len))
    }

    /// Fast element count. Identical result to `ta_length` (`0` for a
    /// non-typed-array, detached, or invalid view); no allocation.
    #[inline]
    pub fn ta_fast_length(&self, o: ObjectRef) -> usize {
        self.ta_resolve(o).map(|t| t.3).unwrap_or(0)
    }

    /// True when `o` is a canonical typed-array view — the exact receiver
    /// guard the element lane bodies below require, and the same guard the
    /// VM's own element dispatch applies before routing here
    /// (`vm/ops_arrays.rs`: a TypedArray shape name plus the canonical
    /// «buffer»/«off»/«len» triple). One header fetch, no allocation, no
    /// buffer lookup.
    ///
    /// The canonical «buffer»/«off»/«len» field triple is the necessary shape
    /// of a `%TypedArray%` view. The element *kind* — which the old guard also
    /// re-derived here by re-parsing the interned shape name — is decided
    /// authoritatively by `ta_fast_set`'s `ta_resolve` (the body that actually
    /// stores), so re-parsing it here only duplicated a shape fetch and a
    /// name match on every in-function typed-array store. A receiver that
    /// merely mimics the triple is not a view: `ta_fast_set` answers `Err`
    /// from `ta_resolve`/`ta_elem_type` and the caller takes its unchanged
    /// park, so dropping the duplicate check is fail-closed (never answers a
    /// non-view as a store). `JX_TA_ELIG_FULL=1` restores the old guard.
    ///
    /// A view that has grown a named field keeps its TypedArray shape *name*
    /// on a wider shape; if that shape is no longer the «buffer»/«off»/«len»
    /// triple this guard rejects it, and the canonical (property-walking)
    /// path owns the receiver. Either answer is safe — the bodies below match
    /// the canonical element path for both shapes.
    #[inline]
    pub fn ta_fast_elem_eligible(&self, o: ObjectRef) -> bool {
        let Ok(h) = heap_get(&self.heap, o) else {
            return false;
        };
        if !matches!(
            h.fields.as_slice(),
            [Value::Object(_), Value::Number(_), Value::Number(_) | Value::Undefined]
        ) {
            return false;
        }
        if ta_elig_full() {
            return self
                .heap
                .get_shape(h.shape_id)
                .is_some_and(|s| crate::vm::helpers::is_typed_array_name(&s.name));
        }
        true
    }

    /// Fast byte length (current length × bytes-per-element, `0` when
    /// detached — matches the resizable-`byteLength` accessor).
    #[inline]
    pub fn ta_fast_byte_length(&self, o: ObjectRef) -> usize {
        match self.ta_resolve(o) {
            Ok((_, _, ty, len)) => len.saturating_mul(ty.bpe()),
            Err(_) => 0,
        }
    }

    /// Tier-0 element read. Semantics identical to `ta_get_elem`: OOB or a
    /// detached view reads `undefined`; the raw little-endian bits are decoded
    /// through the shared primitive so every float bit pattern and every
    /// integer/BigInt value matches the canonical reader exactly.
    ///
    /// One buffer lookup answers both the live length and the element bytes
    /// from the same snapshot — this is `view_length` + `read_raw_le` fused
    /// (same detach/OOB answer, same little-endian decode) with three SipHash
    /// lookups removed. There is no allocation, callback or safepoint between
    /// resolving the length and reading, so the borrowed `&BufferData` is
    /// valid for the whole access.
    ///
    /// **Total function** (the body must be right without its guard): every
    /// early exit answers exactly what the canonical reader answers for the
    /// same receiver — `undefined` for a non-typed-array receiver, a view that
    /// is not the canonical «buffer»/«off»/«len» triple, a missing or detached
    /// backing store, an offset past the live bytes, or an index past the live
    /// length. The one remaining error is a backing whose bytes cannot be
    /// decoded, which the canonical reader reports as the same `TypeError`
    /// from `read_raw_le`.
    #[inline]
    pub fn ta_fast_get(&mut self, o: ObjectRef, i: usize) -> Result<Value, String> {
        Ok(self
            .ta_read_at(o, TaWant::Abs(i))?
            .unwrap_or(Value::Undefined))
    }

    /// Tier-0 element read for a **value** index — the `arr[idx]` lane body.
    ///
    /// `Some(v)` is the complete answer for a canonical typed-array view and a
    /// canonical numeric index key (`undefined` for an invalid or out-of-range
    /// one: `-1`, `-0`, `1.5`, `NaN`, `±Infinity`, `2**32`, or a numeric
    /// string that is not a valid integer index). `None` means "not mine" —
    /// either the receiver is not a canonical typed-array view or the key is
    /// not a numeric index at all (`"length"`, `"buffer"`, a Symbol, …) — so
    /// the caller must take the ordinary property path. No side effect has
    /// happened in that case.
    ///
    /// `-0` is answered `undefined` (ES IsValidIntegerIndex rejects it). The
    /// VM's current `vm_get_elem` Float arm collapses `-0` to key `0` through
    /// `primitive_key` and would answer element 0; this body is spec-correct
    /// and is the reason the hook must pass the *raw* index value, not a
    /// pre-canonicalized property key.
    #[inline]
    pub fn ta_fast_get_index(
        &mut self,
        o: ObjectRef,
        idx: &Value,
    ) -> Result<Option<Value>, String> {
        // A non-negative `Int` key is already a canonical array index, so it
        // enters through `TaWant::Abs` and skips the float re-validation
        // (`valid_integer_index`) the raw-number form needs for `-0`/`1.5`/
        // `NaN`. `arr[i]` with an integer loop variable — the hot lane body —
        // lands here; every other key form keeps the value classification,
        // which rejects exactly what `ta_prop` rejects.
        match idx {
            Value::Int(i) if *i >= 0 => self.ta_read_at(o, TaWant::Abs(*i as usize)),
            _ => match Self::ta_index_key(idx) {
                Some(n) => self.ta_read_at(o, TaWant::Num(n)),
                None => Ok(None),
            },
        }
    }

    /// Canonical numeric-index classification of a value key, mirroring the
    /// `PropKey`/CanonicalNumericIndexString split the VM's own element
    /// dispatch applies. `None` = not a numeric key (named property, Symbol,
    /// object) → the ordinary property path owns the answer.
    #[inline]
    fn ta_index_key(idx: &Value) -> Option<f64> {
        use crate::runtime::property_key::canonical_numeric_index;
        match idx {
            Value::Int(i) => Some(*i as f64),
            Value::Float(n) | Value::Number(n) => Some(*n),
            Value::String(s) => canonical_numeric_index(s),
            Value::Utf16String(u) => canonical_numeric_index(&String::from_utf16_lossy(u)),
            _ => None,
        }
    }

    /// The fused resolve-and-read both element readers share. `want` is the
    /// already-classified key: an absolute index (the usize entry) or a
    /// numeric key that still has to pass IsValidIntegerIndex against the
    /// *live* length (the value entry, where `-0`/`1.5`/`NaN` must read
    /// `undefined` and never fall through to the prototype chain).
    ///
    /// `Ok(None)` = the receiver is not a canonical typed-array view (no
    /// TypedArray shape name, or not the «buffer»/«off»/«len» triple), so the
    /// answer belongs to the caller's ordinary path. `Ok(Some(_))` = the
    /// complete element answer for an eligible receiver.
    fn ta_read_at(&mut self, o: ObjectRef, want: TaWant) -> Result<Option<Value>, String> {
        let Ok(h) = heap_get(&self.heap, o) else {
            return Ok(None);
        };
        let Some(ty) = self.ta_elemtype_cached(h.shape_id) else {
            return Ok(None);
        };
        let [Value::Object(b), Value::Number(off_v), len_f] = h.fields.as_slice() else {
            return Ok(None);
        };
        let (len_field, tracking) = match len_f {
            Value::Number(n) => (*n as usize, false),
            Value::Undefined => (0, true),
            _ => return Ok(None),
        };
        let buf_id = b.0;
        let off = *off_v as usize;
        let bpe = ty.bpe();
        if bpe == 0 {
            return Ok(None);
        }
        // Resolve the live length and read the element from one `&BufferData`.
        let bits: u64 = {
            let Some(bd) = self.buffers.get(buf_id) else {
                // A missing backing is a zero-length view, exactly as
                // `view_length` reports it: every index reads `undefined`.
                return Ok(Some(Value::Undefined));
            };
            if bd.detached {
                return Ok(Some(Value::Undefined));
            }
            // One `shared` discriminant read for the whole access: the length
            // and the element bytes come from the same backing snapshot, so
            // re-testing `bd.shared` for the byte read was a second load of
            // the same discriminant on every element read.
            let shared = bd.shared.as_ref();
            let byte_len = match shared {
                Some(s) => s.byte_len(),
                None => bd.bytes.len(),
            };
            let len = match byte_len.checked_sub(off) {
                None => return Ok(Some(Value::Undefined)),
                Some(remaining) => {
                    if tracking {
                        remaining / bpe
                    } else if len_field.checked_mul(bpe).is_some_and(|need| need <= remaining) {
                        len_field
                    } else {
                        return Ok(Some(Value::Undefined));
                    }
                }
            };
            let i = match want {
                TaWant::Abs(i) => {
                    if i >= len {
                        return Ok(Some(Value::Undefined));
                    }
                    i
                }
                TaWant::Num(n) => {
                    match crate::runtime::property_key::valid_integer_index(n, len) {
                        Some(i) => i,
                        None => return Ok(Some(Value::Undefined)),
                    }
                }
            };
            let start = off + i * bpe;
            if let Some(s) = shared {
                s.read_le(start, bpe)
                    .ok_or_else(|| "TypeError: invalid TypedArray buffer".to_string())?
            } else {
                let end = start
                    .checked_add(bpe)
                    .ok_or_else(|| "TypeError: invalid TypedArray buffer".to_string())?;
                let src = bd
                    .bytes
                    .get(start..end)
                    .ok_or_else(|| "TypeError: invalid TypedArray buffer".to_string())?;
                let mut a = [0u8; 8];
                a[..bpe].copy_from_slice(src);
                u64::from_le_bytes(a)
            }
        };
        if ty.is_bigint() {
            let digits = if ty == ElemType::I64 {
                (bits as i64).to_string()
            } else {
                bits.to_string()
            };
            return Ok(Some(self.vm_make_bigint(digits)));
        }
        // Integer kinds decode straight from `bits`: `number_element_from_bits`
        // would round-trip through `f64` (`bits as iN as f64`, then `as i64`),
        // two exact-but-redundant conversions — the bits already hold the
        // integer. Float kinds still decode through the shared primitive; the
        // BigInt kinds were answered above (`is_bigint`).
        let v = match ty {
            ElemType::F16 | ElemType::F32 | ElemType::F64 => {
                Value::Float(number_element_from_bits(ty, bits).ok_or("invalid numeric element")?)
            }
            ElemType::I8 => int_or_float(bits as u8 as i8 as i64),
            ElemType::U8 | ElemType::U8C => int_or_float(bits as u8 as i64),
            ElemType::I16 => int_or_float(bits as u16 as i16 as i64),
            ElemType::U16 => int_or_float(bits as u16 as i64),
            ElemType::I32 => int_or_float(bits as u32 as i32 as i64),
            ElemType::U32 => int_or_float(bits as u32 as i64),
            ElemType::I64 | ElemType::U64 => {
                return Err("invalid numeric element".to_string());
            }
        };
        Ok(Some(v))
    }

    /// Per-type element clamping on write, parametrised by an already-resolved
    /// `ty`. Bit-identical to `ta_primitive_bits`: BigInt kinds take the
    /// lossless `ta_clamp` path, numeric kinds reject BigInt inputs and run the
    /// observable `primitive_to_number` (ToNumber) exactly once.
    #[inline]
    fn ta_fast_bits(&mut self, ty: ElemType, v: Value) -> Result<u64, String> {
        // Fast path: an integer value that fits the element kind encodes
        // directly, skipping the ToNumber + f64 + `integer_modulo` round-trip.
        // Exact: `integer_modulo(i as f64, bits)` is `(i as u64) & mask` while
        // `i as f64` is exact (|i| < 2^53); U8C clamps, so only [0,255] is the
        // identity there. Anything else falls through to the general path.
        if let Value::Int(i) = &v {
            let i = *i;
            match ty {
                ElemType::I8 | ElemType::U8 => return Ok((i as u64) & 0xFF),
                ElemType::I16 | ElemType::U16 => return Ok((i as u64) & 0xFFFF),
                ElemType::I32 | ElemType::U32 => return Ok((i as u64) & 0xFFFF_FFFF),
                ElemType::U8C if (0..=255).contains(&i) => return Ok(i as u64),
                _ => {}
            }
        }
        if ty.is_bigint() {
            let v = self.ta_clamp("BigUint64Array", v)?;
            return bigint_digits(&self.heap, &v)
                .and_then(|d| d.parse::<u64>().ok())
                .ok_or_else(|| "invalid wrapped BigInt".to_string());
        }
        if bigint_digits(&self.heap, &v).is_some() {
            return Err("TypeError: Cannot convert BigInt to Number".into());
        }
        let n = primitive_to_number(&v)
            .ok_or("TypeError: element requires observable coercion")??;
        number_element_bits(ty, n).ok_or_else(|| "invalid numeric element".to_string())
    }

    /// One-pass resolve for the Tier-0 numeric store: backing id, byte offset,
    /// raw length field, tracking flag and element type — every fact
    /// [`Self::ta_resolve`] gathers EXCEPT the live element count, which
    /// [`Self::ta_store_1`] derives from the same `&mut BufferData` it writes.
    /// `None` for exactly the receivers `ta_resolve` rejects (missing header,
    /// non-canonical «buffer»/«off»/«len» triple, unknown kind, or a length
    /// field that is neither a number nor `undefined`).
    #[inline]
    fn ta_resolve_fields(
        &self,
        o: ObjectRef,
    ) -> Option<(usize, usize, usize, bool, ElemType)> {
        let h = heap_get(&self.heap, o).ok()?;
        let [Value::Object(b), Value::Number(off_v), len_f] = h.fields.as_slice() else {
            return None;
        };
        let ty = self.ta_elemtype_cached(h.shape_id)?;
        let (len_field, tracking) = match len_f {
            Value::Number(n) => (*n as usize, false),
            Value::Undefined => (0, true),
            _ => return None,
        };
        Some((b.0, *off_v as usize, len_field, tracking, ty))
    }

    /// Fused resolve-and-store for the Tier-0 numeric write: ONE mutable
    /// `BufferData` borrow answers the live length and performs the store,
    /// where `ta_resolve` + `write_raw_le` took two `BufferTable` SipHash
    /// lookups. Bit-identical to that pair: a missing/detached backing, an
    /// offset past the live bytes, a fixed length whose byte extent exceeds the
    /// buffer, or an index past the live length is the canonical silent no-op;
    /// an immutable backing at a valid index is the canonical
    /// `TypedArray write rejected`.
    #[inline]
    fn ta_store_1(
        &mut self,
        buf_id: usize,
        off: usize,
        len_field: usize,
        tracking: bool,
        bpe: usize,
        i: usize,
        bits: u64,
    ) -> Result<(), String> {
        if bpe == 0 {
            return Ok(());
        }
        let Some(bd) = self.buffers.get_mut(buf_id) else {
            return Ok(());
        };
        if bd.detached {
            return Ok(());
        }
        // One `shared` discriminant read for the whole store, mirroring the
        // read path: the live length and the store target are the same
        // backing snapshot.
        let shared = bd.shared.as_ref();
        let byte_len = match shared {
            Some(s) => s.byte_len(),
            None => bd.bytes.len(),
        };
        let len = match byte_len.checked_sub(off) {
            None => 0,
            Some(remaining) => {
                if tracking {
                    remaining / bpe
                } else if len_field.checked_mul(bpe).is_some_and(|need| need <= remaining) {
                    len_field
                } else {
                    0
                }
            }
        };
        if i >= len {
            return Ok(());
        }
        if bd.immutable {
            return Err("TypeError: TypedArray write rejected".to_string());
        }
        let start = off + i * bpe;
        if let Some(s) = shared {
            if !s.write_le(start, bpe, bits) {
                return Err("TypeError: TypedArray write rejected".to_string());
            }
        } else {
            let end = start
                .checked_add(bpe)
                .ok_or_else(|| "TypeError: TypedArray write rejected".to_string())?;
            let dst = bd
                .bytes
                .get_mut(start..end)
                .ok_or_else(|| "TypeError: TypedArray write rejected".to_string())?;
            dst.copy_from_slice(&bits.to_le_bytes()[..bpe]);
        }
        Ok(())
    }

    /// Tier-0 element write. Follows the ES IntegerIndexedElementSet order:
    /// convert the value first (ToNumber/ToBigInt, which may run guest code
    /// and detach/resize the buffer), *then* re-resolve the view and write.
    /// An out-of-range (or detached) index is a silent no-op, exactly as the
    /// canonical `ta_set_elem`.
    ///
    /// A **numeric primitive** RHS (`Int`/`Float`/`Number`) whose element kind
    /// is not a BigInt kind is the fused case: its conversion is the identity
    /// on an already-numeric value, so it cannot run guest code, detach or
    /// resize the backing. `ta_resolve_fields` + `ta_store_1` then resolve the
    /// live view and store in **one** `BufferTable` lookup, where the generic
    /// `ta_write_at` convert-then-re-resolve path needs two (`ta_view_len`'s
    /// `get` plus `write_raw_le`'s `get_mut`). Any other RHS falls to
    /// `ta_write_at` unchanged.
    pub fn ta_fast_set(&mut self, o: ObjectRef, i: usize, v: Value) -> Result<(), String> {
        let n = match &v {
            Value::Int(x) => Some(*x as f64),
            Value::Float(x) | Value::Number(x) => Some(*x),
            _ => None,
        };
        if let Some(n) = n {
            // Fused single-lookup store (default). `ta_resolve` + `write_raw_le`
            // took two `BufferTable` SipHash lookups per element (a `get` for
            // the live length, a `get_mut` for the store); `ta_resolve_fields`
            // gathers the header without touching the buffer and `ta_store_1`
            // derives the live length and writes from ONE `&mut BufferData`.
            // The answer is identical to the two-lookup pair (see `ta_store_1`);
            // `JX_TA_FUSED=0` restores that pair in one binary for A/B/rollback.
            if ta_fused() {
                if let Some((buf_id, off, len_field, tracking, ty)) = self.ta_resolve_fields(o) {
                    if !ty.is_bigint() {
                        let bits = number_element_bits(ty, n)
                            .ok_or_else(|| "invalid numeric element".to_string())?;
                        self.ta_store_1(buf_id, off, len_field, tracking, ty.bpe(), i, bits)?;
                        return Ok(());
                    }
                }
            } else if let Ok((buf_id, off, ty, len)) = self.ta_resolve(o) {
                if !ty.is_bigint() {
                    let bits = number_element_bits(ty, n)
                        .ok_or_else(|| "invalid numeric element".to_string())?;
                    if i < len {
                        self.buffers
                            .write_raw_le(buf_id, off + i * ty.bpe(), ty.bpe(), bits)
                            .then_some(())
                            .ok_or_else(|| {
                                "TypeError: TypedArray write rejected".to_string()
                            })?;
                    }
                    return Ok(());
                }
            }
        }
        // Element kind is stable across the value conversion (a content-type
        // cannot change), so it is resolved once and reused.
        let ty = self.ta_elem_type(o)?;
        self.ta_write_at(ty, o, TaWant::Abs(i), v)
    }

    /// The fused convert-and-write both element writers share. Follows the ES
    /// IntegerIndexedElementSet order exactly: the observable conversion
    /// happens *first* (it may run guest code and detach/resize the buffer),
    /// then the view is re-resolved and the store happens only for a valid
    /// integer index. A non-canonical view resolves to no store at all, which
    /// is the canonical writer's answer (length 0 ⇒ the bounds check fails).
    fn ta_write_at(
        &mut self,
        ty: ElemType,
        o: ObjectRef,
        want: TaWant,
        v: Value,
    ) -> Result<(), String> {
        let bits = self.ta_fast_bits(ty, v)?;
        // View re-resolved after conversion: a resize/detach in the ToNumber
        // callback must be observed here, not read from a stale pre-callback
        // snapshot.
        if let Some((buf_id, off, len)) = self.ta_view_len(ty, o) {
            let index = match want {
                TaWant::Abs(i) => (i < len).then_some(i),
                TaWant::Num(n) => crate::runtime::property_key::valid_integer_index(n, len),
            };
            if let Some(i) = index {
                self.buffers
                    .write_raw_le(buf_id, off + i * ty.bpe(), ty.bpe(), bits)
                    .then_some(())
                    .ok_or_else(|| "TypeError: TypedArray write rejected".to_string())?;
            }
        }
        Ok(())
    }

    /// Tier-0 element write for a **value** index — the `arr[idx] = v` lane
    /// body.
    ///
    /// `Ok(false)` means the receiver is not a typed array, or the key is not
    /// a numeric index at all (`"length"`, `"buffer"`, a Symbol, an object):
    /// the caller must take the canonical property path, and **no** conversion
    /// has happened — a fall-through must never pay a second observable
    /// ToNumber/ToBigInt.
    ///
    /// `Ok(true)` is the complete answer for a canonical numeric index key.
    /// The value is converted exactly once (ToNumber, or the lossless ToBigInt
    /// wrap for the BigInt kinds) and stored only when the key is a valid
    /// integer index, so `-1`, `-0`, `1.5`, `NaN`, `±Infinity` and an index
    /// past the live length are the spec's silent no-op — including `-0`,
    /// which IEEE `>= 0.0` would otherwise accept as element 0.
    pub fn ta_fast_set_index(
        &mut self,
        o: ObjectRef,
        idx: &Value,
        v: Value,
    ) -> Result<bool, String> {
        // A non-typed-array receiver is not this body's business: answer
        // "declined" instead of throwing, so the caller's canonical path owns
        // the result (and no conversion has happened yet).
        let Ok(ty) = self.ta_elem_type(o) else {
            return Ok(false);
        };
        let want = match idx {
            Value::Int(i) if *i >= 0 => TaWant::Abs(*i as usize),
            _ => match Self::ta_index_key(idx) {
                Some(n) => TaWant::Num(n),
                None => return Ok(false),
            },
        };
        self.ta_write_at(ty, o, want, v)?;
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// Method-level A/B microbench (test-only). Compares the Tier-0 fast element
// path against the canonical `ta_get_elem`/`ta_set_elem` on the same heap
// objects. Not a pass/fail assertion — prints min-of-N interleaved timings.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod fast_bench {
    use super::*;
    use crate::vm::source::run_source_vm;

    fn build(ctor: &str, n: usize) -> (Interpreter, ObjectRef) {
        let (v, vm) = run_source_vm(&format!("return new {ctor}({n});")).unwrap();
        (
            vm,
            match v {
                Value::Object(o) => o,
                other => panic!("expected object, got {other:?}"),
            },
        )
    }

    fn run_legacy(vm: &mut Interpreter, o: ObjectRef, n: usize, reps: usize) -> u64 {
        let mut acc = 0u64;
        for _ in 0..reps {
            for i in 0..n {
                vm.ta_set_elem("Float64Array", o, i, Value::Float((i as f64) * 1.5)).unwrap();
            }
            for i in 0..n {
                if let Value::Float(f) = vm.ta_get_elem(o, i).unwrap() {
                    acc ^= f.to_bits();
                }
            }
        }
        acc
    }

    fn run_fast(vm: &mut Interpreter, o: ObjectRef, n: usize, reps: usize) -> u64 {
        let mut acc = 0u64;
        for _ in 0..reps {
            for i in 0..n {
                vm.ta_fast_set(o, i, Value::Float((i as f64) * 1.5)).unwrap();
            }
            for i in 0..n {
                if let Value::Float(f) = vm.ta_fast_get(o, i).unwrap() {
                    acc ^= f.to_bits();
                }
            }
        }
        acc
    }

    #[test]
    fn ab_fast_vs_legacy_float64() {
        let (mut vm, o) = build("Float64Array", 2048);
        let reps = 400usize;
        // warm
        let mut acc = run_fast(&mut vm, o, 2048, 4) ^ run_legacy(&mut vm, o, 2048, 4);
        let mut legacy_min = std::time::Duration::MAX;
        let mut fast_min = std::time::Duration::MAX;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            acc ^= run_legacy(&mut vm, o, 2048, reps);
            legacy_min = legacy_min.min(t.elapsed());
            let t = std::time::Instant::now();
            acc ^= run_fast(&mut vm, o, 2048, reps);
            fast_min = fast_min.min(t.elapsed());
        }
        let ops = (2048u64 * 2 * reps as u64) as f64;
        eprintln!(
            "AB Float64 elem get+set min-of-5: legacy={:?} fast={:?} \
             speedup={:.2}x  legacy={:.2}ns/op fast={:.2}ns/op (acc={acc})",
            legacy_min,
            fast_min,
            legacy_min.as_secs_f64() / fast_min.as_secs_f64(),
            legacy_min.as_secs_f64() * 1e9 / ops,
            fast_min.as_secs_f64() * 1e9 / ops,
        );
    }
}
#[cfg(test)]
mod fast_diff {
    //! Differential battery for the Tier-0 element lane bodies.
    //!
    //! Every body must answer exactly what the canonical interpreter path
    //! (`ta_get_elem` / `ta_set_elem`) answers for the *same* receiver, and the
    //! value-index bodies must answer what the specification answers for keys
    //! the `usize` path cannot even express (`-1`, `-0`, `1.5`, `NaN`,
    //! `±Infinity`, numeric strings). This module is the "behind the 5 guards"
    //! proof: typed buffer + in-bounds integer index + correct element type +
    //! no detach + OOB→`undefined` read / ignored write, plus the three
    //! degenerate receivers (detached, empty, backing removed) and the
    //! non-canonical view that must keep the property-walking path.
    use super::*;
    use crate::vm::source::run_source_vm;

    /// Every TypedArray element kind the runtime knows.
    const CTORS: &[&str] = &[
        "Float64Array",
        "Float32Array",
        "Float16Array",
        "Int8Array",
        "Uint8Array",
        "Uint8ClampedArray",
        "Int16Array",
        "Uint16Array",
        "Int32Array",
        "Uint32Array",
        "BigInt64Array",
        "BigUint64Array",
    ];

    /// Run `src` on a fresh interpreter and return it plus every object in the
    /// returned array (so two receivers live in the *same* heap and can be
    /// compared against each other).
    fn parts(src: &str) -> (Interpreter, Vec<ObjectRef>) {
        let (v, vm) = run_source_vm(src).unwrap_or_else(|e| panic!("{src}: {e}"));
        let outer = v.as_object().unwrap_or_else(|| panic!("{src}: expected an array"));
        let h = heap_get(&vm.heap, outer).unwrap_or_else(|e| panic!("{src}: {e}"));
        let objs = h
            .fields
            .iter()
            .map(|f| f.as_object().unwrap_or_else(|| panic!("{src}: expected objects")))
            .collect();
        (vm, objs)
    }

    fn pair(src: &str) -> (Interpreter, ObjectRef, ObjectRef) {
        let (vm, objs) = parts(src);
        assert_eq!(objs.len(), 2, "{src}: expected two objects");
        (vm, objs[0], objs[1])
    }

    fn num(v: &Value) -> Option<f64> {
        match v {
            Value::Int(i) => Some(*i as f64),
            Value::Float(f) | Value::Number(f) => Some(*f),
            _ => None,
        }
    }

    /// Same *value*, not the same representation: numbers compare bit-exactly
    /// (so ±0 and every NaN payload must match), BigInts compare their decimal
    /// digits, strings compare their code units.
    fn same(heap: &crate::runtime::value::Heap, a: &Value, b: &Value) -> bool {
        if let (Some(x), Some(y)) = (num(a), num(b)) {
            return x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
        }
        match (a, b) {
            (Value::Undefined, Value::Undefined) => true,
            (Value::Null, Value::Null) => true,
            (Value::Bool(x), Value::Bool(y)) => x == y,
            (Value::String(x), Value::String(y)) => x.as_str() == y.as_str(),
            _ => match (bigint_digits(heap, a), bigint_digits(heap, b)) {
                (Some(x), Some(y)) => x == y,
                _ => false,
            },
        }
    }

    /// The value battery: every conversion trap the element writer has to
    /// reproduce (wrap, clamp, ties-to-even, ±0, NaN, Infinity, ToNumber of a
    /// string/bool/null/undefined, and a BigInt input that must throw for a
    /// numeric kind).
    fn inputs() -> Vec<Value> {
        vec![
            Value::Float(-1.9),
            Value::Float(2.5),
            Value::Float(3.5),
            Value::Float(-0.0),
            Value::Float(f64::NAN),
            Value::Float(f64::INFINITY),
            Value::Float(1e300),
            Value::Float(0.1),
            Value::Int(7),
            Value::Int(-129),
            Value::Bool(true),
            Value::Null,
            Value::Undefined,
            Value::String("12.7".into()),
        ]
    }

    /// 1. `ta_fast_set` + `ta_fast_get` are indistinguishable from
    ///    `ta_set_elem` + `ta_get_elem` on every element kind, every value,
    ///    every index (in range and out of range).
    #[test]
    fn fast_and_canonical_element_access_agree_on_every_kind() {
        for ctor in CTORS {
            let (mut vm, of, oc) = pair(&format!("return [new {ctor}(4), new {ctor}(4)];"));
            for (n, val) in inputs().into_iter().enumerate() {
                let target = n % 5; // 0..=4 so index 4 is out of range
                let fast = vm.ta_fast_set(of, target, val.clone());
                let canon = vm.ta_set_elem(ctor, oc, target, val.clone());
                match (&fast, &canon) {
                    (Ok(()), Ok(())) => {}
                    (Err(a), Err(b)) => assert_eq!(a, b, "{ctor} set #{n} {val:?}: error text"),
                    _ => panic!("{ctor} set #{n} {val:?}: fast={fast:?} canonical={canon:?}"),
                }
                for j in 0..6 {
                    let f = vm.ta_fast_get(of, j);
                    let c = vm.ta_get_elem(oc, j);
                    match (&f, &c) {
                        (Ok(f), Ok(c)) => assert!(
                            same(&vm.heap, f, c),
                            "{ctor} get {j} after set #{n} {val:?}: fast={f:?} canonical={c:?}"
                        ),
                        _ => panic!("{ctor} get {j}: fast={f:?} canonical={c:?}"),
                    }
                }
            }
        }
    }

    /// 2. BigInt kinds: a real BigInt value round-trips through both paths
    ///    (including the two's-complement read of a negative BigInt64).
    #[test]
    fn fast_and_canonical_agree_on_bigint_values() {
        let (mut vm, objs) = parts(
            "return [new BigInt64Array(3), new BigInt64Array(3), \
                    new BigUint64Array(3), new BigUint64Array(3), 123n, -5n, 2n**64n-1n];",
        );
        let (of, oc, uf, uc) = (objs[0], objs[1], objs[2], objs[3]);
        let bigs = [Value::Object(objs[4]), Value::Object(objs[5]), Value::Object(objs[6])];
        for (k, big) in bigs.into_iter().enumerate() {
            let fast = vm.ta_fast_set(of, k, big.clone());
            let canon = vm.ta_set_elem("BigInt64Array", oc, k, big.clone());
            assert_eq!(format!("{fast:?}"), format!("{canon:?}"), "signed set {k}");
            let fast = vm.ta_fast_set(uf, k, big.clone());
            let canon = vm.ta_set_elem("BigUint64Array", uc, k, big.clone());
            assert_eq!(format!("{fast:?}"), format!("{canon:?}"), "unsigned set {k}");
            for j in 0..3 {
                let f = vm.ta_fast_get(of, j).unwrap();
                let c = vm.ta_get_elem(oc, j).unwrap();
                assert!(same(&vm.heap, &f, &c), "signed read {j} after set {k}: {f:?} vs {c:?}");
                let f = vm.ta_fast_get(uf, j).unwrap();
                let c = vm.ta_get_elem(uc, j).unwrap();
                assert!(same(&vm.heap, &f, &c), "unsigned read {j} after set {k}: {f:?} vs {c:?}");
            }
        }
    }

    /// 3. Degenerate receivers: detached buffer, zero-length array, backing
    ///    removed from the table, and a view that grew a named field (which is
    ///    *not* eligible and must keep the canonical answer, never a throw).
    #[test]
    fn fast_and_canonical_agree_on_degenerate_receivers() {
        // Detached: reads are undefined, writes are silent no-ops.
        let (mut vm, of, oc) = pair(
            "var b=new ArrayBuffer(32); var c=new ArrayBuffer(32); \
             var a=new Float64Array(b); var d=new Float64Array(c); \
             a[0]=1.5; d[0]=1.5; b.transfer(); c.transfer(); return [a,d];",
        );
        assert_eq!(vm.ta_fast_length(of), 0, "detached length");
        assert!(matches!(vm.ta_fast_get(of, 0).unwrap(), Value::Undefined));
        assert!(matches!(vm.ta_get_elem(oc, 0).unwrap(), Value::Undefined));
        assert!(vm.ta_fast_set(of, 0, Value::Float(9.0)).is_ok(), "detached write is a no-op");
        assert!(vm.ta_set_elem("Float64Array", oc, 0, Value::Float(9.0)).is_ok());
        assert!(matches!(vm.ta_fast_get(of, 0).unwrap(), Value::Undefined));

        // Empty array: every index is out of range.
        let (mut vm, of, oc) = pair("return [new Uint8Array(0), new Uint8Array(0)];");
        for j in [0usize, 1, usize::MAX] {
            assert!(matches!(vm.ta_fast_get(of, j).unwrap(), Value::Undefined), "empty {j}");
            assert!(matches!(vm.ta_get_elem(oc, j).unwrap(), Value::Undefined), "empty canon {j}");
        }
        assert!(vm.ta_fast_set(of, 0, Value::Float(1.0)).is_ok(), "empty write is a no-op");
        assert!(vm.ta_set_elem("Uint8Array", oc, 0, Value::Float(1.0)).is_ok());

        // Backing store removed from the table: a zero-length view on BOTH
        // paths (the fast reader must answer `undefined`, never a TypeError).
        let (mut vm, of, oc) = pair("return [new Uint8Array(4), new Uint8Array(4)];");
        let idf = (vm.ta_view(of).expect("view").0).0;
        let idc = (vm.ta_view(oc).expect("view").0).0;
        vm.buffers.remove(idf);
        vm.buffers.remove(idc);
        assert!(matches!(vm.ta_fast_get(of, 0).unwrap(), Value::Undefined), "missing backing read");
        assert!(matches!(vm.ta_get_elem(oc, 0).unwrap(), Value::Undefined), "missing backing canon");
        assert!(vm.ta_fast_set(of, 0, Value::Float(1.0)).is_ok(), "missing backing write");
        assert!(vm.ta_set_elem("Uint8Array", oc, 0, Value::Float(1.0)).is_ok());

        // A view that grew a named field: whether or not the wider shape still
        // matches the «buffer»/«off»/«len» triple, the fast body must answer
        // exactly what the canonical path answers (never a throw).
        let (mut vm, of, oc) = pair(
            "var a=new Uint8Array(4); var d=new Uint8Array(4); \
             a.foo=1; d.foo=1; a[0]=7; d[0]=7; return [a,d];",
        );
        for j in 0..2 {
            let f = vm.ta_fast_get(of, j);
            let c = vm.ta_get_elem(oc, j);
            match (&f, &c) {
                (Ok(f), Ok(c)) => assert!(same(&vm.heap, f, c), "widened read {j}: {f:?} vs {c:?}"),
                _ => panic!("widened read {j}: fast={f:?} canonical={c:?}"),
            }
        }
        let fast = vm.ta_fast_set(of, 0, Value::Float(3.0));
        let canon = vm.ta_set_elem("Uint8Array", oc, 0, Value::Float(3.0));
        assert_eq!(format!("{fast:?}"), format!("{canon:?}"), "widened write");
    }

    /// 4. Eligibility guard: the canonical «buffer»/«off»/«len» field triple is
    ///    a *necessary* structural condition for the lane; the authoritative
    ///    kind check is the element body (`ta_fast_set`'s resolve). Real views
    ///    are admitted, and every non-view — including a `DataView`, which has
    ///    the same field layout but is not a `%TypedArray%` kind — is either
    ///    rejected by the filter or declined by the body (`Err`), so a
    ///    non-view never gets a fast store.
    #[test]
    fn eligibility_guard_matches_the_vm_receiver_test() {
        let (vm, objs) = parts(
            "var b=new ArrayBuffer(64); \
             return [new Float64Array(4), new Uint8Array(b,8,4), [1,2,3], {}, \
                     new Uint8Array(4), new Float64Array(0)];",
        );
        assert!(vm.ta_fast_elem_eligible(objs[0]), "plain view");
        assert!(vm.ta_fast_elem_eligible(objs[1]), "offset view");
        assert!(!vm.ta_fast_elem_eligible(objs[2]), "plain array is not a view");
        assert!(!vm.ta_fast_elem_eligible(objs[3]), "ordinary object is not a view");
        assert!(vm.ta_fast_elem_eligible(objs[4]), "empty view is still a view");
        assert!(vm.ta_fast_elem_eligible(objs[5]), "zero-length view");
        // A view that grew a named field is covered by test 3; a DataView over
        // a buffer has the same «buffer»/«off»/«len» layout but is not a
        // TypedArray kind. The cheap filter may admit it, so the element body
        // must be the authority and decline it — a non-view never gets a fast
        // store (the caller then takes its unchanged park).
        let (mut vm2, objs2) = parts(
            "var b=new ArrayBuffer(16); return [new DataView(b), new Uint8Array(4)];",
        );
        assert!(
            vm2.ta_fast_set(objs2[0], 0, Value::Float(1.0)).is_err(),
            "DataView must be declined by the element body"
        );
        assert!(vm2.ta_fast_elem_eligible(objs2[1]));
    }

    /// 5. Value-index read: the spec answer for every key form, including the
    ///    ones the `usize` entry cannot express. `-0` must read `undefined`.
    #[test]
    fn value_index_read_semantics() {
        let (mut vm, o) = {
            let (vm, objs) = parts("var a=new Float64Array(4); a[0]=10; a[1]=11; a[2]=12; a[3]=13; return [a];");
            (vm, objs[0])
        };
        let cases: Vec<(Value, Option<f64>)> = vec![
            (Value::Int(0), Some(10.0)),
            (Value::Int(3), Some(13.0)),
            (Value::Int(4), None),   // out of range
            (Value::Int(-1), None),  // negative
            (Value::Float(-0.0), None), // -0 is NOT a valid integer index
            (Value::Float(0.0), Some(10.0)),
            (Value::Float(1.0), Some(11.0)),
            (Value::Float(1.5), None),
            (Value::Float(f64::NAN), None),
            (Value::Float(f64::INFINITY), None),
            (Value::Float(1e21), None),
            (Value::String("2".into()), Some(12.0)),
            (Value::String("-0".into()), None),
        ];
        for (k, want) in cases {
            let got = vm
                .ta_fast_get_index(o, &k)
                .unwrap_or_else(|e| panic!("{k:?}: {e}"))
                .unwrap_or_else(|| panic!("{k:?} is a numeric key and must be answered"));
            match want {
                Some(x) => assert_eq!(num(&got), Some(x), "read {k:?}"),
                None => assert!(
                    matches!(&got, Value::Undefined),
                    "read {k:?} = {got:?}, want undefined"
                ),
            }
        }
        // Non-numeric keys are declined (the ordinary property path owns them).
        for k in [
            Value::String("length".into()),
            Value::String("1.0".into()),
            Value::String("1e2".into()),
            Value::String("buffer".into()),
            Value::Bool(true),
            Value::Symbol(3),
            Value::Null,
            Value::Undefined,
        ] {
            assert!(vm.ta_fast_get_index(o, &k).unwrap().is_none(), "{k:?} must decline");
        }
    }

    /// 6. Value-index write: a valid integer index stores; every other numeric
    ///    key is the spec's silent no-op (the conversion still happens); a
    ///    non-numeric key declines without converting anything.
    #[test]
    fn value_index_write_semantics() {
        let (mut vm, o) = {
            let (vm, objs) = parts("return [new Float64Array(4)];");
            (vm, objs[0])
        };
        assert!(vm.ta_fast_set_index(o, &Value::Int(1), Value::Float(5.0)).unwrap());
        assert_eq!(num(&vm.ta_fast_get(o, 1).unwrap()), Some(5.0), "Int(1) stores");
        assert!(vm.ta_fast_set_index(o, &Value::Float(2.0), Value::Float(6.0)).unwrap());
        assert_eq!(num(&vm.ta_fast_get(o, 2).unwrap()), Some(6.0), "Float(2.0) stores");
        assert!(vm.ta_fast_set_index(o, &Value::String("3".into()), Value::Float(7.0)).unwrap());
        assert_eq!(num(&vm.ta_fast_get(o, 3).unwrap()), Some(7.0), "\"3\" stores");
        // Handled numeric keys that must NOT store.
        for k in [
            Value::Float(-0.0),
            Value::Int(-1),
            Value::Float(1.5),
            Value::Float(f64::NAN),
            Value::Float(f64::INFINITY),
            Value::Int(4),
            Value::Int(1000),
            Value::String("-0".into()),
        ] {
            assert!(vm.ta_fast_set_index(o, &k, Value::Float(99.0)).unwrap(), "{k:?} is a numeric key");
        }
        for j in 0..4 {
            assert_ne!(num(&vm.ta_fast_get(o, j).unwrap()), Some(99.0), "element {j} must be untouched");
        }
        assert_eq!(num(&vm.ta_fast_get(o, 0).unwrap()), Some(0.0), "element 0 never written");
        // Non-numeric keys decline.
        for k in [
            Value::String("length".into()),
            Value::String("1.0".into()),
            Value::Bool(true),
            Value::Symbol(1),
            Value::Null,
            Value::Undefined,
        ] {
            assert!(!vm.ta_fast_set_index(o, &k, Value::Float(7.0)).unwrap(), "{k:?} must decline");
        }
        // A non-typed-array receiver declines instead of throwing (and instead
        // of answering `undefined`, which would be a wrong answer for an
        // ordinary array).
        let (mut vm2, objs) = parts("return [[1,2,3]];");
        assert!(!vm2.ta_fast_set_index(objs[0], &Value::Int(0), Value::Float(1.0)).unwrap());
        assert!(vm2.ta_fast_get_index(objs[0], &Value::Int(0)).unwrap().is_none());
    }
}
