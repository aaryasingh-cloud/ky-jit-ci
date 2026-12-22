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
// `BufferTable::view_length` performs three `self.map` (SipHash `HashMap`)
// lookups — `get`, `is_detached`, `byte_len` — and `read_raw_le`/
// `write_raw_le` add one more, so a single element access paid for four
// hashed lookups. `ta_view_len_1` reads the one `BufferData` (public fields)
// and derives the identical answer, and the read path fuses the length check
// and the byte read against that same snapshot, so a get is one lookup and a
// set is two (the write must still go through `write_raw_le`, whose
// `get_mut` bumps the backing epoch — and that bump must happen only on an
// in-range write, never on an out-of-range no-op).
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
    /// The element type of a typed array, read off the interned shape name
    /// without cloning it. `Err` for a non-typed-array / unknown kind.
    #[inline]
    fn ta_elem_type(&self, o: ObjectRef) -> Result<ElemType, String> {
        let h = heap_get(&self.heap, o)?;
        self.heap
            .get_shape(h.shape_id)
            .and_then(|s| ElemType::from_ctor(s.name.as_str()))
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
            .heap
            .get_shape(h.shape_id)
            .and_then(|s| ElemType::from_ctor(s.name.as_str()))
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
    #[inline]
    fn ta_view_len(&self, ty: ElemType, o: ObjectRef) -> Result<(usize, usize, usize), String> {
        let h = heap_get(&self.heap, o)?;
        let [Value::Object(b), Value::Number(off_v), len_f] = h.fields.as_slice() else {
            return Err("TypeError: invalid TypedArray".into());
        };
        let (len_field, tracking) = match len_f {
            Value::Number(n) => (*n as usize, false),
            Value::Undefined => (0, true),
            _ => return Err("TypeError: invalid TypedArray".into()),
        };
        let off = *off_v as usize;
        let len = self
            .ta_view_len_1(b.0, off, len_field, ty.bpe(), tracking)
            .unwrap_or(0);
        Ok((b.0, off, len))
    }

    /// Fast element count. Identical result to `ta_length` (`0` for a
    /// non-typed-array, detached, or invalid view); no allocation.
    #[inline]
    pub fn ta_fast_length(&self, o: ObjectRef) -> usize {
        self.ta_resolve(o).map(|t| t.3).unwrap_or(0)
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
    pub fn ta_fast_get(&mut self, o: ObjectRef, i: usize) -> Result<Value, String> {
        let h = heap_get(&self.heap, o)?;
        let ty = self
            .heap
            .get_shape(h.shape_id)
            .and_then(|s| ElemType::from_ctor(s.name.as_str()))
            .ok_or_else(|| "TypeError: invalid TypedArray kind".to_string())?;
        let [Value::Object(b), Value::Number(off_v), len_f] = h.fields.as_slice() else {
            return Err("TypeError: invalid TypedArray".into());
        };
        let (len_field, tracking) = match len_f {
            Value::Number(n) => (*n as usize, false),
            Value::Undefined => (0, true),
            _ => return Err("TypeError: invalid TypedArray".into()),
        };
        let buf_id = b.0;
        let off = *off_v as usize;
        let bpe = ty.bpe();
        // Resolve the live length and read the element from one `&BufferData`.
        let bits: u64 = {
            let bd = self
                .buffers
                .get(buf_id)
                .ok_or_else(|| "TypeError: invalid TypedArray buffer".to_string())?;
            if bd.detached {
                return Ok(Value::Undefined);
            }
            let byte_len = match &bd.shared {
                Some(s) => s.byte_len(),
                None => bd.bytes.len(),
            };
            let len = match byte_len.checked_sub(off) {
                None => return Ok(Value::Undefined),
                Some(remaining) => {
                    if tracking {
                        remaining / bpe
                    } else if len_field.checked_mul(bpe).is_some_and(|need| need <= remaining) {
                        len_field
                    } else {
                        return Ok(Value::Undefined);
                    }
                }
            };
            if i >= len {
                return Ok(Value::Undefined);
            }
            let start = off + i * bpe;
            if let Some(s) = &bd.shared {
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
            return Ok(self.vm_make_bigint(digits));
        }
        let x = number_element_from_bits(ty, bits).ok_or("invalid numeric element")?;
        Ok(if matches!(ty, ElemType::F16 | ElemType::F32 | ElemType::F64) {
            Value::Float(x)
        } else {
            int_or_float(x as i64)
        })
    }

    /// Per-type element clamping on write, parametrised by an already-resolved
    /// `ty`. Bit-identical to `ta_primitive_bits`: BigInt kinds take the
    /// lossless `ta_clamp` path, numeric kinds reject BigInt inputs and run the
    /// observable `primitive_to_number` (ToNumber) exactly once.
    #[inline]
    fn ta_fast_bits(&mut self, ty: ElemType, v: Value) -> Result<u64, String> {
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

    /// Tier-0 element write. Follows the ES IntegerIndexedElementSet order:
    /// convert the value first (ToNumber/ToBigInt, which may run guest code
    /// and detach/resize the buffer), *then* re-resolve the view and write.
    /// An out-of-range (or detached) index is a silent no-op, exactly as the
    /// canonical `ta_set_elem`. `ta_view_len` now pays a single buffer lookup
    /// for the re-resolved live length (was three); the write still goes
    /// through `write_raw_le` so the backing-epoch bump happens only on an
    /// in-range write.
    pub fn ta_fast_set(&mut self, o: ObjectRef, i: usize, v: Value) -> Result<(), String> {
        // Element kind is stable across the value conversion (a content-type
        // cannot change), so it is resolved once and reused.
        let ty = self.ta_elem_type(o)?;
        let bits = self.ta_fast_bits(ty, v)?;
        // View re-resolved after conversion: a resize/detach in the ToNumber
        // callback must be observed here, not read from a stale pre-callback
        // snapshot.
        let (buf_id, off, len) = self.ta_view_len(ty, o)?;
        if i < len {
            self.buffers
                .write_raw_le(buf_id, off + i * ty.bpe(), ty.bpe(), bits)
                .then_some(())
                .ok_or_else(|| "TypeError: TypedArray write rejected".to_string())?;
        }
        Ok(())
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