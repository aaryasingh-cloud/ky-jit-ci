// JX-VM Iteration / Enumeration Operations — for-of / for-in (Phase C,
// spec/bytecode-semantics.md §1.5/§1.8).
//
// Canonical semantics, matching the reference interpreter
// (`reference/interpreter.rs` ForOf/ForIn + `make_iterator`/`iterator_next`):
//
//   - `get_iterator rd, ro` — GetIterator. Arrays get a LIVE array iterator
//     (each `next()` re-reads the target's current backing store, so elements
//     appended during the loop are visited, as in node); strings get a string
//     iterator over their chars; a Generator object is its own iterator (its
//     `next` is the `Generator.next` builtin); any other object is asked for
//     `obj[Symbol.iterator]()` — a real call that may push a callee frame —
//     and anything without a callable `Symbol.iterator` is a TypeError
//     ("value is not iterable"), exactly like node. Primitives other than
//     strings (and null/undefined) are a TypeError too.
//   - `iterator_done rd, rres` — the `next()` result must be an object
//     (TypeError otherwise, as in node); `rd = ToBoolean(rres.done)`.
//   - `enum_keys rd, ro` — for-in. An object receiver (and every level of its
//     prototype chain) is enumerated by the resumable ES §14.7.5.9
//     `EnumerateObjectProperties` cursor below: `EnumKeys` builds the plan and
//     the `GetIterator` the for-in lowerer emits right after it drives it, so
//     a Proxy `ownKeys` / `getOwnPropertyDescriptor` / `getPrototypeOf` trap
//     can run as the guest code it is. A string primitive enumerates its
//     indices; null/undefined and the other primitives enumerate nothing (no
//     throw, per ES §14.7.5.7).
//
// No panics: every malformed input returns `Err`.

use crate::reference::interpreter::{ObjectRef, Value};
use crate::vm::bytecode::{BytecodeModule, Pc};
use crate::vm::helpers::{heap_get, heap_get_mut, is_array, obj_flags, proto_of, set_proto_link, to_boolean_heap, FLAG_ARRAY};
use crate::vm::interpreter::Interpreter;
use crate::vm::opcodes::{Instr, Reg};

/// The well-known `Symbol.iterator` id, identical to the reference
/// interpreter's `well_known_symbol("iterator")`.
pub const SYMBOL_ITERATOR: u64 = u64::MAX - 2;

/// Reorder one object's own string keys into ES [[OwnPropertyKeys]] order:
/// canonical array indices first in ascending numeric order, then every
/// other key in its existing (creation) order. The sort is stable, so two
/// non-index keys keep their relative order and an index key keeps its
/// position among the indices.
pub(crate) fn order_own_keys(keys: &mut Vec<String>) {
    if keys.len() < 2 {
        return;
    }
    // Fast path: already ordered (the common case — an object literal's
    // keys are usually all non-index, or all index and ascending).
    let mut seen_nonindex = false;
    let mut ordered = true;
    let mut prev: Option<i64> = None;
    for k in keys.iter() {
        match crate::vm::helpers::canonical_array_index(k) {
            Some(i) => {
                // An index key after a non-index key is out of order.
                if seen_nonindex {
                    ordered = false;
                    break;
                }
                if let Some(p) = prev {
                    if i <= p {
                        ordered = false;
                        break;
                    }
                }
                prev = Some(i);
            }
            None => seen_nonindex = true,
        }
    }
    if ordered {
        return;
    }
    keys.sort_by(|a, b| {
        let (ia, ib) = (
            crate::vm::helpers::canonical_array_index(a),
            crate::vm::helpers::canonical_array_index(b),
        );
        match (ia, ib) {
            (Some(x), Some(y)) => x.cmp(&y),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        }
    });
}

/// Shape name of a heap object ("Generator", "ArrayIterator", …), if any.
fn shape_name(vm: &Interpreter, o: ObjectRef) -> Option<String> {
    let h = heap_get(&vm.heap, o).ok()?;
    vm.heap.get_shape(h.shape_id).map(|s| s.name.clone())
}

// ── for-in: the ES §14.7.5.9 enumeration cursor ────────────────────────────
//
// `EnumKeys` is ONE instruction and cannot run guest code, but `for-in` over a
// Proxy — or over a chain that contains one — is defined in terms of
// `[[OwnPropertyKeys]]`, `[[GetOwnProperty]]` and `[[GetPrototypeOf]]`, each of
// which a Proxy answers with GUEST code (`ownKeys`, `getOwnPropertyDescriptor`,
// `getPrototypeOf`). So `EnumKeys` produces this heap cursor instead of an
// array of keys, and the `GetIterator` the for-in lowerer emits immediately
// after it drives the state machine: every trap call parks exactly like an
// `@@iterator` reached through a getter (`pending_mcall`), and the finished
// walk hands the loop the same array iterator a plain for-in gets.
//
// The plan is the ES algorithm, split so the key SEQUENCE is what node yields:
//
//  1. COLLECT — from the receiver outwards: each level's own keys in
//     `[[OwnPropertyKeys]]` order (canonical integer indices ascending first,
//     then creation order), first sight of a name wins (that level is the
//     name's HOME level and shadows every deeper level, whatever that deeper
//     level's enumerability is), then the level's `[[GetPrototypeOf]]`. The
//     whole chain is collected before the first key is yielded — node does the
//     same, so a throwing `getPrototypeOf` trap throws before the body has run
//     once.
//  2. VISIT — one key at a time, in plan order, in one of two shapes:
//     a chain with NO Proxy is handed to the loop as a lazy plan iterator (a
//     6-slot `ArrayIterator`-shaped record whose `next` runs one VISIT step),
//     so every key is re-checked exactly when the loop asks for it — the
//     per-step `[[GetOwnProperty]]` node's `ForInNext` performs; a chain WITH
//     a Proxy runs its traps in `GetIterator`, the one instruction that can
//     suspend for them, and hands the loop the finished list as an array.
//     Within a step:
//       * a name that was own but NON-enumerable where it was claimed is not
//         visited at all: it can only shadow the deeper copies of itself, and
//         node never asks anything about it (its per-level key list is the
//         level's enum cache for an ordinary object, and the whole `ownKeys`
//         trap result for a Proxy);
//       * the receiver is a Proxy: the key is probed from the receiver
//         outwards with `[[GetOwnProperty]]` per level, stopping at the first
//         level that owns it (node: `ForInNext` on a Proxy is a `HasProperty`
//         walk). Presence AND enumerability are live, and the traps run in
//         node's order with node's counts;
//       * the HOME level is a Proxy (ordinary receiver): that Proxy's
//         `[[GetOwnProperty]]` decides presence and enumerability, live;
//       * the HOME level is an ordinary object: enumerability is the level's
//         as it was at collection time (node reads the level's enum cache, so a
//         mid-iteration `enumerable: false` flip is NOT observed), while
//         EXISTENCE is live — a key deleted before its turn is not yielded.
//         Existence uses the level's shape/field witness, so the common
//         mutation-free loop costs one comparison per key; once the level has
//         changed, its own-name list is recomputed exactly as
//         `[[GetOwnProperty]]` would answer.
//
// A throwing trap is an ordinary guest abrupt completion: the three
// `Reflect.*` internal methods run through the existing resumable Proxy
// continuations, so their `Raise` unwinds to the guest handler table and their
// `Err` is materialized by the dispatcher exactly like any other instruction's
// (catchable, never a host exit). A revoked Proxy is node's catchable
// `TypeError`. The chain walk is bounded (`FORIN_MAX_HOPS`), so a
// `getPrototypeOf` trap that invents a fresh object forever stops cleanly
// rather than overflowing the native stack.

/// Shape name of the for-in enumeration cursor (never guest-reachable: it is
/// written into a loop-private register and consumed by the very next
/// `GetIterator`).
const FORIN_CURSOR_SHAPE: &str = "«forin-enum»";
/// Array of the chain levels found so far; index 0 is the receiver.
const FL_LEVELS: usize = 0;
/// Flat array of three numbers per level: `shape_id`, `fields.len()`,
/// `array_named` length (`-1` when the level has no named sidecar). A change
/// means the level's own keys changed since collection.
const FL_WITS: usize = 1;
/// Array of the per-level own-name arrays (as collected).
const FL_ALL: usize = 2;
/// Array of the per-level enumerable-name arrays (ordinary levels; empty for a
/// Proxy level, whose enumerability is live).
const FL_EN: usize = 3;
/// Array of the deduped key names, in yield order.
const FL_PLAN: usize = 4;
/// Array of the home level index of each plan entry.
const FL_HOME: usize = 5;
/// Array of the collection-time enumerability of each plan entry.
const FL_ENUM0: usize = 6;
/// Array of the names yielded so far.
const FL_OUT: usize = 7;
/// Current level index: the collection cursor, then unused.
const FL_LI: usize = 8;
/// Current plan index (VISIT cursor).
const FL_I: usize = 9;
/// Current phase (see `forin_cursor_drive`).
const FL_PHASE: usize = 10;
/// The key whose `[[GetOwnProperty]]` is in flight.
const FL_KEY: usize = 11;
/// The level the VISIT walk is currently probing.
const FL_WLEVEL: usize = 12;
/// Prototype hops taken by the current VISIT walk.
const FL_HOPS: usize = 13;
/// Does the chain contain a Proxy (so the traps must run in the driver, and
/// VISIT probes the whole chain per key)?
const FL_WALK: usize = 14;
/// Level index each name in «out» was claimed at (Proxy chains): the probe
/// path to it is exactly the range a per-key revocation test must cover.
const FL_OUTHOME: usize = 15;
const FORIN_FIELDS: usize = 16;
/// Field names of the cursor shape, in `FL_*` order.
#[allow(dead_code)]
const FORIN_FIELD_NAMES: [&str; FORIN_FIELDS] = [
    "«levels»", "«wits»", "«all»", "«enum»", "«plan»", "«home»", "«enum0»", "«out»", "«li»",
    "«i»", "«phase»", "«key»", "«wlevel»", "«hops»", "«walk»", "«outhome»",
];
/// The «kind» marker of the loop-private for-in plan iterator (a 6th slot no
/// `ArrayIterator` the guest can reach ever has).
const FORIN_ITER_KIND: &str = "forin";
/// Upper bound on the prototype hops one for-in walk may take. node answers an
/// unbounded chain with a stack overflow; a clean stop is the better refusal.
const FORIN_MAX_HOPS: usize = 256;

/// The completion of one trap (or internal-method) call.
enum ForinCall {
    /// Answered inline (a native builtin, or an ordinary target).
    Value(Value),
    /// A guest callee was pushed; the interpreter resumes it.
    Parked,
    /// It threw and has already been unwound to the guest handler table.
    Thrown,
}

/// The answer of the ordinary-chain existence probe for one key.
enum ForinPresent {
    /// The level still owns the name (and the collected enumerability stands).
    Yes,
    /// The level no longer owns the name: skip it, exactly as `ForInNext` does.
    No,
    /// The witness moved (or the level is out of range): re-enumerate the
    /// level's own names exactly as `[[GetOwnProperty]]` would answer.
    Slow,
}

// ── Tier-0 for-of fast paths ───────────────────────────────────────────────
//
// The for-of loop's bytecode is fixed (`GetIterator` → one `GetProp "next"`
// → `CallThis next()` → `IteratorDone` → `GetProp "value"` per step, plus the
// abrupt-completion `IteratorClose`), and every one of those opcodes resolves
// through the ordinary property machinery. Two of them are pure overhead for
// a plain array/string loop that observes nothing of the iterator record:
//
//  * the element read is a full `Get(arr, "123")` — an owned key String, a
//    PropKey conversion, a shape resolution and an indexed-accessor probe for
//    a dense slot that is one `Vec` index away;
//  * every step allocates a fresh iterator-result object, and every string
//    step re-encoded the WHOLE source into a `Vec<u16>`.
//
// Neither is observable, so both are taken only behind guards that keep the
// generic path as the correctness floor:
//
//  * `ArrayIterator` keeps its shape name (so `%ArrayIteratorPrototype%`, its
//    `next`/`return` methods and the `IteratorClose` protocol are untouched),
//    but the INTERNAL iterator adds two slots: a «fast» marker and a reusable
//    iterator-result object. The marker is only set by `vm_get_iterator` on an
//    iterator the guest can never reach — a loop-private record whose
//    `@@iterator` still resolves to the pristine `%Array.prototype%` builtin.
//    A guest-held iterator (`arr[Symbol.iterator]()`) keeps the 3-slot shape
//    and the spec-mandated fresh result object per `next()`.
//  * the internal result object is safe to recycle because the bytecode reads
//    exactly two data properties of it and never hands it to guest code: an
//    iterable whose result objects, `next`, `return` or `done` getter are
//    observable takes the generic path from `vm_get_iterator` onwards.
//  * the array lane reads `fields[i]` directly only when the array has no
//    named-property sidecar, and treats the internal hole marker as a miss —
//    byte-identical to `Get(arr, i)` (the marker is what an installed
//    indexed accessor leaves behind, so the generic path's own accessor probe
//    still answers for those; see `fast_array_step`);
//  * the live length and the element come from ONE borrow of the target, and
//    the iterator record (target, cursor, kind, marker, recyclable result) is
//    read in one borrow of the iterator, so a step resolves each handle once
//    instead of four to ten times. The recyclable result handle is reused only
//    on a lane that ran no guest code (a GC can only fire at an interpreter
//    safepoint, i.e. inside a callback, and a Rust-held ObjectRef is not a
//    root), so a lane that called back into JavaScript re-reads the slot.

/// Slot of the internal ArrayIterator's «fast» marker (`Value::Bool(true)`).
const ARRAY_ITER_FAST: usize = 3;
/// Slot of the internal ArrayIterator's reusable iterator-result object.
const ARRAY_ITER_RESULT: usize = 4;
/// Slot of the StringIterator's precomputed UTF-16 view.
const STRING_ITER_UNITS: usize = 2;
/// Slot of the internal StringIterator's «fast» marker (`Value::Bool(true)`).
const STRING_ITER_FAST: usize = 3;
/// Slot of the internal StringIterator's reusable iterator-result object.
const STRING_ITER_RESULT: usize = 4;
/// Field name carrying the Map/Set iterator brand.
const COLLECTION_ITER_BRAND: &str = "«collectionIteratorBrand»";
/// Slot of the Map/Set iterator brand — the same slot in the public
/// (`make_map_iterator`) and loop-private (`make_fast_collection_iterator`)
/// record, so one field read answers the per-step brand test.
const MAP_ITER_BRAND: usize = 3;
/// Field name carrying a native collection's kind ("Map" | "Set" | …).
const COLLECTION_KIND: &str = "«collectionKind»";
/// Slot of the native collection's `«collectionKind»` field.
const COLLECTION_KIND_SLOT: usize = 2;
/// Slot of the internal Map/Set iterator's «fast» marker (`Value::Bool(true)`).
const MAP_ITER_FAST: usize = 4;
/// Slot of the internal Map/Set iterator's reusable iterator-result object.
const MAP_ITER_RESULT: usize = 5;

/// Field count of the internal CopyDataProperties key cursor.
///
/// `EnumOwnKeys` produces it and the very next `GetIterator` consumes it, so no
/// guest code can ever name the record. Seven slots are a free discriminator in
/// `vm_array_iterator_next`: no other `ArrayIterator`-shaped record has seven
/// (the for-in plan iterator uses six, the loop-private array iterator five, a
/// guest array iterator three, a `%TypedArray%` iterator four).
const REST_CURSOR_FIELDS: usize = 7;
/// `next` — the pristine `%ArrayIteratorPrototype%.next` builtin, so the copy
/// loop's `CallMethod "next"` is one own-field read instead of a prototype walk.
const REST_NEXT: usize = 0;
/// `value` — the key the last step yielded; the copy loop reads it back with
/// `GetProp "value"` on the iterator result.
const REST_VALUE: usize = 1;
/// `done` — the step's completion flag, read by `IteratorDone`.
const REST_DONE: usize = 2;
/// «keys» — the own enumerable key names, in `[[OwnPropertyKeys]]` order.
const REST_KEYS: usize = 3;
/// «pos» — index of the next name to yield.
const REST_POS: usize = 4;
/// «kind» — the cursor marker (`REST_CURSOR_KIND`).
const REST_KIND: usize = 5;
/// «restkeys» — the shape marker; the slot no other `ArrayIterator` record has.
const REST_MARK: usize = 6;
/// The «kind» value of a CopyDataProperties key cursor.
const REST_CURSOR_KIND: &str = "restkeys";

/// A one-byte ASCII string: the UTF-16 code unit IS the UTF-8 byte.
#[inline]
fn ascii_unit_string(b: u8) -> String {
    let mut s = String::with_capacity(1);
    s.push(b as char);
    s
}

/// `JX_ITER_FAST=0` restores the pre-lane iterator advance cost model.
///
/// Both iterator fast lanes (the `call_builtin` `next` hoist and the ASCII
/// unit-value table below) read this once per process, so a single binary can
/// be A/B'd against itself exactly as `JX_VM_OWNPROP_FAST` does. The default
/// (unset) is ON: the lanes are semantically invisible, so nothing but the
/// cost model changes.
#[inline]
pub(crate) fn iter_fast_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("JX_ITER_FAST").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

/// Switch for the Map-entries iteration pair allocation. `JX_ITER_PAIR=0`
/// restores the `vm_array_from_values` cost model (a transient `vec![k, v]`
/// per step); unset is ON. Purely a cost model: both modes build the same
/// `[key, value]` array (same shape, prototype and dense fields).
#[inline]
pub(crate) fn iter_pair_direct_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("JX_ITER_PAIR").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

thread_local! {
    /// The 128 single-code-unit ASCII strings as `Value`s, built once per
    /// thread on first use.
    ///
    /// `SharedString::from(String)` already answers every one-byte string
    /// from a 256-entry singleton table, so the *storage* was already shared;
    /// what the string iterator paid per character was the one-byte Rust
    /// `String` it built to reach that table — a `malloc` plus its `free` for
    /// every `next()`. A cached handle removes both. Strings are immutable and
    /// compared by content (`===`, `SameValue`, property keys), so a cached
    /// handle is indistinguishable from a freshly built one: there is no
    /// string identity to observe. `Value::String` holds an `Arc<Storage>`,
    /// not a heap object, so nothing here is a GC root.
    static ASCII_UNIT_VALUES: std::cell::RefCell<Vec<Value>> =
        std::cell::RefCell::new(Vec::new());
}

/// One ASCII byte as a single-code-unit string `Value`.
///
/// `b >= 128` cannot occur on the string iterator's ASCII lane (an ASCII
/// source has no such byte), but it is handled by the allocation path anyway
/// so the helper stays total.
#[inline]
fn ascii_unit_value(b: u8) -> Value {
    if b >= 128 || !iter_fast_on() {
        return Value::String(ascii_unit_string(b).into());
    }
    ASCII_UNIT_VALUES.with(|cached| {
        let mut table = cached.borrow_mut();
        if table.len() != 128 {
            table.clear();
            for i in 0u8..128 {
                table.push(Value::String(ascii_unit_string(i).into()));
            }
        }
        crate::vm::ops_objects::clone_value(&table[b as usize])
    })
}

/// One string-iterator step over a UTF-16 code-unit view.
///
/// A surrogate pair is consumed as one code point, an unpaired surrogate as
/// its own value, exactly like `Value::from_utf16_units` renders it.
#[inline]
fn string_iter_step(units: &[u16], pos: usize) -> (Value, bool, usize) {
    match units.get(pos) {
        Some(&first) => {
            let count = if (0xD800..=0xDBFF).contains(&first)
                && matches!(units.get(pos + 1), Some(&u) if (0xDC00..=0xDFFF).contains(&u))
            {
                2
            } else {
                1
            };
            (
                Value::from_utf16_units(units[pos..pos + count].to_vec()),
                false,
                count,
            )
        }
        None => (Value::Undefined, true, 0),
    }
}

/// The `«units»` slot of a fresh StringIterator: the UTF-16 view its steps
/// use, built ONCE instead of re-encoding the source on every `next()`
/// (which made a loop O(len²)):
///
///  * `Bool(false)` — an ASCII source: the unit index IS the byte index, so
///    no view is needed at all;
///  * `Utf16String(u)` — a non-ASCII UTF-8 source: its unit view;
///  * `Bool(true)` — the source is already a `Utf16String`, so `fields[0]`
///    IS the view and nothing is copied.
fn string_units_view(source: &Value) -> Value {
    match source {
        Value::String(s) => {
            if s.is_ascii() {
                Value::Bool(false)
            } else {
                Value::Utf16String(s.encode_utf16().collect())
            }
        }
        Value::Utf16String(_) => Value::Bool(true),
        _ => Value::Undefined,
    }
}

/// Length of a string value in UTF-16 CODE UNITS: the index range of a string
/// primitive's own property keys.
///
/// A string is a sequence of code units, so an astral character occupies two
/// indices and an unpaired surrogate one. `chars().count()` counted Unicode
/// scalar values instead, which silently dropped every index a surrogate pair
/// occupies — `for (k in "\u{1F600}")` enumerated nothing where node
/// enumerates "0" and "1". No allocation: `len_utf16` is exact per char.
pub(crate) fn string_code_unit_len(v: &Value) -> usize {
    match v {
        Value::String(s) => s.chars().map(|c| c.len_utf16()).sum(),
        Value::Utf16String(u) => u.len(),
        _ => 0,
    }
}

/// Outcome of `iterator_done`: the boolean directly, or a getter frame the
/// interpreter must push (the getter's result is the `done` value).
pub enum DoneStep {
    Done(bool),
    Getter(Value, Value),
}

/// One pending `ArrayIterator.next` step over a Proxy `[[IteratedArrayLike]]`
/// (see `Interpreter::array_iterator_step_lane`).
///
/// Holds no `ObjectRef` a collection could invalidate: the record is kept as a
/// `Value` so the parking frame's GC visitor relocates it (see
/// `frame::Frame::visit_values`), and every other field is plain data.
#[derive(Debug, Clone)]
pub struct ArrayIterStep {
    /// The ArrayIterator record.
    pub iter: Value,
    /// `[[ArrayLikeNextIndex]]` read when the step began.
    pub pos: usize,
    /// Parsed «kind»: 0 = values, 1 = keys, 2 = entries.
    pub kind: u8,
    /// The in-flight observable read.
    pub stage: ArrayIterStage,
    /// `LengthOfArrayLike` answered for this step (meaningful once `stage` is
    /// `Element`).
    pub length: usize,
}

/// The in-flight observable read of one ArrayIterator step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArrayIterStage {
    /// `Get(iterated, "length")` is in flight.
    Length,
    /// `Get(iterated, ToString(pos))` is in flight.
    Element,
}

impl ArrayIterStep {
    pub(crate) fn visit_values<F: FnMut(&Value)>(&self, mut f: F) {
        f(&self.iter);
    }
    pub(crate) fn visit_values_mut<F: FnMut(&mut Value)>(&mut self, mut f: F) {
        f(&mut self.iter);
    }
}

/// Outcome of one resumable read (`Get(iterated, key)`).
enum ArrayIterRead {
    /// The value, read without running guest code.
    Value(Value),
    /// A guest continuation was pushed for `key`; `caller` is the index of the
    /// frame that called `next` (captured BEFORE the push) and the second field
    /// is the state to resume with that call's completion.
    Park(ArrayIterStep, usize),
    /// The read raised a JavaScript exception.
    Raise(Value),
}

/// `ToLength` of the `length` value an ArrayIterator step read.
///
/// Identical coercion to the synchronous reader's `iterator_length`; a
/// `length` that is an OBJECT needing a guest `ToPrimitive` keeps the
/// fail-closed TypeError (declining a value, never inventing one).
fn array_iter_to_length(v: &Value) -> Result<usize, String> {
    let n = crate::runtime::coercion::primitive_to_number(v)
        .ok_or("TypeError: ArrayIterator length requires a continuation")??;
    if n.is_nan() || n <= 0.0 {
        Ok(0)
    } else {
        Ok(n.floor().min(9007199254740991.0) as usize)
    }
}

impl Interpreter {
    /// `get_iterator rd, ro`. Returns `Ok(true)` when a callee frame was
    /// pushed (the `obj[Symbol.iterator]()` call — `rd` is then written by
    /// the return path, like `Call`); `Ok(false)` when `rd` was written
    /// directly here.
    pub fn vm_get_iterator(
        &mut self,
        module: &BytecodeModule,
        dst: Reg,
        obj: Value,
    ) -> Result<bool, String> {
        use crate::vm::ops_async::BuiltinOutcome;
        use crate::vm::ops_classes::PropOutcome;
        // A for-in key list whose receiver (or a level of its prototype chain)
        // is a Proxy arrives as the enumeration cursor: its `ownKeys` /
        // `getOwnPropertyDescriptor` / `getPrototypeOf` traps are guest code,
        // and THIS instruction is the one that can suspend for them.
        if let Value::Object(o) = &obj {
            if self.forin_cursor_is(*o) {
                let cursor = *o;
                // A chain with no Proxy needs no guest code per key, so the
                // plan is handed over as a lazy iterator and every key is
                // re-checked when the loop asks for it. A chain with a Proxy
                // runs its traps here, at the one instruction that can suspend
                // for them.
                if !matches!(self.forin_slot(cursor, FL_WALK), Value::Bool(true)) {
                    return self.forin_install_lazy(dst, cursor);
                }
                return self.forin_cursor_drive(Some(module), dst, cursor, None);
            }
        }
        // The CopyDataProperties key cursor `EnumOwnKeys` just produced is its
        // own iterator: it already holds the key list, the cursor and the result
        // slots the copy loop reads, so installing it IS the whole of
        // `GetIterator` — no `@@iterator` resolution, no iterator record, no
        // result object (see `make_rest_cursor`). It is loop-private: nothing
        // but the immediately following copy loop ever names it.
        if let Value::Object(o) = &obj {
            if self.rest_cursor_is(*o) {
                self.vm_store_iterator(dst, obj.clone())?;
                return Ok(false);
            }
        }
        // `@@iterator` is resolved EXACTLY ONCE here and shared by both the
        // elision test below and the generic call at the bottom, so the
        // resolution stays observable exactly as many times as before (a
        // getter, a Proxy get-trap in the prototype chain or any other
        // guest-visible resolution still runs once, never twice).
        let key = Value::Symbol(SYMBOL_ITERATOR);
        // Captured BEFORE any call: a getter (or a getter's own callee) pushes
        // frames, and the parking slot belongs to THIS frame, not to the one
        // that is about to run.
        let caller = self.frames.len().checked_sub(1).ok_or("missing iterator caller")?;
        let resolved: Option<Value> = match &obj {
            Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. }
                if !self.vm_is_proxy(&obj) =>
            {
                match self.vm_get_prop_or_accessor(obj.clone(), key.clone())? {
                    PropOutcome::Value(v) => Some(v),
                    // A getter supplies the method: park on it exactly like
                    // the generic call path does, with the receiver retained.
                    PropOutcome::Getter(f, recv) => match self.call_function_value(module, f, recv, Vec::new())? {
                        BuiltinOutcome::Direct(v) => Some(v),
                        BuiltinOutcome::Pushed => {
                            self.frames[caller].pending_mcall = Some((dst, obj, Vec::new()));
                            return Ok(true);
                        }
                        BuiltinOutcome::Raise(v) => { self.unwind(module, v)?; return Ok(true); }
                    },
                }
            }
            _ => None,
        };
        // Tier-0 fast lane: a plain array whose `@@iterator` still resolves to
        // the pristine `%Array.prototype%` builtin gets an INTERNAL array
        // iterator (same shape name, same prototype, two extra private slots)
        // instead of running that builtin. Everything observable — the
        // resolution itself, the `next`/`return` lookups, the close protocol
        // and the result objects — stays byte-identical, and every non-plain
        // case falls through to the generic path below.
        if let Some(f) = &resolved {
            if self.pristine_array_iterator_method(f) && self.elidable_array_receiver(&obj) {
                let iter=self.make_fast_array_iterator(obj.clone())?;
                self.set_reg(dst, iter)?;
                return Ok(false);
            }
            // Same elision for a plain Map/Set whose `@@iterator` still
            // resolves to the pristine `%Map.prototype%[@@iterator]` /
            // `%Set.prototype%[@@iterator]` builtin: the internal record is
            // the same shape name, brand and prototype with two private
            // slots added, so `next`/`return`, the `%MapIteratorPrototype%`
            // brand and `IteratorClose` resolve identically. Any other
            // receiver or method keeps the observable call below.
            if let Some(brand) = self.pristine_collection_iterator_method(f) {
                if let Some(iter) = self.make_fast_collection_iterator(&obj, brand)? {
                    self.set_reg(dst, iter)?;
                    return Ok(false);
                }
            }
        }
        match &obj {
            Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. } => {
                let outcome = if self.vm_is_proxy(&obj) {
                    self.vm_proxy_opcode(module, "Reflect.get", vec![obj.clone(), key], false)?
                } else {
                    // Not a Proxy, so the resolution above always produced the
                    // method; a `None` here is unreachable and degrades to the
                    // same TypeError a missing `@@iterator` raises.
                    match resolved {
                        Some(f) => BuiltinOutcome::Direct(f),
                        None => BuiltinOutcome::Direct(Value::Undefined),
                    }
                };
                match outcome {
                    BuiltinOutcome::Direct(f) => self.vm_get_iterator_method(module, dst, obj, f),
                    BuiltinOutcome::Pushed => {
                        // Existing rooted call continuation retains the receiver until
                        // the accessor (or proxy trap) supplies the iterator method.
                        self.frames[caller].pending_mcall = Some((dst, obj, Vec::new()));
                        Ok(true)
                    }
                    BuiltinOutcome::Raise(v) => { self.unwind(module, v)?; Ok(true) }
                }
            }
            Value::String(_) | Value::Utf16String(_) => {
                let it=self.make_fast_string_iterator(obj.clone())?;
                self.set_reg(dst,it)?;
                Ok(false)
            }
            _ => Err(format!("TypeError: value is not iterable: {obj:?}")),
        }
    }

    pub(crate) fn vm_get_iterator_method(&mut self, module: &BytecodeModule, dst: Reg, obj: Value, f: Value) -> Result<bool, String> {
        use crate::vm::ops_async::BuiltinOutcome;
        // The resume point of a parked for-in trap call: `obj` is the cursor
        // and `f` the trap's completion (the same shape `@@iterator` reached
        // through a getter arrives in).
        if let Value::Object(c) = &obj {
            if self.forin_cursor_is(*c) {
                let cursor = *c;
                return self.forin_cursor_drive(Some(module), dst, cursor, Some(f));
            }
        }
        if !self.reflect_callable(&f) {
            return Err("TypeError: value is not iterable (no callable Symbol.iterator)".into());
        }
        match self.call_function_value(module, f, obj, Vec::new())? {
            BuiltinOutcome::Direct(v) => { self.vm_store_iterator(dst, v)?; Ok(false) }
            BuiltinOutcome::Pushed => Ok(true),
            BuiltinOutcome::Raise(v) => { self.unwind(module, v)?; Ok(true) }
        }
    }

    /// Is `f` the pristine `%Array.prototype%[@@iterator]` builtin?
    ///
    /// That value is an unbound `BuiltinMethod` (`ArrayProto.values`, receiver
    /// `null`), and `strict_eq` compares it by method name. Anything else — a
    /// guest function, a bound function, a realm-wrapped builtin — keeps the
    /// observable call.
    pub(crate) fn pristine_array_iterator_method(&self, f: &Value) -> bool {
        matches!(f,
            Value::BuiltinMethod { method, receiver }
                if method == "ArrayProto.values" && matches!(&**receiver, Value::Null))
    }

    /// May the elided (internal) array iterator stand in for `obj`'s
    /// `%Array.prototype%[@@iterator]` result?
    ///
    /// The internal iterator is identical to that result from every angle the
    /// bytecode (and therefore the guest) can observe: the same shape name, the
    /// same `%ArrayIteratorPrototype%`, the same lazy per-element `Get`, the
    /// same live `length` read and the same absent `return`. So the elision is
    /// admitted only while the receiver itself keeps that exact protocol:
    ///
    ///  * a real array with no Proxy wrapper (typed arrays, strings, Map/Set,
    ///    generators, Arguments and plain objects keep their own machinery);
    ///  * `@@iterator` resolved to the pristine builtin (checked by the caller
    ///    on the single shared resolution).
    ///
    /// Replacing `Array.prototype[Symbol.iterator]` mid-loop is therefore
    /// observed by the NEXT loop, never by this one — exactly as before,
    /// because the loop caches its `next` method at entry.
    pub(crate) fn elidable_array_receiver(&self, obj: &Value) -> bool {
        let Value::Object(o) = obj else { return false };
        let o = *o;
        if !is_array(&self.heap, o) || self.vm_is_proxy(obj) {
            return false;
        }
        crate::vm::helpers::bigint_digits(&self.heap, obj).is_none()
    }

    pub(crate) fn vm_store_iterator(&mut self, dst: Reg, value: Value) -> Result<(), String> {
        if !matches!(value, Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. })
            || crate::vm::helpers::bigint_digits(&self.heap, &value).is_some() {
            return Err("TypeError: iterator is not an object".into());
        }
        self.set_reg(dst, value)
    }

    /// `iterator_done rd, rres` raises TypeError unless `rres` is an object;
    /// returns ToBoolean(rres.done).
    /// `iterator_done rd, rres` raises TypeError unless `rres` is an object;
    /// returns ToBoolean(rres.done). An accessor `done` yields
    /// `DoneStep::Getter`: the caller pushes the getter and applies
    /// ToBoolean to its result (spec IteratorComplete reads `done` with
    /// [[Get]] semantics).
    pub fn vm_iterator_done(&mut self, res: Value) -> Result<DoneStep, String> {
        match &res {
            Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. }
                if crate::vm::helpers::bigint_digits(&self.heap, &res).is_none() => {
                // `done` is read with [[Get]] semantics: an accessor fires
                // its getter and the getter's result is the done value
                // (test262 for-of/iterator-next-result-done-attr.js).
                match self.vm_get_prop_or_accessor(res.clone(), Value::String("done".into()))? {
                    crate::vm::ops_classes::PropOutcome::Value(d) => {
                        Ok(DoneStep::Done(to_boolean_heap(&self.heap, &d)))
                    }
                    crate::vm::ops_classes::PropOutcome::Getter(f, recv) => {
                        Ok(DoneStep::Getter(f, recv))
                    }
                }
            }
            // node's message renders the *value*, not the Rust debug form:
            // `TypeError: Iterator result undefined is not an object`
            // (test262 for-of/iterator-next-result-type.js and the dstr
            // `array-elem-iter-*` close families).
            other => Err(format!(
                "TypeError: Iterator result {} is not an object",
                crate::vm::helpers::render(other)
            )),
        }
    }

    /// Own keys of `obj` in ES [[OwnPropertyKeys]] order, for the object-rest /
/// object-spread copy (spec CopyDataProperties → `OwnPropertyKeys(rval,
/// own)`): canonical array indices ascending, then string keys in creation
/// order, then symbol keys in creation order.
///
/// This is deliberately NOT `vm_enum_keys` (which walks the prototype chain
/// and drops symbols — that is for-in's rule) and not `vm_enum_own_keys`
/// (which returns creation order only). Both `{...o}` and `({...r} = o)`
/// copy own symbol-keyed properties too, firing their getters; node's
/// `obj-rest-order.js` observes the getter order `[1, 'z', 'a',
/// "Symbol(foo)"]`.
pub(crate) fn vm_enum_rest_keys(&mut self, obj: Value) -> Result<Value, String> {
    let mut strings: Vec<String> = Vec::new();
    let mut symbols: Vec<String> = Vec::new();
    if let Value::Object(o) = &obj {
        let o = *o;
        strings = self.own_enumerable_names(o)?;
        order_own_keys(&mut strings);
        // Own enumerable symbol keys. A symbol property is stored either as
        // the data field `@@symbol:<id>` or as an accessor pair
        // `«get»@@symbol:<id>` / `«set»@@symbol:<id>`; `property_attrs`
        // records enumerability under the plain symbol name, exactly as
        // `own_string_names` does for string keys.
        let (shape_id, nfields) = {
            let h = heap_get(&self.heap, o)?;
            (h.shape_id, h.fields.len())
        };
        // The symbol-key scan is O(field_names) and almost always finds
        // nothing (ordinary objects carry no symbol slots), so probe the shape
        // by reference first and only clone + walk it when a symbol field is
        // actually present. This keeps `{...plainObj}` (the common object
        // spread) off an O(fields) clone and re-parse per call.
        let has_symbol = self
            .heap
            .get_shape(shape_id)
            .map(|s| {
                s.field_names.iter().take(nfields).any(|n| {
                    let plain = n
                        .strip_prefix("«get»")
                        .or_else(|| n.strip_prefix("«set»"))
                        .unwrap_or(n.as_str());
                    plain.starts_with("@@symbol:") || plain.starts_with("@@sym:")
                })
            })
            .unwrap_or(false);
        if has_symbol {
            let field_names = self
                .heap
                .get_shape(shape_id)
                .map(|s| s.field_names.clone())
                .unwrap_or_default();
            for (idx, n) in field_names.iter().enumerate() {
                if idx >= nfields {
                    break;
                }
                let plain = match n.strip_prefix("«get»").or_else(|| n.strip_prefix("«set»")) {
                    Some(rest) => rest,
                    None => n.as_str(),
                };
                let is_symbol = plain.starts_with("@@symbol:") || plain.starts_with("@@sym:");
                if !is_symbol {
                    continue;
                }
                if symbols.iter().any(|s| s == plain) {
                    continue;
                }
                let enumerable = self
                    .property_attrs
                    .get(&(o.0, plain.to_string()))
                    .map(|a| a.1)
                    // A symbol-keyed accessor installed by
                    // `Object.defineProperty` records its attrs; a plain
                    // `o[s] = v` write records none and is enumerable.
                    .unwrap_or(true);
                if enumerable {
                    symbols.push(plain.to_string());
                }
            }
        }
        let classy = obj_flags(&self.heap, o)
            .map(|f| f & crate::vm::helpers::FLAG_CLASS != 0)
            .unwrap_or(false);
        crate::vm::ops_objects::order_class_names(classy, &mut strings);
    }
    // A string receiver's own keys are its indices (spec
    // StringExoticObject [[OwnPropertyKeys]]): `{...rest} = "foo"` copies
    // "f"/"o"/"o" (test262 dstr/obj-rest-str-val.js). `length` is NOT an
    // own key of a primitive string.
    //
    // The index range is the string's length in UTF-16 CODE UNITS, not in
    // Unicode scalar values: a string is a sequence of code units, so an
    // astral character occupies two indices and an unpaired surrogate one
    // (`for (k in "\u{1F600}")` enumerates "0" and "1" in node, and
    // `{...("\uD800")}` has the single key "0"). `chars().count()` counted
    // scalar values and so dropped every index a surrogate pair occupies.
    for i in 0..string_code_unit_len(&obj) {
        strings.push(i.to_string());
    }
    let mut out: Vec<Value> = strings.into_iter()
        .map(|s| crate::vm::helpers::key_storage_value(&s)).collect();
    out.extend(symbols.into_iter().map(|s| Value::String(s.into())));
    // Hand the copy loop a key CURSOR rather than a bare key array. Both
    // emitters of `EnumOwnKeys` (`lower_object_rest` and the object-literal
    // `{...o}` copy) immediately emit `GetIterator` on this register and then
    // run the fixed copy loop, so the record never reaches guest code and the
    // generic protocol's key-array iterator and per-step result object are pure
    // overhead. The cursor carries the same key list and answers `next`,
    // `done` and `value` from its own slots (see `make_rest_cursor`).
    let keys = self.make_array_value(out);
    self.make_rest_cursor(keys)
}

/// Is `o` the internal CopyDataProperties key cursor?
///
/// Three independent tests, all of which the one producer satisfies and no
/// guest-reachable value does: the `ArrayIterator` shape name (the brand the
/// `next` builtin checks), the 7-slot record (no other `ArrayIterator`-shaped
/// record has seven — a guest array iterator has three, a `%TypedArray%`
/// iterator four), and the «kind»/«restkeys» markers. A plain 7-element ARRAY
/// shares the slot count but not the shape name, so `for (x of [...7 elems])`
/// can never be mistaken for a cursor.
#[inline]
fn rest_cursor_is(&self, o: ObjectRef) -> bool {
    if o.0 >= self.heap.object_count() {
        return false;
    }
    let h = self.heap.get(o);
    h.fields.len() == REST_CURSOR_FIELDS
        && self
            .heap
            .get_shape(h.shape_id)
            .is_some_and(|s| s.name == "ArrayIterator")
        && matches!(h.fields.get(REST_KIND), Some(Value::String(k)) if k.as_str() == REST_CURSOR_KIND)
        && matches!(h.fields.get(REST_MARK), Some(Value::Bool(true)))
}

/// Shape of the internal key cursor.
///
/// The interpreter caches its own shapes (`array_shape_id`,
/// `iter_result_shape_id`); this one has no interpreter field, because the
/// cursor is produced by `EnumOwnKeys`, whose only emitters are the object-rest
/// and object-spread copies. A validated thread-local cache answers the same id
/// for every heap whose shape table still holds this exact descriptor and
/// rebuilds it otherwise, so an id that names a different descriptor is never
/// reused (the `«restkeys»` marker slot is what makes the test exact).
fn rest_cursor_shape(&mut self) -> u32 {
    thread_local! {
        static CACHED: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    }
    if let Some(id) = CACHED.with(|c| c.get()) {
        let hit = self.heap.get_shape(id).is_some_and(|s| {
            s.name == "ArrayIterator"
                && s.field_names.len() == REST_CURSOR_FIELDS
                && s.field_names[REST_MARK] == "«restkeys»"
        });
        if hit {
            return id;
        }
    }
    let id = self.heap.create_shape(
        "ArrayIterator".into(),
        ["next", "value", "done", "«keys»", "«pos»", "«kind»", "«restkeys»"]
            .iter()
            .map(|n| (*n).to_string())
            .collect(),
        vec![crate::vm::helpers::dynamic_field_type(); REST_CURSOR_FIELDS],
        0,
        crate::vm::helpers::object_elem_kind(),
    );
    CACHED.with(|c| c.set(Some(id)));
    id
}

/// The internal CopyDataProperties key cursor: an `ArrayIterator`-shaped record
/// that is BOTH its own iterator and its own iterator result.
///
/// `{...o}` and `({...rest} = o)` both lower to `EnumOwnKeys` → `GetIterator` →
/// the same fixed copy loop (`CallMethod "next"`, `IteratorDone`, `GetProp
/// "value"`, `GetProp src[k]`, `SetProp dst[k]`), and none of those records is
/// guest-reachable. So the two objects the generic protocol would build on top
/// of the key list — the key-array iterator and the per-step result object —
/// collapse into this one: `GetIterator` installs it as-is, `next` resolves to
/// an own data field, and every step rewrites the same `value`/`done`/«pos»
/// slots and returns the record itself. Shape name and prototype stay
/// `ArrayIterator` / `%ArrayIteratorPrototype%`, so the brand the `next` builtin
/// checks, `IteratorClose`, `Object.prototype.toString` and the result-object
/// reads answer exactly as they did for the array-iterator record this
/// replaces.
fn make_rest_cursor(&mut self, keys: Value) -> Result<Value, String> {
    let shape = self.rest_cursor_shape();
    let obj = self.heap.allocate(shape, REST_CURSOR_FIELDS);
    let proto = self.builtin_proto_for("ArrayIterator");
    {
        let h = heap_get_mut(&mut self.heap, obj)?;
        set_proto_link(h, Some(proto));
        h.fields[REST_NEXT] = Value::BuiltinMethod {
            receiver: Box::new(Value::Null),
            method: "ArrayIterator.next".into(),
        };
        h.fields[REST_VALUE] = Value::Undefined;
        // Not complete: `rest_cursor_next` derives completion from the key list
        // (an exhausted cursor latches «done» on its own), so the fresh record
        // must not look finished or the copy loop would stop before its first
        // key — an empty key list still answers {undefined, true} on the first
        // step, exactly like an exhausted `ArrayIterator`.
        h.fields[REST_DONE] = Value::Bool(false);
        h.fields[REST_KEYS] = keys;
        h.fields[REST_POS] = Value::Number(0.0);
        h.fields[REST_KIND] = Value::String(REST_CURSOR_KIND.into());
        h.fields[REST_MARK] = Value::Bool(true);
    }
    Ok(Value::Object(obj))
}

/// `next()` of the internal key cursor: one key per step, the cursor itself as
/// the recycled iterator result.
///
/// The key list is the private array `vm_enum_rest_keys` built, so the step is
/// one dense read plus three slot writes and allocates nothing.
fn rest_cursor_next(&mut self, o: ObjectRef) -> Result<Value, String> {
    let (keys, pos, done) = {
        let h = self.heap.get(o);
        let pos = match h.fields.get(REST_POS) {
            Some(Value::Number(p)) if *p >= 0.0 => *p as usize,
            Some(Value::Int(i)) if *i >= 0 => *i as usize,
            _ => 0,
        };
        let done = matches!(h.fields.get(REST_DONE), Some(Value::Bool(true)));
        let keys = match h.fields.get(REST_KEYS) {
            Some(Value::Object(k)) => *k,
            _ => return Err("ArrayIterator.next: key cursor lost its key list".into()),
        };
        (keys, pos, done)
    };
    // A completed cursor stays completed (spec IteratorComplete latches), so the
    // copy loop's `done` read keeps answering true.
    let key = if done || keys.0 >= self.heap.object_count() {
        None
    } else {
        let h = self.heap.get(keys);
        let head = crate::runtime::object::array_head(h);
        h.fields.get(pos + head).cloned()
    };
    if o.0 >= self.heap.object_count() {
        return Err("ArrayIterator.next: iterator out of range".into());
    }
    let h = self.heap.get_mut(o);
    match key {
        Some(k) => {
            if let Some(s) = h.fields.get_mut(REST_VALUE) {
                *s = k;
            }
            if let Some(s) = h.fields.get_mut(REST_DONE) {
                *s = Value::Bool(false);
            }
            if let Some(s) = h.fields.get_mut(REST_POS) {
                *s = Value::Number((pos + 1) as f64);
            }
        }
        None => {
            if let Some(s) = h.fields.get_mut(REST_VALUE) {
                *s = Value::Undefined;
            }
            if let Some(s) = h.fields.get_mut(REST_DONE) {
                *s = Value::Bool(true);
            }
        }
    }
    Ok(Value::Object(o))
}

/// `enum_keys rd, ro` — the for-in enumeration plan (see the module doc and
/// the cursor section above).
///
/// An object receiver gets the resumable cursor (its prototype chain may hold
/// a Proxy whose traps are guest code); a string primitive enumerates its
/// indices and every other primitive enumerates nothing (ES §14.7.5.7: no
/// throw).
///
/// A native function value is an enumerable target too: its own store is the
/// expando bag a guest created on it, and its chain continues into the
/// intrinsic `%Function.prototype%` like any other function's.
    pub fn vm_enum_keys(&mut self, obj: Value) -> Result<Value, String> {
        // An ordinary heap object and a native function value are both
        // enumerable targets: each has an own-key list and a prototype chain.
        // Only the primitive path differs. A native function value's own store
        // is the expando bag (`Array.zz = 5`), so treating it as a primitive
        // made `for-in` silently omit every own key.
        if matches!(&obj, Value::Object(_) | Value::BuiltinMethod { .. }) {
            return self.forin_enum_object_keys(obj);
        }
        let mut keys: Vec<String> = Vec::new();
        // UTF-16 code-unit indices, exactly as `vm_enum_rest_keys`
        // enumerates them (see `string_code_unit_len`): an astral
        // character owns two indices, an unpaired surrogate one, and a
        // `Value::Utf16String` receiver (a literal holding a lone
        // surrogate) owns its unit count too.
        for i in 0..string_code_unit_len(&obj) {
            keys.push(i.to_string());
        }
        Ok(self.make_array_value(keys.into_iter().map(|s| Value::String(s.into())).collect()))
    }

    /// The `EnumKeys` plan for an enumerable target: an ordinary heap object or
    /// a native function value (whose own store is the expando bag).
    fn forin_enum_object_keys(&mut self, receiver: Value) -> Result<Value, String> {
        // A Proxy anywhere in the chain can answer the walk with guest code, so
        // its plan can only be built by the driver: no array face then.
        if self.forin_chain_has_proxy(&receiver) {
            return self.forin_cursor_new(receiver, Vec::new(), None);
        }
        // No level can answer with guest code here, so the plan — and its key
        // list, which is what `EnumKeys` has always produced — can be walked
        // now. `next()` does NOT replay that answer: it walks the same plan and
        // re-checks each key as the loop asks for it, so a key the loop body
        // deleted before its turn is skipped (node: `ForInNext` re-checks
        // existence per step).
        let probe = match self.forin_cursor_new(receiver.clone(), Vec::new(), None)? {
            Value::Object(p) => p,
            _ => return Err("InternalError: for-in probe cursor is not an object".into()),
        };
        self.forin_collect_sync(probe)?;
        self.forin_plan_class_order(probe);
        let face = self.forin_build_face(probe)?;
        self.forin_cursor_new(receiver, face, Some(probe))
    }

    /// The `EnumKeys` array face of a fully collected ordinary chain: the
    /// plan's yieldable entries, in plan order.
    ///
    /// COLLECT has just taken every level's witness and nothing has run since
    /// (a chain with no Proxy executes no guest code), so each level's own-key
    /// set is exactly what `[[GetOwnProperty]]` answers. The only own key a
    /// level can hide behind an unchanged witness is a dense array slot that is
    /// the hole marker, so that one case is re-checked and every other key is
    /// yielded. The old code walked the plan through `forin_next_yield`, which
    /// re-pulled the cursor and re-derived the whole witness per key to reach
    /// the same answer.
    fn forin_build_face(&mut self, cursor: ObjectRef) -> Result<Vec<Value>, String> {
        if cursor.0 >= self.heap.object_count() {
            return Ok(Vec::new());
        }
        let (plan, enum0s, homes, levels) = {
            let h = self.heap.get(cursor);
            let base = h.fields.len().saturating_sub(FORIN_FIELDS);
            let slot = |k: usize| h.fields.get(base + k).cloned().unwrap_or(Value::Undefined);
            (slot(FL_PLAN), slot(FL_ENUM0), slot(FL_HOME), slot(FL_LEVELS))
        };
        let n = self.forin_len(&plan);
        let nlevels = self.forin_len(&levels);
        let mut face: Vec<Value> = Vec::with_capacity(n);
        for i in 0..n {
            if !matches!(self.forin_at(&enum0s, i), Value::Bool(true)) {
                continue;
            }
            let key = self.forin_at(&plan, i);
            // Borrow `key` only to read its name, so `face` can then take
            // ownership of it without a borrow conflict.
            let yieldable = match &key {
                // A UTF-16 name is never a canonical array index, so it can
                // never be a hole: it is always present.
                Value::Utf16String(_) => true,
                Value::String(s) => {
                    self.forin_collect_present(&levels, &homes, nlevels, i, s.as_str())
                }
                _ => false,
            };
            if yieldable {
                face.push(key);
            }
        }
        Ok(face)
    }

    /// Is a planned key still an own property of its HOME level at collection
    /// time? Only a dense array slot can be the hole marker behind an
    /// unchanged witness, so that is the entire check.
    fn forin_collect_present(
        &self,
        levels: &Value,
        homes: &Value,
        nlevels: usize,
        i: usize,
        name: &str,
    ) -> bool {
        let home = match self.forin_at(homes, i) {
            Value::Number(v) if v >= 0.0 => v as usize,
            Value::Int(v) if v >= 0 => v as usize,
            _ => 0,
        };
        if home >= nlevels {
            return true;
        }
        let level = self.forin_at(levels, home);
        let Value::Object(o) = level else { return true };
        if !is_array(&self.heap, o) {
            return true;
        }
        let Some(idx) = crate::vm::helpers::canonical_array_index(name) else {
            return true;
        };
        if idx < 0 {
            return true;
        }
        let idx = idx as usize;
        let h = self.heap.get(o);
        match h.fields.get(idx) {
            Some(Value::TdzSentinel) => self.heap.indexed_accessor(o, idx).is_some(),
            Some(_) => true,
            None => false,
        }
    }

    // ── the for-in cursor ─────────────────────────────────────────────────
    //
    // Every method below operates on the loop-private cursor described in the
    // section above. `ObjectRef`s are stable semantic indices and the cursor is
    // a live register value, so nothing here needs a GC root of its own.

    /// Build the cursor for an object receiver.
    ///
    /// The cursor is an ARRAY-shaped record on purpose: its element slots are
    /// the enumeration's key list (`face`), which is what the `EnumKeys`
    /// instruction has always produced and what a non-`GetIterator` reader of
    /// that value sees, with the fifteen state slots stored after them and the
    /// array's logical length pinned to the key count. `carried` hands the
    /// state (level list, plan, witnesses) of a synchronous probe cursor to the
    /// record the driver will use, so the plan is walked once.
    fn forin_cursor_new(
        &mut self,
        receiver: Value,
        face: Vec<Value>,
        carried: Option<ObjectRef>,
    ) -> Result<Value, String> {
        // A chain with a Proxy anywhere needs the driver (traps are guest
        // code); one with none can be handed over lazily.
        let walk = Value::Bool(self.forin_chain_has_proxy(&receiver));
        let (levels, wits, all, en, plan, home, enum0) = match carried {
            Some(p) => (
                self.forin_slot(p, FL_LEVELS),
                self.forin_slot(p, FL_WITS),
                self.forin_slot(p, FL_ALL),
                self.forin_slot(p, FL_EN),
                self.forin_slot(p, FL_PLAN),
                self.forin_slot(p, FL_HOME),
                self.forin_slot(p, FL_ENUM0),
            ),
            None => (
                self.make_array_value(vec![receiver.clone()]),
                self.make_array_value(Vec::new()),
                // FL_ALL / FL_EN are write-only bookkeeping: nothing reads
                // them, so they stay `undefined` rather than a fresh array.
                Value::Undefined,
                Value::Undefined,
                self.make_array_value(Vec::new()),
                self.make_array_value(Vec::new()),
                self.make_array_value(Vec::new()),
            ),
        };
        let out = self.make_array_value(Vec::new());
        let outhome = self.make_array_value(Vec::new());
        let n = face.len();
        // The cursor is an ARRAY-shaped record: its element prefix is the key
        // list and the state slots follow it, both reached by POSITION
        // (`forin_base` + `forin_slot`), never by field name. Naming every
        // element (`"0"`..`"n-1"`) only made `create_shape` hash O(n) strings
        // through SipHash on EVERY loop entry — the dominant cost of a for-in
        // over a wide object (perf: ~18% SipHash + ~3.5% `Type::hash` + the
        // per-name String/Type/Vec clones). A real array carries empty
        // `field_names` (see `helpers::make_array`) and this record is one, so
        // it does too: the shape is then interned once and shared by every
        // for-in cursor regardless of key count, and `set_array_logical_length`
        // below pins the logical length to the key count.
        let shape = self.heap.create_shape(
            FORIN_CURSOR_SHAPE.into(),
            Vec::new(),
            Vec::new(),
            FLAG_ARRAY,
            crate::vm::helpers::object_elem_kind(),
        );
        let cursor = self.heap.allocate(shape, n + FORIN_FIELDS);
        let phase: &str = if carried.is_some() { "next" } else { "collect-keys" };
        {
            let h = heap_get_mut(&mut self.heap, cursor)?;
            for (i, k) in face.into_iter().enumerate() {
                h.fields[i] = k;
            }
            h.fields[n + FL_LEVELS] = levels;
            h.fields[n + FL_WITS] = wits;
            h.fields[n + FL_ALL] = all;
            h.fields[n + FL_EN] = en;
            h.fields[n + FL_PLAN] = plan;
            h.fields[n + FL_HOME] = home;
            h.fields[n + FL_ENUM0] = enum0;
            h.fields[n + FL_OUT] = out;
            h.fields[n + FL_LI] = Value::Number(0.0);
            h.fields[n + FL_I] = Value::Number(0.0);
            h.fields[n + FL_PHASE] = Value::String(phase.into());
            h.fields[n + FL_KEY] = Value::Undefined;
            h.fields[n + FL_WLEVEL] = Value::Undefined;
            h.fields[n + FL_HOPS] = Value::Number(0.0);
            h.fields[n + FL_WALK] = walk;
            h.fields[n + FL_OUTHOME] = outhome;
        }
        // The element prefix is exactly the key count; the state slots after it
        // are not elements.
        self.heap.set_array_logical_length(cursor, n);
        Ok(Value::Object(cursor))
    }

    /// Does the prototype chain below `receiver` contain a Proxy (so that the
    /// walk needs guest code, which only the driver can run)?
    ///
    /// The chain walked here is exactly the chain [`Self::forin_next_proto`]
    /// walks. Only the driver can run the traps a Proxy answers with, so such a
    /// chain must refuse the synchronous probe.
    ///
    /// The walk goes through `forin_next_proto` rather than the raw heap link
    /// because a class object's superclass, and a native function value's
    /// intrinsic tail, are not encoded in the heap link at all: an ordinary
    /// `proto_of` scan would stop early and miss a Proxy the real walk reaches.
    /// `hops` bounds a cyclic chain exactly as it does in the walk.
    fn forin_chain_has_proxy(&mut self, receiver: &Value) -> bool {
        let mut cur = Some(receiver.clone());
        let mut hops = 0usize;
        while let Some(level) = cur {
            hops += 1;
            if hops > FORIN_MAX_HOPS {
                // Unbounded chain: refuse the synchronous probe.
                return true;
            }
            match &level {
                Value::Object(o) => {
                    if o.0 >= self.heap.object_count() {
                        return true;
                    }
                    if self.vm_is_proxy(&level) {
                        return true;
                    }
                }
                // A native function value is never a Proxy.
                Value::BuiltinMethod { .. } => {}
                // A primitive level ends the chain.
                _ => return false,
            }
            match self.forin_next_proto(&level) {
                Ok(Value::Null) => return false,
                Ok(next) => cur = Some(next),
                // Refuse the probe rather than guess at a chain we cannot read.
                Err(_) => return true,
            }
        }
        false
    }

    /// Is `o` one of this module's for-in cursors?
    fn forin_cursor_is(&self, o: ObjectRef) -> bool {
        crate::vm::helpers::shape_name_ref(&self.heap, o) == Some(FORIN_CURSOR_SHAPE)
    }

    /// Offset of the state slots inside a cursor (its element prefix is the
    /// key list, so the state starts after it).
    fn forin_base(&self, c: ObjectRef) -> usize {
        if c.0 >= self.heap.object_count() {
            return 0;
        }
        self.heap.get(c).fields.len().saturating_sub(FORIN_FIELDS)
    }

    /// One cursor slot (range-checked: never panics on a stale handle).
    fn forin_slot(&self, c: ObjectRef, i: usize) -> Value {
        if c.0 >= self.heap.object_count() {
            return Value::Undefined;
        }
        let base = self.forin_base(c);
        self.heap.get(c).fields.get(base + i).cloned().unwrap_or(Value::Undefined)
    }

    fn forin_set(&mut self, c: ObjectRef, i: usize, v: Value) {
        if c.0 >= self.heap.object_count() {
            return;
        }
        let base = self.forin_base(c);
        if let Some(slot) = self.heap.get_mut(c).fields.get_mut(base + i) {
            *slot = v;
        }
    }

    /// A `usize` slot (never panics: a malformed slot reads as 0).
    fn forin_num(&self, c: ObjectRef, i: usize) -> usize {
        match self.forin_slot(c, i) {
            Value::Number(n) if n >= 0.0 => n as usize,
            Value::Int(n) if n >= 0 => n as usize,
            _ => 0,
        }
    }

    fn forin_set_num(&mut self, c: ObjectRef, i: usize, n: usize) {
        self.forin_set(c, i, Value::Number(n as f64));
    }

    fn forin_phase(&self, c: ObjectRef) -> String {
        match self.forin_slot(c, FL_PHASE) {
            Value::String(s) => s.as_str().to_string(),
            _ => String::new(),
        }
    }

    fn forin_set_phase(&mut self, c: ObjectRef, phase: &str) {
        self.forin_set(c, FL_PHASE, Value::String(phase.into()));
    }

    /// Length of one of the cursor's internal arrays.
    fn forin_len(&self, arr: &Value) -> usize {
        match arr {
            Value::Object(a) if a.0 < self.heap.object_count() => self.heap.get(*a).fields.len(),
            _ => 0,
        }
    }

    /// One element of the cursor's internal arrays.
    fn forin_at(&self, arr: &Value, i: usize) -> Value {
        match arr {
            Value::Object(a) if a.0 < self.heap.object_count() => {
                self.heap.get(*a).fields.get(i).cloned().unwrap_or(Value::Undefined)
            }
            _ => Value::Undefined,
        }
    }

    /// Push onto one of the cursor's internal arrays. These arrays are private
    /// to the walk (never handed to guest code), so their element vector IS
    /// their contents; `length` is never read.
    fn forin_push(&mut self, arr: Value, v: Value) {
        if let Value::Object(a) = arr {
            if a.0 < self.heap.object_count() {
                self.heap.get_mut(a).fields.push(v);
            }
        }
    }

    /// A cursor slot that holds an array, with `v` pushed onto it.
    fn forin_push_slot(&mut self, c: ObjectRef, slot: usize, v: Value) {
        let arr = self.forin_slot(c, slot);
        self.forin_push(arr, v);
    }

    /// One chain level.
    fn forin_level(&self, c: ObjectRef, i: usize) -> Value {
        let levels = self.forin_slot(c, FL_LEVELS);
        self.forin_at(&levels, i)
    }

    /// `(shape_id, fields.len(), array_named len)` of a level: the witness that
    /// decides whether its own keys can have changed since collection.
    fn forin_wit_now(&self, level: &Value) -> (f64, f64, f64) {
        // A native function level's intrinsics never change, so its whole
        // mutable own store — and therefore its whole witness — is the expando
        // bag. `-1.0` is a value no real witness can take, so "no bag at
        // collection" never equals "a bag now" and the deleted-key re-probe
        // still runs.
        let o = match level {
            Value::Object(o) => *o,
            Value::BuiltinMethod { method, .. } => match self.builtin_expando_ref(method) {
                Some(b) => b,
                None => return (-1.0, -1.0, -1.0),
            },
            _ => return (0.0, 0.0, 0.0),
        };
        if o.0 >= self.heap.object_count() {
            return (0.0, 0.0, 0.0);
        }
        let h = self.heap.get(o);
        let named = self.heap.array_named(o).map(|e| e.len() as f64).unwrap_or(-1.0);
        (h.shape_id as f64, h.fields.len() as f64, named)
    }

    /// The stored witness of `level` (index into «levels»).
    fn forin_wit(&self, c: ObjectRef, level: usize) -> (f64, f64, f64) {
        let wits = self.forin_slot(c, FL_WITS);
        let base = level * 3;
        let n = |i: usize| match self.forin_at(&wits, i) {
            Value::Number(v) => v,
            Value::Int(v) => v as f64,
            _ => 0.0,
        };
        (n(base), n(base + 1), n(base + 2))
    }

    /// Mark one key as yielded, recording the level that claimed it.
    ///
    /// `home` is the index in «levels» of the first level the probe found the
    /// name own at. It bounds the revocation test `forin_walk_next` performs
    /// per key: node's per-key re-check walks the receiver outwards and stops
    /// at the first owning level, so a revoked Proxy BELOW that level is never
    /// touched (measured: `var o=Object.create(revoked); o.y=2; o.z=3` still
    /// yields `z` after the revoke).
    fn forin_yield(&mut self, c: ObjectRef, key: &Value, home: usize) {
        self.forin_push_slot(c, FL_OUT, key.clone());
        self.forin_push_slot(c, FL_OUTHOME, Value::Number(home as f64));
    }

    /// Advance the VISIT cursor to the next plan entry.
    fn forin_next_key(&mut self, c: ObjectRef) {
        let i = self.forin_num(c, FL_I) + 1;
        self.forin_set_num(c, FL_I, i);
        self.forin_set_phase(c, "next");
    }

    /// Every name the plan already claims, as a hash set.
    ///
    /// This is the cross-level shadow test ("first sight of a name wins").
    /// Snapshotting the plan once per level makes collection O(keys); the
    /// former per-name linear `plan` scan made one level O(keys^2), which is
    /// why a 3 000-key object cost 60x a 100-key one per step.
    fn forin_claimed(&self, c: ObjectRef) -> crate::vm::fast_hash::FxHashSet<String> {
        let mut set = crate::vm::fast_hash::FxHashSet::default();
        if c.0 >= self.heap.object_count() {
            return set;
        }
        let plan = self.forin_slot(c, FL_PLAN);
        let n = self.forin_len(&plan);
        set.reserve(n);
        for i in 0..n {
            let item = self.forin_at(&plan, i);
            if let Some(name) = Self::forin_key_name(&item) {
                set.insert(name);
            }
        }
        set
    }

    /// A `[[OwnPropertyKeys]]` entry as its internal storage name, or `None`
    /// for a key type a for-in never yields (a symbol).
    fn forin_key_name(item: &Value) -> Option<String> {
        crate::vm::helpers::key_value_storage_name(item)
    }

    /// Record one level's own keys: store its witness, and claim the names no
    /// inner level has claimed yet.
    fn forin_add_level_keys(
        &mut self,
        cursor: ObjectRef,
        level: &Value,
        all: Vec<String>,
        en: Option<Vec<String>>,
        always_visit: bool,
    ) -> Result<(), String> {
        let li = self.forin_num(cursor, FL_LI);
        // FL_ALL / FL_EN hold the level's raw own-name lists. Nothing ever
        // reads them (the VISIT walk re-derives every answer from
        // «plan»/«home»/«enum0»), so they stay `undefined` instead of a fresh
        // array plus one `String` per name, per level, per round.
        let (shape, nfields, named) = self.forin_wit_now(level);
        self.forin_push_slot(cursor, FL_WITS, Value::Number(shape));
        self.forin_push_slot(cursor, FL_WITS, Value::Number(nfields));
        self.forin_push_slot(cursor, FL_WITS, Value::Number(named));
        // Claimed-name set, seeded from the plan so far and extended as this
        // level claims names, exactly as the old linear rescan answered.
        let mut claimed = self.forin_claimed(cursor);
        // The enumerable subset of this level's own names. `en` is a slice of
        // `all`, so a hash membership test is the same answer as the former
        // O(keys) `en.iter().any(..)` scan, without the O(keys^2) collection.
        // When the two lists have equal length nothing on this level is
        // non-enumerable (the common object-literal/array case), and the
        // per-name probe is skipped entirely.
        // `None` means every name on this level is enumerable (the common
        // ordinary-object case), so no membership set is built at all.
        let all_enumerable = en.is_none();
        let enumerable: crate::vm::fast_hash::FxHashSet<&str> = match &en {
            None => crate::vm::fast_hash::FxHashSet::default(),
            Some(en) => en.iter().map(|s| s.as_str()).collect(),
        };
        for name in all {
            if claimed.contains(name.as_str()) {
                continue;
            }
            // node's visit list is a level's own ENUMERABLE names for an
            // ordinary object (its enum cache) and the whole `ownKeys` trap
            // result for a Proxy, whose per-key descriptor is asked
            // separately. A name that is own but non-enumerable is recorded
            // only so it shadows every deeper level (ES `visited`).
            let is_enum =
                always_visit || all_enumerable || enumerable.contains(name.as_str());
            self.forin_push_slot(cursor, FL_PLAN, crate::vm::helpers::key_storage_value(&name));
            self.forin_push_slot(cursor, FL_HOME, Value::Number(li as f64));
            self.forin_push_slot(cursor, FL_ENUM0, Value::Bool(is_enum));
            claimed.insert(name);
        }
        Ok(())
    }

    /// One ordinary level's own keys, as the COLLECT phase records them: the
    /// full own-name list (for shadowing) and the enumerable subset (for
    /// yielding). A module namespace's keys are live bindings, so reading one
    /// may evaluate the deferred module it belongs to (unchanged behaviour).
    fn forin_ordinary_keys(
        &mut self,
        level: &Value,
    ) -> Result<(Vec<String>, Option<Vec<String>>), String> {
        // A native function value owns what the intrinsic record publishes
        // (all non-enumerable) plus whatever a guest added to it (the expando
        // bag). Its `[[OwnPropertyKeys]]` is answered by the same two physical
        // owners `Object.getOwnPropertyNames` / `Object.keys` read, so the
        // for-in level walk can never drop the bag the way the bare
        // `Value::Object` destructuring below used to.
        if matches!(level, Value::BuiltinMethod { .. }) {
            let (all, en) = self.builtin_level_keys(level)?;
            let all_enumerable = en.len() == all.len();
            return Ok((all, if all_enumerable { None } else { Some(en) }));
        }
        let Value::Object(o) = level else {
            return Ok((Vec::new(), None));
        };
        let all = self.own_string_names(*o, false)?;
        if self.is_module_namespace(*o) {
            for name in &all {
                self.module_namespace_value(*o, &crate::vm::helpers::PropKey::Name(name.clone()))?;
            }
        }
        // When nothing here can make an own name non-enumerable, the
        // `enumerable_only` pass would return exactly `all`, so it is skipped.
        if self.forin_level_all_enumerable(*o)? {
            return Ok((all, None));
        }
        let en = self.own_string_names(*o, true)?;
        let subset = (en.len() != all.len()).then_some(en);
        Ok((all, subset))
    }

    /// Can every own string name of `o` be enumerated, so the enumerable pass
    /// of [`Self::own_string_names`] is guaranteed to equal its full pass?
    ///
    /// An ordinary own name's enumerability is decided by `property_attrs`
    /// (default `true`). With NO rows for `o` every name is therefore
    /// enumerable — but only for objects whose own-key list adds no name that
    /// is non-enumerable by construction (the `length` of an array, typed
    /// array or String object). Those, and a module namespace, are excluded so
    /// the caller's fallback answers them exactly.
    fn forin_level_all_enumerable(&mut self, o: ObjectRef) -> Result<bool, String> {
        if self.property_attrs.has_rows_for(o.0) {
            return Ok(false);
        }
        if obj_flags(&self.heap, o)? & FLAG_ARRAY != 0 {
            return Ok(false);
        }
        if self.string_exotic_primitive(o).is_some() {
            return Ok(false);
        }
        let shape_id = heap_get(&self.heap, o)?.shape_id;
        if let Some(s) = self.heap.get_shape(shape_id) {
            if crate::vm::helpers::is_typed_array_name(&s.name) || s.name == "ModuleNamespace" {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The Proxy behind `level`, if it is one, with node's revoked-Proxy
    /// TypeError for the operation about to be attempted.
    fn forin_proxy_level(&self, level: &Value, op: &str) -> Result<bool, String> {
        let Value::Object(o) = level else { return Ok(false) };
        if o.0 >= self.heap.object_count() {
            return Ok(false);
        }
        if !self.vm_is_proxy(level) {
            return Ok(false);
        }
        let handler = self.heap.get(*o).fields.get(1).cloned().unwrap_or(Value::Undefined);
        if !self.reflect_object(&handler) {
            // node: "Cannot perform 'ownKeys' on a proxy that has been
            // revoked" — a catchable TypeError, never a process exit.
            return Err(format!(
                "TypeError: Cannot perform '{op}' on a proxy that has been revoked"
            ));
        }
        Ok(true)
    }

    /// Run one `Reflect.*` internal method for the cursor, parking the
    /// `GetIterator` that drives it when the method needs guest code.
    ///
    /// `module` is `None` only for the synchronous probe `EnumKeys` runs to
    /// produce the key list; that walk can never reach a Proxy, so it can never
    /// reach this function.
    fn forin_reflect(
        &mut self,
        module: Option<&BytecodeModule>,
        dst: Reg,
        cursor: ObjectRef,
        method: &str,
        args: Vec<Value>,
    ) -> Result<ForinCall, String> {
        use crate::vm::ops_async::BuiltinOutcome;
        let module = match module {
            Some(m) => m,
            None => {
                return Err(
                    "InternalError: for-in needed guest code in a synchronous walk".into()
                )
            }
        };
        let caller = match self.frames.len().checked_sub(1) {
            Some(c) => c,
            None => return Err("missing for-in cursor caller".into()),
        };
        // The parking slot is set only once a callee frame actually exists, so
        // a refusal (`Err`) or a throw leaves the frame exactly as it was.
        match self.vm_proxy_opcode(module, method, args, false)? {
            BuiltinOutcome::Direct(v) => Ok(ForinCall::Value(v)),
            BuiltinOutcome::Pushed => {
                self.frames[caller].pending_mcall = Some((dst, Value::Object(cursor), Vec::new()));
                Ok(ForinCall::Parked)
            }
            BuiltinOutcome::Raise(v) => {
                self.unwind(module, v)?;
                Ok(ForinCall::Thrown)
            }
        }
    }

    /// `ToBoolean(desc.enumerable)` of a `[[GetOwnProperty]]` result, or `None`
    /// when the descriptor is `undefined` (the level does not own the key).
    fn forin_desc_enumerable(&mut self, desc: Value) -> Result<Option<bool>, String> {
        use crate::vm::ops_classes::PropOutcome;
        match &desc {
            Value::Undefined | Value::Null => Ok(None),
            other if self.reflect_object(other) => {
                match self.vm_get_prop_or_accessor(desc.clone(), Value::String("enumerable".into()))? {
                    PropOutcome::Value(b) => Ok(Some(to_boolean_heap(&self.heap, &b))),
                    // `Reflect.getOwnPropertyDescriptor` answers with a
                    // freshly normalized descriptor record whose `enumerable`
                    // is a data field; a getter here cannot occur, and running
                    // one synchronously would be guest code this step must not
                    // run.
                    PropOutcome::Getter(..) => Err(
                        "InternalError: for-in descriptor without a data enumerable".into(),
                    ),
                }
            }
            _ => Err("TypeError: for-in property descriptor is not an object".into()),
        }
    }

    /// Is `name` still an own property of the ordinary `level`?
    ///
    /// Enumerability is NOT re-read: it was settled at collection time, which
    /// is what node observes (a level's enum cache is not refreshed mid-loop, so
    /// a mid-iteration `enumerable: false` flip is not seen). Existence IS live:
    /// a key deleted by the loop body before its turn is skipped.
    ///
    /// The witness comparison is what keeps the mutation-free loop O(1) per
    /// key; a level that has changed since collection is re-enumerated exactly
    /// as `[[GetOwnProperty]]` would answer it.
    fn forin_ordinary_present(
        &mut self,
        cursor: ObjectRef,
        home: usize,
        level: &Value,
        name: &str,
    ) -> Result<bool, String> {
        // Only a native function level's expando-bag names are ever planned as
        // yieldable, and the bag is an ordinary object, so existence is asked
        // of the bag with the ordinary probe — `delete Array.zz` inside the
        // loop therefore skips the key exactly as node does.
        if matches!(level, Value::BuiltinMethod { .. }) {
            let Some(bag) = self.builtin_expando(level, false)? else { return Ok(false) };
            let wits = self.forin_slot(cursor, FL_WITS);
            let base = home * 3;
            let w = |k: usize| match self.forin_at(&wits, base + k) {
                Value::Number(v) => v,
                Value::Int(v) => v as f64,
                _ => 0.0,
            };
            let now = self.forin_wit_now(level);
            if (w(0), w(1), w(2)) == now {
                return Ok(true);
            }
            let all = self.own_string_names(bag, false)?;
            return Ok(all.iter().any(|x| x == name));
        }
        let Value::Object(o) = level else { return Ok(false) };
        let o = *o;
        let stored = self.forin_wit(cursor, home);
        let now = self.forin_wit_now(level);
        if stored == now {
            // A dense array element can be deleted without changing the shape
            // (the slot becomes the hole marker), so the index case is checked
            // directly.
            if is_array(&self.heap, o) {
                if let Some(i) = crate::vm::helpers::canonical_array_index(name) {
                    if i >= 0 {
                        let i = i as usize;
                        let h = heap_get(&self.heap, o)?;
                        let present = match h.fields.get(i) {
                            Some(Value::TdzSentinel) => self.heap.indexed_accessor(o, i).is_some(),
                            Some(_) => true,
                            None => false,
                        };
                        return Ok(present);
                    }
                }
            }
            // Collected from this level and nothing about it changed: the name
            // is still its own property.
            return Ok(true);
        }
        let all = self.own_string_names(o, false)?;
        Ok(all.iter().any(|x| x == name))
    }

    /// Resolve one prototype hop of the VISIT walk.
    fn forin_next_proto(&mut self, level: &Value) -> Result<Value, String> {
        match level {
            Value::Object(o) => {
                // A class object's `[[Prototype]]` IS its superclass
                // constructor, and a BUILTIN superclass is a callable value the
                // heap link cannot encode (it points at %Function.prototype%).
                // Delegate to the single source `Object.getPrototypeOf`
                // resolves through, so `class A extends Array {}` continues
                // into `Array` and sees the keys a guest added to it.
                if crate::vm::helpers::shape_name_ref(&self.heap, *o) == Some("Class") {
                    return self.vm_object_get_prototype_of(level.clone());
                }
                Ok(match proto_of(heap_get(&self.heap, *o)?) {
                    Some(p) => Value::Object(p),
                    None => Value::Null,
                })
            }
            // A native function level has no heap link at all: the intrinsic
            // table (or a guest-recorded override) decides, which is again
            // `Object.getPrototypeOf`'s answer.
            Value::BuiltinMethod { .. } => self.vm_object_get_prototype_of(level.clone()),
            _ => Ok(Value::Null),
        }
    }

    /// Drive the for-in cursor. `resume` is the completion of the trap call the
    /// previous step parked (`None` on first entry).
    ///
    /// Returns `Ok(true)` while a trap call is in flight — the caller must not
    /// advance its PC — and `Ok(false)` once the key-list iterator has been
    /// installed in `dst`.
    fn forin_cursor_drive(
        &mut self,
        module: Option<&BytecodeModule>,
        dst: Reg,
        cursor: ObjectRef,
        resume: Option<Value>,
    ) -> Result<bool, String> {
        let mut resume = resume;
        loop {
            // ── apply the completion of a parked call ─────────────────────
            if let Some(v) = resume.take() {
                let phase = self.forin_phase(cursor);
                match phase.as_str() {
                    // `ownKeys` answered: its list is the level's keys.
                    "collect-keys-res" => {
                        let li = self.forin_num(cursor, FL_LI);
                        let level = self.forin_level(cursor, li);
                        let Value::Object(list) = &v else {
                            return Err(
                                "TypeError: 'ownKeys' on proxy: trap returned non-object".into()
                            );
                        };
                        let items = heap_get(&self.heap, *list)?.fields.clone();
                        let names: Vec<String> =
                            items.into_iter().filter_map(|v| Self::forin_key_name(&v)).collect();
                        self.forin_add_level_keys(cursor, &level, names, None, true)?;
                        // node's chain walk does not continue past a Proxy that
                        // it reached FROM an ordinary level: the proxy's own
                        // keys are enumerated, its `[[GetPrototypeOf]]` is not
                        // followed (measured: an ordinary receiver whose
                        // prototype is a Proxy, and a Proxy whose trap answers
                        // another Proxy, both stop there). A Proxy the walk
                        // started from — the receiver — or one reached from
                        // another Proxy keeps walking.
                        let prev_is_proxy = li > 0
                            && self.vm_is_proxy(&self.forin_level(cursor, li - 1));
                        if li == 0 || prev_is_proxy {
                            self.forin_set_phase(cursor, "collect-proto");
                        } else {
                            // The trap still RUNS (node calls it and then
                            // discards the answer), but the level it answers is
                            // not enumerated.
                            self.forin_set_phase(cursor, "collect-stop");
                        }
                    }
                    // `[[GetPrototypeOf]]` answered: continue the chain, or
                    // start VISIT.
                    "collect-proto" => {
                        if matches!(v, Value::Null) {
                            self.forin_set_num(cursor, FL_I, 0);
                            self.forin_set_phase(cursor, "next");
                        } else if self.reflect_object(&v) {
                            let li = self.forin_num(cursor, FL_LI);
                            let hops = li + 1;
                            if hops >= FORIN_MAX_HOPS {
                                self.forin_set_num(cursor, FL_I, 0);
                                self.forin_set_phase(cursor, "next");
                            } else {
                                self.forin_push_slot(cursor, FL_LEVELS, v);
                                self.forin_set_num(cursor, FL_LI, hops);
                                self.forin_set_phase(cursor, "collect-keys");
                            }
                        } else {
                            return Err("TypeError: 'getPrototypeOf' trap returned neither object nor null".into());
                        }
                    }
                    // `[[GetPrototypeOf]]` answered for a level the walk stops
                    // at: validated, then discarded.
                    "collect-stop" => {
                        if !matches!(v, Value::Null) && !self.reflect_object(&v) {
                            return Err(
                                "TypeError: 'getPrototypeOf' trap returned neither object nor null"
                                    .into(),
                            );
                        }
                        self.forin_set_num(cursor, FL_I, 0);
                        self.forin_set_phase(cursor, "next");
                    }
                    // One VISIT probe answered (`undefined` = not own here).
                    "walk-gopd" | "home-gopd" => {
                        if let Some(enumerable) = self.forin_desc_enumerable(v)? {
                            if enumerable {
                                let key = self.forin_slot(cursor, FL_KEY);
                                if Self::forin_key_name(&key).is_some() {
                                    // The level this name was CLAIMED at.
                                    // A `walk-gopd` probe starts at the
                                    // receiver and climbs one hop per
                                    // `walk-proto`, so the hop count IS the
                                    // level index; a `home-gopd` probe asks
                                    // the plan's home level directly.
                                    let home = if phase == "walk-gopd" {
                                        self.forin_num(cursor, FL_HOPS)
                                    } else {
                                        let i = self.forin_num(cursor, FL_I);
                                        let homes = self.forin_slot(cursor, FL_HOME);
                                        match self.forin_at(&homes, i) {
                                            Value::Number(n) if n >= 0.0 => n as usize,
                                            Value::Int(n) if n >= 0 => n as usize,
                                            _ => 0,
                                        }
                                    };
                                    self.forin_yield(cursor, &key, home);
                                }
                            }
                            self.forin_next_key(cursor);
                        } else if phase == "walk-gopd" {
                            // Not own at this level: probe the next one.
                            self.forin_set_phase(cursor, "walk-proto");
                        } else {
                            self.forin_next_key(cursor);
                        }
                    }
                    // The VISIT walk's `[[GetPrototypeOf]]` answered.
                    "walk-proto" => {
                        if matches!(v, Value::Null) {
                            self.forin_next_key(cursor);
                        } else {
                            let hops = self.forin_num(cursor, FL_HOPS) + 1;
                            if hops > FORIN_MAX_HOPS {
                                self.forin_next_key(cursor);
                            } else {
                                self.forin_set_num(cursor, FL_HOPS, hops);
                                self.forin_set(cursor, FL_WLEVEL, v);
                                self.forin_set_phase(cursor, "walk-gopd");
                            }
                        }
                    }
                    other => {
                        return Err(format!(
                            "InternalError: for-in cursor resumed in phase '{other}'"
                        ))
                    }
                }
                continue;
            }

            // ── advance the state machine ────────────────────────────────
            let phase = self.forin_phase(cursor);
            match phase.as_str() {
                "collect-keys" => {
                    let li = self.forin_num(cursor, FL_LI);
                    let level = self.forin_level(cursor, li);
                    if self.forin_proxy_level(&level, "ownKeys")? {
                        self.forin_set_phase(cursor, "collect-keys-res");
                        match self.forin_reflect(
                            module,
                            dst,
                            cursor,
                            "Reflect.ownKeys",
                            vec![level],
                        )? {
                            ForinCall::Value(v) => resume = Some(v),
                            ForinCall::Parked | ForinCall::Thrown => return Ok(true),
                        }
                    } else {
                        let (all, en) = self.forin_ordinary_keys(&level)?;
                        self.forin_add_level_keys(cursor, &level, all, en, false)?;
                        self.forin_set_phase(cursor, "collect-proto");
                    }
                }
                "collect-stop" | "collect-proto" => {
                    let li = self.forin_num(cursor, FL_LI);
                    let level = self.forin_level(cursor, li);
                    if self.forin_proxy_level(&level, "getPrototypeOf")? {
                        match self.forin_reflect(
                            module,
                            dst,
                            cursor,
                            "Reflect.getPrototypeOf",
                            vec![level],
                        )? {
                            ForinCall::Value(v) => resume = Some(v),
                            ForinCall::Parked | ForinCall::Thrown => return Ok(true),
                        }
                    } else {
                        resume = Some(self.forin_next_proto(&level)?);
                    }
                }
                "next" => {
                    let i = self.forin_num(cursor, FL_I);
                    let plan = self.forin_slot(cursor, FL_PLAN);
                    if i >= self.forin_len(&plan) {
                        self.forin_set_phase(cursor, "done");
                        continue;
                    }
                    let key = self.forin_at(&plan, i);
                    let Some(name) = Self::forin_key_name(&key) else {
                        // A symbol was never added to the plan.
                        self.forin_next_key(cursor);
                        continue;
                    };
                    let enum0s = self.forin_slot(cursor, FL_ENUM0);
                    let enum0 = matches!(self.forin_at(&enum0s, i), Value::Bool(true));
                    if !enum0 {
                        // Own but non-enumerable where it was claimed: it only
                        // shadows the deeper copies of the name, and node never
                        // asks anything about it.
                        self.forin_next_key(cursor);
                        continue;
                    }
                    self.forin_set(cursor, FL_KEY, key.clone());
                    if matches!(self.forin_slot(cursor, FL_WALK), Value::Bool(true)) {
                        // Proxy receiver: probe from the receiver outwards.
                        let l0 = self.forin_level(cursor, 0);
                        self.forin_set_num(cursor, FL_HOPS, 0);
                        self.forin_set(cursor, FL_WLEVEL, l0);
                        self.forin_set_phase(cursor, "walk-gopd");
                        continue;
                    }
                    let homes = self.forin_slot(cursor, FL_HOME);
                    let home = match self.forin_at(&homes, i) {
                        Value::Number(n) if n >= 0.0 => n as usize,
                        Value::Int(n) if n >= 0 => n as usize,
                        _ => 0,
                    };
                    let level = self.forin_level(cursor, home);
                    if self.forin_proxy_level(&level, "getOwnPropertyDescriptor")? {
                        self.forin_set_phase(cursor, "home-gopd");
                        match self.forin_reflect(
                            module,
                            dst,
                            cursor,
                            "Reflect.getOwnPropertyDescriptor",
                            vec![level, key.clone()],
                        )? {
                            ForinCall::Value(v) => resume = Some(v),
                            ForinCall::Parked | ForinCall::Thrown => return Ok(true),
                        }
                    } else {
                        if self.forin_ordinary_present(cursor, home, &level, &name)? {
                            self.forin_yield(cursor, &key, home);
                        }
                        self.forin_next_key(cursor);
                    }
                }
                "walk-gopd" => {
                    let level = self.forin_slot(cursor, FL_WLEVEL);
                    let key = self.forin_slot(cursor, FL_KEY);
                    // `Reflect.getOwnPropertyDescriptor` answers for a Proxy
                    // through its trap and for an ordinary level through the
                    // ordinary [[GetOwnProperty]], so one call covers both.
                    let _ = self.forin_proxy_level(&level, "getOwnPropertyDescriptor")?;
                    match self.forin_reflect(
                        module,
                        dst,
                        cursor,
                        "Reflect.getOwnPropertyDescriptor",
                        vec![level, key],
                    )? {
                        ForinCall::Value(v) => resume = Some(v),
                        ForinCall::Parked | ForinCall::Thrown => return Ok(true),
                    }
                }
                "walk-proto" => {
                    let level = self.forin_slot(cursor, FL_WLEVEL);
                    if self.forin_proxy_level(&level, "getPrototypeOf")? {
                        match self.forin_reflect(
                            module,
                            dst,
                            cursor,
                            "Reflect.getPrototypeOf",
                            vec![level],
                        )? {
                            ForinCall::Value(v) => resume = Some(v),
                            ForinCall::Parked | ForinCall::Thrown => return Ok(true),
                        }
                    } else {
                        resume = Some(self.forin_next_proto(&level)?);
                    }
                }
                "done" => {
                    return match module {
                        Some(m) => self.forin_install(m, dst, cursor),
                        // The synchronous probe: the walk is complete and the
                        // key list is the cursor's array face.
                        None => Ok(false),
                    };
                }
                other => {
                    return Err(format!(
                        "InternalError: for-in cursor in unknown phase '{other}'"
                    ))
                }
            }
        }
    }

    /// COLLECT for a chain with no Proxy: the plan, in `[[OwnPropertyKeys]]`
    /// order per level, receiver outwards. No level can answer with guest code
    /// (`forin_chain_has_proxy` already proved it), so this is a pure walk.
    fn forin_collect_sync(&mut self, cursor: ObjectRef) -> Result<(), String> {
        loop {
            let li = self.forin_num(cursor, FL_LI);
            if li >= FORIN_MAX_HOPS {
                break;
            }
            let level = self.forin_level(cursor, li);
            let (all, en) = self.forin_ordinary_keys(&level)?;
            self.forin_add_level_keys(cursor, &level, all, en, false)?;
            let next = self.forin_next_proto(&level)?;
            if matches!(next, Value::Null) {
                break;
            }
            self.forin_push_slot(cursor, FL_LEVELS, next);
            self.forin_set_num(cursor, FL_LI, li + 1);
        }
        self.forin_set_num(cursor, FL_I, 0);
        Ok(())
    }

    /// Move `length`/`name`/`prototype` to the front of the plan, the spec
    /// order a class object's own fields have (node:
    /// `getOwnPropertyNames(C)` starts with `length`, `name`, `prototype`).
    /// The plan, its home levels and its visit flags are rebuilt together.
    fn forin_plan_class_order(&mut self, cursor: ObjectRef) {
        let receiver = self.forin_level(cursor, 0);
        let classy = match &receiver {
            Value::Object(o) => obj_flags(&self.heap, *o)
                .map(|f| f & crate::vm::helpers::FLAG_CLASS != 0)
                .unwrap_or(false),
            _ => false,
        };
        if !classy {
            return;
        }
        let plan_v = self.forin_slot(cursor, FL_PLAN);
        let home_v = self.forin_slot(cursor, FL_HOME);
        let enum_v = self.forin_slot(cursor, FL_ENUM0);
        let n = self.forin_len(&plan_v);
        let mut entries: Vec<(String, Value, Value)> = Vec::with_capacity(n);
        for i in 0..n {
            let Some(name) = Self::forin_key_name(&self.forin_at(&plan_v, i)) else { continue };
            entries.push((
                name,
                self.forin_at(&home_v, i),
                self.forin_at(&enum_v, i),
            ));
        }
        let mut ordered: Vec<(String, Value, Value)> = Vec::with_capacity(entries.len());
        for key in ["length", "name", "prototype"] {
            if let Some(pos) = entries.iter().position(|e| e.0 == key) {
                ordered.push(entries.remove(pos));
            }
        }
        ordered.append(&mut entries);
        let mut plan = Vec::with_capacity(ordered.len());
        let mut home = Vec::with_capacity(ordered.len());
        let mut enum0 = Vec::with_capacity(ordered.len());
        for (name, h, e) in ordered {
            plan.push(crate::vm::helpers::key_storage_value(&name));
            home.push(h);
            enum0.push(e);
        }
        let plan_out = self.make_array_value(plan);
        let home_out = self.make_array_value(home);
        let enum_out = self.make_array_value(enum0);
        self.forin_set(cursor, FL_PLAN, plan_out);
        self.forin_set(cursor, FL_HOME, home_out);
        self.forin_set(cursor, FL_ENUM0, enum_out);
    }

    /// One VISIT step over an ordinary chain: the next key the loop should see,
    /// or `None` when the plan is exhausted.
    ///
    /// Synchronous by construction (an ordinary chain has no trap to run), so
    /// the existence re-check happens exactly when the loop asks for the key —
    /// which is what makes a delete by the loop body visible.
    fn forin_next_yield(&mut self, cursor: ObjectRef) -> Result<Option<Value>, String> {
        // A chain containing a Proxy decided its list while the driver ran its
        // traps; `forin_walk_next` replays that list and re-tests per key what
        // node's own re-check can observe without guest code.
        if matches!(self.forin_slot(cursor, FL_WALK), Value::Bool(true)) {
            return self.forin_walk_next(cursor);
        }
        if cursor.0 >= self.heap.object_count() {
            return Ok(None);
        }
        // Pull the whole VISIT state in ONE borrow of the cursor. Sixteen
        // `forin_slot` reads per key would each re-resolve the cursor object
        // (bounds check, field vector, length) to answer one field.
        let (mut i, plan, enum0s, homes, levels, wits) = {
            let h = self.heap.get(cursor);
            let base = h.fields.len().saturating_sub(FORIN_FIELDS);
            let slot = |k: usize| h.fields.get(base + k).cloned().unwrap_or(Value::Undefined);
            let num = |k: usize| match h.fields.get(base + k) {
                Some(Value::Number(n)) if *n >= 0.0 => *n as usize,
                Some(Value::Int(n)) if *n >= 0 => *n as usize,
                _ => 0,
            };
            (num(FL_I), slot(FL_PLAN), slot(FL_ENUM0), slot(FL_HOME), slot(FL_LEVELS), slot(FL_WITS))
        };
        let n = self.forin_len(&plan);
        while i < n {
            let key = self.forin_at(&plan, i);
            // A symbol or ill-formed UTF-16 name is never in the plan.
            if !matches!(&key, Value::String(_) | Value::Utf16String(_)) {
                i += 1;
                continue;
            }
            // Own but non-enumerable where it was claimed: it only shadows the
            // deeper copies of the name, and node never asks anything about it.
            if !matches!(self.forin_at(&enum0s, i), Value::Bool(true)) {
                i += 1;
                continue;
            }
            let home = match self.forin_at(&homes, i) {
                Value::Number(v) if v >= 0.0 => v as usize,
                Value::Int(v) if v >= 0 => v as usize,
                _ => 0,
            };
            let level = self.forin_at(&levels, home);
            match self.forin_present_fast(&wits, home, &level, &key)? {
                ForinPresent::Yes => {
                    self.forin_set_num(cursor, FL_I, i + 1);
                    return Ok(Some(key));
                }
                ForinPresent::Slow => {
                    let Some(name) = Self::forin_key_name(&key) else {
                        i += 1;
                        continue;
                    };
                    if self.forin_ordinary_present(cursor, home, &level, &name)? {
                        self.forin_set_num(cursor, FL_I, i + 1);
                        return Ok(Some(key));
                    }
                }
                ForinPresent::No => {}
            }
            i += 1;
        }
        self.forin_set_num(cursor, FL_I, n);
        Ok(None)
    }

    /// The per-key existence probe's FAST half: no allocation, no `&mut self`,
    /// and the same answer `forin_ordinary_present` gives whenever the level's
    /// witness has not moved since collection.
    ///
    /// Enumerability is NOT re-read (settled at collection time, which is what
    /// node observes). Existence IS live: a key deleted by the loop body before
    /// its turn is skipped, and a dense array slot that became the hole marker
    /// stops being an own key.
    fn forin_present_fast(
        &self,
        wits: &Value,
        home: usize,
        level: &Value,
        key: &Value,
    ) -> Result<ForinPresent, String> {
        let Value::Object(o) = level else {
            // A native function level's witness is its expando bag's; the bag
            // is not an array, so an unchanged witness means the name is still
            // owned.
            if matches!(level, Value::BuiltinMethod { .. }) {
                let base = home * 3;
                let w = |k: usize| match self.forin_at(wits, base + k) {
                    Value::Number(v) => v,
                    Value::Int(v) => v as f64,
                    _ => 0.0,
                };
                if (w(0), w(1), w(2)) != self.forin_wit_now(level) {
                    return Ok(ForinPresent::Slow);
                }
                return Ok(ForinPresent::Yes);
            }
            return Ok(ForinPresent::No);
        };
        let o = *o;
        if o.0 >= self.heap.object_count() {
            return Ok(ForinPresent::Slow);
        }
        let base = home * 3;
        let w = |k: usize| match self.forin_at(wits, base + k) {
            Value::Number(v) => v,
            Value::Int(v) => v as f64,
            _ => 0.0,
        };
        if (w(0), w(1), w(2)) != self.forin_wit_now(level) {
            return Ok(ForinPresent::Slow);
        }
        // A dense array element can be deleted without changing the shape (the
        // slot becomes the hole marker), so the index case is checked directly.
        if is_array(&self.heap, o) {
            if let Value::String(s) = key {
                if let Some(idx) = crate::vm::helpers::canonical_array_index(s.as_str()) {
                    if idx >= 0 {
                        let idx = idx as usize;
                        let h = self.heap.get(o);
                        let present = match h.fields.get(idx) {
                            Some(Value::TdzSentinel) => self.heap.indexed_accessor(o, idx).is_some(),
                            Some(_) => true,
                            None => false,
                        };
                        return Ok(if present { ForinPresent::Yes } else { ForinPresent::No });
                    }
                }
            }
        }
        Ok(ForinPresent::Yes)
    }

    /// One key from a Proxy chain's decided list: the next name the walk
    /// yielded in `GetIterator`, unless a Proxy on that name's probe path has
    /// been revoked since.
    ///
    /// node answers the revoked case with a TypeError *before* the key is
    /// yielded, and only when its per-key re-check actually reaches the
    /// revoked Proxy — so the test is bounded by the claiming level, and a
    /// loop whose own level still owns the name keeps iterating even after a
    /// deeper Proxy is revoked (measured against node v22.24.0).
    fn forin_walk_next(&mut self, cursor: ObjectRef) -> Result<Option<Value>, String> {
        loop {
            let i = self.forin_num(cursor, FL_I);
            let out = self.forin_slot(cursor, FL_PLAN);
            if i >= self.forin_len(&out) {
                return Ok(None);
            }
            self.forin_set_num(cursor, FL_I, i + 1);
            let key = self.forin_at(&out, i);
            if Self::forin_key_name(&key).is_none() {
                continue;
            }
            let homes = self.forin_slot(cursor, FL_OUTHOME);
            let home = match self.forin_at(&homes, i) {
                Value::Number(n) if n >= 0.0 => n as usize,
                Value::Int(n) if n >= 0 => n as usize,
                _ => 0,
            };
            if self.forin_walk_revoked(cursor, home) {
                return Err(
                    "TypeError: Cannot perform 'getOwnPropertyDescriptor' on a proxy that has been revoked"
                        .into(),
                );
            }
            return Ok(Some(key));
        }
    }

    /// Has a Proxy the per-key probe would visit (levels `0..=home`) been
    /// revoked?
    ///
    /// A revoked Proxy's handler slot is no longer an object, so this is a
    /// header test plus a slot read: no guest code, no allocation. `home` is
    /// the level that claimed the key, which is where node's walk stops, so a
    /// revoked Proxy deeper in the chain is correctly NOT observed.
    fn forin_walk_revoked(&self, cursor: ObjectRef, home: usize) -> bool {
        let levels_v = self.forin_slot(cursor, FL_LEVELS);
        let levels = match &levels_v {
            Value::Object(a) if a.0 < self.heap.object_count() => self.heap.get(*a).fields.len(),
            _ => 0,
        };
        if levels == 0 {
            return false;
        }
        for li in 0..=home.min(levels - 1) {
            let level = self.forin_level(cursor, li);
            let Value::Object(o) = &level else { continue };
            if o.0 >= self.heap.object_count() || !self.vm_is_proxy(&level) {
                continue;
            }
            let handler = self
                .heap
                .get(*o)
                .fields
                .get(1)
                .cloned()
                .unwrap_or(Value::Undefined);
            if !self.reflect_object(&handler) {
                return true;
            }
        }
        false
    }

    /// Install the loop-private iterator that yields the plan one key per
    /// `next()`, re-checking that key's existence at that moment.
    ///
    /// It is an `ArrayIterator`-shaped record (so `next` resolves to the
    /// pristine `%ArrayIteratorPrototype%.next`, exactly as the array form did,
    /// and `IteratorClose` behaves identically) with one extra private slot
    /// that marks it as a for-in plan iterator; `vm_array_iterator_next`
    /// dispatches on that slot.
    fn forin_install_lazy(&mut self, dst: Reg, cursor: ObjectRef) -> Result<bool, String> {
        let shape = self.heap.create_shape(
            "ArrayIterator".into(),
            vec![
                "«target»".into(),
                "«pos»".into(),
                "«kind»".into(),
                "«fast»".into(),
                "«result»".into(),
                "«forin-done»".into(),
            ],
            vec![crate::vm::helpers::dynamic_field_type(); 6],
            0,
            crate::vm::helpers::object_elem_kind(),
        );
        let result = self.make_iter_result(Value::Undefined, true)?;
        let obj = self.heap.allocate(shape, 6);
        let proto = self.builtin_proto_for("ArrayIterator");
        {
            let h = heap_get_mut(&mut self.heap, obj)?;
            set_proto_link(h, Some(proto));
            h.fields[0] = Value::Object(cursor);
            h.fields[1] = Value::Number(0.0);
            h.fields[2] = Value::String(FORIN_ITER_KIND.into());
            h.fields[3] = Value::Bool(true);
            h.fields[4] = result;
            h.fields[5] = Value::Bool(false);
        }
        self.vm_store_iterator(dst, Value::Object(obj))?;
        Ok(false)
    }

    /// `next()` on a for-in plan iterator: one plan step, one result object.
    fn forin_iter_next(&mut self, o: ObjectRef) -> Result<Value, String> {
        let (cursor, cached, done) = {
            let h = self.heap.get(o);
            let cursor = match h.fields.first() {
                Some(Value::Object(c)) => *c,
                _ => return Err("ArrayIterator.next: for-in iterator has no plan".into()),
            };
            let cached = match h.fields.get(ARRAY_ITER_RESULT) {
                Some(Value::Object(r)) => Some(*r),
                _ => None,
            };
            let done = matches!(h.fields.get(5), Some(Value::Bool(true)));
            (cursor, cached, done)
        };
        if done {
            // A completed iterator stays completed: no plan step can revive it.
            return self.finish_array_iter_result(o, cached, Value::Undefined, true, true);
        }
        match self.forin_next_yield(cursor)? {
            Some(key) => self.finish_array_iter_result(o, cached, key, false, true),
            None => {
                let h = heap_get_mut(&mut self.heap, o)?;
                if let Some(slot) = h.fields.get_mut(5) {
                    *slot = Value::Bool(true);
                }
                self.finish_array_iter_result(o, cached, Value::Undefined, true, true)
            }
        }
    }

    /// Hand the loop its key-list iterator: the yielded names, in order, as a
    /// fresh array through the ordinary `GetIterator` path — so the loop body,
    /// the `next` resolution, the `IteratorClose` protocol and the per-step
    /// cost are byte-identical to a plain for-in over an array.
    fn forin_install(
        &mut self,
        module: &BytecodeModule,
        dst: Reg,
        cursor: ObjectRef,
    ) -> Result<bool, String> {
        // A Proxy chain's traps ran in the driver, so its key list is FINAL —
        // but only in the sense that no further trap is asked for it. node
        // still re-walks the receiver outwards per key, and the one thing that
        // walk observes without running a trap is a REVOKED Proxy (every
        // internal method on it throws). Handing the loop a frozen array made
        // that unobservable, so the plan iterator (`forin_walk_next`) is
        // installed instead; every other answer is unchanged.
        if matches!(self.forin_slot(cursor, FL_WALK), Value::Bool(true)) {
            let out = self.forin_slot(cursor, FL_OUT);
            self.forin_set(cursor, FL_PLAN, out);
            self.forin_set_num(cursor, FL_I, 0);
            return self.forin_install_lazy(dst, cursor);
        }
        let out = self.forin_slot(cursor, FL_OUT);
        // A class object's own fields are listed in spec order (node:
        // getOwnPropertyNames(C) starts with length/name/prototype), which the
        // per-level key order does not know about. Applied to the finished list
        // for an object receiver, exactly as before.
        let receiver = self.forin_level(cursor, 0);
        if let Value::Object(o) = &receiver {
            let classy = obj_flags(&self.heap, *o)
                .map(|f| f & crate::vm::helpers::FLAG_CLASS != 0)
                .unwrap_or(false);
            if classy {
                let mut names: Vec<String> = Vec::new();
                for i in 0..self.forin_len(&out) {
                    let item = self.forin_at(&out, i);
                    if let Some(name) = Self::forin_key_name(&item) {
                        names.push(name);
                    }
                }
                crate::vm::ops_objects::order_class_names(classy, &mut names);
                let rebuilt = self.make_array_value(
                    names.into_iter()
                        .map(|s| crate::vm::helpers::key_storage_value(&s))
                        .collect(),
                );
                return self.vm_get_iterator(module, dst, rebuilt);
            }
        }
        self.vm_get_iterator(module, dst, out)
    }

    /// Live ArrayIterator, holding its target, index and iteration KIND.
    /// 'values' remains the fast-path default; keys must NOT read an
    /// indexed property, and entries must allocate [index, value] pairs.
    pub(crate) fn make_array_iterator(&mut self, target: Value) -> Value {
        self.make_array_iterator_kind(target,"values")
    }

    pub(crate) fn make_array_iterator_kind(&mut self,target:Value,kind:&str)->Value{
        debug_assert!(matches!(kind,"values"|"keys"|"entries"));
        let shape = self.heap.create_shape(
            "ArrayIterator".into(),
            vec!["«target»".into(), "«pos»".into(),"«kind»".into()],
            vec![crate::vm::helpers::dynamic_field_type();3],
            0,crate::vm::helpers::object_elem_kind(),
        );
        let obj = self.heap.allocate(shape, 3);
        let proto=self.builtin_proto_for("ArrayIterator");
        {
            let h = heap_get_mut(&mut self.heap, obj).expect("fresh object in range");
            set_proto_link(h,Some(proto));
            h.fields[0] = target;
            h.fields[1] = Value::Number(0.0);
            h.fields[2] = Value::String(kind.into());
        }
        Value::Object(obj)
    }

    /// The INTERNAL array iterator `vm_get_iterator` hands to a plain packed
    /// array loop. Same shape name and prototype as the public
    /// `%Array.prototype%[@@iterator]` result — so `next`, `return`, the
    /// `%ArrayIteratorPrototype%` brand and `IteratorClose` all resolve
    /// identically — with two private slots the public shape does not have:
    ///
    ///  * `«fast»` marks it as loop-private, which licenses the Tier-0 lanes
    ///    in `vm_array_iterator_next` (dense element read, recycled result
    ///    object). A guest-held iterator is never marked, so `it.next()` twice
    ///    still returns two distinct result objects, as the spec requires.
    ///  * `«result»` holds that one recyclable result object, created HERE so
    ///    the first step already takes the cached lane.
    pub(crate) fn make_fast_array_iterator(&mut self, target: Value) -> Result<Value, String> {
        debug_assert!(matches!(target, Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. }));
        let shape = self.heap.create_shape(
            "ArrayIterator".into(),
            vec![
                "«target»".into(),
                "«pos»".into(),
                "«kind»".into(),
                "«fast»".into(),
                "«result»".into(),
            ],
            vec![crate::vm::helpers::dynamic_field_type(); 5],
            0,
            crate::vm::helpers::object_elem_kind(),
        );
        // Created once per loop, not once per step: `finish_iter_step_result`
        // then never has to test for a not-yet-created slot.
        let result = self.make_iter_result(Value::Undefined, true)?;
        let obj = self.heap.allocate(shape, 5);
        let proto = self.builtin_proto_for("ArrayIterator");
        {
            let h = heap_get_mut(&mut self.heap, obj).expect("fresh object in range");
            set_proto_link(h, Some(proto));
            h.fields[0] = target;
            h.fields[1] = Value::Number(0.0);
            h.fields[2] = Value::String("values".into());
            h.fields[3] = Value::Bool(true);
            h.fields[4] = result;
        }
        Ok(Value::Object(obj))
    }

    /// One array-iterator step's result object.
    ///
    /// `internal` distinguishes the loop-private iterator (whose result object
    /// is unreachable from guest code, so one object is recycled) from a
    /// guest-held one (spec: a fresh object per `next()`). `cached` is that
    /// recyclable object as the caller already read it out of the «result»
    /// slot in its single record borrow; `None` re-reads the slot, which is
    /// what every lane that may have run guest code passes.
    pub(crate) fn finish_array_iter_result(
        &mut self,
        iter: ObjectRef,
        cached: Option<ObjectRef>,
        value: Value,
        done: bool,
        internal: bool,
    ) -> Result<Value, String> {
        self.finish_iter_step_result(iter, ARRAY_ITER_RESULT, cached, value, done, internal)
    }

    /// One string-iterator step's result object (same contract as the array
    /// lane, on the StringIterator's own reusable-result slot).
    pub(crate) fn finish_string_iter_result(
        &mut self,
        iter: ObjectRef,
        cached: Option<ObjectRef>,
        value: Value,
        done: bool,
        internal: bool,
    ) -> Result<Value, String> {
        self.finish_iter_step_result(iter, STRING_ITER_RESULT, cached, value, done, internal)
    }

    /// A loop-private iterator's one reusable iterator-result object, created
    /// on first use and thereafter rewritten in place.
    ///
    /// Safe because the bytecode reads exactly two data properties of the
    /// result object (`done`, then `value`) and never hands it to guest code:
    /// an iterable whose results, `next`, `return` or `done` getter are
    /// observable takes the generic path from `vm_get_iterator` onwards.
    pub(crate) fn finish_iter_step_result(
        &mut self,
        iter: ObjectRef,
        result_slot: usize,
        cached: Option<ObjectRef>,
        value: Value,
        done: bool,
        internal: bool,
    ) -> Result<Value, String> {
        if !internal {
            return self.make_iter_result(value, done);
        }
        // `cached` is the «result» slot the caller's record borrow already
        // read, so the common step resolves the iterator handle once instead
        // of twice. It is only ever `Some` on a lane that ran no guest code
        // and allocated nothing, so the handle cannot have gone stale; an
        // ObjectRef is a stable semantic index anyway (the collector forwards
        // slots in place) and the object stays live because the loop-private
        // iterator roots it.
        let result = match cached {
            Some(r) => r,
            None => {
                // Inlined bounds check: `heap_get`'s `Result<_, String>` error
                // path would put drop glue and a landing pad on every step.
                if iter.0 >= self.heap.object_count() {
                    return Err("internal: iterator out of range".into());
                }
                let existing = match self.heap.get(iter).fields.get(result_slot) {
                    Some(Value::Object(r)) => Some(*r),
                    _ => None,
                };
                match existing {
                    Some(r) => r,
                    None => {
                        let r = match self.make_iter_result(Value::Undefined, true)? {
                            Value::Object(r) => r,
                            _ => return Err("internal: iterator result is not an object".into()),
                        };
                        {
                            let h = heap_get_mut(&mut self.heap, iter)?;
                            if let Some(slot) = h.fields.get_mut(result_slot) {
                                *slot = Value::Object(r);
                            }
                        }
                        r
                    }
                }
            }
        };
        // Both fields through ONE borrow, and through `get_mut` rather than
        // indexing so a truncated record can never panic — a record that
        // cannot hold `{value, done}` is a hard error, never a stale answer.
        if result.0 >= self.heap.object_count() {
            return Err("internal: iterator result out of range".into());
        }
        {
            let h = self.heap.get_mut(result);
            if h.fields.len() < 2 {
                return Err("internal: iterator result record is truncated".into());
            }
            h.fields[0] = value;
            h.fields[1] = Value::Bool(done);
        }
        Ok(Value::Object(result))
    }

    /// One dense-array step: the target's live length AND the element at
    /// `pos`, both read from a SINGLE borrow of the target.
    ///
    /// `Ok(None)` — the receiver is not an array — sends the whole step to the
    /// generic path (`Get(length)` plus `Get(index)`), exactly as before. The
    /// element half is `None` for a position that is not a plain dense data
    /// slot: a named-property sidecar, a position beyond the dense prefix, or
    /// the internal hole marker. That is byte-identical to `Get(arr, pos)`
    /// deferring to the prototype chain, which is what the generic path then
    /// does — so mutation during iteration, holes, accessors and prototype
    /// reads all behave exactly as before.
    ///
    /// The guards are `get_prop_object`'s array arm MINUS its
    /// `indexed_accessor` probe, which is provably redundant here: the only
    /// writer that installs an indexed accessor
    /// (`apply_dense_array_descriptor`) stores the internal hole marker in
    /// that slot FIRST, and the marker already sends this lane to the generic
    /// path — which performs the probe itself. A getter-bearing index
    /// therefore answers exactly as before, without the per-step sidecar hash
    /// probe on the (overwhelmingly common) accessor-free array.
    pub(crate) fn fast_array_step(&self, t: ObjectRef, pos: usize) -> Result<Option<(usize, Option<Value>)>, String> {
        // Inlined bounds check: `heap_get` builds a formatted String on its
        // error path, which would put drop glue and a landing pad on a lane
        // that never takes it (the target is a live array iterator field).
        if t.0 >= self.heap.object_count() {
            return Ok(None);
        }
        let h = self.heap.get(t);
        // The array brand is a shape flag, so one shape resolution answers it.
        if self.heap.get_shape(h.shape_id).map(|s| s.flags & FLAG_ARRAY != 0) != Some(true) {
            return Ok(None);
        }
        // `array_length` is exactly this: the recorded override when its flag
        // is set, the dense prefix otherwise.
        let length = if h.flags & crate::runtime::object::ARRAY_LENGTH_OVERRIDE != 0 {
            self.heap.array_length(t)
        } else {
            h.fields.len()
        };
        // A named-property sidecar means the object left the plain-array
        // protocol, so the element read stays generic. The length above is
        // still exact for such an array: `get_prop_object` answers
        // `Get(arr, "length")` with this same `array_length`.
        let head = crate::runtime::object::array_head(h);
        let element = if h.flags & crate::runtime::object::ARRAY_NAMED_PROPERTIES != 0 {
            None
        } else {
            match h.fields.get(pos + head) {
                Some(v) if !matches!(v, Value::TdzSentinel) => Some(v.clone()),
                _ => None,
            }
        };
        Ok(Some((length, element)))
    }

    /// String iterator object: shape "StringIterator", fields
    /// [«str» = the string, «pos» = 0, «units» = the cached UTF-16 view].
    pub(crate) fn make_string_iterator(&mut self, s: &str) -> Value {
        self.make_string_iterator_value(Value::String(s.to_owned().into()))
    }

    pub(crate) fn make_string_iterator_value(&mut self, source: Value) -> Value {
        debug_assert!(matches!(source,Value::String(_)|Value::Utf16String(_)));
        let units = string_units_view(&source);
        let shape = self.heap.create_shape(
            "StringIterator".into(),
            vec!["«str»".into(), "«pos»".into(), "«units»".into()],
            vec![
                crate::vm::helpers::dynamic_field_type();
                3
            ],
            0,
            crate::vm::helpers::object_elem_kind(),
        );
        let obj = self.heap.allocate(shape, 3);
        let proto=self.builtin_proto_for("StringIterator");
        {
            let h = heap_get_mut(&mut self.heap, obj).expect("fresh object in range");
            set_proto_link(h,Some(proto));
            h.fields[0] = source;
            h.fields[1] = Value::Number(0.0);
            h.fields[2] = units;
        }
        Value::Object(obj)
    }

    /// The INTERNAL StringIterator `vm_get_iterator` hands to a string loop:
    /// the same shape name and prototype as the public
    /// `%String.prototype%[@@iterator]` result, plus the two private slots the
    /// array lane uses («fast» marker, reusable result object). `next`, the
    /// `%StringIteratorPrototype%` brand and `IteratorClose` resolve
    /// identically.
    pub(crate) fn make_fast_string_iterator(&mut self, source: Value) -> Result<Value, String> {
        debug_assert!(matches!(source,Value::String(_)|Value::Utf16String(_)));
        let units = string_units_view(&source);
        let shape = self.heap.create_shape(
            "StringIterator".into(),
            vec![
                "«str»".into(),
                "«pos»".into(),
                "«units»".into(),
                "«fast»".into(),
                "«result»".into(),
            ],
            vec![
                crate::vm::helpers::dynamic_field_type();
                5
            ],
            0,
            crate::vm::helpers::object_elem_kind(),
        );
        // One recyclable result object per loop (see the array lane).
        let result = self.make_iter_result(Value::Undefined, true)?;
        let obj = self.heap.allocate(shape, 5);
        let proto=self.builtin_proto_for("StringIterator");
        {
            let h = heap_get_mut(&mut self.heap, obj).expect("fresh object in range");
            set_proto_link(h,Some(proto));
            h.fields[0] = source;
            h.fields[1] = Value::Number(0.0);
            h.fields[2] = units;
            h.fields[3] = Value::Bool(true);
            h.fields[4] = result;
        }
        Ok(Value::Object(obj))
    }

    /// IteratorNext rereads the target's live length each time, then only
    /// Get(index) for 'values'/'entries'. The keys-only path never
    /// invokes an indexed getter.
    ///
    /// The 'values'/'entries' lanes on a plain array read the live length and
    /// the dense slot from ONE borrow of the target (see `fast_array_step`)
    /// and recycle the result object on a loop-private iterator; both fall
    /// back to the ordinary `Get`/`make_iter_result` path whenever a guard is
    /// not met, so mutation during iteration, holes, accessors and prototype
    /// reads behave exactly as before.
    pub(crate) fn vm_array_iterator_next(&mut self, o: ObjectRef) -> Result<Value, String> {
        // A for-in plan iterator is a 6-slot `ArrayIterator`-shaped record; no
        // `ArrayIterator` the guest or the for-of lanes can produce has six
        // slots, so the extra slot count is a free discriminator and the
        // ordinary (3- and 5-slot) lanes pay nothing for it.
        if o.0 < self.heap.object_count() && self.heap.get(o).fields.len() == 6 {
            return self.forin_iter_next(o);
        }
        // The CopyDataProperties key cursor is a 7-slot `ArrayIterator`-shaped
        // record (see `REST_CURSOR_FIELDS`); like the for-in plan iterator it is
        // loop-private, so the slot count is a free discriminator and the
        // ordinary 3- and 5-slot lanes pay nothing for it.
        if o.0 < self.heap.object_count() && self.heap.get(o).fields.len() == REST_CURSOR_FIELDS {
            return self.rest_cursor_next(o);
        }
        // ONE borrow reads the whole iterator record: the target, the cursor,
        // the kind, the loop-private marker AND the recyclable result object.
        //
        // The bounds check is inlined instead of going through `heap_get`,
        // whose `Result<_, String>` error path forces drop glue and a landing
        // pad into this hot function for an error it never returns.
        let (target,pos,kind,internal,cached)={
            if o.0 >= self.heap.object_count() {
                return Err("ArrayIterator.next: iterator out of range".into());
            }
            let h=self.heap.get(o);
            let pos=match h.fields.get(1){
                Some(Value::Number(p)) if *p>=0.0=>*p as usize,
                Some(Value::Int(i)) if *i>=0=>*i as usize,
                _=>0,
            };
            // The loop-private marker: a 5-slot record whose «fast» slot is
            // `true`. The slot count is part of the test because a
            // %TypedArray% iterator is a 4-slot record whose «done» slot
            // latches to `true` once exhausted, and it must never be mistaken
            // for the loop-private shape (it also keeps the «kind» read below
            // mandatory for every other record).
            let internal=h.fields.len()==5
                && matches!(h.fields.get(ARRAY_ITER_FAST),Some(Value::Bool(true)));
            // `make_fast_array_iterator` is the ONLY producer of the 5-slot
            // loop-private shape and it hardcodes kind 'values', and no guest
            // code can reach that record — so the «kind» read and its String
            // compare are skipped on the internal lane. A guest-held iterator
            // (3-slot shape, `internal == false`) always takes the read.
            let kind=if internal{
                debug_assert!(matches!(h.fields.get(2),Some(Value::String(k)) if k.as_str()=="values"));
                0
            }else{
                match h.fields.get(2){
                    Some(Value::String(k))=>match k.as_str(){
                        "keys"=>1usize,
                        "entries"=>2usize,
                        _=>0,
                    },
                    _=>0,
                }
            };
            let cached=match h.fields.get(ARRAY_ITER_RESULT){
                Some(Value::Object(r))=>Some(*r),
                _=>None,
            };
            (match h.fields.first(){Some(t)=>t.clone(),None=>Value::Undefined},pos,kind,internal,cached)
        };
        // A completed ArrayIterator permanently clears [[IteratedObject]].
        // It must NOT see elements appended after a prior done:true result.
        if matches!(target,Value::Undefined){
            return self.finish_array_iter_result(o,cached,Value::Undefined,true,internal);
        }
        // The common Array path reads its live length AND the dense element
        // from one borrow of the target; every other receiver keeps the
        // ordinary Get(length) once per next() to honor mid-iteration
        // mutation, and the element Get below.
        //
        // `pure` records that no guest code ran on this step. Only a pure step
        // may reuse the cached result handle: a lane that called back into
        // JavaScript may have triggered a collection, and a Rust-held
        // ObjectRef is not a GC root, so those lanes re-read the slot.
        let (length,element,mut pure)=match &target{
            Value::Object(t)=>match self.fast_array_step(*t,pos)?{
                Some((length,element))=>(length,element,true),
                None=>(self.iterator_length(&target)?,None,false),
            },
            _=>(self.iterator_length(&target)?,None,false),
        };
        let cached=if pure {cached}else{None};
        if pos>=length {
            // Latch IteratorComplete. `heap_get_mut` is exactly a range check
            // plus `get_mut`, so the check is inlined to keep the formatted
            // error String off this lane; `get_mut` (not indexing) so a
            // truncated record can never panic.
            if o.0 >= self.heap.object_count() {
                return Err("ArrayIterator.next: iterator out of range".into());
            }
            if let Some(slot)=self.heap.get_mut(o).fields.get_mut(0){*slot=Value::Undefined;}
            return self.finish_array_iter_result(o,cached,Value::Undefined,true,internal);
        }
        let value=match kind{
            1=>Value::Number(pos as f64),
            2=>{
                // 'entries' allocates the [index, value] pair per step; the
                // value half takes the same dense read as 'values'.
                let element=match element{
                    Some(v)=>v,
                    None=>{
                        pure=false;
                        self.vm_get_prop_proxy_aware(target.clone(),Value::String(pos.to_string().into()))?
                    }
                };
                self.vm_array_from_values(vec![Value::Number(pos as f64),element])?
            }
            _=>match element{
                Some(v)=>v,
                None=>{
                    pure=false;
                    self.vm_get_prop_proxy_aware(target.clone(),Value::String(pos.to_string().into()))?
                }
            },
        };
        if o.0 >= self.heap.object_count() {
            return Err("ArrayIterator.next: iterator out of range".into());
        }
        if let Some(slot)=self.heap.get_mut(o).fields.get_mut(1){*slot=Value::Number((pos+1) as f64);}
        let cached=if pure {cached}else{None};
        // Inline the loop-private recycle: the cached result handle is
        // already resolved, so the common step needs one borrow and no call.
        if internal {
            if let Some(r)=cached {
                if r.0 < self.heap.object_count() {
                    let h=self.heap.get_mut(r);
                    if h.fields.len()>=2 {
                        h.fields[0]=value;
                        h.fields[1]=Value::Bool(false);
                        return Ok(Value::Object(r));
                    }
                }
            }
        }
        self.finish_array_iter_result(o,cached,value,false,internal)
    }

    /// The non-array arm of the ArrayIterator length read: `Get(target,
    /// "length")` coerced to a usable bound, exactly as the generic path
    /// answers it (an array's `length` is `array_length`, every other
    /// receiver's is an ordinary [[Get]]).
    fn iterator_length(&mut self,target:&Value)->Result<usize,String>{
        // Proxy-aware: a Proxy-wrapped array's `length` is a forwarded [[Get]]
        // (the trap-free case is answered synchronously; a `get` trap or a
        // nested Proxy declines rather than reading the Proxy's own slots and
        // answering 0, which made `for (x of new Proxy([1,2,3],{}))` iterate
        // zero times).
        let l=self.vm_get_prop_proxy_aware(target.clone(),Value::String("length".into()))?;
        let n=crate::runtime::coercion::primitive_to_number(&l)
            .ok_or("TypeError: ArrayIterator length requires a continuation")??;
        if n.is_nan() || n<=0.0{Ok(0)}
        else{Ok(n.floor().min(9007199254740991.0) as usize)}
    }

    // ── ArrayIterator over a Proxy: the resumable step ──────────────────────
    //
    // `%ArrayIteratorPrototype%.next` is a SYNCHRONOUS reader
    // (`vm_array_iterator_next`): it answers `LengthOfArrayLike` and the
    // indexed element from one borrow of the record and one `[[Get]]`, so a
    // Proxy `[[IteratedArrayLike]]` can only be answered while its handler
    // provably carries no `get` trap (`vm_get_prop_proxy_aware` →
    // `ops_objects::proxy_sync_get`). Every other Proxy declined with a
    // catchable TypeError, which made `for (x of new Proxy([1,2,3],{get}))`,
    // `[...p]`, `Array.from(p)`, `new Int8Array(p)` and `yield* p` all throw
    // where node iterates (measured: `ops_objects.rs:3181`).
    //
    // A `get` trap is GUEST CODE, so the step has to park on the ordinary
    // verified VM call stack exactly like `@@iterator` reached through a
    // getter does. This stepper is that parking lane:
    //
    //  * `array_iterator_step_lane` is the single dispatch point (called from
    //    `Interpreter::call_function_value`): it takes over ONLY a pristine
    //    `ArrayIterator.next` invoked with no arguments on an `ArrayIterator`
    //    record whose `[[IteratedArrayLike]]` is a Proxy. Every other `next`
    //    call — including every ArrayIterator over a plain array — keeps the
    //    synchronous reader byte-for-byte.
    //  * One step is ES §23.1.5.2.1 in its own order: `LengthOfArrayLike`
    //    (`Get(iterated,"length")` → ToLength), then the cursor advance, then
    //    `Get(iterated, ToString(i))`. Each read is `Reflect.get(iterated,
    //    key)` — the engine's resumable `[[Get]]`, so a `get` trap, a forwarded
    //    accessor, a nested Proxy or a revoked Proxy all behave exactly as they
    //    do for the bytecode's own `GetProp`, and a trap runs ONCE per read
    //    (the trap counts node produces: `@@iterator`, then `length`+`i` per
    //    element, then one final `length` on the exhausting step).
    //  * The parked state rides the existing `pending_collection`
    //    continuation, so `finish_call` resumes it with the trap's value and
    //    the whole step is one `next()` result — no wrong element, no double
    //    yield, no host exit, and a throw anywhere inside the trap surfaces as
    //    a catchable exception at the `next()` call site it came from.

    /// Is `o` an `ArrayIterator` record whose `[[IteratedArrayLike]]` is a
    /// Proxy? The lane's whole admission test, as one borrow.
    fn array_iter_over_proxy(&self, o: ObjectRef) -> bool {
        if o.0 >= self.heap.object_count() {
            return false;
        }
        let h = self.heap.get(o);
        let target = match h.fields.first() {
            Some(Value::Object(t)) => *t,
            _ => return false,
        };
        // Cheapest rejection first: the iterated array-like of every ordinary
        // (non-Proxy) ArrayIterator — the hot `for (x of array)` step — is a
        // real object, so this one flag test keeps the whole lane off it.
        if self.heap.get(target).flags & crate::runtime::object::PROXY_INSTANCE == 0 {
            return false;
        }
        // The synchronous reader stays authoritative for every other record,
        // including a `%TypedArray%` iterator (shape `TAIterator`, its own
        // detached/resize-aware step) and any record the builtin would reject
        // with its own brand TypeError.
        self.heap
            .get_shape(h.shape_id)
            .is_some_and(|s| s.name.as_str() == "ArrayIterator")
    }

    /// Take over `ArrayIterator.prototype.next` when — and only when — the step
    /// can only be answered by running a guest `get` trap.
    ///
    /// `Ok(None)` is the answer for every other call, so the caller continues
    /// with the unchanged builtin dispatch.
    pub(crate) fn array_iterator_step_lane(
        &mut self,
        module: &BytecodeModule,
        function: &Value,
        this_arg: &Value,
        args: &[Value],
    ) -> Result<Option<crate::vm::ops_async::BuiltinOutcome>, String> {
        // `%ArrayIteratorPrototype%.next` takes NO parameters: its arguments
        // are unobservable and ignored, exactly like the synchronous reader
        // (`iterator_next_builtin` never looks at them). A `yield*` delegation
        // therefore calls `next(recv)` with one argument and must step here
        // too, so `args` is deliberately unused.
        let _ = args;
        let method = match function {
            Value::BuiltinMethod { method, .. } => method.as_str(),
            _ => return Ok(None),
        };
        let base = crate::vm::realms::split_realm_builtin(method)
            .map(|(_, b)| b)
            .unwrap_or(method);
        if base != "ArrayIterator.next" {
            return Ok(None);
        }
        // `%ArrayIteratorPrototype%.next` uses its `this` value (the pristineness
        // of the method was checked above), and a Proxy iterator RECORD is not
        // the Proxy this lane is about.
        let Value::Object(o) = this_arg else {
            return Ok(None);
        };
        let o = *o;
        if !self.array_iter_over_proxy(o) {
            return Ok(None);
        }
        // A `next()` with no frame below it (a host/native caller) has no frame
        // to park a continuation on: it keeps the fail-closed reader.
        if self.frames.is_empty() {
            return Ok(None);
        }
        let step = ArrayIterStep {
            iter: this_arg.clone(),
            pos: self.array_iter_cursor(o),
            kind: self.array_iter_kind(o),
            stage: ArrayIterStage::Length,
            length: 0,
        };
        Ok(Some(self.array_iter_step_drive(module, step, None)?))
    }

    /// One `next()` step, resuming with `resumed` when a parked read finished.
    pub(crate) fn array_iter_step_drive(
        &mut self,
        module: &BytecodeModule,
        mut step: ArrayIterStep,
        resumed: Option<Value>,
    ) -> Result<crate::vm::ops_async::BuiltinOutcome, String> {
        use crate::vm::ops_async::BuiltinOutcome;
        let mut input = resumed;
        loop {
            match step.stage {
                ArrayIterStage::Length => {
                    let length_value = match input.take() {
                        Some(v) => v,
                        None => {
                            match self.array_iter_read(
                                module,
                                &step,
                                Value::String("length".into()),
                            )? {
                                ArrayIterRead::Value(v) => v,
                                ArrayIterRead::Park(next, caller) => {
                                    self.park_array_iter_step(next, caller)?;
                                    return Ok(BuiltinOutcome::Pushed);
                                }
                                ArrayIterRead::Raise(reason) => {
                                    return Ok(BuiltinOutcome::Raise(reason))
                                }
                            }
                        }
                    };
                    // `LengthOfArrayLike(iterated)` = ToLength(Get(…,"length")).
                    step.length = array_iter_to_length(&length_value)?;
                    if step.pos >= step.length {
                        // Spec step 7: a completed ArrayIterator permanently
                        // clears [[IteratedArrayLike]], so elements appended
                        // after `done` are never visited.
                        return self.array_iter_complete(step, Value::Undefined, true);
                    }
                    // Spec step 8: the cursor advances BEFORE the element read,
                    // so a trap that re-enters `next()` on this record (or that
                    // throws) observes the advanced index, exactly as node does.
                    self.array_iter_set_cursor(&step)?;
                    if step.kind == 1 {
                        // 'keys' reads no element at all.
                        let index = Value::Number(step.pos as f64);
                        return self.array_iter_complete(step, index, false);
                    }
                    step.stage = ArrayIterStage::Element;
                }
                ArrayIterStage::Element => {
                    let element = match input.take() {
                        Some(v) => v,
                        None => {
                            let key = Value::String(step.pos.to_string().into());
                            match self.array_iter_read(module, &step, key)? {
                                ArrayIterRead::Value(v) => v,
                                ArrayIterRead::Park(next, caller) => {
                                    self.park_array_iter_step(next, caller)?;
                                    return Ok(BuiltinOutcome::Pushed);
                                }
                                ArrayIterRead::Raise(reason) => {
                                    return Ok(BuiltinOutcome::Raise(reason))
                                }
                            }
                        }
                    };
                    if step.kind == 2 {
                        // 'entries': the [index, value] pair per step.
                        let index = Value::Number(step.pos as f64);
                        let pair = self.vm_array_from_values(vec![index, element])?;
                        return self.array_iter_complete(step, pair, false);
                    }
                    return self.array_iter_complete(step, element, false);
                }
            }
        }
    }

    /// `Get(iterated, key)` for one step.
    ///
    /// This is `Reflect.get(iterated, key)` — `[[Get]]` with the iterated object
    /// as receiver — so the read is the SAME resumable internal method the
    /// bytecode's own `GetProp` uses: an ordinary Proxy forwards or runs its
    /// `get` trap once, a nested Proxy chains, an accessor forwards, a revoked
    /// Proxy raises, and every guest call parks on the ordinary VM stack.
    /// The caller's frame index is captured BEFORE the read, because a trap
    /// pushes frames above it and `finish_call` resumes the frame below them.
    fn array_iter_read(
        &mut self,
        module: &BytecodeModule,
        step: &ArrayIterStep,
        key: Value,
    ) -> Result<ArrayIterRead, String> {
        use crate::vm::ops_async::BuiltinOutcome;
        let Some(target) = self.array_iter_target(step) else {
            return Err("internal: ArrayIterator record lost its [[IteratedArrayLike]]".into());
        };
        let caller = self
            .frames
            .len()
            .checked_sub(1)
            .ok_or("missing ArrayIterator caller")?;
        match self.vm_reflect_call(module, "Reflect.get", &[target, key])? {
            BuiltinOutcome::Direct(v) => Ok(ArrayIterRead::Value(v)),
            BuiltinOutcome::Pushed => Ok(ArrayIterRead::Park(step.clone(), caller)),
            BuiltinOutcome::Raise(reason) => Ok(ArrayIterRead::Raise(reason)),
        }
    }

    /// Park `step` on the frame that called `next()`.
    fn park_array_iter_step(&mut self, step: ArrayIterStep, caller: usize) -> Result<(), String> {
        let frame = self
            .frames
            .get_mut(caller)
            .ok_or("missing ArrayIterator caller")?;
        if frame.pending_collection.len() >= 128 {
            return Err("RangeError: internal method nesting limit".into());
        }
        frame
            .pending_collection
            .push(crate::vm::ops_classes::CollectionCallback::ArrayIterStep(step));
        Ok(())
    }

    /// Finish one step: latch the record (only for `done`) and build the
    /// iterator-result object.
    ///
    /// A Proxy-target record is never loop-private (`make_fast_array_iterator`
    /// admits plain arrays only) and every step here ran guest code, so the
    /// result object is always a fresh one — spec: each `next()` answers a
    /// distinct object.
    fn array_iter_complete(
        &mut self,
        step: ArrayIterStep,
        value: Value,
        done: bool,
    ) -> Result<crate::vm::ops_async::BuiltinOutcome, String> {
        let Value::Object(o) = step.iter else {
            return Err("internal: ArrayIterator record is not an object".into());
        };
        if done {
            if o.0 >= self.heap.object_count() {
                return Err("ArrayIterator.next: iterator out of range".into());
            }
            if let Some(slot) = self.heap.get_mut(o).fields.get_mut(0) {
                *slot = Value::Undefined;
            }
        }
        let result = self.finish_array_iter_result(o, None, value, done, false)?;
        Ok(crate::vm::ops_async::BuiltinOutcome::Direct(result))
    }

    /// `[[IteratedArrayLike]]` of the record `step` names.
    fn array_iter_target(&self, step: &ArrayIterStep) -> Option<Value> {
        let Value::Object(o) = &step.iter else {
            return None;
        };
        if o.0 >= self.heap.object_count() {
            return None;
        }
        self.heap.get(*o).fields.first().cloned()
    }
    /// `[[ArrayLikeNextIndex]]` of an ArrayIterator record (same parse as the
    /// synchronous reader).
    fn array_iter_cursor(&self, o: ObjectRef) -> usize {
        if o.0 >= self.heap.object_count() {
            return 0;
        }
        match self.heap.get(o).fields.get(1) {
            Some(Value::Number(p)) if *p >= 0.0 => *p as usize,
            Some(Value::Int(i)) if *i >= 0 => *i as usize,
            _ => 0,
        }
    }

    /// Parsed «kind» of an ArrayIterator record: 0 = values, 1 = keys,
    /// 2 = entries.
    fn array_iter_kind(&self, o: ObjectRef) -> u8 {
        if o.0 >= self.heap.object_count() {
            return 0;
        }
        match self.heap.get(o).fields.get(2) {
            Some(Value::String(k)) => match k.as_str() {
                "keys" => 1,
                "entries" => 2,
                _ => 0,
            },
            _ => 0,
        }
    }

    /// Write `[[ArrayLikeNextIndex]] = pos + 1` (spec step 8).
    fn array_iter_set_cursor(&mut self, step: &ArrayIterStep) -> Result<(), String> {
        let Value::Object(o) = &step.iter else {
            return Err("internal: ArrayIterator record is not an object".into());
        };
        let o = *o;
        if o.0 >= self.heap.object_count() {
            return Err("ArrayIterator.next: iterator out of range".into());
        }
        if let Some(slot) = self.heap.get_mut(o).fields.get_mut(1) {
            *slot = Value::Number((step.pos + 1) as f64);
        }
        Ok(())
    }

    /// `StringIterator.next` — one step over the string's chars.
    ///
    /// The source, its cached unit view, the cursor, the loop-private marker
    /// and the recyclable result object are all resolved inside ONE mutable
    /// borrow, which also advances the cursor in place, so a step never
    /// clones the string and never re-resolves the iterator handle: an ASCII
    /// source indexes its own bytes (one byte IS one code unit) and every
    /// other kind uses the view built once by `make_string_iterator_value`.
    /// The lane runs no guest code and allocates nothing in the JS heap, so
    /// the cached result handle is always safe to reuse.
    pub(crate) fn vm_string_iterator_next(&mut self, o: ObjectRef) -> Result<Value, String> {
        // ECMAScript strings use UTF-16 code units, including unpaired
        // surrogate values. Advance by a full pair if present.
        let (value,done,internal,cached)={
            // Inlined bounds check (see the array lane): `heap_get`'s error
            // path is a formatted String this lane never produces.
            if o.0 >= self.heap.object_count() {
                return Err("StringIterator.next: iterator out of range".into());
            }
            let h=self.heap.get_mut(o);
            let pos=match h.fields.get(1){
                Some(Value::Number(p))=>*p as usize,
                Some(Value::Int(i)) if *i>=0=>*i as usize,
                _=>0,
            };
            // Loop-private marker (see the array lane): 5-slot record with
            // «fast» == true. A guest StringIterator is a 3-slot record.
            let internal=h.fields.len()==5
                && matches!(h.fields.get(STRING_ITER_FAST),Some(Value::Bool(true)));
            let cached=match h.fields.get(STRING_ITER_RESULT){
                Some(Value::Object(r))=>Some(*r),
                _=>None,
            };
            // One read of the «units» slot answers both the ASCII test and
            // the non-ASCII arm.
            let units_slot=h.fields.get(STRING_ITER_UNITS);
            let ascii=matches!(units_slot,Some(Value::Bool(false)));
            let (value,done,advance)=match h.fields.first(){
                Some(Value::String(s)) if ascii=>match s.as_bytes().get(pos){
                    Some(&b)=>(ascii_unit_value(b),false,1usize),
                    None=>(Value::Undefined,true,0),
                },
                Some(Value::String(s))=>match units_slot{
                    Some(Value::Utf16String(u))=>string_iter_step(u.as_slice(),pos),
                    _=>{
                        let units:Vec<u16>=s.encode_utf16().collect();
                        string_iter_step(&units,pos)
                    }
                },
                Some(Value::Utf16String(u))=>string_iter_step(u,pos),
                _=>return Err("TypeError: StringIterator malformed string data".into()),
            };
            // The cursor advance rides the same borrow that read it.
            if advance>0{
                if let Some(slot)=h.fields.get_mut(1){*slot=Value::Number((pos+advance) as f64);}
            }
            (value,done,internal,cached)
        };
        // Inline the loop-private recycle (one borrow, no call) exactly as the
        // array lane does; `finish_string_iter_result` keeps the guest-held
        // (fresh result object per `next()`) semantics.
        if internal {
            if let Some(r)=cached {
                if r.0 < self.heap.object_count() {
                    let h=self.heap.get_mut(r);
                    if h.fields.len()>=2 {
                        h.fields[0]=value;
                        h.fields[1]=Value::Bool(done);
                        return Ok(Value::Object(r));
                    }
                }
            }
        }
        self.finish_string_iter_result(o,cached,value,done,internal)
    }

    // ── Map / Set iteration ────────────────────────────────────────────────
    //
    // `for (const x of map)` runs the fixed for-of bytecode: `GetIterator`,
    // one `GetProp "next"`, then a `CallThis next()` plus `done`/`value`
    // reads per step. The generic stepper (`ops_classes::vm_map_iterator_next`)
    // costs, per step, a `field_names` scan for the brand, a `String` clone of
    // the «kind» field, a second full record read, and a freshly allocated
    // iterator-result object. None of that is observable to a loop that never
    // touches the iterator record, so the same discipline the array/string
    // lanes use applies here:
    //
    //  * `vm_get_iterator` hands a plain Map/Set loop an INTERNAL record with
    //    the same shape name, the same brand and the same
    //    `%MapIteratorPrototype%`/`%SetIteratorPrototype%`, plus two private
    //    `«…»` slots (a «fast» marker and one reusable result object). Guest
    //    code cannot reach that record: a guest-held iterator
    //    (`map[Symbol.iterator]()`) is created by the public builtin and keeps
    //    the 4-slot shape with a fresh result object per `next()`.
    //  * the elision is admitted only while `@@iterator` still resolves to the
    //    pristine builtin on a real, non-Proxy Map/Set of the matching kind.
    //    A custom `@@iterator`, a replaced `next`, a Proxy, a subclassed
    //    iterator, a WeakMap/WeakSet or a generator all keep the generic path.
    //  * a recycled result object is never handed to guest code: the bytecode
    //    reads exactly `done` then `value` off it as data properties.
    //  * `«…»`-named slots are invisible to every guest-visible key operation
    //    (`own_string_names` skips them), so the two extra slots change no
    //    observable answer.

    /// Is `f` the pristine `%Map.prototype%[@@iterator]` /
    /// `%Set.prototype%[@@iterator]` builtin, and if so which iterator brand
    /// does it produce?
    ///
    /// Those two well-known methods ARE `Map.prototype.entries` and
    /// `Set.prototype.values`, installed as unbound `BuiltinMethod`s
    /// (receiver `null`). A realm-split (`RE2.…`) builtin, a guest function,
    /// a bound function or a replaced method keeps the observable call.
    pub(crate) fn pristine_collection_iterator_method(&self, f: &Value) -> Option<&'static str> {
        match f {
            Value::BuiltinMethod { method, receiver } if matches!(&**receiver, Value::Null) => {
                match method.as_str() {
                    "MapProto.entries" => Some("MapIterator"),
                    "SetProto.values" => Some("SetIterator"),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The INTERNAL Map/Set iterator a plain `for-of` loop gets, or `None`
    /// when `target` must take the generic `@@iterator` call.
    ///
    /// The record keeps the public layout in its first four slots
    /// («target», «pos», «kind», «collectionIteratorBrand»), so every reader
    /// of the public record — including `ops_collection_ctor`'s native
    /// stepper, which admits a Map/Set iterator by shape name — answers
    /// exactly as before; slots 4 and 5 are the loop-private marker and the
    /// one recyclable iterator-result object, created here so the first step
    /// already takes the cached lane.
    pub(crate) fn make_fast_collection_iterator(
        &mut self,
        target: &Value,
        brand: &'static str,
    ) -> Result<Option<Value>, String> {
        let Value::Object(o) = target else { return Ok(None) };
        let o = *o;
        // A Proxy has no internal collection slot; the pristine builtin would
        // raise on it through the generic path, so it keeps that path.
        if self.vm_is_proxy(target) {
            return Ok(None);
        }
        // The pristine builtin requires the matching internal slot: `entries`
        // needs a Map, `values` needs a Set (a WeakMap/WeakSet raises).
        let kind = match (self.collection_kind(o), brand) {
            (Some("Map"), "MapIterator") => "entries",
            (Some("Set"), "SetIterator") => "values",
            _ => return Ok(None),
        };
        let shape = self.heap.create_shape(
            brand.into(),
            vec![
                "«target»".into(),
                "«pos»".into(),
                "«kind»".into(),
                COLLECTION_ITER_BRAND.into(),
                "«fast»".into(),
                "«result»".into(),
            ],
            vec![crate::vm::helpers::dynamic_field_type(); 6],
            0,
            crate::vm::helpers::object_elem_kind(),
        );
        // One recyclable result object per loop (see the array lane).
        let result = self.make_iter_result(Value::Undefined, true)?;
        let obj = self.heap.allocate(shape, 6);
        let proto = self.builtin_proto_for(brand);
        {
            let h = heap_get_mut(&mut self.heap, obj).expect("fresh object in range");
            set_proto_link(h, Some(proto));
            h.fields[0] = target.clone();
            h.fields[1] = Value::Number(0.0);
            h.fields[2] = Value::String(kind.into());
            h.fields[3] = Value::String(brand.into());
            h.fields[4] = Value::Bool(true);
            h.fields[5] = result;
        }
        Ok(Some(Value::Object(obj)))
    }

    /// Slot of the `«collectionIteratorBrand»` field of `o`, or `None` when
    /// the record has no brand.
    ///
    /// The two engine-created collection-iterator shapes (public and
    /// loop-private) both keep the brand in slot 3, so one field read answers
    /// the per-step brand test instead of re-scanning `shape.field_names`;
    /// every other shape takes the same scan `collection_iterator_brand`
    /// performs, so the answer is identical for every reachable object.
    fn collection_iterator_brand_slot(&self, o: ObjectRef) -> Option<usize> {
        if o.0 >= self.heap.object_count() {
            return None;
        }
        let shape = self.heap.get_shape(self.heap.get(o).shape_id)?;
        if matches!(shape.name.as_str(), "MapIterator" | "SetIterator")
            && shape.field_names.get(MAP_ITER_BRAND).map(|n| n.as_str())
                == Some(COLLECTION_ITER_BRAND)
        {
            return Some(MAP_ITER_BRAND);
        }
        shape
            .field_names
            .iter()
            .position(|n| n == COLLECTION_ITER_BRAND)
    }

    /// The `«entries»` array of a native Map/Set, or `None` when `t` is not
    /// one — the same test `ops_classes::map_entries` makes, with the
    /// `«collectionKind»` slot resolved from the shape name instead of a
    /// per-step field-name scan.
    fn collection_entries_of(&self, t: ObjectRef) -> Option<ObjectRef> {
        if t.0 >= self.heap.object_count() {
            return None;
        }
        let h = self.heap.get(t);
        let shape = self.heap.get_shape(h.shape_id)?;
        let slot = if matches!(shape.name.as_str(), "Map" | "Set" | "WeakMap" | "WeakSet")
            && shape.field_names.get(COLLECTION_KIND_SLOT).map(|n| n.as_str())
                == Some(COLLECTION_KIND)
        {
            COLLECTION_KIND_SLOT
        } else {
            shape.field_names.iter().position(|n| n == COLLECTION_KIND)?
        };
        if !matches!(h.fields.get(slot), Some(Value::String(_))) {
            return None;
        }
        match h.fields.first() {
            Some(Value::Object(e)) => Some(*e),
            _ => None,
        }
    }

    /// One live step over the target's entry list: the same walk
    /// `vm_map_iterator_next` performs (skip tombstones left by `delete`,
    /// keep insertion order, see mutations that happened before the cursor,
    /// and yield a fresh `[key, value]` array for the `entries` kind), with
    /// the pair read cloned only for the halves the kind actually yields.
    fn collection_iterator_step(
        &mut self,
        target: &Value,
        pos: usize,
        kind: u8,
    ) -> Result<(Value, bool, usize), String> {
        let Value::Object(t) = target else {
            // A completed iterator clears its target; it must stay done.
            return Ok((Value::Undefined, true, pos));
        };
        let t = *t;
        let e = self
            .collection_entries_of(t)
            .ok_or_else(|| "TypeError: incompatible Map/Set receiver".to_string())?;
        let slots = &heap_get(&self.heap, e)?.fields;
        let Some(i) = crate::runtime::collections::next_live_index(slots, pos) else {
            return Ok((Value::Undefined, true, pos));
        };
        let Value::Object(p) = slots[i] else {
            return Err("TypeError: corrupt collection entry".into());
        };
        let value = match kind {
            // 1 = "keys": only the key half is read.
            1 => heap_get(&self.heap, p)?
                .fields
                .first()
                .cloned()
                .unwrap_or(Value::Undefined),
            // 0 = "values": only the value half is read.
            0 => heap_get(&self.heap, p)?
                .fields
                .get(1)
                .cloned()
                .unwrap_or(Value::Undefined),
            // 2 = "entries": a fresh `[key, value]` array per step, exactly
            // the array `vm_construct_array(&[k, v])` builds (same shape,
            // same prototype, same dense fields).
            _ => {
                let (k, v) = {
                    let f = &heap_get(&self.heap, p)?.fields;
                    (
                        f.first().cloned().unwrap_or(Value::Undefined),
                        f.get(1).cloned().unwrap_or(Value::Undefined),
                    )
                };
                if iter_pair_direct_on() {
                    // Same array as `vm_array_from_values(vec![k, v])` — same
                    // shape, prototype and dense fields — built directly on the
                    // allocation's pre-sized field vec, so the transient
                    // `vec![k, v]` that builder would replace and drop (one
                    // malloc plus its free per entries step) is never made.
                    let shape = self.array_shape();
                    let proto = self.builtin_proto_for("Array");
                    let obj = self.heap.allocate(shape, 2);
                    {
                        let h = heap_get_mut(&mut self.heap, obj)?;
                        if h.fields.len() >= 2 {
                            h.fields[0] = k;
                            h.fields[1] = v;
                        } else {
                            h.fields = vec![k, v];
                        }
                        set_proto_link(h, Some(proto));
                    }
                    Value::Object(obj)
                } else {
                    self.vm_array_from_values(vec![k, v])?
                }
            }
        };
        Ok((value, false, i + 1))
    }

    /// Is the call currently executing the `next()` of a `for-of` STEP over a
    /// Map/Set iterator of `brand`?
    ///
    /// The loop head's bytecode is fixed — `CallThis dst, next_recv, []`
    /// immediately followed by `IteratorDone d, dst` — and a block always ends
    /// in a terminator, so "a call whose result register the very NEXT
    /// instruction consumes as an iterator result" identifies a step of a
    /// `for-of` loop and nothing else. The current instruction is the calling
    /// frame's own `pc` (an opcode only advances `pc` when it completes, and a
    /// `Direct` builtin result pushes no frame), so this reads the site the
    /// call came from without any extra interpreter state.
    ///
    /// Two further tests make the site exact rather than merely similar: the
    /// callee register must hold THIS pristine `%MapIteratorPrototype%.next` /
    /// `%SetIteratorPrototype%.next` builtin (the loop fetches `next` once, so
    /// that is what a step calls), and the brand must be the record's own. A
    /// guest override never gets here — it is a guest function, and the call
    /// it makes to the original builtin (`orig.call(this)`) comes from a
    /// `CallMethod` site that is not followed by `IteratorDone`.
    fn at_for_of_step(&self, brand: &str) -> bool {
        let Some(frame) = self.frames.last() else { return false };
        let Some(module) = self.module.as_ref() else { return false };
        let Some(func) = module.functions.get(frame.func as usize) else { return false };
        let pc = frame.pc;
        let (dst, callee) = match func.instr_at(pc) {
            Some(Instr::CallThis { dst, callee, .. }) => (*dst, *callee),
            _ => return false,
        };
        let pristine = match frame.regs.get(callee as usize) {
            Some(Value::BuiltinMethod { method, .. }) => {
                // A realm-split builtin (`RE2.MapIterator.next`) is still the
                // engine's pristine `next` (a pure function of the record), so
                // compare the base name exactly as `ops_collection_ctor` does.
                let base = crate::vm::realms::split_realm_builtin(method)
                    .map(|(_, b)| b)
                    .unwrap_or(method.as_str());
                match brand {
                    "MapIterator" => base == "MapIterator.next",
                    "SetIterator" => base == "SetIterator.next",
                    _ => false,
                }
            }
            _ => false,
        };
        pristine
            && matches!(
                func.instr_at(Pc::new(pc.block, pc.offset.wrapping_add(1))),
                Some(Instr::IteratorDone { res, .. }) if *res == dst
            )
    }

    /// The one `{value, done}` record a `for-of` STEP rewrites in place, so a
    /// step over a guest-visible iterator allocates nothing.
    ///
    /// Sound because the record never leaves the loop: the step's result goes
    /// into the loop's own register, which `IteratorDone` reads `done` from and
    /// `GetProp value` reads `value` from, both immediately after the call and
    /// both before any guest code runs. Registers are not guest-visible, and a
    /// guest can only ever receive a result object from a `next()` call it made
    /// itself — those are not `for-of` steps (`at_for_of_step`), so they keep
    /// the spec-mandated fresh object. Nothing observable can name this record,
    /// so rewriting it in place is indistinguishable from allocating it anew.
    ///
    /// It is held across steps in `Interpreter::iter_step_result`, which is a
    /// hidden GC root (`gc_hidden_roots`) relocated by `remap_promise_jobs`,
    /// exactly like the other interpreter-owned values.
    fn for_of_step_result(&mut self) -> Option<ObjectRef> {
        if let Some(Value::Object(r)) = &self.iter_step_result {
            let r = *r;
            if r.0 < self.heap.object_count() {
                let live = self
                    .iter_result_shape_id
                    .is_some_and(|s| self.heap.get(r).shape_id == s);
                if live {
                    return Some(r);
                }
            }
            // A record that is no longer the engine's iterator-result object
            // (only reachable from a test that collected with no hidden
            // roots) is dropped rather than reused.
            self.iter_step_result = None;
        }
        let r = match self.make_iter_result(Value::Undefined, true) {
            Ok(Value::Object(r)) => r,
            _ => return None,
        };
        self.iter_step_result = Some(Value::Object(r));
        Some(r)
    }

    /// `MapIterator.next` / `SetIterator.next` for `brand` — the whole step,
    /// including the brand check, in ONE pass over the iterator record.
    ///
    /// `None` means "`o` is not a `brand` iterator" (the caller raises the
    /// same `TypeError` the generic path does); `Some(Ok(..))` carries the
    /// iterator result. The record is read once (target, cursor, kind, the
    /// loop-private marker and the recyclable result), the «kind» field is
    /// classified in place instead of being cloned, and the brand is a single
    /// field read instead of a `field_names` scan.
    pub(crate) fn vm_collection_iterator_next(
        &mut self,
        o: ObjectRef,
        brand: &str,
    ) -> Option<Result<Value, String>> {
        let (target, pos, kind, internal, cached) = {
            // Out of range and "no brand slot" are both a brand mismatch, so
            // they raise the same TypeError the generic dispatch does.
            let slot = self.collection_iterator_brand_slot(o)?;
            let h = self.heap.get(o);
            if !matches!(h.fields.get(slot), Some(Value::String(s)) if s.as_str() == brand) {
                return None;
            }
            let pos = match h.fields.get(1) {
                Some(Value::Number(p)) => *p as usize,
                Some(Value::Int(i)) => *i as usize,
                _ => 0,
            };
            // The loop-private marker: a 6-slot record whose «fast» slot is
            // `true`. `make_fast_collection_iterator` is its ONLY producer,
            // and no guest code can reach that record, so the «kind» read
            // below stays mandatory for every other (public, 4-slot) record.
            let internal = h.fields.len() == MAP_ITER_RESULT + 1
                && matches!(h.fields.get(MAP_ITER_FAST), Some(Value::Bool(true)));
            let kind = match h.fields.get(2) {
                Some(Value::String(k)) => match k.as_str() {
                    "keys" => 1u8,
                    "values" => 0u8,
                    _ => 2u8,
                },
                // `vm_map_iterator_next` defaults a missing/odd «kind» to
                // "entries"; this is the same answer.
                _ => 2u8,
            };
            let cached = match h.fields.get(MAP_ITER_RESULT) {
                Some(Value::Object(r)) => Some(*r),
                _ => None,
            };
            let target = h.fields.first().cloned().unwrap_or(Value::Undefined);
            (target, pos, kind, internal, cached)
        };
        let (value, done, next_pos) = match self.collection_iterator_step(&target, pos, kind) {
            Ok(step) => step,
            Err(e) => return Some(Err(e)),
        };
        if o.0 >= self.heap.object_count() {
            return Some(Err("MapIterator.next: iterator out of range".into()));
        }
        {
            let h = self.heap.get_mut(o);
            if let Some(slot) = h.fields.get_mut(1) {
                *slot = Value::Number(next_pos as f64);
            }
            // IteratorComplete latches: a completed iterator never sees
            // entries appended after its `done: true` result.
            if done {
                if let Some(slot) = h.fields.get_mut(0) {
                    *slot = Value::Undefined;
                }
            }
        }
        // The entries lane allocates the `[key, value]` pair, so its cached
        // handle is dropped here and `finish_iter_step_result` re-reads the
        // slot itself (the keys/values lanes allocate nothing and keep it).
        let cached = if kind == 2 { None } else { cached };
        // Inline the loop-private recycle, exactly as the array/string lanes
        // do; `finish_iter_step_result` keeps the guest-held (fresh result
        // object per `next()`) semantics.
        if internal {
            if let Some(r) = cached {
                if r.0 < self.heap.object_count() {
                    let h = self.heap.get_mut(r);
                    if h.fields.len() >= 2 {
                        h.fields[0] = value;
                        h.fields[1] = Value::Bool(done);
                        return Some(Ok(Value::Object(r)));
                    }
                }
            }
        }
        // A `for-of` STEP over a guest-visible record (`for (var v of
        // m.values())`) takes the same recycle: the step's result object is
        // only ever read by the loop's own `IteratorDone` / `GetProp value`,
        // never by guest code (`at_for_of_step` proves the site), so the
        // interpreter's own record stands in for the spec's fresh one.
        // `JX_ITER_FAST=0` restores the pre-lane cost model.
        if iter_fast_on() && !internal && self.at_for_of_step(brand) {
            if let Some(r) = self.for_of_step_result() {
                if r.0 < self.heap.object_count() {
                    let h = self.heap.get_mut(r);
                    if h.fields.len() >= 2 {
                        h.fields[0] = value;
                        h.fields[1] = Value::Bool(done);
                        return Some(Ok(Value::Object(r)));
                    }
                }
            }
        }
        Some(self.finish_iter_step_result(o, MAP_ITER_RESULT, cached, value, done, internal))
    }
}
