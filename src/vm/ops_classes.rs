// JX-VM Class Operations — classes, instanceof, super(), typed arrays,
// accessor dispatch (Phase C extension).
//
// Mirrors the reference interpreter's class semantics
// (`src/reference/interpreter.rs::eval_class` / `run_class_ctor` /
// `run_super_ctor` / the `InstanceOf` binop):
//
//   - A class object has shape `"Class"` with fields
//     `["«ctor»", "prototype", "«super»"]`; its `name`/`length`/`prototype`
//     properties are defined by the lowerer (non-writable, `«nw»` marker)
//     after the static members are known, so a static accessor can shadow
//     them.
//   - The `prototype` object is a plain object whose proto is the
//     superclass's prototype (`super_proto`).
//   - Non-static methods land on the prototype; getters/setters under
//     `«get»<key>` / `«set»<key>` slots (invoked by the GetProp/SetProp
//     accessor dispatch below); `prototype.constructor` points back.
//   - Static members land on the class object; a Class superclass becomes
//     the class object's own proto (static inheritance).
//   - `new C()` allocates an instance with `C.prototype` as proto and runs
//     the «ctor» closure against it; a derived ctor must call `super()`
//     before returning (ReferenceError otherwise).
//   - `instanceof` mirrors the reference's HasInstance exactly.
//
// No panics: every malformed input returns `Err`.

use crate::reference::interpreter::{ObjectRef, Value};
use crate::vm::bytecode::{BytecodeModule, Pc};
use crate::vm::helpers::{
    heap_get, heap_get_mut, is_class, is_closure, is_typed_array_name, obj_flags, prop_key, proto_of,
    set_proto_link, shape_name_of, to_prop_key, typed_array_bpe, PropKey, FLAG_ARRAY, FLAG_CLASS,
    FLAG_CLOSURE,
};
use crate::vm::interpreter::Interpreter;
use crate::vm::opcodes::{Instr, Reg};

/// The `«super»` slot encoding for a class whose heritage expression was
/// PRESENT and evaluated to `null` (`class B extends null {}`).
///
/// This is a third state alongside the two the bytecode already needs:
///
///   * a real superclass → the constructor value (`Object`/`BuiltinMethod`);
///   * no heritage clause → `Value::Undefined` (a base class: `this` exists
///     from entry, `super()` is a syntax error);
///   * **`extends null` → this sentinel** — a *derived* class whose super
///     constructor is `null`.
///
/// The sentinel has to be a `Value` that is neither `Undefined` nor `Null`,
/// because both derivedness predicates in the read-only files —
/// `ops_calls.rs::derived_ctor_this_is_pending` and `interpreter.rs`'s
/// `pop_return` — classify derived as exactly "not `Undefined` and not
/// `Null`". `Value::Bool(false)` is used because a boolean can never be a
/// legal superclass (`is_constructible_value(Bool)` is false, so
/// `vm_new_class` already rejects it), no other code reads the `«super»` slot
/// expecting anything but a constructor or those two markers (every reader is
/// `BuiltinMethod`-guarded), and it costs no allocation. `vm_super_call`
/// recognises it and raises the spec TypeError naming the class.
/// `Value::Null` stays reserved for the `Object.setPrototypeOf(C, null)`
/// retarget, which `vm_set_proto` writes and which must keep its existing
/// "not a constructor" TypeError.
pub(crate) const HERITAGE_NULL_SENTINEL: Value = Value::Bool(false);

/// Storage-slot prefix for a non-enumerable method (`«m»<name>`).
pub(crate) const METHOD_PREFIX: &str = "«m»";
/// Storage-slot prefix for a getter accessor (`«get»<name>`).
pub(crate) const GETTER_PREFIX: &str = "«get»";
/// Storage-slot prefix for a setter accessor (`«set»<name>`).
pub(crate) const SETTER_PREFIX: &str = "«set»";

/// Does the storage slot `slot` hold the prefixed entry for property `n`?
///
/// Equivalent to `*slot == format!("{prefix}{n}")` but allocates nothing:
/// the property read/write walks run on every `GetProp`/`SetProp`, and a
/// `format!` per lookup per prototype hop is pure malloc traffic in a loop.
/// `strip_prefix` is UTF-8 aware, so the multi-byte `«…»` markers compare
/// correctly.
#[inline]
pub(crate) fn slot_matches(slot: &str, prefix: &str, n: &str) -> bool {
    slot.strip_prefix(prefix) == Some(n)
}

/// First-byte pre-filter for `is_typed_array_name`: every TypedArray
/// constructor name begins with `I`, `U`, `F` or `B`, so one byte test
/// rejects ordinary shape names ("Object", "ModuleNamespace", "shape+…")
/// before the twelve-way name match. Pure pre-filter — the full match
/// still decides, so the answer is identical either way.
#[inline]
fn typed_array_name_candidate(name: &str) -> bool {
    matches!(name.as_bytes().first(), Some(b'I' | b'U' | b'F' | b'B'))
        && is_typed_array_name(name)
}

/// Immutable shape metadata for prefixed methods/getters/setters.
#[derive(Clone, Copy, Default)]
pub(crate) struct CachedSpecialSlots {
    method: Option<usize>,
    getter: Option<usize>,
    setter: bool,
    /// Slot of the FIRST `«set»<name>` field, for the write walk, which has to
    /// read the setter value (and detect the `ThrowTypeError` poison) rather
    /// than only knowing that one exists.
    setter_slot: Option<usize>,
}

impl CachedSpecialSlots {
    /// Does this shape carry ANY engine marker for the key?
    ///
    /// `«set»<n>` would have to run (or fail) the setter, `«get»<n>` makes the
    /// write a silent no-op / TypeError, and `«m»<n>` is an engine method slot
    /// that the generic write walk treats as an own data row. The CleanAdd
    /// lane can prove none of them is present, and anything else must keep the
    /// generic walk, which knows the exact rule for each.
    #[inline]
    pub(crate) fn blocks_clean_add(&self) -> bool {
        self.method.is_some() || self.getter.is_some() || self.setter_slot.is_some()
    }
}

/// Largest guest key stored inline in [`SPECIAL_SLOT_CACHE`]. A longer key is
/// simply not cached: the slots are recomputed from the immutable shape, which
/// is exactly what a cold lookup does, so the answer is unchanged.
const SPECIAL_SLOT_KEY_INLINE: usize = 23;
/// Direct-mapped bucket count (a power of two so the index is a mask).
const SPECIAL_SLOT_BUCKETS: usize = 512;

#[derive(Clone, Copy)]
struct SpecialSlotEntry {
    heap_id: u64,
    shape_id: u32,
    key_len: u32,
    key: [u8; SPECIAL_SLOT_KEY_INLINE],
    slots: CachedSpecialSlots,
}
impl SpecialSlotEntry {
    #[inline]
    fn key_bytes(&self) -> &[u8] {
        &self.key[..self.key_len as usize]
    }
    #[inline]
    fn matches(&self, heap_id: u64, shape_id: u32, name: &[u8]) -> bool {
        self.heap_id == heap_id
            && self.shape_id == shape_id
            && self.key_len as usize == name.len()
            && crate::vm::ops_objects::inline_bytes_eq(self.key_bytes(), name)
    }
}

thread_local! {
    // Stores only immutable shape metadata, never a JS value, handle or
    // native address. GC compaction and moving semantic object indices cannot
    // make a cached offset refer to a different shape: heap owner + shape id
    // + the exact guest key are always checked before reuse.
    //
    // A `const`-initialised array of `Cell`s, not a `RefCell<Vec<…>>`: this
    // probe runs on every prototype hop of every inherited read, and the old
    // form paid a lazy-init state check plus a mutable borrow-flag write even
    // on a hit. Entries are `Copy` and are never borrowed across a call.
    static SPECIAL_SLOT_CACHE: [std::cell::Cell<Option<SpecialSlotEntry>>; SPECIAL_SLOT_BUCKETS] =
        const { [const { std::cell::Cell::new(None) }; SPECIAL_SLOT_BUCKETS] };
}

/// Borrow the entry in a `SPECIAL_SLOT_CACHE` bucket without copying it.
///
/// `Cell::get()` materialises the whole `Option<SpecialSlotEntry>` (~72 B) on
/// the stack on every probe; the guard only inspects fields, so a borrowed
/// read through the cell's pointer answers the same question with direct
/// loads. This is the same fix `own_slot_way_ref` applies to `OWN_SLOTS`, and
/// the profile that motivated it there applies here: this probe runs on every
/// prototype hop of every inherited read.
#[inline]
fn special_slot_ref(
    cell: &std::cell::Cell<Option<SpecialSlotEntry>>,
) -> Option<&SpecialSlotEntry> {
    // SAFETY: `SPECIAL_SLOT_CACHE` is a thread-local written only on this
    // thread, and no write happens while the returned reference is live (the
    // probe block performs no store; the miss path re-enters the cache in a
    // later `with`). `SpecialSlotEntry` is `Copy` with no drop glue, so the
    // `Option` is always a fully initialised value, never a partially written
    // one.
    unsafe { (&*cell.as_ptr()).as_ref() }
}

/// Does this field name carry the byte signature shared by all three special
/// storage prefixes (`«m»`, `«get»`, `«set»`)?
///
/// A field that fails this test cannot match [`METHOD_PREFIX`],
/// [`GETTER_PREFIX`] or [`SETTER_PREFIX`], so a shape whose every field fails
/// it has no special slot at all. Pure pre-filter — [`compute_special_slots`]
/// still decides, so the answer is identical either way.
#[inline]
fn is_special_slot_name(field: &str) -> bool {
    let b = field.as_bytes();
    b.len() >= 3 && b[0] == 0xc2 && b[1] == 0xab && matches!(b[2], b'm' | b'g' | b's')
}

/// Stack buffer size for building `prefix + name` probe keys in
/// [`special_slot_index`]. Long enough for every realistic guest key; a longer
/// name still gets the exact answer via a heap-built key on the miss path.
const SPECIAL_PROBE_KEY_STACK: usize = 64;

/// First field of `shape` whose name is exactly `prefix + name`, if any.
///
/// The three special-slot keys are looked up through [`Shape::field_slot`],
/// which is O(1) on wide descriptors and the same hash-gated first-occurrence
/// scan on narrow ones, instead of scanning every field on each cache miss.
/// The answer is identical to the old `slot_matches` scan: both return the
/// FIRST occurrence of the exact string `prefix + name`. The probe key is
/// built in a stack buffer for names that fit; only a pathological long name
/// allocates, and never changes the result.
#[inline]
fn special_slot_index(
    shape: &crate::runtime::value::Shape,
    prefix: &str,
    name: &str,
) -> Option<usize> {
    let pb = prefix.as_bytes();
    let nb = name.as_bytes();
    if let Some(total) = pb.len().checked_add(nb.len()) {
        if total <= SPECIAL_PROBE_KEY_STACK {
            let mut buf = [0u8; SPECIAL_PROBE_KEY_STACK];
            buf[..pb.len()].copy_from_slice(pb);
            buf[pb.len()..total].copy_from_slice(nb);
            // Both inputs are valid UTF-8 strings, so their concatenation is
            // valid UTF-8; `from_utf8` keeps the fail-closed check explicit.
            if let Ok(key) = std::str::from_utf8(&buf[..total]) {
                return shape.field_slot(key);
            }
            return None;
        }
    }
    let key = format!("{prefix}{name}");
    shape.field_slot(&key)
}

/// Field count at or above which [`compute_special_slots`] uses the shape's
/// own field-slot index rather than one single-pass linear scan. Matches the
/// `Shape::field_slot` wide-descriptor threshold (12 fields): below it the
/// single pass over the three-byte family prefix is cheaper than three hash
/// probes, above it the linear scan is O(fields) per cache miss.
const SPECIAL_SLOT_SCAN_MAX: usize = 12;

/// Compute the special slots of `shape` for `name`.
///
/// Both arms answer the same question — first field exactly equal to
/// `METHOD_PREFIX + name`, `GETTER_PREFIX + name`, `SETTER_PREFIX + name` —
/// so the result is identical to the historical three-way linear scan.
#[inline]
fn compute_special_slots(
    shape: &crate::runtime::value::Shape,
    name: &str,
) -> CachedSpecialSlots {
    let mut slots = CachedSpecialSlots::default();
    if shape.field_names.len() >= SPECIAL_SLOT_SCAN_MAX {
        slots.method = special_slot_index(shape, METHOD_PREFIX, name);
        slots.getter = special_slot_index(shape, GETTER_PREFIX, name);
        slots.setter_slot = special_slot_index(shape, SETTER_PREFIX, name);
    } else {
        for (idx, field) in shape.field_names.iter().enumerate() {
            // ONE three-byte family classification per field instead of up to
            // three `strip_prefix` comparisons: every special slot begins with
            // `«` (U+00AB = C2 AB) followed by the family byte `m`/`g`/`s`,
            // and a field of one family can never match another family prefix.
            // The chosen family full prefix + name is still re-verified by
            // `slot_matches`, so the answer is identical to the three-way form.
            let b = field.as_bytes();
            if b.len() >= 3 && b[0] == 0xc2 && b[1] == 0xab {
                match b[2] {
                    b'm' if slots.method.is_none() => {
                        if slot_matches(field, METHOD_PREFIX, name) {
                            slots.method = Some(idx);
                        }
                    }
                    b'g' if slots.getter.is_none() => {
                        if slot_matches(field, GETTER_PREFIX, name) {
                            slots.getter = Some(idx);
                        }
                    }
                    b's' if slots.setter_slot.is_none() => {
                        if slot_matches(field, SETTER_PREFIX, name) {
                            slots.setter_slot = Some(idx);
                            slots.setter = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        return slots;
    }
    slots.setter = slots.setter_slot.is_some();
    slots
}

/// Bucket of the direct-mapped `SPECIAL_SLOT_CACHE`.
///
/// Folds EVERY key byte (plus the shape id, heap owner and key length) with a
/// word-wise mix, mirroring `ops_objects::own_slot_bucket`. The old
/// first-byte/last-byte/length hash mapped `"v0"`…`"v5999"` on one shape onto
/// only 30 of 512 buckets, so a shape with many virtual methods thrashed the
/// cache; spreading the whole key makes a collision cost one recomputation,
/// while the exact `(owner, shape id, key)` guard in
/// [`SpecialSlotEntry::matches`] still decides every hit.
#[inline]
fn special_slot_bucket(heap_id: u64, shape_id: u32, bytes: &[u8]) -> usize {
    let mut h = (shape_id as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ heap_id.wrapping_mul(0xff51_afd7_ed55_8ccd);
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let mut w = [0u8; 8];
        w.copy_from_slice(&bytes[i..i + 8]);
        h = (h ^ u64::from_le_bytes(w)).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        h = h.rotate_left(27);
        i += 8;
    }
    if i < bytes.len() {
        let mut w = [0u8; 8];
        let rest = bytes.len() - i;
        w[..rest].copy_from_slice(&bytes[i..]);
        h = (h ^ u64::from_le_bytes(w)).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        h = h.rotate_left(27);
    }
    ((h ^ (bytes.len() as u64).wrapping_mul(0x27d4_eb2f)) as usize) & (SPECIAL_SLOT_BUCKETS - 1)
}

/// This replaces up to three linear shape-name scans on every generic GetProp
/// miss with one guarded cache probe. A miss computes *all three* slots from
/// the shape's own O(1)-when-wide field-slot index and the next repeated
/// prototype lookup reuses them.
#[inline]
pub(crate) fn cached_special_slots(
    heap: &crate::reference::interpreter::Heap,
    shape: &crate::runtime::value::Shape,
    name: &str,
) -> CachedSpecialSlots {
    // An empty immutable shape has no virtual methods or accessor markers.
    // Avoid the TLS probe and bucket math on every miss of freshly allocated
    // or null-prototype empty objects.
    if shape.field_names.is_empty() {
        return CachedSpecialSlots::default();
    }
    // Ordinary shapes without compiler-private method/accessor markers cannot
    // contain any of the three special storage prefixes: all three begin with
    // `«` (U+00AB = C2 AB) followed by the kind letter — `«m»`, `«get»`,
    // `«set»`. Testing that three-byte signature (not just the leading C2)
    // rejects every ordinary shape on its FIRST field, including the engine's
    // own collection shapes, whose hidden fields are `«entries»`, `«size»`,
    // `«collectionKind»` and `«indexId»`: they share the leading `«` but not
    // the kind letter, so a `Set`/`Map` receiver used to fall through to the
    // TLS cache probe on every method read. The answer is unchanged — a field
    // that cannot match a prefix can never be a special slot.
    //
    // The predicate is memoised per `(heap, shape)`: answering it by scanning
    // made every ordinary property read/write hop O(fields) on a wide object.
    if !shape.has_special_names {
        return CachedSpecialSlots::default();
    }
    let bytes = name.as_bytes();
    // A key that does not fit the inline entry is never cached; the slots are
    // recomputed from the immutable shape, which is the same answer.
    if bytes.len() > SPECIAL_SLOT_KEY_INLINE {
        return compute_special_slots(shape, name);
    }
    let owner = heap.owner_id();
    let bucket = special_slot_bucket(owner, shape.id, bytes);
    // Probe before computing: a repeated `this.method()` / inherited read is
    // answered by the entry alone, so the O(fields) prefix scan runs once per
    // (shape, key) instead of once per access.
    // Read IN PLACE: `Cell::get()` copies the ~72-byte entry out of TLS on
    // every probe, while the guard only inspects fields. The slots are `Copy`,
    // so only the answer escapes the `with`, never a borrow.
    let hit = SPECIAL_SLOT_CACHE.with(|cache| {
        let entry = special_slot_ref(&cache[bucket])?;
        entry.matches(owner, shape.id, bytes).then_some(entry.slots)
    });
    if let Some(slots) = hit {
        return slots;
    }
    let slots = compute_special_slots(shape, name);
    let mut entry = SpecialSlotEntry {
        heap_id: owner,
        shape_id: shape.id,
        key_len: bytes.len() as u32,
        key: [0; SPECIAL_SLOT_KEY_INLINE],
        slots,
    };
    entry.key[..bytes.len()].copy_from_slice(bytes);
    SPECIAL_SLOT_CACHE.with(|cache| cache[bucket].set(Some(entry)));
    slots
}

/// Is the `JX_ENV_STORE_PROBE` diagnostic on?
///
/// Diagnostic only, the same class as `JX_PROPERTY_IC_STATS`: it exists so the
/// guarded ordinary own-store lane can say *which* clause refused a receiver
/// without a rebuild. One `OnceLock` acquire load, and every call site is
/// already on a decline path.
fn env_store_probe_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("JX_ENV_STORE_PROBE").is_some())
}

/// Print why the guarded ordinary own-store lane refused `o`, once per shape.
fn env_store_probe(
    o: ObjectRef,
    shape: &crate::runtime::value::Shape,
    nfields: usize,
    reason: &str,
    live_env: bool,
) {
    thread_local! {
        static SEEN: std::cell::RefCell<Vec<u32>> = std::cell::RefCell::new(Vec::new());
    }
    let fresh = SEEN.with(|s| {
        let mut s = s.borrow_mut();
        if s.contains(&shape.id) || s.len() >= 8 {
            return false;
        }
        s.push(shape.id);
        true
    });
    if fresh {
        eprintln!(
            "JX-ENV-STORE-PROBE obj={} shape={} name={} flags={} nf={} first={:?} live_env={} reason={}",
            o.0,
            shape.id,
            shape.name,
            shape.flags,
            nfields,
            shape.field_names.first().map(String::as_str),
            live_env,
            reason
        );
    }
}

/// Per-(builtin-id) resolution caches for the Tier-0 call path.
///
/// The VM's per-call cost for `a.map(f)` / `Math.floor(x)` / `new Array()`
/// is dominated (per `perf`, `--tier=vm-only`) by repeated identity work on
/// the same handful of names: the `prop_key` `String` clone on every generic
/// lookup, four shape-name string compares on every prototype hop, and the
/// realm/Intl/Temporal name scan behind `is_constructible_builtin` on every
/// builtin construction. Each of those is a *pure function of its input*, so
/// each is memoized here in a thread-local direct-mapped table with the same
/// guard discipline as `SPECIAL_SLOT_CACHE` above: the entry stores only
/// immutable metadata plus the exact key it was computed from, and every hit
/// re-verifies (heap owner, shape id) or the full key string before reuse.
/// No table ever holds a JS value, object handle or native address, so GC
/// compaction cannot stale one, and every miss recomputes the answer from
/// scratch exactly as the uncached code did.
thread_local! {
    /// Direct-mapped memo for the `prop_key` conversion of a `Value::String`
    /// key. `prop_key` allocates (`PropKey::Name(s.clone())`), and every
    /// builtin-method call plus every inherited property read re-resolves the
    /// same handful of names, so the memo turns a heap allocation per lookup
    /// into a bucket index, one exact compare and one refcount bump.
    ///
    /// The table is a `const`-initialised array of `Cell<Option<Rc<PropKey>>>`
    /// rather than a `RefCell<Vec<…>>`: the memo has no `Drop` and never needs
    /// to be borrowed across a call, so a probe is one TLS address
    /// computation and one `Cell` load — no lazy-init state check and no
    /// borrow-flag write on the hottest lookup in the engine. A probe takes
    /// the shared handle out, compares the exact key bytes, and puts it back;
    /// no guest code can run in between, and a re-entrant lookup (a getter
    /// that reads another property from inside an outer walk) simply rebuilds
    /// or evicts its own entry — never a wrong key, never a held borrow,
    /// never a panic.
    static PROP_KEY_MEMO: [std::cell::Cell<Option<std::rc::Rc<PropKey>>>; KEY_MEMO_WAYS] =
        const { [const { std::cell::Cell::new(None) }; KEY_MEMO_WAYS] };

    /// Interned `«prim»` wrapper shape id per (heap identity, wrapper kind).
    ///
    /// `vm_wrap_primitive` builds the SAME immutable descriptor every time —
    /// one field named `«prim»`, no field types, no flags — so `create_shape`
    /// always interns it and returns the same id. Asking for it, though,
    /// allocated the name `String`, the `field_names` `Vec` and the
    /// field-name `String` on every wrap. The cached id is reused only when
    /// the live shape it names is byte-for-byte that descriptor, so a heap
    /// that was replaced (or re-ordered) can never hand back a wrong id.
    static WRAPPER_SHAPE: std::cell::Cell<[(usize, u32); 5]> =
        const { std::cell::Cell::new([(0, 0); 5]) };

    /// Direct-mapped constructor-resolution memo for
    /// `is_constructible_builtin`, keyed by the exact builtin name.
    static CONSTRUCTIBLE_CACHE: std::cell::RefCell<Vec<CtorEntry>> =
        std::cell::RefCell::new(vec![
            CtorEntry { name: String::new(), constructible: false };
            CONSTRUCTIBLE_BUCKETS
        ]);
}

/// Number of direct-mapped buckets in `CONSTRUCTIBLE_CACHE`.
const CONSTRUCTIBLE_BUCKETS: usize = 512;

/// Number of direct-mapped buckets in `PROP_KEY_MEMO`.
const KEY_MEMO_WAYS: usize = 64;
/// Direct-mapped bucket for a lookup name. The name is always re-compared in
/// full on a hit, so this only has to spread.
#[inline]
fn key_memo_bucket(n: &str) -> usize {
    let bytes = n.as_bytes();
    ((bytes.len()).wrapping_mul(0x9e3779b1)
        ^ (bytes.first().copied().unwrap_or(0) as usize).wrapping_mul(0x85ebca6b)
        ^ (bytes.last().copied().unwrap_or(0) as usize).wrapping_mul(0xc2b2ae35))
        & (KEY_MEMO_WAYS - 1)
}

/// Longest decimal form of an `i64`: `-9223372036854775808` is 20 characters.
const INDEX_BUF_LEN: usize = 20;

/// Longest typed-array shape name: `Uint8ClampedArray` is 17 characters.
const TYPED_NAME_MAX: usize = 20;

/// Decimal text of `i` written into `buf` — exactly `i.to_string()`, without
/// the heap allocation. Used by the property walk for `PropKey::Index` keys,
/// which otherwise materialised a `String` per read.
#[inline]
fn dec_index(buf: &mut [u8; INDEX_BUF_LEN], i: i64) -> &str {
    let mut m = i.unsigned_abs();
    let mut p = INDEX_BUF_LEN;
    loop {
        p -= 1;
        buf[p] = b'0' + (m % 10) as u8;
        m /= 10;
        if m == 0 {
            break;
        }
    }
    if i < 0 {
        p -= 1;
        buf[p] = b'-';
    }
    // ASCII digits with an optional leading `-` only, so this never fails.
    std::str::from_utf8(&buf[p..]).unwrap_or("")
}

/// Memoized `prop_key` for a lookup key, minus the per-call allocation for
/// the dominant `Value::String` shape. The answer is identical to `prop_key`:
/// an entry is rebuilt whenever its stored name differs from the key, and any
/// non-String key (symbols, indices, objects) takes `prop_key` unchanged.
/// Returns a shared handle, so a hit is one refcount bump.
#[inline]
fn memoized_prop_key(key: &Value) -> Option<std::rc::Rc<PropKey>> {
    let Value::String(s) = key else { return None };
    let n = s.as_str();
    let bucket = key_memo_bucket(n);
    PROP_KEY_MEMO.with(|memo| {
        let cell = &memo[bucket];
        // Read the memoised handle IN PLACE. The old form did `take()` then
        // `set()` -- two writes to the same TLS cell -- on every hit, only to
        // keep the handle alive while it was compared. The array is
        // single-threaded and the hit path stores nothing, so a borrowed read
        // answers the same guard with one load.
        // SAFETY: this path performs no store while the borrow is live, and
        // `Option<Rc<..>>` is either fully present or `None`.
        let hit = {
            match unsafe { (&*cell.as_ptr()).as_ref() } {
                Some(rc) => {
                    // Exact key comparison (never a fingerprint): a memo entry
                    // is reused only for the byte-identical guest key.
                    let same = match &**rc {
                        PropKey::Name(k) => crate::vm::ops_objects::inline_str_eq(k, n),
                        _ => false,
                    };
                    if same { Some(rc.clone()) } else { None }
                }
                None => None,
            }
        };
        if let Some(rc) = hit {
            return Some(rc);
        }
        let fresh = std::rc::Rc::new(PropKey::Name(n.to_owned()));
        cell.set(Some(fresh.clone()));
        Some(fresh)
    })
}

/// Name-derived predicates of a shape, computed from the (immutable) shape
/// descriptor by `compute_shape_class`.
#[derive(Clone, Copy)]
struct ShapeClass {
    namespace: bool,
    string_exotic: bool,
    is_view: bool,
    typed_array: bool,
}

impl ShapeClass {
    const NONE: ShapeClass = ShapeClass {
        namespace: false,
        string_exotic: false,
        is_view: false,
        typed_array: false,
    };
}

/// Classify a shape descriptor. Pure function of the immutable `shape`: the
/// generic builtin-method / inherited-property walk resolves the descriptor
/// ONCE per prototype hop and reads both the flags and this classification off
/// the same borrow, so there is no per-hop `get_shape` here.
#[inline]
fn compute_shape_class(shape: &crate::runtime::value::Shape) -> ShapeClass {
    ShapeClass {
        namespace: shape.name == "ModuleNamespace",
        string_exotic: shape.field_names.first().is_some_and(|f| f == "«prim»"),
        is_view: shape.name == "DataView",
        typed_array: typed_array_name_candidate(&shape.name),
    }
}

// ---------------------------------------------------------------------------
// Inherited-load verdict cache
// ---------------------------------------------------------------------------
//
// A repeated inherited read used to re-walk the whole prototype chain on every
// execution: per hop it resolved the header, the shape descriptor, the
// shape class, the own-data slot cache, the special-slot cache and the
// synthesized-builtin table. On a 4-hop `o.x` loop that walk is ~20% of the
// whole VM profile.
//
// This cache stores the *verdict* of a completed walk, never a JS value, a
// heap handle or a native address:
//
//   (heap owner, receiver SHAPE id, exact key bytes)
//     -> the exact sequence of shape ids the walk passed through, plus the
//        holder's own-data slot (or "the chain ended with no holder").
//
// The key is the receiver's immutable shape, not the receiver object: the
// verdict is a function of the (live-verified) shape chain plus the live slot
// value, so every object of one shape shares an entry. A loop that allocates a
// fresh receiver per iteration used to miss on every access; it now hits as
// long as the shape sequence repeats, and an entry recorded for a different
// prototype chain is discarded by the verification below.
//
// Every entry is re-verified against the LIVE heap before it is used: the
// receiver is resolved again, each hop's shape id must still match the
// recorded one and each hop's OBJECT header word must still be 0, and the
// prototype links are followed live. Only then is the holder's field read —
// at that moment, from the live holder. There is therefore nothing to
// invalidate:
//
//  * a prototype mutation (`[[SetPrototypeOf]]`, `__proto__`) changes a link
//    that this probe follows live, so the next hop's object — and hence its
//    shape id — must still match or the entry is discarded;
//  * adding, deleting or redefining a property on any hop interning a new
//    shape id for that hop, so the recorded id no longer matches;
//  * `Object.freeze` (or any descriptor change) either keeps the shape (a
//    data slot stays a data slot; this cache never stores attributes) or
//    transitions it;
//  * a Proxy anywhere in the chain carries `PROXY_INSTANCE` in its object
//    header word, so the entry could never have been recorded and cannot be
//    revalidated for one;
//  * a value written through the holder after the fact is read LIVE, so a
//    changed value is simply observed.
//
// Recording is fail-closed. A verdict is stored only when EVERY hop of the
// walk was a plain ordinary object (`Object` / `shape+*`, object header word
// 0, no shape flags, not the `Class` shape, no accessor/`«m»`-method slot, no
// synthesized builtin — a hop whose builtin synthesis was suppressed by a
// deletion or an upper own field is refused, because that answer is not a
// pure shape fact). Anything exotic (array, typed array, DataView,
// ArrayBuffer sidecar, string exotic, module namespace, arguments, class,
// proxy, environment record) leaves the accumulator off and simply walks as
// before. A chain deeper than `INHERIT_MAX_HOPS` is not recorded at all.
//
// The plain-shape requirement is also what makes the `BufferTable` sidecar
// irrelevant here: a table entry is only ever created for an object whose
// shape name is `ArrayBuffer`/`SharedArrayBuffer` (the sole writer is
// `vm_alloc_buffer_max`), which is not a recorded shape family.

/// Longest chain (receiver + prototype hops) a verdict may record.
const INHERIT_MAX_HOPS: usize = 10;
/// Direct-mapped bucket count (a power of two so the index is a mask).
const INHERIT_CACHE_BUCKETS: usize = 128;
/// Ways per bucket: a monomorphic site keeps its entry across a second shape.
const INHERIT_CACHE_WAYS: usize = 2;
const INHERIT_CACHE_ENTRIES: usize = INHERIT_CACHE_BUCKETS * INHERIT_CACHE_WAYS;
/// Largest guest key stored inline; a longer key is simply never cached.
const INHERIT_KEY_INLINE: usize = 24;
/// `slot` value meaning "the walk proved this chain has no holder".
const INHERIT_SLOT_ABSENT: u16 = u16::MAX;

#[derive(Clone, Copy)]
struct InheritEntry {
    heap_id: u64,
    /// Receiver's IMMUTABLE shape id. Part of the probe key only: the verdict
    /// is a function of the (live-verified) shape chain plus the live slot
    /// value, never of the receiver's identity, so two objects of one shape
    /// share an entry. Every hit still re-walks the live chain and compares
    /// each hop's shape id, so a foreign or stale entry can only cost a walk,
    /// never answer with another receiver's value.
    recv_shape: u32,
    key_len: u8,
    hops: u8,
    slot: u16,
    chain: [u32; INHERIT_MAX_HOPS],
    key: [u8; INHERIT_KEY_INLINE],
}

impl InheritEntry {
    #[inline]
    fn key_bytes(&self) -> &[u8] {
        &self.key[..self.key_len as usize]
    }
    #[inline]
    fn matches(&self, heap_id: u64, recv_shape: u32, key: &[u8]) -> bool {
        self.heap_id == heap_id
            && self.recv_shape == recv_shape
            && self.key_len as usize == key.len()
            && crate::vm::ops_objects::inline_bytes_eq(self.key_bytes(), key)
    }
}

/// Borrow the entry inside an `INHERIT_CACHE` way without copying it.
///
/// `Cell::get()` materialises the whole ~88-byte `InheritEntry` on the stack on
/// every inherited read; the lookup only inspects fields, so a borrowed read
/// through the cell's pointer answers the same guard with direct loads.
#[inline]
fn inherit_way_ref(
    cell: &std::cell::Cell<Option<InheritEntry>>,
) -> Option<&InheritEntry> {
    // SAFETY: `INHERIT_CACHE` is a thread-local written only on this thread,
    // and no write happens while the returned reference is live (the lookup
    // only reads the heap; `inherit_cache_store` runs in a later call).
    // `InheritEntry` is `Copy` with no drop glue, so the `Option` is always a
    // fully initialised value, never a partially written one.
    unsafe { (&*cell.as_ptr()).as_ref() }
}

thread_local! {
    /// Verdicts of completed inherited walks. `const`-initialised `Cell`s
    /// (no lazy-init, no borrow flag) because the probe runs once per
    /// inherited property read.
    static INHERIT_CACHE: [std::cell::Cell<Option<InheritEntry>>; INHERIT_CACHE_ENTRIES] =
        const { [const { std::cell::Cell::new(None) }; INHERIT_CACHE_ENTRIES] };
}

/// `JX_INHERIT_IC=0` turns the verdict cache off (it is on by default), so a
/// single binary measures both arms. Read once: the hot path only touches a
/// cached `bool`.
#[inline]
fn inherit_cache_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("JX_INHERIT_IC").ok().as_deref(),
            Some("0" | "off" | "OFF" | "false" | "no")
        )
    })
}

/// `JX_INHERIT_PRECHECK=0` turns off the precheck hoist that answers a
/// repeated plain inherited read from the verdict cache before materialising a
/// `PropKey` (it is on by default), so a single binary measures both arms.
/// Off restores the exact original path: `memoized_prop_key` first, then the
/// walk's own verdict-cache probe.
#[inline]
fn inherit_precheck_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("JX_INHERIT_PRECHECK").ok().as_deref(),
            Some("0" | "off" | "OFF" | "false" | "no")
        )
    })
}

#[inline]
fn inherit_bucket(heap_id: u64, recv_shape: u32, key: &[u8]) -> usize {
    let mut h = (heap_id as usize).wrapping_mul(0x9e3779b1)
        ^ (recv_shape as usize).wrapping_mul(0x85ebca6b)
        ^ key.len().wrapping_mul(0xc2b2ae35)
        ^ (key.first().copied().unwrap_or(0) as usize).wrapping_mul(0x27d4eb2f)
        ^ (key.last().copied().unwrap_or(0) as usize).wrapping_mul(0x165667b1);
    h ^= h >> 15;
    h & (INHERIT_CACHE_BUCKETS - 1)
}

/// Is `shape` (with object header word `hflags`) a hop this cache may record?
/// Exactly the families the baseline lane calls plain-ordinary: no header
/// word, no shape flags, name `Object` or `shape+*`, and no leading `«`
/// marker field (which excludes string-exotic `«prim»` records, `«idx:»`
/// dense objects, environment records and the `«m»`/`«get»`/`«set»` slots).
#[inline]
fn inherit_plain_hop(shape: &crate::runtime::value::Shape, hflags: u16) -> bool {
    if hflags != 0 || shape.flags != 0 {
        return false;
    }
    let name = shape.name.as_bytes();
    let plain = match name.first() {
        Some(b'O') => name == b"Object",
        Some(b's') => name.starts_with(b"shape+"),
        _ => false,
    };
    plain && !shape.field_names.first().is_some_and(|f| f.starts_with('«'))
}

// ---------------------------------------------------------------------------
// Accessor verdict cache (`o.x` where `x` resolves to a `«get»x` accessor)
// ---------------------------------------------------------------------------
//
// A repeated `o.x` that resolves to an accessor used to re-run the whole
// generic walk — every hop's shape resolution, the exotic-receiver branches,
// the `«m»`/`«get»`/`«set»` slot probes and the synthesized-builtin table —
// only to hand the caller the same getter closure it handed it the iteration
// before. This cache memorises that resolution: the exact hop chain (by
// immutable shape id) plus the holder's `«get»` slot.
//
// It stores shape metadata only — never a value, handle or address — and every
// hit re-walks the LIVE chain (each hop must still carry the recorded shape id
// and a clean object header word) and reads the holder's slot from the live
// heap, so there is nothing to invalidate:
//
//  * a prototype mutation changes a link this probe follows live, so the next
//    hop's object — and hence its shape id — must still match or the entry is
//    discarded;
//  * adding, deleting or redefining a property on any hop interns a new shape
//    id for that hop, so the recorded id no longer matches;
//  * a replaced getter is observed, because the slot is read live;
//  * a Proxy anywhere in the chain carries `PROXY_INSTANCE` in its object
//    header word, so the entry could never have been recorded and cannot be
//    revalidated for one.
//
// Recording is fail-closed. A verdict is stored only when every hop was an
// ordinary object (object header word 0, no shape flags, and no
// array/typed-array/view/buffer/namespace/string-exotic/class hop) and the
// terminal `«get»` slot holds a GUEST closure. A builtin accessor
// (`Map.prototype.size`, the `ThrowTypeError` poison, the `%TypedArray%`
// accessors) keeps the generic walk, which owns its exact rule, and so does a
// `«get»` slot holding a non-callable (which shadows the inherited property
// with `undefined`).

/// Longest chain (receiver + prototype hops) an accessor verdict may record.
const ACCESSOR_MAX_HOPS: usize = 4;
/// Direct-mapped bucket count (a power of two so the index is a mask).
const ACCESSOR_CACHE_BUCKETS: usize = 256;
/// Ways per bucket: a monomorphic site keeps its entry across a second shape.
const ACCESSOR_CACHE_WAYS: usize = 2;
const ACCESSOR_CACHE_ENTRIES: usize = ACCESSOR_CACHE_BUCKETS * ACCESSOR_CACHE_WAYS;
/// Largest guest key stored inline; a longer key is simply never cached.
const ACCESSOR_KEY_INLINE: usize = 24;

#[derive(Clone, Copy)]
struct AccessorEntry {
    heap_id: u64,
    /// Receiver's IMMUTABLE shape id: part of the probe key only. The verdict
    /// is a function of the (live-verified) shape chain plus the live slot
    /// value, never of the receiver's identity, so every object of one shape
    /// shares an entry and a foreign or stale entry can only cost a walk.
    recv_shape: u32,
    key_len: u8,
    hops: u8,
    slot: u16,
    /// The folded getter's function index when its entire body is
    /// `return this.<key>`; `u32::MAX` when the getter must be invoked.
    fold_func: u32,
    /// The receiver's own-data slot for that `<key>`, valid for `recv_shape`.
    fold_slot: u16,
    chain: [u32; ACCESSOR_MAX_HOPS],
    key: [u8; ACCESSOR_KEY_INLINE],
}

impl AccessorEntry {
    #[inline]
    fn key_bytes(&self) -> &[u8] {
        &self.key[..self.key_len as usize]
    }
    #[inline]
    fn matches(&self, heap_id: u64, recv_shape: u32, key: &[u8]) -> bool {
        self.heap_id == heap_id
            && self.recv_shape == recv_shape
            && self.key_len as usize == key.len()
            && crate::vm::ops_objects::inline_bytes_eq(self.key_bytes(), key)
    }
}

/// What a completed accessor resolution answers a read.
enum AccessorHit {
    /// Invoke this getter with the receiver as `this`.
    Getter(Value),
    /// The getter's entire body is `return this.<key>` and the receiver holds
    /// `<key>` as a plain own data field, so that live field IS the getter's
    /// result: no frame, no call, and nothing observable is skipped.
    Value(Value),
}

impl AccessorHit {
    /// The outcome this verdict answers, with `recv` as the getter's `this`.
    fn into_outcome(self, recv: &Value) -> PropOutcome {
        match self {
            Self::Getter(f) => PropOutcome::Getter(f, recv.clone()),
            Self::Value(v) => PropOutcome::Value(v),
        }
    }
}

thread_local! {
    /// Verdicts of completed accessor resolutions. `const`-initialised
    /// `Cell`s (no lazy-init, no borrow flag) because the probe runs once per
    /// property read.
    static ACCESSOR_CACHE: [std::cell::Cell<Option<AccessorEntry>>; ACCESSOR_CACHE_ENTRIES] =
        const { [const { std::cell::Cell::new(None) }; ACCESSOR_CACHE_ENTRIES] };
}

/// `JX_ACCESSOR_IC=0` turns the accessor verdict cache off (it is on by
/// default), so a single binary measures both arms. Read once: the hot path
/// only touches a cached `bool`.
#[inline]
fn accessor_cache_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("JX_ACCESSOR_IC").ok().as_deref(),
            Some("0" | "off" | "OFF" | "false" | "no")
        )
    })
}

#[derive(Clone)]
struct CtorEntry {
    name: String,
    constructible: bool,
}

/// Mix a builtin name into a direct-mapped bucket. The name is always
/// re-compared in full on a hit, so this only has to spread well.
#[inline]
fn ctor_bucket(name: &str) -> usize {
    let bytes = name.as_bytes();
    ((bytes.len()).wrapping_mul(0x9e3779b1)
        ^ (bytes.first().copied().unwrap_or(0) as usize).wrapping_mul(0x85ebca6b)
        ^ (bytes.last().copied().unwrap_or(0) as usize).wrapping_mul(0xc2b2ae35))
        & (CONSTRUCTIBLE_BUCKETS - 1)
}

/// Outcome of a property lookup that may hit an accessor (`«get»<key>` slot).
pub enum PropOutcome {
    /// Plain value found (or undefined).
    Value(Value),
    /// A getter closure to invoke with `this` = the receiver.
    Getter(Value, Value),
}

/// Outcome of a property write that may hit an accessor (`«set»<key>` slot).
pub enum SetOutcome {
    /// Write completed (or silently ignored, sloppy getter-only accessor).
    Done(bool),
    /// A setter closure to invoke with (value), `this` = the receiver.
    Setter(Value, Value, Value),
}

/// ES `IsCallable` for the value kinds the VM can call: a bytecode closure, a
/// builtin method, or a heap object carrying the closure shape flag.
fn tpk_is_callable(interp: &Interpreter, f: &Value) -> bool {
    matches!(f, Value::Closure { .. } | Value::BuiltinMethod { .. })
        || matches!(f, Value::Object(o) if is_closure(&interp.heap, *o))
}

/// Constructible builtin constructor names (mirrors the reference
/// `is_constructible_builtin`).
pub fn is_constructible_builtin(m: &str) -> bool {
    let bucket = ctor_bucket(m);
    let hit = CONSTRUCTIBLE_CACHE.with(|cell| {
        let cache = cell.borrow();
        let entry = &cache[bucket];
        (entry.name.as_str() == m).then_some(entry.constructible)
    });
    if let Some(v) = hit {
        return v;
    }
    let v = is_constructible_builtin_uncached(m);
    CONSTRUCTIBLE_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        let entry = &mut cache[bucket];
        entry.name.clear();
        entry.name.push_str(m);
        entry.constructible = v;
    });
    v
}

fn is_constructible_builtin_uncached(m: &str) -> bool {
    // The Realm tag is provenance, not part of a constructor's ECMAScript
    // name. IsConstructor must give the same answer for a native intrinsic
    // from another realm as for its untagged primary-realm counterpart.
    let m=crate::vm::realms::split_realm_builtin(m)
        .map_or(m,|(_,base)|base);
    if m.starts_with("Intl.") && crate::vm::intl_support::is_intl_constructor(m) {return true;}
    if matches!(m, "Temporal.PlainDate" | "Temporal.PlainTime" | "Temporal.PlainDateTime" | "Temporal.PlainYearMonth" | "Temporal.PlainMonthDay" | "Temporal.Instant" | "Temporal.Duration" | "Temporal.ZonedDateTime") { return true; }
    matches!(
        m,
        "Object" | "Array" | "Function" | "String" | "Number" | "Boolean" | "Date" | "RegExp"
            | "Map" | "Set" | "WeakMap" | "WeakSet" | "WeakRef" | "FinalizationRegistry" | "Iterator" | "Promise" | "DisposableStack" | "AsyncDisposableStack" | "Proxy" | "ArrayBuffer" | "SharedArrayBuffer" | "DataView"
            // Function kinds (ES 25.2 / 26.7 / 27.7): each is a real
            // constructor, so `class X extends GeneratorFunction` and
            // `new GeneratorFunction(…)` must construct, not refuse.
            | "GeneratorFunction" | "AsyncGeneratorFunction" | "AsyncFunction"
            // `%TypedArray%` is abstract — CALLING or `new`-ing it throws —
            // but it still has a [[Construct]] internal method, so
            // IsConstructor(%TypedArray%) is true and
            // `class X extends Object.getPrototypeOf(Uint8Array)` is legal
            // (node accepts it; the TypeError surfaces at `super()`).
            | "TypedArray"
    ) || is_typed_array_name(m)
}

/// The source prefix of a function-kind constructor name (ES 19.2.1.1,
/// 25.2.1.1, 26.7.1.1, 27.7.1.1), or None for any other builtin.
pub fn function_kind_prefix(m: &str) -> Option<&'static str> {
    match m {
        "Function" => Some("function"),
        "GeneratorFunction" => Some("function*"),
        "AsyncFunction" => Some("async function"),
        "AsyncGeneratorFunction" => Some("async function*"),
        _ => None,
    }
}

/// Does this heap object carry an own `prototype` data property? Arrow
/// functions and method-shorthand closures do not (they are not
/// constructors), and neither do bound functions — so
/// `class C extends () => {}` and `class C extends f.bind(null)` must stay
/// TypeErrors, as in node.
///
/// The FIELD's presence is the IsConstructor test, not its current value:
/// `vm_closure_env` omits the property entirely for arrows/methods/async
/// functions, while every constructor-kind function is created with it.
/// ES IsConstructor never consults the value, so a user assignment of
/// `F.prototype = null` (legal, and used by test262 to force
/// intrinsicDefaultProto) must NOT make `F` non-constructible.
fn closure_has_prototype(heap: &crate::reference::interpreter::Heap, o: ObjectRef) -> bool {
    let Ok(h) = crate::vm::helpers::heap_get(heap, o) else {
        return false;
    };
    let Some(shape) = heap.get_shape(h.shape_id) else {
        return false;
    };
    shape.field_names.iter().any(|f| f == "prototype")
}

/// Is `v` callable/constructible for `extends` / `instanceof` purposes
/// (mirrors the reference's constructible check in eval_class).
///
/// Function values are heap objects carrying `FLAG_CLOSURE` (see
/// `vm_closure_env`) — an ordinary `function(){}` is a valid superclass
/// (`class C extends function(){}` works in node). Every non-class
/// superclass must carry an own `prototype` object: arrows and
/// method-shorthand closures do not, and neither do bound functions
/// (`class C extends (() => {})` / `… .bind(null)` are TypeErrors in node).
pub(crate) fn is_constructible_value(heap: &crate::reference::interpreter::Heap, v: &Value) -> bool {
    match v {
        Value::Object(o) => {
            !crate::vm::helpers::is_proxy_revoker(heap,*o) &&
                (crate::vm::helpers::heap_get(heap,*o).ok().is_some_and(crate::runtime::object::is_proxy_constructible)
                 || is_class(heap,*o) || closure_has_prototype(heap,*o))
        }
        Value::Closure { .. } => true,
        Value::BuiltinMethod { method, .. } => {
            is_constructible_builtin(method)
                || crate::vm::helpers::is_error_ctor(method)
                || method == "Symbol"
                // `Symbol` and `BigInt` have a [[Construct]] internal method
                // even though CALLING them throws: ES allows
                // `class X extends Symbol {}` and `class X extends BigInt {}`
                // (the TypeError surfaces at `super()`, not at class
                // definition), so heritage validation must accept them.
                || method == "BigInt"
        }
        _ => false,
    }
}

/// A parked collection callback on the ordinary verified VM call stack.
#[derive(Debug,Clone)]
pub enum CollectionCallback {
    ForEach { receiver:Value, callback:Value, this_arg:Value, cursor:usize },
    ComputedInsert { receiver:Value, key:Value },
    IteratorFrom { original:Value, iter:Value, phase:u8 },
    IteratorWork(crate::vm::ops_iterator_helpers::IteratorWorkState),
    SetAlgebra(crate::vm::ops_set_algebra::SetAlgebraState),
    IteratorConcat(crate::vm::ops_iterator_helpers::IteratorConcatStartState),
    Zip(crate::vm::ops_zip::ZipState),
    GroupBy(crate::vm::ops_group_by::GroupByState),
    CollectionCtor(crate::vm::ops_collection_ctor::CollectionCtorState),
    /// One `ArrayIterator.next` step over a Proxy `[[IteratedArrayLike]]`
    /// waiting for a `get` trap (see `ops_iter::ArrayIterStep`).
    ArrayIterStep(crate::vm::ops_iter::ArrayIterStep),
    ArrayForEach(crate::vm::ops_arrays::ArrayForEachState),
    ArraySearch(crate::vm::ops_arrays::ArraySearchState),
    ArraySort(crate::vm::ops_arrays::ArraySortState),
    ArrayJoin(crate::vm::ops_arrays::ArrayJoinState),
    ArraySlice(crate::vm::ops_arrays::ArraySliceState),
    ArrayCopyWithin(crate::vm::ops_arrays::ArrayCopyWithinState),
    /// One observable step of `push`/`pop`/`shift`/`unshift`/`reverse` over a
    /// Proxy-observable receiver (see `ops_arrays::ArrayMutationState`).
    ArrayMutation(crate::vm::ops_arrays::ArrayMutationState),
}

/// ECMAScript IsConstructor differs from class heritage validation:
/// bound functions have no own prototype, but can remain constructors
/// when their underlying target is constructible. Inspect only existing
/// canonical bound-function slots; never invoke guest code or AST execution.
pub(crate) fn is_constructor_value(heap:&crate::reference::interpreter::Heap,v:&Value)->bool{
    let mut target=v.clone();
    for _ in 0..64{
        let Value::Object(o)=&target else{return is_constructible_value(heap,&target)};
        if !crate::vm::helpers::has_bound_function_fields(heap,*o){
            return is_constructible_value(heap,&target);
        }
        let Ok(h)=heap_get(heap,*o) else{return false};
        let Some(next)=h.fields.first() else{return false};
        target=next.clone();
    }
    false
}

// ---------------------------------------------------------------------------
// Map / Set key index — O(1) expected SameValueZero membership
// ---------------------------------------------------------------------------
//
// `Map.prototype.get/set/has/delete` and `Set.prototype.add/has/delete` used
// to answer every membership question with a linear SameValueZero scan of the
// `«entries»` array, so building an n-entry collection was O(n^2) (`map_find`
// measured 83% of a 20k-entry build). The index below answers the same
// question in O(1) expected time for hashable keys.
//
// What makes the acceleration observationally invisible:
//
//   * The index stores POSITIONS into the entries array — never a `Value`,
//     handle or address — so it needs no GC roots, holds nothing across a
//     safepoint and stays valid across allocation and moving compaction
//     (positions are array slots, not object identities).
//   * The entries array remains the single source of truth for insertion
//     order: `size`, iteration, `forEach`, `keys`/`values`/`entries` and the
//     iterators never consult the index.
//   * The index is consulted only when it is PROVEN complete for the entries
//     array being searched. The collection carries a unique `«indexId»` slot
//     and the cached index records the entries length it covers. Any append
//     the index did not observe changes that length and invalidates it; any
//     other collection carries a different id, and ids are never reused, so a
//     stale entry can never answer for a different Map.
//   * Every key class the engine can hash exactly is indexed: primitives via
//     `key_hash`, object keys via their relocation-safe identity hash and
//     BigInt primitives via their digits string (both in `coll_hash_heap`).
//     Only bound builtin methods (and an object whose identity hash is
//     unavailable) fall back to the linear SameValueZero scan — fail-closed.
//     Object keys additionally get a handle-identity HINT bucket (see below)
//     whose miss is never authoritative, so the scan above stays the floor
//     for them.
//   * A `WeakMap`/`WeakSet` uses the same index, gated on the weak-storage
//     generation ([`weak_storage_epoch`]): the ephemeron sweep removes a dead
//     entry by tombstoning it in place, which leaves the entries array's
//     LENGTH unchanged, so the length check alone cannot see it and the
//     generation bump is what makes an index built before a sweep untrusted.
//     Until the first sweep the entries are exactly the array the index was
//     built from, so the same completeness proof applies (a weak key is an
//     object/non-registered symbol/closure/method identity — all hashable
//     exactly, and equal keys are always of one class).
//   * Every index hit is re-confirmed with full SameValueZero against the key
//     actually stored at that position, so a bucket collision can cost time
//     but can never change an answer.

/// Below this many entries a linear scan beats a cache probe plus hashing.
const MAP_INDEX_MIN_ENTRIES: usize = 16;
/// Capacity of the direct-mapped index cache (a power of two so the lookup is
/// a mask). One slot per live index, and a slot collision only costs the
/// evicted collection one rebuild on its next lookup, so this is a pure
/// speed/memory knob: `«indexId»`s are handed out sequentially, which spreads
/// consecutive collections over distinct slots.
const MAP_INDEX_SLOTS: usize = 4096;

/// `JX_MAP_INDEX=0` turns the acceleration off. The linear SameValueZero scan
/// is the correctness floor, so the switch can only change speed; it exists so
/// an A/B can be run inside one binary (no cross-binary tree drift) and so a
/// pathological workload has a fallback that needs no rebuild. Resolved once
/// per process: the hot path pays one relaxed load.
static MAP_INDEX_ENABLED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);

#[inline]
fn map_index_enabled() -> bool {
    use std::sync::atomic::Ordering;
    match MAP_INDEX_ENABLED.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var_os("JX_MAP_INDEX").map_or(true, |v| v != "0");
            MAP_INDEX_ENABLED.store(on as u8, Ordering::Relaxed);
            on
        }
    }
}

// ---------------------------------------------------------------------------
// Object-key identity acceleration (Map/Set `get`/`has`/`set`/`delete`)
// ---------------------------------------------------------------------------
//
// `key_hash` deliberately answers `None` for object keys, so an object-keyed
// Map/Set fell back to the linear SameValueZero scan for BOTH tiers: a
// `Map<object, V>` cache with 4 000 keys paid a full 4 000-entry scan per
// lookup (`m.get(k)` grew linearly with the key count while the same loop with
// string keys stayed flat).
//
// Two observations make that recoverable without touching the semantics:
//
//   * SameValueZero is *identity* for `Value::Object` handles: `same_value`
//     compares `ObjectRef`s, so an entry whose stored key is the very same
//     handle as the probe key matches — no heap resolution needed. Only two
//     DISTINCT handles can still be equal (BigInt wrappers compare digits),
//     and those keep the full heap-aware comparison.
//   * An object's handle is a usable bucket *hint*: equal handles always hash
//     equal. A hint can therefore accelerate the search but must never decide
//     absence — `same_value_heap` also equates distinct BigInt wrappers, and a
//     handle may be recycled after the object dies. So an identity bucket MISS
//     always falls through to the SameValueZero scan, while a HIT is
//     re-confirmed against the key actually stored at that position.
//
// Both arms are pure speed: the entries array stays the source of truth for
// order and size, every hit is verified, and every identity miss is still
// answered by the exact linear relation. `JX_MAP_IDX` selects the arm inside
// one binary (`0` = off, `1` = identity compare in the scan, `2` = also the
// identity hint index; default `2`).
static MAP_IDENTITY_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);

/// `0` = do not use object-handle identity at all, `1` = identity compare in
/// the linear scan, `2` = also bucket object keys in the key index.
#[inline]
fn map_identity_mode() -> u8 {
    use std::sync::atomic::Ordering;
    match MAP_IDENTITY_MODE.load(Ordering::Relaxed) {
        u8::MAX => {
            let m = match std::env::var("JX_MAP_IDX").ok().as_deref() {
                Some("0" | "off" | "OFF" | "false" | "no") => 0,
                Some("1") => 1,
                _ => 2,
            };
            MAP_IDENTITY_MODE.store(m, Ordering::Relaxed);
            m
        }
        m => m,
    }
}

/// Bucket hint for an object key: the handle's identity. `None` for every
/// non-object value (those are covered by `key_hash`).
#[inline]
fn object_key_hash(v: &Value) -> Option<u64> {
    match v {
        Value::Object(o) => Some(crate::vm::ops_set_algebra::coll_mix(
            (o.0 as u64) ^ 0x9e37_79b9_7f4a_7c15,
        )),
        _ => None,
    }
}

/// Position that marks a slot orphaned by [`MapKeyIndex::unlink`]: it is not in
/// any bucket chain, so no probe can reach it and [`MapKeyIndex::regrow`] must
/// not relink it. `u32::MAX` is never a real entries position (an entries array
/// that long cannot exist — `map_find` requires `len <= u32::MAX`).
const DEAD_POS: u32 = u32::MAX;

/// Open-chain bucket table of entries-array positions keyed by the mixed
/// `key_hash`. Flat (bucket heads plus one slot array) rather than a `Vec` per
/// bucket, so a large Map does not pay an allocation per bucket.
#[derive(Debug, Default)]
struct MapKeyIndex {
    /// Bucket heads: slot index + 1; 0 means empty. Length is a power of two.
    heads: Vec<u32>,
    /// `(hash, entries position, next slot + 1)`.
    slots: Vec<(u64, u32, u32)>,
}

impl MapKeyIndex {
    fn with_capacity(n: usize) -> Self {
        let buckets = n.saturating_mul(2).max(8).next_power_of_two();
        Self { heads: vec![0; buckets], slots: Vec::with_capacity(n) }
    }

    /// First slot of `h`'s bucket (0 = empty).
    #[inline]
    fn bucket(&self, h: u64) -> u32 {
        if self.heads.is_empty() {
            return 0;
        }
        self.heads[(h as usize) & (self.heads.len() - 1)]
    }

    /// `(hash, position, next)` of a slot cursor; `None` ends the chain.
    /// A slot orphaned by [`Self::unlink`] is never reachable from a bucket
    /// head, so the chain only ever walks live positions.
    #[inline]
    fn slot(&self, cursor: u32) -> Option<(u64, u32, u32)> {
        if cursor == 0 {
            return None;
        }
        self.slots.get((cursor - 1) as usize).copied()
    }

    /// Unlink the slot that records entries position `pos` in `h`'s bucket,
    /// returning `true` when it was found.
    ///
    /// `delete` leaves a TOMBSTONE at `pos` and keeps the array length, so the
    /// index must forget the position itself: a slot left in the chain would
    /// be visited by every later probe of that key. That is not a slow path,
    /// it is quadratic — `s.delete(k); s.add(k)` in a loop leaves one dead
    /// slot per cycle, so the chain for `k`'s bucket grows with the iteration
    /// count and every lookup walks it (`perf`: 87.9% of the whole program in
    /// `map_index_probe` at 80 000 cycles, cost growing with N).
    ///
    /// Positions are untouched: the other slots keep their `next` links and
    /// the entries array keeps its insertion order. Only this key's slot
    /// leaves the chain, which is exactly the live-key set. The orphaned slot
    /// is marked [`DEAD_POS`] so [`Self::regrow`] does not resurrect it and
    /// [`Self::slot`] can skip it without a heap read.
    fn unlink(&mut self, h: u64, pos: u32) -> bool {
        if self.heads.is_empty() {
            return false;
        }
        let b = (h as usize) & (self.heads.len() - 1);
        let mut prev: u32 = 0;
        let mut cursor = self.heads[b];
        while cursor != 0 {
            let i = (cursor - 1) as usize;
            let (eh, epos, next) = self.slots[i];
            if eh == h && epos == pos {
                if prev == 0 {
                    self.heads[b] = next;
                } else {
                    self.slots[(prev - 1) as usize].2 = next;
                }
                self.slots[i].1 = DEAD_POS;
                return true;
            }
            prev = cursor;
            cursor = next;
        }
        false
    }

    /// Record that `pos` holds a key with hash `h`. The caller must have
    /// established that no SameValueZero-equal key is already present, so the
    /// bucket never needs to be searched before an insert.
    fn insert(&mut self, h: u64, pos: u32) {
        if self.heads.is_empty() {
            self.heads = vec![0; 8];
        }
        let slot = self.slots.len() as u32;
        let b = (h as usize) & (self.heads.len() - 1);
        let head = self.heads[b];
        self.slots.push((h, pos, head));
        self.heads[b] = slot + 1;
        // Keep the average chain short (load factor 2) without moving slots.
        if self.slots.len() > self.heads.len().saturating_mul(2) {
            self.regrow();
        }
    }

    /// Widen the bucket array and relink every LIVE slot; positions are
    /// untouched. A slot unlinked by [`Self::unlink`] stays out of every chain.
    fn regrow(&mut self) {
        let want = self.slots.len().saturating_mul(2).max(8).next_power_of_two();
        self.heads = vec![0; want];
        let mask = want - 1;
        for i in 0..self.slots.len() {
            if self.slots[i].1 == DEAD_POS {
                continue;
            }
            let b = (self.slots[i].0 as usize) & mask;
            self.slots[i].2 = self.heads[b];
            self.heads[b] = i as u32 + 1;
        }
    }
}

/// One cached index plus the state that proves it is still complete.
struct MapIndexEntry {
    /// The `«indexId»` this index was installed under. Stored so a
    /// direct-mapped slot collision (a DIFFERENT collection hashing to the same
    /// cache slot) is detected on the spot instead of being read as this
    /// collection's index.
    id: u64,
    /// Entries-array length this index covers. Any other length means the
    /// entries array changed in a way the index did not observe: rebuild.
    len: usize,
    /// Tombstones recorded since the build. A rebuild bounds the dead-slot
    /// growth that delete/re-add cycles would otherwise leak.
    dead: usize,
    /// Weak-storage generation at build/extend time (see [`weak_storage_epoch`]).
    ///
    /// A WeakMap/WeakSet index is trusted only while this still matches the
    /// current generation. The ephemeron sweep removes dead entries by writing
    /// a tombstone into the entry's OWN position, so the entries array's length
    /// is unchanged and the `len` staleness test above cannot see it: the
    /// generation is the explicit invalidation signal for exactly that case.
    /// Ignored for `Map`/`Set`, whose entries only ever change through the VM
    /// methods that maintain the index (`set`/`add`/`delete`/`clear`).
    epoch: u64,
    idx: MapKeyIndex,
}

/// All live indexes, direct-mapped by `«indexId»`.
///
/// This used to be an `FxHashMap<u64, MapIndexEntry>`, and the map probe was
/// the single largest component of a `Set.prototype.has` that the index was
/// supposed to accelerate: `perf` put `map_index_probe` at 8% of the whole
/// program, most of it in the hashbrown group probe (`pcmpeqd`/`pmovmskb`
/// control-byte scan) plus a `RefCell` borrow flag write, i.e. ~30 ns of pure
/// lookup machinery in front of a bucket read that costs a few nanoseconds.
/// A direct-mapped array answers the same question with one mask, one load and
/// one `id` compare, allocates nothing, and needs no borrow flag.
///
/// Collisions are handled by replacement, which is always SOUND: an evicted
/// index is simply rebuilt from its entries array the next time that
/// collection is probed (`MapProbe::NoIndex`), and ids are handed out
/// sequentially so consecutive collections occupy consecutive slots.
struct MapIndexCache {
    slots: [Option<Box<MapIndexEntry>>; MAP_INDEX_SLOTS],
}

impl Default for MapIndexCache {
    fn default() -> Self {
        Self { slots: [const { None }; MAP_INDEX_SLOTS] }
    }
}

impl MapIndexCache {
    /// Cache slot of `id`. Ids are sequential, so this spreads live indexes
    /// evenly and never hashes on the hot path.
    #[inline]
    fn slot_of(id: u64) -> usize {
        (id as usize) & (MAP_INDEX_SLOTS - 1)
    }

    /// The index installed under `id`, or `None` when this collection has none
    /// (never built, released, or displaced by a collision).
    #[inline]
    fn get(&self, id: u64) -> Option<&MapIndexEntry> {
        match &self.slots[Self::slot_of(id)] {
            Some(entry) if entry.id == id => Some(entry),
            _ => None,
        }
    }

    #[inline]
    fn get_mut(&mut self, id: u64) -> Option<&mut MapIndexEntry> {
        match &mut self.slots[Self::slot_of(id)] {
            Some(entry) if entry.id == id => Some(entry),
            _ => None,
        }
    }

    /// Install a freshly built index in `id`'s slot, displacing whatever was
    /// there. Dropping an index is always sound: it is rebuilt from its
    /// entries array on demand.
    fn install(&mut self, id: u64, len: usize, idx: MapKeyIndex, epoch: u64) {
        self.slots[Self::slot_of(id)] = Some(Box::new(MapIndexEntry {
            id,
            len,
            dead: 0,
            epoch,
            idx,
        }));
    }

    fn remove(&mut self, id: u64) {
        let slot = Self::slot_of(id);
        if matches!(&self.slots[slot], Some(entry) if entry.id == id) {
            self.slots[slot] = None;
        }
    }
}

thread_local! {
    /// Indexes keyed by the collection's unique `«indexId»`. Holds positions
    /// only — no `Value`, handle or address — so a moving collection cannot
    /// stale one and it is not a GC root.
    static MAP_INDEXES: std::cell::RefCell<MapIndexCache> =
        std::cell::RefCell::new(MapIndexCache::default());
    /// Monotonic `«indexId»` source. Never reused, so an id read from a live
    /// collection always names exactly the index built for that collection.
    static MAP_INDEX_NEXT_ID: std::cell::Cell<u64> = const { std::cell::Cell::new(1) };
    /// Weak-storage generation ([`weak_storage_epoch`]). Bumped by the GC's
    /// ephemeron sweep whenever it removes entries from any weak collection.
    static WEAK_STORAGE_EPOCH: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Current weak-storage generation.
///
/// A WeakMap/WeakSet key index is built from the live entries array and is
/// trusted only while this value is unchanged. The collector is the one writer
/// of weak entries that is invisible to the array's LENGTH: `sweep_weak_storage`
/// (`vm::helpers`) tombstones a dead entry in its own slot, so a sweep can
/// remove any number of entries and leave `len` — and every other position —
/// exactly as the index recorded them. Positions alone therefore cannot
/// describe a swept array, and the generation is what makes the staleness
/// observable: a probe whose index predates the latest sweep is a miss for the
/// index (rebuild) and never an answer.
#[inline]
fn weak_storage_epoch() -> u64 {
    WEAK_STORAGE_EPOCH.with(|c| c.get())
}

/// Called by the collector after it tombstones dead entries of one or more
/// weak collections. Every weak key index built before this point describes an
/// entries array that no longer exists, so all of them are stale; `Map`/`Set`
/// indexes are unaffected and are not checked against this generation.
pub(crate) fn note_weak_storage_changed() {
    WEAK_STORAGE_EPOCH.with(|c| c.set(c.get().wrapping_add(1)));
}

/// Outcome of one index probe.
enum MapProbe {
    /// The key is stored at this entries position. Always re-confirmed with
    /// SameValueZero against the key actually stored there.
    Hit(usize),
    /// No entry in `h`'s bucket is SameValueZero-equal to the key. For an
    /// **exact** hash (`coll_hash`) this proves absence, because an equal key
    /// always hashes equal and therefore always shares the bucket. For the
    /// object **identity hint** it proves nothing: distinct BigInt wrappers
    /// are equal, and a handle can be recycled — the caller must treat it as
    /// "not found here" and fall back to the SameValueZero scan.
    Miss,
    /// No trustworthy index: build one, or fall back to the linear scan.
    NoIndex,
}

/// The two own-slot names the `instanceof` fast path must recognise — the
/// canonical `F[Symbol.hasInstance]` spelling (`@@symbol:<id>`) and
/// `prototype` — with their `field_name_hash` values, built once.
///
/// The engine spells a symbol-keyed own property `@@symbol:<id>` and
/// `Symbol.hasInstance` is a well-known symbol with a fixed id, so the key is a
/// constant after the first call: a shape can be tested against it without
/// formatting (or allocating) a key per evaluation. `None` means the spelling
/// is unreachable, which fails that path closed.
struct PlainFunctionNames {
    has_instance: String,
    has_instance_hash: u32,
    prototype_hash: u32,
}

fn plain_function_names() -> Option<&'static PlainFunctionNames> {
    static NAMES: std::sync::OnceLock<Option<PlainFunctionNames>> = std::sync::OnceLock::new();
    NAMES
        .get_or_init(|| {
            let id = crate::runtime::symbol::well_known_symbol("hasInstance")?;
            let has_instance = format!("@@symbol:{id}");
            Some(PlainFunctionNames {
                has_instance_hash: crate::runtime::value::field_name_hash(&has_instance),
                prototype_hash: crate::runtime::value::field_name_hash("prototype"),
                has_instance,
            })
        })
        .as_ref()
}

thread_local! {
    /// One `instanceof` answer computed by
    /// [`Interpreter::instanceof_plain_function_fast`] and waiting to be
    /// delivered by the very next [`Interpreter::vm_instance_of`] call.
    ///
    /// The dispatch arm evaluates one operator through three consecutive calls
    /// — `vm_instance_of_handler`, `vm_instanceof_proto_getter`,
    /// `vm_instance_of` — and only the last one ends in the arm's own
    /// `set_reg_step`, which is what keeps the decoded epoch running. Answering
    /// from the handler instead (its `Ok(true)` contract writes `dst` and
    /// steps the PC) makes the caller return out of the epoch, so a loop that
    /// always takes the fast path pays a full epoch exit per evaluation.
    /// Parking the verdict here costs two thread-local touches and keeps the
    /// operator inside the epoch.
    ///
    /// `gen` is the handler entry that produced the answer. Both entry points
    /// bump [`INSTANCEOF_GEN`], and a park is delivered only when exactly one
    /// bump separates it from the consuming call, so a park that any other
    /// `vm_instance_of` (a guest `@@hasInstance`, a bound-target recursion, a
    /// nested operator evaluation) or any `prototype`-getter arm got in
    /// between is recomputed rather than answered. The two `ObjectRef`s are an
    /// identity check only — never dereferenced, so a recycled handle cannot
    /// turn a stale park into an answer.
    static INSTANCEOF_PARK: std::cell::Cell<Option<(u64, ObjectRef, ObjectRef, bool)>> =
        const { std::cell::Cell::new(None) };
    /// Monotonic generation source for [`INSTANCEOF_PARK`].
    static INSTANCEOF_GEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Bump the `instanceof` operator generation and return the new value.
#[inline]
fn next_instanceof_gen() -> u64 {
    INSTANCEOF_GEN.with(|g| {
        let next = g.get().wrapping_add(1);
        g.set(next);
        next
    })
}

impl Interpreter {
    /// The cached `X.prototype` object for a builtin constructor name
    /// (mirrors the reference `builtin_proto_for`): shape `"{X}Prototype"`,
    /// proto = Object.prototype-ish (null here — the VM has no shared
    /// Object.prototype object yet; `Object.prototype` itself is served from
    /// the builtin table).
    pub fn builtin_proto_for(&mut self, method: &str) -> ObjectRef {
        if method=="WeakRef" {return self.vm_weak_ref_proto();}
        if method=="FinalizationRegistry" {return self.vm_finalization_proto();}
        if method=="DisposableStack" {return self.vm_disposable_proto();}
        if method=="AsyncDisposableStack" {return self.vm_async_stack_proto();}
        if let Some(p) = self.builtin_protos.get(method) {
            return *p;
        }
        if method.starts_with("Intl.") {if let Some(p)=self.vm_intl_proto(method) {return p;}}
        // Materialize the async generator intrinsics once per realm.
        // Publish the pair together to preserve their cyclic constructor link.
        if matches!(method,"AsyncGenerator"|"AsyncGeneratorFunction") {
            let object_parent=self.object_prototype();
            let function_parent=self.builtin_proto_for("Function");
            let native=|m:&str|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:m.into()};
            let iter_key=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("asyncIterator").unwrap());
            let tag_key=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").unwrap());
            let dispose_key=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("asyncDispose").unwrap());
            let iter_shape=self.heap.create_shape("AsyncIteratorPrototype".into(),vec![iter_key.clone(),dispose_key.clone()],vec![crate::vm::helpers::dynamic_field_type();2],0,crate::vm::helpers::object_elem_kind());
            let iter=self.heap.allocate(iter_shape,2);
            let h=self.heap.get_mut(iter);h.fields=vec![native("AsyncIteratorProto.identity"),native("AsyncIteratorProto.[Symbol.asyncDispose]")];set_proto_link(h,Some(object_parent));
            self.property_attrs.insert((iter.0,iter_key),(true,false,true));
            self.property_attrs.insert((iter.0,dispose_key),(true,false,true));
            self.builtin_protos.insert("AsyncIterator".into(),iter);
            let keys=vec!["constructor".into(),"next".into(),"return".into(),"throw".into(),tag_key.clone()];
            let shape=self.heap.create_shape("AsyncGeneratorPrototype".into(),keys.clone(),vec![crate::vm::helpers::dynamic_field_type();keys.len()],0,crate::vm::helpers::object_elem_kind());
            let gen=self.heap.allocate(shape,keys.len());
            let fn_keys=vec!["constructor".into(),"prototype".into(),tag_key];
            let fn_shape=self.heap.create_shape("AsyncGeneratorFunctionPrototype".into(),fn_keys.clone(),vec![crate::vm::helpers::dynamic_field_type();fn_keys.len()],0,crate::vm::helpers::object_elem_kind());
            let fun=self.heap.allocate(fn_shape,fn_keys.len());
            let h=self.heap.get_mut(gen);h.fields=vec![Value::Object(fun),native("AsyncGenerator.next"),native("AsyncGenerator.return"),native("AsyncGenerator.throw"),Value::String("AsyncGenerator".into())];set_proto_link(h,Some(iter));
            let h=self.heap.get_mut(fun);h.fields=vec![native("AsyncGeneratorFunction"),Value::Object(gen),Value::String("AsyncGeneratorFunction".into())];set_proto_link(h,Some(function_parent));
            for k in keys {let writable=matches!(k.as_str(),"next"|"return"|"throw");self.property_attrs.insert((gen.0,k),(writable,false,true));}
            for k in fn_keys {self.property_attrs.insert((fun.0,k),(false,false,true));}
            self.builtin_protos.insert("AsyncGenerator".into(),gen);self.builtin_protos.insert("AsyncGeneratorFunction".into(),fun);
            return if method=="AsyncGenerator"{gen}else{fun};
        }
        // %Iterator.prototype%: the single real, shared base for synchronous
        // iterator objects and helpers.  Each method is an ordinary
        // non-enumerable data property so overrides/deletions are observable.
        if method=="Iterator"{
            let native=|m:String|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:m};
            let iter=format!("@@symbol:{}",crate::vm::ops_iter::SYMBOL_ITERATOR);
            let tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").unwrap());
            let dispose=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("dispose").unwrap());
            let methods=["map","filter","take","drop","flatMap","reduce","some","every","find","forEach","toArray","includes","join","chunks","windows"];
            // §27.1.2: both .constructor and @@toStringTag are accessors,
            // not data descriptors. Their setters ignore properties on
            // %Iterator.prototype%, but can create/shadow an own property on
            // derived objects. Keep both slots in the actual heap shape so
            // Object.getOwnPropertyDescriptor observes getter/setter identity.
            let mut keys=vec![
                "«get»constructor".to_string(),"«set»constructor".to_string(),
                iter.clone(),format!("«get»{tag}"),format!("«set»{tag}"),dispose.clone()
            ];
            let mut vals=vec![
                native("IteratorProto.get constructor".into()),
                native("IteratorProto.set constructor".into()),
                native("IteratorProto.identity".into()),
                native("IteratorProto.get [Symbol.toStringTag]".into()),
                native("IteratorProto.set [Symbol.toStringTag]".into()),
                native("IteratorProto.dispose".into())
            ];
            for m in methods {keys.push(m.into());vals.push(native(format!("IteratorProto.{m}")));}
            let shape=self.heap.create_shape("IteratorPrototype".into(),keys.clone(),
                vec![crate::vm::helpers::dynamic_field_type();keys.len()],0,
                crate::vm::helpers::object_elem_kind());
            let obj=self.heap.allocate(shape,vals.len());
            let parent=self.object_prototype();
            let h=self.heap.get_mut(obj);h.fields=vals;set_proto_link(h,Some(parent));
            for k in keys{
                let accessor=k.starts_with("«get»")||k.starts_with("«set»");
                let name=k.strip_prefix("«get»").or_else(||k.strip_prefix("«set»"))
                    .unwrap_or(&k).to_string();
                // Ordinary Iterator helper functions and @@iterator stay
                // writable data properties. Only constructor and
                // @@toStringTag are inherited prototype accessors.
                self.property_attrs.insert((obj.0,name),(!accessor,false,true));
            }
            self.builtin_protos.insert(method.into(),obj);
            return obj;
        }
        // Iterator Helper/Wrapper hold spec internal state in GC-visible
        // fields. Both prototypes inherit the common Iterator.prototype.
        if matches!(method,"IteratorHelper"|"IteratorWrapper"){
            let native=|m:&str|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:m.into()};
            let tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").unwrap());
            let keys=vec!["next".into(),"return".into(),tag];
            let vals=vec![native(&format!("{method}.next")),native(&format!("{method}.return")),
                Value::String(if method=="IteratorHelper"{"Iterator Helper"}else{"Iterator"}.into())];
            let shape=self.heap.create_shape(format!("{method}Prototype"),keys.clone(),
                vec![crate::vm::helpers::dynamic_field_type();keys.len()],0,crate::vm::helpers::object_elem_kind());
            let obj=self.heap.allocate(shape,keys.len());
            let parent=self.builtin_proto_for("Iterator");
            let h=self.heap.get_mut(obj);h.fields=vals;set_proto_link(h,Some(parent));
            for (i,k) in keys.into_iter().enumerate(){
                self.property_attrs.insert((obj.0,k),(i<2,false,true));
            }
            self.builtin_protos.insert(method.into(),obj);
            return obj;
        }
        if method=="AsyncFunction"{
            // %AsyncFunction.prototype% is a distinct callable function
            // prototype with two own properties in this exact order.
            // Normal async closures (including proxies) inherit this tag;
            // %Function.prototype% lacks @@toStringTag entirely.
            let parent=self.builtin_proto_for("Function");
            let tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag")
                .expect("missing well-known toStringTag"));
            let keys=vec!["constructor".to_string(),tag.clone()];
            let shape=self.heap.create_shape("AsyncFunctionPrototype".into(),keys,
                vec![crate::vm::helpers::dynamic_field_type();2],0,
                crate::vm::helpers::object_elem_kind());
            let out=self.heap.allocate(shape,2);
            let h=self.heap.get_mut(out);
            h.fields=vec![Value::BuiltinMethod{receiver:Box::new(Value::Null),
                method:"AsyncFunction".into()},Value::String("AsyncFunction".into())];
            set_proto_link(h,Some(parent));
            self.property_attrs.insert((out.0,"constructor".into()),(false,false,true));
            self.property_attrs.insert((out.0,tag),(false,false,true));
            self.builtin_protos.insert(method.into(),out);
            return out;
        }
        if matches!(method,"Generator"|"GeneratorFunction"){
            let function_parent=self.builtin_proto_for("Function");
            let iterator_parent=self.builtin_proto_for("Iterator");
            let native=|m:&str|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:m.into()};
            let tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").unwrap());
            // %Generator.prototype% (ES 25.2.1.1): `constructor` first, then
            // the three resumption methods, then @@toStringTag. The
            // `constructor` is %GeneratorFunction% itself (node), not the
            // prototype object.
            let keys=vec!["constructor".into(),"next".into(),"return".into(),"throw".into(),tag.clone()];
            let vals=vec![
                native("GeneratorFunction"),
                Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Generator.next".into()},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Generator.return".into()},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Generator.throw".into()},
                Value::String("Generator".into())];
            let shape=self.heap.create_shape("GeneratorPrototype".into(),keys.clone(),
                vec![crate::vm::helpers::dynamic_field_type();5],0,crate::vm::helpers::object_elem_kind());
            let gen=self.heap.allocate(shape,5);
            let h=self.heap.get_mut(gen);h.fields=vals;set_proto_link(h,Some(iterator_parent));
            for key in &keys {
                let writable=matches!(key.as_str(),"next"|"return"|"throw");
                self.property_attrs.insert((gen.0,key.clone()),(writable,false,true));
            }
            // %GeneratorFunction.prototype% (ES 25.2.1.1): own-property order
            // matches node — `prototype`, `constructor`, @@toStringTag — and
            // its [[Prototype]] is %Function.prototype%. That link is what
            // makes `Object.getPrototypeOf(function*(){}).constructor` the
            // GeneratorFunction constructor, so `class G extends
            // GeneratorFunction {}` can subclass it (test262
            // subclass/builtin-objects/GeneratorFunction/*).
            let fn_keys=vec!["prototype".into(),"constructor".into(),tag];
            let fn_shape=self.heap.create_shape("GeneratorFunctionPrototype".into(),fn_keys.clone(),
                vec![crate::vm::helpers::dynamic_field_type();3],0,crate::vm::helpers::object_elem_kind());
            let fun=self.heap.allocate(fn_shape,3);
            let h=self.heap.get_mut(fun);
            h.fields=vec![Value::Object(gen),native("GeneratorFunction"),Value::String("GeneratorFunction".into())];
            set_proto_link(h,Some(function_parent));
            for k in &fn_keys {self.property_attrs.insert((fun.0,k.clone()),(false,false,true));}
            self.builtin_protos.insert("Generator".into(),gen);
            self.builtin_protos.insert("GeneratorFunction".into(),fun);
            return if method=="Generator"{gen}else{fun};
        }
        if matches!(method,"ArrayIterator"|"StringIterator"|"TAIterator"){
            let tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").unwrap());
            let keys=vec!["next".into(),tag];
            let vals=vec![Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("{method}.next")},
                Value::String(if method=="StringIterator"{"String Iterator"}else{"Array Iterator"}.into())];
            let shape=self.heap.create_shape(format!("{method}Prototype"),keys.clone(),
                vec![crate::vm::helpers::dynamic_field_type();2],0,crate::vm::helpers::object_elem_kind());
            let obj=self.heap.allocate(shape,2);
            let parent=self.builtin_proto_for("Iterator");
            let h=self.heap.get_mut(obj);h.fields=vals;set_proto_link(h,Some(parent));
            self.property_attrs.insert((obj.0,keys[0].clone()),(true,false,true));
            self.property_attrs.insert((obj.0,keys[1].clone()),(false,false,true));
            self.builtin_protos.insert(method.into(),obj);
            return obj;
        }
        // The two collection iterator prototypes share an iterator parent,
        // but their next methods have separate internal-slot brands.
        if method=="RegExpStringIterator"{
            let iterator=self.builtin_proto_for("CollectionIteratorBase");
            let tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").unwrap());
            let keys=vec!["next".to_string(),tag.clone()];
            let vals=vec![Value::BuiltinMethod{receiver:Box::new(Value::Null),
                method:"RegExpStringIterator.next".into()},Value::String("RegExp String Iterator".into())];
            let shape=self.heap.create_shape("RegExpStringIteratorPrototype".into(),
                keys.clone(),vec![crate::vm::helpers::dynamic_field_type();2],0,
                crate::vm::helpers::object_elem_kind());
            let o=self.heap.allocate(shape,2);
            let h=self.heap.get_mut(o);h.fields=vals;set_proto_link(h,Some(iterator));
            self.property_attrs.insert((o.0,"next".into()),(true,false,true));
            self.property_attrs.insert((o.0,tag),(false,false,true));
            self.builtin_protos.insert(method.into(),o);
            return o;
        }
        if matches!(method,"CollectionIteratorBase"|"MapIterator"|"SetIterator"){
            let native=|m:String|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:m};
            let (keys,vals,attrs,parent)=if method=="CollectionIteratorBase"{
                (vec![format!("@@symbol:{}",crate::vm::ops_iter::SYMBOL_ITERATOR)],
                 vec![native("IteratorSelf".into())],vec![(true,false,true)],self.builtin_proto_for("Iterator"))
            }else{
                (vec!["next".into(),format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").unwrap())],
                 vec![native(format!("{method}.next")),Value::String(if method=="MapIterator"{"Map Iterator"}else{"Set Iterator"}.into())],
                 vec![(true,false,true),(false,false,true)],self.builtin_proto_for("CollectionIteratorBase"))
            };
            let shape=self.heap.create_shape(format!("{method}Prototype"),keys.clone(),
                vec![crate::vm::helpers::dynamic_field_type();keys.len()],0,crate::vm::helpers::object_elem_kind());
            let obj=self.heap.allocate(shape,vals.len());
            let h=heap_get_mut(&mut self.heap,obj).expect("fresh iterator prototype");
            h.fields=vals;
            set_proto_link(h,Some(parent));
            for (key,attr) in keys.into_iter().zip(attrs){self.property_attrs.insert((obj.0,key),attr);}
            self.builtin_protos.insert(method.to_string(),obj);
            return obj;
        }
        // Materialize collection methods once, as in the reference
        // interpreter. Ordinary property lookup now observes overrides.
        if matches!(method,"Map"|"Set"|"WeakMap"|"WeakSet"){
            let methods:&[&str]=match method{
                "Map"=>&["clear","delete","entries","forEach","get","getOrInsert","getOrInsertComputed","has","keys","set","values"],
                "Set"=>&["add","clear","delete","entries","forEach","has","keys","values","union","intersection","difference","symmetricDifference","isSubsetOf","isSupersetOf","isDisjointFrom"],
                "WeakMap"=>&["delete","get","getOrInsert","getOrInsertComputed","has","set"],
                _=>&["add","delete","has"],
            };
            let native=|m:String|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:m};
            let mut keys=vec!["constructor".to_string()];
            let mut vals=vec![native(method.to_string())];
            for &m in methods{
                keys.push(m.into());
                let canonical=if method=="Set"&&m=="keys"{"values"}else{m};
                vals.push(native(format!("{method}Proto.{canonical}")));
            }
            if matches!(method,"Map"|"Set"){
                keys.push("«get»size".into());
                vals.push(native(format!("{method}Proto.get size")));
                let iter=format!("@@symbol:{}",crate::vm::ops_iter::SYMBOL_ITERATOR);
                keys.push(iter);
                vals.push(native(format!("{method}Proto.{}",if method=="Map"{"entries"}else{"values"})));
            }
            // %Map%/%Set% and weak collection prototypes own a configurable,
            // nonwritable @@toStringTag.  A virtual shape-brand must never
            // bypass an observable delete or user descriptor override.
            let tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").expect("well-known toStringTag"));
            keys.push(tag.clone());
            vals.push(Value::String(method.into()));
            let shape=self.heap.create_shape(format!("{method}Prototype"),keys.clone(),
                vec![crate::vm::helpers::dynamic_field_type();keys.len()],0,
                crate::vm::helpers::object_elem_kind());
            let obj=self.heap.allocate(shape,vals.len());
            let parent=self.object_prototype();
            let h=heap_get_mut(&mut self.heap,obj).expect("fresh collection prototype");
            h.fields=vals;
            set_proto_link(h,Some(parent));
            for key in keys{
                let getter=key=="«get»size";
                let writable=!getter && key!=tag;
                self.property_attrs.insert((obj.0,if getter{"size".into()}else{key}),(writable,false,true));
            }
            self.builtin_protos.insert(method.to_string(),obj);
            return obj;
        }
        if method=="RegExp"{
            let mut keys=vec!["constructor".to_string()];
            let mut vals=vec![Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"RegExp".into()}];
            for name in ["exec","test","toString","compile"]{
                keys.push(name.into());
                vals.push(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("RegExp.{name}")});
            }
            for name in ["match","search","split","replace","matchAll"]{
                let key=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol(name).expect("RegExp symbol"));
                keys.push(key);
                vals.push(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("RegExp.[Symbol.{name}]")});
            }
            for &g in crate::runtime::regexp_getters::GETTERS{
                keys.push(format!("«get»{g}"));
                vals.push(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("RE.get {g}")});
            }
            let shape=self.heap.create_shape("RegExpPrototype".into(),keys.clone(),
                vec![crate::vm::helpers::dynamic_field_type();keys.len()],0,crate::vm::helpers::object_elem_kind());
            let p=self.heap.allocate(shape,vals.len());
            let parent=self.object_prototype();
            let h=self.heap.get_mut(p);h.fields=vals;set_proto_link(h,Some(parent));
            self.property_attrs.insert((p.0,"constructor".into()),(true,false,true));
            for name in ["exec","test","toString","compile"]{
                self.property_attrs.insert((p.0,name.into()),(true,false,true));
            }
            for name in ["match","search","split","replace","matchAll"]{
                let key=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol(name).expect("RegExp symbol"));
                self.property_attrs.insert((p.0,key),(true,false,true));
            }
            for &g in crate::runtime::regexp_getters::GETTERS{
                self.property_attrs.insert((p.0,g.into()),(false,false,true));
            }
            self.builtin_protos.insert(method.into(),p);return p;
        }
        if matches!(method,"ArrayBuffer"|"SharedArrayBuffer"){
            let mut keys:Vec<String>=if method=="ArrayBuffer"{["constructor","resize","transfer","transferToFixedLength","transferToImmutable","slice","sliceToImmutable"].iter().map(|s|s.to_string()).collect()}else{vec!["constructor".into(),"grow".into(),"slice".into()]};
            // ArrayBuffer / SharedArrayBuffer have named accessor own
            // properties on the prototype, not writable method slots.
            // Materialize them so descriptor reads and direct getter calls
            // have correct identity, name, length and integrity attributes.
            let getters:&[&str]=if method=="ArrayBuffer"{
                &["byteLength","maxByteLength","resizable","detached","immutable"]
            }else{&["byteLength","maxByteLength","growable"]};
            keys.extend(getters.iter().map(|name|format!("«get»{name}")));
            // `ArrayBuffer.prototype[@@toStringTag]` (and the
            // SharedArrayBuffer twin) is a DATA property — spec 25.1.5.4:
            // {value: "ArrayBuffer", writable: false, enumerable: false,
            // configurable: true}. Node exposes it, and a real slot is what
            // makes a direct read, getOwnPropertyDescriptor and
            // getOwnPropertySymbols agree; without it every one of those
            // answered `undefined`.
            keys.push(format!("@@symbol:{}",
                crate::runtime::symbol::well_known_symbol("toStringTag")
                    .ok_or("missing toStringTag symbol").unwrap()));
            let shape=self.heap.create_shape(format!("{method}Prototype"),keys.clone(),
                vec![crate::vm::helpers::dynamic_field_type();keys.len()],0,crate::vm::helpers::object_elem_kind());
            let parent=self.object_prototype();
            let p=self.heap.allocate(shape,keys.len());
            let native=|m:String|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:m};
            let h=self.heap.get_mut(p);
            h.fields=keys.iter().map(|k|if k.starts_with("@@symbol:"){
                Value::String(format!("{method}").into())
            }else{native(
                if let Some(name)=k.strip_prefix("«get»"){
                    format!("{}.get {name}",if method=="ArrayBuffer"{"AB"}else{"SAB"})
                }else if k=="constructor"{method.into()}else{format!("{method}.{k}")}
            )}).collect();
            set_proto_link(h,Some(parent));
            for k in keys{
                let getter=k.strip_prefix("«get»");
                self.property_attrs.insert((p.0,getter.unwrap_or(&k).into()),
                    if getter.is_some()||k.starts_with("@@symbol:"){(false,false,true)}else{(true,false,true)});
            }
            self.builtin_protos.insert(method.into(),p);return p;
        }
        if method=="DataView"{
            let mut keys=vec!["constructor".to_string()];
            let native=|m:String|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:m};
            let mut vals=vec![native(method.into())];
            for suffix in ["Int8","Uint8","Int16","Uint16","Int32","Uint32","Float16","Float32","Float64","BigInt64","BigUint64"]{
                for op in ["get","set"]{
                    let k=format!("{op}{suffix}");
                    vals.push(native(format!("DataView.{k}")));keys.push(k);
                }
            }
            for getter in ["buffer","byteLength","byteOffset"]{
                keys.push(format!("«get»{getter}"));
                vals.push(native(format!("DV.get {getter}")));
            }
            // `DataView.prototype[@@toStringTag]` is a DATA property — spec
            // 25.3.4.2: {value: "DataView", writable: false,
            // enumerable: false, configurable: true}. Node exposes it; the
            // slot makes the direct read, getOwnPropertyDescriptor and
            // getOwnPropertySymbols all agree.
            keys.push(format!("@@symbol:{}",
                crate::runtime::symbol::well_known_symbol("toStringTag")
                    .ok_or("missing toStringTag symbol").unwrap()));
            vals.push(Value::String("DataView".to_string().into()));
            let shape=self.heap.create_shape("DataViewPrototype".into(),keys.clone(),
                vec![crate::vm::helpers::dynamic_field_type();keys.len()],0,crate::vm::helpers::object_elem_kind());
            let parent=self.object_prototype();
            let p=self.heap.allocate(shape,vals.len());
            let h=self.heap.get_mut(p);h.fields=vals;set_proto_link(h,Some(parent));
            for k in keys{
                let getter=k.strip_prefix("«get»");
                self.property_attrs.insert((p.0,getter.unwrap_or(&k).into()),
                    if getter.is_some()||k.starts_with("@@symbol:"){(false,false,true)}else{(true,false,true)});
            }
            self.builtin_protos.insert(method.into(),p);return p;
        }
        if method=="TypedArray"||is_typed_array_name(method){
            let parent=if method=="TypedArray"{self.object_prototype()}else{self.builtin_proto_for("TypedArray")};
            let mut keys=vec!["constructor".to_string()];
            let native=|m:String|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:m};
            let mut vals=vec![native(method.into())];
            if method=="TypedArray"{
                // %TypedArray%.prototype owns observable getters, *not*
                // data properties. Keep getter identity in its actual heap
                // shape so GetOwnPropertyDescriptor, Reflect.ownKeys and
                // inherited accessors agree.
                for getter in ["buffer","byteLength","byteOffset","length"]{
                    keys.push(format!("«get»{getter}"));
                    vals.push(native(format!("TA.get {getter}")));
                }
                let tag=format!("@@symbol:{}",
                    crate::runtime::symbol::well_known_symbol("toStringTag")
                        .ok_or("missing toStringTag symbol").unwrap());
                keys.push(format!("«get»{tag}"));
                vals.push(native("TA.get [Symbol.toStringTag]".into()));
                for m in ["values","keys","entries","reverse","fill","copyWithin","at","set","slice","subarray","toReversed","with","sort","toSorted","join","includes","indexOf","lastIndexOf","map","filter","forEach","some","every","find","findIndex","findLast","findLastIndex","reduce","reduceRight"]{
                    keys.push(m.into());vals.push(native(format!("TA.{m}")));
                }
                // R81: Observable TypedArray-specific locale conversion,
                // separate from Array and using the TypedArray internal length.
                // Keep this next to methods even when other agents optimize
                // the surrounding property-name lookup and shape transition.
                keys.push("toLocaleString".into());
                vals.push(native("TA.toLocaleString".into()));
                keys.push("toString".into());vals.push(native("Array.toString".into()));
                keys.push(format!("@@symbol:{}",crate::vm::ops_iter::SYMBOL_ITERATOR));vals.push(native("TA.values".into()));
            }else{
                keys.push("BYTES_PER_ELEMENT".into());vals.push(Value::Int(typed_array_bpe(method) as i32));
                if method=="Uint8Array"{
                    for m in ["toBase64","toHex","setFromBase64","setFromHex"]{
                        keys.push(m.into());vals.push(native(format!("Uint8Proto.{m}")));
                    }
                }
            }
            let shape=self.heap.create_shape(format!("{method}Prototype"),keys.clone(),
                vec![crate::vm::helpers::dynamic_field_type();keys.len()],0,crate::vm::helpers::object_elem_kind());
            let p=self.heap.allocate(shape,vals.len());
            let h=self.heap.get_mut(p);h.fields=vals;set_proto_link(h,Some(parent));
            for k in keys{
                let getter=k.strip_prefix("«get»");
                let attrs=if k=="BYTES_PER_ELEMENT"{(false,false,false)}
                    else if getter.is_some(){(false,false,true)}
                    else{(true,false,true)};
                self.property_attrs.insert((p.0,getter.unwrap_or(&k).to_owned()),attrs);
            }
            self.builtin_protos.insert(method.into(),p);return p;
        }
        // Expose the complete tested Date prototype family from one shared
        // method table. Never synthesize methods on instances: prototype
        // mutation, own-property descriptors and method identity stay visible.
        if method=="Date"{
            let mut keys=vec!["constructor".to_string()];
            let mut vals=vec![Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Date".into()}];
            for &m in crate::runtime::date::METHODS{
                keys.push(m.into());
                let call=if m=="toGMTString"{"toUTCString"}else{m};
                vals.push(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("DateProto.{call}")});
            }
            let primitive=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap());
            keys.push(primitive.clone());
            vals.push(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"DateProto.[Symbol.toPrimitive]".into()});
            let shape=self.heap.create_shape("DatePrototype".into(),keys.clone(),
                vec![crate::vm::helpers::dynamic_field_type();keys.len()],0,crate::vm::helpers::object_elem_kind());
            let proto=self.object_prototype();
            let out=self.heap.allocate(shape,keys.len());
            let h=self.heap.get_mut(out);
            h.fields=vals;
            set_proto_link(h,Some(proto));
            for key in keys{self.property_attrs.insert((out.0,key.clone()),(key!=primitive,false,true));}
            self.builtin_protos.insert(method.into(),out);
            return out;
        }
        // Materialize the complete shared Temporal prototype method table.
        // Merely adding a constructor/tag and setting Object.prototype as
        // parent would cause its `toString` and `valueOf` to shadow the
        // virtual Temporal methods, silently losing hundreds of cases.
        // Own methods are ordinary non-enumerable writable/configurable data
        // properties, so prototype mutation and getter observability survive.
        if let Some(typ)=method.strip_prefix("Temporal."){
            if let Some((getters,methods))=crate::runtime::temporal::prototype_fields(typ){
                let tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").expect("well-known symbol"));
                let mut keys=vec!["constructor".to_string(),tag.clone()];
                let mut vals=vec![Value::BuiltinMethod{receiver:Box::new(Value::Null),method:method.into()},
                    Value::String(method.into())];
                for &getter in getters {
                    keys.push(format!("«get»{getter}"));
                    vals.push(Value::BuiltinMethod{
                        receiver:Box::new(Value::Null),
                        method:format!("TemporalGetter.{typ}.{getter}"),
                    });
                }
                for &m in methods{
                    keys.push(m.into());
                    vals.push(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("Temporal.{typ}.{m}")});
                }
                let shape=self.heap.create_shape(format!("{method}Prototype"),keys,
                    vec![crate::vm::helpers::dynamic_field_type();vals.len()],0,
                    crate::vm::helpers::object_elem_kind());
                let parent=self.object_prototype();
                let out=self.heap.allocate(shape,vals.len());
                let h=self.heap.get_mut(out);
                h.fields=vals;
                set_proto_link(h,Some(parent));
                self.property_attrs.insert((out.0,"constructor".into()),(true,false,true));
                self.property_attrs.insert((out.0,tag),(false,false,true));
                for &getter in getters {
                    self.property_attrs.insert((out.0,getter.into()),(false,false,true));
                }
                for &m in methods{self.property_attrs.insert((out.0,m.into()),(true,false,true));}
                self.builtin_protos.insert(method.to_string(),out);
                return out;
            }
        }
        let shape = self.heap.create_shape(
            format!("{method}Prototype"),
            vec![],
            vec![],
            0,
            crate::vm::helpers::object_elem_kind(),
        );
        let obj = self.heap.allocate(shape, 0);
        // ECMAScript native Error prototype inheritance (mirrors the
        // reference `builtin_proto_for`): Error.prototype → Object.prototype
        // (null here); TypeError.prototype etc. → Error.prototype.
        let is_err = crate::vm::helpers::is_error_ctor(method);
        if is_err && method != "Error" {
            let parent = self.builtin_proto_for("Error");
            crate::vm::helpers::set_proto_link(self.heap.get_mut(obj), Some(parent));
        }
        self.builtin_protos.insert(method.to_string(), obj);
        if method=="Function"{
            let methods=["constructor","apply","bind","call","toString"];
            let mut keys=vec!["length".to_string(),"name".to_string()];
            // ES RestrictedFunctionProperties: %Function.prototype% itself
            // carries own `caller` and `arguments` accessor properties whose
            // get AND set are %ThrowTypeError% ({enumerable:false,
            // configurable:true}). Installing them is what makes
            // `Function.prototype.caller` throw and what gives a strict
            // function's inherited `.caller` its poison pill (test262
            // built-ins/Function/prototype/caller/prop-desc.js).
            //
            // OWN-PROPERTY ORDER is observable (`Object.getOwnPropertyNames`,
            // `Reflect.ownKeys`, `for-in`), and node reports
            // `["length","name","arguments","caller","constructor","apply",
            // "bind","call","toString",@@hasInstance]`. The shape key order
            // below (and the parallel field vector further down) is therefore
            // exactly that: the two poison accessors come BEFORE
            // `constructor`, and `apply`/`bind` precede `call`.
            let poison=self.throw_type_error_fn();
            for prop in ["arguments","caller"]{
                keys.push(format!("«get»{prop}"));
                keys.push(format!("«set»{prop}"));
            }
            keys.extend(methods.iter().map(|m|m.to_string()));
            // ES §20.2.3.6: Function.prototype[@@hasInstance] is a
            // non-writable, non-configurable data property. Installing it is
            // what makes an ordinary assignment `f[Symbol.hasInstance] = ...`
            // fail silently in sloppy mode — which is why node answers
            // `false` for `0 instanceof f` there — while `Object.defineProperty`
            // still installs a genuine own property that the operator honours.
            let has_instance_key=crate::runtime::symbol::well_known_symbol("hasInstance")
                .map(|s|format!("@@symbol:{s}"));
            if let Some(k)=&has_instance_key{keys.push(k.clone());}
            let shape=self.heap.create_shape("FunctionPrototype".into(),keys.clone(),
                vec![crate::vm::helpers::dynamic_field_type();keys.len()],0,crate::vm::helpers::object_elem_kind());
            let parent=self.object_prototype();
            let h=self.heap.get_mut(obj);
            h.shape_id=shape;
            // Parallel to `keys`: length, name, the four poison accessor
            // slots (arguments get/set, caller get/set), then the five
            // methods in `methods` order, then @@hasInstance.
            h.fields=vec![Value::Int(0),Value::String(String::new().into())];
            for _ in 0..2 {
                h.fields.push(poison.clone());
                h.fields.push(poison.clone());
            }
            h.fields.extend(methods.iter().map(|m|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:if *m=="constructor"{"Function".into()}else{format!("FunctionProto.{m}")}}));
            if has_instance_key.is_some(){
                h.fields.push(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"FunctionProto.hasInstance".into()});
            }
            set_proto_link(h,Some(parent));
            for k in keys{
                // Accessor slots («get»x / «set»x) record their descriptor
                // under the PLAIN property name, as the collection and
                // iterator prototypes do.
                let plain=k.strip_prefix("«get»").or_else(||k.strip_prefix("«set»")).map(|s|s.to_string());
                let is_accessor=plain.is_some();
                let writable=!is_accessor && !matches!(k.as_str(),"name"|"length")
                    && Some(&k)!=has_instance_key.as_ref();
                // @@hasInstance is additionally non-configurable (ES §20.2.3.6).
                let configurable=Some(&k)!=has_instance_key.as_ref();
                self.property_attrs.insert((obj.0,plain.unwrap_or(k)),(writable,false,configurable));
            }
            return obj;
        }
        if method=="BigInt"{
            // BigInt primitives have canonical heap-backed digit storage,
            // but their %BigInt.prototype% must still be a real mutable
            // shared object with an own ECMA-402 toLocaleString function.
            // A virtual per-instance method is not sufficient: its
            // descriptors and identity would be observably wrong.
            let tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag")
                .expect("well known Symbol.toStringTag"));
            let keys=vec!["constructor".to_owned(),"toLocaleString".to_owned(),
                "valueOf".to_owned(),"toString".to_owned(),tag.clone()];
            let values=vec![
                Value::BuiltinMethod{receiver:Box::new(Value::Null),
                    method:"BigInt".into()},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),
                    method:"BigInt.toLocaleString".into()},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),
                    method:"BigInt.valueOf".into()},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),
                    method:"BigInt.toString".into()},
                Value::String("BigInt".into()),
            ];
            let shape=self.heap.create_shape("BigIntPrototype".into(),keys.clone(),
                vec![crate::vm::helpers::dynamic_field_type();keys.len()],0,
                crate::vm::helpers::object_elem_kind());
            let obj=self.heap.allocate(shape,keys.len());
            let parent=self.object_prototype();
            let h=self.heap.get_mut(obj);
            h.fields=values;
            set_proto_link(h,Some(parent));
            for key in keys{
                self.property_attrs.insert((obj.0,key.clone()),(key!=tag,false,true));
            }
            self.builtin_protos.insert(method.into(),obj);
            return obj;
        }
        if matches!(method,"Number"|"Boolean"|"String"){
            let primitive=match method{"Number"=>Value::Int(0),"Boolean"=>Value::Bool(false),_=>Value::String(String::new().into())};
            let mut keys=vec!["«prim»".into(),"valueOf".into(),"toString".into()];
            let mut vals=vec![primitive,
                Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("{method}.valueOf")},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("{method}.toString")}];
            // Every primitive-wrapper prototype has an own constructor.
            keys.insert(1,"constructor".into());
            vals.insert(1,Value::BuiltinMethod{receiver:Box::new(Value::Null),method:method.into()});
            // ECMA-402 Number.prototype.toLocaleString is its own native
            // function, with stable identity on the Number prototype.
            if method=="Number" {
                // Each intrinsic is a SINGLE own property. Duplicating
                // method slots makes a successful `delete toFixed` leave a
                // second own toFixed, violating configurable: true.
                for m in ["toLocaleString","toFixed","toExponential","toPrecision"]{
                    keys.push(m.into());
                    vals.push(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("Number.{m}")});
                }
            }
            if method=="String"{
                for &m in crate::runtime::annex_b_strings::HTML_METHODS{
                    keys.push(m.into());vals.push(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("StringHTML.{m}")});
                }
                // Genuine own String.prototype functions. Annex-B trimLeft/
                // trimRight aliases share EXACT native-function identity
                // with trimStart/trimEnd (rather than wrapping new functions).
                for m in [
                    "charAt", "charCodeAt", "codePointAt", "at", "indexOf",
                    "lastIndexOf", "isWellFormed", "toWellFormed",
                    "trim", "trimStart", "trimEnd", "trimLeft", "trimRight",
                    "padStart", "padEnd", "slice", "substring", "substr",
                    "split", "replace", "replaceAll", "match", "search", "matchAll", "normalize",
                    "concat", "includes", "startsWith", "endsWith", "repeat",
                    "toLowerCase", "toUpperCase", "toLocaleLowerCase", "toLocaleUpperCase", "localeCompare",
                ] {
                    let canonical=match m{"trimLeft"=>"trimStart","trimRight"=>"trimEnd",_=>m};
                    keys.push(m.into());
                    vals.push(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("String.{canonical}")});
                }
                keys.push(format!("@@symbol:{}",crate::vm::ops_iter::SYMBOL_ITERATOR));
                vals.push(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"StringProto.values".into()});
            }
            let shape=self.heap.create_shape(format!("{method}Prototype"),keys.clone(),
                vec![crate::vm::helpers::dynamic_field_type();keys.len()],0,crate::vm::helpers::object_elem_kind());
            let p=self.heap.allocate(shape,keys.len());
            let parent=self.object_prototype();
            let h=self.heap.get_mut(p);h.fields=vals;set_proto_link(h,Some(parent));
            for k in keys.into_iter().skip(1){self.property_attrs.insert((p.0,k),(true,false,true));}
            self.builtin_protos.insert(method.into(),p);
            return p;
        }
        if method=="Symbol" {
            let parent=self.object_prototype();
            let tpk=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap());
            let tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").expect("well-known toStringTag"));
            // The description property is a configurable, non-enumerable
            // *accessor*, not a virtual own data property. The normal
            // «get» slot is used by Get, GetOwnPropertyDescriptor, OwnKeys,
            // delete/define, and inherited Symbol-wrapper accessors alike.
            let keys=vec!["constructor".into(),"valueOf".into(),"toString".into(),
                "«get»description".into(),tpk.clone(),tag.clone()];
            let shape=self.heap.create_shape("SymbolPrototype".into(),keys,
                vec![crate::vm::helpers::dynamic_field_type();6],0,crate::vm::helpers::object_elem_kind());
            let h=self.heap.get_mut(obj);
            h.shape_id=shape;
            h.fields=vec!["Symbol","Symbol.valueOf","Symbol.toString","Symbol.get description","Symbol.toPrimitive"].into_iter()
                .map(|m|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:m.into()}).collect();
            h.fields.push(Value::String("Symbol".into()));
            set_proto_link(h,Some(parent));
            self.property_attrs.insert((obj.0,"constructor".into()),(true,false,true));
            self.property_attrs.insert((obj.0,"valueOf".into()),(true,false,true));
            self.property_attrs.insert((obj.0,"toString".into()),(true,false,true));
            self.property_attrs.insert((obj.0,"description".into()),(false,false,true));
            self.property_attrs.insert((obj.0,tpk),(false,false,true));
            self.property_attrs.insert((obj.0,tag),(false,false,true));
            return obj;
        }
        if method=="Promise" {
            let parent=self.object_prototype();
            // Spec §27.2.4: %Promise.prototype% owns `constructor`, `then`,
            // `catch` and `finally` as real (writable, non-enumerable,
            // configurable) properties, in that creation order (so
            // getOwnPropertyNames is spec-ordered). They were previously
            // reachable only through `vm_get_prop`'s special case, so
            // `"then" in p` was false and a `with (promise)` body could not
            // bind the name at all.
            let methods=["constructor","then","catch","finally"];
            let tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag")
                .expect("missing well-known toStringTag"));
            let mut keys:Vec<String>=methods.iter().map(|s|s.to_string()).collect();
            keys.push(tag.clone());
            let shape=self.heap.create_shape("PromisePrototype".into(),keys,
                vec![crate::vm::helpers::dynamic_field_type();methods.len()+1],0,crate::vm::helpers::object_elem_kind());
            let h=self.heap.get_mut(obj);
            h.shape_id=shape;
            h.fields=methods.iter().map(|m|Value::BuiltinMethod{
                receiver:Box::new(Value::Null),
                method:if *m=="constructor"{"Promise".into()}else{format!("Promise.{m}")},
            }).collect();
            h.fields.push(Value::String("Promise".into()));
            set_proto_link(h,Some(parent));
            for m in methods{
                self.property_attrs.insert((obj.0,m.into()),(true,false,true));
            }
            self.property_attrs.insert((obj.0,tag),(false,false,true));
            return obj;
        }
        if method=="Array"{
            // Materialize all iterator entry points as the SAME actual
            // intrinsic function values, rather than a virtual property
            // that [[GetOwnPropertyDescriptor]] cannot observe. This also
            // guarantees Array.prototype.values === @@iterator.
            let methods=[
                "length","constructor","forEach","some","every","find","findIndex",
                "findLast","findLastIndex","reduce","reduceRight","map","filter",
                "flat","flatMap","concat","splice","reverse","fill","copyWithin",
                "toReversed","toSorted","toSpliced","with","toString","toLocaleString",
                "join","sort","push","pop","shift","unshift","slice","indexOf",
                "lastIndexOf","includes","at","values","keys","entries"
            ];
            let iter_key=format!("@@symbol:{}",
                crate::vm::ops_iter::SYMBOL_ITERATOR);
            let unscopables_key=format!("@@symbol:{}",
                crate::runtime::symbol::well_known_symbol("unscopables")
                    .expect("unscopables well-known symbol"));
            let native=|name:String|Value::BuiltinMethod {
                receiver:Box::new(Value::Null),method:name
            };
            let values=native("ArrayProto.values".into());
            let mut keys:Vec<String>=methods.iter().map(|s|s.to_string()).collect();
            let mut vals:Vec<Value>=methods.iter().map(|&m|{
                if m=="length"{Value::Int(0)}
                else if m=="constructor"{native("Array".into())}
                else if m=="values"{values.clone()}
                else if m=="keys" || m=="entries"{native(format!("ArrayProto.{m}"))}
                else{native(format!("Array.{m}"))}
            }).collect();
            keys.push(iter_key.clone());vals.push(values);
            // ES Array.prototype[@@unscopables] is a non-writable
            // configurable data property whose map has NULL prototype.
            // Only the actual listed keys are included; 'with' is not.
            let unscopables=[
                "at","copyWithin","entries","fill","find","findIndex",
                "findLast","findLastIndex","flat","flatMap","includes","keys",
                "toReversed","toSorted","toSpliced","values"
            ];
            let shape=self.heap.create_shape("Object".into(),
                unscopables.iter().map(|s|s.to_string()).collect(),
                vec![crate::vm::helpers::dynamic_field_type();unscopables.len()],
                0,crate::vm::helpers::object_elem_kind());
            let map=self.heap.allocate(shape,unscopables.len());
            {
                let h=self.heap.get_mut(map);
                h.fields=vec![Value::Bool(true);unscopables.len()];
                set_proto_link(h,None);
            }
            for name in unscopables {
                self.property_attrs.insert((map.0,name.into()),(true,true,true));
            }
            keys.push(unscopables_key.clone());vals.push(Value::Object(map));
            let shape=self.heap.create_shape("ArrayPrototype".into(),keys.clone(),
                vec![crate::vm::helpers::dynamic_field_type();keys.len()],0,
                crate::vm::helpers::object_elem_kind());
            let p=self.heap.allocate(shape,vals.len());
            let parent=self.object_prototype();
            let h=self.heap.get_mut(p);
            h.fields=vals;
            set_proto_link(h,Some(parent));
            for m in methods {
                self.property_attrs.insert((p.0,m.into()),
                    (true,false,m!="length"));
            }
            self.property_attrs.insert((p.0,iter_key),(true,false,true));
            self.property_attrs.insert((p.0,unscopables_key),(false,false,true));
            self.builtin_protos.insert(method.into(),p);
            return p;
        }
        // Spec §20.5.3/§20.5.4: every native error prototype carries its own
        // `name` (the constructor name) and `message` (""), both writable,
        // NON-enumerable and configurable. Instances without a message
        // argument read `""` from here, and `e.name` resolves per-level
        // (`TypeError.prototype.name === "TypeError"`).
        if is_err {
            // The foreign and primary realms both need a REAL prototype
            // inheritance chain. Native errors previously compared class
            // names in instanceof; now their identity comes from this chain.
            let parent=if method=="Error"{self.object_prototype()}
                else{self.builtin_proto_for("Error")};
            // Error.prototype owns the actual %Error.prototype.toString%
            // native function. Error subclasses INHERIT it through their
            // real Error.prototype link; otherwise Object.prototype.toString
            // on the same chain shadows the old virtual fallback table.
            let base_error=method=="Error";
            let mut keys=vec!["constructor".into(),"name".into(),"message".into()];
            if base_error{
                keys.push("toString".into());
                keys.push("«get»stack".into());
                keys.push("«set»stack".into());
            }
            let shape = self.heap.create_shape(
                format!("{method}Prototype"),
                keys.clone(),
                vec![crate::vm::helpers::dynamic_field_type();keys.len()],
                0,
                crate::vm::helpers::object_elem_kind(),
            );
            let named = self.heap.allocate(shape,keys.len());
            {
                let h = self.heap.get_mut(named);
                h.fields[0] = Value::BuiltinMethod {
                    receiver: Box::new(Value::Null),
                    method: method.to_string(),
                };
                h.fields[1] = Value::String(method.to_string().into());
                h.fields[2] = Value::String(String::new().into());
                if base_error{
                    h.fields[3]=Value::BuiltinMethod{
                        receiver:Box::new(Value::Null),method:"Error.toString".into(),
                    };
                    h.fields[4]=Value::BuiltinMethod{
                        receiver:Box::new(Value::Null),method:"ErrorProto.get stack".into(),
                    };
                    h.fields[5]=Value::BuiltinMethod{
                        receiver:Box::new(Value::Null),method:"ErrorProto.set stack".into(),
                    };
                }
                set_proto_link(h,Some(parent));
            }
            if base_error{
                self.property_attrs.insert((named.0,"toString".into()),(true,false,true));
                self.property_attrs.insert((named.0,"stack".into()),(false,false,true));
            }
            self.builtin_protos.insert(method.to_string(), named);
            self.property_attrs.insert(
                (named.0, "constructor".to_string()), (true, false, true),
            );
            self.property_attrs
                .insert((named.0, "name".to_string()), (true, false, true));
            self.property_attrs
                .insert((named.0, "message".to_string()), (true, false, true));
            return named;
        }
        obj
    }

    /// The `prototype` field of a class object.
    pub fn class_prototype(&self, class_obj: ObjectRef) -> Option<ObjectRef> {
        match heap_get(&self.heap, class_obj).ok()?.fields.get(1) {
            Some(Value::Object(p)) => Some(*p),
            _ => None,
        }
    }

    /// `new_class rd, rs` — allocate and validate the class object.
    ///
    /// **Derivedness recording.** The `«super»` slot (field 2) is what every
    /// consumer reads to decide whether a constructor is *derived* — the
    /// `this`-TDZ check in `vm_get_this`/`derived_ctor_this_is_pending`
    /// (`ops_calls.rs`) and the early-return check in `pop_return`
    /// (`interpreter.rs`) both classify a class as derived iff that slot holds
    /// neither `Value::Undefined` nor `Value::Null`. `Value::Undefined` is the
    /// base-class encoding, so a class whose heritage expression *evaluates to
    /// null* (`extends null`) must NOT also collapse to `Undefined` — that was
    /// the bug that made `extends null` behave like a base class (`this` was
    /// readable before `super()`, and `super()` was a silent no-op).
    ///
    /// `NewClass` cannot make that decision on its own: the lowerer feeds it a
    /// bare `Instr::Null` for *no* heritage clause too (`class C {}` and
    /// `class C extends null {}` both arrive as `Value::Null`). The
    /// discriminating fact — heritage present vs absent — only shows up one
    /// instruction later, where `SuperProto` receives `Undefined` for no
    /// clause and the heritage value (`Null`) for `extends null`. So
    /// `vm_new_class` records the *provisional* encoding here and
    /// `vm_super_proto` (which owns the release of `ProtoParent`) upgrades it;
    /// see `HERITAGE_NULL_SENTINEL` below.
    pub fn vm_new_class(&mut self, super_: Value) -> Result<Value, String> {
        // Superclass validation (mirrors eval_class): undefined → TypeError;
        // null → no superclass (provisionally base, see above); anything not
        // constructible → TypeError.
        let super_field = match &super_ {
            Value::Undefined => {
                return Err(
                    "TypeError: Class extends value is not a constructor or null".into(),
                )
            }
            Value::Null => Value::Undefined,
            other => {
                if !is_constructible_value(&self.heap, other) {
                    return Err(
                        "TypeError: Class extends value is not a constructor or null".into(),
                    );
                }
                other.clone()
            }
        };
        // The class object's own shape. `name`/`length` are deliberately NOT
        // pre-created here: the lowerer defines them (non-writable, via the
        // `«nw»` marker) AFTER the class body's static members are known, so
        // a `static get name()`/`static get length()` accessor can shadow
        // them. A pre-created plain slot would win the property read and
        // hide the accessor. Enumeration order is restored by
        // `ops_objects::order_class_names`.
        let shape = self.heap.create_shape(
            "Class".into(),
            vec!["«ctor»".into(), "prototype".into(), "«super»".into()],
            vec![crate::vm::helpers::dynamic_field_type(); 3],
            FLAG_CLASS,
            crate::vm::helpers::object_elem_kind(),
        );
        let class_obj = self.heap.allocate(shape, 3);
        {
            let h = heap_get_mut(&mut self.heap, class_obj)?;
            h.fields[2] = super_field.clone();
        }
        // Static inheritance: a Class superclass becomes the class object's
        // own prototype. Every other case (no heritage clause, `extends
        // null`, a builtin or closure superclass the VM cannot link to)
        // inherits from Function.prototype — that is where
        // `bind`/`call`/`apply` live, and ES ClassDefinitionEvaluation sets
        // constructorParent to %Function.prototype% for both no-clause and
        // `extends null` (node: `Object.getPrototypeOf(class D extends null
        // {}) === Function.prototype` is true; only D.prototype's proto is
        // null, which `vm_super_proto` handles).
        match &super_field {
            Value::Object(parent) if is_class(&self.heap, *parent) => {
                set_proto_link(heap_get_mut(&mut self.heap, class_obj)?, Some(*parent));
            }
            _ => {
                let fp = self.builtin_proto_for("Function");
                set_proto_link(heap_get_mut(&mut self.heap, class_obj)?, Some(fp));
            }
        }
        Ok(Value::Object(class_obj))
    }

    /// `super_proto rd, rs` — the proto for a class's `prototype` object.
    /// `Undefined` means "no heritage clause" (`class C {}`), whose
    /// `prototype` inherits from Object.prototype; `Null` means an explicit
    /// `class C extends null`, whose `prototype` inherits from **null** (ES
    /// ClassDefinitionEvaluation: `protoParent` is null, so `super.m` in a
    /// member throws a TypeError instead of reaching Object.prototype).
    ///
    /// This is also where `extends null` derivedness is RECORDED. The lowerer
    /// sends `Undefined` to this opcode when there is no heritage clause and
    /// the heritage value (a bare `Null`) when there is one, so this single
    /// instruction is the only place that can tell `class C {}` from
    /// `class C extends null {}` — `NewClass` receives the same `Value::Null`
    /// for both. A `Null` here therefore upgrades the freshly allocated class
    /// object's `«super»` slot to [`HERITAGE_NULL_SENTINEL`], which every
    /// derivedness predicate reads as "derived" (see `vm_new_class`).
    pub fn vm_super_proto(&mut self, super_: Value) -> Result<Value, String> {
        if matches!(super_, Value::Null) {
            self.record_null_heritage_derived();
        }
        match &super_ {
            Value::Undefined => {
                // No heritage clause: class.prototype.__proto__ = Object.prototype
                let p = self.object_prototype();
                Ok(Value::Object(p))
            }
            Value::Null => Ok(Value::Null),
            Value::Object(o) => {
                if is_class(&self.heap, *o) {
                    Ok(match self.class_prototype(*o) {
                        Some(p) => Value::Object(p),
                        None => Value::Null,
                    })
                } else if crate::vm::helpers::is_closure(&self.heap, *o)
                    || crate::vm::helpers::has_bound_function_fields(&self.heap, *o)
                {
                    // Plain-function (or bound-function) superclass: the
                    // class's `prototype` object inherits from the
                    // function's own `prototype` (spec: class heritage).
                    match self.vm_get_prop(super_.clone(), Value::String("prototype".into())) {
                        Ok(Value::Object(p)) => Ok(Value::Object(p)),
                        _ => {
                            let p = self.object_prototype();
                            Ok(Value::Object(p))
                        }
                    }
                } else {
                    // Non-class superclass: fall back to Object.prototype
                    let p = self.object_prototype();
                    Ok(Value::Object(p))
                }
            }
            Value::BuiltinMethod { method, .. }
                if is_constructible_builtin(method)
                    || crate::vm::helpers::is_error_ctor(method)
                    || method == "Symbol" =>
            {
                let p = self.builtin_proto_for(method);
                Ok(Value::Object(p))
            }
            _ => {
                // Fallback to Object.prototype
                let p = self.object_prototype();
                Ok(Value::Object(p))
            }
        }
    }

    /// Record `extends null` derivedness on the class object being defined.
    ///
    /// Called from `vm_super_proto` when the heritage expression evaluated to
    /// `null`. At that instant exactly one class in the enclosing frame is
    /// mid-definition, and it is identifiable two ways:
    ///
    /// * its shape is `"Class"`, and
    /// * its `«ctor»` slot (field 0) is still `Undefined`, because the lowerer
    ///   emits the constructor closure (`ClosureEnv` + `«ctor»` `SetProp`)
    ///   only *after* `SuperProto`, while every earlier class in the same
    ///   frame has already had its constructor installed.
    ///
    /// That makes a nested class in a heritage expression (`class A extends
    /// (class B extends null {}) {}`) resolve to the inner one — `B`'s
    /// `SuperProto` runs before `A` is even allocated — and a nested class in
    /// a member body (`class A { m(){ return class B extends null {}; } }`)
    /// resolve to `B`, because by then `A`'s constructor is installed.
    ///
    /// Failing to find the class object leaves the provisional
    /// `Value::Undefined` in place, which reads back as a base class — the
    /// status quo before this fix, never a new failure. Registers are scanned
    /// in ascending order and the last match wins, which is the most recently
    /// allocated and therefore the class currently being defined.
    fn record_null_heritage_derived(&mut self) {
        let in_progress: Option<ObjectRef> = {
            let Some(f) = self.frames.last() else { return };
            let mut found: Option<ObjectRef> = None;
            for v in f.regs.iter() {
                let Value::Object(o) = v else { continue };
                if crate::vm::helpers::shape_name_ref(&self.heap, *o) != Some("Class") {
                    continue;
                }
                let Ok(h) = heap_get(&self.heap, *o) else { continue };
                if h.fields.first().is_some_and(|c| matches!(c, Value::Undefined)) {
                    found = Some(*o);
                }
            }
            found
        };
        if let Some(co) = in_progress {
            if let Ok(h) = heap_get_mut(&mut self.heap, co) {
                if let Some(slot) = h.fields.get_mut(2) {
                    *slot = HERITAGE_NULL_SENTINEL;
                }
            }
        }
    }

    /// The name a `super()` failure reports for a class: its own `name`
    /// property, `"anonymous class"` when absent (node's wording for a class
    /// expression with no inferred name). Read from the raw own field rather
    /// than through `vm_get_prop` so a `static get name()` accessor is never
    /// invoked from an error path — node reports the source name there, and
    /// either way an accessor must not run while unwinding.
    fn class_display_name(&self, class_obj: ObjectRef) -> String {
        let Ok(h) = heap_get(&self.heap, class_obj) else {
            return "anonymous class".into();
        };
        let Some(shape) = self.heap.get_shape(h.shape_id) else {
            return "anonymous class".into();
        };
        let Some(slot) = crate::vm::ops_objects::cached_own_field_slot(&self.heap, shape, "name")
        else {
            return "anonymous class".into();
        };
        match h.fields.get(slot) {
            Some(Value::String(s)) if !s.is_empty() => s.to_string(),
            _ => "anonymous class".into(),
        }
    }

    /// An *object* the heap brands callable: a class, a closure object, a
    /// bound function, a proxy — plus `%Function.prototype%`, which the spec
    /// makes a built-in function object even though the VM gives it a plain
    /// `FunctionPrototype` shape (test262 `instanceof/prototype-getter-*`).
    /// Identity is the durable test: storing `Function.prototype.prototype`
    /// transitions the shape away from that name.
    pub fn vm_is_callable_object(&self, o: ObjectRef) -> bool {
        if crate::vm::helpers::shape_name_ref(&self.heap, o) == Some("Class")
            || is_closure(&self.heap, o)
            || self.vm_is_proxy(&Value::Object(o))
            // A bound function object (`Function.prototype.bind`) carries the
            // callable triple in its own slots and is callable per ES §10.4.1
            // — the shape-name test above cannot see it, so before this it was
            // rejected as a right-hand side ("is not callable") even though
            // node answers `new C() instanceof C.bind(null)` with `true`.
            || crate::vm::helpers::is_bound_function_object(&self.heap, o)
        {
            return true;
        }
        self.builtin_protos.get("Function").copied() == Some(o)
            || crate::vm::helpers::shape_name_ref(&self.heap, o) == Some("FunctionPrototype")
    }

    /// True for `%Function.prototype%` specifically — the one callable whose
    /// `prototype` is an ordinary installable property rather than a
    /// non-writable own data property of a function object.
    pub fn vm_is_function_prototype(&self, o: ObjectRef) -> bool {
        self.builtin_protos.get("Function").copied() == Some(o)
            || crate::vm::helpers::shape_name_ref(&self.heap, o) == Some("FunctionPrototype")
    }

    /// `IsCallable` (ES §7.2.3): a closure value, a builtin method, or an
    /// object the heap brands callable (a class, a closure object, a bound
    /// function, a proxy — `call_function_value` dispatches all of them).
    pub fn vm_value_is_callable(&self, v: &Value) -> bool {
        match v {
            Value::Closure { .. } | Value::BuiltinMethod { .. } => true,
            Value::Object(o) => self.vm_is_callable_object(*o),
            _ => false,
        }
    }

    /// OrdinaryHasInstance's chain walk (ES §7.3.19 steps 7a–7d): repeat
    /// `O = O.[[GetPrototypeOf]]()` until it is null (false) or SameValue(P, O)
    /// (true). Bounded by the heap's object count so a corrupted cycle cannot
    /// spin forever.
    pub(crate) fn vm_instanceof_walk(&self, inst: ObjectRef, target: ObjectRef) -> Result<bool, String> {
        let mut cur = self.instanceof_proto_of(inst)?;
        let mut hops = 0usize;
        while let Some(p) = cur {
            hops += 1;
            if hops > 256 {
                return Ok(false);
            }
            if p == target {
                return Ok(true);
            }
            cur = self.instanceof_proto_of(p)?;
        }
        Ok(false)
    }

    /// One `[[GetPrototypeOf]]` hop of [`Self::vm_instanceof_walk`].
    ///
    /// For an ordinary object this is the raw heap link. A Proxy owns no such
    /// link (`vm_make_proxy` stores only `«proxyTarget»/«proxyHandler»`), and ES
    /// §7.3.19 walks the object's *observable* prototype: a Proxy without a
    /// `getPrototypeOf` trap forwards to its target. Without this the walk
    /// stopped dead at every Proxy, so `new Proxy({}, {}) instanceof Object`
    /// (node: `true`) and `new Proxy(fn, {}) instanceof Function` were wrong.
    ///
    /// The trap itself cannot run from this synchronous walk, so a handler that
    /// MAY carry one is a clean, catchable refusal instead of a guessed answer.
    fn instanceof_proto_of(&self, o: ObjectRef) -> Result<Option<ObjectRef>, String> {
        let h = heap_get(&self.heap, o)?;
        if h.flags & crate::runtime::object::PROXY_INSTANCE == 0 {
            return Ok(proto_of(h));
        }
        let target = h.fields.first().cloned().unwrap_or(Value::Undefined);
        let handler = h.fields.get(1).cloned().unwrap_or(Value::Undefined);
        if self.instanceof_may_have_trap(&handler, "getPrototypeOf") {
            return Err(
                "TypeError: Proxy getPrototypeOf requires a suspended VM continuation".to_string(),
            );
        }
        match target {
            // A trap-free forward: the observable prototype IS the target's.
            Value::Object(t) => self.instanceof_proto_of(t),
            _ => Err("TypeError: Proxy getPrototypeOf requires a suspended VM continuation"
                .to_string()),
        }
    }

    /// May `GetMethod(handler, name)` answer a callable this synchronous walk is
    /// not allowed to run? The same conservative chain scan `ops_objects`
    /// applies to Proxy forwards: an own field, an own `«get»`/`«set»` accessor
    /// slot, a named sidecar entry or a Proxy anywhere on the chain all answer
    /// `true`; a chain ending in `null` with none of them answers `false`.
    fn instanceof_may_have_trap(&self, handler: &Value, name: &str) -> bool {
        let mut cur = match handler {
            Value::Object(o) => Some(*o),
            // A non-object handler is a revoked Proxy: never guess.
            _ => return true,
        };
        for _ in 0..256 {
            let Some(o) = cur else { return false };
            let Ok(h) = heap_get(&self.heap, o) else { return true };
            if h.flags & crate::runtime::object::PROXY_INSTANCE != 0 {
                return true;
            }
            if let Some(shape) = self.heap.get_shape(h.shape_id) {
                // Borrowed prefix compares: no `«get»…/«set»…` String is
                // materialised per hop on the `instanceof` path.
                if shape.field_names.iter().any(|f| {
                    f == name
                        || f.strip_prefix("«get»") == Some(name)
                        || f.strip_prefix("«set»") == Some(name)
                }) {
                    return true;
                }
            }
            if self
                .heap
                .array_named(o)
                .is_some_and(|entries| entries.iter().any(|(k, _)| k == name))
            {
                return true;
            }
            cur = proto_of(h);
        }
        true
    }

    /// ES §7.3.19 OrdinaryHasInstance step 4: `Get(C, "prototype")` **fires
    /// accessors**. `%Function.prototype%` is the one callable whose
    /// `prototype` is an ordinary installable property rather than a
    /// non-configurable data property, so it is the only right-hand side that
    /// can reach this path (test262 `instanceof/prototype-getter-with-object`).
    ///
    /// Returns `Ok(false)` when `prototype` is a plain data property, so the
    /// caller runs the ordinary walk. Returns `Ok(true)` when the answer was
    /// written to `dst`, or when a getter frame was pushed — in which case
    /// `finish_call`'s `InstanceOf` arm resumes the walk.
    pub fn vm_instanceof_proto_getter(
        &mut self,
        module: &BytecodeModule,
        dst: Reg,
        l: &Value,
        r: &Value,
    ) -> Result<bool, String> {
        use crate::vm::ops_async::BuiltinOutcome;
        let obj = match r {
            Value::Object(o) if self.vm_is_function_prototype(*o) => *o,
            _ => return Ok(false),
        };
        // This RHS is `%Function.prototype%`, so it is not the class object a
        // parked verdict was proved for: drop the park before the getter arm
        // can run guest code and leave it undelivered.
        INSTANCEOF_PARK.with(|p| p.set(None));
        // OrdinaryHasInstance step 3 runs BEFORE step 4: a non-Object left
        // operand is never an instance, and `prototype` is never read — so a
        // throwing `prototype` getter must not fire for `0 instanceof F`
        // (test262 `instanceof/prototype-getter-with-primitive`).
        if !matches!(
            l,
            Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. }
        ) {
            return Ok(false);
        }
        let proto_v = match self.vm_get_prop_or_accessor(
            Value::Object(obj),
            Value::String("prototype".into()),
        )? {
            crate::vm::ops_classes::PropOutcome::Value(v) => v,
            crate::vm::ops_classes::PropOutcome::Getter(getter, recv) => {
                {
                    // The getter frame is pushed on top of the caller that is
                    // executing this `instanceof`, so the caller's depth is the
                    // resume key.
                    let depth = self.frames.len();
                    self.pending_iop.push((depth, dst, l.clone(), r.clone()));
                }
                match self.call_function_value(module, getter, recv, Vec::new())? {
                    BuiltinOutcome::Direct(v) => {
                        // Answered without suspending: the parked walk entry is
                        // not consumed by any resume, so drop it here — a stale
                        // entry would be mistaken for the next `instanceof`'s
                        // prototype walk in this same frame.
                        self.pending_iop.pop();
                        v
                    }
                    BuiltinOutcome::Pushed => return Ok(true),
                    BuiltinOutcome::Raise(reason) => {
                        self.pending_iop.pop();
                        self.unwind(module, reason)?;
                        return Ok(true);
                    }
                }
            }
        };
        // The getter answered without pushing a frame (a builtin getter):
        // finish the walk here rather than parking.
        let target = self.vm_instanceof_prototype_value(proto_v)?;
        let inst = match l {
            Value::Object(o) => *o,
            // OrdinaryHasInstance step 3: a non-Object left operand is
            // never an instance, and `prototype` is never even read.
            _ => {
                self.instance_of_answer(dst, false)?;
                return Ok(true);
            }
        };
        let answer = self.vm_instanceof_walk(inst, target)?;
        self.instance_of_answer(dst, answer)?;
        Ok(true)
    }

    /// OrdinaryHasInstance's `prototype` step (ES §7.3.20 step 3): `Get(C,
    /// "prototype")` must answer an Object, or the operator throws. Reached
    /// for every *object* left operand — a function operand included, which
    /// is why `(function(){}) instanceof F` throws when `F.prototype` is a
    /// string (test262 `instanceof/S15.3.5.3_A2_T6`).
    fn vm_instanceof_prototype(&mut self, r: &Value) -> Result<ObjectRef, String> {
        let proto_v = self.vm_get_prop(r.clone(), Value::String("prototype".into()))?;
        self.vm_instanceof_prototype_value(proto_v)
    }

    /// The `Type(P) is not Object` half of OrdinaryHasInstance step 6.
    pub(crate) fn vm_instanceof_prototype_value(&self, v: Value) -> Result<ObjectRef, String> {
        match v {
            Value::Object(p) => Ok(p),
            _ => Err(
                "TypeError: Function has non-object prototype in instanceof check".to_string(),
            ),
        }
    }

    /// Write the operator's boolean answer to `dst` **and advance the executing
    /// instruction**.
    ///
    /// `exec_rest`'s `InstanceOf` arm hands the whole operator to
    /// `vm_instance_of_handler` and returns without stepping when it answers
    /// `Ok(true)`, so a body that writes `dst` itself must advance the PC too —
    /// otherwise the same `instanceof` re-executes forever. Two such spins were
    /// live before this helper: a native `@@hasInstance` handler
    /// (`Object.defineProperty(o, Symbol.hasInstance, {value: Array.isArray});
    /// 1 instanceof o`) and an installed `Function.prototype.prototype`
    /// (`Function.prototype.prototype = {}; ({}) instanceof Function.prototype`).
    /// Both now answer node's value once instead of hanging.
    #[inline]
    fn instance_of_answer(&mut self, dst: Reg, answer: bool) -> Result<(), String> {
        let pc = self.frames.last().ok_or("empty frame stack")?.pc;
        self.set_reg(dst, Value::Bool(answer))?;
        self.step(pc);
        Ok(())
    }

    /// ES §13.10.2 `InstanceofOperator(V, target)` — the complete operator:
    ///
    /// 1. a non-object right-hand side is a `TypeError` (node words this one
    ///    "is not an object", and the non-callable *object* case below "is not
    ///    callable"; both spellings are preserved verbatim);
    /// 2. `GetMethod(R, @@hasInstance)` runs **before** `IsCallable(R)`, so a
    ///    plain object carrying `[Symbol.hasInstance]` is a valid right-hand
    ///    side, its return value — not the prototype walk — is the answer
    ///    (test262 `instanceof/symbol-hasinstance-*`), and a *primitive* left
    ///    operand still runs the handler (node: `1 instanceof
    ///    {[Symbol.hasInstance]: () => true}` is `true`). For a Proxy
    ///    right-hand side the lookup is `[[Get]]`, so its `get` trap decides
    ///    the handler and must run;
    /// 3. the handler is called with `this` = R, `ToBoolean` of its result is
    ///    the answer (ES step 4a);
    /// 4. otherwise `IsCallable(R)` then `OrdinaryHasInstance`, whose step 2
    ///    recurses through a bound function's `[[BoundTargetFunction]]` with
    ///    the *public* operator, so the bound target's own `@@hasInstance` is
    ///    consulted (node runs `B`'s static handler for `1 instanceof
    ///    B.bind(null)`).
    ///
    /// Returns `Ok(false)` only when the remainder is `OrdinaryHasInstance` on
    /// a plain (non-Proxy, non-bound) callable, which `vm_instance_of` answers
    /// with its realm/brand fast paths. `Ok(true)` means the answer was written
    /// to `dst` — or parked, in which case `finish_call`'s `InstanceOf` arm
    /// completes it.
    ///
    /// The plain-function fast path answers `Ok(false)` without writing `dst`:
    /// it parks the verdict in [`INSTANCEOF_PARK`], and the caller's own
    /// `vm_instance_of` call delivers it. Every other arm that answers writes
    /// `dst` and returns `Ok(true)`.
    pub fn vm_instance_of_handler(
        &mut self,
        module: &BytecodeModule,
        dst: Reg,
        l: &Value,
        r: &Value,
    ) -> Result<bool, String> {
        let gen = next_instanceof_gen();
        INSTANCEOF_PARK.with(|p| p.set(None));
        if let (Value::Object(inst), Value::Object(cls)) = (l, r) {
            if let Some(answer) = self.instanceof_plain_function_fast(*inst, *cls) {
                INSTANCEOF_PARK.with(|p| p.set(Some((gen, *inst, *cls, answer))));
                return Ok(false);
            }
        }
        self.vm_instance_of_operator(module, dst, l, r, 0)
    }

    /// The `obj instanceof F` fast path for the dominant right-hand side: an
    /// ordinary function object.
    ///
    /// The full operator resolves `GetMethod(F, @@hasInstance)` first, and that
    /// lookup materialises a formatted `PropKey`, a key `Value::String` and a
    /// cloned `BuiltinMethod` (with its boxed receiver and owned `String`) per
    /// evaluation — millions of allocations when it runs in a loop that always
    /// reaches the same answer. Three invariants make the lookup's result
    /// decidable from immutable metadata instead:
    ///
    /// * the closure's shape carries no engine accessor/method marker, is not
    ///   a Proxy, and carries no `@@hasInstance` slot, so `GetMethod` cannot
    ///   run guest code and cannot answer a handler — an installed one is
    ///   always a shape transition, so the hash pass cannot miss it;
    /// * its `[[Prototype]]` IS the canonical `%Function.prototype%`, whose
    ///   `@@hasInstance` is a non-configurable, non-writable data property and
    ///   is therefore permanently `FunctionProto.hasInstance`
    ///   (`Object.defineProperty` on it is rejected);
    /// * `prototype` is an own data field of that shape holding an object.
    ///
    /// `GetMethod` is then undefined-or-canonical, so ES §13.10.2 continues to
    /// `OrdinaryHasInstance`: the answer is exactly "is `F.prototype` in the
    /// left operand's `[[Prototype]]` chain", and the raw heap prototype links
    /// walked below are what that operator's own `[[GetPrototypeOf]]` hops
    /// answer for every non-Proxy object. `None` means "not provable from
    /// metadata": the caller runs the full operator, which owns every
    /// accessor, Proxy, bound-function and error case.
    fn instanceof_plain_function_fast(&self, inst: ObjectRef, cls: ObjectRef) -> Option<bool> {
        let ch = self.heap.try_get(cls)?;
        let shape = self.heap.get_shape(ch.shape_id)?;
        // `FLAG_CLOSURE` lives in the shape (a transition shape, `shape+…`,
        // keeps its parent's flags), so this is the same test `is_closure`
        // makes — the object header's `flags` word is not the brand.
        if shape.flags & FLAG_CLOSURE == 0 {
            return None;
        }
        // A Proxy's `[[Get]]`/`[[GetPrototypeOf]]` are trap-observable, so the
        // whole operator owns a Proxy right-hand side.
        if ch.flags & crate::runtime::object::PROXY_INSTANCE != 0 {
            return None;
        }
        // An engine accessor/method marker (`«get»…`, `«set»…`, `«m»…`) hides
        // guest code behind the `@@hasInstance` lookup or the `prototype` read.
        // The shape stores that fact, so the test costs the same on any width.
        if shape.has_special_names {
            return None;
        }
        let (has_instance, has_instance_hash, proto_hash) = {
            let names = plain_function_names()?;
            (names.has_instance.as_str(), names.has_instance_hash, names.prototype_hash)
        };
        let hashes = shape.field_hashes.as_slice();
        if hashes.len() != shape.field_names.len() {
            return None;
        }
        // One hash-gated pass over the own names: an own `@@hasInstance`
        // shadows the canonical one (and sends the operator down the call
        // path), and `prototype` must be an own DATA field — an accessor slot
        // is spelled `«get»prototype` and is already excluded above, so this is
        // exactly `Get(C, "prototype")` for the shapes that reach it.
        //
        // Both target hashes are hoisted into locals and each field costs one
        // hash load plus two register compares, so a descriptor of any width is
        // walked without dereferencing a single field name; only a hash hit
        // re-verifies (and `prototype` is the sole hit on the common shape).
        let mut proto_slot = None;
        for slot in 0..hashes.len() {
            let h = hashes[slot];
            if h == has_instance_hash {
                if crate::runtime::value::field_name_eq(&shape.field_names[slot], has_instance) {
                    return None;
                }
            } else if h == proto_hash
                && crate::runtime::value::field_name_eq(&shape.field_names[slot], "prototype")
            {
                proto_slot = Some(slot);
            }
        }
        // `%Function.prototype%` identity, not merely a same-shaped object. A
        // class object that IS `%Function.prototype%` (only reachable by
        // retargeting its own `[[Prototype]]`) must stay out: the operator
        // then takes the `prototype`-getter arm, which is never where a parked
        // verdict may be delivered.
        let fn_proto = self.builtin_protos.get("Function").copied();
        if fn_proto.is_none() || proto_of(ch) != fn_proto || fn_proto == Some(cls) {
            return None;
        }
        let target = match ch.fields.get(proto_slot?) {
            Some(Value::Object(p)) => *p,
            _ => return None,
        };
        let mut cur = inst;
        for _ in 0..256 {
            let h = self.heap.try_get(cur)?;
            if h.flags & crate::runtime::object::PROXY_INSTANCE != 0 {
                // A Proxy's observable `[[GetPrototypeOf]]` can forward to its
                // target (or run a trap): the full operator owns that walk.
                return None;
            }
            match proto_of(h) {
                Some(p) if p == target => return Some(true),
                Some(p) => cur = p,
                None => return Some(false),
            }
        }
        None
    }

    /// The operator body behind [`Self::vm_instance_of_handler`]; `depth` counts
    /// bound-function links so ES §7.3.19 step 2's recursion (which re-runs the
    /// public operator on `[[BoundTargetFunction]]`) cannot outgrow the stack.
    fn vm_instance_of_operator(
        &mut self,
        module: &BytecodeModule,
        dst: Reg,
        l: &Value,
        r: &Value,
        depth: u32,
    ) -> Result<bool, String> {
        use crate::vm::ops_async::BuiltinOutcome;
        if depth > 64 {
            // Fail closed: a chain this deep is not a shape real code produces.
            return Err("TypeError: bound function chain too deep for instanceof".to_string());
        }
        // ES §13.10.2 step 1. Closures and bound-function objects are objects.
        if !matches!(
            r,
            Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. }
        ) {
            return Err(
                "TypeError: Right-hand side of 'instanceof' is not an object".to_string(),
            );
        }
        // A native builtin cannot carry @@hasInstance: the VM's natives have no
        // [[Set]] path (`Array.foo = 1` leaves `Array.foo` undefined) and
        // inherit no `Function.prototype[@@hasInstance]`, so the lookup could
        // only answer `undefined` — and it is the hottest `instanceof` RHS. Its
        // realm and brand handling lives in `vm_instance_of`.
        if matches!(r, Value::BuiltinMethod { .. }) {
            return Ok(false);
        }
        let Some(handler) = self.vm_instanceof_has_instance(module, dst, l, r)? else {
            // Parked for the `get` trap / `@@hasInstance` getter, or the lookup
            // raised and has already been unwound: handled either way.
            return Ok(true);
        };
        if matches!(handler, Value::Undefined | Value::Null) {
            return self.vm_instance_of_ordinary(module, dst, l, r, depth);
        }
        // GetMethod (ES §7.3.9) rejects a non-callable, non-nullish answer
        // before OrdinaryHasInstance is reached.
        if !self.vm_value_is_callable(&handler) {
            return Err("TypeError: @@hasInstance is not callable".to_string());
        }
        // The inherited Function.prototype[@@hasInstance] IS
        // OrdinaryHasInstance — short-circuit the builtin frame for the hottest
        // right-hand side in the language. `vm_instance_of_ordinary` still
        // applies the bound-target recursion, so a bound function's target is
        // asked for its own `@@hasInstance`.
        if let Value::BuiltinMethod { method, .. } = &handler {
            if method == "FunctionProto.hasInstance" {
                return self.vm_instance_of_ordinary(module, dst, l, r, depth);
            }
        }
        match self.call_function_value(module, handler, r.clone(), vec![l.clone()])? {
            BuiltinOutcome::Direct(v) => {
                // ES §13.10.2 step 4a: ToBoolean of the handler's result.
                let b = crate::vm::helpers::to_boolean_heap(&self.heap, &v);
                self.instance_of_answer(dst, b)?;
                Ok(true)
            }
            BuiltinOutcome::Pushed => Ok(true),
            BuiltinOutcome::Raise(reason) => {
                self.unwind(module, reason)?;
                Ok(true)
            }
        }
    }

    /// `GetMethod(R, @@hasInstance)` (ES §7.3.9) for `instanceof`.
    ///
    /// `Ok(None)` means the answer is already in flight: either a frame was
    /// pushed for the `get` trap / getter — the parked `pending_mcall` makes
    /// `finish_call`'s `InstanceOf` arm call the resulting handler with
    /// `this` = R and `args` = [LHS], which is exactly ES §13.10.2 step 4a —
    /// or the lookup raised and has been unwound. `Ok(Some(v))` is the handler
    /// value (`undefined` when the right-hand side carries none).
    fn vm_instanceof_has_instance(
        &mut self,
        module: &BytecodeModule,
        dst: Reg,
        l: &Value,
        r: &Value,
    ) -> Result<Option<Value>, String> {
        use crate::vm::ops_async::BuiltinOutcome;
        let sym = crate::runtime::symbol::well_known_symbol("hasInstance")
            .ok_or("internal: missing @@hasInstance symbol")?;
        // A Proxy's [[Get]] is trap-observable, so the trap-free walk is not
        // the lookup: the `get` trap decides the handler. A handler that
        // provably carries no `get` trap forwards to the target synchronously
        // (the exact spec answer, and the common `new Proxy(fn, {})` case); any
        // other handler needs the trap, which `Reflect.get` runs and which may
        // suspend on a guest callable.
        if self.vm_is_proxy(r) {
            if let Value::Object(p) = r {
                let revoked = match heap_get(&self.heap, *p) {
                    Ok(h) => !h
                        .fields
                        .get(1)
                        .is_some_and(|hv| self.reflect_object(hv)),
                    Err(_) => true,
                };
                if revoked {
                    // node's wording for a revoked Proxy right-hand side.
                    return Err(
                        "TypeError: Cannot perform 'get' on a proxy that has been revoked"
                            .to_string(),
                    );
                }
            }
            // The trap-free forward declines (with a TypeError) for every case
            // that needs guest code; parking below then runs the real trap.
            if let Ok(v) = self.vm_get_prop_proxy_aware(r.clone(), Value::Symbol(sym)) {
                return Ok(Some(v));
            }
            {
                let f = self.frames.last_mut().ok_or("empty frame stack")?;
                f.pending_mcall = Some((dst, r.clone(), vec![l.clone()]));
            }
            return match self.vm_proxy_opcode(
                module,
                "Reflect.get",
                vec![r.clone(), Value::Symbol(sym)],
                false,
            )? {
                BuiltinOutcome::Direct(v) => {
                    // Answered without suspending: drop the parked dispatch and
                    // let the operator decide what the handler is.
                    if let Some(f) = self.frames.last_mut() {
                        f.pending_mcall = None;
                    }
                    Ok(Some(v))
                }
                BuiltinOutcome::Pushed => Ok(None),
                BuiltinOutcome::Raise(reason) => {
                    if let Some(f) = self.frames.last_mut() {
                        f.pending_mcall = None;
                    }
                    self.unwind(module, reason)?;
                    Ok(None)
                }
            };
        }
        match self.vm_get_prop_or_accessor(r.clone(), Value::Symbol(sym))? {
            crate::vm::ops_classes::PropOutcome::Value(v) => Ok(Some(v)),
            // An accessor @@hasInstance: run the getter with `this` = r first
            // and dispatch whatever it produces — the same parked-call shape
            // `CallMethod` uses for `obj.m(...)`.
            crate::vm::ops_classes::PropOutcome::Getter(getter, recv) => {
                {
                    let f = self.frames.last_mut().ok_or("empty frame stack")?;
                    f.pending_mcall = Some((dst, r.clone(), vec![l.clone()]));
                }
                match self.call_function_value(module, getter, recv, Vec::new())? {
                    BuiltinOutcome::Direct(v) => {
                        if let Some(f) = self.frames.last_mut() {
                            f.pending_mcall = None;
                        }
                        Ok(Some(v))
                    }
                    BuiltinOutcome::Pushed => Ok(None),
                    BuiltinOutcome::Raise(reason) => {
                        if let Some(f) = self.frames.last_mut() {
                            f.pending_mcall = None;
                        }
                        self.unwind(module, reason)?;
                        Ok(None)
                    }
                }
            }
        }
    }

    /// `R.[[BoundTargetFunction]]` when `r` is a bound function object.
    /// `Function.prototype.bind` installs the `«target»/«this»/«args»` triple
    /// in the object's own slots, so this is one shape probe plus one slot
    /// read and no guest code.
    fn vm_instanceof_bound_target(&self, r: &Value) -> Option<Value> {
        let Value::Object(o) = r else { return None };
        if !crate::vm::helpers::is_bound_function_object(&self.heap, *o) {
            return None;
        }
        heap_get(&self.heap, *o).ok()?.fields.first().cloned()
    }

    /// `OrdinaryHasInstance(C, O)` (ES §7.3.19) for the cases that need the
    /// operator's own machinery: step 2 (bound function → recurse through the
    /// public `InstanceofOperator`) and steps 4–5 for a Proxy, whose
    /// `prototype` is read through a trap-observable `[[Get]]`. Every other
    /// right-hand side falls through to `vm_instance_of`.
    fn vm_instance_of_ordinary(
        &mut self,
        module: &BytecodeModule,
        dst: Reg,
        l: &Value,
        r: &Value,
        depth: u32,
    ) -> Result<bool, String> {
        use crate::vm::ops_async::BuiltinOutcome;
        // ES §7.3.19 step 1 (also ES §13.10.2 step 5).
        if !self.vm_value_is_callable(r) {
            return Err(
                "TypeError: Right-hand side of 'instanceof' is not callable".to_string(),
            );
        }
        // ES §7.3.19 step 2: `InstanceofOperator(O, C.[[BoundTargetFunction]])`
        // — the @@hasInstance lookup is re-run on the bound target, so a bound
        // function RHS is neither "not callable" nor an ordinary prototype
        // source. Recursion (one level per bound link) is what makes a
        // single- and double-bound RHS answer node-identically.
        //
        // The nested call may end in the canonical `[[HasInstance]]`
        // fall-through (`Ok(false)`), and that answer MUST NOT be handed back to
        // the caller: the interpreter would replay `vm_instance_of` with the
        // BOUND FUNCTION as the right-hand side, read its (absent) `prototype`
        // and throw `Function has non-object prototype in instanceof check` —
        // exactly the regression `new C() instanceof C.bind(null)` reported on
        // artifact e07a5d5f. Complete the target's path here instead.
        if let Some(target) = self.vm_instanceof_bound_target(r) {
            if self.vm_instance_of_operator(module, dst, l, &target, depth + 1)? {
                return Ok(true);
            }
            if self.vm_instanceof_proto_getter(module, dst, l, &target)? {
                return Ok(true);
            }
            let answer = self.vm_instance_of(l.clone(), target)?;
            self.instance_of_answer(dst, answer)?;
            return Ok(true);
        }
        // ES §7.3.19 step 3: a non-object left operand is never an instance,
        // and `prototype` is never read — so a throwing `prototype` getter
        // must not fire for `0 instanceof F` (test262
        // `instanceof/prototype-getter-with-primitive`).
        if !matches!(
            l,
            Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. }
        ) {
            self.instance_of_answer(dst, false)?;
            return Ok(true);
        }
        // ES §7.3.19 steps 4–5 for a Proxy: `Get(C, "prototype")` runs the
        // `get` trap. The walk that follows is parked in `pending_iop`, the
        // same resume shape `vm_instanceof_proto_getter` uses for an accessor.
        if self.vm_is_proxy(r) {
            let depth = self.frames.len();
            self.pending_iop.push((depth, dst, l.clone(), r.clone()));
            return match self.vm_proxy_opcode(
                module,
                "Reflect.get",
                vec![r.clone(), Value::String("prototype".into())],
                false,
            )? {
                BuiltinOutcome::Direct(v) => {
                    self.pending_iop.pop();
                    let target = self.vm_instanceof_prototype_value(v)?;
                    let answer = match l {
                        Value::Object(inst) => self.vm_instanceof_walk(*inst, target)?,
                        _ => false,
                    };
                    self.instance_of_answer(dst, answer)?;
                    Ok(true)
                }
                BuiltinOutcome::Pushed => Ok(true),
                BuiltinOutcome::Raise(reason) => {
                    self.pending_iop.pop();
                    self.unwind(module, reason)?;
                    Ok(true)
                }
            };
        }
        // Plain callable RHS: the canonical `[[HasInstance]]` in
        // `vm_instance_of` (realm split, class prototype, chain walks for
        // %Object.prototype% / %Function.prototype%, accessor `prototype`).
        Ok(false)
    }

    /// `instance_of rd, rl, rr` — HasInstance, mirroring the reference binop.
    pub fn vm_instance_of(&mut self, l: Value, r: Value) -> Result<bool, String> {
        // Deliver a verdict parked by the immediately preceding
        // `vm_instance_of_handler` (see [`INSTANCEOF_PARK`]): the handler
        // proved this exact pair from shape metadata, and the operator reaches
        // here without running guest code in between.
        let gen = next_instanceof_gen();
        if let (Value::Object(li), Value::Object(ri)) = (&l, &r) {
            if let Some((park_gen, inst, cls, answer)) = INSTANCEOF_PARK.with(|p| p.get()) {
                if park_gen.wrapping_add(1) == gen && inst == *li && cls == *ri {
                    INSTANCEOF_PARK.with(|p| p.set(None));
                    return Ok(answer);
                }
            }
        }
        // Builtin functions have a real [[Realm]] and inherit that realm's
        // %Function.prototype% → %Object.prototype%. A foreign builtin
        // function is never an instance of the caller's Function/Object.
        // Keep the older single-realm branch below for ordinary closures.
        if let (Value::BuiltinMethod{method:left_method,..},
                Value::BuiltinMethod{method:right_method,..})=(&l,&r){
            let home_left=crate::vm::realms::split_realm_builtin(left_method)
                .map_or(0,|(home,_)|home);
            let (home_right,base_right)=
                crate::vm::realms::split_realm_builtin(right_method)
                    .unwrap_or((0,right_method.as_str()));
            if matches!(base_right,"Function"|"Object"){
                return Ok(home_left==home_right);
            }
        }
        if let Value::BuiltinMethod{method,..}=&r {
            if let Some((home,base))=crate::vm::realms::split_realm_builtin(method){
                return self.vm_home_instanceof(l,home,base);
            }
        }
        let r_callable = matches!(&r, Value::Closure { .. } | Value::BuiltinMethod { .. })
            || matches!(&r, Value::Object(o) if self.vm_is_callable_object(*o));
        if !r_callable {
            // ES §13.10.2 steps 1/4: a primitive right-hand side is "not an
            // object", an object one that is not callable is "not callable"
            // (node's two distinct wordings).
            return Err(if matches!(
                &r,
                Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. }
            ) {
                "TypeError: Right-hand side of 'instanceof' is not callable".to_string()
            } else {
                "TypeError: Right-hand side of 'instanceof' is not an object".to_string()
            });
        }
        if !matches!(
            &l,
            Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. }
        ) {
            return Ok(false);
        }
        if matches!(&l, Value::Closure { .. } | Value::BuiltinMethod { .. }) {
            if let Value::BuiltinMethod { method, .. } = &r {
                if method == "Function" || method == "Object" {
                    return Ok(true);
                }
            }
            // A function operand is still an Object, so OrdinaryHasInstance's
            // `prototype` check applies before the (unwalkable) chain: a
            // callable RHS whose `prototype` is not an object throws.
            self.vm_instanceof_prototype(&r)?;
            return Ok(false);
        }
        match (&l, &r) {
            (Value::Object(inst), Value::Object(cls)) => {
                if is_class(&self.heap, *cls) {
                    // A class with no prototype object can never be the
                    // target of the walk.
                    let Some(proto) = self.class_prototype(*cls) else {
                        return Ok(false);
                    };
                    return self.vm_instanceof_walk(*inst, proto);
                }
                // OrdinaryHasInstance for a callable-object RHS: walk the
                // instance's prototype chain for the RHS's `prototype`.
                // `%Function.prototype%` is callable too, and its
                // `prototype` is an ordinary (installable) data property.
                if is_closure(&self.heap, *cls) || self.vm_is_function_prototype(*cls) {
                    let target = self.vm_instanceof_prototype(&r)?;
                    return self.vm_instanceof_walk(*inst, target);
                }
                // Any other callable-object RHS — a Proxy of a function, a
                // bound function reached through the builtin `@@hasInstance`,
                // an exotic callable — is still OrdinaryHasInstance: read its
                // `prototype` and walk for it. The old unconditional `true`
                // made `({}) instanceof new Proxy(function(){}, {})` answer
                // `true` where node answers `false`. The read goes through the
                // Proxy-aware `[[Get]]`, which forwards when the handler
                // provably has no `get` trap and otherwise declines with a
                // catchable TypeError rather than inventing a value (this
                // bool-returning entry point cannot suspend; the operator
                // entry point `vm_instance_of_handler` runs the real trap).
                let proto_v = self.vm_get_prop_proxy_aware(r.clone(), Value::String("prototype".into()))?;
                let target = self.vm_instanceof_prototype_value(proto_v)?;
                self.vm_instanceof_walk(*inst, target)
            }
            (Value::Object(inst), Value::Closure { .. }) => {
                let target = self.vm_instanceof_prototype(&r)?;
                self.vm_instanceof_walk(*inst, target)
            }
            (Value::Object(o), Value::BuiltinMethod { method, .. }) => {
                let sn = shape_name_of(&self.heap, *o);
                // ES §7.3.19 OrdinaryHasInstance is *structural*: the answer is
                // the left operand's prototype chain intersected with
                // %<ctor>.prototype%, never an internal brand. `new Map()` is
                // not an instance of `WeakMap` (the old brand arms lumped the
                // two answer sets), `Object.create(Array.prototype)` IS an
                // instance of `Array` for `instanceof` even though it carries
                // no [[ArrayData]], and a subclass instance is an instance of
                // its builtin base. None of the constructors below has an
                // exotic [[HasInstance]], so a chain walk is the exact
                // spec answer for all of them.
                if sn.as_deref() == Some("ModuleNamespace") {
                    return Ok(false);
                }
                if crate::vm::helpers::is_error_ctor(method) {
                    // Walk the real chain so a user SUBCLASS of Error
                    // (test262's own `Test262Error`, whose prototype is
                    // `Object.create(Error.prototype)`) is an instance of Error
                    // even though its shape name is not an error-constructor
                    // name.
                    let target = self.builtin_proto_for(method);
                    return self.vm_instanceof_walk(*o, target);
                }
                if method == "Function" {
                    // OrdinaryHasInstance: walk the LHS chain for this realm's
                    // %Function.prototype%. Only callables reach it, so a
                    // plain instance (`new MyFunct`) is NOT an instance of
                    // Function (test262 instanceof/S11.8.6_A6_T4 CHECK#2).
                    if self.realms.is_empty() {
                        let target = self.builtin_proto_for("Function");
                        return self.vm_instanceof_walk(*o, target);
                    }
                    return self.vm_home_instanceof(Value::Object(*o), 0, "Function");
                }
                if method == "Object" {
                    // ES OrdinaryHasInstance: `%Object.prototype%` must be found
                    // in the LHS chain. A null-prototype object has none
                    // (`Object.create(null) instanceof Object` is FALSE in
                    // node), so answering `true` by constructor name — what
                    // this arm used to do — was wrong.
                    //
                    // The target is the CANONICAL intrinsic, `object_prototype()`,
                    // which is cached as `builtin_protos["ObjectPrototype"]`.
                    // `builtin_proto_for("Object")` must NOT be used here: its
                    // lookup key is `"Object"`, which is not the canonical
                    // entry, so it materialises a *different* object and every
                    // ordinary object would then answer `false`
                    // (`{} instanceof Object`). Regression fixed 2026-12-24.
                    let target = self.object_prototype();
                    return self.vm_instanceof_walk(*o, target);
                }
                if matches!(
                    method.as_str(),
                    "Array"
                        | "Promise"
                        | "Map"
                        | "WeakMap"
                        | "Set"
                        | "WeakSet"
                        | "Date"
                        | "RegExp"
                        | "BigInt"
                        | "Symbol"
                ) || is_typed_array_name(method)
                {
                    let target = self.builtin_proto_for(method);
                    return self.vm_instanceof_walk(*o, target);
                }
                // OrdinaryHasInstance: walk the LHS chain for RHS.prototype.
                let proto_v = self.vm_get_prop(r.clone(), Value::String("prototype".into()))?;
                if let Value::Object(target) = proto_v {
                    let mut cur = proto_of(heap_get(&self.heap, *o)?);
                    let mut hops = 0usize;
                    while let Some(p) = cur {
                        hops += 1;
                        if hops > 256 {
                            break;
                        }
                        if p == target {
                            return Ok(true);
                        }
                        cur = proto_of(heap_get(&self.heap, p)?);
                    }
                }
                Ok(false)
            }
            _ => Ok(false),
        }
    }

    /// Spread a call-argument array value into `Vec<Value>` (`f(...args)`).
    /// Arrays spread their elements; strings their chars; anything else is a
    /// clean Err (the generic iterator protocol needs a callee frame, which
    /// a spread call site cannot host soundly here).
    pub fn spread_args(&mut self, v: Value) -> Result<Vec<Value>, String> {
        match &v {
            Value::Object(o) => {
                if obj_flags(&self.heap, *o)? & FLAG_ARRAY != 0 {
                    // A front gap is materialized first: the dense clone below
                    // and the sparse window check both describe a store whose
                    // logical index is its physical index, and a shifted array
                    // would otherwise hit the sparse window limit.
                    let head = crate::runtime::object::array_head(heap_get(&self.heap, *o)?);
                    if head > 0 {
                        self.array_head_flush(*o)?;
                    }
                    if self.heap.array_length_override(*o).is_some(){
                        let len=self.heap.array_length(*o);
                        if len>16384{return Err("RangeError: sparse argument expansion limit".into());}
                        let mut out=Vec::with_capacity(len);
                        for i in 0..len{out.push(self.vm_get_prop(v.clone(),Value::String(i.to_string().into()))?);}
                        return Ok(out);
                    }
                    return Ok(heap_get(&self.heap, *o)?.fields.clone());
                }
                Err(format!(
                    "TypeError: spread argument is not an array (clean refusal): {v:?}"
                ))
            }
            Value::String(s) => Ok(s.chars().map(|c| Value::String(c.to_string().into())).collect()),
            Value::Null | Value::Undefined => Ok(Vec::new()),
            other => Err(format!(
                "TypeError: spread argument is not iterable (clean refusal): {other:?}"
            )),
        }
    }

    /// `new C(...)` for a class object: fresh instance with the class's
    /// `prototype`, then run the «ctor» closure against it (mirrors
    /// run_class_ctor). Pushes the ctor frame; the `New`/`NewSpread` dst is
    /// written on return.
    pub fn prepare_class_call(
        &mut self,
        module: &BytecodeModule,
        class_v: Value,
        args: Vec<Value>,
    ) -> Result<(), String> {
        let Value::Object(co) = &class_v else {
            return Err("prepare_class_call: not a class object".into());
        };
        let co = *co;
        let proto = self.class_prototype(co).unwrap_or(ObjectRef(0));
        let instance = self.vm_new_object()?;
        if let Value::Object(io) = &instance {
            set_proto_link(heap_get_mut(&mut self.heap, *io)?, Some(proto));
        }
        let ctor = match heap_get(&self.heap, co)?.fields.first().cloned() {
            Some(c) => c,
            None => return Err("class has no constructor".into()),
        };
        self.prepare_call_full(
            module,
            ctor,
            instance.clone(),
            Some(instance),
            args,
            Some(class_v),
            false,
        )
    }

    /// The `%Object.prototype%` of the realm a constructor value belongs to
    /// (ES "the realm's intrinsic object named intrinsicDefaultProto").
    /// Only guest bytecode functions carry a home realm; every other value
    /// answers the primary realm's prototype.
    pub fn realm_default_object_proto(&self, ctor: &Value) -> Option<ObjectRef> {
        let realm = match ctor {
            Value::Closure { func, .. } => self.vm_function_home_realm(*func as u32),
            Value::Object(o) if crate::vm::helpers::is_closure(&self.heap, *o) => {
                match heap_get(&self.heap, *o).ok().and_then(|h| h.fields.first().cloned()) {
                    Some(Value::Int(i)) => self.vm_function_home_realm(i as u32),
                    Some(Value::Float(f)) => self.vm_function_home_realm(f as u32),
                    _ => 0,
                }
            }
            _ => 0,
        };
        self.vm_realm_prototype(realm, "Object").ok()
    }

    /// `Reflect.construct(C, args, newTarget)` where `newTarget !== C`: the
    /// instance's prototype is `newTarget.prototype` (already fetched by the
    /// caller) and `new.target` inside the body is `newTarget`. Everything
    /// else — the «ctor» frame, its `ctor_class` link so `super()` resolves
    /// the home class — is identical to `prepare_class_call`.
    pub fn prepare_class_call_nt(
        &mut self,
        module: &BytecodeModule,
        class_v: Value,
        args: Vec<Value>,
        nt: Value,
        proto: Value,
    ) -> Result<(), String> {
        let Value::Object(co) = &class_v else {
            return Err("prepare_class_call: not a class object".into());
        };
        let co = *co;
        let instance = self.vm_new_object()?;
        let link = if let Value::Object(po) = &proto {
            Some(*po)
        } else {
            // ES 20.2.2.2 step 4: a non-Object `prototype` falls back to the
            // NEWTARGET's realm intrinsic default proto, not the caller's.
            self.realm_default_object_proto(&nt)
        };
        if let Some(po) = link {
            if let Value::Object(io) = &instance {
                set_proto_link(heap_get_mut(&mut self.heap, *io)?, Some(po));
            }
        }
        let ctor = match heap_get(&self.heap, co)?.fields.first().cloned() {
            Some(c) => c,
            None => return Err("class has no constructor".into()),
        };
        self.prepare_call_full(
            module,
            ctor,
            instance.clone(),
            Some(instance),
            args,
            Some(class_v),
            false,
        )?;
        self.frames
            .last_mut()
            .ok_or("missing constructor frame")?
            .new_target_override = Some(nt);
        Ok(())
    }

    /// `super_call rd, rargs` — run the superclass constructor against the
    /// current frame's `this` (mirrors run_super_ctor). Returns Ok(true) when
    /// a callee frame was pushed (dst written on its return).
    pub fn vm_super_call(
        &mut self,
        module: &BytecodeModule,
        dst: Reg,
        argv: Vec<Value>,
    ) -> Result<bool, String> {
        let (class_v, this_val) = {
            let f = self.frames.last().ok_or("empty frame stack")?;
            if f.ctor_class.is_some() {
                (f.ctor_class.clone().unwrap(), f.this_val.clone())
            } else {
                // `super()` in an ARROW lexically inside a derived
                // constructor: the arrow has no own `this`, so the call binds
                // the enclosing constructor's receiver. The class comes from
                // the «class» binding the class environment seeded, and the
                // receiver from the nearest enclosing constructor frame's
                // lexical `«this»` slot (kept in sync by
                // `mark_super_initialized`).
                let class_v = self.vm_get_env(Value::String("«class»".into()))?;
                let this_val = self.vm_frame_receiver(module)?;
                (class_v, this_val)
            }
        };
        let Value::Object(co) = &class_v else {
            return Err("TypeError: super() with a non-class superclass".into());
        };
        let super_val = match heap_get(&self.heap, *co)?.fields.get(2).cloned() {
            // A base class (`no heritage clause at all`) records Undefined
            // here, and `super()` is a no-op value-wise (mirrors the
            // reference, which returns undefined). A NULL is a different
            // thing: it means the heritage was retargeted to null by
            // `Object.setPrototypeOf(C, null)`. ES GetSuperConstructor
            // then answers null, and IsConstructor(null) is false, so it is
            // a TypeError (node agrees).
            Some(Value::Undefined) | None => {
                self.set_reg(dst, Value::Undefined)?;
                return Ok(false);
            }
            // `extends null`: a derived class whose super constructor is
            // null. ES GetSuperConstructor answers null and
            // IsConstructor(null) is false, so `super()` raises a TypeError
            // naming the class (node: "Super constructor null of B is not a
            // constructor"). This is exactly what makes the implicit
            // derived constructor — `constructor(...a){ super(...a) }`,
            // which the lowerer synthesizes for every `extends` clause —
            // throw for `class B extends null {}`.
            Some(v) if v == HERITAGE_NULL_SENTINEL => {
                let name = self.class_display_name(*co);
                return Err(format!(
                    "TypeError: Super constructor null of {name} is not a constructor"
                ));
            }
            Some(Value::Null) => {
                return Err("TypeError: superclass is not a constructor".into())
            }
            Some(v) => v,
        };
        match super_val {
            Value::Object(sc) if is_class(&self.heap, sc) => {
                // Run the superclass's «ctor» against the same `this`.
                let ctor = match heap_get(&self.heap, sc)?.fields.first().cloned() {
                    Some(c) => c,
                    None => return Err("superclass has no constructor".into()),
                };
                self.prepare_call_full(
                    module,
                    ctor,
                    this_val.clone(),
                    Some(this_val),
                    argv,
                    Some(Value::Object(sc)),
                    true,
                )?;
                Ok(true)
            }
            Value::Object(sc) if crate::vm::helpers::is_closure(&self.heap, sc) => {
                // Plain-function superclass stored as a heap closure object
                // (see `vm_closure_env`): call it with `this`. The
                // `is_super_ctor_call` marker makes pop_return mark the
                // caller (the derived ctor) super-initialized on return.
                self.prepare_call_full(
                    module,
                    Value::Object(sc),
                    this_val.clone(),
                    Some(this_val.clone()),
                    argv,
                    None,
                    true,
                )?;
                Ok(true)
            }
            Value::Closure { .. } => {
                // Plain-function superclass: call it with this. The
                // `is_super_ctor_call` marker makes pop_return mark the
                // caller (the derived ctor) super-initialized on return.
                self.prepare_call_full(
                    module,
                    super_val,
                    this_val.clone(),
                    Some(this_val.clone()),
                    argv,
                    None,
                    true,
                )?;
                Ok(true)
            }
            Value::BuiltinMethod { method, .. } if method == "Promise" => {
                let executor=argv.first().cloned().unwrap_or(Value::Undefined);
                match self.vm_super_construct_promise(module,this_val.clone(),executor)?{
                    crate::vm::ops_async::BuiltinOutcome::Pushed=>Ok(true),
                    crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{
                        self.vm_super_promise_bind(v.clone())?;
                        self.set_reg(dst,v)?;
                        Ok(false)
                    },
                    crate::vm::ops_async::BuiltinOutcome::Raise(reason)=>{
                        self.unwind(module,reason)?;
                        Ok(true)
                    },
                }
            }
            Value::BuiltinMethod { method, .. } if method == "Iterator" => {
                self.set_reg(dst,this_val)?;
                let f=self.frames.last_mut().ok_or("empty frame stack")?;
                f.super_initialized=true;
                Ok(false)
            }
            Value::BuiltinMethod { method, .. } if method == "Temporal.Instant" => {
                // FINAL(2) §3.3: use Agent 2's existing guest-call-safe
                // canonical Instant constructor continuation. The returned
                // native Instant slots are adopted into the preallocated
                // derived instance without replacing its subclass prototype.
                // A suspended guest conversion must resume only once.
                match self.instant_super_construct(module, this_val.clone(), argv)? {
                    crate::vm::ops_async::BuiltinOutcome::Pushed => Ok(true),
                    crate::vm::ops_async::BuiltinOutcome::Direct(v) => {
                        self.set_reg(dst,v)?;
                        Ok(false)
                    }
                    crate::vm::ops_async::BuiltinOutcome::Raise(reason) => {
                        self.unwind(module, reason)?;
                        Ok(true)
                    }
                }
            }
            Value::BuiltinMethod { method, .. }
                if crate::vm::helpers::is_error_ctor(&method) =>
            {
                // Error superclass: `this` becomes an error object in place.
                if let Value::Object(o) = &this_val {
                    let msg = match argv.first() {
                        None | Some(Value::Undefined) => String::new(),
                        Some(v) => crate::vm::helpers::render(v),
                    };
                    let e = self.vm_make_error(&method, &msg)?;
                    if let Value::Object(eo) = &e {
                        let (shape_id, fields) = {
                            let eh = heap_get(&self.heap, *eo)?;
                            (eh.shape_id, eh.fields.clone())
                        };
                        // Adoption makes the descriptor SHARED by two objects;
                        // an exclusive (uninterned) one must be interned first
                        // (see `Heap::share_shape`).
                        let shape_id = self.heap.share_shape(shape_id);
                        let h = heap_get_mut(&mut self.heap, *o)?;
                        h.shape_id = shape_id;
                        h.fields = fields;
                        // The freshly built error carries a non-enumerable
                        // `message` attr keyed by ITS object id; the in-place
                        // adoption must re-key it onto `this`.
                        for k in ["message"] {
                            if let Some(a) = self.property_attrs.get(&(eo.0, k.to_string())).copied() {
                                self.property_attrs.insert((o.0, k.to_string()), a);
                            }
                        }
                    }
                }
                self.set_reg(dst, this_val)?;
                let f = self.frames.last_mut().ok_or("empty frame stack")?;
                f.super_initialized = true;
                Ok(false)
            }
            Value::BuiltinMethod { method, .. } if is_constructible_builtin(&method) => {
                // Any other constructible builtin (typed arrays, Map, …):
                // construct via the builtin and initialize `this` IN PLACE
                // with the result's shape/fields (keeps the instance's proto
                // chain, so `instanceof Sub` and `instanceof X` both hold).
                // ES: the builtin creates the instance from the derived
                // newTarget (OrdinaryCreateFromConstructor) and then installs
                // its internal slots on it — adopting the freshly built
                // object's state onto the preallocated `this` is the same
                // observable result.
                if method == "Promise" {
                    // The executor is guest code: the construct may suspend.
                    let executor = argv.first().cloned().unwrap_or(Value::Undefined);
                    return match self.vm_super_construct_promise(
                        module,
                        this_val.clone(),
                        executor,
                    )? {
                        crate::vm::ops_async::BuiltinOutcome::Pushed => Ok(true),
                        crate::vm::ops_async::BuiltinOutcome::Direct(v) => {
                            self.set_reg(dst, v)?;
                            self.mark_super_initialized(&this_val);
                            Ok(false)
                        }
                        crate::vm::ops_async::BuiltinOutcome::Raise(reason) => {
                            self.unwind(module, reason)?;
                            Ok(true)
                        }
                    };
                }
                let r = if is_typed_array_name(&method) {
                    self.vm_typed_array_ctor(&method, &argv)?
                } else if let Some(kind) = function_kind_prefix(&method) {
                    // Function / GeneratorFunction / AsyncFunction /
                    // AsyncGeneratorFunction: compile the synthesized source
                    // of that kind (ES 19.2 / 25.2 / 26.7 / 27.7).
                    self.vm_construct_function_kind(kind, &argv)?
                } else if method == "Object" {
                    // ES §20.1.1.1 step 1: with a newTarget the argument is
                    // NOT wrapped — a fresh ordinary object is returned.
                    self.vm_new_object()?
                } else if method == "Proxy" {
                    // Proxy is not a constructor: `class X extends Proxy`
                    // stays a TypeError, as in node.
                    return Err(format!(
                        "TypeError: superclass builtin {method} construction is not supported (clean refusal)"
                    ));
                } else {
                    self.vm_construct_builtin(&method, &argv)?
                };
                self.adopt_builtin_instance(&this_val, &r)?;
                self.set_reg(dst, this_val.clone())?;
                self.mark_super_initialized(&this_val);
                Ok(false)
            }
            _ => Err("TypeError: superclass is not a constructor".into()),
        }
    }

    /// `super_method_call rd, rkey, rargs` — `super.m(...args)`: look up the
    /// key on the superclass prototype (resolved through the frame's class
    /// env: «class» → «super» → `prototype`) and call it with `this` = the
    /// current frame's `this`. Returns Ok(true) when a callee frame was
    /// pushed (dst written on its return).
    pub fn vm_super_method_call(
        &mut self,
        module: &BytecodeModule,
        dst: Reg,
        key: Value,
        argv: Vec<Value>,
    ) -> Result<bool, String> {
        if !self
            .frames
            .last()
            .map(|f| f.env.is_some() || self.global_env.is_some())
            .unwrap_or(false)
        {
            return Err("super.m() outside a class member (clean refusal)".into());
        }
        let class_v = self.vm_get_env(Value::String("«class»".into()))?;
        let Value::Object(co) = class_v else {
            return Err("super.m() with no class in scope (clean refusal)".into());
        };
        // ES GetSuperBase: the super base is the home object's CURRENT
        // [[Prototype]], and the home object is the class's own `prototype`
        // object. A BASE class therefore resolves `super.m()` through
        // Object.prototype (node: `class A { m() { super.toString(); } }`
        // works), while `class C extends null` leaves the proto null and the
        // lookup fails with a TypeError.
        let proto_v = self.vm_get_prop(Value::Object(co), Value::String("prototype".into()))?;
        let home = match &proto_v {
            Value::Object(po) => match crate::vm::helpers::proto_of(heap_get(&self.heap, *po)?) {
                Some(p) => Value::Object(p),
                None => return Err("TypeError: super.m() with no superclass".into()),
            },
            _ => return Err("TypeError: super.m() with no superclass".into()),
        };
        let callee = self.vm_get_prop(home, key)?;
        let this_val = self.vm_frame_receiver(module)?;
        match callee {
            Value::BuiltinMethod { receiver, method } => {
                match self.call_builtin(module, &method, *receiver, argv)? {
                    crate::vm::ops_async::BuiltinOutcome::Direct(r) => {
                        self.set_reg(dst, r)?;
                        Ok(false)
                    }
                    crate::vm::ops_async::BuiltinOutcome::Pushed => Ok(true),
                    crate::vm::ops_async::BuiltinOutcome::Raise(v) => {
                        self.unwind(module, v)?;
                        Ok(false)
                    }
                }
            }
            _ => {
                self.prepare_call(module, callee, this_val, None, argv)?;
                Ok(true)
            }
        }
    }

    /// Is `f` the intrinsic `%Ctor%[@@species]` accessor? Every one of them
    /// answers its receiver and performs no observable side effect, so a
    /// non-dispatching caller may substitute the receiver for its result.
    pub(crate) fn is_intrinsic_species_getter(f: &Value) -> bool {
        matches!(f,Value::BuiltinMethod{method,..} if method.ends_with("get [Symbol.species]"))
    }

    /// The constructor whose canonical own-property owner carries the
    /// `@@species` accessor reached through `ctor`, or `None` when `ctor` has
    /// no native `@@species` at all.
    ///
    /// `%Map%`, `%Set%`, `%Array%`, `%ArrayBuffer%`, `%SharedArrayBuffer%`,
    /// `%RegExp%`, `%Promise%` and the abstract `%TypedArray%` own the
    /// accessor themselves. Every concrete typed-array constructor *inherits*
    /// it from `%TypedArray%` (ES 23.2.3.3), so the property owner for
    /// `Uint8Array` is the abstract intrinsic, not the constructor.
    ///
    /// A REALM-TAGGED constructor is deliberately excluded (`None`): its
    /// property reads belong to `realms::vm_realm_builtin_get`, whose documented
    /// contract answers `C[@@species]` with the untagged intrinsic ("the realm
    /// tag is provenance, not identity" — a foreign realm's intrinsic Array
    /// must not run the guest getter installed on it, and must stay
    /// constructible for ArraySpeciesCreate). Answering those here would run
    /// guest code the realm adapter deliberately bypasses.
    fn native_species_owner(ctor: &Value) -> Option<Value> {
        let Value::BuiltinMethod{method,..}=ctor else{return None;};
        match method.as_str(){
            "Map"|"Set"|"Array"|"ArrayBuffer"|"SharedArrayBuffer"|"RegExp"|"Promise"|"TypedArray"=>
                Some(ctor.clone()),
            other if is_typed_array_name(other)=>{
                // Every concrete typed-array constructor inherits the accessor
                // from the abstract `%TypedArray%` (ES 23.2.3.3).
                Some(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TypedArray".into()})
            }
            _=>None,
        }
    }

    /// `Get(C, @@species)` for a NATIVE constructor value, with real accessor
    /// dispatch.
    ///
    /// The intrinsic `%Ctor%[@@species]` accessor answers its **receiver**, so
    /// this lookup must arrive as `PropOutcome::Getter` and be invoked with
    /// `recv`: `class A extends Array {}` reads the accessor inherited from
    /// `%Array%` with `this = A` and therefore answers `A` (node), never the
    /// constructor the accessor sits on. The same walk answers a property the
    /// guest installed on that constructor instead — a replaced getter (run
    /// with `this = recv`) or a data value (never a getter call) — because it
    /// reads the constructor's ONE canonical heap descriptor.
    ///
    /// `intrinsic_as_value` is for a DIRECT read only (`recv` IS `ctor`): the
    /// pristine intrinsic accessor is engine code with no side effects, so its
    /// result is exactly `ctor` and the historical plain-value answer is kept
    /// for consumers that do not handle accessor outcomes.
    ///
    /// `Ok(None)` means "not a native `@@species` read": the caller keeps its
    /// ordinary path.
    pub(crate) fn native_species_get(
        &mut self,
        ctor: &Value,
        lookup_key: &PropKey,
        recv: Value,
        intrinsic_as_value: bool,
    ) -> Result<Option<PropOutcome>,String> {
        // Cheapest rejection first: only a native constructor value can carry
        // the accessor, and only a `@@symbol:` name can be `@@species`. Both
        // tests are pointer/tag compares, so the ordinary property read pays
        // two predictable branches and nothing else.
        if !matches!(ctor,Value::BuiltinMethod{..}){return Ok(None);}
        let PropKey::Name(name)=lookup_key else{return Ok(None)};
        let Some(id)=name.strip_prefix("@@symbol:") else{return Ok(None)};
        let Some(species)=crate::runtime::symbol::well_known_symbol("species") else{return Ok(None)};
        if id.parse::<u64>().ok()!=Some(species){return Ok(None);}
        let Some(owner)=Self::native_species_owner(ctor) else{return Ok(None)};
        let key=PropKey::Name(name.clone());
        let Some(storage)=self.native_static_storage(&owner,&key)? else{return Ok(None)};
        let out=self.get_prop_or_accessor_object(storage,&key,recv.clone())?;
        if intrinsic_as_value {
            if let PropOutcome::Getter(f,_)=&out {
                if Self::is_intrinsic_species_getter(f){
                    // The intrinsic accessor answers its RECEIVER and runs no
                    // guest code, so a caller that cannot dispatch it may
                    // substitute the receiver (`recv`) — which is the
                    // constructor itself for a direct read.
                    return Ok(Some(PropOutcome::Value(recv)));
                }
            }
        }
        Ok(Some(out))
    }

    /// The plain-VALUE answer for a native `@@species` read that a
    /// non-dispatching caller (the `Value`-returning property walk) can
    /// reproduce without running guest code: the receiver for the pristine
    /// intrinsic accessor, and the stored value for a DATA species.
    ///
    /// `None` means "the caller keeps its ordinary path": the `@@species`
    /// property was replaced by a guest getter (which only the
    /// accessor-dispatching walk can invoke) or this is not a native
    /// `@@species` read at all.
    pub(crate) fn native_species_plain_value(&mut self,ctor:&Value,recv:Value,key:&PropKey)
        -> Result<Option<Value>,String>
    {
        match self.native_species_get(ctor,key,recv,true)?{
            // A terminal miss (`undefined`, e.g. after the guest deleted the
            // accessor) keeps the ordinary path, so `%Function.prototype%` is
            // still consulted exactly as before.
            Some(PropOutcome::Value(v)) if !matches!(v,Value::Undefined)=>Ok(Some(v)),
            Some(PropOutcome::Value(_))|Some(PropOutcome::Getter(..))|None=>Ok(None),
        }
    }

    /// One inherited static read from a BUILTIN superclass constructor, with
    /// the subclass constructor kept as the receiver.
    ///
    /// A class object's `[[Prototype]]` IS its superclass constructor, but a
    /// builtin superclass is a callable `Value` the heap prototype link cannot
    /// express, so the read is delegated here. The delegated lookup keeps
    /// `recv` (the subclass constructor): an inherited accessor such as
    /// `%Array%[@@species]` answers its `this`, so `A[@@species]` is `A`.
    fn ctor_super_get(&mut self,sup:&Value,key:&PropKey,recv:Value)->Result<PropOutcome,String>{
        if let Some(out)=self.native_species_get(sup,key,recv.clone(),false)?{return Ok(out);}
        let key_val=key_value(key);
        // The Annex-B legacy statics ($1..$9, lastMatch, input, …) are real
        // configurable accessors on the canonical %RegExp% property owner, and
        // they answer the current match state, not a stored value.
        if matches!(sup,Value::BuiltinMethod{method,..} if method=="RegExp"){
            return self.vm_get_with_receiver(sup.clone(),key_val,recv);
        }
        self.vm_get_prop_or_accessor(sup.clone(),key_val)
    }

    /// Property lookup with accessor dispatch: walks the proto chain like
    /// `vm_get_prop`, but a `«get»<key>` slot yields `PropOutcome::Getter`
    /// (the caller — the GetProp instruction — performs the call).
    pub fn vm_get_prop_or_accessor(&mut self, obj: Value, key: Value) -> Result<PropOutcome, String> {
        if let (Value::Object(o),Value::String(n))=(&obj,&key){
            if let Some(v)=self.try_fast_ordinary_own_load_name(*o,n){
                return Ok(PropOutcome::Value(v));
            }
        }
        // ONE `PropKey` for the whole call. The string-receiver branch and the
        // generic tail below used to derive the SAME key twice (`s.length`
        // built its name twice), and `prop_key` clones the name `String` on
        // every build. `memoized_prop_key` hands back a shared handle, so the
        // dominant `Value::String` key costs one refcount bump and no
        // allocation; every non-String key still goes through `prop_key`.
        // The `Rc` is held for the whole call, so a re-entrant lookup from a
        // getter can only evict its own memo entry, never this key.
        let orig_key = key;
        let shared_key = memoized_prop_key(&orig_key);
        let owned_fallback;
        let key: &PropKey = match &shared_key {
            Some(k) => k.as_ref(),
            None => {
                owned_fallback = prop_key(&orig_key)?;
                &owned_fallback
            }
        };
        // String indices and length are own properties. Other keys resolve
        // through the live prototype, with the primitive as accessor receiver.
        if matches!(&obj, Value::String(_) | Value::Utf16String(_)) {
            if !matches!(key, PropKey::Index(_))
                && !matches!(key, PropKey::Name(n) if n == "length")
            {
                let proto = self.builtin_proto_for("String");
                return self.get_prop_or_accessor_object(proto, key, obj);
            }
        }
        // ANY native function value whose own store owns the key answers here.
        // That store is the canonical intrinsic sidecar or the expando bag a
        // guest created with `Object.defineProperty`/assignment (see
        // `ops_objects::native_static_storage`). It is a bare OWN store, so
        // only an own slot may answer, and an ACCESSOR installed there must
        // RUN: this is the accessor-aware walk, whereas the plain
        // `vm_get_prop` tail below would hand back the getter function itself.
        if matches!(&obj,Value::BuiltinMethod{..}) {
            // A DIRECT `@@species` read on a native constructor answers the
            // intrinsic accessor's receiver (the constructor itself) as a plain
            // value, BEFORE the generic static-sidecar branch below: `%Array%`'s
            // `@@species` accessor lives in that sidecar, so without this the
            // sidecar would hand the raw intrinsic accessor back as a `Getter`
            // instead of the plain constructor value the direct-read contract
            // promises. Non-`@@species` keys return `None` here and fall through.
            if let Some(out)=self.native_species_get(&obj,key,obj.clone(),true)?{return Ok(out);}
            if let Some(sidecar)=self.native_static_storage(&obj,key)?{
                // The sidecar is a bare OWN-property store, not the whole
                // function object. Answering from it unconditionally hid every
                // inherited property — `RegExp.__proto__` was `undefined`
                // because the sidecar owns no `__proto__` and its own chain
                // stops short of %Object.prototype%. Only an own slot (the
                // descriptor lookup collapses a `«get»x`/`«set»x` pair to `x`)
                // may answer here; anything else falls through to the real
                // [[Prototype]] resolution below.
                let own=crate::vm::helpers::prop_key_name(key);
                if self.vm_has_own_prop(Value::Object(sidecar),Value::String(own.into()))?{
                    return self.get_prop_or_accessor_object(sidecar,key,obj.clone());
                }
            }
        }
        // (A direct `@@species` read on a native constructor is answered above,
        // inside the `BuiltinMethod` branch, so it is not re-checked here.)
        match &obj {
            Value::Object(o) => self.get_prop_or_accessor_object(*o, key, obj.clone()),
            other => {
                // Native callable values inherit Function.prototype.constructor.
                // Resolve it on the actual prototype, including guest accessors.
                if matches!(other,Value::BuiltinMethod{method,..} if crate::vm::ops_objects::builtin_fn_name_is_some(method))
                    && matches!(key,PropKey::Name(n) if n=="constructor"){
                    let proto=self.builtin_proto_for("Function");
                    return self.get_prop_or_accessor_object(proto,key,other.clone());
                }
                // `key_value` re-materializes the name as a fresh `String`.
                // When the caller already passed that exact name as a
                // `Value::String`, hand back the original instead: one
                // refcount bump, no allocation, identical key.
                let key_val = match (&orig_key, key) {
                    (Value::String(s), PropKey::Name(n)) if s.as_str() == n.as_str() => {
                        orig_key.clone()
                    }
                    _ => key_value(key),
                };
                let v=self.vm_get_prop(other.clone(),key_val)?;
                if !matches!(v,Value::Undefined){return Ok(PropOutcome::Value(v));}
                let wrapper=match other{
                    Value::String(_)|Value::Utf16String(_)=>"String",
                    Value::Int(_)|Value::Float(_)|Value::Number(_)=>"Number",
                    Value::Bool(_)=>"Boolean",
                    // A primitive Symbol has no own properties, but GetV
                    // still resolves inherited Symbol.prototype methods and
                    // the observable description accessor (with the original
                    // primitive as `this` for receiver-sensitive getters).
                    Value::Symbol(_)=>"Symbol",
                    // A native function value or native namespace object owns
                    // no heap link, but it DOES have a real [[Prototype]]
                    // chain: `__proto__` is an own accessor of
                    // %Object.prototype% two hops up, `TypeError` inherits from
                    // `Error`, `Math` from %Object.prototype%. Resolve that
                    // chain and keep the original value as the accessor
                    // receiver, so `X.__proto__` answers the prototype object
                    // node answers instead of `undefined`.
                    Value::BuiltinMethod{..}=>{
                        if let Some(out)=self.builtin_inherited_lookup(other,key,other.clone())?{
                            return Ok(out);
                        }
                        return Ok(PropOutcome::Value(v));
                    }
                    _=>return Ok(PropOutcome::Value(v)),
                };
                let proto=self.builtin_proto_for(wrapper);
                self.get_prop_or_accessor_object(proto,key,other.clone())
            },
        }
    }

    /// The receiver a `super.m()` / `super()` call passes as `this`. An arrow
    /// function has no own `this` binding, so its frame's `this_val` is
    /// `undefined` and the real receiver is the one belonging to the nearest
    /// enclosing NON-ARROW frame (ES 8.3.3 / 8.3.4: `this` is lexical through
    /// arrows, so it is the enclosing method's or constructor's receiver).
    pub(crate) fn vm_frame_receiver(
        &mut self,
        module: &BytecodeModule,
    ) -> Result<Value, String> {
        let cur_is_arrow = self
            .frames
            .last()
            .and_then(|f| module.functions.get(f.func as usize))
            .is_some_and(|f| crate::vm::helpers::has_arrow_marker(&f.name));
        if cur_is_arrow {
            // The lexical receiver the enclosing scope seeded into the env
            // chain. This is the only correct source once the enclosing
            // method/constructor frame has already returned (the common
            // case: `obj.m()` returns an arrow that is called later).
            if let Ok(v) = self.vm_get_env(Value::String("«this»".into())) {
                if !matches!(v, Value::Undefined) {
                    return Ok(v);
                }
            }
            // No seeded slot: fall back to the nearest enclosing non-arrow
            // frame that is still live.
            let n = self.frames.len();
            for i in (0..n).rev() {
                let is_arrow = module
                    .functions
                    .get(self.frames[i].func as usize)
                    .is_some_and(|f| crate::vm::helpers::has_arrow_marker(&f.name));
                if !is_arrow {
                    return Ok(self.frames[i].this_val.clone());
                }
            }
        }
        self.frames
            .last()
            .map(|f| f.this_val.clone())
            .ok_or_else(|| "empty frame stack".to_string())
    }

    pub(crate) fn vm_get_with_receiver(&mut self,target:Value,key:Value,receiver:Value)->Result<PropOutcome,String>{
        if let (Value::Object(o),Value::String(n))=(&target,&key){
            if let Some(v)=self.try_fast_ordinary_own_load_name(*o,n){
                return Ok(PropOutcome::Value(v));
            }
        }
        let key=prop_key(&key)?;
        // Native intrinsic function values have GC-traced own-property sidecars
        // (and, once a guest mutates one, an expando bag). Preserve
        // Reflect.get's explicit receiver when reading an accessor; the
        // ordinary vm_get_prop fallback loses that receiver.
        if matches!(&target,Value::BuiltinMethod{..}){
            if let Some(sidecar)=self.native_static_storage(&target,&key)?{
                // Same rule as `vm_get_prop_or_accessor`: the sidecar is a
                // bare OWN store, so only an own slot may answer here. Anything
                // else must continue on the function's real [[Prototype]]
                // chain (`Reflect.get(RegExp,"__proto__")` is the
                // %Object.prototype% getter applied to `RegExp`).
                let own=crate::vm::helpers::prop_key_name(&key);
                if self.vm_has_own_prop(Value::Object(sidecar),Value::String(own.into()))?{
                    return self.get_prop_or_accessor_object(sidecar,&key,receiver);
                }
            }
        }
        // `Reflect.get(C, @@species, receiver)` is a real accessor read on a
        // native constructor: it must run with `receiver` as `this`, never
        // answer with the constructor the accessor sits on.
        if let Some(out)=self.native_species_get(&target,&key,receiver.clone(),false)?{return Ok(out);}
        match target{
            Value::Object(o)=>self.get_prop_or_accessor_object(o,&key,receiver),
            v=>{
                if matches!(&v,Value::BuiltinMethod{method,..} if crate::vm::ops_objects::builtin_fn_name_is_some(method))
                    && matches!(&key,PropKey::Name(n) if n=="constructor"){
                    let proto=self.builtin_proto_for("Function");
                    return self.get_prop_or_accessor_object(proto,&key,receiver);
                }
                let direct=self.vm_get_prop(v.clone(),key_value(&key))?;
                if !matches!(direct,Value::Undefined){
                    return Ok(PropOutcome::Value(direct));
                }
                // `Reflect.get` on a native function value or namespace
                // object: the own statics are exhausted, so continue on the
                // REAL [[Prototype]] chain with `receiver` as the accessor
                // receiver (`Reflect.get(Array,"__proto__")` is the
                // %Object.prototype% getter applied to `Array`).
                if let Some(out)=self.builtin_inherited_lookup(&v,&key,receiver)?{return Ok(out);}
                Ok(PropOutcome::Value(direct))
            },
        }
    }

    /// Answer an inherited plain-data read from a recorded walk verdict, or
    /// `None` when there is no usable entry (see `INHERIT_CACHE`).
    ///
    /// Nothing here executes guest code, allocates a key or mutates the heap,
    /// so a hit is one TLS probe plus one live pointer chase. A miss is
    /// discarded silently and the caller walks exactly as it always did.
    fn inherit_cache_lookup(&self, recv: ObjectRef, key: &PropKey) -> Option<Value> {
        let PropKey::Name(name) = key else { return None };
        self.inherit_cache_lookup_name(recv, name)
    }

    /// [`Self::inherit_cache_lookup`] for a raw key name. The walker holds a
    /// `PropKey`; the precheck hoist in [`Self::vm_get_until_proxy_prechecked`]
    /// has only the borrowed `&str` of a `Value::String` key and must probe the
    /// verdict cache BEFORE materialising a `PropKey`, so both call this body.
    fn inherit_cache_lookup_name(&self, recv: ObjectRef, name: &str) -> Option<Value> {
        let bytes = name.as_bytes();
        if bytes.is_empty() || bytes.len() > INHERIT_KEY_INLINE {
            return None;
        }
        let heap_id = self.heap.owner_id();
        // Pure pointer chase with no allocation: the heap cannot grow, so one
        // object-count read serves the whole re-walk.
        let object_count = self.heap.object_count();
        if recv.0 >= object_count {
            return None;
        }
        // The probe key is the receiver's IMMUTABLE shape, so every object of
        // one shape shares the verdict: a loop that allocates a fresh receiver
        // per iteration used to miss on every access and now hits as long as
        // its prototype chain has the same shape sequence. This resolution is
        // also hop 0 of the re-walk below, so a hit pays no extra heap read.
        let recv_hop = self.heap.try_get(recv)?;
        let recv_shape = recv_hop.shape_id;
        let bucket = inherit_bucket(heap_id, recv_shape, bytes);
        // The re-walk runs INSIDE the `with` so the matched entry is read in
        // place: `Cell::get()` copies the ~88-byte `InheritEntry` out of TLS on
        // every inherited read, while the entry is only inspected (its chain
        // compared against live shape ids) and never retained past the return.
        // The chase touches the heap only and never writes `INHERIT_CACHE`, so
        // the borrowed entry cannot be invalidated under it.
        INHERIT_CACHE.with(|cache| {
            for way in 0..INHERIT_CACHE_WAYS {
                let cell = &cache[bucket * INHERIT_CACHE_WAYS + way];
                let Some(entry) = inherit_way_ref(cell) else { continue };
                if !entry.matches(heap_id, recv_shape, bytes) {
                    continue;
                }
                // Re-walk the LIVE chain: every hop must still be the recorded
                // plain object (same immutable shape id, clean object header
                // word), and the links are followed on the live heap. Any
                // mismatch discards the entry, so a prototype mutation or shape
                // transition can only ever cost a walk.
                let hops = entry.hops as usize;
                if hops < 2 || hops > INHERIT_MAX_HOPS {
                    return None;
                }
                let mut cur = recv;
                for i in 0..hops {
                    // Hop 0 is the resolution that produced the probe key; the
                    // remaining hops are followed live. The range guard is
                    // inlined because `heap_get`'s `Result<&_, String>` forces
                    // drop glue and a landing pad for an error value that
                    // cannot exist on a chain that was just proven live.
                    let hop = if i == 0 {
                        recv_hop
                    } else {
                        if cur.0 >= object_count {
                            return None;
                        }
                        self.heap.get(cur)
                    };
                    if hop.shape_id != entry.chain[i] || hop.flags != 0 {
                        return None;
                    }
                    if i + 1 == hops {
                        if entry.slot == INHERIT_SLOT_ABSENT {
                            // The recorded verdict is "the chain ends here with
                            // no holder", which is only still true if it still
                            // ends.
                            return proto_of(hop).is_none().then_some(Value::Undefined);
                        }
                        let slot = entry.slot as usize;
                        return hop
                            .fields
                            .get(slot)
                            .map(crate::vm::ops_objects::clone_value);
                    }
                    cur = proto_of(hop)?;
                }
                return None;
            }
            None
        })
    }

    /// Record the verdict of the walk that just completed for `recv`/`key`,
    /// keyed on the receiver's immutable shape (see the cache overview).
    /// `chain` is the exact hop sequence that was walked (receiver first) and
    /// `slot` is the holder's own-data slot, or `None` when the walk proved
    /// the chain has no holder.
    ///
    /// Called only from the two terminal arms of the walk and only when every
    /// hop was recorded as plain, so a recorded verdict is a pure function of
    /// the shape chain plus the live field value.
    fn inherit_cache_store(
        &self,
        recv: ObjectRef,
        key: &PropKey,
        chain: &[u32],
        slot: Option<usize>,
    ) {
        let PropKey::Name(name) = key else { return };
        let bytes = name.as_bytes();
        if bytes.is_empty() || bytes.len() > INHERIT_KEY_INLINE {
            return;
        }
        if chain.len() < 2 || chain.len() > INHERIT_MAX_HOPS {
            return;
        }
        if let Some(s) = slot {
            if s >= INHERIT_SLOT_ABSENT as usize {
                return;
            }
        }
        // Same shape key the lookup uses. The receiver is live (the walk just
        // started from it), so a missing handle simply skips the store.
        let Some(recv_hop) = self.heap.try_get(recv) else { return };
        let mut entry = InheritEntry {
            heap_id: self.heap.owner_id(),
            recv_shape: recv_hop.shape_id,
            key_len: bytes.len() as u8,
            hops: chain.len() as u8,
            slot: slot.map_or(INHERIT_SLOT_ABSENT, |s| s as u16),
            chain: [0; INHERIT_MAX_HOPS],
            key: [0; INHERIT_KEY_INLINE],
        };
        entry.chain[..chain.len()].copy_from_slice(chain);
        entry.key[..bytes.len()].copy_from_slice(bytes);
        let bucket = inherit_bucket(entry.heap_id, entry.recv_shape, bytes);
        INHERIT_CACHE.with(|cache| {
            let base = bucket * INHERIT_CACHE_WAYS;
            // Move-to-front inside the bucket: the most recent verdict stays
            // in way 0 and the previous one is demoted, so a site that
            // alternates between two receivers keeps both.
            let previous = cache[base].get();
            cache[base + 1].set(previous);
            cache[base].set(Some(entry));
        });
    }

    /// The getter closure a `«get»` slot holds, when it is a guest function.
    /// A builtin accessor is never answered here: the generic walk owns its
    /// exact rule (`Map.prototype.size`, the `ThrowTypeError` poison).
    fn guest_getter_value(
        heap: &crate::reference::interpreter::Heap,
        v: &Value,
    ) -> Option<Value> {
        if matches!(v, Value::Closure { .. })
            || matches!(&v, Value::Object(o) if is_closure(heap, *o))
        {
            Some(crate::vm::ops_objects::clone_value(v))
        } else {
            None
        }
    }

    /// The getter closure `recv.<name>` resolves to, when a previous walk
    /// recorded that exact chain and every hop of it still holds.
    ///
    /// [`Self::inherit_cache_lookup_name`] for accessors: the probe re-walks
    /// the live prototype chain comparing immutable shape ids and then reads
    /// the holder's `«get»` slot from the live heap, so a stale entry costs a
    /// walk and can never answer with another object's getter.
    fn accessor_cache_lookup_name(
        &self, recv: ObjectRef, this_arg: &Value, name: &str,
    ) -> Option<AccessorHit> {
        let bytes = name.as_bytes();
        if bytes.is_empty() || bytes.len() > ACCESSOR_KEY_INLINE {
            return None;
        }
        let heap_id = self.heap.owner_id();
        let object_count = self.heap.object_count();
        if recv.0 >= object_count {
            return None;
        }
        // Hop 0 doubles as the probe key's shape resolution, so a hit pays no
        // extra heap read.
        let mut hop = self.heap.try_get(recv)?;
        let recv_shape = hop.shape_id;
        let bucket = inherit_bucket(heap_id, recv_shape, bytes);
        for way in 0..ACCESSOR_CACHE_WAYS {
            let Some(entry) = ACCESSOR_CACHE.with(|c| c[bucket * ACCESSOR_CACHE_WAYS + way].get())
            else {
                continue;
            };
            if !entry.matches(heap_id, recv_shape, bytes) {
                continue;
            }
            let hops = entry.hops as usize;
            if hops == 0 || hops > ACCESSOR_MAX_HOPS {
                return None;
            }
            let mut idx = 0usize;
            loop {
                // A hop that is no longer this exact ordinary object (a
                // different shape, or a header word this cache never
                // recorded) discards the verdict.
                if hop.shape_id != entry.chain[idx] || hop.flags != 0 {
                    return None;
                }
                if idx + 1 == hops {
                    let slot = hop.fields.get(entry.slot as usize)?;
                    // The slot is read live, so a getter replaced after the
                    // fact is observed; anything that is not a guest closure
                    // now (a builtin accessor, a data value, `undefined`)
                    // falls through to the generic walk.
                    if let Some(v) = self.folded_getter_value(recv, this_arg, slot, &entry) {
                        return Some(AccessorHit::Value(v));
                    }
                    return Self::guest_getter_value(&self.heap, slot).map(AccessorHit::Getter);
                }
                let next = proto_of(hop)?;
                if next.0 >= object_count {
                    return None;
                }
                hop = self.heap.get(next);
                idx += 1;
            }
        }
        None
    }

    /// The bytecode function a guest closure value runs. This VM holds two
    /// closure forms and a class getter is the second one: the internal
    /// `Value::Closure` record and the canonical guest closure object
    /// (`[fid, env]` under FLAG_CLOSURE, the form `vm_closure_env` allocates).
    /// Anything else — a builtin accessor, a bound function (`fields[0]` is
    /// its target, not an index), a ShadowRealm wrapper, a Proxy — answers
    /// `None`, which keeps the real call.
    fn getter_func_index(&self, getter: &Value) -> Option<u32> {
        match getter {
            Value::Closure { func, .. } => u32::try_from(*func).ok(),
            Value::Object(o) => {
                if !is_closure(&self.heap, *o) {
                    return None;
                }
                let h = self.heap.try_get(*o)?;
                if h.flags & crate::runtime::object::PROXY_INSTANCE != 0 {
                    return None;
                }
                let fid = match h.fields.first()? {
                    Value::Int(i) if *i >= 0 => *i as usize,
                    Value::Float(f) if *f >= 0.0 => *f as usize,
                    _ => return None,
                };
                u32::try_from(fid).ok()
            }
            _ => None,
        }
    }

    /// The value a recorded trivial getter returns, or `None` when the call
    /// must still happen: the live holder slot must hold the exact function
    /// that was folded, the getter's `this` must be the object this verdict
    /// was keyed on, and the receiver's own field must be a live data value
    /// (never a TDZ sentinel, which the getter's own read would raise on).
    fn folded_getter_value(
        &self, recv: ObjectRef, this_arg: &Value, holder_slot: &Value, entry: &AccessorEntry,
    ) -> Option<Value> {
        if entry.fold_func == u32::MAX {
            return None;
        }
        if self.getter_func_index(holder_slot)? != entry.fold_func {
            return None;
        }
        if !matches!(this_arg, Value::Object(r) if *r == recv) {
            return None;
        }
        let hop = self.heap.try_get(recv)?;
        let v = hop.fields.get(entry.fold_slot as usize)?;
        if matches!(v, Value::TdzSentinel) {
            return None;
        }
        Some(crate::vm::ops_objects::clone_value(v))
    }

    /// `(function index, receiver field slot)` when `getter`'s entire body is
    /// `return this.<key>` and the receiver holds `<key>` as a plain own data
    /// field, so invoking the getter can be answered by that read alone.
    ///
    /// The body of a guest function is immutable bytecode, so a match is a
    /// fact about the function that can never change. Everything the fold
    /// needs from the *heap* is re-proved on every hit instead (see
    /// [`Self::folded_getter_value`]), so a replaced getter, a shape
    /// transition or a TDZ binding is observed exactly as the call would be.
    fn trivial_getter_field(
        &self, recv: ObjectRef, this_arg: &Value, getter: &Value,
    ) -> Option<(u32, u16)> {
        if !matches!(this_arg, Value::Object(r) if *r == recv) {
            return None;
        }
        // `vm_get_this` answers the *global* object when the getter's frame
        // would be the only one on the stack. Folding is only valid when a
        // caller frame is present, which is exactly when the getter's own
        // `GetThis` yields the receiver it was handed.
        if self.frames.is_empty() {
            return None;
        }
        let func = self.getter_func_index(getter)?;
        let module = self.module.as_ref()?;
        let f = module.functions.get(func as usize)?;
        // A handler table, or any body other than exactly
        // `GetThis; GetPropConst(this, K); Ret` — where `K` is a cacheable
        // string constant — is not a fold.
        if !f.handlers.is_empty() {
            return None;
        }
        let body = f.blocks.first()?.instrs.as_slice();
        let [
            Instr::GetThis { dst: this_reg },
            Instr::GetPropConst { dst, obj, key },
            Instr::Ret { val },
        ] = body
        else {
            return None;
        };
        if obj != this_reg || val != dst {
            return None;
        }
        let inner = match f.constants.get(*key as usize) {
            Some(crate::vm::bytecode::Constant::Str(s)) => s.as_str(),
            _ => return None,
        };
        if inner.is_empty()
            || inner.len() > ACCESSOR_KEY_INLINE
            || crate::vm::helpers::is_private_key(inner)
        {
            return None;
        }
        let hop = self.heap.try_get(recv)?;
        if hop.flags != 0 {
            return None;
        }
        let shape = self.heap.get_shape(hop.shape_id)?;
        // A plain ordinary shape only: an environment record, array, class,
        // typed array or any other exotic receiver keeps the real call, whose
        // `[[Get]]` this fold does not claim to reproduce.
        if shape.flags != 0 || shape.field_names.first().is_some_and(|f| f.starts_with('«')) {
            return None;
        }
        let field = crate::vm::ops_objects::cached_own_field_slot(&self.heap, shape, inner)?;
        if field >= u16::MAX as usize {
            return None;
        }
        Some((func, field as u16))
    }

    /// Record the accessor a completed walk resolved for `recv`/`name`.
    /// `chain` is the exact hop sequence that was walked (receiver first) and
    /// `slot` is the holder's `«get»` field index.
    fn accessor_cache_store(
        &self, recv: ObjectRef, this_arg: &Value, name: &str, chain: &[u32], slot: usize,
        getter: &Value,
    ) {
        let bytes = name.as_bytes();
        if bytes.is_empty() || bytes.len() > ACCESSOR_KEY_INLINE {
            return;
        }
        if chain.is_empty() || chain.len() > ACCESSOR_MAX_HOPS {
            return;
        }
        if slot >= u16::MAX as usize {
            return;
        }
        let Some(recv_hop) = self.heap.try_get(recv) else { return };
        let (fold_func, fold_slot) = match self.trivial_getter_field(recv, this_arg, getter) {
            Some((func, field)) => (func, field),
            None => (u32::MAX, u16::MAX),
        };
        let mut entry = AccessorEntry {
            heap_id: self.heap.owner_id(),
            recv_shape: recv_hop.shape_id,
            key_len: bytes.len() as u8,
            hops: chain.len() as u8,
            slot: slot as u16,
            fold_func,
            fold_slot,
            chain: [0; ACCESSOR_MAX_HOPS],
            key: [0; ACCESSOR_KEY_INLINE],
        };
        entry.chain[..chain.len()].copy_from_slice(chain);
        entry.key[..bytes.len()].copy_from_slice(bytes);
        let bucket = inherit_bucket(entry.heap_id, entry.recv_shape, bytes);
        ACCESSOR_CACHE.with(|cache| {
            let base = bucket * ACCESSOR_CACHE_WAYS;
            // Move-to-front inside the bucket, exactly as `inherit_cache_store`
            // does, so a site that alternates between two receivers keeps both.
            let previous = cache[base].get();
            cache[base + 1].set(previous);
            cache[base].set(Some(entry));
        });
    }

    pub(crate) fn get_prop_or_accessor_object(
        &mut self,
        cur: ObjectRef,
        key: &PropKey,
        recv: Value,
    ) -> Result<PropOutcome, String> {
        self.get_prop_or_accessor_walk::<false>(cur,key,recv,&mut None,false,false)
    }

    pub(crate) fn vm_get_until_proxy(&mut self,target:Value,key:&Value,recv:Value)->Result<Result<PropOutcome,ObjectRef>,String>{
        self.vm_get_until_proxy_prechecked(target,key,recv,false)
    }

    /// Called from GetProp when its register-borrow fast lane already tested
    /// this exact Object + primitive String key and found no own-data hit.
    /// In that case repeating the same guard in the API and again in the
    /// generic walker adds multiple heap and TLS-cache probes to every
    /// inherited/missing property lookup. The bytecode register values cannot
    /// change between the proven precheck and this call: no guest code runs.
    ///
    /// All other users call vm_get_until_proxy (prechecked=false) and retain
    /// the original read semantics. Neither path caches guest object values.
    pub(crate) fn vm_get_until_proxy_prechecked(
        &mut self,target:Value,key:&Value,recv:Value,prechecked:bool,
    )->Result<Result<PropOutcome,ObjectRef>,String>{
        let string_object = matches!((&target,key),(Value::Object(_),Value::String(_)));
        if !prechecked {
            if let (Value::Object(o),Value::String(n))=(&target,key){
                if let Some(v)=self.try_fast_ordinary_own_load_name(*o,n){
                    return Ok(Ok(PropOutcome::Value(v)));
                }
            }
        }
        let Value::Object(o)=target else{return self.vm_get_prop_or_accessor(target,key.clone()).map(Ok);};
        let mut proxy=None;
        let own_checked=string_object||prechecked;
        // Answer a repeated plain inherited data read from the verdict cache
        // BEFORE materialising a `PropKey`: the cache keys on the exact key
        // bytes, so a hit needs no `memoized_prop_key` TLS probe and no `Rc`
        // clone (and no `Rc` drop). It runs only once own data is ruled out (a
        // String key with `own_checked` set), and the walk is told so it does
        // not probe the same cache a second time on a miss.
        let mut inherit_checked = false;
        if own_checked {
            if let Value::String(s) = key {
                let name = s.as_str();
                // The accessor verdict of that hoist: a repeated read that
                // resolves to an accessor is answered by the verdict cache
                // before materialising a `PropKey`, with the live receiver as
                // the getter's `this` — exactly the `Getter(f, recv)` the walk
                // would return, or, for a getter that is one field read, that
                // read's value. Probed BEFORE the plain-data verdict: the two
                // are mutually exclusive for one (receiver shape, key), so an
                // accessor read pays one probe instead of two.
                if accessor_cache_enabled()
                    && !name.is_empty()
                    && name.len() <= ACCESSOR_KEY_INLINE
                    && !crate::vm::helpers::is_private_key(name)
                {
                    if let Some(hit) = self.accessor_cache_lookup_name(o, &recv, name) {
                        return Ok(Ok(hit.into_outcome(&recv)));
                    }
                }
                if inherit_precheck_on()
                    && inherit_cache_enabled()
                    && !name.is_empty()
                    && name.len() <= INHERIT_KEY_INLINE
                    && !crate::vm::helpers::is_private_key(name)
                {
                    if let Some(v) = self.inherit_cache_lookup_name(o, name) {
                        return Ok(Ok(PropOutcome::Value(v)));
                    }
                    inherit_checked = true;
                }
            }
        }
        // The generic builtin-method / inherited-property lookup runs this on
        // every call, and `prop_key` clones the key string each time, while a
        // call site inside a loop resolves the same few names millions of
        // times. A `Value::String` key therefore MOVES one thread-local
        // `PropKey` out of a single-entry memo (a `PropKey` move is a pointer
        // move, not an allocation) and hands it back once the walk is done.
        // The memo is never borrowed across the walk, so a re-entrant lookup
        // (a getter that reads another property) just rebuilds its own entry:
        // the only cost of nesting is one extra rebuild, never a wrong key,
        // never a held borrow and never a panic.
        let shared_key = memoized_prop_key(key);
        let owned_fallback;
        let key: &PropKey = match &shared_key {
            Some(k) => k.as_ref(),
            None => {
                owned_fallback = prop_key(key)?;
                &owned_fallback
            }
        };
        let value=self.get_prop_or_accessor_walk::<true>(o,key,recv,&mut proxy,own_checked,inherit_checked)?;
        Ok(match proxy{Some(p)=>Err(p),None=>Ok(value)})
    }

    fn get_prop_or_accessor_walk<const DISPATCH:bool>(
        &mut self,mut cur:ObjectRef,key:&PropKey,recv:Value,proxy:&mut Option<ObjectRef>,
        already_checked_own_data:bool,inherit_checked:bool,
    )->Result<PropOutcome,String>{
        if !already_checked_own_data {
            if let Some(v)=self.try_fast_ordinary_own_load(cur,key){
                return Ok(PropOutcome::Value(v));
            }
        }
        let mut hops = 0usize;
        // Private names never resolve to `undefined`: a receiver whose whole
        // prototype chain lacks the key fails the brand check with a
        // TypeError (spec PrivateGet). The chain is still walked because the
        // VM installs private *methods* on the class prototype under the
        // non-enumerable `«m»` prefix.
        let private_key = matches!(key, PropKey::Name(n) if crate::vm::helpers::is_private_key(n));
        // Inherited-verdict fast lane. A repeated inherited read that was
        // already proved to be plain data one probe away is answered without
        // touching the per-hop shape/own-slot/special-slot/builtin machinery;
        // everything else (accessors, exotics, proxies, deep or mutated
        // chains, terminal errors) misses and walks exactly as before.
        let recv_ref = cur;
        // Accessor verdict first (see `ACCESSOR_CACHE`): it and the plain-data
        // verdict are mutually exclusive for one (receiver shape, key), so
        // probing the accessor one first costs an accessor read one probe.
        let accessor_ic_on = accessor_cache_enabled();
        if accessor_ic_on && !private_key {
            if let PropKey::Name(n) = key {
                if let Some(hit) = self.accessor_cache_lookup_name(recv_ref, &recv, n) {
                    return Ok(hit.into_outcome(&recv));
                }
            }
        }
        let inherit_ic_on = inherit_cache_enabled();
        if !inherit_checked && inherit_ic_on && !private_key {
            if let Some(v) = self.inherit_cache_lookup(recv_ref, key) {
                return Ok(PropOutcome::Value(v));
            }
        }
        // Recording accumulator: the exact hop sequence this walk visits,
        // kept only while every hop is a plain ordinary object (see
        // `INHERIT_CACHE`). `rec_chain[..rec_len]` always describes hops
        // `0..rec_len` of the walk in progress.
        let mut rec_chain = [0u32; INHERIT_MAX_HOPS];
        let mut rec_len = 0usize;
        let mut rec_on = inherit_ic_on
            && !private_key
            && matches!(key, PropKey::Name(_));
        // Accessor accumulator: the same hop sequence, kept only while every
        // hop is an ordinary object (no exotic branch below can then have
        // answered for it) and no hop is the terminal `Class` delegation.
        let mut acc_chain = [0u32; ACCESSOR_MAX_HOPS];
        let mut acc_len = 0usize;
        let mut acc_on = accessor_ic_on
            && !private_key
            && matches!(key, PropKey::Name(_));
        loop {
            hops += 1;
            if hops > 256 {
                return Ok(PropOutcome::Value(Value::Undefined));
            }
            // Compute all immutable shape characteristics from the SAME
            // validated heap object. Before this, every inherited/missing
            // property lookup repeated heap_get for ModuleNamespace and for
            // the String wrapper, then repeated get_shape for the typed/view
            // category. These probes cannot have observable JS side effects.
            // Sidecar handlers still execute when their exact guards match.
            //
            // The prototype link and the `"Class"` predicate are read from
            // this same resolution as well: every path from here to the hop's
            // tail is provably side-effect free (the namespace, string-exotic,
            // buffer, typed-array, array, own-slot, special-slot and
            // builtin-method branches either return or fall through without
            // executing guest code or mutating a header), so the link cannot
            // change underneath us. `ObjectRef` is a stable index into the
            // heap's slot table, so it stays valid even if a later hop's
            // exotic handler allocates. This removes one `heap_get` and one
            // `get_shape` per prototype hop of every inherited read.
            let (shape_id, flags, hflags, nfields, class, next, is_class, plain_hop) = {
                let h = heap_get(&self.heap, cur)?;
                if DISPATCH && !private_key
                    && h.flags & crate::runtime::object::PROXY_INSTANCE != 0 {
                    *proxy = Some(cur);
                    return Ok(PropOutcome::Value(Value::Undefined));
                }
                // ONE shape resolution serves both the flags read and the
                // name-derived class: read `flags` and the four class
                // predicates off the same borrow instead of a second
                // `get_shape` inside the classifier. Shapes are immutable, so
                // the class is byte-identical to the two-lookup form; the only
                // change is one fewer Vec index per prototype hop on the
                // generic builtin-method / inherited-property walk.
                //
                // `h.flags` (the OBJECT header word) is carried out too: the
                // array/view named-property sidecar is keyed by it, and
                // re-resolving the header just to test one bit would defeat
                // the point of this single resolution.
                let next = proto_of(h);
                match self.heap.get_shape(h.shape_id) {
                    Some(shape) => (
                        h.shape_id,
                        shape.flags,
                        h.flags,
                        h.fields.len(),
                        compute_shape_class(shape),
                        next,
                        shape.name.as_bytes() == b"Class",
                        inherit_plain_hop(shape, h.flags),
                    ),
                    None => (
                        h.shape_id,
                        0,
                        h.flags,
                        h.fields.len(),
                        ShapeClass::NONE,
                        next,
                        false,
                        false,
                    ),
                }
            };
            // Record this hop (or give up recording for the rest of the walk
            // the moment a hop is not a plain ordinary object). Pushing at the
            // hop head keeps `rec_chain[..rec_len]` equal to the hops walked
            // when either terminal arm below stores the verdict.
            if rec_on {
                if !plain_hop || rec_len >= INHERIT_MAX_HOPS {
                    rec_on = false;
                } else {
                    rec_chain[rec_len] = shape_id;
                    rec_len += 1;
                }
            }
            if acc_on {
                let ordinary_hop = hflags == 0
                    && flags == 0
                    && !is_class
                    && !class.namespace
                    && !class.string_exotic
                    && !class.is_view
                    && !class.typed_array
                    && self.buffers.get(cur.0).is_none();
                if !ordinary_hop || acc_len >= ACCESSOR_MAX_HOPS {
                    acc_on = false;
                } else {
                    acc_chain[acc_len] = shape_id;
                    acc_len += 1;
                }
            }
            if class.namespace {
                return Ok(PropOutcome::Value(self.module_namespace_value(cur,key)?
                    .unwrap_or(Value::Undefined)));
            }
            if class.string_exotic {
                if let Some(d) = self.string_exotic_own(cur,key) {
                    return Ok(PropOutcome::Value(d.value.unwrap_or(Value::Undefined)));
                }
            }
            if class.is_view || self.buffers.get(cur.0).is_some(){
                if let Some(v)=self.vm_buffer_property(cur,key)?{return Ok(PropOutcome::Value(v));}
            }
            // Only typed-array shapes need the name, and the class flag is a
            // pure function of the (immutable) shape name. The name is copied
            // into a stack buffer instead of cloning the shape's `String`:
            // the clone was one heap allocation per typed-array read, on the
            // hottest exotic receiver there is. Every name
            // `is_typed_array_name` accepts is at most `TYPED_NAME_MAX` bytes
            // ("Uint8ClampedArray"), and a name that does not fit cannot pass
            // `typed_array_name_candidate`, so it falls back to the clone and
            // the answer is unchanged either way.
            let mut typed_name_buf = [0u8; TYPED_NAME_MAX];
            let mut typed_name_owned: Option<String> = None;
            let mut typed_name_len: Option<usize> = None;
            if class.typed_array {
                if let Some(shape) = self.heap.get_shape(shape_id) {
                    let bytes = shape.name.as_bytes();
                    if bytes.len() <= TYPED_NAME_MAX {
                        typed_name_buf[..bytes.len()].copy_from_slice(bytes);
                        typed_name_len = Some(bytes.len());
                    } else {
                        typed_name_owned = Some(shape.name.clone());
                    }
                }
            }
            let typed_shape: Option<&str> = match (&typed_name_owned, typed_name_len) {
                (Some(owned), _) => Some(owned.as_str()),
                (None, Some(len)) => Some(std::str::from_utf8(&typed_name_buf[..len]).unwrap_or("")),
                (None, None) => None,
            };
            // `array_named` already refuses to serve anything unless this
            // exact header bit is set, so testing it first is exactly
            // equivalent — and it keeps the common case (an array or view
            // with no named sidecar properties) from materialising the key
            // name `String` that `array_named_property` needs, plus the map
            // probe. The bit is the OBJECT header word, read by this hop's
            // single header resolution above, so the guard costs one AND.
            let named_sidecar =
                hflags & crate::runtime::object::ARRAY_NAMED_PROPERTIES != 0;
            if let Some(sn)=typed_shape {
                if named_sidecar {
                    if let Some(d)=self.heap.array_named_property(cur,&crate::vm::helpers::prop_key_name(key)){
                        if d.accessor(){
                            let f=d.get.clone().unwrap_or(Value::Undefined);
                            return Ok(if matches!(f,Value::Undefined){PropOutcome::Value(Value::Undefined)}else{PropOutcome::Getter(f,recv.clone())});
                        }
                        return Ok(PropOutcome::Value(d.value.clone().unwrap_or(Value::Undefined)));
                    }
                }
                // `ta_prop` answers `length`/`byteLength`/`byteOffset`/`buffer`
                // as if they were OWN properties of the view. They are not:
                // they are ACCESSORS on `%TypedArray%.prototype`, and their
                // brand check applies to the [[Get]] *Receiver*. That shortcut
                // is therefore valid only when the Receiver IS this view. With
                // any other Receiver — a Proxy forwarding `[[Get]]`
                // (`new Proxy(ta,{})`, `Array.prototype.forEach.call(px,…)`,
                // `Reflect.get(ta,"length",other)`) — the walk must continue to
                // `%TypedArray%.prototype`, whose `«get»length` slot below
                // returns `Getter(f, recv)`: the getter then rejects a Proxy
                // (no `[[TypedArrayName]]` slot, node raises a TypeError) or
                // answers for another typed array. Indices stay own data
                // properties for every Receiver.
                let receiver_is_self=matches!(&recv,Value::Object(r) if *r==cur);
                let branded=matches!(key,PropKey::Name(n)
                    if matches!(n.as_str(),"length"|"byteLength"|"byteOffset"|"buffer"));
                if receiver_is_self || !branded {
                    if let Some(v) = self.ta_prop(sn, cur, key, flags, nfields)? {
                        return Ok(PropOutcome::Value(v));
                    }
                }
            }
            if flags & FLAG_ARRAY != 0 {
                if named_sidecar {
                    if let Some(d)=self.heap.array_named_property(cur,&crate::vm::helpers::prop_key_name(key)){
                        if d.accessor(){
                            let f=d.get.clone().unwrap_or(Value::Undefined);
                            return Ok(if matches!(f,Value::Undefined){PropOutcome::Value(Value::Undefined)}else{PropOutcome::Getter(f,recv.clone())});
                        }
                        return Ok(PropOutcome::Value(d.value.clone().unwrap_or(Value::Undefined)));
                    }
                }

                // A string key that is a canonical array index reads the
                // backing store: `a["1"]` === `a[1]` (ES 10.4.2.1).
                let idx = match key {
                    PropKey::Index(i) => Some(*i),
                    PropKey::Name(n) => crate::vm::helpers::canonical_array_index(n),
                    _ => None,
                };
                if let Some(i) = idx {
                    if i>=0 && crate::runtime::object::has_indexed_descriptors(heap_get(&self.heap,cur)?) {
                        if let Some(pair)=self.heap.indexed_accessor(cur,i as usize){
                            return Ok(if matches!(pair.get,Value::Undefined){PropOutcome::Value(Value::Undefined)}
                                else{PropOutcome::Getter(pair.get.clone(),recv.clone())});
                        }
                    }
                    if i >= 0 && (i as usize) < nfields {
                        // Front-gap arrays keep a dead prefix, so the logical
                        // index is `i + head` (zero for every other object).
                        let slot = {
                            let h = heap_get(&self.heap, cur)?;
                            let head = crate::runtime::object::array_head(h);
                            h.fields.get(i as usize + head).map(crate::vm::ops_objects::clone_value)
                        };
                        if let Some(v) = slot {
                            if !matches!(v, Value::TdzSentinel) {
                                return Ok(PropOutcome::Value(v));
                            }
                        }
                    }
                    // hole: fall through to the prototype chain
                }
                if let PropKey::Name(n) = &key {
                    if n == "length" {
                        return Ok(PropOutcome::Value(crate::vm::helpers::int_or_float(self.heap.array_length(cur) as i64)));
                    }
                }
            }
            // The shape is BORROWED, not cloned: `Shape::clone` allocates the
            // `name` String plus the `field_names`/`field_types` Vecs, and
            // this runs on every property read. Everything below only needs
            // to look up a slot index, so the borrow is dropped before the
            // next hop.
            if let Some(shape) = self.heap.get_shape(shape_id) {
                // ES §7.3.13/§7.3.14 `PrivateElementFind`: a private element is
                // visible only on an object that carries the brand, and a Proxy
                // NEVER exposes the target's private elements. `[[Get]]` on a
                // Proxy forwards to the target with the Proxy as *Receiver*, so
                // `proxy.#x` arrives here with `cur` = the target and `recv` =
                // the Proxy; serving the target's private slot would leak the
                // brand (node throws "Cannot read private member #x from an
                // object whose class did not declare it"). Ordinary receivers
                // — including the genuine one for a private *method* installed
                // on the class prototype — are untouched.
                let private_visible = !private_key || !self.vm_is_proxy(&recv);
                if private_visible {
                // An array-index key on an ordinary object is the canonical
                // string key (`o[1]` reads the own property "1"), so the
                // shape lookup is keyed by name (arrays consumed `Index`
                // above, against their backing store). A `Name` key is used
                // in place — no `prop_key_name` clone on the hot path.
                //
                // An `Index` key needs its decimal text for the lookups
                // below, and `i.to_string()` was one heap allocation per
                // read on every path that reaches here with an index key:
                // an array read the dense lane declines (a hole, an
                // out-of-range index, an indexed descriptor) and every
                // numeric key on an ordinary object. `dec_index` writes the
                // identical digits into a stack buffer, so the lookup borrows
                // `&str` from the stack and nothing allocates.
                let mut index_buf = [0u8; INDEX_BUF_LEN];
                let n: &str = match key {
                    PropKey::Name(n) => n.as_str(),
                    PropKey::Index(i) => dec_index(&mut index_buf, *i),
                };
                let h = heap_get(&self.heap, cur)?;
                // ONE GC-safe object resolution serves the whole ordinary
                // branch: the shape's own data slot, its `«m»` method slot,
                // its `«get»` accessor, its `«set»` setter and the synthesized
                // builtin are all read from `fields` through this borrow, and
                // it never spans a guest call or a safepoint, so no collection
                // can move the object underneath it.
                if let Some(idx) = crate::vm::ops_objects::cached_own_field_slot(&self.heap,shape,n) {
                    if shape.name == "Arguments" {
                        if let Some(v)=self.heap.mapped_argument_value(cur,n) {return Ok(PropOutcome::Value(v));}
                    }
                    // A plain ordinary holder one or more hops down the chain:
                    // this is exactly the verdict `INHERIT_CACHE` records.
                    // `Arguments` above can never reach here (its shape is not
                    // a recorded family), so the value is the own field.
                    if rec_on {
                        self.inherit_cache_store(recv_ref, key, &rec_chain[..rec_len], Some(idx));
                    }
                    let v = crate::vm::ops_objects::clone_value(&h.fields[idx]);
                    return Ok(PropOutcome::Value(v));
                }
                // Methods are stored with "«m»" prefix for non-enumerable attribute.
                let specials = cached_special_slots(&self.heap, shape, n);
                if let Some(idx) = specials.method {
                    let v = crate::vm::ops_objects::clone_value(&h.fields[idx]);
                    return Ok(PropOutcome::Value(v));
                }
                // Accessor slot: «get»<key> holds the getter closure.
                if let Some(gi) = specials.getter {
                    let f = crate::vm::ops_objects::clone_value(&h.fields[gi]);
                    {
                        if let Value::BuiltinMethod{method,..}=&f{
                            if matches!(method.as_str(),"MapProto.get size"|"SetProto.get size"){
                                return self.collection_size_getter(method,&recv).map(PropOutcome::Value);
                            }
                        }
                        if matches!(&f,Value::BuiltinMethod{method,..} if method=="ThrowTypeError") {
                            // The poison applies to strict functions, strict
                            // `arguments` and %Function.prototype% itself; an
                            // ordinary sloppy function keeps the legacy
                            // `undefined` answer (test262
                            // language/arguments-object/10.6-13-a-*).
                            if self.restricted_property_applies(&recv) {
                                return Err("TypeError: restricted arguments callee".into());
                            }
                            return Ok(PropOutcome::Value(Value::Undefined));
                        }
                        let guest_closure = matches!(f, Value::Closure { .. })
                            || matches!(&f, Value::Object(o) if is_closure(&self.heap, *o));
                        let callable = guest_closure
                            || matches!(&f,Value::BuiltinMethod{method,..} if crate::vm::ops_objects::builtin_fn_name_is_some(method));
                        if callable {
                            if acc_on && guest_closure {
                                self.accessor_cache_store(
                                    recv_ref, &recv, n, &acc_chain[..acc_len], gi, &f,
                                );
                            }
                            return Ok(PropOutcome::Getter(f, recv.clone()));
                        }
                        // An absent getter still shadows inherited data.
                        return Ok(PropOutcome::Value(Value::Undefined));
                    }
                }
                if specials.setter {
                    // A private accessor with only a setter has no [[Get]]
                    // and PrivateFieldGet MUST throw TypeError. Ordinary
                    // public setters instead read as undefined.
                    if private_key {
                        return Err("TypeError: private accessor has no getter".into());
                    }
                    return Ok(PropOutcome::Value(Value::Undefined));
                }
                // Builtin method table for special shapes (shared with
                // the plain walk in ops_objects). A user override
                // installed further up the chain (e.g. a reassigned
                // `Array.prototype[Symbol.iterator]`) wins: the chain is
                // still walked so the own field is found there. A deletion
                // suppresses the fast path too (read resolves to
                // `undefined`).
                // Only a real candidate virtual builtin needs the costly
                // prototype override/deletion walk. Accessors and own data
                // were already resolved above; other keys proceed through
                // the unchanged live prototype chain.
                //
                // Resolve the name first and materialise only on the arm that
                // returns it. The guards below are pure reads of the live
                // chain, and every materialised builtin prototype owns its
                // methods as real `«m»` slots, so the eager form built,
                // dropped and freed a `Box<Value>` + `String` on EVERY such
                // read (measured: 2 of the 4 allocations per `a.push` read).
                if crate::vm::ops_objects::builtin_method_serves(&shape.name, n) {
                    let null_plain_object = shape.name=="Object"
                        && proto_of(h).is_none()
                        && self.builtin_protos.get("ObjectPrototype")!=Some(&cur);
                    if !null_plain_object
                        && !self.chain_has_own_field(cur,n)?
                        && !self.chain_has_deleted_prop(cur,n) {
                        if let Some(spec) =
                            crate::vm::ops_objects::builtin_method_spec(&shape.name, n) {
                            return Ok(PropOutcome::Value(spec.value(&recv)));
                        }
                    }
                    // The synthesized builtin was suppressed by an own field
                    // further up the chain or by an explicit `delete`. That
                    // answer is NOT a pure function of the shape chain (it
                    // reads `deleted_builtin_props` and the live chain), so
                    // this walk must not be recorded.
                    rec_on = false;
                }
                }
            }
            // A class object's [[Prototype]] IS its superclass
            // constructor, and a BUILTIN superclass is a callable
            // Value rather than a heap ObjectRef, so `proto_of`
            // cannot encode it: the ordinary hop would land on
            // %Function.prototype% and skip the superclass's statics
            // entirely. Delegate the read instead, but only when a
            // next prototype exists, so a getter already invoked on
            // this object is not invoked twice.
            //
            // The prototype link, the shape name and the inherited
            // slot all come from one heap resolution. `shape_name_of`
            // cloned the shape name String on EVERY prototype hop of
            // every inherited/missing property lookup, and
            // `shape_name_ref` would still resolve the handle a second
            // time; the comparison only needs the bytes, so the link and
            // the shape test are both read from this single borrow.
            // The inherited slot is *not* read here: it only matters for a
            // `"Class"` shape, and reading it unconditionally would clone a
            // Value on every hop (the uncached walk only read it on the
            // `"Class"` branch, and a String slot would allocate).
            //
            // Both facts were already read from this hop's single header
            // resolution above; re-resolving them here cost one `heap_get`
            // and one `get_shape` per hop on every inherited read.
            match next {
                Some(p) => {
                    if is_class {
                        if let Some(v@Value::BuiltinMethod{..})=
                            heap_get(&self.heap, cur)?.fields.get(2).cloned() {
                            // The inherited builtin may expose an accessor.
                            // `recv` is still the *subclass constructor*, not
                            // the intrinsic in the superclass slot, so the
                            // accessor is dispatched with `this` = the
                            // subclass (`class A extends Array {}` reads the
                            // inherited `%Array%[@@species]` as `A`).
                            let r=self.ctor_super_get(&v,key,recv.clone())?;
                            if !matches!(r,PropOutcome::Value(Value::Undefined)) {
                                return Ok(r);
                            }
                        }
                    }
                    cur = p;
                }
                None => {
                    if private_key {
                        let PropKey::Name(n) = key else { unreachable!() };
                        return Err(format!(
                            "TypeError: Cannot read private member {n} from an object whose class did not declare it"
                        ));
                    }
                    // Class [[Prototype]] is its actual superclass
                    // constructor. Builtin constructors are represented as
                    // callable Values (not heap ObjectRefs), so the ordinary
                    // heap-prototype walk cannot follow them. Invoke the
                    // SAME canonical property adapter used by direct reads.
                    // Own class slots were checked first; no guest effects
                    // have been performed twice.
                    if is_class {
                        if let Some(v@Value::BuiltinMethod{..})=
                            heap_get(&self.heap, cur)?.fields.get(2).cloned() {
                            return self.ctor_super_get(&v,key,recv);
                        }
                    }
                    // The chain ended with no holder. For a recorded plain
                    // chain that fact is a pure function of the shape
                    // sequence (the live walk above just re-proved each hop),
                    // so it is cacheable as a terminal miss.
                    if rec_on {
                        self.inherit_cache_store(recv_ref, key, &rec_chain[..rec_len], None);
                    }
                    return Ok(PropOutcome::Value(Value::Undefined));
                }
            }
        }
    }

    /// Property write with accessor dispatch: a `«set»<key>` slot yields
    /// `SetOutcome::Setter`; a getter-only accessor ignores the write
    /// (sloppy mode); otherwise the normal own-write path runs.
    pub fn vm_set_prop_or_accessor(
        &mut self,
        obj: Value,
        key: Value,
        val: Value,
    ) -> Result<SetOutcome, String> {
        self.vm_set_prop_walk::<false>(obj,&key,val,&mut None)
    }

    pub(crate) fn vm_set_until_proxy(&mut self,obj:Value,key:&Value,val:Value)->Result<Result<SetOutcome,ObjectRef>,String>{
        let mut proxy=None;
        let outcome=self.vm_set_prop_walk::<true>(obj,key,val,&mut proxy)?;
        Ok(match proxy{Some(p)=>Err(p),None=>Ok(outcome)})
    }

    /// Guard recipe for an existing writable own DATA field. Safe to call
    /// from the VM register opcode *before* cloning the object/key/value.
    /// Performs exactly the same exclusions as vm_set_prop_walk's original
    /// own-data fast store: Proxy, arrays, exotics, private/engine keys,
    /// accessors, readonly descriptors, mapped arguments and sidecars.
    /// No guest code executes and the returned slot contains no GC pointer.
    #[inline]
    pub(crate) fn vm_fast_ordinary_own_store_slot(
        &self, o: ObjectRef, n: &str,
    ) -> Option<usize> {
        if n.starts_with('«')
            || n=="constructor"
            || n.starts_with("@@symbol:")
            || crate::vm::helpers::is_private_key(n) {
            return None;
        }
        let h=heap_get(&self.heap,o).ok()?;
        if h.flags & (crate::runtime::object::PROXY_INSTANCE | FLAG_ARRAY) != 0 {
            return None;
        }
        let shape=self.heap.get_shape(h.shape_id)?;
        // "Is this object an environment record?" — `Interpreter::env_record`,
        // the one authoritative test: identity with the live `global_env`
        // first, then the compiler's own `«outer»`/`«this»` markers. Identity
        // is what names the global record, because `SetGlobalEnv` installs the
        // object the program's own prologue built and nothing replaces it —
        // and because the record's first field is a *seeded builtin*
        // (`Function`), not the `«this»` marker `env_is_record` looks for.
        //
        // The test is **lazy on purpose**: only a delete-derived (`shape-…`)
        // name can need it to admit the shape, and only a `«`-first field can
        // need it for the marker exemption below. An ordinary object shape —
        // every ordinary store in the engine — pays one `starts_with` and
        // nothing else, exactly as before this lane.
        let name_ok = shape.name=="Object" || shape.name.starts_with("shape+");
        let marker_first = shape.field_names.first().is_some_and(|f|f.starts_with('«'));
        let live_env = (!name_ok || marker_first) && self.env_record(o,shape);
        // A **delete-derived** descriptor (`shape-…`) is the record's own field
        // list under another name: `vm_del_prop` copies the names, types, flags
        // and element kind and only renames the descriptor. The engine produces
        // one on *every* park — the Tier-1 handler writes a transfer holder
        // (`«baseline-frame»`) into the global record and deletes it again, so
        // after the first park the record rests on a `shape-…` name for the rest
        // of the run (`backend::baseline::PLAIN_SHAPE_NAME` is that resting
        // descriptor). The native global-variable lane
        // (`backend::baseline::is_ordinary_shape`) and the read lane
        // (`ops_calls::tier1_plain_env_read`) already admit it by name; without
        // the same admission here every global `var` store after the first park
        // loses this guarded lane for the whole run and takes the generic
        // `[[Set]]` walk instead.
        //
        // Measured (default tier, `m_len`, 1.2 M global stores): this function
        // declined every one of them (`direct_stores=0`, against 1 200 140 on
        // `--tier=vm-only`, where no park ever renames the record). Adding one
        // field to the record *after* the parks moves it onto an add-derived
        // `shape+*` name and the very same bytecode then stores 1 200 007
        // times: the name is the whole difference.
        //
        // The admission is a **name filter only**. The slot still comes from the
        // immutable shape's own field list and every per-object guard below
        // still runs (own field present, no Proxy/array, no buffer /
        // mapped-arguments / array-named sidecar, no `«get»`/`«set»` marker,
        // writable descriptor), so this lane can only ever write the slot the
        // generic walk would write. It is granted to an environment record only,
        // whose bindings *are* plain own data fields — never to an arbitrary
        // object that happens to carry a delete-derived shape.
        let resting_env = !name_ok && live_env && shape.name.starts_with("shape-");
        if shape.flags!=0
            || !(name_ok || resting_env)
            || (!live_env && marker_first) {
            if env_store_probe_on() {
                env_store_probe(o,shape,h.fields.len(),"admission",live_env);
            }
            return None;
        }
        let Some(slot)=crate::vm::ops_objects::cached_own_field_slot(&self.heap,shape,n) else {
            if env_store_probe_on() {
                env_store_probe(o,shape,h.fields.len(),"no-own-slot",live_env);
            }
            return None;
        };
        if h.fields.get(slot).is_none()
            || self.buffers.get(o.0).is_some()
            || self.heap.arguments_map(o).is_some()
            || self.heap.array_named_property(o,n).is_some() {
            if env_store_probe_on() {
                env_store_probe(o,shape,h.fields.len(),"field-or-sidecar",live_env);
            }
            return None;
        }
        // Share the existing immutable shape's bounded special-slot cache
        // with GetProp. The previous direct-set guard scanned every field
        // for two accessor prefixes on *every* monomorphic write.
        let specials=cached_special_slots(&self.heap,shape,n);
        if specials.getter.is_some() || specials.setter
            || self.property_attrs.get(&crate::vm::fast_hash::attr_key(o.0,n))
                .is_some_and(|attrs|!attrs.0) {
            if env_store_probe_on() {
                env_store_probe(o,shape,h.fields.len(),"accessor-or-attrs",live_env);
            }
            return None;
        }
        Some(slot)
    }

    /// The `TypeError` a **strict** `[[Set]]` raises when the receiver is a
    /// primitive, or `None` for every other receiver.
    ///
    /// ES §10.1.9: `OrdinarySet` on a primitive operates on the transient
    /// wrapper, which has no such own property and is not extensible, so
    /// `Set` fails. `PutValue` (§6.2.5.6) then throws `TypeError` in strict
    /// code and is a silent no-op in sloppy code. The walker used to swallow
    /// both, so `"use strict"; var s = "abc"; s.x = 1` returned normally —
    /// a missing throw versus node.
    ///
    /// `String` is the only primitive with own properties: `length` and the
    /// in-range indices are non-writable data properties of its wrapper, so
    /// those report node's "Cannot assign to read only property" wording
    /// instead of "Cannot create property". Both spellings are V8's exactly
    /// (the key is the *property key*, so a `@@symbol:<id>` engine key renders
    /// as the symbol's descriptive string, and the value is quoted with `'`
    /// and left unescaped).
    ///
    /// Only reached on the failing strict path, so its allocations are off
    /// every hot route.
    fn primitive_set_type_error(&self, recv: &Value, key: &PropKey) -> Option<String> {
        let (type_name, text) = match recv {
            Value::String(s) => ("string", s.as_str().to_string()),
            Value::Utf16String(u) => ("string", String::from_utf16_lossy(u)),
            Value::Int(i) => ("number", i.to_string()),
            Value::Float(f) | Value::Number(f) => {
                ("number", crate::runtime::number::js_number_to_string(*f))
            }
            Value::Bool(b) => ("boolean", if *b { "true" } else { "false" }.to_string()),
            Value::Symbol(id) => (
                "symbol",
                String::from_utf16_lossy(&self.symbol_registry.descriptive_string(*id)),
            ),
            // A BigInt PRIMITIVE is a heap `Object` in this VM — shape
            // `BigInt` with a `«digits»` first field — but a primitive in ES
            // (§6.1.6.2). node names it `bigint` and quotes the decimal text
            // exactly as stored, sign included (`-5n` → `'-5'`).
            Value::Object(_) => match crate::vm::helpers::bigint_digits(&self.heap, recv) {
                Some(digits) => ("bigint", digits.to_string()),
                // A BigInt WRAPPER (`Object(1n)`, shape `BigIntObj`) and
                // every other heap object are ordinary `[[Set]]` receivers:
                // their writes succeed, so they have no primitive wording.
                None => return None,
            },
            // `null`/`undefined` throw earlier with their own message;
            // closures and builtin function values are objects, so a write to
            // them is ordinary `[[Set]]` (node does not throw for `f.x = 1`);
            // the TDZ sentinel is not guest-observable.
            _ => return None,
        };
        let key_text = match key {
            PropKey::Name(n) => match n.strip_prefix("@@symbol:")
                .and_then(|s| s.parse::<u64>().ok())
            {
                Some(id) => String::from_utf16_lossy(
                    &self.symbol_registry.descriptive_string(id),
                ),
                None => n.clone(),
            },
            PropKey::Index(i) => i.to_string(),
        };
        // A `String` wrapper's own properties (`length` and the in-range
        // indices) are non-writable data properties, so node words those as a
        // read-only assignment. Reuse the canonical string-exotic descriptor
        // table instead of re-deriving the set here; it answers `None` for
        // every other receiver and key.
        let read_only = crate::runtime::string::string_exotic_descriptor(recv, &key_text)
            .is_some();
        if read_only {
            Some(format!(
                "TypeError: Cannot assign to read only property '{key_text}' of {type_name} '{text}'"
            ))
        } else {
            Some(format!(
                "TypeError: Cannot create property '{key_text}' on {type_name} '{text}'"
            ))
        }
    }

    fn vm_set_prop_walk<const DISPATCH:bool>(&mut self,obj:Value,key:&Value,val:Value,proxy:&mut Option<ObjectRef>)->Result<SetOutcome,String>{
        // On a speculative String-key own-store, cheap reject first. Most
        // first writes have no own slot; do not query optional side tables
        // (array-named, mapped arguments, ArrayBuffer) for those misses.
        // Fall through unchanged for exotic receivers, descriptors and
        // prototype/accessor behavior.
        if let (Value::Object(o), Value::String(n)) = (&obj, key) {
            if let Some(slot) = self.vm_fast_ordinary_own_store_slot(*o, n) {
                heap_get_mut(&mut self.heap, *o)?.fields[slot] = val;
                crate::vm::ops_objects::property_ic_direct_store();
                return Ok(SetOutcome::Done(true));
            }
        }
        // Constructor-pattern ADD (`this.x = v` on a fresh plain object). The
        // lane proves — keyed on the receiver's shape and its LIVE prototype
        // chain — that this write is a plain own-property addition with no
        // descriptor row, no accessor and no non-writable row in the way, and
        // then performs the byte-identical transition. Every case it cannot
        // prove hands the value straight back (`Some(val)`, no clone) to the
        // unchanged generic walk below.
        let val = match (&obj, key) {
            (Value::Object(o), Value::String(n)) => {
                match self.vm_fast_ordinary_clean_add(*o, n, val)? {
                    None => return Ok(SetOutcome::Done(true)),
                    Some(given_back) => given_back,
                }
            }
            _ => val,
        };
        let key = prop_key(&key)?;
        // The register VM reaches this walker directly (not vm_set_prop).
        // Materialize a new private brand for every evaluated class object.
        let val = if matches!(&key,PropKey::Name(k) if k=="«privpf»")
            && matches!(&obj,Value::Object(o) if
                crate::vm::helpers::shape_name_of(&self.heap,*o).as_deref()==Some("Class"))
            && matches!(&val,Value::String(s) if s.starts_with("«p") && s.ends_with('»'))
        {
            crate::vm::ops_objects::fresh_class_private_brand()
        } else {val};
        // Native constructor statics are ordinary own properties of the
        // canonical heap-backed function object. Both dot SetProp and
        // computed SetElem/Reflect.set must reach identical descriptor slots.
        if matches!(&obj,Value::BuiltinMethod{method,..} if method=="RegExp"){
            if let Some(storage)=self.native_static_storage(&obj,&key)?{
                // The RegExp Annex-B static own properties are accessors.
                // Assignments must call the live setter with the intrinsic
                // function itself as `this` (not the sidecar ObjectRef).
                // A getter-only static is immutable through ordinary Set;
                // after deletion/redefinition, normal data writes apply.
                let name=crate::vm::helpers::prop_key_name(&key);
                let accessor={
                    let h=crate::vm::helpers::heap_get(&self.heap,storage)?;
                    let shape=self.heap.get_shape(h.shape_id)
                        .ok_or("missing RegExp static shape")?;
                    let set=shape.field_names.iter().position(|k|k==&format!("«set»{name}"));
                    let get=shape.field_names.iter().any(|k|k==&format!("«get»{name}"));
                    (set.and_then(|i|h.fields.get(i).cloned()),get)
                };
                if let Some(setter)=accessor.0{
                    return Ok(SetOutcome::Setter(setter,obj,val));
                }
                if accessor.1{
                    if self.cur_strict(){return Err("TypeError: read-only RegExp legacy accessor".into());}
                    return Ok(SetOutcome::Done(false));
                }
                return Ok(SetOutcome::Done(self.set_prop_object(storage,&key,val)?));
            }
        }
        // ONE funnel for EVERY OTHER native function value (a constructor, a
        // static method, a namespace-less intrinsic, `parseInt`, …):
        // `ops_objects::vm_set_prop_builtin` runs the three steps of ES
        // OrdinarySet against the value's sidecar/bag records — own accessor
        // dispatch, the inherited setter / read-only walk (`caller`/`arguments`
        // poison included), then the expando-bag store, refusing exactly where
        // node refuses. Before it, every native function value that was not on
        // the short allow-list below fell into this match's `_` arm and
        // answered `Done(true)` WITHOUT storing anything: `Array.zz = 5` left
        // `Array.zz` undefined, `"zz" in Array` false, `Object.keys(Array)`
        // empty, and `Array.obj = {}; Array.obj.q = 1` aborted the process.
        if matches!(obj,Value::BuiltinMethod{..}){
            return self.vm_set_prop_builtin(&obj,&key,val);
        }
        let private_key=matches!(&key,PropKey::Name(n) if crate::vm::helpers::is_private_key(n));
        // An intrinsic RegExp.input setter inherited by a class must be
        // called with the actual subclass constructor as its `this`, where
        // it throws TypeError (SameValue(this,%RegExp%) is false). The VM
        // otherwise links builtin class superctors to Function.prototype
        // and misses this inherited setter. A real subclass OWN property
        // still shadows the inherited accessor.
        if let (Value::Object(o),PropKey::Name(n))=(&obj,&key){
            if matches!(n.as_str(),"input"|"$_")
                && crate::vm::helpers::shape_name_of(&self.heap,*o).as_deref()==Some("Class")
                && matches!(crate::vm::helpers::heap_get(&self.heap,*o)?.fields.get(2),
                    Some(Value::BuiltinMethod{method,..}) if method=="RegExp")
                && !self.vm_has_own_prop(obj.clone(),Value::String(n.clone().into()))? {
                return Ok(SetOutcome::Setter(
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),
                        method:format!("RegExpLegacy.set {n}")},obj.clone(),val));
            }
        }
        match &obj {
            Value::Object(o) => {
                let o = *o;
                // An own writable DATA property wins over inherited setters.
                // Check it before a prototype walk, but only for ordinary
                // non-Proxy, non-array objects. Exotic properties, private
                // brands, method/engine defines, mapped arguments, and
                // special prototype setters retain the generic algorithm.
                //
                // This guard is re-evaluated every write: freeze/seal/
                // defineProperty may alter per-object attributes WITHOUT
                // changing the shape; prototype replacement needs no epoch
                // because an own data descriptor always takes precedence.
                if !private_key {
                    if let PropKey::Name(n) = &key {
                        if !n.starts_with('«')
                            && n != "constructor"
                            && !n.starts_with("@@symbol:") {
                            let h=heap_get(&self.heap,o)?;
                            if h.flags & crate::runtime::object::PROXY_INSTANCE == 0 {
                                if let Some(shape)=self.heap.get_shape(h.shape_id) {
                                    // Environment records (compiler-built
                                    // `«outer»`-first lexical envs and the
                                    // global record, which is recognised by
                                    // identity with `global_env` — see
                                    // `Interpreter::env_record`) also carry
                                    // plain data fields, so they qualify for
                                    // this same guarded direct store. Every
                                    // other guard below is unchanged, so
                                    // anything that does not pass them still
                                    // takes the generic walk.
                                    let env_record = self.env_record(o, shape);
                                    if shape.flags == 0
                                        && (shape.name == "Object" || shape.name.starts_with("shape+"))
                                        && (env_record
                                            || !shape.field_names.first().is_some_and(|f|f.starts_with('«')))
                                        && self.heap.arguments_map(o).is_none()
                                        && self.heap.array_named_property(o,n).is_none() {
                                        if let Some(slot)=crate::vm::ops_objects::cached_own_field_slot(&self.heap,shape,n) {
                                            // Some engine-created shapes have a
                                            // prefixed accessor and a data field
                                            // with the same logical name.
                                            // Their setter takes precedence in
                                            // the current VM semantics.
                                            let accessor=shape.field_names.iter().any(|field|{
                                                slot_matches(field,SETTER_PREFIX,n) ||
                                                slot_matches(field,GETTER_PREFIX,n)
                                            });
                                            if !accessor && h.fields.get(slot).is_some()
                                                && !self.property_attrs.get(&crate::vm::fast_hash::attr_key(o.0, &n))
                                                    .is_some_and(|attrs|!attrs.0) {
                                                heap_get_mut(&mut self.heap,o)?.fields[slot]=val;
                                                crate::vm::ops_objects::property_ic_direct_store();
                                                return Ok(SetOutcome::Done(true));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Walk the chain for a «set» slot (own first, then protos).
                //
                // The shape is BORROWED, not cloned: `Shape::clone`
                // allocates the `name` String plus the `field_names` /
                // `field_types` Vecs, and this walk runs on EVERY property
                // write (a top-level loop writing a global pays it per
                // iteration). The accessor slot names are matched with
                // `slot_matches` (a `strip_prefix`) instead of `format!`, so
                // a hop allocates nothing at all.
                let mut cur = Some(o);
                let mut hops = 0usize;
                while let Some(c) = cur {
                    hops += 1;
                    if hops > 256 {
                        break;
                    }
                    let h=heap_get(&self.heap,c)?;
                    if DISPATCH && !private_key && h.flags&crate::runtime::object::PROXY_INSTANCE!=0{
                        *proxy=Some(c);
                        return Ok(SetOutcome::Done(false));
                    }
                    let shape_id=h.shape_id;
                    // ONE shape resolution for the whole hop. The namespace
                    // predicate, the typed-array name candidate and the
                    // setter/data scans below all read this same immutable
                    // descriptor; `is_module_namespace(c)` and a second
                    // `get_shape` used to re-resolve the header and the shape,
                    // so every hop paid three lookups for one answer. Both
                    // predicates are unchanged reads of the shape name.
                    let shape=self.heap.get_shape(shape_id);
                    if shape.is_some_and(|s|s.name=="ModuleNamespace"){
                        // [[Set]] on a module namespace does not trigger deferred evaluation.
                        if self.cur_strict(){return Err("TypeError: module namespace is read-only".into());}
                        return Ok(SetOutcome::Done(false));
                    }
                    let typed=shape.is_some_and(|s|typed_array_name_candidate(&s.name));
                    // `obj_flags(c) & FLAG_ARRAY` is exactly `shape.flags &
                    // FLAG_ARRAY` (the helper reads the SHAPE's flags, and
                    // answers 0 when the shape is missing) — so answer it from
                    // the borrow above instead of re-resolving the header and
                    // the shape a third time.
                    if shape.is_some_and(|s|s.flags&FLAG_ARRAY!=0) || typed {
                        if let Some(d)=self.heap.array_named_property(c,&crate::vm::helpers::prop_key_name(&key)){
                            if d.accessor(){
                                let f=d.set.clone().unwrap_or(Value::Undefined);
                                if matches!(f,Value::Undefined){
                                    if self.cur_strict(){return Err("TypeError: array property has no setter".into());}
                                    return Ok(SetOutcome::Done(false));
                                }
                                return Ok(SetOutcome::Setter(f,obj.clone(),val));
                            }
                            if d.writable==Some(false){
                                if self.cur_strict(){return Err("TypeError: read-only array property".into());}
                                return Ok(SetOutcome::Done(false));
                            }
                            break;
                        }

                        if typed{
                            if crate::runtime::property_key::canonical_numeric_index(&crate::vm::helpers::prop_key_name(&key)).is_some(){break;}
                            cur=proto_of(h);
                            continue;
                        }
                        if matches!(&key,PropKey::Name(n) if n=="length"){break;}
                        let index=match &key {
                            PropKey::Index(i) if (0..4_294_967_295).contains(i)=>Some(*i as usize),
                            PropKey::Name(n)=>crate::runtime::property_key::canonical_index(n),
                            _=>None,
                        };
                        if let Some(i)=index {
                            if crate::runtime::object::has_indexed_descriptors(h) {
                                if let Some(pair)=self.heap.indexed_accessor(c,i){
                                    if matches!(pair.set,Value::Undefined){
                                        if self.cur_strict(){return Err("TypeError: indexed property has no setter".into());}
                                        return Ok(SetOutcome::Done(false));
                                    }
                                    return Ok(SetOutcome::Setter(pair.set.clone(),obj.clone(),val));
                                }
                            }
                            if h.fields.get(i).is_some_and(|v|!matches!(v,Value::TdzSentinel)) {
                                if c!=o && self.property_attrs.get(&(c.0,i.to_string())).is_some_and(|a|!a.0){
                                    if self.cur_strict(){return Err("TypeError: inherited index is read-only".into());}
                                    return Ok(SetOutcome::Done(false));
                                }
                                break;
                            }
                        }
                    }
                    if let Some(shape) = shape {
                        // Ordinary numeric keys are canonical strings. Dense and
                        // typed element cases above keep their specialized paths.
                        let index_name;
                        let n = match &key {
                            PropKey::Name(n) => n,
                            PropKey::Index(i) => { index_name = i.to_string(); &index_name }
                        };
                        // ONE cached probe instead of two full field-list
                        // scans per hop. `cached_special_slots` answers the
                        // first `«set»<n>` slot and the `«get»<n>` presence in
                        // a single pass, memoised per (heap, shape, key) with
                        // the immutable shape as the guard — the same two
                        // answers the `position`/`any` scans below computed.
                        // On the hot inherited-write path (a constructor's
                        // `this.x = v` walking to Object.prototype, whose shape
                        // carries two `__proto__` accessor markers) this
                        // replaces ~26 prefix comparisons per add with one TLS
                        // probe.
                        let specials = cached_special_slots(&self.heap, shape, n);
                        if let Some(si) = specials.setter_slot {
                            let f = heap_get(&self.heap, c)?
                                .fields
                                .get(si)
                                .cloned()
                                .unwrap_or(Value::Undefined);
                            if matches!(&f,Value::BuiltinMethod{method,..} if method=="ThrowTypeError") {
                                // See the getter arm: the poison applies to
                                // strict functions, strict `arguments` and
                                // %Function.prototype%; a sloppy function's
                                // write is the legacy silent no-op.
                                if self.restricted_property_applies(&obj) {
                                    return Err("TypeError: restricted arguments callee".into());
                                }
                                return Ok(SetOutcome::Done(false));
                            }
                            let callable = matches!(f, Value::Closure { .. })
                                || matches!(&f, Value::Object(o2) if is_closure(&self.heap, *o2))
                                || matches!(&f,Value::BuiltinMethod{method,..} if crate::vm::ops_objects::builtin_fn_name_is_some(method));
                            if callable {
                                return Ok(SetOutcome::Setter(f, obj.clone(), val));
                            }
                        }
                        // Getter-only accessor on the chain: the write has no
                        // effect. In strict code that is a TypeError
                        // (ES §10.1.9 / OrdinarySet [[Set]] fails); in sloppy
                        // code it is a silent no-op.
                        if specials.getter.is_some()
                        {
                            if self.cur_strict() {
                                return Err(format!(
                                    "TypeError: Cannot set property '{n}' of #<Object> which has only a getter"
                                ));
                            }
                            return Ok(SetOutcome::Done(true));
                        }
                        // ES OrdinarySetWithOwnDescriptor stops at the FIRST
                        // own descriptor, data or accessor. An own DATA field
                        // on this level therefore decides the write: the
                        // receiver's own writable field must absorb it even
                        // when an accessor with the same name sits further up
                        // the chain (node: after
                        // `Object.defineProperty(Object.prototype,
                        // 'constructor', {set})`, `fun.prototype.constructor =
                        // x` still writes fun.prototype's own field). An
                        // ancestor's data field means the write creates an own
                        // property on the receiver — unless that field is
                        // non-writable, in which case the write fails.
                        if crate::vm::ops_objects::cached_own_field_slot(&self.heap,shape,n).is_some()
                            || specials.method.is_some()
                        {
                            if c != o
                                && matches!(
                                    self.property_attrs.get(&crate::vm::fast_hash::attr_key(c.0, &n)).copied(),
                                    Some((false, _, _))
                                )
                            {
                                if self.cur_strict() {
                                    return Err(format!(
                                        "TypeError: Cannot assign to read only property '{n}' of object"
                                    ));
                                }
                                return Ok(SetOutcome::Done(true));
                            }
                            break;
                        }
                    }
                    cur = proto_of(heap_get(&self.heap, c)?);
                }
                // TypedArray indexed write.
                if let PropKey::Index(i) = &key {
                    if let Some(sn) = shape_name_of(&self.heap, o) {
                        if is_typed_array_name(&sn) && *i >= 0 {
                            self.ta_set_elem(&sn, o, *i as usize, val)?;
                            return Ok(SetOutcome::Done(true));
                        }
                    }
                }
                // A BigInt PRIMITIVE is a heap `Object` in this VM (shape
                // `BigInt`, first field `«digits»`) but a primitive in ES
                // (§6.1.6.2), so its `[[Set]]` runs against the transient,
                // non-extensible `BigInt` wrapper (§10.1.9): the property is
                // never created, sloppy `PutValue` is the silent no-op and
                // strict `PutValue` throws node's
                // "Cannot create property 'x' on bigint '1'". The walker used
                // to hand the primitive to `set_prop_object`, which created a
                // REAL own field on the primitive VALUE — `var b = 1n;
                // b.x = 1; b.x` answered 1 (node: `undefined`) and
                // `Object.keys(Object(b))` revealed `["x"]` (node: `[]`).
                //
                // This is the end of the chain walk above, so the primitive's
                // own `«digits»` slot is never overwritten either
                // (`b["«digits»"] = "9"` is node's no-op). A BigInt WRAPPER
                // (`Object(1n)`, shape `BigIntObj`) is an ordinary object,
                // never matches `bigint_digits`, and keeps the unchanged
                // object path.
                //
                // Known realm gap, NOT widened here: this VM gives a BigInt
                // primitive no heap prototype link — its `toString`/`valueOf`/
                // `toLocaleString` are answered by NAME in the getter
                // (`ops_objects.rs:1626`) — so a setter installed on
                // `BigInt.prototype` cannot fire for a primitive receiver
                // (node does call it). The same gap already makes a GETTER
                // installed there invisible: `(1n).g` is `undefined` here and
                // `5` in node, while `Object(1n).g` is `5` in both. Firing a
                // setter the getter path cannot see would be a worse
                // half-model, so the write keeps ES's no-op for a primitive.
                if crate::vm::helpers::bigint_digits(&self.heap, &obj).is_some() {
                    if self.cur_strict() {
                        if let Some(e) = self.primitive_set_type_error(&obj, &key) {
                            return Err(e);
                        }
                    }
                    return Ok(SetOutcome::Done(true));
                }
                let ok = self.vm_set_prop_keyed(obj, &key, val)?;
                Ok(SetOutcome::Done(ok))
            }
            Value::Null | Value::Undefined => Err(format!(
                "TypeError: set_prop of {obj:?}: cannot set property of null/undefined"
            )),
            _ => {
                // ES §10.1.9 + §6.2.5.6 (`PutValue`): `[[Set]]` on a primitive
                // base cannot find the property on the transient wrapper and
                // cannot extend it, so a STRICT write throws `TypeError` while
                // a sloppy one is the silent no-op node performs. The walker
                // used to answer `Done(true)` for both, which swallowed the
                // strict throw (`"use strict"; var s="abc"; s.x=1` returned
                // normally). Every non-primitive receiver is claimed above —
                // heap objects, closures and every native function value (which
                // returns from the `vm_set_prop_builtin` funnel) — so only
                // primitives reach this arm.
                if self.cur_strict() {
                    if let Some(e) = self.primitive_set_type_error(&obj, &key) {
                        return Err(e);
                    }
                }
                Ok(SetOutcome::Done(true)) // sloppy primitive write
            }
        }
    }

    /// `Error.prototype.toString` for an error object whose shape name is
    /// `sn`: `name` (own field, else the prototype chain, else the shape
    /// name) + `": "` + `message` (own field, else the chain, else `""`).
    /// A `name` of `""` renders as just the message, matching node.
    pub(crate) fn error_to_string(&self, o: ObjectRef, sn: &str) -> Result<String, String> {
        // ToString(name/message) must reject Symbols, not stringify their
        // descriptive label as an error message.
        let render=|value:Value|->Result<String,String>{
            if matches!(value,Value::Symbol(_)){
                return Err("TypeError: cannot convert Symbol in Error.toString".into());
            }
            Ok(crate::vm::helpers::render(&value))
        };
        let name=match self.error_field(o,"name"){
            Some(v) if !matches!(v,Value::Undefined)=>render(v)?,
            _=>sn.to_string(),
        };
        let msg=match self.error_field(o,"message"){
            Some(v) if !matches!(v,Value::Undefined)=>render(v)?,
            _=>String::new(),
        };
        Ok(crate::runtime::error::format_error(name,msg))
    }

    /// Read `key` from `o`'s own fields, else walk its prototype chain.
    pub(crate) fn error_field(&self, o: ObjectRef, key: &str) -> Option<Value> {
        let mut cur = o;
        for _ in 0..32 {
            let h = crate::vm::helpers::heap_get(&self.heap, cur).ok()?;
            if let Some(shape) = self.heap.get_shape(h.shape_id) {
                if let Some(i) = shape.field_names.iter().position(|f| f == key) {
                    if let Some(v) = h.fields.get(i) {
                        return Some(v.clone());
                    }
                }
            }
            cur = crate::vm::helpers::proto_of(&h)?;
        }
        None
    }

    /// `to_prop_key` on an object: ToPrimitive with hint STRING. ES
    /// ToPrimitive tries the object's `@@toPrimitive` FIRST (called with the
    /// hint name "string"), and only falls back to OrdinaryToPrimitive —
    /// `toString` then `valueOf` — when it is absent (node:
    /// `o[{[Symbol.toPrimitive]: () => "d", toString}]` keys "d", NOT whatever
    /// toString returns). Returns `Ok(true)` when a method-call frame was
    /// pushed (the op's `dst` is written on its return — see `pop_return`'s
    /// ToPropKey arm, which continues the chain); `Ok(false)` when `dst` was
    /// written directly.
    pub fn vm_to_prop_key(
        &mut self,
        module: &BytecodeModule,
        dst: Reg,
        obj: Value,
    ) -> Result<bool, String> {
        // Error objects stringify as `"{name}: {message}"` (their own
        // `Error.prototype.toString`), so ToPrimitive never has to call it.
        if let Value::Object(o) = &obj {
            if let Some(sn) = crate::vm::helpers::shape_name_of(&self.heap, *o) {
                if crate::vm::helpers::is_error_ctor(&sn) {
                    let s = self.error_to_string(*o, &sn)?;
                    self.set_reg(dst, Value::String(s.into()))?;
                    return Ok(false);
                }
            }
        }
        // A BigInt is a heap object in this VM but a primitive in ES, so
        // ToPrimitive must never run on it: its ToPropertyKey is its decimal
        // text (node: `x[10n]` keys "10").
        if let Some(digits) = crate::vm::helpers::bigint_digits(&self.heap, &obj) {
            let s = digits.to_string();
            self.set_reg(dst, Value::String(s.into()))?;
            return Ok(false);
        }
        let stage = {
            let f = self.frames.last().ok_or("empty frame stack")?;
            f.tpk_stage.unwrap_or(0)
        };
        // stage 0 = @@toPrimitive (hint "string"), 1 = toString,
        // 2 = valueOf — the exact ES ToPrimitive order for hint "string".
        // `@@toPrimitive` is the only method that receives the hint name.
        let (key_v, argv): (Value, Vec<Value>) = if stage == 0 {
            (
                Value::Symbol(
                    crate::runtime::symbol::well_known_symbol("toPrimitive")
                        .ok_or("missing @@toPrimitive")?,
                ),
                vec![Value::String("string".to_string().into())],
            )
        } else if stage == 1 {
            (Value::String("toString".to_string().into()), Vec::new())
        } else {
            (Value::String("valueOf".to_string().into()), Vec::new())
        };
        let found = self.vm_get_prop_or_accessor(obj.clone(), key_v)?;
        match found {
            crate::vm::ops_classes::PropOutcome::Value(f) if tpk_is_callable(self, &f) => {
                {
                    let fr = self.frames.last_mut().ok_or("empty frame stack")?;
                    fr.tpk_obj = Some(obj.clone());
                    fr.tpk_stage = Some(stage);
                }
                // `call_function_value` executes BuiltinMethod values inline
                // (Array/Object `toString` are BuiltinMethods here) and pushes
                // a frame for closures.
                self.tpk_call_method(module, dst, obj, f, argv)
            }
            crate::vm::ops_classes::PropOutcome::Getter(f, recv) => {
                // ES GetMethod is `Get` + `IsCallable`, and `Get` fires an
                // accessor — so the getter's RETURN VALUE is the method
                // candidate, not the conversion result (node:
                // `x[{get toString(){return "g"}}]` throws, because "g" is not
                // callable, while `x[{get [Symbol.toPrimitive](){return fn}}]`
                // keys whatever `fn` returns). Park the candidate through
                // `pending_mcall`, exactly like `obj.m(...)` does.
                {
                    let fr = self.frames.last_mut().ok_or("empty frame stack")?;
                    fr.tpk_obj = Some(obj.clone());
                    fr.tpk_stage = Some(stage);
                    fr.pending_mcall = Some((dst, obj.clone(), argv));
                }
                match self.call_function_value(module, f, recv, Vec::new())? {
                    crate::vm::ops_async::BuiltinOutcome::Direct(v) => {
                        // A BuiltinMethod getter ran inline: settle the
                        // candidate here instead of through `pop_return`.
                        let (_, receiver, argv) = self
                            .frames
                            .last_mut()
                            .and_then(|c| c.pending_mcall.take())
                            .ok_or("to_prop_key: lost method candidate")?;
                        self.tpk_use_method(module, dst, receiver, v, argv)
                    }
                    crate::vm::ops_async::BuiltinOutcome::Pushed => Ok(true),
                    crate::vm::ops_async::BuiltinOutcome::Raise(v) => {
                        self.frames.last_mut().and_then(|c| c.pending_mcall.take());
                        self.unwind(module, v)?;
                        Ok(false)
                    }
                }
            }
            crate::vm::ops_classes::PropOutcome::Value(v) => {
                self.tpk_advance(module, dst, obj, stage, v)
            }
        }
    }

    /// A getter resolved a ToPropertyKey method and returned `method`. ES
    /// GetMethod only uses it when `IsCallable`; anything else follows the
    /// same absent / non-callable rules as a plain property value.
    pub(crate) fn tpk_use_method(
        &mut self,
        module: &BytecodeModule,
        dst: Reg,
        obj: Value,
        method: Value,
        argv: Vec<Value>,
    ) -> Result<bool, String> {
        if tpk_is_callable(self, &method) {
            self.tpk_call_method(module, dst, obj, method, argv)
        } else {
            let stage = {
                let f = self.frames.last().ok_or("empty frame stack")?;
                f.tpk_stage.unwrap_or(0)
            };
            self.tpk_advance(module, dst, obj, stage, method)
        }
    }

    /// Call one resolved ToPropertyKey method with `this` = `obj`, parking
    /// the chain state so `finish_to_prop_key` continues it on return.
    fn tpk_call_method(
        &mut self,
        module: &BytecodeModule,
        dst: Reg,
        obj: Value,
        f: Value,
        argv: Vec<Value>,
    ) -> Result<bool, String> {
        match self.call_function_value(module, f, obj, argv)? {
            crate::vm::ops_async::BuiltinOutcome::Direct(v) => {
                self.finish_to_prop_key(module, dst, v)
            }
            crate::vm::ops_async::BuiltinOutcome::Pushed => Ok(true),
            crate::vm::ops_async::BuiltinOutcome::Raise(v) => {
                self.unwind(module, v)?;
                Ok(false)
            }
        }
    }

    /// The method resolved for `stage` is absent or not callable: advance the
    /// ES ToPrimitive chain. `@@toPrimitive` is the one method whose absence
    /// is not an error but whose non-callable value IS (node: "… is not a
    /// function"); OrdinaryToPrimitive simply skips a non-callable
    /// `toString`/`valueOf` (node: `x[{toString: 1, valueOf: () => "v"}]` keys
    /// "v"). Once every stage is exhausted the spec answer is a TypeError, but
    /// the VM's property lookup does not reach every exotic receiver's
    /// methods (a Proxy's traps, an object whose prototype link is not
    /// modelled), so the ordinary "[object Object]" answer is substituted
    /// there rather than failing a key that used to work.
    fn tpk_advance(
        &mut self,
        module: &BytecodeModule,
        dst: Reg,
        obj: Value,
        stage: u8,
        method: Value,
    ) -> Result<bool, String> {
        let next_stage = if stage == 0 {
            let absent = matches!(method, Value::Undefined | Value::Null);
            if !absent {
                return Err("TypeError: @@toPrimitive is not callable".to_string());
            }
            1
        } else if stage == 1 {
            2
        } else {
            // ES §7.1.1.1 OrdinaryToPrimitive step 7: once both `toString`
            // and `valueOf` have been tried and neither produced a
            // primitive, the result is a TypeError — never a synthesized
            // "[object Object]". `Object.create(null)` reaches this stage
            // with no inherited methods at all, so
            // `({ [Object.create(null)]: 1 })` must throw.
            return Err("TypeError: Cannot convert object to primitive value".to_string());
        };
        {
            let fr = self.frames.last_mut().ok_or("empty frame stack")?;
            fr.tpk_stage = Some(next_stage);
        }
        self.vm_to_prop_key(module, dst, obj)
    }

    /// Default `Object.prototype.toString` for ToPrimitive when toString is
    /// absent: "[object Object]", or the Array join (","-separated rendered
    /// elements, holes/undefined/null → "").
    fn default_object_to_string(&self, v: &Value) -> Result<Value, String> {
        if let Value::Object(o) = v {
            if obj_flags(&self.heap, *o)? & FLAG_ARRAY != 0 {
                // `array_live_fields` skips a front-gap store's dead prefix.
                let h = heap_get(&self.heap, *o)?;
                let fields = crate::runtime::object::array_live_fields(h).to_vec();
                let parts: Vec<String> = fields
                    .iter()
                    .map(|f| match f {
                        Value::TdzSentinel | Value::Undefined | Value::Null => String::new(),
                        other => crate::vm::helpers::render(other),
                    })
                    .collect();
                return Ok(Value::String(parts.join(",").into()));
            }
        }
        Ok(Value::String("[object Object]".into()))
    }

    /// `enum_own_keys rd, ro` — own enumerable string keys as a fresh array
    /// (object-literal spread source; internal «…»/symbol/#private keys are
    /// skipped, matching for-in).
    pub fn vm_enum_own_keys(&mut self, obj: Value) -> Result<Value, String> {
        let mut keys: Vec<String> = Vec::new();
        if let Value::Object(o) = &obj {
            keys = self.own_enumerable_names(*o)?;
        }
        if let Value::Object(o) = &obj {
            let classy = obj_flags(&self.heap, *o).map(|f| f & crate::vm::helpers::FLAG_CLASS != 0).unwrap_or(false);
            crate::vm::ops_objects::order_class_names(classy, &mut keys);
        }
        Ok(self.make_array_value(keys.into_iter().map(|s| Value::String(s.into())).collect()))
    }

    /// `rest_args rd, skip` — fresh array of the call args from `skip` on.
    pub fn vm_array_from_values(&mut self, vals: Vec<Value>) -> Result<Value, String> {
        Ok(self.make_array_value(vals))
    }

    /// Value-level spread (used by FunctionProto.apply).
    pub fn vm_spread_args_value(&mut self, v: Value) -> Result<Vec<Value>, String> {
        self.spread_args(v)
    }

    // ------------------------------------------------------------------
    // Typed arrays (minimal but real: construction, length/byteLength,
    // indexed get/set with per-type clamping, live iteration, instanceof
    // via shape name, Object.prototype.toString tag).
    // ------------------------------------------------------------------

    /// `new XArray(...)` — construct by length (number) or from an array.
    // A TypedArray owns a traced buffer reference plus fixed or tracking view metadata.
    // The bytes are canonical: no parallel inline element vector.
    pub(crate) fn ta_view(&self,o:ObjectRef)->Option<(ObjectRef,usize,Option<usize>)>{
        let h=heap_get(&self.heap,o).ok()?;
        let [Value::Object(b),Value::Number(off),len]=h.fields.as_slice()else{return None;};
        let len=match len{Value::Number(n)=>Some(*n as usize),Value::Undefined=>None,_=>return None};
        Some((*b,*off as usize,len))
    }
    pub(crate) fn ta_length(&self,o:ObjectRef)->usize{
        let Some((b,off,len))=self.ta_view(o)else{return 0;};
        // Borrowed name: `shape_name_of` clones the shape `String`, and this
        // runs on every typed-array element read (through `ta_prop` and
        // `ta_get_elem`), so the clone was allocations per read.
        let Some(ty)=crate::vm::helpers::shape_name_ref(&self.heap,o)
            .and_then(crate::runtime::buffer::ElemType::from_ctor)else{return 0;};
        self.buffers.view_length(b.0,off,len.unwrap_or(0),ty.bpe(),len.is_none()).unwrap_or(0)
    }
    fn ta_make_view(&mut self,name:&str,buffer:ObjectRef,off:usize,len:Option<usize>)->Result<Value,String>{
        let shape=self.heap.create_shape(name.into(),vec!["«buffer»".into(),"«off»".into(),"«len»".into()],
            vec![],0,crate::vm::helpers::object_elem_kind());
        let proto=self.builtin_proto_for(name);
        let o=self.heap.allocate(shape,3);
        let h=heap_get_mut(&mut self.heap,o)?;
        h.fields=vec![Value::Object(buffer),Value::Number(off as f64),len.map_or(Value::Undefined,|n|Value::Number(n as f64))];
        set_proto_link(h,Some(proto));
        Ok(Value::Object(o))
    }
    pub fn vm_typed_array_ctor(&mut self,name:&str,args:&[Value])->Result<Value,String>{
        use crate::runtime::buffer::ElemType;
        let ty=ElemType::from_ctor(name).ok_or("TypeError: invalid TypedArray kind")?;
        const MAX_ELEMENTS:usize=4_194_304;
        if let Some(Value::Object(b))=args.first(){
            if self.buffers.get(b.0).is_some(){
                let off=self.vm_buffer_index(args.get(1))?;
                if off%ty.bpe()!=0{return Err("RangeError: unaligned TypedArray byte offset".into());}
                let requested=if matches!(args.get(2),None|Some(Value::Undefined)){None}else{Some(self.vm_buffer_index(args.get(2))?)};
                if self.buffers.is_detached(b.0){return Err("TypeError: detached ArrayBuffer".into());}
                let remaining=self.buffers.byte_len(b.0).checked_sub(off).ok_or("RangeError: invalid TypedArray offset")?;
                let len=if requested.is_none(){
                    if self.buffers.get(b.0).is_some_and(|b|b.max_byte_length.is_some()){None}
                    else{
                        if remaining%ty.bpe()!=0{return Err("RangeError: unaligned TypedArray byte length".into());}
                        Some(remaining/ty.bpe())
                    }
                }else{requested};
                if len.is_some_and(|n|n.checked_mul(ty.bpe()).is_none_or(|bytes|bytes>remaining)){return Err("RangeError: TypedArray view exceeds buffer".into());}
                return self.ta_make_view(name,*b,off,len);
            }
        }
        let source=args.first().cloned().unwrap_or(Value::Undefined);
        let mut copy=None;
        // A plain Array (or an array-like whose elements are all plain data
        // slots) is a legal TypedArray source: ES §23.2.4.1 reads it through
        // the iterator protocol, but a dense array with no indexed accessors
        // and no Proxy on the chain has exactly the same observable result
        // read element-by-element, and the synchronous ctor cannot park a
        // guest `next`/getter call. Anything that WOULD need one (a Proxy, an
        // indexed accessor, a non-array object) still takes the resumable
        // `start_typed_array_ctor` path or refuses — never a wrong answer.
        let mut plain:Option<Vec<Value>>=None;
        let len=if let Value::Object(o)=source{
            if crate::vm::helpers::bigint_digits(&self.heap,&source).is_some(){return Err("TypeError: Cannot convert BigInt to index".into());}
            if let Some(src_ty)=shape_name_of(&self.heap,o).and_then(|s|ElemType::from_ctor(&s)){
                if src_ty.is_bigint()!=ty.is_bigint(){return Err("TypeError: incompatible TypedArray content types".into());}
                let (b,off,len)=self.ta_view(o).ok_or("TypeError: invalid source TypedArray")?;
                let len=self.buffers.view_length(b.0,off,len.unwrap_or(0),src_ty.bpe(),len.is_none()).ok_or("TypeError: invalid source TypedArray")?;
                copy=Some((o,src_ty,b,off));
                len
            }else if let Some(elems)=self.plain_array_elements(o)?{
                plain=Some(elems.clone());
                elems.len()
            }else{return Err("TypeError: TypedArray object source requires iterator/array-like continuation".into());}
        }else{self.vm_buffer_index(Some(&source))?};
        if len>MAX_ELEMENTS{return Err("RangeError: TypedArray allocation limit".into());}
        let Value::Object(b)=self.vm_alloc_buffer("ArrayBuffer",len*ty.bpe())?else{unreachable!()};
        let result=self.ta_make_view(name,b,0,Some(len))?;
        let Value::Object(o)=result else{unreachable!()};
        if let Some((src,src_ty,src_buffer,src_off))=copy{
            if src_ty==ty{
                let bytes=self.buffers.read_range(src_buffer.0,src_off,len*ty.bpe()).ok_or("TypeError: invalid TypedArray source buffer")?;
                if !self.buffers.write_range(b.0,0,&bytes){return Err("TypeError: TypedArray copy rejected".into());}
            }else{
                for i in 0..len{
                    let value=self.ta_get_elem(src,i)?;
                    self.ta_set_elem(name,o,i,value)?;
                }
            }
        }
        if let Some(elems)=plain{
            // ES §23.2.4.1: each element is read, then ToNumber'd (or
            // ToBigInt for a BigInt backend) by the per-type write clamp. A
            // hole reads as undefined and writes as +0, exactly like the
            // iterator path's `undefined` element.
            for (i,value) in elems.into_iter().enumerate(){
                // A hole (the TDZ sentinel in an array's backing store) and
                // an explicit `undefined` both read as `undefined`, whose
                // ToNumber is NaN and whose per-type clamp is +0 — the same
                // result the iterator path produces.
                let v=match value{
                    Value::Undefined|Value::TdzSentinel=>Value::Int(0),
                    other=>other,
                };
                self.ta_set_elem(name,o,i,v)?;
            }
        }
        Ok(Value::Object(o))
    }

    /// The elements of a dense plain Array, or `None` when the object is not
    /// one (a Proxy, an indexed accessor, a non-array object) and the caller
    /// must take the resumable path instead. Reading a hole yields
    /// `undefined`, matching the iterator protocol's element read.
    pub(crate) fn plain_array_elements(&self,o:ObjectRef)->Result<Option<Vec<Value>>,String>{
        let h=heap_get(&self.heap,o)?;
        if h.flags & crate::runtime::object::PROXY_INSTANCE!=0{return Ok(None);}
        let flags=obj_flags(&self.heap,o)?;
        if flags & crate::vm::helpers::FLAG_ARRAY==0{return Ok(None);}
        // A front-gap store answers the logical elements directly: the dead
        // prefix is not part of the array (its slots are holes), so both the
        // accessor probe and the copy start at `head`.
        let head=crate::runtime::object::array_head(h);
        // Any indexed accessor makes the read observable.
        for i in 0..h.fields.len()-head{
            if self.heap.indexed_accessor(o,i).is_some(){return Ok(None);}
        }
        Ok(Some(h.fields[head..].to_vec()))
    }
    pub(crate) fn ta_get_elem(&mut self,o:ObjectRef,i:usize)->Result<Value,String>{
        use crate::runtime::buffer::{ElemType,number_element_from_bits};
        // One view/kind/length derivation per element read. `ta_length` redoes
        // exactly these three lookups (a `heap_get`, a shape name and a
        // `from_ctor` string match) and `ta_get_elem` then repeated two of
        // them, so a typed-array element read paid for five lookups and one
        // `buffers.map` probe before touching the bytes.
        //
        // The early returns mirror `ta_length` returning 0 for an unusable
        // view: out-of-range reads stay `undefined` rather than throwing, so
        // only a well-formed view with a valid index reaches the buffer.
        let Some((b,off,len))=self.ta_view(o) else{return Ok(Value::Undefined);};
        let Some(ty)=crate::vm::helpers::shape_name_ref(&self.heap,o)
            .and_then(ElemType::from_ctor) else{return Ok(Value::Undefined);};
        let n=self.buffers.view_length(b.0,off,len.unwrap_or(0),ty.bpe(),len.is_none()).unwrap_or(0);
        if i>=n{return Ok(Value::Undefined);}
        let bits=self.buffers.read_raw_le(b.0,off+i*ty.bpe(),ty.bpe()).ok_or("TypeError: invalid TypedArray buffer")?;
        if ty.is_bigint(){return Ok(self.vm_make_bigint(if ty==ElemType::I64{(bits as i64).to_string()}else{bits.to_string()}));}
        let x=number_element_from_bits(ty,bits).ok_or("invalid numeric element")?;
        Ok(if matches!(ty,ElemType::F16|ElemType::F32|ElemType::F64){Value::Float(x)}else{crate::vm::helpers::int_or_float(x as i64)})
    }

    /// Per-type element clamping on write (ToNumber then wrap/clamp).
    pub fn ta_clamp(&mut self, name: &str, v: Value) -> Result<Value, String> {
        use crate::runtime::buffer::{ElemType,number_element_bits,number_element_from_bits};
        let ty=ElemType::from_ctor(name).ok_or("TypeError: invalid TypedArray element kind")?;
        if ty.is_bigint(){
            use num_bigint::BigInt;
            let n=if let Some(digits)=crate::vm::helpers::bigint_digits(&self.heap,&v){
                BigInt::parse_bytes(digits.as_bytes(),10).ok_or("SyntaxError: invalid BigInt digits")?
            }else{match &v{
                Value::Bool(b)=>BigInt::from(u8::from(*b)),
                Value::String(s)=>crate::runtime::bigint::string_to_bigint(s).ok_or("SyntaxError: invalid BigInt string")?,
                Value::Utf16String(u)=>crate::runtime::bigint::string_to_bigint(&String::from_utf16_lossy(u)).ok_or("SyntaxError: invalid BigInt string")?,
                _=>return Err("TypeError: Cannot convert value to BigInt".into()),
            }};
            let wrapped=crate::runtime::bigint::wrap_width(n,64,ty==ElemType::I64)?;
            return Ok(self.vm_make_bigint(wrapped.to_string()));
        }
        if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){return Err("TypeError: Cannot convert BigInt to Number".into());}
        let n=crate::vm::helpers::as_f64(&v)?;
        let bits=number_element_bits(ty,n).ok_or("TypeError: invalid numeric element kind")?;
        let x=number_element_from_bits(ty,bits).ok_or("TypeError: invalid numeric element kind")?;
        if matches!(ty,ElemType::F16|ElemType::F32|ElemType::F64){Ok(Value::Float(x))}
        else{Ok(crate::vm::helpers::int_or_float(x as i64))}
    }

    /// TypedArray property read: length / byteLength / BYTES_PER_ELEMENT /
    /// index / constructor. Returns None to fall through to the normal walk.
    pub(crate) fn ta_prop(
        &mut self,
        sn: &str,
        o: ObjectRef,
        key: &PropKey,
        _flags: u16,
        nfields: usize,
    ) -> Result<Option<Value>, String> {
        use crate::runtime::property_key::{canonical_numeric_index,valid_integer_index};
        let nfields=self.ta_length(o);
        let numeric=match key{PropKey::Index(i)=>Some(*i as f64),PropKey::Name(n)=>canonical_numeric_index(n)};
        if let Some(n)=numeric{
            let v=match valid_integer_index(n,nfields){
                Some(i)=>self.ta_get_elem(o,i)?,
                None=>Value::Undefined,
            };
            return Ok(Some(v));
        }
        match key {
            PropKey::Name(n) if n=="buffer"=>Ok(self.ta_view(o).map(|(b,_,_)|Value::Object(b))),
            PropKey::Name(n) if n=="byteOffset"=>Ok(self.ta_view(o).map(|(b,off,len)|Value::Number(if self.buffers.view_length(b.0,off,len.unwrap_or(0),typed_array_bpe(sn),len.is_none()).is_some(){off as f64}else{0.0}))),
            PropKey::Name(n) if n == "length" => Ok(Some(Value::Int(nfields as i32))),
            PropKey::Name(n) if n == "byteLength" => {
                Ok(Some(Value::Int((nfields * typed_array_bpe(sn)) as i32)))
            }
            _ => Ok(None),
        }
    }

    /// TypedArray indexed write with clamping.
    pub fn ta_set_elem(&mut self, sn: &str, o: ObjectRef, i: usize, v: Value) -> Result<(), String> {
        use crate::runtime::buffer::ElemType;
        // One view/kind/length derivation per element write, mirroring
        // `ta_get_elem`: the old body parsed the kind from `sn`, then
        // `ta_primitive_bits` re-derived it from the shape name, then
        // `ta_length` repeated `ta_view` + the shape name + `from_ctor`, and
        // `ta_view` ran a second time for the store itself.
        let ty=ElemType::from_ctor(sn).ok_or("TypeError: invalid TypedArray kind")?;
        // Convert before validating the index, as IntegerIndexedElementSet.
        let bits=self.ta_primitive_bits_ty(ty,v)?;
        // An unusable view is `ta_length == 0`: the write is skipped, not thrown.
        let Some((b,off,len))=self.ta_view(o) else{return Ok(());};
        let n=self.buffers.view_length(b.0,off,len.unwrap_or(0),ty.bpe(),len.is_none()).unwrap_or(0);
        if i<n{
            if !self.buffers.write_raw_le(b.0,off+i*ty.bpe(),ty.bpe(),bits){return Err("TypeError: TypedArray write rejected".into());}
        }
        Ok(())
    }

    /// Live typed-array iterator. Like the reference iterator, validate
    /// the current view before each step and latch exhaustion permanently.
    pub fn make_ta_iterator(&mut self,target:Value,kind:&str)->Result<Value,String>{
        let Value::Object(t)=target else{return Err("TypeError: incompatible TypedArray receiver".into());};
        self.ta_valid_view_length(t)?;
        let shape=self.heap.create_shape("TAIterator".into(),
            vec!["«target»".into(),"«pos»".into(),"«kind»".into(),"«done»".into()],
            vec![crate::vm::helpers::dynamic_field_type();4],0,crate::vm::helpers::object_elem_kind());
        let obj=self.heap.try_allocate(shape,4)?;
        let proto=self.builtin_proto_for("TAIterator");
        let h=heap_get_mut(&mut self.heap,obj)?;
        h.fields=vec![Value::Object(t),Value::Number(0.0),Value::String(kind.into()),Value::Bool(false)];
        set_proto_link(h,Some(proto));
        Ok(Value::Object(obj))
    }

    pub(crate) fn ta_validate_mutable(&self,o:ObjectRef)->Result<(),String>{
        let (b,_,_)=self.ta_view(o).ok_or("TypeError: invalid TypedArray view")?;
        if self.buffers.get(b.0).is_some_and(|b|b.immutable){return Err("TypeError: immutable TypedArray".into());}
        Ok(())
    }

    pub(crate) fn ta_primitive_bits(&mut self,o:ObjectRef,v:Value)->Result<u64,String>{
        use crate::runtime::buffer::ElemType;
        // Borrowed name, same rule as the read path: `shape_name_of` cloned
        // the shape `String` on every typed-array element write.
        let ty=crate::vm::helpers::shape_name_ref(&self.heap,o)
            .and_then(ElemType::from_ctor).ok_or("TypeError: invalid TypedArray kind")?;
        self.ta_primitive_bits_ty(ty,v)
    }

    /// The element bits for a kind already derived from the receiver, so the
    /// element-write path does not look the shape name up a second time.
    pub(crate) fn ta_primitive_bits_ty(&mut self,ty:crate::runtime::buffer::ElemType,v:Value)->Result<u64,String>{
        use crate::runtime::buffer::number_element_bits;
        if ty.is_bigint(){
            let v=self.ta_clamp("BigUint64Array",v)?;
            return crate::vm::helpers::bigint_digits(&self.heap,&v).and_then(|d|d.parse::<u64>().ok()).ok_or_else(||"invalid wrapped BigInt".into());
        }
        if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){return Err("TypeError: Cannot convert BigInt to Number".into());}
        let n=crate::runtime::coercion::primitive_to_number(&v).ok_or("TypeError: element requires observable coercion")??;
        number_element_bits(ty,n).ok_or_else(||"invalid numeric element".into())
    }

    /// Fast path for SetTypedArrayFromTypedArray. Source bytes or values
    /// are captured before any overlapping destination writes.
    /// Change-by-copy ignores constructor/@@species. Integer and BigInt
    /// reversal can use the canonical byte fast path; floating elements
    /// follow the reference Get/Set semantics.
    /// Read live elements after separator conversion; lost indices contribute
    /// empty strings. Preserve lone UTF-16 surrogates in the separator.
    pub(crate) fn vm_uint8_encoding_finish(&mut self,receiver:Value,op:crate::runtime::uint8_encoding::EncodingOp,input:&Value,opts:crate::runtime::uint8_encoding::EncodingOptions)->Result<Value,String>{
        use crate::runtime::uint8_encoding as encoding;
        let input=op.input(Some(input))?;
        if !op.is_static(){
            let Value::Object(o)=receiver else{return Err("TypeError: incompatible Uint8Array receiver".into());};
            let cap=self.ta_valid_view_length(o)?;
            let (b,off,_)=self.ta_view(o).ok_or("TypeError: invalid Uint8Array")?;
            if op.encode(){
                let bytes=self.buffers.read_range(b.0,off,cap).ok_or("TypeError: invalid Uint8Array")?;
                return Ok(Value::String(encoding::encode(op,&bytes,opts).into()));
            }
            let(read,written)=encoding::decode_into(&mut self.buffers,b.0,off,cap,op,&input,opts)?;
            let result=self.vm_new_object()?;
            self.vm_set_prop(result.clone(),Value::String("read".into()),Value::Number(read as f64))?;
            self.vm_set_prop(result.clone(),Value::String("written".into()),Value::Number(written as f64))?;
            return Ok(result);
        }
        let bytes=encoding::decode_static(op,&input,1<<22,opts)?;
        let out=self.vm_typed_array_ctor("Uint8Array",&[Value::Number(bytes.len() as f64)])?;
        let Value::Object(o)=out else{return Err("invalid Uint8Array allocation".into());};
        let(b,off,_)=self.ta_view(o).ok_or("TypeError: invalid Uint8Array")?;
        if !self.buffers.write_range(b.0,off,&bytes){return Err("TypeError: invalid Uint8Array".into());}
        Ok(out)
    }

    pub(crate) fn ta_join_units(&mut self,o:ObjectRef,len:usize,sep:&[u16])->Result<Value,String>{
        let mut out=Vec::new();
        let minimum=len.saturating_sub(1).checked_mul(sep.len()).ok_or("RangeError: invalid string length")?;
        if minimum>(1<<27){return Err("RangeError: invalid string length".into());}
        out.try_reserve(minimum).map_err(|_|"RangeError: string allocation failed")?;
        for i in 0..len{
            if i!=0{
                if out.len().checked_add(sep.len()).is_none_or(|n|n>(1<<27)){return Err("RangeError: invalid string length".into());}
                out.try_reserve(sep.len()).map_err(|_|"RangeError: string allocation failed")?;
                out.extend_from_slice(sep);
            }
            let v=self.ta_get_elem(o,i)?;
            if !matches!(v,Value::Undefined|Value::Null){
                let text=self.render_val(&v);
                let count=text.encode_utf16().count();
                if out.len().checked_add(count).is_none_or(|n|n>(1<<27)){return Err("RangeError: invalid string length".into());}
                out.try_reserve(count).map_err(|_|"RangeError: string allocation failed")?;
                out.extend(text.encode_utf16());
            }
        }
        Ok(Value::from_utf16_units(out))
    }

    pub(crate) fn ta_finish_custom_sort(&mut self,src:ObjectRef,method:&str,len:usize,snapshot:&[u8],order:&[usize])->Result<Value,String>{
        let name=shape_name_of(&self.heap,src).ok_or("TypeError: invalid TypedArray")?;
        let ty=crate::runtime::buffer::ElemType::from_ctor(&name).ok_or("TypeError: invalid TypedArray kind")?;
        let dst=if method=="toSorted"{
            let Value::Object(dst)=self.vm_typed_array_ctor(&name,&[Value::Number(len as f64)])?else{return Err("invalid TypedArray allocation".into());};dst
        }else{src};
        let count=self.ta_length(dst).min(len);
        if count==0{return Ok(Value::Object(dst));}
        let (db,off,_)=self.ta_view(dst).ok_or("TypeError: invalid destination view")?;
        let sorted=crate::runtime::buffer::permute_typed_bytes(snapshot,ty.bpe(),order,count)?;
        if !self.buffers.write_range(db.0,off,&sorted){return Err("TypeError: invalid TypedArray sort result".into());}
        Ok(Value::Object(dst))
    }

    pub(crate) fn ta_default_sort(&mut self,receiver:Value,method:&str,args:&[Value])->Result<Value,String>{
        use crate::runtime::buffer::{ElemType,typed_default_sort};
        let Value::Object(src)=receiver else{return Err("TypeError: incompatible TypedArray receiver".into());};
        let len=self.ta_valid_view_length(src)?;
        if method=="sort"{self.ta_validate_mutable(src)?;}
        if !matches!(args.first(),None|Some(Value::Undefined)){
            if !self.reflect_callable(&args[0]){return Err("TypeError: comparefn is not callable".into());}
            return Err("TypeError: TypedArray comparator requires continuation".into());
        }
        let name=shape_name_of(&self.heap,src).ok_or("TypeError: invalid TypedArray")?;
        let ty=ElemType::from_ctor(&name).ok_or("TypeError: invalid TypedArray kind")?;
        let (sb,so,_)=self.ta_view(src).ok_or("TypeError: invalid source view")?;
        let snapshot=self.buffers.read_range(sb.0,so,len*ty.bpe()).ok_or("TypeError: invalid sort snapshot")?;
        let sorted=typed_default_sort(&snapshot,ty)?;
        let dst=if method=="toSorted"{
            let Value::Object(dst)=self.vm_typed_array_ctor(&name,&[Value::Number(len as f64)])?else{return Err("invalid TypedArray allocation".into());};dst
        }else{src};
        let (db,doff,_)=self.ta_view(dst).ok_or("TypeError: invalid destination view")?;
        if !self.buffers.write_range(db.0,doff,&sorted){return Err("TypeError: invalid TypedArray sort result".into());}
        Ok(Value::Object(dst))
    }

    pub(crate) fn ta_to_reversed(&mut self,src:ObjectRef,len:usize)->Result<Value,String>{
        use crate::runtime::buffer::ElemType;
        let name=shape_name_of(&self.heap,src).ok_or("TypeError: invalid TypedArray")?;
        let ty=ElemType::from_ctor(&name).ok_or("TypeError: invalid TypedArray kind")?;
        let out=self.vm_typed_array_ctor(&name,&[Value::Number(len as f64)])?;
        let Value::Object(dst)=out else{return Err("invalid TypedArray allocation".into());};
        if matches!(ty,ElemType::F16|ElemType::F32|ElemType::F64){
            for i in 0..len{let v=self.ta_get_elem(src,len-1-i)?;self.ta_set_elem(&name,dst,i,v)?;}
        }else{
            let (sb,so,_)=self.ta_view(src).ok_or("TypeError: invalid source view")?;
            let (db,doff,_)=self.ta_view(dst).ok_or("TypeError: invalid destination view")?;
            if !self.buffers.copy_elements(sb.0,so,db.0,doff,len,ty.bpe())||!self.buffers.reverse_elements(db.0,doff,len,ty.bpe()){
                return Err("TypeError: invalid TypedArray copy".into());
            }
        }
        Ok(Value::Object(dst))
    }

    pub(crate) fn ta_with(&mut self,src:ObjectRef,len:usize,n:f64,bits:u64)->Result<Value,String>{
        use crate::runtime::buffer::ElemType;
        let n=if n.is_nan(){0.0}else{n.trunc()};
        let relative=if n<0.0{len as f64+n}else{n};
        let live=self.ta_length(src);
        if !relative.is_finite()||relative<0.0||relative>=live as f64{return Err("RangeError: invalid TypedArray index".into());}
        let index=relative as usize;
        let name=shape_name_of(&self.heap,src).ok_or("TypeError: invalid TypedArray")?;
        let ty=ElemType::from_ctor(&name).ok_or("TypeError: invalid TypedArray kind")?;
        let out=self.vm_typed_array_ctor(&name,&[Value::Number(len as f64)])?;
        let Value::Object(dst)=out else{return Err("invalid TypedArray allocation".into());};
        let (sb,so,_)=self.ta_view(src).ok_or("TypeError: invalid source view")?;
        let (db,doff,_)=self.ta_view(dst).ok_or("TypeError: invalid destination view")?;
        let count=live.min(len);
        if !self.buffers.copy_elements(sb.0,so,db.0,doff,count,ty.bpe()){return Err("TypeError: invalid TypedArray copy".into());}
        for i in count..len{if i!=index{self.ta_set_elem(&name,dst,i,Value::Undefined)?;}}
        if index<len&&!self.buffers.write_raw_le(db.0,doff+index*ty.bpe(),ty.bpe(),bits){return Err("TypeError: invalid TypedArray replacement".into());}
        Ok(Value::Object(dst))
    }

    pub(crate) fn ta_search(&mut self,o:ObjectRef,method:&str,len:usize,seek:&Value,n:f64)->Result<Value,String>{
        use crate::vm::helpers::{bigint_digits,strict_eq};
        let includes=method=="includes";
        let backwards=method=="lastIndexOf";
        let miss=if includes{Value::Bool(false)}else{Value::Int(-1)};
        let Some(start)=crate::runtime::number::relative_search_start(n,len,backwards)else{return Ok(miss);};
        // For indexOf and lastIndexOf, absent integer-indexed elements
        // are skipped; includes instead compares their Undefined value.
        let live=self.ta_length(o);
        let count=if backwards{start+1}else{len-start};
        for k in 0..count{
            let i=if backwards{start-k}else{start+k};
            if !includes&&i>=live{continue;}
            let v=self.ta_get_elem(o,i)?;
            let equal=match (bigint_digits(&self.heap,&v),bigint_digits(&self.heap,seek)){
                (Some(a),Some(b))=>a==b,
                (Some(_),None)|(None,Some(_))=>false,
                _=>strict_eq(&v,seek)||includes&&matches!((&v,seek),(Value::Float(a)|Value::Number(a),Value::Float(b)|Value::Number(b)) if a.is_nan()&&b.is_nan()),
            };
            if equal{return Ok(if includes{Value::Bool(true)}else{crate::vm::helpers::int_or_float(i as i64)});}
        }
        Ok(miss)
    }

    pub(crate) fn ta_slice_copy(&mut self,src:ObjectRef,dst:ObjectRef,start:usize,count:usize)->Result<(),String>{
        use crate::runtime::buffer::ElemType;
        if count==0{return Ok(());}
        let count=count.min(self.ta_valid_view_length(src)?.saturating_sub(start));
        if count==0{return Ok(());}
        let dst_name=shape_name_of(&self.heap,dst).ok_or("TypeError: invalid TypedArray")?;
        let dst_ty=ElemType::from_ctor(&dst_name).ok_or("TypeError: invalid TypedArray")?;
        let src_ty=shape_name_of(&self.heap,src).and_then(|n|ElemType::from_ctor(&n)).ok_or("TypeError: invalid TypedArray")?;
        if src_ty==dst_ty{
            let (sb,so,_)=self.ta_view(src).ok_or("TypeError: invalid source view")?;
            let (db,doff,_)=self.ta_view(dst).ok_or("TypeError: invalid destination view")?;
            if !self.buffers.copy_elements(sb.0,so+start*src_ty.bpe(),db.0,doff,count,src_ty.bpe()){return Err("TypeError: invalid slice copy".into());}
        }else{
            for i in 0..count{let v=self.ta_get_elem(src,start+i)?;self.ta_set_elem(&dst_name,dst,i,v)?;}
        }
        Ok(())
    }

    pub(crate) fn ta_set_from_typed(&mut self,dst:ObjectRef,src:ObjectRef,offset:usize)->Result<(),String>{
        use crate::runtime::buffer::ElemType;
        let dst_len=self.ta_valid_view_length(dst)?;
        self.ta_validate_mutable(dst)?;
        let src_len=self.ta_valid_view_length(src)?;
        let dst_name=shape_name_of(&self.heap,dst).ok_or("TypeError: invalid TypedArray")?;
        let dst_ty=ElemType::from_ctor(&dst_name).ok_or("TypeError: invalid TypedArray")?;
        let src_ty=shape_name_of(&self.heap,src).and_then(|s|ElemType::from_ctor(&s)).ok_or("TypeError: invalid TypedArray")?;
        if offset.checked_add(src_len).is_none_or(|n|n>dst_len){return Err("RangeError: source too large".into());}
        if src_ty.is_bigint()!=dst_ty.is_bigint(){return Err("TypeError: incompatible TypedArray content types".into());}
        if src_ty==dst_ty{
            let (sb,so,_)=self.ta_view(src).ok_or("TypeError: invalid source view")?;
            let (db,doff,_)=self.ta_view(dst).ok_or("TypeError: invalid destination view")?;
            if !self.buffers.copy_elements(sb.0,so,db.0,doff+offset*dst_ty.bpe(),src_len,dst_ty.bpe()){
                return Err("TypeError: invalid buffer copy".into());
            }
        }else{
            let mut values=Vec::new();
            values.try_reserve_exact(src_len).map_err(|_|"RangeError: TypedArray copy allocation failed")?;
            for i in 0..src_len{values.push(self.ta_get_elem(src,i)?);}
            for (i,v) in values.into_iter().enumerate(){self.ta_set_elem(&dst_name,dst,offset+i,v)?;}
        }
        Ok(())
    }

    pub(crate) fn ta_finish_mutation(&mut self,o:ObjectRef,method:&str,len:usize,indices:&[usize],bits:u64)->Result<Value,String>{
        let (b,off,_)=self.ta_view(o).ok_or("TypeError: invalid TypedArray view")?;
        let bpe=shape_name_of(&self.heap,o).and_then(|s|crate::runtime::buffer::ElemType::from_ctor(&s)).ok_or("TypeError: invalid TypedArray kind")?.bpe();
        match method{
            "reverse"=>{
                self.ta_validate_mutable(o)?;
                if !self.buffers.reverse_elements(b.0,off,len,bpe){return Err("TypeError: invalid TypedArray buffer range".into());}
            }
            "fill"=>{
                let live=self.ta_valid_view_length(o)?;
                self.ta_validate_mutable(o)?;
                let from=indices[0];let to=indices[1].min(live);
                if to>from&&!self.buffers.fill_elements(b.0,off+from*bpe,to-from,bpe,bits){return Err("TypeError: invalid TypedArray buffer range".into());}
            }
            "copyWithin"=>{
                let target=indices[0];let start=indices[1];let end=indices[2];
                let count=end.saturating_sub(start).min(len-target);
                if count>0{
                    let live=self.ta_valid_view_length(o)?;
                    self.ta_validate_mutable(o)?;
                    let count=count.min(live.saturating_sub(start)).min(live.saturating_sub(target));
                    if count>0&&!self.buffers.move_range(b.0,off+start*bpe,off+target*bpe,count*bpe){return Err("TypeError: invalid TypedArray buffer range".into());}
                }
            }
            _=>return Err("unknown TypedArray mutation".into()),
        }
        Ok(Value::Object(o))
    }

    pub(crate) fn ta_valid_view_length(&self,o:ObjectRef)->Result<usize,String>{
        let ty=shape_name_of(&self.heap,o).and_then(|s|crate::runtime::buffer::ElemType::from_ctor(&s)).ok_or("TypeError: incompatible TypedArray receiver")?;
        let (b,off,len)=self.ta_view(o).ok_or("TypeError: invalid TypedArray view")?;
        self.buffers.view_length(b.0,off,len.unwrap_or(0),ty.bpe(),len.is_none()).ok_or_else(||"TypeError: out-of-bounds TypedArray view".into())
    }

    pub fn vm_ta_iterator_next(&mut self,o:ObjectRef)->Result<Value,String>{
        if shape_name_of(&self.heap,o).as_deref()!=Some("TAIterator"){return Err("TypeError: incompatible TypedArray iterator receiver".into());}
        let (t,pos,kind,done)={
            let h=heap_get(&self.heap,o)?;
            let [Value::Object(t),Value::Number(pos),Value::String(kind),Value::Bool(done)]=h.fields.as_slice()else{return Err("TypeError: invalid TypedArray iterator".into());};
            (*t,*pos as usize,kind.clone(),*done)
        };
        if done{return self.make_iter_result(Value::Undefined,true);}
        let len=self.ta_valid_view_length(t)?;
        if pos>=len{
            heap_get_mut(&mut self.heap,o)?.fields[3]=Value::Bool(true);
            return self.make_iter_result(Value::Undefined,true);
        }
        let index=crate::vm::helpers::int_or_float(pos as i64);
        let value=match kind.as_str(){
            "keys"=>index,
            "entries"=>{let elem=self.ta_get_elem(t,pos)?;self.make_array_value(vec![index,elem])},
            _=>self.ta_get_elem(t,pos)?,
        };
        heap_get_mut(&mut self.heap,o)?.fields[1]=Value::Number((pos+1) as f64);
        self.make_iter_result(value,false)
    }

    // ------------------------------------------------------------------
    // Builtin constructors (`new X(…)` for a builtin name X)
    // ------------------------------------------------------------------
    //
    // The lowerer routes `new <builtin>(…)` (callee = a bare builtin-global
    // name, or `Temporal.X`) through the generic Call path with a
    // `«new:X»` marker name; `builtin_global` resolves that marker to a
    // BuiltinMethod `new:X`, and `call_builtin` dispatches here. This covers
    // every constructible builtin uniformly — the interpreter's inline `New`
    // arm only special-cases Object/Error/typed arrays.

    /// `new X(…)` for a builtin constructor name `X` (see the section header).
    /// Mirrors the reference interpreter's construct arms; anything
    /// unsupported is a clean `Err` (never a wrong answer).
    /// Canonical allocation shared by Proxy and Proxy.revocable. Internal
    /// target and handler slots are never ordinary properties.
    pub(crate) fn vm_make_proxy(&mut self,target:Value,handler:Value)->Result<Value,String>{
        for v in [&target,&handler]{
            if !matches!(v,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})||
                crate::vm::helpers::bigint_digits(&self.heap,v).is_some(){
                return Err("TypeError: Proxy target and handler must be objects".into());
            }
        }
        let callable=self.reflect_callable(&target);
        // A Proxy inherits [[Construct]] from its target, including bound
        // functions whose own `prototype` property is intentionally absent.
        let constructible=is_constructor_value(&self.heap,&target);
        let shape=self.heap.create_shape("Proxy".into(),vec!["«proxyTarget»".into(),"«proxyHandler»".into()],
            vec![crate::vm::helpers::dynamic_field_type();2],0,crate::ir::types::ElemKind::PackedObject);
        let obj=self.heap.try_allocate(shape,2)?;
        let h=heap_get_mut(&mut self.heap,obj)?;
        h.fields=vec![target,handler];
        h.flags|=crate::runtime::object::PROXY_INSTANCE;
        if callable{crate::runtime::object::mark_proxy_callable(h);}
        if constructible{crate::runtime::object::mark_proxy_constructible(h);}
        Ok(Value::Object(obj))
    }
    pub(crate) fn vm_make_revocable(&mut self,target:Value,handler:Value)->Result<Value,String>{
        let proxy=self.vm_make_proxy(target,handler)?;
        let revoke=self.vm_new_object()?;
        let Value::Object(r)=revoke else{unreachable!()};
        let proto=self.builtin_proto_for("Function");
        set_proto_link(heap_get_mut(&mut self.heap,r)?,Some(proto));
        self.shape_transition_add(r,"«proxyRevoke»",proxy.clone())?;
        self.shape_transition_add(r,"length",Value::Int(0))?;
        self.shape_transition_add(r,"name",Value::String(String::new().into()))?;
        self.property_attrs.insert((r.0,"length".into()),(false,false,true));
        self.property_attrs.insert((r.0,"name".into()),(false,false,true));
        crate::runtime::object::mark_proxy_revoker(heap_get_mut(&mut self.heap,r)?);
        let result=self.vm_new_object()?;
        let Value::Object(o)=result else{unreachable!()};
        self.shape_transition_add(o,"proxy",proxy)?;
        self.shape_transition_add(o,"revoke",Value::Object(r))?;
        Ok(Value::Object(o))
    }
    pub(crate) fn vm_call_revoker(&mut self,r:ObjectRef)->Result<Value,String>{
        let h=heap_get(&self.heap,r)?;
        let shape=self.heap.get_shape(h.shape_id).ok_or("missing revoker shape")?;
        let i=shape.field_names.iter().position(|n|n=="«proxyRevoke»").ok_or("missing revoker slot")?;
        let p=std::mem::replace(&mut heap_get_mut(&mut self.heap,r)?.fields[i],Value::Null);
        if let Value::Object(o)=p{
            let h=heap_get_mut(&mut self.heap,o)?;
            if h.fields.len()!=2{return Err("invalid proxy slots".into());}
            h.fields[0]=Value::Null;h.fields[1]=Value::Null;
        }
        Ok(Value::Undefined)
    }

    pub(crate) fn vm_buffer_index(&self,v:Option<&Value>)->Result<usize,String>{
        let v=v.unwrap_or(&Value::Undefined);
        if crate::vm::helpers::bigint_digits(&self.heap,v).is_some(){return Err("TypeError: Cannot convert BigInt to index".into());}
        let n=crate::runtime::coercion::primitive_to_number(v).ok_or("TypeError: buffer index requires observable coercion")??;
        crate::runtime::number::number_to_index(n)
    }

    fn vm_alloc_buffer(&mut self,name:&str,n:usize)->Result<Value,String>{
        self.vm_alloc_buffer_max(name,n,None)
    }
    pub(crate) fn vm_alloc_buffer_max(&mut self,name:&str,n:usize,max:Option<usize>)->Result<Value,String>{
        if max.is_some_and(|m|m<n){return Err("RangeError: byteLength exceeds maxByteLength".into());}
        if n>100_000_000{return Err("RangeError: ArrayBuffer allocation limit".into());}

        let shape=self.heap.create_shape(name.into(),vec![],vec![],0,crate::ir::types::ElemKind::PackedObject);
        let proto=self.builtin_proto_for(name);
        let mut bytes=Vec::new();
        bytes.try_reserve_exact(n).map_err(|_|"RangeError: ArrayBuffer allocation failed".to_string())?;
        bytes.resize(n,0);
        let obj=self.heap.allocate(shape,0);
        set_proto_link(heap_get_mut(&mut self.heap,obj)?,Some(proto));
        if name=="SharedArrayBuffer"{
            // Reuse the runtime's Arc-backed store (no duplicate byte cache).
            let backing=crate::runtime::buffer::SharedBacking::from_bytes(bytes,max);
            self.buffers.insert_shared(obj.0,backing);
        }else{
            self.buffers.insert(obj.0,bytes,max);
        }
        Ok(Value::Object(obj))
    }

    pub(crate) fn vm_validate_buffer_method(&self,receiver:&Value,transfer:bool,shared:bool)->Result<(),String>{
        let Value::Object(o)=receiver else{return Err("TypeError: incompatible buffer receiver".into());};
        let b=self.buffers.get(o.0).ok_or("TypeError: incompatible buffer receiver")?;
        if b.shared.is_some()!=shared{return Err("TypeError: incompatible buffer receiver".into());}
        // Transfer follows the reference algorithm: detached and immutable
        // checks occur after newLength conversion. Resize/grow reject invalid
        // receivers and fixed buffers before conversion.
        if !transfer&&(b.detached||b.immutable||b.max_byte_length.is_none()){return Err("TypeError: buffer is not resizable or growable".into());}
        Ok(())
    }

    pub(crate) fn vm_transfer_buffer(&mut self,receiver:Value,method:&str,args:&[Value])->Result<Value,String>{
        let Value::Object(source)=receiver else{return Err("TypeError: incompatible ArrayBuffer receiver".into());};
        let old=self.buffers.get(source.0).ok_or("TypeError: incompatible ArrayBuffer receiver")?;
        if old.shared.is_some(){return Err("TypeError: SharedArrayBuffer cannot transfer".into());}
        let len=if matches!(args.first(),None|Some(Value::Undefined)){self.buffers.byte_len(source.0)}else{self.vm_buffer_index(args.first())?};
        let old=self.buffers.get(source.0).ok_or("TypeError: missing ArrayBuffer")?;
        if old.detached||old.immutable{return Err("TypeError: detached or immutable ArrayBuffer".into());}
        if len>100_000_000{return Err("RangeError: ArrayBuffer allocation limit".into());}
        let shape=self.heap.create_shape("ArrayBuffer".into(),vec![],vec![],0,crate::ir::types::ElemKind::PackedObject);
        let proto=self.builtin_proto_for("ArrayBuffer");
        let dest=self.heap.allocate(shape,0);
        set_proto_link(heap_get_mut(&mut self.heap,dest)?,Some(proto));
        self.buffers.transfer(source.0,dest.0,len,method=="ArrayBuffer.transfer",method=="ArrayBuffer.transferToImmutable")?;
        Ok(Value::Object(dest))
    }

    pub(crate) fn vm_resize_buffer(&mut self,receiver:Value,shared:bool,args:&[Value])->Result<Value,String>{
        let Value::Object(o)=receiver else{return Err("TypeError: incompatible buffer receiver".into());};
        let b=self.buffers.get(o.0).ok_or("TypeError: incompatible buffer receiver")?;
        if b.shared.is_some()!=shared||b.max_byte_length.is_none()||b.detached||b.immutable{return Err("TypeError: buffer is not resizable or growable".into());}
        let len=self.vm_buffer_index(args.first())?;
        if len>100_000_000{return Err("RangeError: buffer allocation limit".into());}
        if self.buffers.is_detached(o.0){return Err("TypeError: detached buffer".into());}
        if !self.buffers.resize(o.0,len){return Err("RangeError: invalid buffer resize".into());}
        Ok(Value::Undefined)
    }

    /// `ArrayBuffer.prototype.slice(start, end)` (ES 25.1.4.3).
    ///
    /// Species resolution is observable: `constructor` and `@@species` are
    /// ordinary [[Get]]s that may run guest getters, and a custom species is
    /// constructed with the new byte length. Every step therefore goes through
    /// the Reflect continuation machinery so parked guest frames stay rooted;
    /// only the default `%ArrayBuffer%` species — the ordinary case — completes
    /// inline. Argument conversion happens before any backing-store read, and
    /// an argument that needs guest code to convert is refused at the
    /// continuation boundary instead of being coerced blindly.
    pub(crate) fn start_buffer_slice(
        &mut self,
        module:&crate::vm::bytecode::BytecodeModule,
        receiver:Value,
        args:Vec<Value>,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        self.start_buffer_slice_kind(module,receiver,args,false)
    }
    pub(crate) fn start_shared_buffer_slice(
        &mut self,
        module:&crate::vm::bytecode::BytecodeModule,
        receiver:Value,
        args:Vec<Value>,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        self.start_buffer_slice_kind(module,receiver,args,true)
    }
    fn start_buffer_slice_kind(
        &mut self,
        module:&crate::vm::bytecode::BytecodeModule,
        receiver:Value,
        args:Vec<Value>,
        shared:bool,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        let Value::Object(src)=receiver.clone() else{return Err("TypeError: buffer.prototype.slice requires matching buffer receiver".into());};
        {
            let b=self.buffers.get(src.0).ok_or("TypeError: slice requires an ArrayBuffer receiver")?;
            if b.shared.is_some()!=shared{return Err("TypeError: incompatible ArrayBuffer or SharedArrayBuffer receiver".into());}
            if b.detached{return Err("TypeError: Cannot slice a detached ArrayBuffer".into());}
        }
        // ES 25.1.4.3 steps 4-6: ToIntegerOrInfinity(start) then (end), in
        // that order. An object bound's @@toPrimitive/valueOf/toString is
        // guest code, so the conversion parks the frame and re-enters this
        // builtin with the Numbers it produced. (A BigInt wrapper is left to
        // `slice_bound`, which reports the conversion failure.)
        if args.iter().take(2).any(|a|Self::buffer_slice_guest_bound(&self.heap,a)){
            return self.buffer_slice_coerce_bounds(module,receiver,args,shared);
        }
        let len=self.buffers.byte_len(src.0);
        let first=slice_bound(&self.heap,args.first(),len,0)?;
        let last=slice_bound(&self.heap,args.get(1),len,len)?;
        let new_len=last.saturating_sub(first);
        // The receiver's prototype is read before the new object exists so the
        // subclass link survives the allocation.
        let proto=crate::vm::helpers::proto_of(crate::vm::helpers::heap_get(&self.heap,src)?);
        let state=crate::vm::ops_async::BufferSliceState{
            receiver:Value::Object(src),proto,first,new_len,shared,phase:0,
        };
        self.buffer_slice_ctor(module,state)
    }

    /// A `start`/`end` bound whose ToIntegerOrInfinity must run guest code.
    /// BigInt wrappers are excluded: their conversion is a TypeError, and
    /// `slice_bound` reports it without a continuation.
    fn buffer_slice_guest_bound(heap:&crate::reference::interpreter::Heap,v:&Value)->bool{
        matches!(v,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
            && crate::vm::helpers::bigint_digits(heap,v).is_none()
    }

    /// Park the ToIntegerOrInfinity of the first bound that needs guest code.
    /// The shared numeric-argument machine converts every bound up to `end` in
    /// order and then re-enters `ArrayBuffer.prototype.slice` with Numbers,
    /// so `start` is observed strictly before `end` and no bound is coerced
    /// twice.
    fn buffer_slice_coerce_bounds(
        &mut self,
        module:&crate::vm::bytecode::BytecodeModule,
        receiver:Value,
        args:Vec<Value>,
        shared:bool,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        let index=args.iter().take(2)
            .position(|a|Self::buffer_slice_guest_bound(&self.heap,a))
            .ok_or("internal: buffer slice bound needs no coercion")?;
        let bound=args[index].clone();
        self.reflect_callback(module,
            crate::vm::ops_async::ReflectContinuation::NumericBuiltin{
                method:if shared{"SharedArrayBuffer.slice"}else{"ArrayBuffer.slice"}.into(),
                receiver,args,index,count:2},
            Value::BuiltinMethod{receiver:Box::new(Value::Null),
                method:"«InstantRoundNumber»".into()},
            Value::Undefined,vec![bound])
    }

    /// Unlike ArrayBuffer.slice, sliceToImmutable must ignore Symbol.species
    /// and always create a fresh fixed-length, immutable ArrayBuffer. Compute
    /// both offsets against the original byte-length; ToPrimitive can mutate
    /// the source, so validate its live length again before copying.
    pub(crate) fn start_buffer_immutable(
        &mut self,
        module:&crate::vm::bytecode::BytecodeModule,
        receiver:Value,
        args:Vec<Value>,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        let Value::Object(source)=receiver else{
            return Err("TypeError: sliceToImmutable requires an ArrayBuffer".into());
        };
        let buffer=self.buffers.get(source.0)
            .ok_or("TypeError: sliceToImmutable incompatible receiver")?;
        if buffer.shared.is_some(){
            return Err("TypeError: sliceToImmutable disallows SharedArrayBuffer".into());
        }
        if buffer.detached{
            return Err("TypeError: sliceToImmutable detached buffer".into());
        }
        let state=crate::vm::ops_async::BufferImmutableState{
            receiver:Value::Object(source),args,
            snapshot_len:self.buffers.byte_len(source.0),first:0,
        };
        self.buffer_immutable_convert(module,state,0)
    }

    /// ToIntegerOrInfinity of an argument may call a guest @@toPrimitive,
    /// valueOf or toString exactly once. The existing rooted numeric
    /// primitive conversion callback is reused, then bounds are clamped.
    fn buffer_immutable_convert(
        &mut self,
        module:&crate::vm::bytecode::BytecodeModule,
        state:crate::vm::ops_async::BufferImmutableState,
        phase:u8,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        let value=state.args.get(phase as usize).cloned().unwrap_or(Value::Undefined);
        if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
            return Err("TypeError: Cannot convert BigInt to number".into());
        }
        if self.reflect_object(&value){
            return self.reflect_callback(module,
                crate::vm::ops_async::ReflectContinuation::BufferImmutable{state,phase},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),
                    method:"«InstantRoundNumber»".into()},
                Value::Undefined,vec![value]);
        }
        self.buffer_immutable_resume(module,state,phase,value)
    }

    pub(crate) fn buffer_immutable_resume(
        &mut self,
        module:&crate::vm::bytecode::BytecodeModule,
        mut state:crate::vm::ops_async::BufferImmutableState,
        phase:u8,
        value:Value,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        let default=if phase==0{0}else{state.snapshot_len};
        // Undefined from *absent/undefined argument* defaults to original
        // length (for end). Undefined produced by a guest valueOf is instead
        // converted with ToNumber(undefined) = NaN, i.e. index zero.
        let converted_undefined=matches!(value,Value::Undefined)
            && state.args.get(phase as usize).is_some_and(|raw|
                !matches!(raw,Value::Undefined));
        let bound=if converted_undefined{0}else{
            slice_bound(&self.heap,Some(&value),state.snapshot_len,default)?
        };
        if phase==0{
            state.first=bound;
            return self.buffer_immutable_convert(module,state,1);
        }
        let Value::Object(source)=state.receiver else{
            return Err("TypeError: sliceToImmutable invalid receiver".into());
        };
        let live=self.buffers.get(source.0)
            .ok_or("TypeError: sliceToImmutable buffer missing")?;
        if live.detached{return Err("TypeError: sliceToImmutable detached during bounds coercion".into());}
        if live.shared.is_some(){return Err("TypeError: sliceToImmutable shared buffer".into());}
        let length=self.buffers.byte_len(source.0);
        if length<bound{return Err("RangeError: ArrayBuffer shrunk below slice end".into());}
        let count=bound.saturating_sub(state.first);
        if count>100_000_000{return Err("RangeError: immutable slice allocation limit".into());}
        // A reverse/empty range copies zero bytes even when the original
        // start lies beyond a now-shrunken source.
        let bytes=if count==0{Vec::new()}else{
            live.bytes.get(state.first..state.first+count)
                .ok_or("RangeError: immutable slice source too small")?.to_vec()
        };
        let Value::Object(dest)=self.vm_alloc_buffer_max("ArrayBuffer",count,None)?else{unreachable!()};
        if !self.buffers.replace_bytes(dest.0,bytes,true){
            return Err("InternalError: immutable ArrayBuffer installation failed".into());
        }
        Ok(BuiltinOutcome::Direct(Value::Object(dest)))
    }

    /// Park the `Get(O, "constructor")` step of SpeciesConstructor.
    fn buffer_slice_ctor(
        &mut self,
        module:&crate::vm::bytecode::BytecodeModule,
        state:crate::vm::ops_async::BufferSliceState,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        let receiver=state.receiver.clone();
        self.buffer_slice_op(module,state,0,"Reflect.get",
            vec![receiver,Value::String("constructor".into())])
    }

    fn buffer_slice_op(
        &mut self,
        module:&crate::vm::bytecode::BytecodeModule,
        mut state:crate::vm::ops_async::BufferSliceState,
        phase:u8,
        method:&str,
        args:Vec<Value>,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        state.phase=phase;
        self.reflect_suboperation(module,
            crate::vm::ops_async::ReflectContinuation::BufferSlice(state),method,args)
    }

    /// Resume the parked species step. `v` is the value the guest frame
    /// delivered: `constructor` (phase 0), `@@species` (phase 1) or the
    /// constructed buffer (phase 2).
    pub(crate) fn buffer_slice_resume(
        &mut self,
        module:&crate::vm::bytecode::BytecodeModule,
        state:crate::vm::ops_async::BufferSliceState,
        v:Value,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        match state.phase{
            0=>{
                // SpeciesConstructor steps 2-3: only `undefined` selects the
                // default constructor; every other non-Object (including
                // `null`) is a TypeError.
                if matches!(v,Value::Undefined){return self.buffer_slice_default(state);}
                if !self.reflect_object(&v){
                    return Err("TypeError: ArrayBuffer constructor property is not an object".into());
                }
                let species=Value::Symbol(crate::runtime::symbol::well_known_symbol("species")
                    .ok_or("missing @@species")?);
                self.buffer_slice_op(module,state,1,"Reflect.get",vec![v,species])
            }
            1=>{
                // SpeciesConstructor steps 5-7.
                if matches!(v,Value::Null|Value::Undefined){return self.buffer_slice_default(state);}
                if !is_constructor_value(&self.heap,&v){
                    return Err("TypeError: ArrayBuffer Symbol.species is not a constructor".into());
                }
                let args=self.vm_array_from_values(vec![Value::Number(state.new_len as f64)])?;
                self.buffer_slice_op(module,state,2,"Reflect.construct",vec![v,args])
            }
            _=>self.buffer_slice_finish(state,v),
        }
    }

    /// The default `%ArrayBuffer%` species: a fresh buffer of `new_len` bytes
    /// carrying the receiver's prototype, so a subclass instance still slices
    /// to another instance of that subclass.
    fn buffer_slice_default(
        &mut self,
        state:crate::vm::ops_async::BufferSliceState,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        let Value::Object(src)=state.receiver else{
            return Err("TypeError: ArrayBuffer.prototype.slice requires an ArrayBuffer receiver".into());
        };
        let src=src;
        if self.buffers.get(src.0).is_some_and(|b|b.detached){
            return Err("TypeError: Cannot slice a detached ArrayBuffer".into());
        }
        let src_len=self.buffers.byte_len(src.0);
        // A guest getter may have shrunk a resizable *ordinary* buffer;
        // a SharedArrayBuffer is grow-only, and the snapshot slice window
        // stays valid. Copy the shared store under its mutex, never from the
        // empty side-table Vec that accompanies its Arc-backed bytes.
        let new_len=state.new_len.min(src_len.saturating_sub(state.first));
        if state.shared {
            let backing=self.buffers.shared_backing(src.0)
                .ok_or("TypeError: missing SharedArrayBuffer backing")?;
            let bytes={
                let b=backing.state.lock().map_err(|_|"poisoned SharedArrayBuffer")?;
                b.bytes.get(state.first..state.first+new_len)
                    .ok_or("RangeError: invalid SharedArrayBuffer slice bounds")?.to_vec()
            };
            let Value::Object(dest)=self.vm_alloc_buffer_max("SharedArrayBuffer",new_len,None)?else{unreachable!()};
            let to=self.buffers.shared_backing(dest.0).ok_or("missing destination SharedArrayBuffer")?;
            to.state.lock().map_err(|_|"poisoned destination SharedArrayBuffer")?
                .bytes.copy_from_slice(&bytes);
            return Ok(BuiltinOutcome::Direct(Value::Object(dest)));
        }
        let bytes=self.buffers.get(src.0).ok_or("TypeError: missing ArrayBuffer")?
            .bytes[state.first..state.first+new_len].to_vec();
        let Value::Object(dest)=self.vm_alloc_buffer_max("ArrayBuffer",new_len,None)?else{unreachable!()};
        if let Some(p)=state.proto{
            crate::vm::helpers::set_proto_link(
                crate::vm::helpers::heap_get_mut(&mut self.heap,dest)?,Some(p));
        }
        if let Some(b)=self.buffers.get_mut(dest.0){b.bytes=bytes;}
        Ok(BuiltinOutcome::Direct(Value::Object(dest)))
    }

    /// Validate the buffer a custom species returned, then copy the window.
    /// ES 25.1.4.3 steps 15-19: the result must be a live, distinct
    /// ArrayBuffer at least `new_len` bytes long.
    fn buffer_slice_finish(
        &mut self,
        state:crate::vm::ops_async::BufferSliceState,
        result:Value,
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        let Value::Object(src)=state.receiver else{
            return Err("TypeError: ArrayBuffer.prototype.slice requires an ArrayBuffer receiver".into());
        };
        let src=src;
        let Value::Object(dest)=result else{
            return Err("TypeError: ArrayBuffer species constructor returned a non-object".into());
        };
        let result_kind=if state.shared{"SharedArrayBuffer"}else{"ArrayBuffer"};
        if shape_name_of(&self.heap,dest).as_deref()!=Some(result_kind){
            return Err("TypeError: buffer species constructor returned wrong buffer kind".into());
        }
        if dest==src{
            return Err("TypeError: ArrayBuffer species constructor returned the receiver".into());
        }
        if self.buffers.is_detached(dest.0){
            return Err("TypeError: ArrayBuffer species constructor returned a detached buffer".into());
        }
        if self.buffers.byte_len(dest.0)<state.new_len{
            return Err("TypeError: ArrayBuffer species constructor returned a buffer that is too small".into());
        }
        if self.buffers.get(src.0).is_some_and(|b|b.detached){
            return Err("TypeError: Cannot slice a detached ArrayBuffer".into());
        }
        let src_len=self.buffers.byte_len(src.0);
        let new_len=state.new_len.min(src_len.saturating_sub(state.first));
        if state.shared{
            let source=self.buffers.shared_backing(src.0)
                .ok_or("TypeError: SharedArrayBuffer source backing missing")?;
            let dest_backing=self.buffers.shared_backing(dest.0)
                .ok_or("TypeError: SharedArrayBuffer species result lacks shared storage")?;
            let bytes={let s=source.state.lock().map_err(|_|"poisoned SharedArrayBuffer")?;
                s.bytes.get(state.first..state.first+new_len)
                    .ok_or("RangeError: invalid SharedArrayBuffer slice bounds")?.to_vec()};
            let mut target=dest_backing.state.lock().map_err(|_|"poisoned destination SharedArrayBuffer")?;
            target.bytes[..new_len].copy_from_slice(&bytes);
            return Ok(BuiltinOutcome::Direct(Value::Object(dest)));
        }
        let bytes=self.buffers.get(src.0).ok_or("TypeError: missing ArrayBuffer")?
            .bytes[state.first..state.first+new_len].to_vec();
        if let Some(b)=self.buffers.get_mut(dest.0){
            b.bytes[..new_len].copy_from_slice(&bytes);
        }
        Ok(BuiltinOutcome::Direct(Value::Object(dest)))
    }

    pub(crate) fn vm_validate_dataview(&self,receiver:&Value,write:bool)->Result<(),String>{
        let Value::Object(o)=receiver else{return Err("TypeError: incompatible DataView receiver".into());};
        if shape_name_of(&self.heap,*o).as_deref()!=Some("DataView"){return Err("TypeError: incompatible DataView receiver".into());}
        let h=heap_get(&self.heap,*o)?;
        let Some(Value::Object(b))=h.fields.first()else{return Err("TypeError: invalid DataView".into());};
        if write&&self.buffers.get(b.0).is_some_and(|b|b.immutable){return Err("TypeError: immutable DataView buffer".into());}
        Ok(())
    }

    pub(crate) fn vm_host_detach_buffer(&mut self,v:Value)->Result<Value,String>{
        let Value::Object(o)=v else{return Err("TypeError: expected ArrayBuffer".into());};
        let b=self.buffers.get(o.0).ok_or("TypeError: expected ArrayBuffer")?;
        if b.shared.is_some()||b.immutable{return Err("TypeError: cannot detach shared or immutable buffer".into());}
        self.buffers.detach(o.0);
        Ok(Value::Undefined)
    }

    pub(crate) fn vm_dataview_method(&mut self,receiver:Value,method:&str,args:&[Value])->Result<Value,String>{
        use crate::runtime::buffer::{ElemType,number_element_bits,number_element_from_bits};
        let Value::Object(o)=receiver else{return Err("TypeError: incompatible DataView receiver".into());};
        if shape_name_of(&self.heap,o).as_deref()!=Some("DataView"){return Err("TypeError: incompatible DataView receiver".into());}
        let (buffer,base,fixed_len)={
            let h=heap_get(&self.heap,o)?;
            let [Value::Object(b),Value::Number(off),len,..]=h.fields.as_slice()else{return Err("TypeError: invalid DataView".into());};
            (*b,*off as usize,match len{Value::Number(n)=>Some(*n as usize),Value::Undefined=>None,_=>return Err("TypeError: invalid DataView length".into())})
        };
        let write=method.starts_with("set");
        if write&&self.buffers.get(buffer.0).is_some_and(|b|b.immutable){return Err("TypeError: immutable DataView buffer".into());}
        let suffix=method.strip_prefix(if write{"set"}else{"get"}).ok_or("TypeError: invalid DataView method")?;
        let ty=ElemType::from_dataview_suffix(suffix).ok_or("TypeError: invalid DataView method")?;
        let index=self.vm_buffer_index(args.first())?;
        let bits=if write{
            let v=args.get(1).cloned().unwrap_or(Value::Undefined);
            if ty.is_bigint(){
                let converted=self.ta_clamp("BigUint64Array",v)?;
                crate::vm::helpers::bigint_digits(&self.heap,&converted).and_then(|d|d.parse::<u64>().ok()).ok_or("invalid wrapped BigInt")?
            }else{
                if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){return Err("TypeError: Cannot convert BigInt to Number".into());}
                let n=crate::runtime::coercion::primitive_to_number(&v).ok_or("TypeError: DataView value requires observable coercion")??;
                number_element_bits(ty,n).ok_or("TypeError: invalid DataView numeric kind")?
            }
        }else{0};
        let little=args.get(if write{2}else{1}).is_some_and(|v|crate::vm::helpers::to_boolean_heap(&self.heap,v));
        let len=self.buffers.view_length(buffer.0,base,fixed_len.unwrap_or(0),1,fixed_len.is_none()).ok_or("TypeError: detached or out-of-bounds DataView")?;
        if index.checked_add(ty.bpe()).is_none_or(|end|end>len){return Err("RangeError: DataView offset out of bounds".into());}
        let off=base+index;
        if write{
            if !self.buffers.write_view_bits(buffer.0,off,ty,little,bits){return Err("TypeError: DataView write rejected".into());}
            Ok(Value::Undefined)
        }else{
            let bits=self.buffers.read_view_bits(buffer.0,off,ty,little).ok_or("TypeError: DataView read rejected")?;
            if ty.is_bigint(){
                return Ok(self.vm_make_bigint(if ty==ElemType::I64{(bits as i64).to_string()}else{bits.to_string()}));
            }
            Ok(Value::Number(number_element_from_bits(ty,bits).ok_or("TypeError: invalid DataView numeric kind")?))
        }
    }

    pub(crate) fn vm_buffer_property(&self,o:ObjectRef,key:&PropKey)->Result<Option<Value>,String>{
        let PropKey::Name(n)=key else{return Ok(None);};
        if let Some(b)=self.buffers.get(o.0){
            return Ok(match n.as_str(){
                "byteLength"=>Some(Value::Number(self.buffers.byte_len(o.0) as f64)),
                "maxByteLength"=>Some(Value::Number(if b.detached{0}else{b.max_byte_length.unwrap_or_else(||self.buffers.byte_len(o.0))} as f64)),
                "resizable" if b.shared.is_none()=>Some(Value::Bool(b.max_byte_length.is_some())),
                "growable" if b.shared.is_some()=>Some(Value::Bool(b.max_byte_length.is_some())),
                "detached" if b.shared.is_none()=>Some(Value::Bool(b.detached)),
                "immutable" if b.shared.is_none()=>Some(Value::Bool(b.immutable)),
                _=>None,
            });
        }
        if shape_name_of(&self.heap,o).as_deref()==Some("DataView"){
            let h=heap_get(&self.heap,o)?;
            let [Value::Object(b),Value::Number(off),len,..]=h.fields.as_slice()else{return Ok(None);};
            let len=match len{Value::Number(n)=>Some(*n as usize),Value::Undefined=>None,_=>return Ok(None)};
            if n=="buffer"{return Ok(Some(Value::Object(*b)));}
            if n=="byteLength"||n=="byteOffset"{
                let Some(size)=self.buffers.view_length(b.0,*off as usize,len.unwrap_or(0),1,len.is_none())else{
                    return Ok(Some(Value::Number(0.0)));
                };
                return Ok(Some(Value::Number(if n=="byteLength"{size as f64}else{*off})));
            }
        }
        Ok(None)
    }

    /// Adopt a freshly constructed builtin instance's state onto the
    /// preallocated derived `this` (ES OrdinaryCreateFromConstructor + the
    /// builtin's internal-slot installation): copy the shape and fields, move
    /// the object-id side tables (ArrayBuffer bytes, compiled RegExp) and the
    /// non-enumerable property attributes, and re-point the instance's
    /// `prototype.constructor` back-reference. The temporary object the
    /// builtin allocated is discarded, so nothing may keep referring to it.
    pub(crate) fn adopt_builtin_instance(
        &mut self,
        this_val: &Value,
        src: &Value,
    ) -> Result<(), String> {
        let (Value::Object(o), Value::Object(src_o)) = (this_val, src) else {
            return Err("internal: builtin super adoption needs objects".into());
        };
        if o.0 == src_o.0 {
            return Ok(());
        }
        let (shape_id, fields) = {
            let sh = heap_get(&self.heap, *src_o)?;
            (sh.shape_id, sh.fields.clone())
        };
        // Adoption makes the descriptor SHARED by two objects; an exclusive
        // (uninterned) one must be interned first (see `Heap::share_shape`).
        let shape_id = self.heap.share_shape(shape_id);
        {
            let h = heap_get_mut(&mut self.heap, *o)?;
            h.shape_id = shape_id;
            h.fields = fields;
        }
        // Internal slots keyed by object id follow the instance.
        self.buffers.rekey(src_o.0, o.0);
        if let Some(re) = self.regexp_slots.remove(&src_o.0) {
            self.regexp_slots.insert(o.0, re);
        }
        // Non-enumerable attributes keyed by the source id (RegExp's
        // `lastIndex`, a closure's `name`/`length`/`prototype`) move too.
        let moved: Vec<(String, (bool, bool, bool))> = self
            .property_attrs
            .iter()
            .filter(|((id, _), _)| *id == src_o.0)
            .map(|((_, k), v)| (k.clone(), *v))
            .collect();
        for (k, v) in moved {
            self.property_attrs.insert((o.0, k), v);
        }
        // A function instance's `prototype.constructor` points back at the
        // temporary closure; re-point it at the adopted instance so
        // `instance.prototype.constructor === instance` still holds.
        let proto_field = {
            let h = heap_get(&self.heap, *o)?;
            let shape = self.heap.get_shape(h.shape_id);
            shape.and_then(|s| s.field_names.iter().position(|n| n == "prototype"))
        };
        if let Some(i) = proto_field {
            if let Some(Value::Object(p)) = heap_get(&self.heap, *o)?.fields.get(i).cloned() {
                let ctor_slot = self
                    .heap
                    .get_shape(heap_get(&self.heap, p)?.shape_id)
                    .and_then(|s| s.field_names.iter().position(|n| n == "«m»constructor"));
                if let Some(ci) = ctor_slot {
                    let h = heap_get_mut(&mut self.heap, p)?;
                    if matches!(h.fields.get(ci), Some(Value::Object(bo)) if *bo == *src_o) {
                        h.fields[ci] = Value::Object(*o);
                    }
                }
            }
        }
        Ok(())
    }

    /// ES BindThisValue for a `super()` that completed synchronously: the
    /// derived constructor's `this` becomes the object the superclass
    /// produced, and the «this» slot of its environment (read by closures
    /// created later in the body) follows. Mirrors the `was_super_call`
    /// block in `interpreter::pop_return`.
    pub(crate) fn mark_super_initialized(&mut self, v: &Value) {
        let env_obj = match self.frames.last_mut() {
            Some(caller) if caller.ctor_class.is_some() => {
                caller.super_initialized = true;
                caller.this_val = v.clone();
                caller.ctor_this = Some(v.clone());
                match caller.env.as_ref() {
                    Some(Value::Object(e)) => Some(*e),
                    _ => None,
                }
            }
            _ => None,
        };
        if let Some(env) = env_obj {
            let slot = crate::vm::helpers::heap_get(&self.heap, env)
                .ok()
                .and_then(|h| {
                    self.heap
                        .get_shape(h.shape_id)
                        .and_then(|s| s.field_names.iter().position(|n| n == "«this»"))
                });
            if let Some(slot) = slot {
                if let Ok(h) = heap_get_mut(&mut self.heap, env) {
                    h.fields[slot] = v.clone();
                }
            }
        }
    }

    pub fn vm_construct_builtin(&mut self, name: &str, argv: &[Value]) -> Result<Value, String> {
        match name {
            m if m.starts_with("Intl.") => self.intl_construct(&m[5..],argv),
            "Object" => match argv.first() {
                None | Some(Value::Undefined) | Some(Value::Null) => self.vm_new_object(),
                // BigInt is represented internally by a heap ref, but is an
                // ECMAScript primitive. Object(0n) must allocate a distinct
                // BigInt wrapper with the [[BigIntData]] internal slot.
                Some(v) if crate::vm::helpers::bigint_digits(&self.heap,v).is_some() =>
                    self.vm_wrap_primitive(v.clone()),
                Some(v) if matches!(v, Value::Object(_)) => Ok(v.clone()),
                Some(v) => self.vm_wrap_primitive(v.clone()),
            },
            "Array" => self.vm_construct_array(argv),
            "SuppressedError" => self.vm_construct_suppressed_error(argv),
            m if crate::vm::helpers::is_error_ctor(m) =>
                self.vm_construct_error_from_args(m,argv),
            m if is_typed_array_name(m) => self.vm_typed_array_ctor(m, argv),
            m if m.starts_with("Temporal.") => {
                let inner = &m["Temporal.".len()..];
                self.temporal_construct(inner, argv)
            }
            "Map" | "Set" | "WeakMap" | "WeakSet" => self.vm_construct_map_set(name, argv),
            "WeakRef" => self.vm_construct_weak_ref(argv.first().cloned().unwrap_or(Value::Undefined)),
            "FinalizationRegistry" => self.vm_construct_finalization(
                argv.first().cloned().unwrap_or(Value::Undefined)),
            "DisposableStack" => self.vm_disposable_construct(),
            "AsyncDisposableStack" => self.vm_async_stack_construct(),
            "Promise" => {
                let shape = self.promise_shape();
                let proto = self.builtin_proto_for("Promise");
                // Three slots: "state", "value" and the promise's internal
                // "«reactions»" list (see `ops_async::promise_shape`). The
                // shape names all three, so an added user property appends at
                // index 3 and can never alias the reaction slot.
                let obj = self.heap.allocate(shape, 3);
                {
                    let h = heap_get_mut(&mut self.heap, obj)?;
                    h.fields[0] = Value::String("pending".into());
                    h.fields[1] = Value::Undefined;
                    h.fields[2] = Value::Undefined;
                    set_proto_link(h, Some(proto));
                }
                Ok(Value::Object(obj))
            }
            "ArrayBuffer" | "SharedArrayBuffer" => {
                let n=self.vm_buffer_index(argv.first())?;
                if n>100_000_000{return Err("RangeError: ArrayBuffer too large".into());}
                let max=match argv.get(1){
                    Some(v @ (Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}))=>{
                        if self.vm_is_proxy(v){return Err("TypeError: buffer options require proxy continuation".into());}
                        match self.vm_get_prop_or_accessor(v.clone(),Value::String("maxByteLength".into()))?{
                            PropOutcome::Value(Value::Undefined)=>None,
                            PropOutcome::Value(v)=>Some(self.vm_buffer_index(Some(&v))?),
                            PropOutcome::Getter(..)=>return Err("TypeError: buffer options getter requires continuation".into()),
                        }
                    }
                    _=>None,
                };
                self.vm_alloc_buffer_max(name,n,max)
            }
            "DataView" => {
                let Some(Value::Object(buf))=argv.first()else{return Err("TypeError: DataView requires an ArrayBuffer".into());};
                if self.buffers.get(buf.0).is_none(){return Err("TypeError: DataView requires an ArrayBuffer".into());}
                let off=self.vm_buffer_index(argv.get(1))?;
                if self.buffers.is_detached(buf.0){return Err("TypeError: detached ArrayBuffer".into());}
                let remaining=self.buffers.byte_len(buf.0).checked_sub(off).ok_or("RangeError: invalid DataView offset")?;
                let len=if matches!(argv.get(2),None|Some(Value::Undefined)){
                    if self.buffers.get(buf.0).is_some_and(|b|b.max_byte_length.is_some()){None}else{Some(remaining)}
                }else{Some(self.vm_buffer_index(argv.get(2))?)};
                if len.is_some_and(|n|n>remaining){return Err("RangeError: invalid DataView length".into());}
                let shape=self.heap.create_shape("DataView".into(),vec!["«buffer»".into(),"«off»".into(),"«len»".into()],
                    vec![],0,crate::ir::types::ElemKind::PackedObject);
                let proto=self.builtin_proto_for("DataView");
                let obj=self.heap.allocate(shape,3);
                let h=heap_get_mut(&mut self.heap,obj)?;
                h.fields=vec![Value::Object(*buf),Value::Number(off as f64),len.map_or(Value::Undefined,|n|Value::Number(n as f64))];
                set_proto_link(h,Some(proto));
                Ok(Value::Object(obj))
            }
            "Date" => self.vm_construct_date(argv),
            "RegExp" => self.vm_construct_regexp(argv),
            "Proxy" => self.vm_make_proxy(argv.first().cloned().unwrap_or(Value::Undefined),argv.get(1).cloned().unwrap_or(Value::Undefined)),
            "Number" => {
                // ES §20.1.1.1: no arg → +0; otherwise ToNumber(arg).
                let v = match argv.first() {
                    None | Some(Value::Undefined) => Value::Int(0),
                    Some(v) => Value::Float(crate::vm::helpers::as_f64(v)?),
                };
                self.vm_wrap_primitive(v)
            }
            "String" => {
                // ES §22.1.1.1: no arg → ""; otherwise ToString(arg).
                let v = match argv.first() {
                    None => Value::String(String::new().into()),
                    // Explicit undefined is NOT omitted: new String(undefined)
                    // carries the StringData "undefined" per ES §22.1.1.1.
                    Some(v) => Value::String(crate::vm::helpers::render(v).into()),
                };
                self.vm_wrap_primitive(v)
            }
            "Boolean" => {
                // ES §20.3.1.1: no arg → false; otherwise ToBoolean(arg).
                let v = match argv.first() {
                    None | Some(Value::Undefined) => Value::Bool(false),
                    Some(v) => Value::Bool(crate::vm::helpers::to_boolean(v)),
                };
                self.vm_wrap_primitive(v)
            }
            "Function" => self.vm_construct_function(argv),
            "GeneratorFunction" => self.vm_construct_function_kind("function*", argv),
            "AsyncFunction" => self.vm_construct_function_kind("async function", argv),
            "AsyncGeneratorFunction" => {
                self.vm_construct_function_kind("async function*", argv)
            }
            // Not constructible (Symbol, BigInt, Reflect, JSON, Math, eval,
            // …): a TypeError, matching `new X()` on a non-constructor.
            other => Err(format!("TypeError: {other} is not a constructor")),
        }
    }

    /// `new Object(primitive)` / `new Number|String|Boolean(x)` — wrap the
    /// primitive in its wrapper object (shapes StringObj/NumberObj/BooleanObj
    /// with a `«prim»` slot, mirroring the reference interpreter).
    /// Read the actual internal slot, not the legacy global wrapper registry.
    pub(crate) fn vm_primitive_wrapper_value(&self,v:&Value)->Value{
        if let Value::Object(o)=v{
            if let Ok(h)=heap_get(&self.heap,*o){
                if let Some(sh)=self.heap.get_shape(h.shape_id){
                    // %Number.prototype% is itself a Number exotic with
                    // [[NumberData]] = +0 (ECMA-262 21.1.4). It is not a
                    // plain Object even though our cached prototype shape
                    // stores only its inherited function properties.
                    if sh.name=="NumberPrototype" {return Value::Int(0);}
                    if let Some(i)=sh.field_names.iter().position(|n|n=="«prim»"){
                        return h.fields.get(i).cloned().unwrap_or(Value::Undefined);
                    }
                }
            }
        }
        v.clone()
    }

    pub fn vm_wrap_primitive(&mut self, v: Value) -> Result<Value, String> {
        let (sname, proto_name) = match &v {
            Value::String(_) | Value::Utf16String(_) => ("StringObj", "String"),
            Value::Number(_) | Value::Int(_) | Value::Float(_) => ("NumberObj", "Number"),
            Value::Bool(_) => ("BooleanObj", "Boolean"),
            Value::Symbol(_) => ("SymbolObj", "Symbol"),
            Value::Object(_) if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some() =>
                ("BigIntObj", "BigInt"),
            _ => return self.vm_new_object(),
        };
        let shape = {
            let kind = match sname {
                "StringObj" => 0usize,
                "NumberObj" => 1,
                "BooleanObj" => 2,
                "SymbolObj" => 3,
                _ => 4,
            };
            let heap_key = &self.heap as *const _ as usize;
            let cached = WRAPPER_SHAPE.get()[kind];
            let reusable = cached.0 == heap_key
                && cached.1 != 0
                && self.heap.get_shape(cached.1).is_some_and(|s| {
                    s.name == sname
                        && s.field_names.len() == 1
                        && s.field_names[0] == "«prim»"
                        && s.field_types.is_empty()
                        && s.flags == 0
                        && s.elem_kind == crate::ir::types::ElemKind::PackedObject
                });
            if reusable {
                cached.1
            } else {
                let id = self.heap.create_shape(
                    sname.to_string(),
                    vec!["«prim»".into()],
                    vec![],
                    0,
                    crate::ir::types::ElemKind::PackedObject,
                );
                let mut table = WRAPPER_SHAPE.get();
                table[kind] = (heap_key, id);
                WRAPPER_SHAPE.set(table);
                id
            }
        };
        let proto = self.builtin_proto_for(proto_name);
        let obj = self.heap.allocate(shape, 1);
        {
            let h = heap_get_mut(&mut self.heap, obj)?;
            h.fields[0] = v.clone();
            set_proto_link(h, Some(proto));
        }
        if let Ok(mut reg) = crate::vm::helpers::wrapper_prims().lock() {
            reg.insert(obj.0, v);
        }
        Ok(Value::Object(obj))
    }

    /// `new Array(…)` (ES §23.1.1.1): no args → empty; one numeric arg →
    /// length (holes, RangeError when not a valid length); otherwise the
    /// args are the elements.
    fn vm_construct_array(&mut self, argv: &[Value]) -> Result<Value, String> {
        use crate::vm::ops_arrays::MAX_ARRAY_LENGTH;
        if argv.len() == 1 {
            let v = &argv[0];
            if matches!(v, Value::Int(_) | Value::Float(_) | Value::Number(_)) {
                let f = crate::vm::helpers::as_f64(v)?;
                let u = f as u32 as f64;
                if !f.is_finite() || f < 0.0 || f.fract() != 0.0 || u != f || f > MAX_ARRAY_LENGTH as f64 {
                    return Err(format!("RangeError: invalid array length {f}"));
                }
                return self.vm_new_array_holes(u as i64);
            }
        }
        let shape = self.array_shape();
        let proto = self.builtin_proto_for("Array");
        let obj = self.heap.allocate(shape, argv.len());
        {
            let h = heap_get_mut(&mut self.heap, obj)?;
            for (i, v) in argv.iter().enumerate() {
                h.fields[i] = v.clone();
            }
            set_proto_link(h, Some(proto));
        }
        Ok(Value::Object(obj))
    }

    /// `new Map/Set/WeakMap/WeakSet(…)` — entries in the `«entries»` field (an
    /// array of `[key, value]` pair arrays; Set stores `[v, v]`), mirroring
    /// the reference interpreter. An iterable initializer is consumed when
    /// it is an array; anything else is a clean refusal.
    ///
    /// `«indexId»` is the key index's identity slot (0 = no index yet); see
    /// `MapKeyIndex`. It is a hidden `«…»` field, so it is invisible to every
    /// property operation and never changes iteration order.
    pub(crate) fn vm_construct_map_set(&mut self, name: &str, argv: &[Value]) -> Result<Value, String> {
        let entries = self.vm_new_array(0)?;
        let shape = self.heap.create_shape(
            name.to_string(),
            vec![
                "«entries»".into(),
                "«size»".into(),
                "«collectionKind»".into(),
                "«indexId»".into(),
            ],
            vec![],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let proto = self.builtin_proto_for(name);
        let obj = self.heap.allocate(shape, 4);
        heap_get_mut(&mut self.heap, obj)?.fields[0] = entries.clone();
        heap_get_mut(&mut self.heap, obj)?.fields[1] = Value::Int(0);
        heap_get_mut(&mut self.heap, obj)?.fields[2] = Value::String(name.into());
        heap_get_mut(&mut self.heap, obj)?.fields[3] = Value::Int(0);
        set_proto_link(heap_get_mut(&mut self.heap, obj)?, Some(proto));
        // Ephemeron bookkeeping (gc::weak B5.12): the collector must know which
        // objects own WEAK storage, because `«entries»` is an ordinary heap field
        // and would otherwise be traced as a strong edge to every key. Register
        // before the initializer loop so the very first entry is covered.
        if matches!(name, "WeakMap" | "WeakSet") {
            crate::gc::weak::note_weak_collection(self.heap.owner_id(), obj.0);
        }
        if let Some(init) = argv.first() {
            if !matches!(init, Value::Null | Value::Undefined) {
                let items = self.vm_array_items(init)?;
                let is_map = name == "Map" || name == "WeakMap";
                for item in items {
                    // ES 23.1.1.1 step 8-9 / 23.2.1.1: each item is read with
                    // Get(item, "0") / Get(item, "1") — the item need NOT be
                    // an Array (test262 `new M([{foo:'bar'}])` yields the
                    // undefined/undefined entry), so read the properties
                    // instead of requiring array fields.
                    let (k, v) = if is_map {
                        (
                            self.vm_get_index_or_undef(&item, "0")?,
                            self.vm_get_index_or_undef(&item, "1")?,
                        )
                    } else {
                        (item.clone(), item)
                    };
                    if matches!(name, "WeakMap" | "WeakSet")
                        && !self.can_be_held_weakly(&k)
                    {
                        return Err(format!(
                            "TypeError: Invalid value used as weak {name} key"
                        ));
                    }
                    if is_map {
                        self.vm_map_method(Value::Object(obj),"set",&[k,v])?;
                    } else {
                        self.vm_set_method(Value::Object(obj),"add",&[k])?;
                    }
                }
            }
        }
        Ok(Value::Object(obj))
    }

    /// `Get(v, name)` for a collection entry read, with no accessor
    /// continuation: an accessor property is a clean refusal (the driver
    /// routes the program to the reference interpreter) rather than a
    /// wrong TypeError.
    fn vm_get_index_or_undef(&mut self, v: &Value, name: &str) -> Result<Value, String> {
        match self.vm_get_prop_or_accessor(v.clone(), Value::String(name.into()))? {
            PropOutcome::Value(x) => Ok(x),
            PropOutcome::Getter(..) => Err(format!(
                "collection entry getter requires continuation (clean refusal)"
            )),
        }
    }

    /// The elements of `v` when it is an array; clean refusal otherwise.
    fn vm_array_items(&mut self, v: &Value) -> Result<Vec<Value>, String> {
        match v {
            Value::Object(o) if obj_flags(&self.heap, *o)? & FLAG_ARRAY != 0 => {
                // `array_live_fields` skips a front-gap store's dead prefix.
                let h=heap_get(&self.heap, *o)?;
                Ok(crate::runtime::object::array_live_fields(h).to_vec())
            }
            _ => Err(format!(
                "TypeError: constructor initializer must be an array here (clean refusal): {v:?}"
            )),
        }
    }

    /// `new Date(…)` (ES §21.4.2): no args → now; one number → that time
    /// value; one string → Date.parse (ISO subset); 2+ args → UTC components.
    fn vm_construct_date(&mut self, argv: &[Value]) -> Result<Value, String> {
        let t=match argv.len(){
            0=>date::now(),
            1=>match &argv[0]{
                Value::String(s)=>date::date_parse(s),
                Value::Utf16String(u)=>String::from_utf16(u).map_or(f64::NAN,|s|date::date_parse(&s)),
                Value::Object(o) if shape_name_of(&self.heap,*o).as_deref()==Some("Date")=>
                    heap_get(&self.heap,*o)?.fields.first().and_then(|v|crate::vm::helpers::as_f64(v).ok()).unwrap_or(f64::NAN),
                other=>crate::vm::helpers::as_f64(other)?,
            },
            _=>{
                let nums=argv.iter().take(7).map(crate::vm::helpers::as_f64).collect::<Result<Vec<_>,_>>()?;
                date::components(&nums)
            }
        };
        let shape = self.heap.create_shape(
            "Date".into(),
            vec!["«t»".into()],
            vec![],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let proto = self.builtin_proto_for("Date");
        let obj = self.heap.allocate(shape, 1);
        {
            let h = heap_get_mut(&mut self.heap, obj)?;
            h.fields[0] = Value::Number(time_clip(t));
            set_proto_link(h, Some(proto));
        }
        Ok(Value::Object(obj))
    }

    /// `Date.now()` (ES §21.4.3.1): the current time in ms since the epoch.
    /// Same host clock as the zero-argument constructor, so `Date.now()` and
    /// `new Date().getTime()` agree.
    pub(crate) fn vm_date_now(&mut self)->f64{date::now()}
    pub(crate) fn vm_date_utc(&mut self,argv:&[Value])->f64{
        let nums=argv.iter().take(7).map(|v|crate::vm::helpers::as_f64(v).unwrap_or(f64::NAN)).collect::<Vec<_>>();
        date::components(&nums)
    }

    /// `Date.prototype.<m>` (ES §21.4.4): the getters, the `set*` mutators
    /// and the string formatters, all in the host timezone (UTC). The time
    /// value lives in field 0 of the "Date"-shaped receiver.
    pub(crate) fn vm_date_setter_complete(&mut self,o:ObjectRef,m:&str,snapshot:f64,nums:&[f64])->Result<Value,String>{
        let Some(next)=date::setter_result(snapshot,m,nums)?else{
            return Ok(crate::vm::helpers::num_value(f64::NAN));
        };
        let h=heap_get_mut(&mut self.heap,o)?;
        let Some(slot)=h.fields.first_mut() else{return Err("TypeError: invalid Date internal slot".into());};
        *slot=Value::Number(next);
        Ok(crate::vm::helpers::num_value(next))
    }

    pub(crate) fn vm_date_method(
        &mut self,
        receiver: Value,
        m: &str,
        argv: &[Value],
    ) -> Result<Value, String> {
        let Value::Object(o) = receiver else {
            return Err("TypeError: incompatible Date receiver".into());
        };
        if shape_name_of(&self.heap, o).as_deref() != Some("Date") {
            return Err("TypeError: incompatible Date receiver".into());
        }
        // ES §21.4.4.30/.31/.32 step 1 is `thisTimeValue(this)`, which throws
        // for anything without a [[DateValue]] internal slot. A Proxy whose
        // target is a Date has none (node throws here too), and the VM's
        // transparent proxy shape would otherwise let the formatters read the
        // target's slot. Checked on the three locale names only, so the
        // getters and setters keep their path unchanged.
        if matches!(m,"toLocaleString"|"toLocaleDateString"|"toLocaleTimeString")
            && self.vm_is_proxy(&Value::Object(o))
        {
            return Err("TypeError: incompatible Date receiver".into());
        }
        // The time value lives in field 0. `num_value` stores integral
        // values as `Int`/`Float` and non-integral ones as `Number`, so all
        // three numeric variants must be read back (a setter writes through
        // `num_value`, and `getTime` must see what it wrote).
        let t = match heap_get(&self.heap, o)?.fields.first() {
            Some(Value::Number(n)) | Some(Value::Float(n)) => *n,
            Some(Value::Int(n)) => *n as f64,
            _ => f64::NAN,
        };
        if m == "toJSON" {
            // ES §21.4.4.37: a non-finite time value serializes to null.
            if !t.is_finite() {
                return Ok(Value::Null);
            }
            return Ok(Value::String(date_to_iso_string(t)?.into()));
        }
        if m.starts_with("set"){
            let n=date::setter_arity(m);
            let mut args=Vec::with_capacity(n);
            for i in 0..argv.len().max(1).min(n){
                args.push(crate::vm::helpers::as_f64(argv.get(i).unwrap_or(&Value::Undefined))?);
            }
            return self.vm_date_setter_complete(o,m,t,&args);
        }
        match m{
            // ES §21.4.4.30/.31/.32. The three locale-sensitive formatters are
            // ONE `%DateTimeFormat%` construction that differs only in which
            // field groups are required:
            //   toLocaleString     — date + time (defaults `yMd` + `jms`)
            //   toLocaleDateString — date only   (defaults `yMd`)
            //   toLocaleTimeString — time only   (defaults `jms`)
            // `date_locale_format` owns that construction on the shared
            // `Intl.DateTimeFormat` pipeline (same CLDR data, `locales`,
            // `options`, `timeZone`, `hour12`/`hourCycle`, `dateStyle`/
            // `timeStyle`, and the `TypeError` for a style that contradicts
            // the required field group). It also owns the `Invalid Date`
            // early exit, which ES places BEFORE the formatter is
            // constructed — so `new Date(NaN).toLocaleString("?")` returns
            // "Invalid Date" instead of throwing on the bad locale tag.
            "toLocaleString"=>self.date_locale_format(t,argv,"all"),
            "toLocaleDateString"=>self.date_locale_format(t,argv,"date"),
            "toLocaleTimeString"=>self.date_locale_format(t,argv,"time"),
            _=>{
                // The canonical algorithms return an ECMAScript Number.
                // Retain the VM's existing i32-specialized representation for
                // observable integer getters instead of forcing boxed f64
                // operations on every subsequent arithmetic instruction.
                let value=date::getter(t,m)?;
                Ok(match value{
                    Value::Number(n)=>crate::vm::helpers::num_value(n),
                    other=>other,
                })
            },
        }
    }

    // ------------------------------------------------------------------
    // Map / Set (ES §24.2 / §24.3). Entries live in the `«entries»` field
    // the constructor installed: an array of `[key, value]` pair arrays
    // (Set stores `[v, v]`), in insertion order — that array alone defines
    // iteration order and `size`. Membership is answered from the `«indexId»`
    // key index (see `MapKeyIndex`) when it is provably complete, and by a
    // linear SameValueZero scan otherwise, so both tiers agree on key
    // identity and the index can only ever change speed.
    // ------------------------------------------------------------------

    /// SameValueZero (ES §7.2.11): like `same_value` but `+0` and `-0` are
    /// the same key. This is the key-identity relation Map/Set use, so
    /// `m.set(-0, 1); m.get(0)` finds the entry (and `NaN` keys work).
    fn same_value_zero(&self, a: &Value, b: &Value) -> bool {
        crate::runtime::coercion::numeric_same_value(a,b,true)
            .unwrap_or_else(||crate::vm::helpers::same_value_heap(&self.heap,a,b))
    }

    /// SameValueZero with the object-identity arm resolved first.
    ///
    /// `same_value_heap` resolves both operands through the heap before it can
    /// compare two handlers, so a scan over object keys paid two
    /// `bigint_digits` shape lookups per entry. Two `Value::Object`s with the
    /// SAME handle are the same object and therefore SameValueZero — decidably
    /// so without touching the heap. Every other pair (including two distinct
    /// BigInt wrappers, which compare by digits) keeps the exact relation.
    #[inline]
    fn key_matches(&self, stored: &Value, probe: &Value) -> bool {
        if map_identity_mode() != 0 {
            if let (Value::Object(a), Value::Object(b)) = (stored, probe) {
                if a.0 == b.0 {
                    return true;
                }
            }
        }
        self.same_value_zero(stored, probe)
    }

    /// The live `«entries»` array of a Map/Set receiver.
    pub(crate) fn can_be_held_weakly(&self,key:&Value)->bool{
        match key{
            Value::Object(_)=>crate::vm::helpers::bigint_digits(&self.heap,key).is_none(),
            Value::Symbol(id)=>!self.symbol_registry.is_registered(*id),
            Value::Closure{..}|Value::BuiltinMethod{..}=>true,
            _=>false,
        }
    }

    /// The native collection brand of `o` (`"Map"`, `"Set"`, `"WeakMap"`,
    /// `"WeakSet"`), or `None` when `o` is not a native collection.
    ///
    /// The brand lives in the object's own `«collectionKind»` field, and
    /// `vm_construct_map_set` builds every collection with that field in slot 2
    /// of a shape NAMED after the kind. Both facts are checked here before the
    /// answer is returned, so this is not a weaker test than the scan it
    /// short-circuits — it is the same test with the slot known:
    ///
    ///   * the shape name must be one of the four kinds,
    ///   * field 2 must literally be `«collectionKind»`, and
    ///   * its value must be the String equal to that shape name.
    ///
    /// Anything else (a guest object that happens to have a `«collectionKind»`
    /// field, a collection shape from another engine, an object whose slot 2
    /// was overwritten) takes the original field-name scan below, so the
    /// answer is identical for every reachable object. MEASURED: this runs
    /// three times per `Set.prototype.has` (`ops_async` brand test →
    /// `vm_set_method` → `map_entries`), and the scan was 4% of the program.
    pub(crate) fn collection_kind(&self,o:ObjectRef)->Option<&str>{
        let h=heap_get(&self.heap,o).ok()?;
        let shape=self.heap.get_shape(h.shape_id)?;
        if let Some(kind)=match shape.name.as_str(){
            k @ ("Map"|"Set"|"WeakMap"|"WeakSet")=>Some(k),
            _=>None,
        }{
            if shape.field_names.get(2).map(|n|n.as_str())==Some("«collectionKind»"){
                if let Some(Value::String(s))=h.fields.get(2){
                    if s.as_str()==kind{
                        return Some(kind);
                    }
                }
            }
        }
        let i=shape.field_names.iter().position(|n|n=="«collectionKind»")?;
        match h.fields.get(i)?{Value::String(s)=>Some(s),_=>None}
    }

    fn map_entries(&self, o: ObjectRef) -> Result<ObjectRef, String> {
        if self.collection_kind(o).is_none(){return Err("TypeError: incompatible Map/Set receiver".into());}
        match heap_get(&self.heap, o)?.fields.first() {
            Some(Value::Object(e)) => Ok(*e),
            _ => Err("TypeError: incompatible Map/Set receiver".into()),
        }
    }

    /// [`Self::map_entries`] plus the collection's `«indexId»`, resolved from
    /// ONE object read. The brand test and both slots are read from the same
    /// `HeapObject`, which is what the `has`/`get`/`set`/`add`/`delete` paths
    /// need anyway; asking for them separately cost an extra `heap_get` (and a
    /// second brand test) per lookup.
    #[inline]
    fn map_entries_indexed(&self, o: ObjectRef) -> Result<(ObjectRef, u64), String> {
        let (_, e, id) = self.collection_state(o)?;
        Ok((e, id))
    }

    /// Brand, `«entries»` array and `«indexId»` of a collection receiver, all
    /// from one object read. `Err` is the `TypeError` every `Map`/`Set` method
    /// raises for an incompatible receiver.
    ///
    /// One pass is enough for the whole method: the brand decides `weak`, the
    /// entries array is the source of truth for order/size, and the id is what
    /// the key index is cached under. Reading them separately made `has` walk
    /// the receiver three times (`ops_async` brand check, `vm_set_method`,
    /// `map_entries`).
    fn collection_state(&self, o: ObjectRef) -> Result<(&str, ObjectRef, u64), String> {
        let kind = self
            .collection_kind(o)
            .ok_or_else(|| "TypeError: incompatible Map/Set receiver".to_string())?;
        let h = heap_get(&self.heap, o)?;
        let Some(Value::Object(e)) = h.fields.first() else {
            return Err("TypeError: incompatible Map/Set receiver".into());
        };
        let id = match h.fields.get(3) {
            Some(Value::Float(f)) if *f > 0.0 => *f as u64,
            Some(Value::Int(i)) if *i > 0 => *i as u64,
            _ => 0,
        };
        Ok((kind, *e, id))
    }

    /// Index of the entry whose key is SameValueZero-equal to `k`, if any.
    ///
    /// O(1) expected for a hashable key on a Map/Set/WeakMap/WeakSet whose
    /// index is complete; object keys get an identity-hint bucket on top of
    /// that, and the linear SameValueZero scan stays the correctness floor for
    /// keys whose equality needs the heap (BigInt digits, bound methods) and
    /// for any state where the index cannot be proven to describe the current
    /// entries array.
    ///
    /// A weak collection's index is additionally gated on
    /// [`weak_storage_epoch`]: the ephemeron sweep removes dead entries by
    /// tombstoning them in place, which no length check can detect.
    fn map_find(&mut self, o: ObjectRef, k: &Value, weak: bool) -> Result<Option<usize>, String> {
        let (e, id) = self.map_entries_indexed(o)?;
        self.map_find_in(o, e, id, k, weak)
    }

    /// [`Self::map_find`] for a caller that has already resolved the receiver's
    /// entries array and `«indexId»` (one object read instead of three).
    fn map_find_in(
        &mut self,
        o: ObjectRef,
        e: ObjectRef,
        id: u64,
        k: &Value,
        weak: bool,
    ) -> Result<Option<usize>, String> {
        if map_index_enabled() {
            let len = heap_get(&self.heap, e)?.fields.len();
            if len >= MAP_INDEX_MIN_ENTRIES && len <= u32::MAX as usize {
                // Two key classes reach the index. `coll_hash_heap` proves
                // SameValueZero-consistency for primitives AND for objects
                // (identity hash), so its MISS is authoritative: an equal
                // entry always hashes the same and therefore sits in this
                // bucket. The object-handle hint does NOT have that property
                // (distinct BigInt wrappers equate, handles can be recycled
                // and a dead handle has no identity hash at all), so an
                // identity MISS falls through to the exact scan below; only
                // its HITs are taken (and re-confirmed).
                //
                // A weak collection's keys are objects, non-registered
                // symbols and closure/builtin-method identities — all hashable
                // exactly, and the entry whose hash would collide is by
                // construction of the same class, so the same completeness
                // argument holds once the epoch says the index is current.
                let exact = crate::vm::ops_set_algebra::coll_hash_heap(&self.heap, k);
                let hint = match exact {
                    Some(h) => Some(h),
                    None if map_identity_mode() >= 2 => object_key_hash(k),
                    None => None,
                };
                if let Some(h) = hint {
                    match self.map_index_probe_id(id, e, len, h, k, weak)? {
                        MapProbe::Hit(i) => return Ok(Some(i)),
                        MapProbe::Miss if exact.is_some() => return Ok(None),
                        MapProbe::Miss => {}
                        MapProbe::NoIndex => {
                            // The rebuild attaches a FRESH id, so the second
                            // probe must use the id it returns — probing again
                            // under the stale one would always answer
                            // `NoIndex` and fall through to a linear scan on
                            // every lookup that followed a rebuild.
                            let id = self.map_index_build(o, e, len, weak)?;
                            match self.map_index_probe_id(id, e, len, h, k, weak)? {
                                MapProbe::Hit(i) => return Ok(Some(i)),
                                MapProbe::Miss if exact.is_some() => return Ok(None),
                                MapProbe::Miss | MapProbe::NoIndex => {}
                            }
                        }
                    }
                }
            }
        }
        let fields = &heap_get(&self.heap, e)?.fields;
        for (i, item) in fields.iter().enumerate() {
            if let Value::Object(p) = item {
                if let Some(ek) = heap_get(&self.heap, *p)?.fields.first() {
                    if self.key_matches(ek, k) {
                        return Ok(Some(i));
                    }
                }
            }
        }
        Ok(None)
    }

    /// `«indexId»` of a collection object: `0` when it carries no index.
    #[inline]
    fn collection_index_id(&self, o: ObjectRef) -> u64 {
        let Ok(h) = heap_get(&self.heap, o) else { return 0 };
        match h.fields.get(3) {
            Some(Value::Float(f)) if *f > 0.0 => *f as u64,
            Some(Value::Int(i)) if *i > 0 => *i as u64,
            _ => 0,
        }
    }

    /// Attach `id` to `o`'s `«indexId»` slot. A collection whose shape has no
    /// such slot (never one built by the VM) simply keeps the linear path.
    fn collection_set_index_id(&mut self, o: ObjectRef, id: u64) {
        if let Ok(h) = heap_get_mut(&mut self.heap, o) {
            if let Some(slot) = h.fields.get_mut(3) {
                *slot = Value::Float(id as f64);
            }
        }
    }

    /// One index probe for `k` (hash `h`) against `e`'s first `len` entries,
    /// resolving `«indexId»` from `o` first.
    ///
    /// `Miss` is only ever returned for an index that is proven complete for
    /// this exact entries array (same id, same length, and — for a weak
    /// collection — the same weak-storage generation) *and* was built or
    /// extended over every entry in it. Whether that proves the key absent
    /// depends on how `h` was derived — `coll_hash` yes, the object identity
    /// hint no; see [`MapProbe::Miss`].
    ///
    /// The engine's own paths resolve the id once (see `collection_state`) and
    /// call [`Self::map_index_probe_id`] directly, so this convenience form is
    /// only reached from the tests that probe an index by hand.
    #[cfg(test)]
    fn map_index_probe(
        &self,
        o: ObjectRef,
        e: ObjectRef,
        len: usize,
        h: u64,
        k: &Value,
        weak: bool,
    ) -> Result<MapProbe, String> {
        self.map_index_probe_id(self.collection_index_id(o), e, len, h, k, weak)
    }

    /// [`Self::map_index_probe`] for a caller that already read `«indexId»`.
    /// `id == 0` (no index attached) is the `NoIndex` answer.
    fn map_index_probe_id(
        &self,
        id: u64,
        e: ObjectRef,
        len: usize,
        h: u64,
        k: &Value,
        weak: bool,
    ) -> Result<MapProbe, String> {
        if id == 0 {
            return Ok(MapProbe::NoIndex);
        }
        let epoch = if weak { weak_storage_epoch() } else { 0 };
        // The entries array is read once for the whole walk: a bucket chain of
        // `n` candidates used to re-resolve it `n` times.
        let fields = &heap_get(&self.heap, e)?.fields;
        MAP_INDEXES.with(|cell| {
            let cache = cell.borrow();
            let Some(entry) = cache.get(id) else { return Ok(MapProbe::NoIndex) };
            if entry.len != len {
                return Ok(MapProbe::NoIndex);
            }
            // A weak collection's entries can be edited by the collector
            // without changing the array length (the ephemeron sweep tombstones
            // dead entries in place), so the index is only trusted while it
            // postdates the latest sweep. Older → rebuild from the live array.
            if weak && entry.epoch != epoch {
                return Ok(MapProbe::NoIndex);
            }
            let mut cursor = entry.idx.bucket(h);
            while let Some((eh, pos, next)) = entry.idx.slot(cursor) {
                cursor = next;
                // Bucket neighbours only share the low hash bits: confirm the
                // full hash, then the full SameValueZero relation.
                if eh != h {
                    continue;
                }
                let pair = match fields.get(pos as usize) {
                    Some(Value::Object(p)) => *p,
                    _ => continue,
                };
                let Some(ek) = heap_get(&self.heap, pair)?.fields.first() else { continue };
                if self.key_matches(ek, k) {
                    return Ok(MapProbe::Hit(pos as usize));
                }
            }
            Ok(MapProbe::Miss)
        })
    }

    /// Build the bucket index over `e`'s current entries and attach it to `o`
    /// under a fresh id, which is returned. A pure function of the entries
    /// array, so rebuilding is always sound. Primitive keys are bucketed under
    /// their exact `coll_hash`; object keys are bucketed under their handle
    /// identity as a HINT whose misses are never authoritative (a key with
    /// neither hash is simply left out and stays reachable through the linear
    /// scan). A weak collection also stamps the current
    /// [`weak_storage_epoch`], so the collector's next sweep invalidates this
    /// table.
    fn map_index_build(
        &mut self,
        o: ObjectRef,
        e: ObjectRef,
        len: usize,
        weak: bool,
    ) -> Result<u64, String> {
        let mut idx = MapKeyIndex::with_capacity(len);
        for pos in 0..len {
            let pair = match heap_get(&self.heap, e)?.fields.get(pos) {
                Some(Value::Object(p)) => *p,
                _ => continue,
            };
            let Some(key) = heap_get(&self.heap, pair)?.fields.first().cloned() else { continue };
            let hash = match crate::vm::ops_set_algebra::coll_hash_heap(&self.heap, &key) {
                Some(h) => Some(h),
                // Object keys bucket under their handle identity so a lookup
                // can start from a bucket instead of scanning. Their misses
                // are never authoritative (see `map_find`), so a recycled
                // handle or a digits-equal BigInt pair can only cost time.
                None if map_identity_mode() >= 2 => object_key_hash(&key),
                None => None,
            };
            if let Some(h) = hash {
                idx.insert(h, pos as u32);
            }
        }
        // Release the index this collection carried before: the rebuild
        // happens exactly when the old one stopped describing the entries
        // (a length change or, for a weak collection, a sweep), and leaving it
        // in the cache would keep a dead position table alive under an id no
        // collection points at any more.
        let previous = self.collection_index_id(o);
        let id = MAP_INDEX_NEXT_ID.with(|c| {
            let v = c.get();
            c.set(v.wrapping_add(1).max(1));
            v
        });
        MAP_INDEXES.with(|cell| {
            let mut guard = cell.borrow_mut();
            if previous != 0 {
                guard.remove(previous);
            }
            guard.install(id, len, idx, if weak { weak_storage_epoch() } else { 0 });
        });
        self.collection_set_index_id(o, id);
        Ok(id)
    }

    /// Bucket hint to record for a key that is about to be appended: the exact
    /// `coll_hash_heap` when the key has one, else (mode ≥ 2) the object-handle
    /// hint. Recording the hint keeps an incremental append indexed without a
    /// rebuild; a key with neither hint simply leaves the index one entry
    /// short, which the length check repairs on the next lookup.
    #[inline]
    fn map_insert_hint(&self, k: &Value) -> Option<u64> {
        crate::vm::ops_set_algebra::coll_hash_heap(&self.heap, k).or_else(|| {
            if map_identity_mode() >= 2 {
                object_key_hash(k)
            } else {
                None
            }
        })
    }

    /// Extend an already-trusted index after the append at `pos`. A miss (no
    /// index, stale length, unhashable key) leaves it alone: the length check
    /// on the next lookup rebuilds instead.
    fn map_index_note_append(&self, o: ObjectRef, pos: usize, hash: Option<u64>, weak: bool) {
        let Some(h) = hash else { return };
        if pos > u32::MAX as usize {
            return;
        }
        let id = self.collection_index_id(o);
        if id == 0 {
            return;
        }
        let epoch = if weak { weak_storage_epoch() } else { 0 };
        MAP_INDEXES.with(|cell| {
            let mut guard = cell.borrow_mut();
            let cache = &mut *guard;
            let Some(entry) = cache.get_mut(id) else { return };
            if entry.len != pos {
                return;
            }
            if weak && entry.epoch != epoch {
                return;
            }
            entry.idx.insert(h, pos as u32);
            entry.len = pos + 1;
        });
    }

    /// Forget entries position `pos` after `delete` tombstoned it.
    ///
    /// The slot is UNLINKED, not just counted: leaving it in the chain makes
    /// every later probe of that key walk one more dead slot, so a
    /// `delete`/`add` cycle over a fixed key set degrades the index to a
    /// linear scan of the cycle count (measured: 87.9% of an 80 000-cycle
    /// program in `map_index_probe`, cost growing with N). Unlinking keeps the
    /// chain exactly the live-key set, and the entries array keeps its length
    /// (a tombstone) and its order, so `entry.len` stays accurate and the next
    /// append still extends the index.
    ///
    /// `hint` is the same hash the append recorded for this key. When the
    /// bucket cannot be located (a key whose hint changed class — a BigInt
    /// wrapper compared through the linear scan, say) the index is simply
    /// dropped; it rebuilds from the live array on the next lookup, which is
    /// always sound.
    fn map_index_note_delete(&self, o: ObjectRef, pos: usize, hint: Option<u64>, weak: bool) {
        let id = self.collection_index_id(o);
        if id == 0 {
            return;
        }
        let epoch = if weak { weak_storage_epoch() } else { 0 };
        MAP_INDEXES.with(|cell| {
            let mut guard = cell.borrow_mut();
            let cache = &mut *guard;
            // The slot is unlinked first, then the dead-slot budget is
            // checked; the index is dropped outside the entry borrow.
            let drop_index = {
                let Some(entry) = cache.get_mut(id) else { return };
                if weak && entry.epoch != epoch {
                    return;
                }
                let unlinked = pos <= u32::MAX as usize
                    && hint.is_some_and(|h| entry.idx.unlink(h, pos as u32));
                if !unlinked {
                    // The position is not in the chain under this hint. The
                    // probe would still skip the tombstone, so this can only be
                    // a stale slot: drop the index and let the next lookup
                    // rebuild from the live array.
                    true
                } else {
                    entry.dead += 1;
                    entry.dead > entry.len.max(8)
                }
            };
            if drop_index {
                cache.remove(id);
            }
        });
    }

    /// Drop any index for `o`: its positions no longer describe the live entry
    /// set (`clear`). The next lookup rebuilds under a fresh id.
    fn map_index_drop(&self, o: ObjectRef) {
        let id = self.collection_index_id(o);
        if id == 0 {
            return;
        }
        MAP_INDEXES.with(|cell| cell.borrow_mut().remove(id));
    }

    /// `Map.prototype.size` / `Set.prototype.size` (ES §24.2.3.7 /
    /// §24.3.3.6): the number of live entries.
    pub(crate) fn vm_map_size(&self, o: ObjectRef) -> Result<Value, String> {
        self.map_entries(o)?;
        heap_get(&self.heap,o)?.fields.get(1).cloned()
            .ok_or_else(||"TypeError: missing collection size".into())
    }

    pub(crate) fn collection_size_getter(&self,method:&str,receiver:&Value)->Result<Value,String>{
        let kind=if method=="MapProto.get size"{"Map"}else{"Set"};
        match receiver{
            Value::Object(o) if self.collection_kind(*o)==Some(kind)=>self.vm_map_size(*o),
            _=>Err("TypeError: incompatible collection size receiver".into()),
        }
    }

    fn collection_change_size(&mut self,o:ObjectRef,delta:i64)->Result<(),String>{
        let size=crate::vm::helpers::as_f64(&self.vm_map_size(o)?)? as i64;
        heap_get_mut(&mut self.heap,o)?.fields[1]=crate::vm::helpers::int_or_float(size+delta);
        Ok(())
    }

    /// Resume the reference collection iteration algorithm after a guest
    /// call. Re-read the live entries on every iteration (never snapshot).
    pub(crate) fn resume_collection_callback(&mut self,module:&BytecodeModule,mut state:CollectionCallback,value:Value)
        ->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        if let CollectionCallback::ArrayCopyWithin(state)=state{
            return self.resume_array_copywithin(module,state,value);
        }
        if let CollectionCallback::ArrayMutation(state)=state{
            // One observable internal-method step of an Array mutator over a
            // Proxy-observable receiver: the value is the `get`/`has`/`set`/
            // `deleteProperty` answer that step was waiting for.
            return self.resume_array_mutation(module,state,value);
        }
        if let CollectionCallback::ArraySlice(state)=state{
            return self.resume_array_slice(module,state,value);
        }
        if let CollectionCallback::ArrayJoin(state)=state{
            return self.resume_array_join(module,state,value);
        }
        if let CollectionCallback::ArraySort(state)=state{
            return self.resume_array_sort(module,state,value);
        }
        if let CollectionCallback::ArraySearch(state)=state{
            return self.resume_array_search(module,state,value);
        }
        if let CollectionCallback::ArrayForEach(state)=state{
            let native_home=state.native_realm;
            let resumed=self.resume_array_foreach(module,state,value);
            return match (native_home,resumed){
                (Some(realm),Err(e)) if crate::vm::helpers::js_exception(&e).is_some()=>{
                    let (kind,message)=crate::vm::helpers::js_exception(&e).unwrap();
                    Ok(BuiltinOutcome::Raise(self.vm_make_error_for_realm(realm,kind,message)?))
                }
                (_,other)=>other,
            };
        }
        if let CollectionCallback::IteratorWork(s)=state{
            // A guest callback can return normally, after which the builtin
            // itself detects an invalid result (e.g. concat.next() returning
            // null, or a coercion/type error in the resumed phase). That
            // failure has no parked IteratorWork left for unwind() to see.
            // Mark its originating helper completed before propagating the
            // error; otherwise subsequent .next()/.return() report a bogus
            // "iterator helper is already running" forever.
            let helper=s.helper.clone();
            let result=self.vm_iterator_drive(module,s,Some(value));
            if matches!(result,Err(_)|Ok(BuiltinOutcome::Raise(_))) {
                if let Some(Value::Object(o))=helper {
                    if let Ok(h)=crate::vm::helpers::heap_get_mut(&mut self.heap,o){
                        if h.fields.len()>5 {h.fields[5]=Value::Number(2.);}
                    }
                }
            }
            return result;
        }
        if let CollectionCallback::SetAlgebra(s)=state{
            return self.vm_set_algebra_drive(module,s,Some(value));
        }
        if let CollectionCallback::IteratorConcat(s)=state{
            return self.vm_iterator_concat_start_drive(module,s,Some(value));
        }
        if let CollectionCallback::Zip(s)=state{
            return self.vm_zip_drive(module,s,Some(value));
        }
        if let CollectionCallback::GroupBy(s)=state{
            return self.vm_map_group_by_drive(module,s,Some(value));
        }
        if let CollectionCallback::CollectionCtor(s)=state{
            return self.vm_collection_ctor_drive(module,s,Some(value));
        }
        if let CollectionCallback::ArrayIterStep(s)=state{
            // One `ArrayIterator.next` step over a Proxy: the value is the
            // `get` trap (or forwarded `[[Get]]`) answer that step was waiting
            // for, and the step now finishes or parks on its next read.
            return self.array_iter_step_drive(module,s,Some(value));
        }
        if let CollectionCallback::IteratorFrom{original,iter,phase}=state{
            return self.vm_iterator_from_resume(module,original,iter,phase,value);
        }
        if let CollectionCallback::ComputedInsert{receiver,key}=state{
            self.vm_map_method(receiver,"set",&[key,value.clone()])?;
            return Ok(BuiltinOutcome::Direct(value));
        }
        loop{
            let CollectionCallback::ForEach{receiver,callback,this_arg,cursor}=&mut state else{
                return Err("invalid foreach continuation".into());
            };
            let Value::Object(o)=*receiver else{return Err("invalid collection continuation".into());};
            let e=self.map_entries(o)?;
            let fields=&heap_get(&self.heap,e)?.fields;
            let Some(i)=crate::runtime::collections::next_live_index(fields,*cursor) else{
                return Ok(BuiltinOutcome::Direct(Value::Undefined));
            };
            let Value::Object(pair)=fields[i] else{return Err("invalid collection entry".into());};
            let f=&heap_get(&self.heap,pair)?.fields;
            let key=f.first().cloned().ok_or("missing collection key")?;
            let value=f.get(1).cloned().ok_or("missing collection value")?;
            let args=vec![value,key,receiver.clone()];
            *cursor=i+1;
            let callback=callback.clone();
            let this_arg=this_arg.clone();
            self.frames.last_mut().ok_or("missing collection caller")?.pending_collection.push(state);
            match self.call_function_value(module,callback,this_arg,args)?{
                BuiltinOutcome::Pushed=>return Ok(BuiltinOutcome::Pushed),
                BuiltinOutcome::Raise(v)=>return Ok(BuiltinOutcome::Raise(v)),
                BuiltinOutcome::Direct(_)=>{
                    state=self.frames.last_mut().and_then(|f|f.pending_collection.pop())
                        .ok_or("missing collection callback continuation")?;
                }
            }
        }
    }

    pub(crate) fn vm_collection_computed_insert(&mut self,module:&BytecodeModule,receiver:Value,key:Value,callback:Value)
        ->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        let Value::Object(o)=receiver else{return Err("TypeError: incompatible Map receiver".into());};
        let key=crate::runtime::collections::normalize_key(key);
        let weak=self.collection_kind(o)==Some("WeakMap");
        if weak && !self.can_be_held_weakly(&key){
            return Err("TypeError: Invalid value used in weak map".into());
        }
        if let Some(i)=self.map_find(o,&key,weak)?{
            let e=self.map_entries(o)?;
            let Value::Object(pair)=heap_get(&self.heap,e)?.fields[i] else{return Err("invalid collection entry".into());};
            return Ok(BuiltinOutcome::Direct(heap_get(&self.heap,pair)?.fields[1].clone()));
        }
        self.frames.last_mut().ok_or("missing computed insert caller")?.pending_collection
            .push(CollectionCallback::ComputedInsert{receiver,key:key.clone()});
        match self.call_function_value(module,callback,Value::Undefined,vec![key])?{
            BuiltinOutcome::Direct(v)=>{
                let state=self.frames.last_mut().and_then(|f|f.pending_collection.pop()).ok_or("missing computed insert continuation")?;
                self.resume_collection_callback(module,state,v)
            }
            other=>Ok(other),
        }
    }

    /// Release the key/value `Value`s held by the engine-private `[key, value]`
    /// pair at entries position `pos`, then tombstone that position.
    ///
    /// A pair is created only by `vm_map_method`/`vm_set_method` (`set`/`add`)
    /// and is reachable only through its `«entries»` slot: iterators and
    /// `forEach` read the pair's fields and hand out fresh values/copies, never
    /// the pair object itself, and `«entries»` is a hidden `«…»` field that no
    /// guest property operation can name. Once the slot is tombstoned nothing
    /// can observe the pair again, so clearing its fields drops any
    /// `Value::String` buffer / `Value::Object` reference immediately instead
    /// of retaining the whole history of deleted entries until the next GC
    /// (GC is not triggered by string bytes, so a delete-heavy loop over large
    /// keys otherwise grows without bound). `TdzSentinel` is the same
    /// non-value marker the entries slot itself uses; an already-tombstoned
    /// (or non-pair) slot is left alone.
    fn release_collection_pair(&mut self, e: ObjectRef, pos: usize) -> Result<(), String> {
        let pair = match heap_get(&self.heap, e)?.fields.get(pos) {
            Some(Value::Object(p)) => Some(*p),
            _ => None,
        };
        if let Some(slot) = heap_get_mut(&mut self.heap, e)?.fields.get_mut(pos) {
            *slot = Value::TdzSentinel;
        }
        if let Some(p) = pair {
            if let Ok(h) = heap_get_mut(&mut self.heap, p) {
                h.fields.fill(Value::TdzSentinel);
            }
        }
        Ok(())
    }

    /// `clear()` for a Map/Set entries array: tombstone every slot and release
    /// each engine-private pair's fields exactly as [`Self::release_collection_pair`]
    /// does for a single `delete`. Positions and array length are unchanged,
    /// so live iterators keep their exact cursor semantics.
    fn clear_collection_entries(&mut self, e: ObjectRef) -> Result<(), String> {
        let len = heap_get(&self.heap, e)?.fields.len();
        for pos in 0..len {
            self.release_collection_pair(e, pos)?;
        }
        Ok(())
    }

    /// `Map.prototype.<m>` / `WeakMap.prototype.<m>`.
    pub(crate) fn vm_map_method(
        &mut self,
        receiver: Value,
        m: &str,
        argv: &[Value],
    ) -> Result<Value, String> {
        let Value::Object(o) = receiver else {
            return Err("TypeError: incompatible Map receiver".into());
        };
        let (kind, e, id) = self.collection_state(o)?;
        let weak = kind=="WeakMap";
        if weak && matches!(m,"get"|"has"|"delete") && !self.can_be_held_weakly(argv.first().unwrap_or(&Value::Undefined)){
            return Ok(if m=="get"{Value::Undefined}else{Value::Bool(false)});
        }
        match m {
            "set" => {
                let k = crate::runtime::collections::normalize_key(argv.first().cloned().unwrap_or(Value::Undefined));
                if weak && !self.can_be_held_weakly(&k) {
                    return Err("TypeError: Invalid value used in weak map".into());
                }
                let v = argv.get(1).cloned().unwrap_or(Value::Undefined);
                let key_hash = self.map_insert_hint(&k);
                if let Some(i) = self.map_find_in(o, e, id, &k, weak)? {
                    let pair = match heap_get(&self.heap, e)?.fields[i].clone() {
                        Value::Object(p) => p,
                        _ => return Err("TypeError: corrupt Map entry".into()),
                    };
                    if let Some(slot) = heap_get_mut(&mut self.heap, pair)?.fields.get_mut(1) {
                        *slot = v;
                    }
                } else {
                    let pair = self.vm_construct_array(&[k, v])?;
                    let pos = heap_get(&self.heap, e)?.fields.len();
                    heap_get_mut(&mut self.heap,e)?.fields.push(pair);
                    self.map_index_note_append(o, pos, key_hash, weak);
                    self.collection_change_size(o,1)?;
                }
                Ok(receiver)
            }
            "getOrInsert" => {
                let key=crate::runtime::collections::normalize_key(argv.first().cloned().unwrap_or(Value::Undefined));
                if weak && !self.can_be_held_weakly(&key){return Err("TypeError: Invalid value used in weak map".into());}
                if let Some(i)=self.map_find_in(o, e, id, &key, weak)?{
                    let Value::Object(pair)=heap_get(&self.heap,e)?.fields[i] else{
                        return Err("TypeError: corrupt Map entry".into());
                    };
                    return Ok(heap_get(&self.heap,pair)?.fields.get(1).cloned().unwrap_or(Value::Undefined));
                }
                let value=argv.get(1).cloned().unwrap_or(Value::Undefined);
                self.vm_map_method(receiver,"set",&[key,value.clone()])?;
                Ok(value)
            }
            "get" => {
                let k = argv.first().cloned().unwrap_or(Value::Undefined);
                match self.map_find_in(o, e, id, &k, weak)? {
                    Some(i) => {
                        let pair = match heap_get(&self.heap, e)?.fields[i].clone() {
                            Value::Object(p) => p,
                            _ => return Err("TypeError: corrupt Map entry".into()),
                        };
                        Ok(heap_get(&self.heap, pair)?
                            .fields
                            .get(1)
                            .cloned()
                            .unwrap_or(Value::Undefined))
                    }
                    None => Ok(Value::Undefined),
                }
            }
            "has" => {
                let k = argv.first().cloned().unwrap_or(Value::Undefined);
                Ok(Value::Bool(self.map_find_in(o, e, id, &k, weak)?.is_some()))
            }
            "delete" => {
                let k = argv.first().cloned().unwrap_or(Value::Undefined);
                let hint = self.map_insert_hint(&k);
                match self.map_find_in(o, e, id, &k, weak)? {
                    Some(i) => {
                        self.release_collection_pair(e, i)?;
                        self.map_index_note_delete(o, i, hint, weak);
                        self.collection_change_size(o,-1)?;
                        Ok(Value::Bool(true))
                    }
                    None => Ok(Value::Bool(false)),
                }
            }
            "clear" => {
                if weak {
                    return Err("TypeError: WeakMap.prototype.clear is not a function".into());
                }
                self.clear_collection_entries(e)?;
                heap_get_mut(&mut self.heap,o)?.fields[1]=Value::Int(0);
                self.map_index_drop(o);
                Ok(Value::Undefined)
            }
            "keys" | "values" | "entries" => {
                if weak {
                    return Err(format!(
                        "TypeError: WeakMap.prototype.{m} is not a function"
                    ));
                }
                let kind = match m {
                    "keys" => "keys",
                    "values" => "values",
                    _ => "entries",
                };
                Ok(self.make_map_iterator(receiver.clone(), kind))
            }
            other => Err(format!("TypeError: unknown Map method: {other}")),
        }
    }

    /// `Set.prototype.<m>` / `WeakSet.prototype.<m>`.
    pub(crate) fn vm_set_method(
        &mut self,
        receiver: Value,
        m: &str,
        argv: &[Value],
    ) -> Result<Value, String> {
        let Value::Object(o) = receiver else {
            return Err("TypeError: incompatible Set receiver".into());
        };
        if matches!(m,"union"|"intersection"|"difference"|"symmetricDifference"|
            "isSubsetOf"|"isSupersetOf"|"isDisjointFrom"){
            if self.collection_kind(o)!=Some("Set"){return Err("TypeError: invalid Set receiver".into());}
            return self.vm_set_algebra(o,m,argv.first().cloned().unwrap_or(Value::Undefined));
        }
        let (kind, e, id) = self.collection_state(o)?;
        let weak = kind=="WeakSet";
        if weak && matches!(m,"has"|"delete") && !self.can_be_held_weakly(argv.first().unwrap_or(&Value::Undefined)){
            return Ok(Value::Bool(false));
        }
        match m {
            "add" => {
                let v = crate::runtime::collections::normalize_key(argv.first().cloned().unwrap_or(Value::Undefined));
                if weak && !self.can_be_held_weakly(&v) {
                    return Err("TypeError: Invalid value used in weak set".into());
                }
                let key_hash = self.map_insert_hint(&v);
                if self.map_find_in(o, e, id, &v, weak)?.is_none() {
                    let pair = self.vm_construct_array(&[v.clone(), v])?;
                    let pos = heap_get(&self.heap, e)?.fields.len();
                    heap_get_mut(&mut self.heap,e)?.fields.push(pair);
                    self.map_index_note_append(o, pos, key_hash, weak);
                    self.collection_change_size(o,1)?;
                }
                Ok(receiver)
            }
            "has" => {
                let v = argv.first().cloned().unwrap_or(Value::Undefined);
                Ok(Value::Bool(self.map_find_in(o, e, id, &v, weak)?.is_some()))
            }
            "delete" => {
                let v = argv.first().cloned().unwrap_or(Value::Undefined);
                let hint = self.map_insert_hint(&v);
                match self.map_find_in(o, e, id, &v, weak)? {
                    Some(i) => {
                        self.release_collection_pair(e, i)?;
                        self.map_index_note_delete(o, i, hint, weak);
                        self.collection_change_size(o,-1)?;
                        Ok(Value::Bool(true))
                    }
                    None => Ok(Value::Bool(false)),
                }
            }
            "clear" => {
                if weak {
                    return Err("TypeError: WeakSet.prototype.clear is not a function".into());
                }
                self.clear_collection_entries(e)?;
                heap_get_mut(&mut self.heap,o)?.fields[1]=Value::Int(0);
                self.map_index_drop(o);
                Ok(Value::Undefined)
            }
            "keys" | "values" => {
                if weak {
                    return Err(format!(
                        "TypeError: WeakSet.prototype.{m} is not a function"
                    ));
                }
                Ok(self.make_map_iterator(receiver.clone(), "values"))
            }
            "entries" => {
                if weak {
                    return Err("TypeError: WeakSet.prototype.entries is not a function".into());
                }
                Ok(self.make_map_iterator(receiver.clone(), "entries"))
            }
            other => Err(format!("TypeError: unknown Set method: {other}")),
        }
    }

    /// Set methods: the native-Set/GetSetRecord subset. The receiver is read
    /// via its internal [[SetData]] rather than its public iterator. Only a
    /// *pristine native Set* is admitted as the set-like argument here:
    /// arbitrary has/keys callbacks need the VM's suspended guest-call path
    /// and MUST NOT be emulated by a snapshot or the reference interpreter.
    fn vm_set_algebra(&mut self, receiver:ObjectRef, op:&str, other:Value)->Result<Value,String>{
        use crate::vm::ops_classes::PropOutcome;
        let Value::Object(other_o)=other.clone() else{
            return Err("TypeError: GetSetRecord requires an object".into());
        };
        if self.collection_kind(other_o)!=Some("Set")||self.vm_is_proxy(&other){
            return Err("TypeError: Set-like callback continuation not implemented".into());
        }
        let size=self.vm_get_prop_or_accessor(other.clone(),Value::String("size".into()))?;
        let size_ok=match size {
            PropOutcome::Getter(Value::BuiltinMethod{method,..},_) if method=="SetProto.get size"=>true,
            // The accessor dispatcher may resolve an intrinsic getter
            // immediately. Require consistency with the native internal
            // collection size; a custom size affecting branching is not
            // silently approximated by the internal slot.
            PropOutcome::Value(v) => {
                let n=crate::vm::helpers::as_f64(&v).unwrap_or(f64::NAN);
                n.is_finite()&&n>=0.&&n==self.vm_set_snapshot(other_o)?.len() as f64
            }
            _=>false,
        };
        if !size_ok {return Err("TypeError: custom Set-like size needs guest continuation".into());}
        let has=self.vm_get_prop(other.clone(),Value::String("has".into()))?;
        let keys=self.vm_get_prop(other.clone(),Value::String("keys".into()))?;
        if !matches!(has,Value::BuiltinMethod{method,..} if method=="SetProto.has")||
           !matches!(keys,Value::BuiltinMethod{method,..} if method=="SetProto.values"){
            return Err("TypeError: custom Set-like methods need guest continuation".into());
        }
        let own=self.vm_set_snapshot(receiver)?;
        let theirs=self.vm_set_snapshot(other_o)?;
        let contains=|xs:&[Value],x:&Value| xs.iter().any(|v|crate::runtime::coercion::numeric_same_value(v,x,true)
            .unwrap_or_else(||crate::vm::helpers::same_value_heap(&self.heap,v,x)));
        let mut result=Vec::new();
        let yes=match op{
            "isSubsetOf"=>{
                if own.len()>theirs.len(){false}else{own.iter().all(|x|contains(&theirs,x))}
            }
            "isSupersetOf"=>{
                if own.len()<theirs.len(){false}else{theirs.iter().all(|x|contains(&own,x))}
            }
            "isDisjointFrom"=>{
                if own.len()<=theirs.len(){
                    !own.iter().any(|x|contains(&theirs,x))
                }else{!theirs.iter().any(|x|contains(&own,x))}
            }
            "union"=>{result=own.clone();for x in &theirs{if !contains(&result,x){result.push(x.clone())}}false}
            "intersection"=>{
                if own.len()<=theirs.len(){for x in &own{if contains(&theirs,x){result.push(x.clone())}}}
                else{for x in &theirs{if contains(&own,x){result.push(x.clone())}}}
                false
            }
            "difference"=>{for x in &own{if !contains(&theirs,x){result.push(x.clone())}}false}
            "symmetricDifference"=>{
                result=own.clone();
                for x in &theirs{
                    if let Some(i)=result.iter().position(|a|self.same_value_zero(a,x)){result.remove(i);}
                    else{result.push(x.clone());}
                }
                false
            }
            _=>return Err("invalid Set algebra method".into())
        };
        if matches!(op,"isSubsetOf"|"isSupersetOf"|"isDisjointFrom"){return Ok(Value::Bool(yes));}
        let new_set=self.vm_construct_map_set("Set",&[])?;
        for item in result {self.vm_set_method(new_set.clone(),"add",&[item])?;}
        Ok(new_set)
    }

    pub(crate) fn vm_set_snapshot(&self,o:ObjectRef)->Result<Vec<Value>,String>{
        let entries=self.map_entries(o)?;
        let mut result=Vec::new();
        for slot in &heap_get(&self.heap,entries)?.fields {
            if let Value::Object(pair)=slot {
                let value=heap_get(&self.heap,*pair)?.fields.first().cloned()
                    .ok_or("TypeError: invalid Set entry")?;
                result.push(value);
            }
        }
        Ok(result)
    }

    /// Map/Set iterator object: shape "MapIterator" (Set reuses it), fields
    /// [«target», «pos», «kind»] where kind is "keys" | "values" | "entries".
    /// Set's "keys" and "values" are the same sequence, so both map to
    /// "values" here.
    pub(crate) fn make_map_iterator(&mut self, target: Value, kind: &str) -> Value {
        let brand=if matches!(&target,Value::Object(o) if self.collection_kind(*o)==Some("Set")){"SetIterator"}else{"MapIterator"};
        let proto=self.builtin_proto_for(brand);
        let shape = self.heap.create_shape(
            brand.into(),
            vec!["«target»".into(), "«pos»".into(), "«kind»".into(),"«collectionIteratorBrand»".into()],
            vec![
                crate::vm::helpers::dynamic_field_type();
                4
            ],
            0,
            crate::vm::helpers::object_elem_kind(),
        );
        let obj = self.heap.allocate(shape, 4);
        {
            let h = heap_get_mut(&mut self.heap, obj).expect("fresh object in range");
            h.fields[0] = target;
            h.fields[1] = Value::Number(0.0);
            h.fields[2] = Value::String(kind.to_string().into());
            h.fields[3] = Value::String(brand.into());
            set_proto_link(h,Some(proto));
        }
        Value::Object(obj)
    }

    pub(crate) fn collection_iterator_brand(&self,o:ObjectRef)->Option<&str>{
        let h=heap_get(&self.heap,o).ok()?;
        let shape=self.heap.get_shape(h.shape_id)?;
        let i=shape.field_names.iter().position(|n|n=="«collectionIteratorBrand»")?;
        match h.fields.get(i)?{Value::String(s)=>Some(s),_=>None}
    }

    /// `MapIterator.next` — one live step over the target's entries.
    pub(crate) fn vm_map_iterator_next(&mut self, o: ObjectRef) -> Result<Value, String> {
        let (target, pos, kind) = {
            let h = heap_get(&self.heap, o)?;
            let pos = match h.fields.get(1) {
                Some(Value::Number(p)) => *p as usize,
                Some(Value::Int(i)) => *i as usize,
                _ => 0,
            };
            let kind = match h.fields.get(2) {
                Some(Value::String(s)) => s.clone(),
                _ => "entries".to_string().into(),
            };
            (h.fields.first().cloned().unwrap_or(Value::Undefined), pos, kind)
        };
        let (value,done,next_pos)=match target{
            Value::Object(t)=>{
                let e=self.map_entries(t)?;
                let slots=&heap_get(&self.heap,e)?.fields;
                if let Some(i)=crate::runtime::collections::next_live_index(slots,pos){
                    let Value::Object(p)=slots[i] else{return Err("TypeError: corrupt collection entry".into());};
                    let f=&heap_get(&self.heap,p)?.fields;
                    let k=f.first().cloned().unwrap_or(Value::Undefined);
                    let v=f.get(1).cloned().unwrap_or(Value::Undefined);
                    let out=match kind.as_str(){
                        "keys"=>k,
                        "values"=>v,
                        _=>self.vm_construct_array(&[k,v])?,
                    };
                    (out,false,i+1)
                }else{(Value::Undefined,true,pos)}
            }
            _=>(Value::Undefined,true,pos),
        };
        {
            let h=heap_get_mut(&mut self.heap,o)?;
            h.fields[1]=Value::Number(next_pos as f64);
            if done{h.fields[0]=Value::Undefined;}
        }
        self.make_iter_result(value, done)
    }

    pub(crate) fn vm_regexp_exec(&mut self,receiver:Value,input:Value)->Result<Value,String>{
        let Value::Object(o)=receiver else{return Err("TypeError: RegExp.exec requires object".into());};
        if shape_name_of(&self.heap,o).as_deref()!=Some("RegExp"){
            return Err("TypeError: RegExp.exec requires RegExp receiver".into());
        }
        // The subject's code units and the widened view the matcher consumes
        // are hoisted out of the per-match loop: a global `replace` with a
        // function replacer, `@@split` and a hand-written `while (re.exec(s))`
        // all call this once per match on the same subject, and re-encoding it
        // (plus rebuilding the whole `u32` view inside `find_utf16`) made every
        // such loop quadratic in the subject length.
        let (text,view,input_value)=match input{
            Value::String(s)=>{let (u,v)=regexp_subject_units_str(&s);(u,v,Value::String(s))}
            Value::Utf16String(u)=>{let (a,b)=regexp_subject_units_utf16(&u);(a,b,Value::Utf16String(u))}
            Value::Symbol(_)=>return Err("TypeError: Cannot convert Symbol to string".into()),
            v if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some()=>{
                let s=crate::vm::helpers::bigint_digits(&self.heap,&v).unwrap().to_owned();
                let (a,b)=regexp_subject_units_owned(s.encode_utf16().collect());
                (a,b,Value::String(s.into()))
            }
            Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}=>
                return Err("TypeError: RegExp.exec input requires string coercion continuation".into()),
            v=>{let s=self.render_val(&v);
                let (a,b)=regexp_subject_units_owned(s.encode_utf16().collect());
                (a,b,Value::String(s.into()))}
        };
        let (pat,flags,last)={
            let h=heap_get(&self.heap,o)?;
            let pat=match h.fields.first(){
                Some(Value::String(s))=>s.clone(),
                Some(Value::Utf16String(u))=>String::from_utf16_lossy(u).into(),
                _=>String::new().into()
            };
            let fl=match h.fields.get(1){Some(Value::String(s))=>s.clone(),_=>String::new().into()};
            let li=h.fields.get(2).cloned().unwrap_or(Value::Number(0.0));
            (pat,fl,li)
        };
        // Reuse the interned program when the object carries one (every
        // RegExp built by the constructor/`compile` does). Falling back to
        // compilation here is what made `split`, which calls `exec` once per
        // input position, re-parse the pattern at every position.
        let rx=match self.regexp_slots.get(&o.0).cloned(){
            Some(rx)=>rx,
            None=>crate::runtime::regexp::Regex::compile_shared(&pat,&flags)?,
        };
        let advancing=flags.contains('g')||flags.contains('y');
        let start=if advancing{
            let n=crate::runtime::coercion::primitive_to_number(&last)
                .ok_or("TypeError: RegExp lastIndex requires coercion continuation")??;
            if n.is_nan()||n<=0.0{0}else{n.floor().min(9007199254740991.0) as usize}
        }else{0};
        if start>text.len(){
            if advancing{heap_get_mut(&mut self.heap,o)?.fields[2]=Value::Number(0.0);}
            return Ok(Value::Null);
        }
        let mut caps=Vec::new();
        let Some(m)=rx.find_view_into(text.as_slice(),view.as_slice(),start,flags.contains('y'),&mut caps)? else{
            if advancing{heap_get_mut(&mut self.heap,o)?.fields[2]=Value::Number(0.0);}
            return Ok(Value::Null);
        };
        if advancing{heap_get_mut(&mut self.heap,o)?.fields[2]=Value::Number(m.end as f64);}
        // Annex B legacy statics (`$_`, `$&`, `` $` ``, `$'`) carry the subject
        // and the last match. The subject is stored as an `Rc<Vec<u16>>` shared
        // with the identity-keyed subject cache, so reuse is an O(1)
        // allocation-identity test (`Rc::ptr_eq`) instead of an O(len) unit
        // compare. `Rc` contents are immutable, so the same allocation is
        // exactly these code units; a guest write to `RegExp.input` (or a match
        // on a different subject) installs a different allocation, so a stale
        // or guest-written state is never mistaken for this subject.
        if self.legacy_regexp_state.holds(&text){
            self.legacy_regexp_state.update_match(m.start,m.end,&m.groups);
        }else{
            self.legacy_regexp_state.install(&text,m.start,m.end,&m.groups);
        }
        let elems=m.groups.iter().map(|g|g.map(|(a,b)|Value::from_utf16_units(text.as_slice()[a..b].to_vec())).unwrap_or(Value::Undefined)).collect::<Vec<_>>();
        let out=self.vm_construct_array(&elems)?;
        self.vm_set_prop(out.clone(),Value::String("index".into()),Value::Number(m.start as f64))?;
        self.vm_set_prop(out.clone(),Value::String("input".into()),input_value)?;
        let named=crate::runtime::regexp_results::named_ranges(&m);
        let groups=if named.is_empty(){Value::Undefined}else{
            let g=self.vm_new_object()?;
            for (name,range) in named{
                let v=range.map(|(a,b)|Value::from_utf16_units(text.as_slice()[a..b].to_vec())).unwrap_or(Value::Undefined);
                self.vm_set_prop(g.clone(),Value::String(name.into()),v)?;
            }
            g
        };
        self.vm_set_prop(out.clone(),Value::String("groups".into()),groups)?;
        if flags.contains('d'){
            let ranges=crate::runtime::regexp_results::index_ranges(&m);
            let mut vals=Vec::with_capacity(ranges.len());
            for range in ranges{
                vals.push(if let Some((a,b))=range{
                    self.vm_construct_array(&[Value::Number(a as f64),Value::Number(b as f64)])?
                }else{Value::Undefined});
            }
            let indices=self.vm_construct_array(&vals)?;
            self.vm_set_prop(out.clone(),Value::String("indices".into()),indices)?;
        }
        Ok(out)
    }

    pub(crate) fn vm_regexp_test(&mut self,receiver:Value,input:Value)->Result<Value,String>{
        let Value::Object(o)=receiver else{return Err("TypeError: RegExp.test requires object".into());};
        if shape_name_of(&self.heap,o).as_deref()!=Some("RegExp"){
            return Err("TypeError: RegExp.test requires RegExp receiver".into());
        }
        // Same hoisted subject view as `exec` (see there).
        let (text,view)=match input{
            Value::String(s)=>regexp_subject_units_str(&s),
            Value::Utf16String(u)=>regexp_subject_units_utf16(&u),
            Value::Symbol(_)=>return Err("TypeError: Cannot convert Symbol to string".into()),
            v if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some()=>
                regexp_subject_units_owned(crate::vm::helpers::bigint_digits(&self.heap,&v)
                    .unwrap().encode_utf16().collect()),
            Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}=>
                return Err("TypeError: RegExp.test input requires string coercion continuation".into()),
            v=>regexp_subject_units_owned(self.render_val(&v).encode_utf16().collect()),
        };
        let (pat,flags,last)={
            let h=heap_get(&self.heap,o)?;
            let pat=match h.fields.first(){
                Some(Value::String(s))=>s.clone(),
                Some(Value::Utf16String(u))=>String::from_utf16_lossy(u).into(),
                _=>String::new().into()
            };
            let fl=match h.fields.get(1){Some(Value::String(s))=>s.clone(),_=>String::new().into()};
            let li=h.fields.get(2).cloned().unwrap_or(Value::Number(0.0));
            (pat,fl,li)
        };
        // Same program reuse as `exec` (see there).
        let rx=match self.regexp_slots.get(&o.0).cloned(){
            Some(rx)=>rx,
            None=>crate::runtime::regexp::Regex::compile_shared(&pat,&flags)?,
        };
        let advancing=flags.contains('g')||flags.contains('y');
        let start=if advancing{
            let n=crate::runtime::coercion::primitive_to_number(&last)
                .ok_or("TypeError: RegExp lastIndex requires coercion continuation")??;
            if n.is_nan()||n<=0.0{0}else{n.floor().min(9007199254740991.0) as usize}
        }else{0};
        if start>text.len(){
            if advancing{heap_get_mut(&mut self.heap,o)?.fields[2]=Value::Number(0.0);}
            return Ok(Value::Bool(false));
        }
        let mut caps=Vec::new();
        let matched=rx.find_view_into(text.as_slice(),view.as_slice(),start,flags.contains('y'),&mut caps)?;
        if let Some(m)=matched{
            if advancing{heap_get_mut(&mut self.heap,o)?.fields[2]=Value::Number(m.end as f64);}
            // Same O(1) allocation-identity reuse rule as `exec` (see there).
            if self.legacy_regexp_state.holds(&text){
                self.legacy_regexp_state.update_match(m.start,m.end,&m.groups);
            }else{
                self.legacy_regexp_state.install(&text,m.start,m.end,&m.groups);
            }
            Ok(Value::Bool(true))
        }else{
            if advancing{heap_get_mut(&mut self.heap,o)?.fields[2]=Value::Number(0.0);}
            Ok(Value::Bool(false))
        }
    }

    pub(crate) fn vm_regexp_getter(&mut self,receiver:Value,name:&str)->Result<Value,String>{
        let Value::Object(o)=receiver else{return Err(format!("TypeError: RegExp.prototype.{name} getter called on non-object receiver"));};
        let sn=shape_name_of(&self.heap,o).unwrap_or_default();
        if sn=="RegExp"{
            let h=heap_get(&self.heap,o)?;
            let src=h.fields.first().cloned().unwrap_or(Value::String(String::new().into()));
            let flags=match h.fields.get(1){Some(Value::String(s))=>s.as_str(),_=>""};
            return crate::runtime::regexp_getters::slot_get(name,&src,flags);
        }
        if sn=="RegExpPrototype" {
            // A builtin getter is bound to its own realm's %RegExp.prototype%.
            // A foreign prototype is a DIFFERENT actual heap object and
            // must not be mistaken for the current intrinsic.
            if self.vm_realm_regexp_prototype_matches(o) {
                return crate::runtime::regexp_getters::prototype_get(name);
            }
            return Err(format!("TypeError: RegExp.prototype.{name} incompatible foreign realm prototype"));
        }
        if name!="flags"{return Err(format!("TypeError: RegExp.prototype.{name} getter called on non-RegExp object"));}
        let mut values:[Value;8]=std::array::from_fn(|_|Value::Undefined);
        for (i,(prop,_,_)) in crate::runtime::regexp_getters::FLAG_READ.iter().enumerate(){
            values[i]=self.vm_get_prop(Value::Object(o),Value::String((*prop).into()))?;
        }
        Ok(Value::String(crate::runtime::regexp_getters::flags_from_observed(&values).into()))
    }

    /// Annex B RegExp.prototype.compile, operating directly on the canonical
    /// RegExp object and compiled matcher slot. Only ordinary primitive
    /// patterns/flags and actual [[RegExpMatcher]] pattern slots are handled
    /// here. An object requiring observable guest ToString remains a clean
    /// refusal until the existing VM callback continuation can supply it.
    pub(crate) fn vm_regexp_compile_in_place(
        &mut self, receiver:Value, argv:&[Value]
    )->Result<Value,String>{
        let Value::Object(o)=receiver.clone() else {
            return Err("TypeError: RegExp.compile requires RegExp receiver".into());
        };
        if !self.regexp_slots.contains_key(&o.0)
            || shape_name_of(&self.heap,o).as_deref()!=Some("RegExp")
            || self.vm_is_proxy(&receiver)
        {
            return Err("TypeError: incompatible RegExp.compile receiver".into());
        }
        // Annex B compile is deliberately not generic to RegExp subclasses.
        // The direct RegExp prototype carries the intrinsic shape in every
        // realm, whereas a derived instance has its own class prototype.
        let proto=proto_of(heap_get(&self.heap,o)?);
        if proto.and_then(|p|shape_name_of(&self.heap,p)).as_deref()!=Some("RegExpPrototype"){
            return Err("TypeError: RegExp.compile receiver is a subclass".into());
        }
        let pattern=argv.first().cloned().unwrap_or(Value::Undefined);
        let flags=argv.get(1).cloned().unwrap_or(Value::Undefined);
        let (p,f)=if let Value::Object(input)=&pattern{
            if self.regexp_slots.contains_key(&input.0){
                if !matches!(flags,Value::Undefined){
                    return Err("TypeError: flags supplied with RegExp pattern".into());
                }
                let h=heap_get(&self.heap,*input)?;
                (h.fields.first().cloned().unwrap_or(Value::String(String::new().into())),
                 h.fields.get(1).cloned().unwrap_or(Value::String(String::new().into())))
            }else{
                return Err("RegExp.compile object pattern needs guest ToString continuation".into());
            }
        }else{(pattern,flags)};
        fn ordinary_primitive_string(v:Value)->Result<String,String>{
            match v{
                Value::Undefined=>Ok(String::new()),
                Value::String(s)=>Ok(s.to_string()),
                Value::Symbol(_)=>Err(crate::vm::helpers::SYMBOL_TO_STRING_ERROR.into()),
                Value::Utf16String(units)=>String::from_utf16(&units)
                    .map_err(|_|"RegExp.compile ill-formed UTF-16 pattern needs code-unit continuation".into()),
                Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}=>
                    Err("RegExp.compile ToString needs guest-call continuation".into()),
                other=>Ok(crate::vm::helpers::render(&other)),
            }
        }
        let pattern=ordinary_primitive_string(p)?;
        let raw_flags=ordinary_primitive_string(f)?;
        let flags=canonical_regexp_flags(&raw_flags)?;
        // Compile and validate before mutating the existing RegExp matcher.
        let compiled=crate::runtime::regexp::Regex::compile_shared(&pattern,&flags)
            .map_err(regexp_syntax_message)?;
        {
            let h=heap_get_mut(&mut self.heap,o)?;
            if h.fields.len()<3{return Err("invalid RegExp internal slots".into());}
            h.fields[0]=Value::String(pattern.into());
            h.fields[1]=Value::String(flags.into());
        }
        self.regexp_slots.insert(o.0,compiled);
        // RegExpInitialize performs Set(O,"lastIndex",0,true), respecting
        // an inherited/frozen/non-writable descriptor. Do not bypass [[Set]].
        if !self.vm_set_prop(receiver.clone(),Value::String("lastIndex".into()),Value::Number(0.0))? {
            return Err("TypeError: RegExp.compile cannot reset lastIndex".into());
        }
        Ok(receiver)
    }

    /// `RegExpInitialize`'s `ToString(P)` / `ToString(F)` on the constructor's
    /// synchronous path.
    ///
    /// The constructor runs inside `vm_construct_builtin`, which cannot
    /// suspend, so this converts exactly the values whose ToString needs no
    /// guest call: every primitive, a primitive wrapper's `[[PrimitiveValue]]`
    /// and the BigInt box. An object whose `toString`/`valueOf` is a guest
    /// closure still renders diagnostically (`[object Object]`) — its ToString
    /// needs a resumable continuation that this arm cannot create.
    ///
    /// The conversion that must never be approximated is the Symbol: ES
    /// §7.1.17 step 1 makes ToString(Symbol) a TypeError, and *both* of the
    /// constructor's arguments go through it. Rendering instead produced
    /// `new RegExp(Symbol())` → `/Symbol()/` (a silently wrong pattern, no
    /// throw) and `new RegExp('a', Symbol())` → `SyntaxError: invalid RegExp
    /// flag 'S'` (the first letter of the rendered text read as a flag). A
    /// Symbol *wrapper* takes the same path in V8 — `String(Object(Symbol()))`
    /// throws — so its `[[PrimitiveValue]]` is rejected too.
    fn vm_regexp_arg_to_string(&mut self, v: &Value) -> Result<String, String> {
        if matches!(v, Value::Symbol(_)) {
            return Err(crate::vm::helpers::SYMBOL_TO_STRING_ERROR.into());
        }
        if let Some(prim) = crate::vm::helpers::wrapper_prim(Some(&self.heap), v) {
            if matches!(prim, Value::Symbol(_)) {
                return Err(crate::vm::helpers::SYMBOL_TO_STRING_ERROR.into());
            }
            return Ok(self.render_val(&prim));
        }
        Ok(self.render_val(v))
    }

    /// `new RegExp(pattern, flags)` — shape "RegExp" with fields
    /// ["source", "flags", "lastIndex"], mirroring the reference interpreter.
    fn vm_construct_regexp(&mut self, argv: &[Value]) -> Result<Value, String> {
        let from_regexp = matches!(argv.first(), Some(Value::Object(o)) if shape_name_of(&self.heap, *o).as_deref() == Some("RegExp"));
        // IsRegExp uses @@match (unless absent) before reading source/flags.
        // For simple own-data RegExp-like objects this has no guest callback,
        // so the ordinary constructor can perform it directly. Exotic getter
        // and Proxy cases must use a suspended VM continuation, not a guessed
        // String(Object) fallback.
        let regexp_like=if from_regexp {false}
        else if let Some(arg)=argv.first(){
            if matches!(arg,Value::Object(_)) && !self.vm_is_proxy(arg){
                let sym=Value::Symbol(crate::runtime::symbol::well_known_symbol("match")
                    .ok_or("TypeError: missing Symbol.match")?);
                match self.vm_get_prop_or_accessor(arg.clone(),sym)?{
                    crate::vm::ops_classes::PropOutcome::Value(v) =>
                        !matches!(v,Value::Undefined) && crate::vm::helpers::to_boolean_heap(&self.heap,&v),
                    crate::vm::ops_classes::PropOutcome::Getter(..) =>
                        return Err("TypeError: RegExp-like @@match getter requires VM continuation".into()),
                }
            }else{false}
        }else{false};
        let get_string=|vm:&mut Self,arg:Value,key:&str|->Result<String,String>{
            let v=match vm.vm_get_prop_or_accessor(arg,Value::String(key.into()))?{
                crate::vm::ops_classes::PropOutcome::Value(v)=>v,
                crate::vm::ops_classes::PropOutcome::Getter(..)=>
                    return Err("TypeError: RegExp-like property getter requires VM continuation".into()),
            };
            match v{
                Value::Undefined=>Ok(String::new()),
                Value::String(s)=>Ok(s.to_string()),
                Value::Utf16String(u)=>String::from_utf16(&u).map_err(|_|"SyntaxError: invalid RegExp UTF-16".into()),
                Value::Int(i)=>Ok(i.to_string()),
                Value::Number(n)|Value::Float(n)=>Ok(crate::vm::helpers::render(&Value::Number(n))),
                Value::Bool(b)=>Ok(if b{"true"}else{"false"}.into()),
                Value::Null=>Ok("null".into()),
                // ES §7.1.17 step 1: ToString(Symbol) throws. The one message
                // every other ToString consumer in the engine answers.
                Value::Symbol(_)=>Err(crate::vm::helpers::SYMBOL_TO_STRING_ERROR.into()),
                _=>Err("TypeError: RegExp-like field requires VM ToPrimitive continuation".into()),
            }
        };
        let (mut pattern, mut flags) = match argv.first() {
            None | Some(Value::Undefined) => (String::new(), String::new()),
            Some(v) if regexp_like => {
                let src=get_string(self,v.clone(),"source")?;
                let fl=if argv.get(1).is_none_or(|v|matches!(v,Value::Undefined)){
                    get_string(self,v.clone(),"flags")?
                }else{String::new()};
                (src,fl)
            }
            Some(Value::Object(o)) if from_regexp => {
                let h = heap_get(&self.heap, *o)?;
                let src = match h.fields.first() {
                    Some(Value::String(s)) => s.to_string(),
                    _ => String::new().into(),
                };
                let fl = match h.fields.get(1) {
                    Some(Value::String(s)) => s.to_string(),
                    _ => String::new().into(),
                };
                (src, fl)
            }
            Some(v) => (self.vm_regexp_arg_to_string(v)?, String::new()),
        };
        if let Some(f) = argv.get(1) {
            if !matches!(f, Value::Undefined) {
                flags = canonical_regexp_flags(&self.vm_regexp_arg_to_string(f)?)?;
            }
        }
        // Compile once and attach to the same canonical RegExp object.
        // Source/flag slots remain in their existing private field representation.
        // The compiled program is shared with every other object that uses the
        // same `(source, flags)`; the object's own `lastIndex` is not.
        let compiled=crate::runtime::regexp::Regex::compile_shared(&pattern,&flags)
            .map_err(regexp_syntax_message)?;
        let shape = self.heap.create_shape(
            "RegExp".into(),
            vec!["«reSource»".into(), "«reFlags»".into(), "lastIndex".into()],
            vec![],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let proto = self.builtin_proto_for("RegExp");
        let obj = self.heap.allocate(shape, 3);
        {
            let h = heap_get_mut(&mut self.heap, obj)?;
            h.fields[0] = Value::String(pattern.into());
            h.fields[1] = Value::String(flags.into());
            h.fields[2] = Value::Number(0.0);
            set_proto_link(h, Some(proto));
        }
        self.property_attrs.insert((obj.0,"lastIndex".into()),(true,false,false));
        self.regexp_slots.insert(obj.0,compiled);
        Ok(Value::Object(obj))
    }
}

use crate::runtime::date::{self,time_clip,date_to_iso_string};
pub fn date_parse_iso_pub(s:&str)->f64{time_clip(date::date_parse(s))}

/// Canonical RegExp flags: validate, dedupe, order as "dgimsuy".
use crate::runtime::regexp_protocol::validate_flags as canonical_regexp_flags;

/// A RegExp compile diagnostic as the thrown error's text, with exactly ONE
/// `SyntaxError: ` prefix.
///
/// `Regex::compile` already prefixes every diagnostic it can answer
/// (`SyntaxError: unmatched ')'`, `SyntaxError: duplicate RegExp flag 'g'`,
/// `SyntaxError: <external parser error>`), so the old unconditional
/// `format!("SyntaxError: {e}")` produced a doubled prefix in the guest's
/// `e.message` — `SyntaxError: SyntaxError: missing )`.
fn regexp_syntax_message(e: String) -> String {
    if e.starts_with("SyntaxError: ") {
        e
    } else {
        format!("SyntaxError: {e}")
    }
}

/// Rebuild a `Value` key from a `PropKey` (for delegating to `vm_get_prop`).
fn key_value(k: &PropKey) -> Value {
    match k {
        PropKey::Name(n) => Value::String(n.clone().into()),
        PropKey::Index(i) => Value::Int(*i as i32),
    }
}

/// Re-export for the interpreter's `to_prop_key` arm (kept in helpers).
pub fn _to_prop_key(v: Value) -> Result<Value, String> {
    to_prop_key(v)
}

// ---------------------------------------------------------------------------
// RegExp subject view cache (`exec` / `test`)
// ---------------------------------------------------------------------------

/// Largest subject the cache will keep, in UTF-16 code units.
///
/// The entry holds the units (2 B/unit) and the widened `u32` view (4 B/unit)
/// of *one* subject, so a pathological multi-megabyte subject would keep a
/// second and third copy of itself alive for as long as the entry lives. Past
/// this bound `exec`/`test` materialise the units and the view per call exactly
/// as before: no extra retention, no behavioural change.
const REGEXP_SUBJECT_CACHE_MAX_UNITS: usize = 1 << 21;

/// One subject's UTF-16 code units plus the `u16 -> u32` view the matcher
/// consumes.
///
/// `str_key`/`utf16_key` are clones of the *immutable* string storage the entry
/// was built from. `SharedString`/`SharedUtf16` share their backing allocation
/// when cloned, so a hit is a single identity compare — the code units are
/// guaranteed to be the same sequence, never a guess from length or a hash.
/// Keeping the clone also pins the allocation, so a cached view can never be
/// left pointing at reused memory.
struct RegexpSubjectEntry {
    str_key: Option<crate::runtime::shared_string::SharedString>,
    utf16_key: Option<crate::runtime::shared_string::SharedUtf16>,
    units: std::rc::Rc<Vec<u16>>,
    view: std::rc::Rc<Vec<u32>>,
}

thread_local! {
    /// The most recent `exec`/`test` subject (see [`RegexpSubjectEntry`]).
    /// Never a JS value or a heap handle — only immutable string storage, the
    /// same class of data the other engine memos keep.
    static REGEXP_SUBJECT: std::cell::RefCell<Option<RegexpSubjectEntry>> =
        const { std::cell::RefCell::new(None) };
}

/// `JX_REGEXP_SUBJECT_CACHE=0` turns the hoisted subject view off, so a single
/// binary measures both arms (the `JX_INHERIT_IC` convention). Read once; the
/// hot path only touches a cached `bool`.
pub(crate) fn regexp_subject_cache_enabled() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("JX_REGEXP_SUBJECT_CACHE")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// The `u16 -> u32` widening `find_utf16_into` performs per call, built once.
fn regexp_widened_view(units: &[u16]) -> Vec<u32> {
    units.iter().map(|u| *u as u32).collect()
}

/// Units and view for a subject that cannot be identified (a coerced
/// primitive): built fresh, exactly as the uncached path did, and never stored
/// because the next call would present a different allocation anyway.
fn regexp_subject_units_owned(
    units: Vec<u16>,
) -> (std::rc::Rc<Vec<u16>>, std::rc::Rc<Vec<u32>>) {
    let view = regexp_widened_view(&units);
    (std::rc::Rc::new(units), std::rc::Rc::new(view))
}

/// Store `units` as the cached subject and hand back its units + view.
fn regexp_subject_install(
    str_key: Option<crate::runtime::shared_string::SharedString>,
    utf16_key: Option<crate::runtime::shared_string::SharedUtf16>,
    units: Vec<u16>,
) -> (std::rc::Rc<Vec<u16>>, std::rc::Rc<Vec<u32>>) {
    let view = regexp_widened_view(&units);
    let units = std::rc::Rc::new(units);
    let view = std::rc::Rc::new(view);
    if regexp_subject_cache_enabled() && units.len() <= REGEXP_SUBJECT_CACHE_MAX_UNITS {
        REGEXP_SUBJECT.with(|slot| {
            *slot.borrow_mut() = Some(RegexpSubjectEntry {
                str_key,
                utf16_key,
                units: units.clone(),
                view: view.clone(),
            })
        });
    }
    (units, view)
}

/// The subject's code units and widened view for a canonical `String`.
pub(crate) fn regexp_subject_units_str(
    s: &crate::runtime::shared_string::SharedString,
) -> (std::rc::Rc<Vec<u16>>, std::rc::Rc<Vec<u32>>) {
    if regexp_subject_cache_enabled() {
        let hit = REGEXP_SUBJECT.with(|slot| {
            let slot = slot.borrow();
            let entry = slot.as_ref()?;
            match &entry.str_key {
                Some(key) if key.is_shared_with(s) => Some((entry.units.clone(), entry.view.clone())),
                _ => None,
            }
        });
        if let Some(hit) = hit {
            return hit;
        }
    }
    // Same source of truth the uncached path used: the string's UTF-16 code
    // units. A rope flattens through its cached buffer, so this is one pass —
    // and `units()` walks the storage directly (2 B/unit) instead of
    // `encode_utf16()`, which for a `SharedString` goes through `Deref` to
    // `str` and therefore decodes UTF-8 before re-encoding. Identical sequence
    // by construction (`Storage::{Ascii,Latin1,Utf16,Rope}::unit` is exactly
    // the UTF-16 code unit; pinned by the `shared_string` tests).
    regexp_subject_install(Some(s.clone()), None, s.units().collect())
}

/// The subject's code units and widened view for an ill-formed `Utf16String`.
pub(crate) fn regexp_subject_units_utf16(
    u: &crate::runtime::shared_string::SharedUtf16,
) -> (std::rc::Rc<Vec<u16>>, std::rc::Rc<Vec<u32>>) {
    if regexp_subject_cache_enabled() {
        let hit = REGEXP_SUBJECT.with(|slot| {
            let slot = slot.borrow();
            let entry = slot.as_ref()?;
            match &entry.utf16_key {
                // Address *and* length: the entry holds the clone, so the
                // allocation cannot be reused while the entry lives.
                Some(key) if std::ptr::eq(key.as_slice(), u.as_slice()) => {
                    Some((entry.units.clone(), entry.view.clone()))
                }
                _ => None,
            }
        });
        if let Some(hit) = hit {
            return hit;
        }
    }
    regexp_subject_install(None, Some(u.clone()), u.as_slice().to_vec())
}

/// The subject's code units and widened view for an `exec`/`test`/replace-loop
/// subject value — the single entry point a matcher loop needs.
///
/// Returns `None` for anything that is not a string value (the callers raise
/// their own `InternalError`, exactly as before). For a `String`/`Utf16String`
/// this is the identity-keyed cache: the units and the `u16 -> u32` view of one
/// subject are built once and handed out as `Rc` clones for the whole loop, so
/// a global `exec`/`replace` loop stops re-widening the subject per match (the
/// quadratic-in-`len` term). The `Rc` keeps the buffers alive and the entry
/// keeps a clone of the immutable string storage, so a cached view can never
/// point at reused memory — no raw pointer is ever cached across a GC.
///
/// The view is safe to pass to
/// `crate::runtime::regexp_protocol::plan_utf16_exec_view` because both
/// buffers come from **the same** `units`: they are exactly the same length,
/// which is the only thing that plan can check. A caller must hand that plan
/// the `units` from *this* call (never a subject it re-derived itself).
// `pub(crate)` entry point: the `exec`/`test`/replace caller lands separately
// (`src/vm/ops_async.rs` is owned by another agent this wave).
#[allow(dead_code)]
pub(crate) fn regexp_subject_view(
    v: &Value,
) -> Option<(std::rc::Rc<Vec<u16>>, std::rc::Rc<Vec<u32>>)> {
    match v {
        Value::String(s) => Some(regexp_subject_units_str(s)),
        Value::Utf16String(u) => Some(regexp_subject_units_utf16(u)),
        _ => None,
    }
}

/// ToIntegerOrInfinity clamped into `0..=len` (ArrayBuffer slice bounds):
/// `undefined` takes the default, negatives count back from the end, and
/// anything past the end saturates. NaN becomes 0 as ToIntegerOrInfinity says.
fn slice_bound(
    heap:&crate::reference::interpreter::Heap,
    v:Option<&Value>,len:usize,default:usize
)->Result<usize,String>{
    let Some(v)=v else{return Ok(default)};
    if matches!(v,Value::Undefined){return Ok(default);}
    let n=match crate::runtime::coercion::primitive_to_number(v){
        Some(n)=>n.map_err(|e|e)?,
        // A BigInt bound is ToNumber's own TypeError (ES 7.1.4). It is the one
        // value the guest conversion path leaves here, because its conversion
        // can never run guest code.
        None if crate::vm::helpers::bigint_digits(heap,v).is_some()=>
            return Err("TypeError: Cannot convert a BigInt value to a number".into()),
        None=>return Err("TypeError: ArrayBuffer slice index requires observable coercion".into()),
    };
    let n=if n.is_nan(){0.0}else{n.trunc()};
    Ok(if n<0.0{(len as f64+n).max(0.0) as usize}else{(n.min(len as f64)) as usize})
}

/// Silence unused-import warning for Pc when the file grows call sites.
#[allow(unused)]
fn _pc_marker(_p: Pc) {}

#[cfg(test)]
mod regexp_subject_cache_tests {
    use super::*;
    use crate::runtime::shared_string::{SharedString, SharedUtf16};

    /// The cached view is the exact `u16 -> u32` widening of the subject's own
    /// code units, and a second call on the same immutable string storage hits
    /// the entry (same allocation) instead of rebuilding it.
    #[test]
    fn subject_view_matches_the_units_and_is_reused() {
        let text = SharedString::from("a\u{1F600}b\u{00FF}");
        let want: Vec<u16> = text.encode_utf16().collect();
        let want_view: Vec<u32> = want.iter().map(|u| *u as u32).collect();
        let (units, view) = regexp_subject_units_str(&text);
        assert_eq!(units.as_slice(), want.as_slice());
        assert_eq!(view.as_slice(), want_view.as_slice());
        let (units2, view2) = regexp_subject_units_str(&text);
        assert!(std::rc::Rc::ptr_eq(&units, &units2), "same storage must hit");
        assert!(std::rc::Rc::ptr_eq(&view, &view2), "same storage must hit");
        // A different subject replaces the entry and yields its own units.
        let other = SharedString::from("zz");
        let (units3, view3) = regexp_subject_units_str(&other);
        assert_eq!(units3.as_slice(), vec![b'z' as u16, b'z' as u16].as_slice());
        assert_eq!(view3.as_slice(), vec![b'z' as u32, b'z' as u32].as_slice());
        assert!(!std::rc::Rc::ptr_eq(&units, &units3));
    }

    /// An ill-formed `Utf16String` keeps every original code unit (including a
    /// lone surrogate) in both the units and the view.
    #[test]
    fn utf16_subject_view_keeps_lone_surrogates() {
        let text = SharedUtf16::from(vec![0xd800u16, 0x41, 0xdc00]);
        let want = vec![0xd800u16, 0x41, 0xdc00];
        let (units, view) = regexp_subject_units_utf16(&text);
        assert_eq!(units.as_slice(), want.as_slice());
        assert_eq!(view.as_slice(), want.iter().map(|u| *u as u32).collect::<Vec<_>>().as_slice());
        let (units2, _) = regexp_subject_units_utf16(&text);
        assert!(std::rc::Rc::ptr_eq(&units, &units2), "same storage must hit");
    }

    /// An unidentifiable subject (a coerced primitive) is never cached, and its
    /// view still is the exact widening.
    #[test]
    fn owned_subject_view_is_the_exact_widening() {
        let raw = vec![0x41u16, 0xd83d, 0xde00];
        let (units, view) = regexp_subject_units_owned(raw.clone());
        assert_eq!(units.as_slice(), raw.as_slice());
        assert_eq!(view.as_slice(), raw.iter().map(|u| *u as u32).collect::<Vec<_>>().as_slice());
    }

    /// The `Value` entry point a matcher loop uses: the units and the view are
    /// the subject's own UTF-16 code units for a flat string, a **rope** (which
    /// flattens through its cached buffer exactly once) and an ill-formed
    /// `Utf16String`; a non-string subject is not identified (the caller keeps
    /// its own `InternalError`), and the string forms hit the cache.
    #[test]
    fn subject_view_entry_point_handles_flat_rope_and_utf16() {
        // Flat (Latin-1 + astral: the storage promotes, the units must not).
        let flat = SharedString::from("a\u{00FF}\u{1F600}z");
        let want: Vec<u16> = flat.encode_utf16().collect();
        let (units, view) = regexp_subject_view(&Value::String(flat.clone())).expect("flat");
        assert_eq!(units.as_slice(), want.as_slice());
        assert_eq!(view.as_slice(), want.iter().map(|u| *u as u32).collect::<Vec<_>>().as_slice());
        let (units2, view2) = regexp_subject_view(&Value::String(flat)).expect("flat again");
        assert!(std::rc::Rc::ptr_eq(&units, &units2), "flat subject must hit the cache");
        assert!(std::rc::Rc::ptr_eq(&view, &view2));

        // Rope: a chain of concatenations stays lazy, and the view is still the
        // exact widening of the flattened units.
        let mut rope = SharedString::from("");
        let mut oracle = String::new();
        for i in 0..400 {
            let part = format!("{i:x}X,");
            rope = rope.concat(&SharedString::from(&part));
            oracle.push_str(&part);
        }
        let want: Vec<u16> = oracle.encode_utf16().collect();
        let (units, view) = regexp_subject_view(&Value::String(rope.clone())).expect("rope");
        assert_eq!(units.as_slice(), want.as_slice(), "rope units must be the flattened text");
        assert_eq!(view.as_slice(), want.iter().map(|u| *u as u32).collect::<Vec<_>>().as_slice());
        let (units2, _) = regexp_subject_view(&Value::String(rope)).expect("rope again");
        assert!(std::rc::Rc::ptr_eq(&units, &units2), "same rope storage must hit");

        // A well-formed `String` stored as real UTF-16 (not Latin-1): the cold
        // path's `units()` must be `encode_utf16()` item for item.
        let wide = SharedString::from_units(vec![0xd83d, 0xde00, 0x61, 0x00e9])
            .expect("well-formed UTF-16 storage");
        let want: Vec<u16> = wide.encode_utf16().collect();
        let (units, view) = regexp_subject_view(&Value::String(wide)).expect("wide");
        assert_eq!(units.as_slice(), want.as_slice(), "units() must equal encode_utf16()");
        assert_eq!(view.as_slice(), want.iter().map(|u| *u as u32).collect::<Vec<_>>().as_slice());

        // Ill-formed: lone surrogates survive verbatim in units and view.
        let raw = vec![0xd800u16, 0x58, 0xdc00, 0x58];
        let utf16 = SharedUtf16::from(raw.clone());
        let (units, view) = regexp_subject_view(&Value::Utf16String(utf16)).expect("utf16");
        assert_eq!(units.as_slice(), raw.as_slice());
        assert_eq!(view.as_slice(), raw.iter().map(|u| *u as u32).collect::<Vec<_>>().as_slice());

        // Not a string: never identified, never cached.
        for v in [Value::Int(1), Value::Number(1.5), Value::Undefined] {
            assert!(regexp_subject_view(&v).is_none());
        }
    }
}

#[cfg(test)]
mod bigint_primitive_set_tests {
    use super::*;

    /// A BigInt PRIMITIVE is a heap `Object` in this VM (shape `BigInt` with a
    /// `«digits»` first field) but a primitive in ES, so `[[Set]]` on it must
    /// never create an own property: sloppy `PutValue` is the silent no-op.
    /// The walker used to hand it to `set_prop_object`, so `var b = 1n;
    /// b.x = 1; b.x` answered 1 (node: `undefined`) and
    /// `Object.keys(Object(b))` revealed `["x"]` (node: `[]`).
    #[test]
    fn bigint_primitive_write_creates_no_own_property() {
        let mut vm = Interpreter::new();
        let big = vm.vm_make_bigint("1".into());
        assert_eq!(
            crate::vm::helpers::bigint_digits(&vm.heap, &big),
            Some("1"),
            "the fixture must be the primitive representation"
        );
        // No frame is pushed, so `cur_strict()` answers false: sloppy.
        let outcome = vm
            .vm_set_prop_or_accessor(
                big.clone(),
                Value::String("x".into()),
                Value::Int(1),
            )
            .expect("a sloppy primitive write must not throw");
        assert!(matches!(outcome, SetOutcome::Done(true)));
        assert_eq!(
            vm.vm_get_prop(big.clone(), Value::String("x".into())).unwrap(),
            Value::Undefined,
            "a BigInt primitive must not gain an own property"
        );
        // An integer key takes the same route (`b[0] = 1`).
        vm.vm_set_prop_or_accessor(big.clone(), Value::Int(0), Value::Int(1))
            .expect("a sloppy primitive element write must not throw");
        assert_eq!(
            vm.vm_get_prop(big.clone(), Value::Int(0)).unwrap(),
            Value::Undefined
        );
        // The primitive's own engine field is never overwritten either.
        vm.vm_set_prop_or_accessor(
            big.clone(),
            Value::String("«digits»".into()),
            Value::String("9".into()),
        )
        .expect("a sloppy engine-key write must not throw");
        assert_eq!(crate::vm::helpers::bigint_digits(&vm.heap, &big), Some("1"));
    }

    /// The strict wording comes from the shared helper: node names a BigInt
    /// `bigint` and quotes the stored decimal text (sign included), while
    /// every other primitive keeps its previous spelling and a heap object
    /// (which includes a `BigInt` WRAPPER, shape `BigIntObj`) still answers
    /// `None` — its writes are ordinary `[[Set]]`.
    #[test]
    fn strict_primitive_wording_includes_bigint() {
        let mut vm = Interpreter::new();
        let key = PropKey::Name("x".into());
        let big = vm.vm_make_bigint("-5".into());
        assert_eq!(
            vm.primitive_set_type_error(&big, &key).as_deref(),
            Some("TypeError: Cannot create property 'x' on bigint '-5'")
        );
        // An index key renders as its decimal text, like the other primitives.
        assert_eq!(
            vm.primitive_set_type_error(&big, &PropKey::Index(0)).as_deref(),
            Some("TypeError: Cannot create property '0' on bigint '-5'")
        );
        assert_eq!(
            vm.primitive_set_type_error(&Value::Int(5), &key).as_deref(),
            Some("TypeError: Cannot create property 'x' on number '5'")
        );
        assert_eq!(
            vm.primitive_set_type_error(&Value::Bool(true), &key).as_deref(),
            Some("TypeError: Cannot create property 'x' on boolean 'true'")
        );
        assert!(vm
            .primitive_set_type_error(&Value::String("abc".into()), &key)
            .is_some_and(|e| e.starts_with("TypeError: Cannot create property 'x' on string 'abc'")));
        assert!(vm
            .primitive_set_type_error(&Value::Symbol(1), &key)
            .is_some_and(|e| e.starts_with("TypeError: Cannot create property 'x' on symbol '")));
        // A heap object — the wrapper included — has no primitive wording.
        let plain = vm.vm_new_object().unwrap();
        assert!(vm.primitive_set_type_error(&plain, &key).is_none());
    }
}

#[cfg(test)]
mod native_species_lookup_tests {
    use super::{Interpreter, PropOutcome, PropKey, Value};

    fn ctor(name: &str) -> Value {
        Value::BuiltinMethod {
            receiver: Box::new(Value::Null),
            method: name.to_string(),
        }
    }
    fn species_symbol() -> Value {
        Value::Symbol(
            crate::runtime::symbol::well_known_symbol("species").expect("known @@species"),
        )
    }
    fn species_key() -> PropKey {
        PropKey::Name(format!(
            "@@symbol:{}",
            crate::runtime::symbol::well_known_symbol("species").unwrap()
        ))
    }

    /// A DIRECT `X[@@species]` read answers the constructor itself, exactly as
    /// the intrinsic accessor's receiver would, and stays a plain value so no
    /// consumer that only matches `PropOutcome::Value` regresses.
    #[test]
    fn direct_native_species_read_answers_the_constructor() {
        let mut vm = Interpreter::new();
        for name in [
            "Array", "Map", "Set", "ArrayBuffer", "TypedArray",
            "Uint8Array", "Int8Array", "Float64Array", "BigInt64Array",
        ] {
            let c = ctor(name);
            match vm
                .vm_get_prop_or_accessor(c.clone(), species_symbol())
                .expect("species read")
            {
                PropOutcome::Value(v) => assert_eq!(v, c, "{name} must answer itself"),
                PropOutcome::Getter(..) => {
                    panic!("{name}: a direct read must stay a plain value")
                }
            }
        }
        // %RegExp% and %Promise% answer through their own native-function
        // adapter, which hands the accessor back for the caller to invoke.
        // The effective answer is still the constructor itself.
        for name in ["RegExp", "Promise"] {
            let c = ctor(name);
            match vm
                .vm_get_prop_or_accessor(c.clone(), species_symbol())
                .expect("species read")
            {
                PropOutcome::Value(v) => assert_eq!(v, c, "{name} must answer itself"),
                PropOutcome::Getter(f, recv) => {
                    assert!(
                        Interpreter::is_intrinsic_species_getter(&f),
                        "{name}: the intrinsic accessor must be dispatched"
                    );
                    assert_eq!(recv, c, "{name}: `this` must be the constructor");
                }
            }
        }
        // A native METHOD value is not a constructor that owns `@@species`:
        // the guard rejects it from the key/method text alone.
        assert!(matches!(
            vm.vm_get_prop_or_accessor(ctor("Array.from"), species_symbol())
                .expect("method species read"),
            PropOutcome::Value(Value::Undefined)
        ));
    }

    /// `class A extends Array {}` reads the accessor INHERITED from `%Array%`
    /// and must dispatch it with `this = A` (node: `A[@@species] === A`).
    /// Every constructor family that owns a native `@@species` answers the
    /// same way, including a concrete typed-array constructor, which inherits
    /// the accessor from the abstract `%TypedArray%`.
    #[test]
    fn subclass_species_dispatches_the_inherited_accessor_with_this_subclass() {
        let mut vm = Interpreter::new();
        for (sup, getter) in [
            ("Array", "Array.get [Symbol.species]"),
            ("Map", "Map.get [Symbol.species]"),
            ("Set", "Set.get [Symbol.species]"),
            ("ArrayBuffer", "ArrayBuffer.get [Symbol.species]"),
            ("RegExp", "RegExp.get [Symbol.species]"),
            ("Promise", "Promise.get [Symbol.species]"),
            ("Uint8Array", "TypedArray.get [Symbol.species]"),
        ] {
            let class = vm.vm_new_class(ctor(sup)).expect("class extends builtin");
            match vm
                .vm_get_prop_or_accessor(class.clone(), species_symbol())
                .expect("subclass species")
            {
                PropOutcome::Getter(f, recv) => {
                    assert_eq!(recv, class, "{sup}: `this` must be the subclass");
                    assert!(
                        matches!(&f, Value::BuiltinMethod{method,..} if method==getter),
                        "{sup}: unexpected getter"
                    );
                }
                PropOutcome::Value(_) => {
                    panic!("{sup}: a subclass must dispatch the inherited accessor")
                }
            }
            // Inherited twice: the leaf still answers itself.
            let leaf = vm.vm_new_class(class).expect("nested class");
            match vm
                .vm_get_prop_or_accessor(leaf.clone(), species_symbol())
                .expect("leaf species")
            {
                PropOutcome::Getter(_, recv) => assert_eq!(recv, leaf, "{sup}: leaf receiver"),
                PropOutcome::Value(_) => panic!("{sup}: computed subclass must dispatch"),
            }
        }
    }

    /// A `@@species` the guest replaced with a DATA value is answered as that
    /// value — no getter is fabricated, and a subclass sees the replacement.
    #[test]
    fn replaced_data_species_wins_and_runs_no_getter() {
        use crate::runtime::object::PropertyDesc;
        let mut vm = Interpreter::new();
        let array = ctor("Array");
        let key = species_key();
        let storage = vm
            .native_static_storage(&array, &key)
            .expect("sidecar probe")
            .expect("sidecar");
        let d = PropertyDesc {
            value: Some(Value::Int(42)),
            writable: Some(false),
            enumerable: Some(false),
            configurable: Some(true),
            ..Default::default()
        };
        assert_eq!(
            vm.vm_apply_normalized_descriptor(
                storage,
                &crate::vm::helpers::prop_key_name(&key),
                &d
            )
            .expect("define data species"),
            Some(true)
        );
        match vm
            .vm_get_prop_or_accessor(array.clone(), species_symbol())
            .expect("species read")
        {
            PropOutcome::Value(v) => assert_eq!(v, Value::Int(42)),
            PropOutcome::Getter(..) => panic!("a data species must not run a getter"),
        }
        let class = vm.vm_new_class(array).expect("class extends Array");
        match vm
            .vm_get_prop_or_accessor(class, species_symbol())
            .expect("subclass species read")
        {
            PropOutcome::Value(v) => assert_eq!(v, Value::Int(42)),
            PropOutcome::Getter(..) => panic!("a data species must not run a getter"),
        }
    }

    /// The `in` operator must see the builtin superclass's own statics: a
    /// class's `[[Prototype]]` IS the superclass constructor, which the heap
    /// prototype link cannot express for a builtin.
    #[test]
    fn inherited_builtin_statics_are_reported_by_the_in_operator() {
        let mut vm = Interpreter::new();
        let class = vm.vm_new_class(ctor("Array")).expect("class extends Array");
        assert!(vm.vm_has_prop(class.clone(), species_symbol()).expect("has @@species"));
        assert!(vm
            .vm_has_prop(class.clone(), Value::String("from".into()))
            .expect("has from"));
        // A key no constructor owns is still absent, and the class's own
        // members are unaffected.
        assert!(!vm
            .vm_has_prop(class.clone(), Value::String("nope".into()))
            .expect("has nope"));
        assert!(!vm
            .vm_has_prop(class, Value::String("push".into()))
            .expect("has push"));
    }
}

#[cfg(test)]
mod weak_collection_key_index_tests {
    use super::*;

    /// A fresh interpreter with unrooted predecessors (so a moving collection
    /// has something to reclaim) and a rooted `WeakMap`/`WeakSet`.
    fn vm_with(name: &str) -> (Interpreter, ObjectRef) {
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        for _ in 0..3000 {
            vm.heap.allocate(shape, 1);
        }
        let Value::Object(c) = vm.vm_construct_map_set(name, &[]).expect(name) else {
            panic!("{name} constructor must answer an object")
        };
        // The interpreter cannot see this test's locals: anything that must
        // outlive a collection has to sit in a real root family.
        vm.weak_kept_alive.push(Value::Object(c));
        (vm, c)
    }

    /// Root `v` and answer its index in `weak_kept_alive`. Handles move, so
    /// every later read goes through the root, never a stale handle.
    fn root(vm: &mut Interpreter, v: ObjectRef) -> usize {
        vm.weak_kept_alive.push(Value::Object(v));
        vm.weak_kept_alive.len() - 1
    }

    /// The collection under test is always root 0.
    fn coll(vm: &Interpreter) -> ObjectRef {
        rooted(vm, 0)
    }

    fn rooted(vm: &Interpreter, slot: usize) -> ObjectRef {
        match &vm.weak_kept_alive[slot] {
            Value::Object(o) => *o,
            other => panic!("root {slot} is not an object: {other:?}"),
        }
    }

    fn get(vm: &mut Interpreter, c: ObjectRef, k: ObjectRef) -> Value {
        vm.vm_map_method(Value::Object(c), "get", &[Value::Object(k)])
            .expect("get")
    }

    fn has(vm: &mut Interpreter, c: ObjectRef, k: ObjectRef) -> bool {
        vm.vm_map_method(Value::Object(c), "has", &[Value::Object(k)])
            .expect("has")
            == Value::Bool(true)
    }

    /// `WeakSet.prototype.has` (its own entry point: `vm_map_method` is for
    /// Map-branded receivers and must never be handed a Set).
    fn set_has(vm: &mut Interpreter, s: ObjectRef, k: ObjectRef) -> bool {
        vm.vm_set_method(Value::Object(s), "has", &[Value::Object(k)])
            .expect("has")
            == Value::Bool(true)
    }

    fn size(vm: &Interpreter, c: ObjectRef) -> Value {
        vm.heap.get(c).fields[1].clone()
    }

    /// The index really is what answers a weak lookup: after a `get` the
    /// collection carries an `«indexId»`, and every live key's value agrees
    /// with the linear SameValueZero floor.
    #[test]
    fn weak_map_lookup_uses_the_index_and_answers_like_the_scan() {
        let (mut vm, wm) = vm_with("WeakMap");
        let shape = vm.object_shape();
        let mut keys = Vec::new();
        for i in 0..64i32 {
            let k = vm.heap.allocate(shape, 1);
            keys.push(root(&mut vm, k));
            vm.vm_map_method(Value::Object(wm), "set", &[Value::Object(k), Value::Int(i)])
                .expect("set");
        }
        let first = rooted(&vm, keys[0]);
        assert_eq!(get(&mut vm, wm, first), Value::Int(0));
        assert_ne!(
            vm.collection_index_id(wm),
            0,
            "a 64-entry weak map must have taken the index after one lookup"
        );
        for (i, slot) in keys.iter().enumerate() {
            let k = rooted(&vm, *slot);
            assert_eq!(get(&mut vm, wm, k), Value::Int(i as i32), "key {i}");
            assert!(has(&mut vm, wm, k), "key {i}");
        }
        let fresh = vm.heap.allocate(shape, 1);
        assert!(!has(&mut vm, wm, fresh), "an unset object key must be absent");
        assert_eq!(get(&mut vm, wm, fresh), Value::Undefined);
        // Overwriting through the index updates in place: no duplicate entry,
        // no size change, and the new value is visible afterwards.
        let k7 = rooted(&vm, keys[7]);
        vm.vm_map_method(Value::Object(wm), "set", &[Value::Object(k7), Value::Int(777)])
            .expect("overwrite");
        assert_eq!(get(&mut vm, wm, k7), Value::Int(777));
        assert_eq!(size(&vm, wm), Value::Int(64), "«size» unchanged");
    }

    /// The gate itself: a weak index built before a generation bump answers
    /// `NoIndex` (so the caller rebuilds from the live array), while the very
    /// same entries table on a `Map` keeps answering.
    #[test]
    fn a_weak_index_built_before_a_generation_bump_is_never_probed() {
        let (mut vm, wm) = vm_with("WeakMap");
        let Value::Object(map) = vm.vm_construct_map_set("Map", &[]).expect("Map") else {
            panic!("Map constructor must answer an object")
        };
        let map_slot = root(&mut vm, map);
        let shape = vm.object_shape();
        let mut last = 0usize;
        for i in 0..32i32 {
            let k = vm.heap.allocate(shape, 1);
            vm.vm_map_method(Value::Object(wm), "set", &[Value::Object(k), Value::Int(i)])
                .expect("weak set");
            vm.vm_map_method(Value::Object(map), "set", &[Value::Object(k), Value::Int(i)])
                .expect("map set");
            last = root(&mut vm, k);
        }
        let key = rooted(&vm, last);
        let map_now = rooted(&vm, map_slot);
        assert_eq!(get(&mut vm, wm, key), Value::Int(31));
        assert_eq!(get(&mut vm, map_now, key), Value::Int(31));

        let e = vm.map_entries(wm).expect("weak entries");
        let len = vm.heap.get(e).fields.len();
        let h = crate::vm::ops_set_algebra::coll_hash_heap(&vm.heap, &Value::Object(key))
            .expect("an object key has an exact identity hash");
        let probe = vm.map_index_probe(wm, e, len, h, &Value::Object(key), true).unwrap();
        assert!(
            matches!(probe, MapProbe::Hit(_)),
            "a current weak index must hit"
        );
        note_weak_storage_changed();
        let probe = vm.map_index_probe(wm, e, len, h, &Value::Object(key), true).unwrap();
        assert!(
            matches!(probe, MapProbe::NoIndex),
            "a weak index from an older generation must never be probed"
        );
        // Control: the non-weak arm is not gated on the weak generation, so a
        // `Map` pays no rebuild for a bump that cannot affect it.
        let me = vm.map_entries(map_now).expect("map entries");
        let mlen = vm.heap.get(me).fields.len();
        let probe = vm.map_index_probe(map_now, me, mlen, h, &Value::Object(key), false).unwrap();
        assert!(
            matches!(probe, MapProbe::Hit(_)),
            "a Map index must ignore the weak-storage generation"
        );
        // ... and the weak map still answers correctly after the invalidation.
        assert_eq!(get(&mut vm, wm, key), Value::Int(31));
        assert!(has(&mut vm, wm, key));
    }

    /// The GC interaction, three collections deep with interleaved inserts:
    /// every LIVE key keeps answering with its own value and every dead entry
    /// stays invisible. A stale position table would answer for a tombstoned
    /// slot (a use-after-free) or lose a live key — this test is that risk.
    #[test]
    fn live_weak_keys_answer_across_three_collections_with_interleaved_inserts() {
        let (mut vm, wm) = vm_with("WeakMap");
        let shape = vm.object_shape();
        // 40 entries so the index is in play from the very first lookup. Half
        // of them stay unrooted, so the FIRST collection has 20 dead keys.
        let mut live: Vec<(usize, i32)> = Vec::new();
        for i in 0..40i32 {
            let k = vm.heap.allocate(shape, 1);
            vm.vm_map_method(Value::Object(wm), "set", &[Value::Object(k), Value::Int(i)])
                .expect("set");
            if i % 2 == 0 {
                live.push((root(&mut vm, k), i));
            }
        }
        for round in 0..3i32 {
            // The collection MOVES under a moving GC: every round must re-read
            // its handle from the root, never reuse the pre-collection one.
            let wm_before = coll(&vm);
            // Interleaved churn: 10 keys that are dead the moment they are
            // inserted (so EVERY round has entries for the sweep), plus one
            // rooted key whose value must survive the next collection.
            for j in 0..10i32 {
                let dead = vm.heap.allocate(shape, 1);
                vm.vm_map_method(
                    Value::Object(wm_before),
                    "set",
                    &[Value::Object(dead), Value::Int(9000 + j)],
                )
                .expect("churn set");
            }
            let fresh = vm.heap.allocate(shape, 1);
            let fresh_val = 1000 + round;
            vm.vm_map_method(
                Value::Object(wm_before),
                "set",
                &[Value::Object(fresh), Value::Int(fresh_val)],
            )
            .expect("interleaved set");
            live.push((root(&mut vm, fresh), fresh_val));

            // A lookup BEFORE the collection, so an index exists and the sweep
            // is what makes it stale.
            let k0 = rooted(&vm, live[0].0);
            assert_eq!(get(&mut vm, wm_before, k0), Value::Int(0));
            let id_before = vm.collection_index_id(wm_before);
            assert_ne!(id_before, 0, "round {round}: the map must carry an index");
            let epoch_before = weak_storage_epoch();
            vm.collect_garbage(&[]);
            let wm_now = coll(&vm);
            // The sweep removed the 10 churn keys, and it must have
            // invalidated the index without changing the array length.
            assert_ne!(
                weak_storage_epoch(),
                epoch_before,
                "round {round}: a sweep that removed entries must bump the generation"
            );
            assert_eq!(
                size(&vm, wm_now),
                Value::Int(live.len() as i32),
                "round {round}: every unrooted entry must be swept, every rooted one kept"
            );
            for &(slot, val) in &live {
                let k = rooted(&vm, slot);
                assert!(has(&mut vm, wm_now, k), "round {round}: key {val} must stay live");
                assert_eq!(
                    get(&mut vm, wm_now, k),
                    Value::Int(val),
                    "round {round}: key {val} must keep its value"
                );
            }
            // The first lookup rebuilt under a fresh id: the old table named
            // tombstoned positions and was dropped.
            assert_ne!(
                vm.collection_index_id(wm_now),
                id_before,
                "round {round}: the swept index must have been replaced"
            );
            // A fresh object is still absent, and the insert lands on top of
            // the rebuilt index.
            let stranger = vm.heap.allocate(shape, 1);
            assert!(!has(&mut vm, wm_now, stranger));
        }
        // After three collections every rooted key is still there with its own
        // value.
        let wm_now = coll(&vm);
        assert_eq!(size(&vm, wm_now), Value::Int(live.len() as i32));
        for &(slot, val) in &live {
            let k = rooted(&vm, slot);
            assert_eq!(get(&mut vm, wm_now, k), Value::Int(val));
        }
        // Surgical invalidation: a collection that removes NOTHING must not
        // throw the index away (the generation is only bumped when a sweep
        // actually tombstoned an entry), so the id survives it.
        let id_kept = vm.collection_index_id(wm_now);
        let epoch_kept = weak_storage_epoch();
        vm.collect_garbage(&[]);
        assert_eq!(weak_storage_epoch(), epoch_kept, "a no-op sweep must not bump");
        assert_eq!(
            vm.collection_index_id(coll(&vm)),
            id_kept,
            "a collection that removed nothing must not discard the index"
        );
        let wm_now = coll(&vm);
        for &(slot, val) in &live {
            let k = rooted(&vm, slot);
            assert_eq!(get(&mut vm, wm_now, k), Value::Int(val), "key {val} after a no-op sweep");
        }
    }

    /// A weak key whose equality needs the heap (a bound builtin method has no
    /// exact hash) keeps the linear SameValueZero scan and is still found.
    #[test]
    fn weak_key_without_an_exact_hash_keeps_the_scan() {
        let (mut vm, wm) = vm_with("WeakMap");
        let shape = vm.object_shape();
        for i in 0..32i32 {
            let k = vm.heap.allocate(shape, 1);
            root(&mut vm, k);
            vm.vm_map_method(Value::Object(wm), "set", &[Value::Object(k), Value::Int(i)])
                .expect("set");
        }
        let method = Value::BuiltinMethod {
            receiver: Box::new(Value::Object(wm)),
            method: "MapProto.get".into(),
        };
        assert!(
            crate::vm::ops_set_algebra::coll_hash_heap(&vm.heap, &method).is_none(),
            "the fixture must be a key class the index cannot hash exactly"
        );
        assert!(vm.can_be_held_weakly(&method), "a bound method is a weak key");
        vm.vm_map_method(Value::Object(wm), "set", &[method.clone(), Value::Int(4242)])
            .expect("set method key");
        assert_eq!(
            vm.vm_map_method(Value::Object(wm), "get", &[method.clone()]).expect("get"),
            Value::Int(4242),
            "an unhashable weak key must be answered by the exact scan"
        );
        assert_eq!(
            vm.vm_map_method(Value::Object(wm), "has", &[method]).expect("has"),
            Value::Bool(true)
        );
    }

    /// `WeakSet` shares the index path: membership after a sweep, then
    /// `delete` twice (the second must never resurrect the tombstoned slot).
    #[test]
    fn weak_set_membership_survives_a_sweep() {
        let (mut vm, ws) = vm_with("WeakSet");
        let shape = vm.object_shape();
        let mut live = Vec::new();
        for _ in 0..40i32 {
            let k = vm.heap.allocate(shape, 1);
            vm.vm_set_method(Value::Object(ws), "add", &[Value::Object(k)])
                .expect("add");
            if live.len() < 10 {
                live.push(root(&mut vm, k));
            }
        }
        let first = rooted(&vm, live[0]);
        assert!(set_has(&mut vm, ws, first));
        vm.collect_garbage(&[]);
        let ws_now = coll(&vm);
        for slot in &live {
            let k = rooted(&vm, *slot);
            assert!(set_has(&mut vm, ws_now, k), "a live member must stay a member");
        }
        assert_eq!(size(&vm, ws_now), Value::Int(10), "«size» follows the sweep");
        // `delete` through the rebuilt index, then again.
        let k = rooted(&vm, live[0]);
        assert_eq!(
            vm.vm_set_method(Value::Object(ws_now), "delete", &[Value::Object(k)]).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            vm.vm_set_method(Value::Object(ws_now), "delete", &[Value::Object(k)]).unwrap(),
            Value::Bool(false)
        );
        assert!(!set_has(&mut vm, ws_now, k));
        for slot in &live[1..] {
            let k = rooted(&vm, *slot);
            assert!(set_has(&mut vm, ws_now, k));
        }
    }
}

#[cfg(test)]
mod map_set_key_index_tests {
    use super::*;

    /// A `Map`/`Set` with `n` integer keys, rooted so a collection cannot move
    /// it out from under the test.
    fn coll_with(name: &str, n: i32) -> (Interpreter, ObjectRef) {
        let mut vm = Interpreter::new();
        let Value::Object(c) = vm.vm_construct_map_set(name, &[]).expect(name) else {
            panic!("{name} constructor must answer an object")
        };
        vm.weak_kept_alive.push(Value::Object(c));
        for i in 0..n {
            if name == "Map" {
                vm.vm_map_method(Value::Object(c), "set", &[Value::Int(i), Value::Int(i * 3)])
                    .expect("set");
            } else {
                vm.vm_set_method(Value::Object(c), "add", &[Value::Int(i)]).expect("add");
            }
        }
        (vm, c)
    }

    fn map_get(vm: &mut Interpreter, m: ObjectRef, k: Value) -> Value {
        vm.vm_map_method(Value::Object(m), "get", &[k]).expect("get")
    }

    fn map_has(vm: &mut Interpreter, m: ObjectRef, k: Value) -> bool {
        vm.vm_map_method(Value::Object(m), "has", &[k]).expect("has") == Value::Bool(true)
    }

    fn map_delete(vm: &mut Interpreter, m: ObjectRef, k: Value) -> bool {
        vm.vm_map_method(Value::Object(m), "delete", &[k]).expect("delete") == Value::Bool(true)
    }

    fn set_has(vm: &mut Interpreter, s: ObjectRef, k: Value) -> bool {
        vm.vm_set_method(Value::Object(s), "has", &[k]).expect("has") == Value::Bool(true)
    }

    /// Number of slots in the bucket chain `key` hashes to, i.e. how many
    /// candidates one probe of that key must visit.
    fn chain_len(vm: &Interpreter, c: ObjectRef, key: &Value) -> usize {
        let id = vm.collection_index_id(c);
        assert_ne!(id, 0, "the collection must carry an index");
        let h = crate::vm::ops_set_algebra::coll_hash_heap(&vm.heap, key).expect("hashable key");
        MAP_INDEXES.with(|cell| {
            let cache = cell.borrow();
            let entry = cache.get(id).expect("the index must be installed");
            let mut n = 0usize;
            let mut cursor = entry.idx.bucket(h);
            while let Some((_, _, next)) = entry.idx.slot(cursor) {
                n += 1;
                cursor = next;
            }
            n
        })
    }

    /// The keys of `c`'s entries array, in array order — the insertion order
    /// `size`, iteration and `forEach` all read.
    fn entry_keys(vm: &Interpreter, c: ObjectRef) -> Vec<Value> {
        let e = vm.map_entries(c).expect("entries");
        vm.heap
            .get(e)
            .fields
            .iter()
            .filter_map(|item| match item {
                Value::Object(p) => vm.heap.get(*p).fields.first().cloned(),
                _ => None,
            })
            .collect()
    }

    /// `delete` must leave the index able to describe the array it kept: the
    /// key misses afterwards, the surviving keys still answer their own
    /// values, `size` drops by one, and a re-added key is APPENDED (ES §24.1.3
    /// insertion order) while answering its new value.
    #[test]
    fn delete_then_readd_stays_exact_and_keeps_insertion_order() {
        let (mut vm, m) = coll_with("Map", 64);
        assert_eq!(map_get(&mut vm, m, Value::Int(7)), Value::Int(21), "prime the index");
        let id = vm.collection_index_id(m);
        assert_ne!(id, 0, "a 64-entry map must be indexed");

        assert!(map_delete(&mut vm, m, Value::Int(7)));
        assert_eq!(map_get(&mut vm, m, Value::Int(7)), Value::Undefined);
        assert!(!map_has(&mut vm, m, Value::Int(7)));
        assert_eq!(vm.heap.get(m).fields[1], Value::Int(63), "size after delete");
        assert_eq!(
            vm.collection_index_id(m),
            id,
            "a delete the index can describe must not force a rebuild"
        );

        vm.vm_map_method(Value::Object(m), "set", &[Value::Int(7), Value::Int(-1)])
            .expect("re-add");
        assert_eq!(map_get(&mut vm, m, Value::Int(7)), Value::Int(-1));
        assert!(map_has(&mut vm, m, Value::Int(7)));
        assert_eq!(vm.heap.get(m).fields[1], Value::Int(64), "size after re-add");
        for i in 0..64i32 {
            let want = if i == 7 { Value::Int(-1) } else { Value::Int(i * 3) };
            assert_eq!(map_get(&mut vm, m, Value::Int(i)), want, "key {i}");
        }
        // Insertion order: the re-added key is last, every other key keeps its
        // original position.
        let keys = entry_keys(&vm, m);
        assert_eq!(keys.len(), 64, "one entry per live key");
        assert_eq!(keys[0], Value::Int(0));
        assert_eq!(keys[63], Value::Int(7), "the re-added key must be appended");
        assert!(!keys[..63].contains(&Value::Int(7)), "the tombstone must not be a key");
    }

    /// The regression this lane fixes: `delete` left the index slot in the
    /// bucket chain, so `delete`+`add` in a loop left one dead slot per cycle
    /// and every later lookup walked all of them (measured 87.9% of an
    /// 80 000-cycle program in `map_index_probe`). The chain for a key must
    /// stay at the length its live entries imply.
    #[test]
    fn delete_add_cycles_do_not_grow_the_bucket_chain() {
        let (mut vm, m) = coll_with("Map", 64);
        assert_eq!(map_get(&mut vm, m, Value::Int(3)), Value::Int(9));
        let before = chain_len(&vm, m, &Value::Int(3));
        for _ in 0..200 {
            assert!(map_delete(&mut vm, m, Value::Int(3)));
            vm.vm_map_method(Value::Object(m), "set", &[Value::Int(3), Value::Int(9)])
                .expect("re-add");
            assert_eq!(map_get(&mut vm, m, Value::Int(3)), Value::Int(9));
        }
        let after = chain_len(&vm, m, &Value::Int(3));
        // Before the fix this was ~200 (one dead slot per cycle). A rebuild or
        // a bucket-array growth may make the chain *shorter* than `before`, so
        // the invariant asserted is the one that matters: the chain length is a
        // property of the live key set, not of the cycle count.
        assert!(
            after <= 4,
            "200 delete+add cycles must not lengthen the chain ({before} → {after})"
        );
        // ... and every other key still answers exactly.
        for i in 0..64i32 {
            assert_eq!(map_get(&mut vm, m, Value::Int(i)), Value::Int(i * 3), "key {i}");
        }
    }

    /// The cache is direct-mapped by `«indexId»`, so a DIFFERENT collection can
    /// land in the same slot. That must read as "no index" (rebuild), never as
    /// this collection's positions: a wrong index could answer a false miss.
    #[test]
    fn a_cached_index_never_answers_for_another_id() {
        let (mut vm, m) = coll_with("Map", 64);
        assert_eq!(map_get(&mut vm, m, Value::Int(0)), Value::Int(0));
        let id = vm.collection_index_id(m);
        assert_ne!(id, 0);
        // Take the slot with an unrelated id, exactly as a collision would.
        let clash = id + MAP_INDEX_SLOTS as u64;
        MAP_INDEXES.with(|cell| cell.borrow_mut().install(clash, 0, MapKeyIndex::default(), 0));
        let e = vm.map_entries(m).expect("entries");
        let h = crate::vm::ops_set_algebra::coll_hash_heap(&vm.heap, &Value::Int(0)).expect("hash");
        let probe = vm.map_index_probe(m, e, 64, h, &Value::Int(0), false).expect("probe");
        assert!(
            matches!(probe, MapProbe::NoIndex),
            "a colliding id must never be read as this collection's index"
        );
        // The lookup itself is unaffected: it rebuilds and answers.
        assert_eq!(map_get(&mut vm, m, Value::Int(0)), Value::Int(0));
        assert_ne!(vm.collection_index_id(m), id, "a rebuild takes a fresh id");
    }

    /// SameValueZero is exact with the index engaged (>16 entries), for every
    /// key class and for both `has` and `get`.
    #[test]
    fn same_value_zero_is_exact_with_the_index_engaged() {
        let (mut vm, s) = coll_with("Set", 32);
        assert!(set_has(&mut vm, s, Value::Int(5)));
        assert_ne!(vm.collection_index_id(s), 0, "the index must be engaged");
        // Distinct types are distinct keys.
        assert!(!set_has(&mut vm, s, Value::String("5".into())));
        assert!(!set_has(&mut vm, s, Value::Float(5.5)));
        // NaN equals NaN (SameValueZero), and only after it is added.
        let nan = Value::Number(f64::NAN);
        assert!(!set_has(&mut vm, s, nan.clone()));
        vm.vm_set_method(Value::Object(s), "add", &[nan.clone()]).expect("add NaN");
        assert!(set_has(&mut vm, s, nan.clone()), "NaN must equal NaN");
        assert!(set_has(&mut vm, s, Value::Number(f64::NAN)), "a fresh NaN is the same key");
        // +0 and -0 are one key.
        assert!(set_has(&mut vm, s, Value::Number(0.0)));
        assert!(set_has(&mut vm, s, Value::Number(-0.0)), "-0 must equal +0");
        // Distinct objects with equal contents are distinct keys.
        let shape = vm.object_shape();
        let a = vm.heap.allocate(shape, 1);
        let b = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(a).fields[0] = Value::Int(1);
        vm.heap.get_mut(b).fields[0] = Value::Int(1);
        vm.vm_set_method(Value::Object(s), "add", &[Value::Object(a)]).expect("add a");
        assert!(set_has(&mut vm, s, Value::Object(a)));
        assert!(
            !set_has(&mut vm, s, Value::Object(b)),
            "two distinct objects with equal contents are distinct keys"
        );
        // A deleted key misses; its neighbours still answer.
        assert!(vm
            .vm_set_method(Value::Object(s), "delete", &[Value::Int(5)])
            .expect("delete")
            == Value::Bool(true));
        assert!(!set_has(&mut vm, s, Value::Int(5)), "a deleted key must miss");
        assert!(set_has(&mut vm, s, Value::Int(6)));
    }

    /// `Map.get` on a missing key answers `undefined`, a `set` overwrite
    /// answers the new value, and `Map` keys never collide with `Set` values.
    #[test]
    fn map_overwrite_and_miss_are_exact() {
        let (mut vm, m) = coll_with("Map", 32);
        assert_eq!(map_get(&mut vm, m, Value::Int(3)), Value::Int(9));
        assert_eq!(map_get(&mut vm, m, Value::Int(100)), Value::Undefined);
        vm.vm_map_method(Value::Object(m), "set", &[Value::Int(3), Value::String("x".into())])
            .expect("overwrite");
        assert_eq!(map_get(&mut vm, m, Value::Int(3)), Value::String("x".into()));
        assert_eq!(vm.heap.get(m).fields[1], Value::Int(32), "overwrite keeps the size");
        assert_eq!(entry_keys(&vm, m).len(), 32, "overwrite keeps one entry per key");
    }

    /// The brand test answers `None` for an object that is not a native
    /// collection, so no collection method can be reached through one.
    #[test]
    fn collection_kind_is_exact_for_non_collections() {
        let mut vm = Interpreter::new();
        let plain = vm.vm_new_object().expect("object");
        let Value::Object(plain_o) = plain else { panic!("object") };
        assert_eq!(vm.collection_kind(plain_o), None, "a plain object has no brand");
        let Value::Object(map) = vm.vm_construct_map_set("Map", &[]).expect("Map") else {
            panic!("Map")
        };
        assert_eq!(vm.collection_kind(map), Some("Map"));
        let Value::Object(set) = vm.vm_construct_map_set("Set", &[]).expect("Set") else {
            panic!("Set")
        };
        assert_eq!(vm.collection_kind(set), Some("Set"));
        let Value::Object(ws) = vm.vm_construct_map_set("WeakSet", &[]).expect("WeakSet") else {
            panic!("WeakSet")
        };
        assert_eq!(vm.collection_kind(ws), Some("WeakSet"));
        // The entries slot of a non-collection is never mistaken for one.
        assert!(vm.map_entries(plain_o).is_err(), "a plain object is not a collection");
    }
}

#[cfg(test)]
mod collection_pair_release_tests {
    use super::*;

    fn pair_fields(vm: &Interpreter, p: ObjectRef) -> Vec<Value> {
        vm.heap.get(p).fields.clone()
    }

    fn pair_objects(vm: &Interpreter, e: ObjectRef) -> Vec<ObjectRef> {
        vm.heap
            .get(e)
            .fields
            .iter()
            .filter_map(|v| match v {
                Value::Object(p) => Some(*p),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn map_delete_and_clear_release_private_pair_fields() {
        let mut vm = Interpreter::new();
        let Value::Object(m) = vm.vm_construct_map_set("Map", &[]).expect("Map") else {
            panic!()
        };
        vm.weak_kept_alive.push(Value::Object(m));
        for (k, v) in [(1, 10), (2, 20), (3, 30)] {
            vm.vm_map_method(Value::Object(m), "set", &[Value::Int(k), Value::Int(v)])
                .expect("set");
        }
        let e = vm.map_entries(m).expect("entries");
        let pairs = pair_objects(&vm, e);
        assert_eq!(pairs.len(), 3);
        assert_eq!(
            vm.vm_map_method(Value::Object(m), "delete", &[Value::Int(1)]).expect("delete"),
            Value::Bool(true)
        );
        assert!(pair_fields(&vm, pairs[0])
            .iter()
            .all(|v| matches!(v, Value::TdzSentinel)));
        assert_eq!(pair_fields(&vm, pairs[1]), vec![Value::Int(2), Value::Int(20)]);
        assert_eq!(
            vm.vm_map_method(Value::Object(m), "get", &[Value::Int(2)]).expect("get"),
            Value::Int(20)
        );
        assert_eq!(
            vm.vm_map_method(Value::Object(m), "clear", &[]).expect("clear"),
            Value::Undefined
        );
        for p in &pairs {
            assert!(
                pair_fields(&vm, *p).iter().all(|v| matches!(v, Value::TdzSentinel)),
                "clear must release every private pair"
            );
        }
        assert_eq!(vm.heap.get(e).fields.len(), 3, "clear tombstones in place");
        assert!(vm.heap.get(e).fields.iter().all(|v| matches!(v, Value::TdzSentinel)));
        assert_eq!(
            vm.vm_map_method(Value::Object(m), "has", &[Value::Int(2)]).expect("has"),
            Value::Bool(false)
        );
    }

    #[test]
    fn set_and_weak_delete_release_private_pair_fields() {
        let mut vm = Interpreter::new();
        let Value::Object(s) = vm.vm_construct_map_set("Set", &[]).expect("Set") else {
            panic!()
        };
        vm.weak_kept_alive.push(Value::Object(s));
        for v in [7, 8, 9] {
            vm.vm_set_method(Value::Object(s), "add", &[Value::Int(v)]).expect("add");
        }
        let e = vm.map_entries(s).expect("entries");
        let pairs = pair_objects(&vm, e);
        assert_eq!(pairs.len(), 3);
        assert_eq!(
            vm.vm_set_method(Value::Object(s), "delete", &[Value::Int(8)]).expect("delete"),
            Value::Bool(true)
        );
        assert!(pair_fields(&vm, pairs[1])
            .iter()
            .all(|v| matches!(v, Value::TdzSentinel)));
        assert_eq!(
            vm.vm_set_method(Value::Object(s), "clear", &[]).expect("clear"),
            Value::Undefined
        );
        for p in &pairs {
            assert!(pair_fields(&vm, *p).iter().all(|v| matches!(v, Value::TdzSentinel)));
        }

        let Value::Object(wm) = vm.vm_construct_map_set("WeakMap", &[]).expect("WeakMap") else {
            panic!()
        };
        vm.weak_kept_alive.push(Value::Object(wm));
        let shape = vm.object_shape();
        let key = vm.heap.allocate(shape, 1);
        vm.vm_map_method(Value::Object(wm), "set", &[Value::Object(key), Value::Int(5)])
            .expect("weak set");
        let we = vm.map_entries(wm).expect("weak entries");
        let wpairs = pair_objects(&vm, we);
        assert_eq!(wpairs.len(), 1);
        assert_eq!(
            vm.vm_map_method(Value::Object(wm), "delete", &[Value::Object(key)]).expect("weak delete"),
            Value::Bool(true)
        );
        assert!(pair_fields(&vm, wpairs[0])
            .iter()
            .all(|v| matches!(v, Value::TdzSentinel)));
    }

    #[test]
    fn special_slots_match_linear_scan_and_spread_keys() {
        let mut vm = Interpreter::new();
        let narrow: Vec<String> = vec![
            "a".into(),
            "«m»foo".into(),
            "«get»bar".into(),
            "«set»baz".into(),
            "«m»foo".into(),
        ];
        let mut wide: Vec<String> = (0..10).map(|i| format!("f{i}")).collect();
        wide.push("«m»foo".into());
        wide.push("«get»bar".into());
        wide.push("«set»baz".into());
        wide.push("«m»foo".into());
        assert!(wide.len() >= SPECIAL_SLOT_SCAN_MAX);
        for (tag, names) in [("narrow", narrow), ("wide", wide)] {
            let id = vm.heap.create_shape(
                format!("Probe{tag}"),
                names,
                vec![],
                0,
                crate::ir::types::ElemKind::PackedObject,
            );
            let shape = vm.heap.get_shape(id).expect("shape");
            for probe in ["foo", "bar", "baz", "missing"] {
                let got = compute_special_slots(shape, probe);
                let mut method = None;
                let mut getter = None;
                let mut setter = None;
                for (idx, field) in shape.field_names.iter().enumerate() {
                    if method.is_none() && slot_matches(field, METHOD_PREFIX, probe) {
                        method = Some(idx);
                    }
                    if getter.is_none() && slot_matches(field, GETTER_PREFIX, probe) {
                        getter = Some(idx);
                    }
                    if setter.is_none() && slot_matches(field, SETTER_PREFIX, probe) {
                        setter = Some(idx);
                    }
                }
                assert_eq!(got.method, method, "{tag} method for {probe}");
                assert_eq!(got.getter, getter, "{tag} getter for {probe}");
                assert_eq!(got.setter_slot, setter, "{tag} setter for {probe}");
                assert_eq!(got.setter, setter.is_some(), "{tag} setter flag for {probe}");
            }
            let long = "x".repeat(100);
            assert_eq!(compute_special_slots(shape, &long).method, None, "{tag} long miss");
            if tag == "wide" {
                assert_eq!(
                    compute_special_slots(shape, "foo").method,
                    Some(10),
                    "wide lookup returns the FIRST duplicate slot"
                );
            }
        }

        let mut seen = std::collections::HashSet::new();
        for i in 0..6000 {
            let key = format!("v{i}");
            seen.insert(special_slot_bucket(7, 1, key.as_bytes()));
        }
        assert!(
            seen.len() > 400,
            "whole-key hash must spread v0..v5999 ({} buckets)",
            seen.len()
        );
    }
}
