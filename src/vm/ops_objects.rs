// JX-VM Object Operations — Phase 2 (spec/bytecode-semantics.md §1.4)
//
// Canonical object semantics on the reference heap model: shape-based own
// properties with prototype-chain lookup, shape transitions on property add,
// and the `aux` slot as the prototype link (see vm/helpers.rs). These are the
// same helpers the IC-miss and native generic paths call (FINAL.md §3.3).
//
// No panics: every malformed input returns `Err`.

use crate::reference::interpreter::{Heap, ObjectRef, Value};
use crate::vm::helpers::{
    heap_get, heap_get_mut, obj_flags, prop_key, proto_of, set_proto_link, PropKey,
};
use crate::vm::interpreter::Interpreter;
use crate::vm::ops_classes::{
    slot_matches, GETTER_PREFIX, METHOD_PREFIX, SETTER_PREFIX,
};
use crate::vm::ops_strings::vm_str_len;

/// Wrap one ASCII byte as a single-unit string `Value`.
///
/// Equivalent to `String::from_utf16(&[b as u16])` for an ASCII byte, which
/// always validates: no UTF-16 buffer is built and no revalidation happens
/// because an ASCII byte is a valid one-unit scalar.
#[inline]
fn ascii_unit_string(b: u8) -> String {
    let mut s = String::with_capacity(1);
    s.push(b as char);
    s
}

/// The VM's encoded storage spelling of a Symbol property key, as
/// `helpers::prop_key` builds it: `@@symbol:<id>`, rendered in decimal.
///
/// Written into a caller-supplied buffer so a symbol-keyed own-data read can
/// ask the ordinary lane with exactly that name and allocate nothing. The
/// result is byte-identical to `format!("@@symbol:{id}")` for every id; see
/// `tests::encoded_symbol_key_buffer_matches_the_formatted_spelling`.
const SYMBOL_KEY_PREFIX: &[u8] = b"@@symbol:";
/// `u64::MAX` is 20 decimal digits, so this always suffices.
const SYMBOL_KEY_MAX: usize = SYMBOL_KEY_PREFIX.len() + 20;

#[inline]
fn encoded_symbol_key_name(id: u64, buf: &mut [u8; SYMBOL_KEY_MAX]) -> &str {
    buf[..SYMBOL_KEY_PREFIX.len()].copy_from_slice(SYMBOL_KEY_PREFIX);
    let mut digits = [0u8; 20];
    let mut len = 0usize;
    let mut v = id;
    loop {
        digits[len] = b'0' + (v % 10) as u8;
        v /= 10;
        len += 1;
        if v == 0 {
            break;
        }
    }
    let mut at = SYMBOL_KEY_PREFIX.len();
    while len > 0 {
        len -= 1;
        buf[at] = digits[len];
        at += 1;
    }
    // Only the ASCII prefix and ASCII digits were written, so validation
    // always succeeds; it covers <=29 bytes, and the fallback could only make
    // the caller take the unchanged generic algorithm.
    std::str::from_utf8(&buf[..at]).unwrap_or("")
}

// AGENT 2 / perf-round58: bounded two-way positive own-slot cache.
//
// The cache stores offsets, never Value, ObjectRef, HeapObject or GcHandle,
// so a moving collection cannot invalidate a cached pointer. A hit rechecks
// the LIVE shape's name at the offset. The heap owner ID prevents cached
// own-slot absences from leaking between isolates that reuse shape IDs.
// A shape's ordered field_names are immutable once interned. Caching its
// OWN missing slot says NOTHING about prototype lookup; the caller still
// walks the live prototype chain and observes accessors/traps.
//
// P0-property (2026-12-05): the entry keeps the compared key bytes INLINE
// instead of an owned `String`. A cache miss therefore no longer allocates,
// and the key test is a word-wise inline compare instead of a libc `memcmp`
// call — `String == &str` lowers to `__memcmp_avx2_movbe`, which costs more
// than the rest of the probe put together on short property names. Keys that
// do not fit inline are simply not cached: they fall through to the shape's
// own immutable field scan, which is a pure optimisation either way.
//
// Every key the VM derives for itself fits: an encoded symbol property key is
// `@@symbol:` (9 bytes) plus at most 20 decimal digits of the `u64` id, i.e. 29
// bytes, so `o[Symbol.iterator]`, `o[Symbol.species]` and friends take this
// inline cache instead of the outlined per-shape field index that a key longer
// than the buffer used to fall back to on every single access.
const OWN_KEY_INLINE: usize = 32;
/// Two-way set-associative bucket count. A power of two so the bucket index
/// is a mask.
const OWN_SLOT_BUCKETS: usize = 512;
/// Sentinel slot meaning "this immutable shape has no own field with this
/// exact key" — a proven OWN miss, never a prototype/accessor claim.
const OWN_SLOT_ABSENT: u32 = u32::MAX;

/// Largest field count served by a direct inline `field_names` scan. Small
/// shapes are the overwhelming common case; scanning a handful of names
/// inline beats a thread-local access plus any allocation. Above this the
/// immutable shape's own field index (`Shape::field_slot`) answers in O(1)
/// instead of rescanning the whole list on every inline-cache miss.
///
/// Raised from 4 to 8: the shapes the real applications actually read —
/// Richards task/scheduler records and the lowerer's lexical environments —
/// carry five to eight fields, and an inline byte compare over that many
/// names is cheaper than the thread-local probe it replaces.
const OWN_LINEAR_SCAN_MAX: usize = 8;

/// Smallest field count for which the per-shape field-hash pre-filter pays
/// for itself. Hashing the probed name costs roughly one string compare, so on
/// a one- or two-field shape it would cost more than the compares it replaces;
/// from three fields up the `u32` scan wins on both hits and misses.
const FIELD_HASH_MIN_FIELDS: usize = 3;

/// O(1) own-field slot for a wide shape, answered by the immutable shape's
/// own field index.
///
/// `Shape::field_slot` returns exactly what `field_names.iter().position()`
/// would: a wide descriptor (`>= FIELD_INDEX_MIN_FIELDS` fields) uses its
/// insertion-ordered open-addressing index, built once and cached on the
/// `Shape` itself; a narrower one uses the hash-gated scan. Because the index
/// lives on the shape, a repeated lookup never rebuilds or re-hashes the
/// field-name list, allocates nothing per field, and needs no thread-local
/// table keyed by `(heap, shape)` — the shape already knows its own slots.
///
/// The `heap` parameter is retained only so the two existing call sites stay
/// unchanged; a shape's identity is its own key.
fn shape_field_slot_indexed(
    _heap: &crate::reference::interpreter::Heap,
    shape: &crate::runtime::value::Shape,
    n: &str,
) -> Option<usize> {
    shape.field_slot(n)
}

#[derive(Clone, Copy)]
struct OwnSlotEntry {
    heap_id: u64,
    shape_id: u32,
    slot: u32,
    key_len: u32,
    key: [u8; OWN_KEY_INLINE],
}

impl OwnSlotEntry {
    #[inline]
    fn key_bytes(&self) -> &[u8] {
        &self.key[..self.key_len as usize]
    }
    /// Does this entry describe `(owner, shape, key)`? Shape descriptors are
    /// interned and immutable, so an exact triple match proves the slot (or
    /// the proven own-field absence) for the whole heap lifetime.
    #[inline]
    fn matches(&self, owner: u64, shape_id: u32, key: &[u8]) -> bool {
        self.heap_id == owner
            && self.shape_id == shape_id
            && self.key_len as usize == key.len()
            && inline_bytes_eq(self.key_bytes(), key)
    }
    #[inline]
    fn slot_of(&self) -> Option<usize> {
        if self.slot == OWN_SLOT_ABSENT {
            None
        } else {
            Some(self.slot as usize)
        }
    }
}

/// Byte equality without a libc call. Fixed-width 8-byte loads fold into a
/// single 64-bit compare each, so a short property name never reaches
/// `memcmp`; the final partial word is covered by one overlapping load.
#[inline]
pub(crate) fn inline_bytes_eq(a: &[u8], b: &[u8]) -> bool {
    let n = a.len();
    if n != b.len() {
        return false;
    }
    let mut i = 0usize;
    while i + 8 <= n {
        let x = u64::from_ne_bytes(a[i..i + 8].try_into().unwrap());
        let y = u64::from_ne_bytes(b[i..i + 8].try_into().unwrap());
        if x != y {
            return false;
        }
        i += 8;
    }
    if i < n {
        if n >= 8 {
            let x = u64::from_ne_bytes(a[n - 8..].try_into().unwrap());
            let y = u64::from_ne_bytes(b[n - 8..].try_into().unwrap());
            return x == y;
        }
        while i < n {
            if a[i] != b[i] {
                return false;
            }
            i += 1;
        }
    }
    true
}

/// `str` equality through this module's inlined word-wise compare.
///
/// Byte-identical to `runtime::value::field_name_eq` — same algorithm, byte
/// for byte — but that function is outlined at its call site, so delegating to
/// it paid a call plus a stack frame per compare. The own-field scan below
/// runs this compare on every own-data read of a shape with fewer than
/// `FIELD_HASH_MIN_FIELDS` fields, which is exactly the one-field object every
/// dynamic-key read (`o[k]`, `o[symbol]`) hits, so that call was a first-order
/// cost of the lane.
#[inline(always)]
pub(crate) fn inline_str_eq(a: &str, b: &str) -> bool {
    inline_bytes_eq(a.as_bytes(), b.as_bytes())
}

/// The `&str` name of a `PropKey`, borrowed when the key already holds one.
///
/// `prop_key_name` returns an owned `String`; every consumer below only needs
/// the bytes for the duration of the call, so a `Name` key — the dominant case
/// for a source-level property read (`s.trim`, `a.push`, `o.x`) — is borrowed
/// in place. Only an `Index` key materialises its decimal spelling, which is
/// exactly the byte string `prop_key_name` would have produced, so the two
/// forms are interchangeable at every call site.
#[inline]
pub(crate) fn key_name_ref(key: &PropKey) -> std::borrow::Cow<'_, str> {
    match key {
        PropKey::Name(n) => std::borrow::Cow::Borrowed(n.as_str()),
        PropKey::Index(i) => std::borrow::Cow::Owned(i.to_string()),
    }
}

/// Inlined `Value` clone for the hot property and call paths.
///
/// `Value::clone` is outlined because it must branch on the discriminant to
/// decide whether to allocate, and the call plus its sret copy costs more
/// than the rest of a monomorphic property access put together. Only three
/// variants own heap memory — `String`, `Utf16String` and `BuiltinMethod` —
/// so every other variant is a plain 32-byte move that needs no call.
#[inline]
pub(crate) fn clone_value(v: &Value) -> Value {
    match v {
        Value::String(_) | Value::Utf16String(_) | Value::BuiltinMethod { .. } => v.clone(),
        // Trivially copyable: the variant owns no heap resource, so a bitwise
        // copy IS the clone and the source is left completely untouched.
        other => unsafe { std::ptr::read(other as *const Value) },
    }
}

/// Does `shape` carry an own slot named `«get»<name>` or `«set»<name>`?
///
/// Answers without allocating either marker String. Both prefixes are eight
/// bytes, so the whole key is assembled in a fixed stack buffer and compared
/// as bytes; the descriptor store is the only writer of these slots and always
/// appends the guest name verbatim, so the assembled key is exactly the one a
/// `format!` would have produced.
pub(crate) fn shape_has_accessor_marker(
    heap: &crate::reference::interpreter::Heap,
    shape: &crate::runtime::value::Shape,
    name: &str,
) -> bool {
    // `«` and `»` are two-byte UTF-8 sequences, so each marker prefix is
    // 2 + 3 + 2 = 7 bytes.
    const PREFIXES: [&[u8]; 2] = [b"\xc2\xabget\xc2\xbb", b"\xc2\xabset\xc2\xbb"];
    let nb = name.as_bytes();
    // The stack buffer holds the longest prefix plus the name.
    const CAP: usize = 7 + 40;
    if nb.len() > CAP - 7 {
        return false;
    }
    let mut buf = [0u8; CAP];
    for p in PREFIXES {
        let plen = p.len();
        buf[..plen].copy_from_slice(p);
        buf[plen..plen + nb.len()].copy_from_slice(nb);
        // SAFETY: both halves are valid UTF-8 (`«`/`»` are two-byte sequences
        // and `name` is a `&str`), so their concatenation is too.
        let key = unsafe { std::str::from_utf8_unchecked(&buf[..plen + nb.len()]) };
        if cached_own_field_slot(heap, shape, key).is_some() {
            return true;
        }
    }
    false
}

/// The engine's accessor-slot prefixes (`«get»` / `«set»`, 7 UTF-8 bytes each).
const ACCESSOR_GET_MARKER: &str = "«get»";
const ACCESSOR_SET_MARKER: &str = "«set»";

/// The `@@symbol:<id>` spelling of the process-wide `@@species` identity.
///
/// `well_known_symbol` is a pure constant table, so this spelling is fixed for
/// the whole process (it is `"@@symbol:18446744073709551610"`). It used to be
/// rebuilt with `format!` on every native-constructor read, before any family
/// gate could reject the key: `<u64 as Display>::fmt` plus `format_inner` plus
/// the `String` it allocates measured 0.18 µs of a builtin static read
/// (`Array[Symbol.species]`, read internally by every `map`/`slice`/`splice`).
/// The spelling is still derived from the table, never hard-coded, so a change
/// there cannot silently desynchronise this key from the one the sidecars are
/// built with.
#[inline]
fn species_symbol_key() -> &'static str {
    static KEY: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    KEY.get_or_init(|| {
        format!(
            "@@symbol:{}",
            crate::runtime::symbol::well_known_symbol("species").expect("known @@species")
        )
    })
    .as_str()
}

/// Slot of the accessor marker `«get»<name>` / `«set»<name>` in `shape`.
///
/// Exactly the answer `shape.field_names.iter().position(|f| f ==
/// &format!("{prefix}{name}"))` gives — the prefix and the guest name are the
/// only bytes `format!` would have written, so hashing them out of a stack
/// buffer performs the same lookup with one allocation less, and in O(1) once
/// the shape's own index exists (see [`crate::runtime::value::Shape::field_slot`]).
///
/// FAIL-CLOSED: a name longer than the stack buffer takes the allocating path,
/// so the result is always the `format!` one. A caller that only needs "is
/// there any accessor marker" should use [`shape_has_accessor_marker`].
#[inline]
fn shape_marker_slot(
    shape: &crate::runtime::value::Shape,
    prefix: &str,
    name: &str,
) -> Option<usize> {
    // Longest prefix plus the longest name the stack buffer holds.
    const CAP: usize = 7 + 40;
    let nb = name.as_bytes();
    let pb = prefix.as_bytes();
    if pb.len() + nb.len() > CAP {
        return shape.field_slot(&format!("{prefix}{name}"));
    }
    let mut buf = [0u8; CAP];
    buf[..pb.len()].copy_from_slice(pb);
    buf[pb.len()..pb.len() + nb.len()].copy_from_slice(nb);
    // SAFETY: a valid UTF-8 prefix concatenated with a `&str` is valid UTF-8.
    let key = unsafe { std::str::from_utf8_unchecked(&buf[..pb.len() + nb.len()]) };
    shape.field_slot(key)
}

/// The three own slots a plain own-property descriptor can be answered from:
/// the data field `n`, and the accessor markers `«get»n` / `«set»n`.
///
/// One resolution answers all three of the linear `field_names` scans the
/// descriptor path used to run — and, crucially, it does NOT build
/// `format!("«get»{n}")` once per compared field. EVERY slot is
/// `Shape::field_slot`'s answer, which is defined to equal
/// `field_names.iter().position()` (first occurrence, byte-exact compare), so
/// substituting it can only change the cost of the lookup, never its result.
#[inline]
fn shape_own_slot_triple(
    shape: &crate::runtime::value::Shape,
    n: &str,
) -> (Option<usize>, Option<usize>, Option<usize>) {
    let data = shape.field_slot(n);
    let getter = shape_marker_slot(shape, ACCESSOR_GET_MARKER, n);
    let setter = shape_marker_slot(shape, ACCESSOR_SET_MARKER, n);
    (data, getter, setter)
}

/// The two `PropertyDescriptor` field layouts, in the order the descriptor
/// builder writes them.
pub(crate) const DATA_DESCRIPTOR_FIELDS: [&str; 4] =
    ["value", "writable", "enumerable", "configurable"];
pub(crate) const ACCESSOR_DESCRIPTOR_FIELDS: [&str; 4] =
    ["get", "set", "enumerable", "configurable"];

thread_local! {
    // Last interned `PropertyDescriptor` shape id seen on this thread, one per
    // layout. A `Heap` restarts shape ids from 1, so these are HINTS only:
    // `Interpreter::descriptor_shape` re-validates the live shape's content
    // before reusing an id, and a stale entry just costs a re-intern.
    static DATA_DESCRIPTOR_SHAPE: std::cell::Cell<u32> = std::cell::Cell::new(0);
    static ACCESSOR_DESCRIPTOR_SHAPE: std::cell::Cell<u32> = std::cell::Cell::new(0);
}

/// A predecessor shape is only worth reclaiming once its field list is long
/// enough that retaining it matters; below this the scan costs more than the
/// memory it frees.
const SHAPE_RETIRE_MIN_FIELDS: usize = 32;
// The arena-size policy for the exclusivity proof lives in
// `runtime::value::shape_scan_limit()` (default `SHAPE_RETIRE_SCAN_LIMIT` =
// 4096, overridable with `JX_SHAPE_SCAN_LIMIT` for a single-binary A/B). It is
// applied by `Heap::flush_shape_retire`, so a large arena never pays an arena
// pass here — measured at 22.9 % of richards, 28.4 % of an object-keyed Map
// loop and 36.9 % of the object-Map + churn profile on the CI binary, and
// 17.3 s -> 5.0 s on that Map loop once the pass was skipped.

/// `JX_FIELD_HASHES=0` restores the plain `field_names` string scan for own
/// slot resolution (the A/B arm of the per-shape field-hash index). Read once
/// into a relaxed atomic flag: this predicate sits on the own-slot hot path and
/// the `OnceLock` form paid an acquire load plus a null test on every access.
/// The two arms answer the same slot for every `(shape, name)`; they differ
/// only in how many bytes they compare to get there.
#[inline]
fn field_hashes_on() -> bool {
    static FLAG: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(ENV_FLAG_UNSET);
    let v = FLAG.load(std::sync::atomic::Ordering::Relaxed);
    if v != ENV_FLAG_UNSET {
        return v == 1;
    }
    let on = std::env::var_os("JX_FIELD_HASHES").as_deref() != Some(std::ffi::OsStr::new("0"));
    FLAG.store(if on { 1 } else { 0 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// `JX_SHAPE_RETIRE_IMMEDIATE=1` restores the immediate whole-heap scan for
/// shape reclamation (the A/B arm of the batched proof). Read once; the two
/// arms differ only in *when* the exclusivity proof runs, never in what it
/// proves.
fn shape_retire_immediate() -> bool {
    static IMMEDIATE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *IMMEDIATE.get_or_init(|| {
        std::env::var_os("JX_SHAPE_RETIRE_IMMEDIATE").as_deref()
            == Some(std::ffi::OsStr::new("1"))
    })
}

// ---------------------------------------------------------------------------
// Dense index objects: O(1) canonical-index property adds
// ---------------------------------------------------------------------------
//
// An ordinary object whose own properties are exactly the canonical array
// indices `0..k` used to pay O(k) PER ADD: `shape_transition_add` cloned the
// growing `field_names` list (k String allocations), `create_shape` re-hashed
// that list for interning, the own-slot cache missed and rescanned it, and
// retiring the predecessor freed it — so `for (i…) o[i] = v` was O(n²)
// (10 000 adds ≈ 7.2 s), and a read loop rescanned the same list.
//
// Such an object now lives on a shape whose NAME encodes the count —
// `«idx:k»` — with an EMPTY `field_names`: the keys are implied by position,
// `fields[i]` IS own property `i`, and `fields.len()` IS `k`. One tiny shape
// per count (O(1) to build, O(1) to intern, nothing to retire because it
// holds no field storage), so an append is a `Vec::push` plus one shape swap.
//
// The name matches no builtin, exotic or ordinary-object fast path — every
// one of those gates on `name == "Object" || name.starts_with("shape+")` or
// on a fixed name table — so a dense index object is never mistaken for a
// pristine object, an array, a typed array, a closure, an environment record
// or a branded native, and each of those paths declines it safely.
//
// `cached_own_field_slot` answers index keys ARITHMETICALLY on these shapes,
// so the generic read/write walks — which resolve own data exclusively
// through it — stay exact with no change of their own. Every operation that
// is not a plain index read/write (a descriptor write, a delete, a named
// field, an enumeration) MATERIALISES the implied key list first: one O(k)
// transition that builds byte-for-byte the shape the incremental path would
// have built, after which the ordinary path continues unchanged.

/// Prefix of a dense index object's shape name; the suffix is the count.
const INDEX_SHAPE_PREFIX: &str = "«idx:";

thread_local! {
    /// Reused scratch buffer for the reserved `«expando»<method>` /
    /// `«proto-link»<method>` map probes (see `reserved_sidecar`). Never
    /// observed by guest code and never held across a call into the engine.
    static RESERVED_KEY_BUF: std::cell::RefCell<String> =
        std::cell::RefCell::new(String::with_capacity(32));
}

/// The count encoded in a dense index object's shape name, if `shape` is one.
#[inline]
fn index_shape_count(shape: &crate::runtime::value::Shape) -> Option<usize> {
    if !shape.field_names.is_empty() || shape.flags != 0 {
        return None;
    }
    let rest = shape.name.strip_prefix(INDEX_SHAPE_PREFIX)?;
    rest.strip_suffix('»')?.parse::<usize>().ok()
}

/// Shared switch for the own-name enumeration fast paths. `JX_ENUM_FAST=0`
/// forces every fast path off (the unchanged general path) for an in-binary
/// A/B.
#[inline]
fn enum_fast_on() -> bool {
    static ENUM_FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENUM_FAST.get_or_init(|| {
        std::env::var_os("JX_ENUM_FAST").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

// ---------------------------------------------------------------------------
// `Object.keys` key-list cache
// ---------------------------------------------------------------------------
//
// `Object.keys(o)` inside a loop re-enumerates the same object on every
// iteration. For an ordinary object the answer is a pure function of
// `(descriptor, field count)`: a descriptor's `field_names` is immutable for
// the lifetime of its id (an add or a delete installs a NEW id, and ids are
// never re-issued), so the key list can be cached as storage-ready VALUES and
// a hit copies them into the fresh result array. Without the cache each call
// rebuilt `Vec<String>` — one allocation per key — and then re-derived every
// key's storage spelling — a second allocation per key — for the same keys.
//
// An entry is only consulted after the caller has re-checked the LIVE object
// for everything the cached list depends on beyond the descriptor: no
// `property_attrs` row (an enumerable flag is per object, not per shape), not
// a proxy, not a class, not a namespace, and the same field count. Every hit
// also re-reads the descriptor and requires the field-list length the entry
// was built from, so a retired descriptor (whose field list is dropped) can
// never answer from a stale entry.
const KEY_LIST_ENTRIES: usize = 8;
const KEY_LIST_MAX_KEYS: usize = 1 << 18;

struct KeyListEntry {
    heap_id: u64,
    shape_id: u32,
    nfields: usize,
    field_len: usize,
    used: u64,
    keys: std::sync::Arc<Vec<Value>>,
}

#[derive(Default)]
struct KeyListCache {
    entries: Vec<KeyListEntry>,
    clock: u64,
    total: usize,
}

thread_local! {
    static KEY_LISTS: std::cell::RefCell<KeyListCache> =
        std::cell::RefCell::new(KeyListCache::default());
}

/// The cached key values for `(heap, descriptor, field count)`, or `None` when
/// there is no entry or the entry no longer describes the live descriptor.
fn key_list_lookup(
    heap: &Heap,
    owner: u64,
    shape_id: u32,
    nfields: usize,
) -> Option<std::sync::Arc<Vec<Value>>> {
    KEY_LISTS.with(|cell| {
        let mut cache = cell.try_borrow_mut().ok()?;
        let idx = cache.entries.iter().position(|e| {
            e.heap_id == owner && e.shape_id == shape_id && e.nfields == nfields
        })?;
        let field_len = cache.entries[idx].field_len;
        if heap.get_shape(shape_id).map(|s| s.field_names.len()) != Some(field_len) {
            let stale = cache.entries.swap_remove(idx);
            cache.total = cache.total.saturating_sub(stale.keys.len());
            return None;
        }
        let keys = cache.entries[idx].keys.clone();
        cache.clock += 1;
        let now = cache.clock;
        cache.entries[idx].used = now;
        Some(keys)
    })
}

fn key_list_store(
    owner: u64,
    shape_id: u32,
    nfields: usize,
    field_len: usize,
    keys: std::sync::Arc<Vec<Value>>,
) {
    if keys.len() > KEY_LIST_MAX_KEYS {
        return;
    }
    KEY_LISTS.with(|cell| {
        let Ok(mut cache) = cell.try_borrow_mut() else {
            return;
        };
        if let Some(idx) = cache.entries.iter().position(|e| {
            e.heap_id == owner && e.shape_id == shape_id && e.nfields == nfields
        }) {
            let old = cache.entries.swap_remove(idx);
            cache.total = cache.total.saturating_sub(old.keys.len());
        }
        while !cache.entries.is_empty()
            && (cache.entries.len() >= KEY_LIST_ENTRIES
                || cache.total + keys.len() > KEY_LIST_MAX_KEYS)
        {
            let mut victim = 0usize;
            for (i, e) in cache.entries.iter().enumerate() {
                if e.used < cache.entries[victim].used {
                    victim = i;
                }
            }
            let old = cache.entries.swap_remove(victim);
            cache.total = cache.total.saturating_sub(old.keys.len());
        }
        cache.total += keys.len();
        cache.clock += 1;
        let now = cache.clock;
        cache.entries.push(KeyListEntry {
            heap_id: owner,
            shape_id,
            nfields,
            field_len,
            used: now,
            keys,
        });
    });
}

/// The own enumerable key VALUES of a descriptor whose enumeration is exactly
/// "its first `nfields` field names, internal slots excluded, index keys
/// first" — the answer `own_string_names`'s plain fast path gives — together
/// with the descriptor's full field count. `None` for any descriptor that
/// needs the general walk (accessor/method slots, symbol slots, index shapes,
/// typed arrays, string exotics, arrays, closures, namespaces).
fn plain_enum_key_values(
    shape: &crate::runtime::value::Shape,
    nfields: usize,
) -> Option<(usize, Vec<Value>)> {
    if shape.name == "ModuleNamespace"
        || index_shape_count(shape).is_some()
        || crate::vm::helpers::is_typed_array_name(&shape.name)
        || shape.field_names.first().map(String::as_str) == Some("\u{00AB}prim\u{00BB}")
        || shape.flags & crate::vm::helpers::FLAG_ARRAY != 0
        || shape.flags & crate::vm::helpers::FLAG_CLOSURE != 0
    {
        return None;
    }
    let field_len = shape.field_names.len();
    let take = nfields.min(field_len);
    let mut names: Vec<String> = shape.field_names[..take].to_vec();
    if names.iter().any(|n| {
        n.starts_with('\u{00AB}')
            || n.starts_with("@@symbol:")
            || n.starts_with("@@sym:")
            || n.starts_with('#')
    }) {
        return None;
    }
    if names
        .iter()
        .any(|n| n.as_bytes().first().is_some_and(|b| b.is_ascii_digit()))
    {
        crate::vm::ops_iter::order_own_keys(&mut names);
    }
    Some((
        field_len,
        names
            .iter()
            .map(|n| crate::vm::helpers::key_storage_value(n))
            .collect(),
    ))
}

#[derive(Default, Clone, Copy)]
pub(crate) struct PropertyIcStats {
    pub hits: u64,
    pub misses: u64,
    pub direct_loads: u64,
    pub direct_stores: u64,
}
impl PropertyIcStats {
    /// Const zero value, so the diagnostic counters can live in a `Cell`
    /// with a `const` thread-local initializer (no lazy-init, no `Drop`).
    pub(crate) const EMPTY: PropertyIcStats =
        PropertyIcStats { hits: 0, misses: 0, direct_loads: 0, direct_stores: 0 };
}

/// Number of `OwnSlotEntry` slots: two ways per bucket.
const OWN_SLOT_ENTRIES: usize = OWN_SLOT_BUCKETS * 2;

thread_local! {
    /// Two-way polymorphic own-slot cache as a flat array of `Cell`s.
    ///
    /// The previous shape of this cache was `RefCell<OwnSlotCache>` holding a
    /// `Vec<[Option<OwnSlotEntry>; 2]>`. Every hit therefore paid a lazy-init
    /// state check (the `RefCell` had a `Drop` impl, so the thread-local could
    /// not use the `const`-init fast path), a `borrow()`/`borrow_flag` write,
    /// and a heap-indirected `Vec` index. Entries are `Copy` and never need to
    /// be borrowed across a call, so a `const`-initialised array of `Cell`s
    /// answers the same question with one TLS address computation and one
    /// load. The entries are byte-identical to the `Vec` form: the same
    /// `(heap owner, immutable shape id, exact key)` guard is verified on
    /// every probe, so a `Cell` here can never observe a stale fact — shapes
    /// are interned and immutable for the heap's lifetime and the owner id
    /// disambiguates heaps that reuse shape ids.
    static OWN_SLOTS: [std::cell::Cell<Option<OwnSlotEntry>>; OWN_SLOT_ENTRIES] =
        const { [const { std::cell::Cell::new(None) }; OWN_SLOT_ENTRIES] };

    /// Diagnostic counters, only touched when `JX_PROPERTY_IC_STATS` is set.
    static OWN_SLOT_STATS: std::cell::Cell<PropertyIcStats> =
        const { std::cell::Cell::new(PropertyIcStats::EMPTY) };

    /// Prints the counters at thread exit exactly as the old `Drop` on
    /// `OwnSlotCache` did. Kept as a separate zero-sized thread-local so the
    /// cache itself can stay `const`-initialised.
    static OWN_SLOT_REPORTER: OwnSlotStatsReporter = OwnSlotStatsReporter;
}

struct OwnSlotStatsReporter;
impl Drop for OwnSlotStatsReporter {
    fn drop(&mut self) {
        let stats = OWN_SLOT_STATS.with(|c| c.get());
        eprintln!(
            "JX_PROPERTY_IC hits={} misses={} direct_loads={} direct_stores={}",
            stats.hits, stats.misses, stats.direct_loads, stats.direct_stores
        );
    }
}

// ---------------------------------------------------------------------------
// Absent-key verdict cache (ordinary prototype chains)
// ---------------------------------------------------------------------------
//
// The ordinary walk for a key the prototype chain does not hold is pure: it
// reads shapes, fields and prototype links and runs no guest code. A repeated
// miss on one (receiver shape, key) therefore answers `undefined` for as long
// as the live chain is unchanged. `JSON.stringify` takes exactly this path
// twice per value it visits (the `toJSON` probe on the object and on the array)
// and each walked miss costs a hop of shape/field/prefix scans.
//
// An entry records the hop sequence the walk proved holderless. Every hit
// re-walks the LIVE chain comparing each hop's immutable shape id and header
// word, then requires the last hop to still end the chain, so a prototype
// mutation, a shape transition or a re-added own property can only cost the
// walk, never produce a wrong answer. Nothing is recorded for an internal
// («…» / escape-marked) or private key, and a hop whose name a synthesized
// builtin serves is never recorded (that answer also depends on the
// `deleted_builtin_props` side table, which is not part of any shape).
const NEG_CACHE_BUCKETS: usize = 256;
const NEG_CACHE_WAYS: usize = 2;
const NEG_MAX_HOPS: usize = 8;
const NEG_KEY_INLINE: usize = 24;

#[derive(Clone, Copy)]
struct NegEntry {
    heap_id: u64,
    recv_shape: u32,
    key_len: u8,
    hops: u8,
    chain: [u32; NEG_MAX_HOPS],
    key: [u8; NEG_KEY_INLINE],
}

impl NegEntry {
    #[inline]
    fn matches(&self, heap_id: u64, recv_shape: u32, key: &[u8]) -> bool {
        self.heap_id == heap_id
            && self.recv_shape == recv_shape
            && self.key_len as usize == key.len()
            && inline_bytes_eq(&self.key[..self.key_len as usize], key)
    }
}

thread_local! {
    /// `const`-initialised `Cell`s: the probe is one TLS address computation
    /// and one load per way, with no lazy-init check and no borrow flag.
    static NEG_CACHE: [std::cell::Cell<Option<NegEntry>>; NEG_CACHE_BUCKETS * NEG_CACHE_WAYS] =
        const { [const { std::cell::Cell::new(None) }; NEG_CACHE_BUCKETS * NEG_CACHE_WAYS] };
}

/// `JX_ABSENT_IC=0` turns the verdict cache off, so one binary can A/B both
/// arms (it is on by default).
#[inline]
fn neg_cache_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("JX_ABSENT_IC").ok().as_deref(),
            Some("0" | "off" | "OFF" | "false" | "no")
        )
    })
}

/// A hop the verdict cache may record: the same predicate the inherited-verdict
/// cache uses (`inherit_plain_hop`), so both agree on what "plain ordinary"
/// means. Exotics, arrays, closures, classes, views, typed arrays, namespaces
/// and string wrappers all fail here and are never recorded.
#[inline]
fn neg_plain_hop(shape: &crate::runtime::value::Shape, hflags: u16) -> bool {
    if hflags != 0 {
        return false;
    }
    if shape.field_names.first().is_some_and(|f| f.starts_with('\u{00AB}')) {
        return false;
    }
    let name = shape.name.as_bytes();
    if shape.flags == crate::vm::helpers::FLAG_ARRAY {
        // A dense array keeps its named properties in a header-bit sidecar
        // (already excluded by `hflags == 0`) and its elements in the backing
        // store, so for a NAME key its own properties are exactly the shape's
        // (empty) field list. Element writes never change this shape id.
        return name == b"Array";
    }
    if shape.flags != 0 {
        return false;
    }
    match name.first() {
        Some(b'O') => name == b"Object" || name == b"ObjectPrototype",
        Some(b's') => name.starts_with(b"shape+"),
        Some(b'A') => name == b"ArrayPrototype",
        _ => false,
    }
}

#[inline]
fn neg_bucket(heap_id: u64, recv_shape: u32, key: &[u8]) -> usize {
    let mut h = heap_id.wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (recv_shape as u64).wrapping_mul(0x85eb_ca6b)
        ^ (key.len() as u64).wrapping_mul(0xc2b2_ae35);
    let mut i = 0usize;
    while i + 8 <= key.len() {
        let w = u64::from_le_bytes(key[i..i + 8].try_into().unwrap());
        h = (h ^ w).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        i += 8;
    }
    if i < key.len() {
        let mut w = [0u8; 8];
        w[..key.len() - i].copy_from_slice(&key[i..]);
        h = (h ^ u64::from_le_bytes(w)).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    }
    h ^= h >> 29;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    ((h >> 33) as usize) & (NEG_CACHE_BUCKETS - 1)
}

#[inline]
fn neg_way_ref(cell: &std::cell::Cell<Option<NegEntry>>) -> Option<&NegEntry> {
    // SAFETY: `NEG_CACHE` is written only on this thread and the probe never
    // stores while the reference is live; `NegEntry` is `Copy` with no drop
    // glue, so the `Option` is always fully initialised.
    unsafe { (&*cell.as_ptr()).as_ref() }
}

/// `true` when the live chain still proves `o` has no holder for `name`.
fn neg_absent_verdict(heap: &Heap, o: ObjectRef, name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > NEG_KEY_INLINE {
        return false;
    }
    let heap_id = heap.owner_id();
    let object_count = heap.object_count();
    if o.0 >= object_count {
        return false;
    }
    let recv_hop = match heap.try_get(o) {
        Some(h) => h,
        None => return false,
    };
    let recv_shape = recv_hop.shape_id;
    let bucket = neg_bucket(heap_id, recv_shape, bytes) * NEG_CACHE_WAYS;
    NEG_CACHE.with(|cache| {
        for way in 0..NEG_CACHE_WAYS {
            let Some(e) = neg_way_ref(&cache[bucket + way]) else { continue };
            if !e.matches(heap_id, recv_shape, bytes) {
                continue;
            }
            let hops = e.hops as usize;
            if hops == 0 || hops > NEG_MAX_HOPS {
                continue;
            }
            let mut cur = o;
            for i in 0..hops {
                let hop = if i == 0 {
                    recv_hop
                } else {
                    if cur.0 >= object_count {
                        break;
                    }
                    heap.get(cur)
                };
                if hop.shape_id != e.chain[i] || hop.flags != 0 {
                    break;
                }
                if i + 1 == hops {
                    return proto_of(hop).is_none();
                }
                match proto_of(hop) {
                    Some(p) => cur = p,
                    None => break,
                }
            }
        }
        false
    })
}

/// Record the holderless verdict of the walk that just ended at `chain`.
fn neg_absent_record(heap: &Heap, o: ObjectRef, name: &str, chain: &[u32]) {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > NEG_KEY_INLINE {
        return;
    }
    if chain.is_empty() || chain.len() > NEG_MAX_HOPS {
        return;
    }
    let Some(recv_hop) = heap.try_get(o) else { return };
    let heap_id = heap.owner_id();
    let mut entry = NegEntry {
        heap_id,
        recv_shape: recv_hop.shape_id,
        key_len: bytes.len() as u8,
        hops: chain.len() as u8,
        chain: [0; NEG_MAX_HOPS],
        key: [0; NEG_KEY_INLINE],
    };
    entry.chain[..chain.len()].copy_from_slice(chain);
    entry.key[..bytes.len()].copy_from_slice(bytes);
    let bucket = neg_bucket(heap_id, entry.recv_shape, bytes) * NEG_CACHE_WAYS;
    NEG_CACHE.with(|cache| {
        let previous = cache[bucket].get();
        cache[bucket + 1].set(previous);
        cache[bucket].set(Some(entry));
    });
}

/// Cache bucket for `(heap owner, shape, exact key)`.
///
/// This used to mix only the FIRST byte, the LAST byte and the LENGTH of the
/// key. Two keys of one length that shared a first and a last byte therefore
/// landed in the SAME bucket, and the two-way table holds two of them: a source
/// object with 400 dynamic keys named `k0`…`k399` offers only 30 distinct
/// `(first, last, len)` triples, i.e. ~13 keys per bucket, so alternating
/// lookups evicted each other on EVERY access and each read fell through to the
/// shape's own field index (`Shape::field_slot`; `Object.assign` and `for-in` over a
/// wide source measured this as the dominant cost).
///
/// The key bytes are now folded whole (8 bytes per step, plus one overlapping
/// tail word), so distinct keys of the same length and suffix spread across
/// the whole table. Only the bucket changes: an entry is still verified against
/// `(owner, shape id, exact key)` before it is used, so a collision can only
/// cost a probe step, never a wrong slot.
#[inline]
fn own_slot_bucket(heap_id: u64, id: u32, n: &str) -> usize {
    let bytes = n.as_bytes();
    let mut h = (id as u64)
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
    ((h ^ (bytes.len() as u64).wrapping_mul(0x27d4_eb2f)) as usize) & (OWN_SLOT_BUCKETS - 1)
}
/// Borrow the entry inside an `OWN_SLOTS` way without copying it.
///
/// `Cell::get()` materialises the whole `OwnSlotEntry` (~48 B) on the stack on
/// every probe; the guard only ever inspects fields, so a borrowed read through
/// the cell's pointer answers the same question with direct loads.
#[inline]
fn own_slot_way_ref(
    cell: &std::cell::Cell<Option<OwnSlotEntry>>,
) -> Option<&OwnSlotEntry> {
    // SAFETY: `OWN_SLOTS` is a thread-local written only on this thread, and no
    // write happens while the returned reference is live (the probe block
    // performs no store; the miss path re-enters `OWN_SLOTS` in a later call).
    // `OwnSlotEntry` is `Copy` with no drop glue, so the `Option` is always a
    // fully initialised value, never a partially written one.
    unsafe { (&*cell.as_ptr()).as_ref() }
}

/// Two-way polymorphic cache for own shape field names (512 buckets).
/// A negative cache entry only proves absent OWN raw data slot for this
/// immutable shape, never absence from a prototype/Proxy/accessor.
#[inline]
pub(crate) fn cached_own_field_slot(
    heap:&crate::reference::interpreter::Heap,
    shape:&crate::runtime::value::Shape,
    n:&str,
)->Option<usize>{
    // A dense index object's own properties are exactly the canonical
    // indices 0..k and its shape name encodes k, so the slot IS the index.
    // Answering here keeps the generic read/write walks — which resolve own
    // data only through this function — exact, and keeps every access O(1)
    // instead of rescanning an implied k-entry key list.
    //
    // `index_shape_count` returns `Some` only for a shape with an EMPTY field
    // list and ZERO flags, so test those two inline first: the common ordinary
    // shape (non-empty field list) then never pays the outlined call.
    if shape.field_names.is_empty(){
        if shape.flags == 0 {
            if let Some(k)=index_shape_count(shape){
                return crate::runtime::property_key::canonical_index(n).filter(|&i|i<k);
            }
        }
        // Empty field list and not a dense-index shape: no own data slot.
        return None;
    }
    // A direct scan of small, immutable shapes avoids a TLS access, an
    // RefCell borrow, and a two-way inline-cache probe. Keep the polymorphic
    // TLS cache for larger shapes, where the scan cost grows with fields.
    if shape.field_names.len() <= OWN_LINEAR_SCAN_MAX {
        // Below `FIELD_HASH_MIN_FIELDS` the plain name compare is already the
        // cheapest thing that can answer — hashing `n` would cost more than
        // the one or two compares it replaces — so only the hash path above
        // that threshold.
        if shape.field_names.len() >= FIELD_HASH_MIN_FIELDS && field_hashes_on() {
            // Hash-gated scan: one `u32` compare per field rejects a
            // non-matching name without touching the string, and a hash hit is
            // re-verified with a full name compare, so the answer is identical
            // to `iter().position()` and a collision can only cost a compare.
            //
            // Inlined instead of calling `Shape::field_slot`: that function is
            // outlined (it also carries the wide `OnceLock` index), so the call
            // was pure overhead for a descriptor that is never wide enough to
            // use it. Identical answer, byte for byte.
            if shape.field_hashes.len() == shape.field_names.len() {
                let h = crate::runtime::value::field_name_hash(n);
                for i in 0..shape.field_names.len() {
                    if shape.field_hashes[i] == h
                        && crate::runtime::value::field_name_eq(&shape.field_names[i], n)
                    {
                        return Some(i);
                    }
                }
                return None;
            }
            return shape.field_names.iter().position(|s| inline_str_eq(s, n));
        }
        return shape.field_names.iter().position(|s| inline_str_eq(s, n));
    }
    let key = n.as_bytes();
    // A key that does not fit the inline buffer is never cached in the 2-way
    // table, but the per-shape hash index below resolves any length in O(1),
    // so a long key no longer falls back to a full `field_names` rescan.
    if key.len() > OWN_KEY_INLINE {
        return shape_field_slot_indexed(heap, shape, n);
    }
    let owner=heap.owner_id();
    // Hot monomorphic hits need no borrow at all: the array is a
    // `const`-initialised thread-local of `Cell<Option<OwnSlotEntry>>`, so a
    // probe is one TLS address computation plus one load per way.
    // Negative cache entries are also hits: `Some(None)` must not trigger
    // a shape rescan. A shape descriptor is interned and immutable for the
    // entire heap lifetime, and `(heap owner, shape, exact key)` guards both
    // slot hits and misses, so a cached entry can never be stale. Live
    // object/descriptor checks remain at callers.
    let bucket = own_slot_bucket(owner, shape.id, n) * 2;
    let mut candidate: Option<usize> = None;
    let mut found = false;
    OWN_SLOTS.with(|entries| {
        // Both ways are verified with the SAME `(heap owner, shape id, exact
        // key)` guard; a way that does not match is a miss, never a fact.
        //
        // Each way is read IN PLACE. `Cell::get()` copies the whole ~48-byte
        // `OwnSlotEntry` out of TLS on every probe — the profile showed that
        // copy as the single largest cost of a wide-shape lookup — while the
        // guard only inspects fields, so a borrowed read answers the same
        // question with a handful of direct loads. The array is written only
        // on this thread and never while this probe holds a reference.
        if let Some(e) = own_slot_way_ref(&entries[bucket]) {
            if e.matches(owner, shape.id, key) {
                candidate = e.slot_of();
                found = true;
                return;
            }
        }
        if let Some(e) = own_slot_way_ref(&entries[bucket + 1]) {
            if e.matches(owner, shape.id, key) {
                candidate = e.slot_of();
                found = true;
            }
        }
    });
    if found {
        if property_ic_counters_enabled() {
            OWN_SLOT_STATS.with(|c| { let mut s = c.get(); s.hits += 1; c.set(s); });
        }
        return candidate;
    }
    // Resolve the miss through the per-shape hash index (O(1) after a
    // one-time O(fields) build) instead of rescanning `field_names`.
    // The index returns the identical slot a linear scan would, so this
    // only changes the cost of a cold lookup, never its result.
    let slot = shape_field_slot_indexed(heap, shape, n);
    let mut entry = OwnSlotEntry {
        heap_id: owner, shape_id: shape.id,
        slot: slot.map_or(OWN_SLOT_ABSENT, |s| s as u32),
        key_len: key.len() as u32,
        key: [0; OWN_KEY_INLINE],
    };
    entry.key[..key.len()].copy_from_slice(key);
    OWN_SLOTS.with(|entries| {
        let older = entries[bucket].take();
        entries[bucket + 1].set(older);
        entries[bucket].set(Some(entry));
    });
    if property_ic_counters_enabled() {
        OWN_SLOT_STATS.with(|c| { let mut s = c.get(); s.misses += 1; c.set(s); });
    }
    slot
}
pub(crate) fn property_ic_stats()->PropertyIcStats {
    OWN_SLOT_STATS.with(|c|c.get())
}

// ---------------------------------------------------------------------------
// Memoised ordinary-shape admission for the own-data load lane
// ---------------------------------------------------------------------------
//
// `try_fast_ordinary_own_load_name` admits a receiver only when its immutable
// shape is ordinary: the shape NAME is exactly `Object` or begins with
// `shape+`, the shape carries no flags, and its first field is not an engine
// marker (`«…»`). Reaching that verdict from the live descriptor costs three
// dependent loads — the `Shapes` vector, the `Shape`'s `name` pointer and the
// name's bytes — on EVERY access, including the ones that then go on to
// resolve a slot. Every measured workload (Richards, the property microbenches)
// shows that chase as a first-order cost of the generic lane.
//
// The verdict is a pure function of the interned shape: `name`, `flags`,
// `field_types` and `field_names` are never rewritten in place (every mutation
// interns a FRESH shape id), so it is memoised per `(heap owner, shape id)` in
// a direct-mapped array of `Cell`s — one thread-local address computation and
// one 16-byte load replace the name chase. The owner guard keeps two heaps
// that reuse numeric shape ids apart, exactly as the own-slot cache does.
//
// Retirement only CLEARS a shape's `field_names`, which can turn an admitted
// shape into one whose slot lookup fails (the same answer the original code
// reaches) but can never turn a declined shape into an admitted one; and a
// retired id is never observed again because retirement only fires when no live
// object references it. So a stale entry can only cost a wasted probe, never a
// wrong answer.
//
// FAIL-CLOSED: only the plainly-ordinary class is answered from the memo. A
// dense-index shape (`«idx:k»`) and any shape whose first field carries an
// engine marker (`«…»`) — whose treatment depends on the key or on the live
// global-environment object — are routed to the ORIGINAL code verbatim, and a
// memo miss runs that same code to produce the verdict it then records.

/// Direct-mapped admission memo slots per thread (16 KiB of TLS entries).
const SHAPE_ADMIT_SLOTS: usize = 1024;

/// Memo slot empty: no verdict recorded for this `(owner, shape)` yet.
const ADMIT_UNKNOWN: u8 = 0;
/// Admitted: ordinary name, zero shape flags, no engine-marker first field.
/// The lane may skip the name / flags / marker checks entirely.
const ADMIT_ORDINARY: u8 = 1;
/// Never admitted by this lane: the original code answers `None` here too, so
/// the accessor may return immediately.
const ADMIT_DECLINE: u8 = 2;
/// Only the original code can answer: a dense-index shape or an
/// engine-marker-first shape.
const ADMIT_EXACT: u8 = 3;

/// Sentinel for "not read from the environment yet" on the diagnostic
/// on/off switches. `1` = on, `0` = off.
const ENV_FLAG_UNSET: u8 = 2;

thread_local! {
    /// `(heap owner, shape_id << 8 | verdict)` per direct-mapped slot.
    ///
    /// `const`-initialised so the probe pays no lazy-init state check and no
    /// `Drop`; entries are `Copy`, never borrowed across a call, and
    /// `shape_id` is always >= 1, so an all-zero entry is always empty.
    static SHAPE_ADMIT: [std::cell::Cell<(u64,u32)>; SHAPE_ADMIT_SLOTS] =
        const { [const { std::cell::Cell::new((0u64,0u32)) }; SHAPE_ADMIT_SLOTS] };
}

#[inline]
fn shape_admit_slot(owner: u64, shape_id: u32) -> usize {
    ((shape_id as usize) ^ ((owner as usize).wrapping_mul(0x9e3779b1))) & (SHAPE_ADMIT_SLOTS - 1)
}

/// The memoised admission verdict for `(owner, shape_id)`, or
/// [`ADMIT_UNKNOWN`] when this slot holds no valid verdict.
#[inline]
fn shape_admit_probe(owner: u64, shape_id: u32) -> u8 {
    let (entry_owner, id_code) = SHAPE_ADMIT.with(|c| c[shape_admit_slot(owner, shape_id)].get());
    if entry_owner == owner && (id_code >> 8) == shape_id {
        (id_code & 0xff) as u8
    } else {
        ADMIT_UNKNOWN
    }
}

#[inline]
fn shape_admit_record(owner: u64, shape_id: u32, verdict: u8) {
    let packed = (shape_id << 8) | u32::from(verdict & 0xff);
    SHAPE_ADMIT.with(|c| c[shape_admit_slot(owner, shape_id)].set((owner, packed)));
}

/// The verdict the original inline admission checks reach for `shape`.
///
/// Restated verbatim from those checks so the memo can record it:
///
/// * a dense-index shape (`«idx:k»`) is answered from the KEY by the original
///   terminal, so it keeps the exact code;
/// * a non-ordinary name or non-zero shape flags is declined;
/// * an engine-marker first field keeps the exact code, because environment
///   eligibility is per-object (`«this»` only for the live global environment
///   object) and a non-record marker declines there;
/// * everything else is admitted.
///
/// The marker test uses a first-BYTE compare against the UTF-8 lead byte of
/// `«` (0xC2) rather than `starts_with('«')`. That is a strict SUPERSET of the
/// marker family (every U+0080..U+00BF character shares the lead byte), so it
/// can only send MORE shapes to the exact code — never admit one the original
/// checks would decline.
#[inline]
fn shape_admit_verdict(shape: &crate::runtime::value::Shape) -> u8 {
    if index_shape_count(shape).is_some() {
        return ADMIT_EXACT;
    }
    let name_bytes = shape.name.as_bytes();
    // `PropertyDescriptor` is the interned shape this module builds for every
    // `[[GetOwnProperty]]` answer. It is a plainly ordinary shape (zero flags,
    // four data fields, no marker), but its name is neither `Object` nor
    // `shape+`, so the `desc.enumerable` / `desc.writable` / `desc.set` reads
    // the descriptor-driven builtins perform back to back fell through to the
    // generic prototype walk. It belongs to the admitted class.
    let ordinary = if ownprop_fast_on() {
        match name_bytes.first().copied() {
            Some(b'O') => name_bytes.len() == 6 && name_bytes == b"Object",
            Some(b's') => name_bytes.len() >= 6 && name_bytes.starts_with(b"shape+"),
            Some(b'P') => name_bytes.len() == 17 && name_bytes == b"PropertyDescriptor",
            _ => false,
        }
    } else {
        shape.name == "Object"
            || shape.name.starts_with("shape+")
            || shape.name == "PropertyDescriptor"
    };
    if !ordinary || shape.flags != 0 {
        // A delete-derived (`shape-…`) descriptor is admitted only when the
        // RECEIVER is the live environment record, a fact this
        // `(owner, shape)`-keyed memo cannot answer. Recording DECLINE here is
        // what killed the read lane once the Tier-1 park holder renamed the
        // global record, so such a name always runs the exact code.
        if name_bytes.starts_with(b"shape-") {
            return ADMIT_EXACT;
        }
        return ADMIT_DECLINE;
    }
    match shape.field_names.first() {
        Some(f) if f.as_bytes().first() == Some(&0xc2) => ADMIT_EXACT,
        _ => ADMIT_ORDINARY,
    }
}

/// `JX_SHAPE_ADMIT=0` restores the per-access shape-name admission chase (the
/// A/B arm of the memo). Diagnostic/control only: both arms admit exactly the
/// same shapes and answer the same values.
#[inline]
fn shape_admit_on() -> bool {
    static FLAG: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(ENV_FLAG_UNSET);
    let v = FLAG.load(std::sync::atomic::Ordering::Relaxed);
    if v != ENV_FLAG_UNSET {
        return v == 1;
    }
    let on = std::env::var_os("JX_SHAPE_ADMIT").as_deref() != Some(std::ffi::OsStr::new("0"));
    FLAG.store(if on { 1 } else { 0 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// Kill switch for the ordinary own-data lane's shape-level guard
/// (`JX_VM_OWNPROP_FAST=0`). Diagnostic/control only: when off, the lane
/// re-derives the ordinary-shape predicate with the original full-name
/// compares and re-runs the two sidecar hash probes on every access,
/// exactly as it did before. The cache lookups stay active either way.
///
/// A plain relaxed load of an `AtomicU8` instead of a `OnceLock` acquire load:
/// this predicate is read on every ordinary own-data access, and the
/// `OnceLock` form paid an acquire load plus a null test each time. The first
/// reader initialises the flag from the environment, exactly as before.
#[inline]
fn ownprop_fast_on()->bool{
    static FLAG:std::sync::atomic::AtomicU8=
        std::sync::atomic::AtomicU8::new(ENV_FLAG_UNSET);
    let v=FLAG.load(std::sync::atomic::Ordering::Relaxed);
    if v!=ENV_FLAG_UNSET{return v==1;}
    let on=std::env::var_os("JX_VM_OWNPROP_FAST").as_deref()
        != Some(std::ffi::OsStr::new("0"));
    FLAG.store(if on{1}else{0},std::sync::atomic::Ordering::Relaxed);
    on
}
// Only pay the additional thread-local counter update for profiling
// when counters are requested. Shape/key cache lookup remains active
// regardless of this switch and retains all semantic guards.
/// `JX_PROPERTY_IC_STATS` gate, read once per successful property access.
///
/// The initialising half is outlined and cold, so the per-access cost is one
/// relaxed load and one predicted branch inlined into the caller: the
/// environment lookup and the reporter initialisation run once, on the first
/// access, exactly as before.
static PROPERTY_IC_STATS_FLAG:std::sync::atomic::AtomicU8=
    std::sync::atomic::AtomicU8::new(ENV_FLAG_UNSET);

#[inline(always)]
fn property_ic_counters_enabled()->bool{
    match PROPERTY_IC_STATS_FLAG.load(std::sync::atomic::Ordering::Relaxed){
        ENV_FLAG_UNSET=>property_ic_counters_init(),
        v=>v==1,
    }
}

#[cold]
#[inline(never)]
fn property_ic_counters_init()->bool{
    let on = std::env::var_os("JX_PROPERTY_IC_STATS").is_some();
    if on {
        // Initialise the reporter eagerly so the counters are printed at
        // thread exit even on a run that never touched the slot cache.
        OWN_SLOT_REPORTER.with(|_| {});
    }
    PROPERTY_IC_STATS_FLAG.store(if on{1}else{0},std::sync::atomic::Ordering::Relaxed);
    on
}
#[inline]
pub(crate) fn property_ic_direct_load(){
    if property_ic_counters_enabled(){
        OWN_SLOT_STATS.with(|c|{let mut s=c.get();s.direct_loads+=1;c.set(s);});
    }
}
#[inline]
pub(crate) fn property_ic_direct_store(){
    if property_ic_counters_enabled(){
        OWN_SLOT_STATS.with(|c|{let mut s=c.get();s.direct_stores+=1;c.set(s);});
    }
}


// Bounded shape-transition PIC for add-existing-layout operations.
//
// Caches ONLY the immutable relation
//
//     (heap owner, parent Shape id, added property name) -> child Shape id
//
// No object pointer and no JS `Value` is retained, and the entry records no
// derived fact that the live shape table cannot re-prove on every hit.
//
// ## Why a hit is exact
//
// A shape descriptor is interned and immutable for the heap's lifetime: its
// id is handed out densely and never reused (`create_shape` only ever
// increments), and `field_names`/`field_types`/`flags` are never rewritten in
// place. The ONE mutation retirement performs is CLEARING a shape's field
// list. Therefore, for a cached `child_id`, the shape table has exactly two
// possible answers:
//
//   * the same immutable descriptor the generic transition built — its
//     `field_names.len()` is the recorded child field count and its last name
//     is the added key; or
//   * a cleared (retired) descriptor, whose field count is 0 (or whose last
//     name is gone) and which therefore fails the check.
//
// The probe re-reads the live descriptor and demands both, so a retired or
// otherwise altered id can never answer. `field_types.len()` is re-checked
// too, so a hit can never hand back a shape whose slot/type vectors disagree.
// A different isolate may reuse numeric shape ids, hence the owner guard.
//
// ## Why it is a flat `Cell` array
//
// The previous form was `RefCell<ShapeTransitionCache>` holding a
// `Vec<[Option<Entry>; 2]>` with an owned `String` key. Every probe paid a
// lazy-init state check (the value had a `Drop` impl, so the thread-local
// could not use the `const`-init fast path), a `borrow()`/`borrow_flag` write,
// a heap-indirected `Vec` index, and a `String` compare; every insert paid a
// `String` allocation. Entries are `Copy` and never need to be borrowed across
// a call, so a `const`-initialised array of `Cell`s with an inline key answers
// the same question with one TLS address computation, one load per way, and a
// bounded-length byte compare. The guard is unchanged: the same exact
// `(owner, parent shape, key)` triple, verified on every probe.
const TRANS_KEY_INLINE: usize = 24;
/// Two-way set-associative bucket count (power of two, so the index is a mask).
const TRANS_BUCKETS: usize = 1024;
const TRANS_ENTRIES: usize = TRANS_BUCKETS * 2;

/// The two NAME CONVENTIONS a `(parent shape, key)` pair can transition to.
///
/// The plain `[[Set]]` add (`shape_transition_add`) renames the child
/// `shape+<key>` unless the parent carries an internal brand; the descriptor
/// add (`vm_apply_normalized_descriptor`) keeps the parent's name. The two are
/// different interned shapes, so one cache keyed on `(parent, key)` alone would
/// hand each caller the other's child. The tag keeps them apart without a
/// second table, and it is part of the entry's verified key, so a stale or
/// cross-convention entry is a miss, never a fact.
const TRANS_TAG_SET: u8 = 0;
const TRANS_TAG_DEFINE: u8 = 1;

#[derive(Clone, Copy)]
struct ShapeTransEntry {
    heap_id: u64,
    parent_id: u32,
    /// `0` marks an empty way: shape ids are handed out from 1.
    child_id: u32,
    /// Field count of the child shape (the parent's count + 1).
    child_fields: u32,
    /// Which name convention built the child ([`TRANS_TAG_SET`] /
    /// [`TRANS_TAG_DEFINE`]). Part of the verified key.
    tag: u8,
    key_len: u8,
    key: [u8; TRANS_KEY_INLINE],
}

impl ShapeTransEntry {
    const EMPTY: ShapeTransEntry = ShapeTransEntry {
        heap_id: 0,
        parent_id: 0,
        child_id: 0,
        child_fields: 0,
        tag: 0,
        key_len: 0,
        key: [0; TRANS_KEY_INLINE],
    };
    /// Does this entry describe `(owner, parent shape, key, convention)`? Shape
    /// descriptors are interned and immutable, so an exact match plus the live
    /// re-validation in [`cached_shape_transition`] proves the child id.
    #[inline]
    fn matches(&self, owner: u64, parent: u32, key: &[u8], tag: u8) -> bool {
        self.child_id != 0
            && self.tag == tag
            && self.heap_id == owner
            && self.parent_id == parent
            && self.key_len as usize == key.len()
            && inline_bytes_eq(&self.key[..key.len()], key)
    }
}

thread_local! {
    static SHAPE_TRANS: [std::cell::Cell<ShapeTransEntry>; TRANS_ENTRIES] =
        const { [const { std::cell::Cell::new(ShapeTransEntry::EMPTY) }; TRANS_ENTRIES] };

    /// Diagnostic counters, only touched when `JX_PROPERTY_IC_STATS` is set.
    static SHAPE_TRANS_STATS: std::cell::Cell<(u64, u64)> =
        const { std::cell::Cell::new((0, 0)) };

    /// Prints the counters at thread exit. A separate zero-sized thread-local
    /// so the cache itself keeps the `const`-init fast path.
    static SHAPE_TRANS_REPORTER: ShapeTransReporter = ShapeTransReporter;
}

struct ShapeTransReporter;
impl Drop for ShapeTransReporter {
    fn drop(&mut self) {
        let (hits, misses) = SHAPE_TRANS_STATS.with(|c| c.get());
        eprintln!("JX_SHAPE_TRANSITION hits={hits} misses={misses}");
    }
}

#[inline]
fn shape_transition_bucket(heap_id: u64, old_id: u32, key: &[u8]) -> usize {
    ((heap_id as usize).wrapping_mul(0x517cc1b7)
        ^ (old_id as usize).wrapping_mul(0x9e3779b1)
        ^ (key.first().copied().unwrap_or(0) as usize).wrapping_mul(0x45d9f3b)
        ^ (key.last().copied().unwrap_or(0) as usize).wrapping_mul(0x119de1f3)
        ^ key.len().wrapping_mul(0x27d4eb2f))
        & (TRANS_BUCKETS - 1)
}

/// Diagnostic-only A/B switch. With the cache disabled no shape relation is
/// consulted or recorded, so the generic transition path runs unchanged; both
/// routes produce the identical shape, slot and value.
#[inline]
fn property_transition_ic_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("JX_DISABLE_TRANSITION_IC").is_none()
            && std::env::var_os("JX_SHAPE_TRANS_IC").as_deref()
                != Some(std::ffi::OsStr::new("0"))
    })
}

/// The transition-IC hit/miss counters are diagnostic only: pay the extra
/// counter write solely when profiling requested it.
#[inline]
fn property_transition_counters_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        if std::env::var_os("JX_PROPERTY_IC_STATS").is_some() {
            SHAPE_TRANS_REPORTER.with(|_| {});
            true
        } else {
            false
        }
    })
}

/// The child shape of `(parent shape, added key)`, if this heap already built
/// it. `None` means "not known" — never "no such transition" — so a miss
/// always falls through to the generic path.
#[inline]
fn cached_shape_transition(
    heap: &crate::reference::interpreter::Heap,
    old_id: u32,
    key: &str,
    tag: u8,
) -> Option<u32> {
    let kb = key.as_bytes();
    // A key longer than the inline buffer is never cached; the generic path
    // answers it exactly as before.
    if kb.len() > TRANS_KEY_INLINE {
        return None;
    }
    let owner = heap.owner_id();
    let bucket = shape_transition_bucket(owner, old_id, kb) * 2;
    let mut child = 0u32;
    SHAPE_TRANS.with(|entries| {
        // Both ways are verified with the SAME exact triple; a way that does
        // not match is a miss, never a fact.
        let probe = {
            let way = entries[bucket].get();
            if way.matches(owner, old_id, kb, tag) {
                Some(way)
            } else {
                let way = entries[bucket + 1].get();
                if way.matches(owner, old_id, kb, tag) { Some(way) } else { None }
            }
        };
        if let Some(entry) = probe {
            // One live lookup re-proves the relation against the shape table.
            if let Some(new) = heap.get_shape(entry.child_id) {
                if new.field_names.len() == entry.child_fields as usize
                    && new.field_names.last().is_some_and(|s| s == key)
                    && new.field_types.len() == new.field_names.len()
                {
                    child = entry.child_id;
                }
            }
        }
    });
    if property_transition_counters_enabled() {
        SHAPE_TRANS_STATS.with(|c| {
            let (mut hits, mut misses) = c.get();
            if child != 0 { hits += 1 } else { misses += 1 }
            c.set((hits, misses));
        });
    }
    (child != 0).then_some(child)
}

/// Record `(parent shape, added key) -> child shape` after the generic
/// transition built it. Only ever called with a shape this heap created.
#[inline]
fn remember_shape_transition(
    heap: &crate::reference::interpreter::Heap,
    old_id: u32,
    key: &str,
    child_id: u32,
    tag: u8,
) {
    let kb = key.as_bytes();
    if kb.len() > TRANS_KEY_INLINE || child_id == 0 {
        return;
    }
    // The child's field count is what the probe re-checks against the live
    // descriptor; a child that is already gone is not worth caching.
    let Some(child_fields) = heap.get_shape(child_id).map(|s| s.field_names.len() as u32) else {
        return;
    };
    let mut entry = ShapeTransEntry::EMPTY;
    entry.heap_id = heap.owner_id();
    entry.parent_id = old_id;
    entry.child_id = child_id;
    entry.child_fields = child_fields;
    entry.tag = tag;
    entry.key_len = kb.len() as u8;
    entry.key[..kb.len()].copy_from_slice(kb);
    let bucket = shape_transition_bucket(entry.heap_id, old_id, kb) * 2;
    SHAPE_TRANS.with(|entries| {
        let older = entries[bucket].get();
        entries[bucket + 1].set(older);
        entries[bucket].set(entry);
    });
}

// ---------------------------------------------------------------------------
// CleanAdd — the constructor-pattern property ADD lane
// ---------------------------------------------------------------------------
//
// `function Pt(x, y) { this.x = x; this.y = y; }` adds two properties to a
// fresh ordinary object per call, and that add used to be the most expensive
// thing in the program. The generic route is
// `vm_set_until_proxy` → `vm_set_prop_walk`, which (a) tries the own-slot
// store, (b) normalizes the key, (c) re-derives the receiver predicates,
// (d) WALKS the receiver's prototype chain looking for a `«set»<n>` /
// `«get»<n>` slot or an inherited non-writable row for `n` — two hops for the
// constructor pattern, each paying an own-slot probe AND a special-slot
// probe — and only then `vm_set_prop_keyed` → `set_prop_object`, which
// repeats the receiver predicates, tests eight engine-define key prefixes and
// the descriptor row before finally `shape_transition_add`ing.
//
// Measured on the CI `-full` binary (`obj_new.js`, 300k `new Pt`, perf
// self-time): `vm_set_until_proxy` 6.8 %, `AttrTable::get` + `get_inner`
// 6.6 %, `cached_own_field_slot` 2.5 %, `cached_special_slots` 2.2 %,
// `set_prop_object` 2.1 %, `shape_transition_add` 2.0 % — ≈ 22 % of the whole
// program is this add.
//
// This lane answers the same add with ONE guarded probe. Every fact it needs
// is either immutable or re-proved live:
//
//   * `(heap owner, receiver shape id, receiver [[Prototype]] ref, exact key)`
//     identifies the record. The receiver's SHAPE ID alone proves — forever,
//     because a shape's `field_names` are immutable, ids are handed out
//     monotonically and never reused, and retirement renames + empties the
//     descriptor — that this shape has no own `n` slot, no `«set»n` /
//     `«get»n` / `«m»n` marker for `n`, and an ordinary `Object` /
//     `shape+…` name. That is what makes the write an ADD.
//   * the prototype-chain proof is re-validated on EVERY probe: each hop's
//     live shape id and each hop's live [[Prototype]] link, plus the
//     descriptor table's mutation epoch (any write to any descriptor row —
//     a non-writable row for `n` on a hop, `freeze`, `seal`,
//     `defineProperty` — moves it, which retires the proof and makes the
//     cold half re-derive it against the live chain).
//   * the recorded child shape is re-derived against the live parent:
//     `child.flags == 0`, a `shape+…` name, `field_types` aligned, and
//     `child.field_names == parent.field_names + [n]` compared element by
//     element. A retired predecessor (its id is kept but renamed and emptied)
//     or any other unrelated descriptor fails that compare, so a stale id can
//     never be written into a header.
//
// The add itself is then byte-identical to the transition PIC's hit inside
// `shape_transition_add`: `h.shape_id = child; h.fields.push(v)`. Same field
// order, same shape id, no descriptor row — so `in`, `hasOwnProperty`,
// enumeration order and the own-slot IC observe exactly what the generic
// route produced, and no guest code runs (a plain add never runs one).
//
// Fail-closed, always to the UNCHANGED generic walk: Proxy / array / exotic
// shape, non-extensible / frozen / sealed receiver, a shape that is not a
// plain `Object`/`shape+…` (class objects, wrappers, arguments, env records,
// dense-index objects, typed arrays, module namespaces), a key that is
// private / symbol / engine (`«…`) / a canonical index, a recorded descriptor
// row for this `(object, key)`, an accessor or non-writable row anywhere on
// the chain, a chain deeper than the bound, or a parent shape larger than the
// bound.

/// Longest key stored inline in a [`CleanAddEntry`]. A longer key is simply
/// not cached: the generic walk answers it identically.
const CLEAN_ADD_KEY_INLINE: usize = 23;
/// Direct-mapped bucket count (a power of two, so the index is a mask).
const CLEAN_ADD_BUCKETS: usize = 1024;
/// Prototype hops a chain proof may cover. The constructor pattern needs two
/// (`C.prototype` → `Object.prototype` → null); a deeper chain is not cached.
const CLEAN_ADD_MAX_HOPS: usize = 4;
/// Largest receiver shape this lane serves. The child relation re-compares the
/// whole parent field list, which must stay far cheaper than the walk it
/// replaces; a wider object keeps the generic route.
const CLEAN_ADD_MAX_PARENT_FIELDS: usize = 12;
/// `proto_ref` value meaning "this receiver has no [[Prototype]]".
const CLEAN_ADD_NO_PROTO: u32 = u32::MAX;

/// One proven clean add: "the parent shape's `n`-less, accessor-less facts
/// hold (by shape identity), THIS prototype chain has no setter/getter/non-
/// writable row for `n` (re-proved on every probe), and the child shape is
/// exactly `parent + n` (re-proved on every probe)".
#[derive(Clone, Copy)]
struct CleanAddEntry {
    heap_id: u64,
    /// `property_attrs` mutation epoch the chain proof was derived at.
    attrs_epoch: u64,
    parent_id: u32,
    proto_ref: u32,
    /// The child shape; `0` marks an empty way (shape ids start at 1).
    child_id: u32,
    hop_ref: [u32; CLEAN_ADD_MAX_HOPS],
    hop_shape: [u32; CLEAN_ADD_MAX_HOPS],
    key_len: u8,
    hops: u8,
    /// The proof stopped at an inherited WRITABLE data row for the key, which
    /// shadows everything above it, so the last hop's link is not part of it.
    terminal_data: bool,
    key: [u8; CLEAN_ADD_KEY_INLINE],
}

impl CleanAddEntry {
    const EMPTY: CleanAddEntry = CleanAddEntry {
        heap_id: 0,
        attrs_epoch: 0,
        parent_id: 0,
        proto_ref: CLEAN_ADD_NO_PROTO,
        child_id: 0,
        hop_ref: [0; CLEAN_ADD_MAX_HOPS],
        hop_shape: [0; CLEAN_ADD_MAX_HOPS],
        key_len: 0,
        hops: 0,
        terminal_data: false,
        key: [0; CLEAN_ADD_KEY_INLINE],
    };
    /// The exact `(owner, parent shape, [[Prototype]], key)` quadruple. Shape
    /// descriptors are interned, immutable and never re-issued, so a match is
    /// an identity match and not a fingerprint.
    #[inline]
    fn matches(&self, owner: u64, parent: u32, proto: u32, key: &[u8]) -> bool {
        self.child_id != 0
            && self.heap_id == owner
            && self.parent_id == parent
            && self.proto_ref == proto
            && self.key_len as usize == key.len()
            && inline_bytes_eq(&self.key[..key.len()], key)
    }
}

thread_local! {
    static CLEAN_ADD: [std::cell::Cell<CleanAddEntry>; CLEAN_ADD_BUCKETS] =
        const { [const { std::cell::Cell::new(CleanAddEntry::EMPTY) }; CLEAN_ADD_BUCKETS] };

    /// Diagnostic counters, only touched when `JX_CLEAN_ADD_STATS` is set.
    static CLEAN_ADD_STATS: std::cell::Cell<(u64, u64)> =
        const { std::cell::Cell::new((0, 0)) };

    static CLEAN_ADD_REPORTER: CleanAddReporter = CleanAddReporter;
}

struct CleanAddReporter;
impl Drop for CleanAddReporter {
    fn drop(&mut self) {
        let (hits, cold) = CLEAN_ADD_STATS.with(|c| c.get());
        eprintln!("JX_CLEAN_ADD hits={hits} cold={cold}");
    }
}

/// `2` = not read yet, `0` off, `1` on. A plain relaxed load on the hot path,
/// so the switch can also be flipped in-process by a differential test.
const CLEAN_ADD_AB_UNSET: u8 = 2;
static CLEAN_ADD_AB: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(CLEAN_ADD_AB_UNSET);
/// Same protocol for the diagnostic counters.
static CLEAN_ADD_STATS_ON: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(CLEAN_ADD_AB_UNSET);

/// Turn the CleanAdd lane on or off for this process (single-binary A/B).
///
/// Diagnostic control only: both arms produce the identical shape, slot,
/// descriptor and value — the lane only changes which code path reaches them.
#[inline]
pub fn set_clean_add_enabled(on: bool) {
    CLEAN_ADD_AB.store(if on { 1 } else { 0 }, std::sync::atomic::Ordering::Relaxed);
}

#[inline]
fn clean_add_enabled() -> bool {
    match CLEAN_ADD_AB.load(std::sync::atomic::Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var_os("JX_CLEAN_ADD").as_deref()
                != Some(std::ffi::OsStr::new("0"));
            CLEAN_ADD_AB.store(if on { 1 } else { 0 }, std::sync::atomic::Ordering::Relaxed);
            on
        }
    }
}

#[inline]
fn clean_add_counters_enabled() -> bool {
    match CLEAN_ADD_STATS_ON.load(std::sync::atomic::Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var_os("JX_CLEAN_ADD_STATS").is_some();
            if on {
                CLEAN_ADD_REPORTER.with(|_| {});
            }
            CLEAN_ADD_STATS_ON.store(if on { 1 } else { 0 }, std::sync::atomic::Ordering::Relaxed);
            on
        }
    }
}

/// Collect (and, with `JX_CLEAN_ADD_STATS=1`, print) the lane's hit / cold
/// counters. Diagnostic only: they change nothing about an answer.
#[inline]
pub fn set_clean_add_stats(on: bool) {
    if on {
        CLEAN_ADD_REPORTER.with(|_| {});
    }
    CLEAN_ADD_STATS_ON.store(if on { 1 } else { 0 }, std::sync::atomic::Ordering::Relaxed);
}

/// `(hits, cold)` for this thread: adds answered by the recorded proof, and
/// adds that had to derive (and record) it. Diagnostic only.
pub fn clean_add_stats() -> (u64, u64) {
    CLEAN_ADD_STATS.with(|c| c.get())
}

#[inline]
fn clean_add_note(hit: bool) {
    if clean_add_counters_enabled() {
        CLEAN_ADD_STATS.with(|c| {
            let (h, cold) = c.get();
            c.set(if hit { (h + 1, cold) } else { (h, cold + 1) });
        });
    }
}

#[inline]
fn clean_add_bucket(heap_id: u64, parent: u32, proto: u32, key: &[u8]) -> usize {
    ((heap_id as usize).wrapping_mul(0x517cc1b7)
        ^ (parent as usize).wrapping_mul(0x9e3779b1)
        ^ (proto as usize).wrapping_mul(0x85ebca6b)
        ^ (key.first().copied().unwrap_or(0) as usize).wrapping_mul(0x45d9f3b)
        ^ (key.last().copied().unwrap_or(0) as usize).wrapping_mul(0x119de1f3)
        ^ key.len().wrapping_mul(0x27d4eb2f))
        & (CLEAN_ADD_BUCKETS - 1)
}

/// Is `child_id` exactly `parent + [n]`?
///
/// This is the only thing that makes `h.shape_id = child; fields.push(v)`
/// equivalent to the generic transition: the child must carry the parent's
/// field list unchanged, in the same order, plus the added key, with the same
/// (ordinary, flags-free) descriptor shape. Retirement empties and renames a
/// released descriptor, and shape ids are never re-issued, so a cached child
/// that no longer satisfies this can only be stale — never a different shape
/// that happens to line up.
fn clean_add_child_matches(
    heap: &crate::reference::interpreter::Heap,
    parent: &crate::runtime::value::Shape,
    child_id: u32,
    n: &str,
) -> bool {
    let Some(child) = heap.get_shape(child_id) else { return false };
    let k = parent.field_names.len();
    child.flags == 0
        && child.name.starts_with("shape+")
        && child.field_names.len() == k + 1
        && child.field_types.len() == k + 1
        && child.field_names.last().is_some_and(|s| s == n)
        && child.field_names[..k] == parent.field_names[..]
}

/// Re-prove a recorded prototype-chain proof against the LIVE chain.
///
/// Every hop's shape id and every hop's [[Prototype]] link is compared, so a
/// property added to a prototype, an accessor installed anywhere, a delete or
/// a `setPrototypeOf` all invalidate the record. Object refs are indices that a
/// moving collection may reuse, which is harmless here: the chain is re-walked
/// from the receiver's LIVE link (that link is part of the probe key), so what
/// is verified is always the actual chain the receiver has right now.
/// O(1) form of [`clean_add_child_matches`] for a cached transition entry.
///
/// The entry was recorded only after the full prefix relation `child =
/// parent + [n]` was proven, shape ids are never reused, and a shape's
/// contents are immutable except when retirement empties them. So a live
/// child of the right length ending in `n` with the ordinary shape name is
/// still that child; the O(k) prefix comparison is not needed on every hit.
#[inline]
fn clean_add_child_matches_fast(
    heap: &crate::reference::interpreter::Heap,
    parent: &crate::runtime::value::Shape,
    child_id: u32,
    n: &str,
) -> bool {
    let Some(child) = heap.get_shape(child_id) else { return false };
    let k = parent.field_names.len();
    child.flags == 0
        && child.name.starts_with("shape+")
        && child.field_names.len() == k + 1
        && child.field_types.len() == k + 1
        && child.field_names.last().is_some_and(|s| s == n)
}

fn clean_add_chain_holds(
    heap: &crate::reference::interpreter::Heap,
    e: &CleanAddEntry,
) -> bool {
    let hops = e.hops as usize;
    if hops > CLEAN_ADD_MAX_HOPS {
        return false;
    }
    // The proof must start at the receiver's LIVE [[Prototype]] link (the
    // first hop is that link by construction; re-checking it here keeps the
    // verification self-contained).
    if hops > 0 && e.hop_ref[0] != e.proto_ref {
        return false;
    }
    for i in 0..hops {
        let Ok(h) = heap_get(heap, ObjectRef(e.hop_ref[i] as usize)) else {
            return false;
        };
        if h.shape_id != e.hop_shape[i] {
            return false;
        }
        if i + 1 < hops {
            if proto_of(h).map(|p| p.0 as u32) != Some(e.hop_ref[i + 1]) {
                return false;
            }
        } else if !e.terminal_data && proto_of(h).is_some() {
            return false;
        }
    }
    true
}

/// Prove, once, that the chain starting at `start` has no `«set»<n>`, no
/// `«get»<n>`, no `«m»<n>` and no non-writable row for `n`, and record the
/// hops that prove it.
///
/// Stops at the first inherited WRITABLE data row for `n` (`terminal_data`):
/// that row shadows everything above it and the write still creates an own
/// property on the receiver, exactly as `vm_set_prop_walk` breaks there.
/// Anything it cannot prove returns `None`, so the caller keeps the generic
/// route.
fn clean_add_chain_derive(
    heap: &crate::reference::interpreter::Heap,
    attrs: &crate::runtime::value::AttrTable,
    start: Option<ObjectRef>,
    n: &str,
) -> Option<(u8, bool, [u32; CLEAN_ADD_MAX_HOPS], [u32; CLEAN_ADD_MAX_HOPS])> {
    let mut cur = start;
    let mut hops = 0usize;
    let mut refs = [0u32; CLEAN_ADD_MAX_HOPS];
    let mut shapes = [0u32; CLEAN_ADD_MAX_HOPS];
    while let Some(c) = cur {
        if hops == CLEAN_ADD_MAX_HOPS || c.0 >= CLEAN_ADD_NO_PROTO as usize {
            return None;
        }
        let h = heap_get(heap, c).ok()?;
        if h.flags & crate::runtime::object::PROXY_INSTANCE != 0 {
            return None;
        }
        let shape = heap.get_shape(h.shape_id)?;
        // Only an ordinary, non-exotic shape may appear in a proven chain.
        // Everything else (arguments, class objects, wrappers, typed arrays,
        // module namespaces, dense-index objects, an array) keeps the
        // generic walk, which knows its own rules for it.
        if shape.flags != 0
            || !(shape.name == "Object" || shape.name.starts_with("shape+"))
        {
            return None;
        }
        let specials = crate::vm::ops_classes::cached_special_slots(heap, shape, n);
        if specials.blocks_clean_add() {
            return None;
        }
        let data = cached_own_field_slot(heap, shape, n);
        refs[hops] = c.0 as u32;
        shapes[hops] = h.shape_id;
        hops += 1;
        if data.is_some() {
            // An inherited data row decides the write here: it shadows the
            // rest of the chain, so nothing above it can turn this add into a
            // setter call — unless that row itself is non-writable.
            if matches!(
                attrs.get(&crate::vm::fast_hash::attr_key(c.0, n)),
                Some((false, _, _))
            ) {
                return None;
            }
            return Some((hops as u8, true, refs, shapes));
        }
        cur = proto_of(h);
    }
    Some((hops as u8, false, refs, shapes))
}

/// Builtin method table for special shape names (matches the reference
/// interpreter): Generator/Promise/iterator objects answer their methods,
/// TypedArrays answer values/keys/entries, Object.prototype answers toString,
/// Arrays answer push/pop/shift/unshift/slice (sound VM implementations
/// only), error objects answer toString/constructor. Shared by the plain
/// and the accessor-dispatch property walks.
/// Class objects expose their built-in fields in spec own-property order
/// (node: getOwnPropertyNames(C) === ["length", "name", "prototype", …]) even
/// though the internal shape stores them in a different slot order.
pub(crate) fn order_class_names(is_class: bool, names: &mut Vec<String>) {
    if !is_class {
        return;
    }
    let mut ordered: Vec<String> = Vec::new();
    for k in ["length", "name", "prototype"] {
        if let Some(pos) = names.iter().position(|n| n == k) {
            ordered.push(names.remove(pos));
        }
    }
    let mut rest = std::mem::take(names);
    ordered.append(&mut rest);
    *names = ordered;
}

/// Function objects expose `length` before `name` in their own-key order, and
/// everything else (Annex B `arguments`/`caller`, `prototype`, guest-added
/// properties) keeps its creation-order position (node:
/// getOwnPropertyNames(f) === ["length", "name", "arguments", "caller",
/// "prototype"], strict/arrow/method/bound/generator omit what they do not
/// create).
pub(crate) fn order_fn_names(is_fn: bool, names: &mut Vec<String>) {
    if !is_fn {
        return;
    }
    let mut ordered: Vec<String> = Vec::with_capacity(names.len());
    for k in ["length", "name"] {
        if let Some(pos) = names.iter().position(|n| n == k) {
            ordered.push(names.remove(pos));
        }
    }
    let mut rest = std::mem::take(names);
    ordered.append(&mut rest);
    *names = ordered;
}

/// `Some(plain)` when `n` is a string-keyed accessor slot name
/// (`«get»a`/`«set»a` → `"a"`). Symbol-keyed accessors (`«get»@@sym:…`) and
/// every other internal slot answer `None`.
pub(crate) fn accessor_slot_key(n: &str) -> Option<String> {
    for p in ["«get»", "«set»"] {
        if let Some(rest) = n.strip_prefix(p) {
            if !rest.starts_with("@@") {
                return Some(rest.to_string());
            }
        }
    }
    None
}

/// The canonical decimal spelling of `ops_iter::SYMBOL_ITERATOR`.
///
/// The `@@symbol:<id>` key suffix is compared as text (an exact
/// canonical-spelling compare, leading zeros included), and the previous form
/// formatted the `u64` into a fresh `String` on every `[Symbol.iterator]`
/// read. This constant is the identical byte string; the unit test below pins
/// it to `SYMBOL_ITERATOR` so the two can never drift.
const SYMBOL_ITERATOR_SUFFIX: &str = "18446744073709551613";

/// The `ObjectProto.<n>` method name for the six `Object.prototype` methods
/// this VM synthesizes, resolved from a static table.
///
/// The hot arms used `format!("ObjectProto.{n}")` for a string that is fully
/// known at compile time, paying the formatting machinery on every hit. The
/// table returns the identical byte string.
#[inline]
fn object_proto_method(n: &str) -> Option<&'static str> {
    Some(match n {
        "toString" => "ObjectProto.toString",
        "toLocaleString" => "ObjectProto.toLocaleString",
        "hasOwnProperty" => "ObjectProto.hasOwnProperty",
        "propertyIsEnumerable" => "ObjectProto.propertyIsEnumerable",
        "isPrototypeOf" => "ObjectProto.isPrototypeOf",
        "valueOf" => "ObjectProto.valueOf",
        _ => return None,
    })
}

/// A synthesized builtin method, **resolved without allocating**.
///
/// The name is kept as up to four borrowed pieces (an empty piece is skipped),
/// so the dominant `<shape>.<name>` families cost nothing to *resolve*. Only a
/// hop that actually returns the value materialises the `String` the
/// `Value::BuiltinMethod` payload owns, and it does so with exactly the needed
/// capacity instead of `format!`'s estimated one.
///
/// Eligibility, receiver kind and the final bytes are defined once, here:
/// [`builtin_method_for`] materialises this value, [`builtin_method_serves`]
/// only asks whether one exists, and neither can drift from the other.
#[derive(Clone, Copy)]
pub(crate) struct BuiltinMethodSpec<'a> {
    parts: [&'a str; 4],
    /// `true` for the `Error`-constructor arm, whose receiver is `Null`
    /// rather than the object the read started from.
    null_receiver: bool,
}

impl<'a> BuiltinMethodSpec<'a> {
    /// A name that is fully known at compile time.
    #[inline]
    fn named(name: &'a str) -> Self {
        Self { parts: [name, "", "", ""], null_receiver: false }
    }
    /// A name assembled from borrowed pieces (`""` pieces are skipped).
    #[inline]
    fn parts(parts: [&'a str; 4]) -> Self {
        Self { parts, null_receiver: false }
    }
    /// The same name, bound to `Null` instead of the read's receiver.
    #[inline]
    fn null_receiver(parts: [&'a str; 4]) -> Self {
        Self { parts, null_receiver: true }
    }
    /// The method name, as the exact byte string the previous `format!`/
    /// `to_string` forms produced.
    fn name(&self) -> String {
        let mut out = String::with_capacity(self.parts.iter().map(|p| p.len()).sum());
        for p in self.parts.iter() {
            out.push_str(p);
        }
        out
    }
    /// Materialise the `Value::BuiltinMethod` for a read whose receiver is
    /// `recv` (the receiver is boxed once; the payload shape is unchanged).
    pub(crate) fn value(&self, recv: &Value) -> Value {
        Value::BuiltinMethod {
            receiver: Box::new(if self.null_receiver { Value::Null } else { recv.clone() }),
            method: self.name(),
        }
    }
}

/// Resolve the builtin method a shape/name pair synthesizes, without building
/// its `Value` and without allocating.
pub(crate) fn builtin_method_spec<'a>(
    shape_name: &'a str,
    n: &'a str,
) -> Option<BuiltinMethodSpec<'a>> {

    // Two dominant ordinary-object shape families can ONLY synthesize the
    // ObjectProto methods listed below. A generic miss used to visit every
    // Temporal, iterator, error-constructor and collection-specialization
    // branch of the table before reaching `_ => None`, per prototype hop.
    // Keep the exact preexisting eligibility and method names for each
    // family; do not synthesize toString for `shape+`, which previously
    // inherited it normally rather than creating a virtual own method.
    if shape_name == "Object" {
        return object_proto_method(n).map(|m| BuiltinMethodSpec::named(m));
    }
    if shape_name.starts_with("shape+") {
        return match n {
            "hasOwnProperty" | "propertyIsEnumerable" | "isPrototypeOf"
            | "valueOf" | "toLocaleString" => object_proto_method(n).map(|m| BuiltinMethodSpec::named(m)),
            _ => None,
        };
    }

    if let Some(typ)=shape_name.strip_prefix("Temporal.") {
        let typ=typ.strip_suffix("Prototype").unwrap_or(typ);
        if crate::runtime::temporal::prototype_field_kind(typ,n)==Some(false) {
            return Some(BuiltinMethodSpec::parts(["Temporal.", typ, ".", n]));
        }
    }

    if let Some(t) = shape_name.strip_prefix("Temporal.") {
        let t=t.strip_suffix("Prototype").unwrap_or(t);
        if crate::runtime::temporal::extension_method(t,n) {
            return Some(BuiltinMethodSpec::parts(["Temporal.", t, ".", n]));
        }
    }

    if let Some(typ) = shape_name.strip_prefix("Temporal.") {
        let typ = typ.strip_suffix("Prototype").unwrap_or(typ);

        if matches!(
            typ,
            "PlainDate" | "PlainTime" | "PlainDateTime" | "PlainYearMonth"
        ) && matches!(n, "until" | "since" | "equals")
        {
            return Some(BuiltinMethodSpec::parts(["Temporal.", typ, ".", n]));
        }
    }


    if let Some(name) = shape_name.strip_prefix("Temporal.") {
        let name = name.strip_suffix("Prototype").unwrap_or(name);

        let allowed = (
            matches!(
                name,
                "PlainDate" | "PlainTime" | "PlainDateTime"
                    | "PlainYearMonth" | "PlainMonthDay" | "Duration"
            ) && matches!(n,"toString" | "toJSON")
        ) || (
            matches!(
                name,
                "PlainDate" | "PlainTime" | "PlainDateTime"
                    | "Duration"
            ) && matches!(n,"add" | "subtract")
         ) || (
            name == "Duration"
            && matches!(n,"round" | "total")
        ) || n == "valueOf";

        if allowed {
            return Some(BuiltinMethodSpec::parts(["Temporal.", name, ".", n]));
        }
    }

    match shape_name {
        // `Symbol.iterator` on iterable shapes (checked FIRST so the
        // typed-array arm below cannot shadow it): arrays get the live array
        // iterator, typed arrays their TA iterator, and iterator/generator
        // objects are their own iterator (return the receiver itself).
        // `Symbol.iterator` on iterable shapes: arrays get the live array
        // iterator (`Array.prototype.values`), and iterator/generator objects
        // are their own iterator (return the receiver itself).
        // No temporary String allocation for the overwhelmingly common
        // non-symbol property names. The suffix comparison remains an exact
        // canonical-spelling comparison, including leading zeros.
        sn if n.strip_prefix("@@symbol:").is_some_and(|suffix|
            suffix==SYMBOL_ITERATOR_SUFFIX) => {
            if crate::vm::helpers::is_typed_array_name(sn) {
                None // inherited from the materialized %TypedArray%.prototype
            } else {
                match sn {
                    "Array" | "ArrayPrototype" => Some(BuiltinMethodSpec::named("ArrayProto.values")),
                    // `Map.prototype[Symbol.iterator] === Map.prototype.entries`
                    // (ES §24.2.3.7) but `Set.prototype[Symbol.iterator] ===
                    // Set.prototype.values` (§24.3.3.7) — a Set iterates its
                    // values, not `[v, v]` pairs.
                    "Generator" | "ArrayIterator" | "StringIterator" | "RegExpStringIterator"
                    | "TAIterator" => {
                        Some(BuiltinMethodSpec::named("IteratorSelf"))
                    }
                    _ => None,
                }
            }
        }
        // Promise.prototype methods are materialized on the shared
        // prototype, not invented here. Deletion/redefinition must be
        // observable and ordinary prototype walking owns the property.
        "ArrayIterator" | "StringIterator" | "RegExpStringIterator" | "TAIterator" if n == "next" => {
            Some(BuiltinMethodSpec::parts([shape_name, ".next", "", ""]))
        }
        // BigInt is currently represented as canonical heap-backed primitive
        // data with a «digits» slot; supply the ECMA-402 intrinsic through
        // the same virtual method mechanism as other native primitives.
        "BigInt" if matches!(n,"toLocaleString"|"valueOf"|"toString") => {
            Some(BuiltinMethodSpec::parts(["BigInt.", n, "", ""]))
        }
        "Object" if matches!(n, "toString" | "toLocaleString") => Some(BuiltinMethodSpec::parts(["ObjectProto.", n, "", ""])),
        // A Proxy's [[Get]] trap is not dispatched by the accessor walk (it
        // needs resumable guest-call dispatch, which `CallMethod` has but a
        // plain lookup does not), so the prototype chain cannot supply
        // `Object.prototype.toString` the way it does for an Array or an
        // Error. Answer it here: without this arm a Proxy resolves `toString`
        // to `undefined` while still resolving `valueOf` (the catch-all arm
        // below), which makes ToPrimitive call `valueOf`, get the Proxy back
        // as an object, and throw instead of keying "[object Object]"
        // (node: `x[new Proxy({}, {})]`).
        "Proxy" if n == "toString" => Some(BuiltinMethodSpec::named("ObjectProto.toString")),
        // Date methods are now materialized on the shared Date prototype.
        // Do not bypass observable prototype overrides with virtual methods.
        // Object.prototype's other core methods (used by the test262
        // propertyHelper harness: hasOwnProperty / propertyIsEnumerable).
        "Object"
            if matches!(n, "hasOwnProperty" | "propertyIsEnumerable" | "isPrototypeOf" | "valueOf") =>
        {
            Some(BuiltinMethodSpec::parts(["ObjectProto.", n, "", ""]))
        }
        // Function.prototype: call/apply/bind (bind materialises a
        // BoundFunction object; see call_builtin "FunctionProto.bind").
        "FunctionPrototype" if matches!(n, "call" | "apply" | "bind" | "toString") => {
            Some(BuiltinMethodSpec::parts(["FunctionProto.", n, "", ""]))
        }
        // Heap-allocated closure objects (shape "Closure") answer
        // Function.prototype's call/apply/bind.
        "Closure" if matches!(n, "call" | "apply" | "bind") => {
            Some(BuiltinMethodSpec::parts(["FunctionProto.", n, "", ""]))
        }
        // Bound functions still answer call/apply (dispatch through the
        // bound target with the bound this/args).
        "BoundFunction" if matches!(n, "call" | "apply") => {
            Some(BuiltinMethodSpec::parts(["FunctionProto.", n, "", ""]))
        }
        // Array.prototype methods with sound VM implementations
        // (push/pop/shift/unshift/slice/join). map/filter/forEach take
        // callbacks and are deliberately NOT wired: their ops_arrays stubs
        // do not invoke the callback, so exposing them would answer wrongly.
        "Array" | "ArrayPrototype"
            if matches!(n, "push" | "pop" | "shift" | "unshift" | "slice" | "join" | "sort" | "indexOf" | "lastIndexOf" | "includes" | "at" | "reverse" | "fill" | "copyWithin" | "toReversed" | "toSorted" | "toSpliced" | "with") =>
        {
            Some(BuiltinMethodSpec::parts(["Array.", n, "", ""]))
        }
        // `Array.prototype.values/keys/entries` (values === [Symbol.iterator]).
        "ArrayPrototype" if matches!(n, "values" | "keys" | "entries") => {
            Some(BuiltinMethodSpec::parts(["ArrayProto.", n, "", ""]))
        }
        // Error objects (shape name is an error constructor name).
        sn if crate::vm::helpers::is_error_ctor(sn) => {
            if n == "toString" {
                Some(BuiltinMethodSpec::named("Error.toString"))
            } else if n == "constructor" {
                Some(BuiltinMethodSpec::null_receiver([sn, "", "", ""]))
            } else {
                None
            }
        }
        // Every object inherits Object.prototype's core methods. This VM's
        // Object.prototype is null, so the prototype walk cannot supply them;
        // answer them here for any shape the arms above did not claim (own
        // field lookup already ran, so a same-named own field still wins).
        _ if matches!(
            n,
            "hasOwnProperty" | "propertyIsEnumerable" | "isPrototypeOf" | "valueOf"
                | "toLocaleString"
        ) =>
        {
            object_proto_method(n).map(|m| BuiltinMethodSpec::named(m))
        }
        _ => None,
    }
}

/// The materialised form of [`builtin_method_spec`]: the `Value` a read of
/// `n` on a `shape_name` object would synthesize, or `None` when the shape
/// family does not synthesize one.
///
/// Unchanged signature and unchanged observable result — it is now a resolver
/// plus one construction, so a caller that only needs the *verdict* (an
/// override/deletion guard, a `has_prop` gate, a descriptor-merge refusal)
/// can ask [`builtin_method_serves`] instead and allocate nothing.
pub(crate) fn builtin_method_for(shape_name: &str, n: &str, recv: &Value) -> Option<Value> {
    builtin_method_spec(shape_name, n).map(|spec| spec.value(recv))
}

/// `builtin_method_for(shape_name, n, _).is_some()`, without the allocation.
///
/// The verdict is independent of the receiver (the receiver only travels into
/// the payload), so this answers exactly the question the `is_some()` callers
/// were asking, from the same arm table.
pub(crate) fn builtin_method_serves(shape_name: &str, n: &str) -> bool {
    builtin_method_spec(shape_name, n).is_some()
}

/// Read `fields[idx]` of object `o` (heap-safe).
fn h_get_field(heap: &Heap, o: ObjectRef, idx: usize) -> Result<Value, String> {
    Ok(crate::vm::helpers::heap_get(heap, o)?.fields[idx].clone())
}

/// The `name` property of a builtin function value: the last dotted
/// segment of the method (`Object.keys` → `"keys"`,
/// `String.prototype.charAt` → `"charAt"`), or the whole method name for a
/// constructor (`TypeError` → `"TypeError"`). Namespace objects (Math, JSON,
/// Reflect) are not functions and have no `name` — they answer `undefined`,
/// as in node.
fn typed_array_prototype_shape(name:&str)->bool{
    name.strip_suffix("Prototype").is_some_and(|base|matches!(base,"ArrayBuffer"|"SharedArrayBuffer"|"DataView"|"TypedArray")||crate::vm::helpers::is_typed_array_name(base))
}

pub(crate) fn reflect_method(n:&str)->bool {
    matches!(n,"apply"|"construct"|"defineProperty"|"deleteProperty"|"get"|"getOwnPropertyDescriptor"|"getPrototypeOf"|"has"|"isExtensible"|"ownKeys"|"preventExtensions"|"set"|"setPrototypeOf")
}

/// Borrowed twin of [`builtin_fn_name`]: the `Function.prototype.name` of a
/// builtin function value, computed without materialising it.
///
/// Every arm that can name the builtin from bytes it already has answers
/// `Cow::Borrowed`, so the dominant `<shape>.<name>` case (and the whole-value
/// passthrough) allocates nothing. Only three families own a `String` — a
/// `RegExp.[Symbol.x]` method, a legacy `RegExp` accessor and an
/// ArrayBuffer/DataView/TypedArray accessor — plus `Intl`, whose metadata is
/// already an owned `String`.
///
/// [`builtin_fn_name`] is exactly `into_owned` of this value and
/// [`builtin_fn_name_is_some`] is exactly `is_some` of it, so the three entry
/// points can never disagree about which method names are function names.
pub(crate) fn builtin_fn_name_ref(method: &str) -> Option<std::borrow::Cow<'_, str>> {
    use std::borrow::Cow;
    // Native functions carry home-realm provenance in a reversible tag.
    // Their ECMAScript callability and standard name/length metadata are
    // determined by the underlying builtin, never by the provenance tag.
    // Preserve the tag on the VALUE for actual home-realm dispatch.
    let method = crate::vm::realms::split_realm_builtin(method)
        .map(|(_, base)| base).unwrap_or(method);
if method=="ErrorProto.get stack"{return Some(Cow::Borrowed("get stack"));}
// %ThrowTypeError% is an anonymous built-in function object (ES
// RestrictedFunctionProperties): its `name` is the empty string.
if method=="ThrowTypeError"{return Some(Cow::Borrowed(""));}
if method=="ErrorProto.set stack"{return Some(Cow::Borrowed("set stack"));}
if method=="ObjectProto.__proto__get"{return Some(Cow::Borrowed("get __proto__"));}
if method=="ObjectProto.__proto__set"{return Some(Cow::Borrowed("set __proto__"));}
if method=="Symbol.get description"{return Some(Cow::Borrowed("get description"));}
if let Some((name,_))=crate::vm::intl_support::intl_function_metadata(method){return Some(Cow::Owned(name));}
if method=="FunctionProto.hasInstance"{return Some(Cow::Borrowed("[Symbol.hasInstance]"));}
if method=="DateProto.[Symbol.toPrimitive]"{return Some(Cow::Borrowed("[Symbol.toPrimitive]"));}
if let Some(symbol)=method.strip_prefix("RegExp.[Symbol.").and_then(|s|s.strip_suffix(']')){
    return Some(Cow::Owned(format!("[Symbol.{symbol}]")));
}
if method=="StringProto.values"{return Some(Cow::Borrowed("[Symbol.iterator]"));}
if let Some(n)=method.strip_prefix("RegExpLegacy.get "){return Some(Cow::Owned(format!("get {n}")));}
if let Some(n)=method.strip_prefix("RegExpLegacy.set "){return Some(Cow::Owned(format!("set {n}")));}
if let Some(name)=method.strip_prefix("AB.get ").or_else(||method.strip_prefix("SAB.get ")).or_else(||method.strip_prefix("DV.get ")).or_else(||method.strip_prefix("TA.get ")){return Some(Cow::Owned(format!("get {name}")));}
if method=="IteratorProto.identity"{return Some(Cow::Borrowed("[Symbol.iterator]"));}
if method=="IteratorProto.get [Symbol.toStringTag]"{return Some(Cow::Borrowed("get [Symbol.toStringTag]"));}
if matches!(method,"Map.get [Symbol.species]"|"Set.get [Symbol.species]"|"Promise.get [Symbol.species]"
    |"Array.get [Symbol.species]"|"ArrayBuffer.get [Symbol.species]"
    |"SharedArrayBuffer.get [Symbol.species]"
    |"RegExp.get [Symbol.species]"|"TypedArray.get [Symbol.species]"){
    return Some(Cow::Borrowed("get [Symbol.species]"));
}
if method=="IteratorProto.set [Symbol.toStringTag]"{return Some(Cow::Borrowed("set [Symbol.toStringTag]"));}
if method=="AsyncIteratorProto.identity"{return Some(Cow::Borrowed("[Symbol.asyncIterator]"));}
if method=="AsyncIteratorProto.[Symbol.asyncDispose]"{return Some(Cow::Borrowed("[Symbol.asyncDispose]"));}
if method=="IteratorProto.dispose"{return Some(Cow::Borrowed("[Symbol.dispose]"));}
if matches!(method, "PromiseInternal.resolve" | "PromiseInternal.reject" | "PromiseInternal.capability")
    || method.starts_with("PromiseInternal.combineElement")
    || method=="PromiseInternal.combineRejectCapability" {
    return Some(Cow::Borrowed(""));
}
// The lowerer's `new:X` construction markers and internal «…» markers are
// never observable as function values.
if method.starts_with("new:") || method.starts_with('«') {
    return None;
}
if let Some((_, last)) = method.rsplit_once('.') {
    return (!last.is_empty()).then(|| Cow::Borrowed(last));
}
if matches!(
    method,
    "Math" | "JSON" | "Reflect" | "Atomics" | "Temporal" | "Intl"
) {
    return None;
}
Some(Cow::Borrowed(method))
}

/// `builtin_fn_name(method).is_some()` without building the name.
///
/// Callers that only ask *whether* a builtin method value is a function (the
/// callability tests, the `Function.prototype` inheritance guard and the
/// descriptor/delete eligibility gates) do not need the bytes, and the answer
/// used to cost one `String` allocation plus a free on every hit.
pub(crate) fn builtin_fn_name_is_some(method: &str) -> bool {
    builtin_fn_name_ref(method).is_some()
}

/// Whether a native function value's own `name`/`length` are served virtually.
///
/// [[Get]], [[GetOwnProperty]], [[Set]] and [[Delete]] must answer this the same
/// way: the descriptor path reports these rows as `writable: false`, so a write
/// that does not consult the same predicate invents a real own row which then
/// shadows the virtual one (test262's `verifyProperty` probes writability by
/// assigning and configurability by deleting, so a mismatch shows up as two
/// bogus failures).
pub(crate) fn builtin_has_fn_metadata(method:&str)->bool{
    crate::runtime::temporal::function_metadata(method).is_some()
        || collection_function_metadata(method).is_some()
        || crate::vm::intl_support::intl_function_metadata(method).is_some()
        || (builtin_fn_name_is_some(method) && builtin_fn_length(method).is_some())
}

pub fn builtin_fn_name(method: &str) -> Option<String> {
    builtin_fn_name_ref(method).map(std::borrow::Cow::into_owned)
}

/// The `length` property (arity) of a builtin function value. Only the
/// builtins test262 actually inspects are tabulated; an unknown builtin
/// answers `undefined` rather than a guessed arity.
// Native function metadata is currently virtual. Keep eligibility shared
// between descriptor reads, dispatch and deletion for migrated collections.
pub(crate) fn collection_function_metadata(method:&str)->Option<(String,u32)>{
    // All implemented Array builtins are native function objects with
    // configurable, non-writable, non-enumerable name/length properties.
    // Virtual descriptor reads, [[Set]], [[Delete]], and [[OwnPropertyKeys]]
    // must agree on the same eligibility, including search and mutation
    // methods. A value-only metadata lookup is not sufficient.
    if matches!(method,
        "Array.sort"|"Array.indexOf"|"Array.lastIndexOf"|"Array.includes"|"Array.at"
        |"Array.push"|"Array.pop"|"Array.shift"|"Array.unshift"
        |"Array.slice"|"Array.join"
    ){
        return Some((builtin_fn_name(method)?,builtin_fn_length(method)? as u32));
    }
    if method=="ArrayBuffer.isView"{
        return Some(("isView".into(),1));
    }
    if matches!(method,"Error.toString"|"Number.toLocaleString"|"Number.toString"|"Number.toFixed"|"Number.toExponential"|"Number.toPrecision"|"BigInt.toLocaleString"|"BigInt.valueOf")
        || (method.starts_with("String.") && builtin_fn_length(method).is_some())
        || matches!(method,"RegExp.[Symbol.match]"|"RegExp.[Symbol.search]"|"RegExp.[Symbol.split]"|"RegExp.[Symbol.replace]"|"RegExp.[Symbol.matchAll]"|"RegExpStringIterator.next"
            |"Array.reverse"|"Array.fill"|"Array.copyWithin"|"Array.toReversed"|"Array.toSorted"|"Array.toSpliced"|"Array.with") {
        return Some((builtin_fn_name(method)?, builtin_fn_length(method)? as u32));
    }
    if !matches!(method,"Iterator"|"Object.fromEntries"|"Map"|"Set"|"WeakMap"|"WeakSet"|"Map.get [Symbol.species]"|"Set.get [Symbol.species]"|"AsyncIteratorProto.identity"|"AsyncIteratorProto.[Symbol.asyncDispose]"|"Array.fromAsync"|"Object.groupBy"|"Map.groupBy"|"Iterator.from"|"Iterator.concat"|"Iterator.zip"|"Iterator.zipKeyed"|"IteratorProto.identity"|"IteratorProto.dispose") && !method.starts_with("IteratorProto.") && !method.starts_with("IteratorHelper.") && !method.starts_with("IteratorWrapper.") && !matches!(method,"MapIterator.next"|"SetIterator.next"|"ArrayIterator.next"|"StringIterator.next"|"Symbol.for"|"Symbol.keyFor"|"Array.forEach"|"Array.some"|"Array.every"|"Array.find"|"Array.findIndex"|"Array.findLast"|"Array.findLastIndex"|"Array.reduce"|"Array.reduceRight"|"Array.map"|"Array.filter"|"Array.flat"|"Array.flatMap"|"Array.concat"|"Array.from"|"Array.toString")
        && !method.starts_with("AsyncGenerator.") && !method.starts_with("DateProto.") && !method.starts_with("Date.") && !method.starts_with("TA.") && !method.starts_with("StringHTML.") && !matches!(method,"String.trim"|"String.trimStart"|"String.trimEnd"|"String.padStart"|"String.padEnd") && !method.starts_with("RE.get ") && !matches!(method,"RegExp.test"|"RegExp.exec"|"RegExp.toString"|"RegExp.compile") && !method.starts_with("Uint8Proto.") && !matches!(method,"Uint8Array.fromBase64"|"Uint8Array.fromHex") && method!="TAIterator.next" && !method.starts_with("DataView.") && !matches!(method,"ArrayBuffer.resize"|"SharedArrayBuffer.grow"|"ArrayBuffer.transfer"|"ArrayBuffer.transferToFixedLength"|"ArrayBuffer.transferToImmutable") && !["MapProto.","SetProto.","WeakMapProto.","WeakSetProto."].iter().any(|p|method.starts_with(p)){
        return None;
    }
    Some((builtin_fn_name(method)?,builtin_fn_length(method)? as u32))
}

// Only virtual Object functions with registered arity participate here.
fn object_function_metadata(method:&str)->bool{
    (method=="Object"||method.starts_with("Object.")||method.starts_with("ObjectProto."))
        && builtin_fn_length(method).is_some()
}

pub fn builtin_fn_length(method: &str) -> Option<i32> {
    // Native functions carry home-realm provenance in a reversible tag.
    // Their ECMAScript callability and standard name/length metadata are
    // determined by the underlying builtin, never by the provenance tag.
    // Preserve the tag on the VALUE for actual home-realm dispatch.
    let method = crate::vm::realms::split_realm_builtin(method)
        .map(|(_, base)| base).unwrap_or(method);
    if method=="TypedArray" { return Some(0); }
    if method=="DataView" { return Some(1); }
    if crate::vm::helpers::is_typed_array_name(method){return Some(3);}
    if let Some((_,len))=crate::vm::intl_support::intl_function_metadata(method){return Some(len);}
    if matches!(method,"RegExp.test"|"RegExp.exec"|"RegExp.[Symbol.match]"|"RegExp.[Symbol.search]"|"RegExp.[Symbol.matchAll]"|"String.matchAll"){return Some(1);}
    if method=="RegExpStringIterator.next"{return Some(0);}
    if matches!(method,"RegExp.[Symbol.split]"|"RegExp.[Symbol.replace]"){return Some(2);}
    if method=="RegExp.toString"{return Some(0);}
    if method=="RegExp.compile"{return Some(2);}
    if method=="$262.IsHTMLDDA"{return Some(0);}
    if method=="Array.toLocaleString"{return Some(0);}
    if method=="StringProto.values"{return Some(0);}
    if method=="Date"{return Some(7);}
    // %ThrowTypeError% takes no parameters.
    if method=="ThrowTypeError"{return Some(0);}
    if method=="Iterator"{return Some(0);}
    if matches!(method,"Map.get [Symbol.species]"|"Set.get [Symbol.species]"|"Promise.get [Symbol.species]"
        |"Array.get [Symbol.species]"|"ArrayBuffer.get [Symbol.species]"
        |"SharedArrayBuffer.get [Symbol.species]"
        |"RegExp.get [Symbol.species]"|"TypedArray.get [Symbol.species]"){return Some(0);}
    if method=="Iterator.from"{return Some(1);}
    if method=="Iterator.concat"{return Some(0);}
    if method=="Iterator.zip"||method=="Iterator.zipKeyed"{return Some(1);}
    if method=="Map.groupBy"||method=="Object.groupBy"{return Some(2);}
    if method=="Object.fromEntries"{return Some(1);}
    if method=="Array.fromAsync"{return Some(1);}
    if method=="Array.flat"{return Some(0);}
    if matches!(method,"Array.pop"|"Array.shift"){return Some(0);}
    if matches!(method,"Array.push"|"Array.unshift"|"Array.join"){return Some(1);}
    if method=="Array.slice"{return Some(2);}
    if matches!(method,"AsyncIteratorProto.identity"|"AsyncIteratorProto.[Symbol.asyncDispose]"){return Some(0);}
    if method=="IteratorProto.identity"||method=="IteratorProto.dispose"||method.starts_with("IteratorHelper.")||method.starts_with("IteratorWrapper."){return Some(0);}
    if matches!(method,"IteratorProto.get constructor"|"IteratorProto.get [Symbol.toStringTag]"){return Some(0);}
    if matches!(method,"IteratorProto.set constructor"|"IteratorProto.set [Symbol.toStringTag]"){return Some(1);}
    if let Some(m)=method.strip_prefix("IteratorProto."){return Some(match m{"toArray"=>0,"reduce"=>1,"take"|"drop"|"map"|"filter"|"flatMap"|"some"|"every"|"find"|"forEach"|"includes"|"join"|"chunks"|"windows"=>1,_=>return None});}
    if method.starts_with("RegExpLegacy.get "){return Some(0);}
    if method.starts_with("RegExpLegacy.set "){return Some(1);}
    if method.starts_with("RE.get "){return Some(0);}
    if let Some(m)=method.strip_prefix("DateProto."){
        if m=="[Symbol.toPrimitive]"||m=="toJSON"{return Some(1);}
        if !crate::runtime::date::METHODS.contains(&m){return None;}
        return Some(match m{
            "setHours"|"setUTCHours"=>4,
            "setMinutes"|"setUTCMinutes"|"setFullYear"|"setUTCFullYear"=>3,
            "setSeconds"|"setUTCSeconds"|"setMonth"|"setUTCMonth"=>2,
            "setTime"|"setMilliseconds"|"setUTCMilliseconds"|"setDate"|"setUTCDate"|"setYear"=>1,
            _=>0,
        });
    }

    if let Some(m)=method.strip_prefix("StringHTML."){
        return crate::runtime::annex_b_strings::tag_and_attr(m).ok().map(|(_,attr)|if attr.is_some(){1}else{0});
    }
    if matches!(method,"Uint8Array.fromBase64"|"Uint8Array.fromHex"|"Uint8Proto.setFromBase64"|"Uint8Proto.setFromHex"){return Some(1);}
    if matches!(method,"Uint8Proto.toBase64"|"Uint8Proto.toHex"){return Some(0);}
    if matches!(method,"Number.toString"|"Number.toFixed"|"Number.toExponential"|"Number.toPrecision"){return Some(1);}
    if method=="Error.toString"{return Some(0);}
    if method=="ErrorProto.get stack"{return Some(0);}
    if method=="ErrorProto.set stack"{return Some(1);}
    if matches!(method,"Number.toLocaleString"|"BigInt.toLocaleString"|"BigInt.valueOf"){return Some(0);}
    if method=="BigInt.toString"{return Some(1);}
    if matches!(method,"Array.toString"|"Array.toReversed"|"Array.reverse"){return Some(0);}
    if method=="Array.copyWithin"{return Some(2);}
    if method=="Array.fill"{return Some(1);}
    if matches!(method,"Array.toSpliced"|"Array.with"){return Some(2);}
    if method=="Array.toSorted"{return Some(1);}
    if method=="Array.splice"{return Some(2);}
    if method=="TA.toLocaleString"{return Some(0);}
    if method=="TA.join"{return Some(1);}
    if method=="TA.from"{return Some(1);}
    if method=="TA.of"{return Some(0);}
    if matches!(method,"TA.sort"|"TA.toSorted"){return Some(1);}
    if method=="TA.with"{return Some(2);}
    if method=="TA.toReversed"{return Some(0);}
    if matches!(method,"TA.includes"|"TA.indexOf"|"TA.lastIndexOf"){return Some(1);}
    if matches!(method,"TA.slice"|"TA.subarray"){return Some(2);}
    if matches!(method,"TA.set"|"TA.reverse"|"TA.fill"|"TA.copyWithin"|"TA.at"){return Some(match method{"TA.reverse"=>0,"TA.copyWithin"=>2,_=>1});}
    if matches!(method,"TA.map"|"TA.filter"|"TA.forEach"|"TA.some"|"TA.every"|"TA.find"|"TA.findIndex"|"TA.findLast"|"TA.findLastIndex"|"TA.reduce"|"TA.reduceRight"){return Some(1);}
    if matches!(method,"TA.values"|"TA.keys"|"TA.entries"|"TAIterator.next"){return Some(0);}
    if method=="ArrayBuffer.isView"{return Some(1);}
    if matches!(method,"ArrayBuffer.transfer"|"ArrayBuffer.transferToFixedLength"|"ArrayBuffer.transferToImmutable"){return Some(0);}
    if matches!(method,"ArrayBuffer.resize"|"SharedArrayBuffer.grow"){return Some(1);}
    if matches!(method,"ArrayBuffer.slice"|"SharedArrayBuffer.slice"|"ArrayBuffer.sliceToImmutable"){return Some(2);}
    if let Some(m)=method.strip_prefix("DataView."){
        let write=m.starts_with("set");
        if m.strip_prefix(if write{"set"}else{"get"}).and_then(crate::runtime::buffer::ElemType::from_dataview_suffix).is_some(){return Some(if write{2}else{1});}
    }

let n: i32 = match method {
    // Error constructors (spec: message parameter only).
    "Error" | "TypeError" | "RangeError" | "SyntaxError" | "ReferenceError" | "EvalError"
    | "URIError" => 1,
    "SuppressedError" => 3,
    "WeakRefProto.deref" | "DisposableStack" | "AsyncDisposableStack" => 0,
    "FinalizationRegistryProto.register" => 2,
    "FinalizationRegistryProto.unregister" => 1,
    "AggregateError" => 2,
    // Constructors.
    // `Symbol ( description )` — the parameter is optional, so the length is 0.
    "Symbol" => 0,
    // `RegExp ( pattern, flags )` — two parameters.
    "RegExp" => 2,
    "Object" | "Array" | "Function" | "GeneratorFunction" | "AsyncFunction"
    | "AsyncGeneratorFunction" | "BigInt" | "String" | "Number" | "Boolean"
    | "Promise" | "WeakRef" | "FinalizationRegistry" | "ArrayBuffer" | "SharedArrayBuffer" => 1,
    "Map" | "Set" | "WeakMap" | "WeakSet" => 0,
    "Proxy" | "Proxy.revocable" => 2,
    // Global functions.
    "eval" | "parseFloat" | "isNaN" | "isFinite" | "encodeURIComponent" | "decodeURIComponent"
    | "encodeURI" | "decodeURI" | "escape" | "unescape" | "print" => 1,
    "RegExp.escape" => 1,
    // Atomics is a namespace of nonconstructors, each with a canonical arity.
    "Atomics.pause" => 0,
    "Atomics.isLockFree" => 1,
    "Atomics.load" => 2,
    "Atomics.wait" | "Atomics.waitAsync" | "Atomics.compareExchange" => 4,
    "Atomics.store" | "Atomics.exchange" | "Atomics.add"
    | "Atomics.sub" | "Atomics.and" | "Atomics.or"
    | "Atomics.xor" | "Atomics.notify" => 3,
    "parseInt" | "BigInt.asIntN" | "BigInt.asUintN" => 2,
    "Error.isError" => 1,
    // Object statics.
    "Object.keys" | "Object.values" | "Object.entries" | "Object.getPrototypeOf"
    | "Object.getOwnPropertyNames" | "Object.getOwnPropertySymbols" | "Object.freeze" | "Object.seal" | "Object.preventExtensions"
    | "Object.isExtensible" | "Object.isSealed" | "Object.isFrozen" => 1,
    "Object.getOwnPropertyDescriptor" | "Object.assign" | "Object.setPrototypeOf"
    | "Object.create" | "Object.is" | "Object.defineProperties" | "Object.hasOwn" => 2,
    "Object.getOwnPropertyDescriptors" => 1,
    "Object.defineProperty" => 3,
    "Reflect.getPrototypeOf"|"Reflect.isExtensible"|"Reflect.ownKeys"|"Reflect.preventExtensions"=>1,
    "Reflect.get"|"Reflect.getOwnPropertyDescriptor"|"Reflect.has"|"Reflect.deleteProperty"|"Reflect.setPrototypeOf"|"Reflect.construct"=>2,
    "Reflect.set"|"Reflect.defineProperty"|"Reflect.apply"=>3,

    // Array statics.
    "Array.isArray" | "Array.from" => 1,
    // `Array.of ( ...items )` is variadic, so its length is 0.
    "Array.of" => 0,
    // The three Array iterator methods take no arguments.
    "ArrayProto.entries" | "ArrayProto.keys" | "ArrayProto.values" => 0,
    "Array.indexOf" | "Array.lastIndexOf" | "Array.includes" | "Array.at" | "Array.sort" | "Array.forEach" | "Array.some" | "Array.every" | "Array.find" | "Array.findIndex" | "Array.findLast" | "Array.findLastIndex" | "Array.reduce" | "Array.reduceRight" | "Array.map" | "Array.filter" | "Array.flatMap" | "Array.concat" => 1,
    // Math (variadic ones report their fixed arity, as in node).
    "Math.abs" | "Math.acos" | "Math.acosh" | "Math.asin" | "Math.asinh" | "Math.atan"
    | "Math.atanh" | "Math.cbrt" | "Math.ceil" | "Math.clz32" | "Math.cos" | "Math.cosh"
    | "Math.exp" | "Math.expm1" | "Math.floor" | "Math.fround" | "Math.f16round" | "Math.log" | "Math.log1p"
    | "Math.log2" | "Math.log10" | "Math.round" | "Math.sign" | "Math.sin" | "Math.sinh"
    | "Math.sqrt" | "Math.tan" | "Math.tanh" | "Math.trunc" | "Math.sumPrecise" => 1,
    "Math.atan2" | "Math.hypot" | "Math.imul" | "Math.max" | "Math.min" | "Math.pow" => 2,
    "Math.random" => 0,
    "ObjectProto.__proto__get"
    | "ObjectProto.toString" | "ObjectProto.toLocaleString" | "ObjectProto.valueOf"
    | "String.valueOf" | "Number.valueOf" | "Boolean.valueOf" | "Symbol.valueOf" | "Symbol.toString" | "Symbol.get description" | "String.toString" |
    "String.trim" | "String.trimStart" | "String.trimEnd" | "String.toLowerCase" | "String.toUpperCase" |
    "String.toLocaleLowerCase" | "String.toLocaleUpperCase" | "String.normalize"
    | "String.isWellFormed" | "String.toWellFormed" => 0,
    "String.slice" | "String.substring" | "String.substr" | "String.split" => 2,
    // `match`/`search` are arity-1 like `matchAll`: without an entry here the
    // method carries no own `length` at all (test262 S15.5.4.10_A9).
    "String.match" | "String.search" |
    "String.concat" | "String.includes" | "String.startsWith" | "String.endsWith" |
    "String.repeat" | "String.padStart" | "String.padEnd" | "String.charAt"
    | "String.charCodeAt" | "String.codePointAt" | "String.localeCompare" | "String.at"
    | "String.indexOf" | "String.lastIndexOf" => 1,
    "ObjectProto.__proto__set" => 1,
    "ObjectProto.__lookupGetter__" | "ObjectProto.__lookupSetter__" => 1,
    "ObjectProto.__defineGetter__" | "ObjectProto.__defineSetter__" => 2,
    "String.split" | "String.replace" | "String.replaceAll" => 2,
    "ObjectProto.hasOwnProperty" | "ObjectProto.propertyIsEnumerable" | "ObjectProto.isPrototypeOf" => 1,
    "Symbol.toPrimitive" => 1,
    // JSON.
    "JSON.rawJSON" | "JSON.isRawJSON" => 1,
    "JSON.parse" => 2,
    "JSON.stringify" => 3,
    // Promise statics, prototype methods and resolving functions.
    "Promise.reject" | "Promise.resolve" | "Promise.all" | "Promise.race"
    | "Promise.allSettled" | "Promise.any" | "Promise.allKeyed" | "Promise.allSettledKeyed"
    | "Promise.catch" | "Promise.finally"
    | "PromiseInternal.resolve" | "PromiseInternal.reject"
    | "PromiseInternal.combineElementFulfill"
    | "PromiseInternal.combineElementReject"
    | "PromiseInternal.combineRejectCapability" => 1,
    "Promise.then" | "PromiseInternal.capability" => 2,
    "Promise.withResolvers" => 0,
    "DisposableStackProto.use" | "DisposableStackProto.defer"
    | "AsyncDisposableStackProto.use" | "AsyncDisposableStackProto.defer" => 1,
    "DisposableStackProto.adopt" | "AsyncDisposableStackProto.adopt" => 2,
    "DisposableStackProto.dispose" | "DisposableStackProto.move" | "DisposableStackProto.get disposed"
    | "AsyncDisposableStackProto.disposeAsync" | "AsyncDisposableStackProto.move" | "AsyncDisposableStackProto.get disposed" => 0,
    "Promise.try" => 1,
    "AsyncGenerator.next" | "AsyncGenerator.return" | "AsyncGenerator.throw" => 1,
    "AB.get byteLength" | "AB.get maxByteLength" | "AB.get resizable" | "AB.get detached" | "AB.get immutable"
    | "SAB.get byteLength" | "SAB.get maxByteLength" | "SAB.get growable"
    | "DV.get buffer" | "DV.get byteLength" | "DV.get byteOffset"
    | "TA.get buffer" | "TA.get byteLength" | "TA.get byteOffset" | "TA.get length" | "TA.get [Symbol.toStringTag]" => 0,
    "FunctionProto.hasInstance" => 1,
    // Function.prototype.
    "FunctionProto.toString" => 0,
    "FunctionProto.call" | "FunctionProto.bind" => 1,
    "FunctionProto.apply" => 2,
    // Number statics.
    "Number.isNaN" | "Number.isFinite" | "Number.isInteger" | "Number.isSafeInteger"
    | "Number.parseFloat" => 1,
    "Number.parseInt" => 2,
    // Symbol statics.
    "Symbol.for" | "Symbol.keyFor" => 1,
    // Date statics.
    "Date.now" => 0,
    "Date.parse" => 1,
    "Date.UTC" => 7,
    // Map / Set prototype methods (spec arities).
    "MapIterator.next" | "SetIterator.next" | "ArrayIterator.next" | "StringIterator.next"
    | "MapProto.get size" | "SetProto.get size" => 0,
    "MapProto.forEach" | "SetProto.forEach" => 1,
    "MapProto.set" | "WeakMapProto.set" | "MapProto.getOrInsert" | "WeakMapProto.getOrInsert" | "MapProto.getOrInsertComputed" | "WeakMapProto.getOrInsertComputed" => 2,
    "WeakMapProto.get" | "WeakMapProto.has" | "WeakMapProto.delete" | "WeakSetProto.add" | "WeakSetProto.has" | "WeakSetProto.delete" => 1,
    "MapProto.get" | "MapProto.has" | "MapProto.delete" | "SetProto.add" | "SetProto.has"
    | "SetProto.delete" => 1,
    "SetProto.union" | "SetProto.intersection" | "SetProto.difference" | "SetProto.symmetricDifference" | "SetProto.isSubsetOf" | "SetProto.isSupersetOf" | "SetProto.isDisjointFrom" => 1,
    "MapProto.clear" | "SetProto.clear" | "MapProto.keys" | "MapProto.values"
    | "MapProto.entries" | "SetProto.keys" | "SetProto.values" | "SetProto.entries" => 0,
    // String statics.
    "String.fromCharCode" | "String.fromCodePoint" | "String.raw" => 1,
    _ => return None,
};
Some(n)
}

/// Outcome of testing ONE inherited hop for the `[[Set]]` of a native function
/// value (ES §10.1.9 step 4 / `OrdinarySetWithOwnDescriptor`): a decided
/// verdict (an inherited setter to call, or a refusal), "create the property on
/// the receiver" because a WRITABLE data row was found, or "keep walking".
enum BuiltinSetHop {
    Verdict(crate::vm::ops_classes::SetOutcome),
    Create,
    Next,
}

/// Unique across evaluations and realms, including GC object movement.
/// Private name keys are never exposed as ordinary JS string properties.
pub(crate) fn fresh_class_private_brand() -> Value {
    static NEXT_CLASS_PRIVATE_BRAND: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(1_000_000_000_000);
    let id=NEXT_CLASS_PRIVATE_BRAND.fetch_add(1,
        std::sync::atomic::Ordering::Relaxed);
    Value::String(format!("«p{id}»").into())
}

impl Interpreter {
    /// Allocate an ordinary object with the empty base shape and Object.prototype as proto.
    /// Contract `new_object rd`: alloc yes (safepoint), no reentrancy.
    pub fn vm_new_object(&mut self) -> Result<Value, String> {
        let shape = self.object_shape();
        let obj = self.heap.allocate(shape, 0);
        // OrdinaryObjectCreate uses the executing guest function's intrinsic
        // Object.prototype, not the realm of the calling/capturing function.
        // Only a foreign realm (index > 0) can change the intrinsic
        // prototype; skip the frame/function-realm walk when none exists.
        let home = if self.realms.len() <= 1 { 0 } else { self.vm_current_guest_realm() };
        let proto=if home==0 {self.object_prototype()}
            else {self.vm_realm_prototype(home,"Object")?};
        crate::vm::helpers::set_proto_link(crate::vm::helpers::heap_get_mut(&mut self.heap, obj)?, Some(proto));
        Ok(Value::Object(obj))
    }

    /// Allocate an error object: shape `<name>` (an error-constructor name),
    /// with an own `message` field only when a message argument was supplied
    /// — the same layout the reference interpreter uses, so `e.name` /
    /// `e.message` / `e.toString()` behave identically.
    ///
    /// Spec (ES §20.5.1.1 / §20.5.6.1): an instance has NO own `message` when
    /// the constructor is called without one (`new Error()`), and NO own
    /// `name` at all — both live on the prototypes, which carry the defaults
    /// (`Error.prototype.message === ""`, `TypeError.prototype.name ===
    /// "TypeError"`). `message` is a writable, NON-enumerable, configurable
    /// data property, so `Object.keys`/`JSON.stringify` see nothing. Alloc: yes.
    pub fn vm_make_error(&mut self, name: &str, message: &str) -> Result<Value, String> {
        if !crate::vm::helpers::is_error_ctor(name) {
            return Err(format!("TypeError: vm_make_error: {name} is not an error constructor"));
        }
        let has_msg = !message.is_empty();
        let field_names: Vec<String> = if has_msg {
            vec!["message".into()]
        } else {
            Vec::new()
        };
        let shape = self.heap.create_shape(
            name.to_string(),
            field_names,
            vec![crate::vm::helpers::dynamic_field_type(); if has_msg { 1 } else { 0 }],
            0,
            crate::vm::helpers::object_elem_kind(),
        );
        let obj = self.heap.allocate(shape, if has_msg { 1 } else { 0 });
        let proto = self.builtin_proto_for(name);
        {
            let h = heap_get_mut(&mut self.heap, obj)?;
            if has_msg {
                h.fields[0] = Value::String(message.to_string().into());
            }
            crate::vm::helpers::set_proto_link(h, Some(proto));
        }
        // `message` is writable, NON-enumerable, configurable.
        if has_msg {
            self.property_attrs
                .insert((obj.0, "message".to_string()), (true, false, true));
        }
        Ok(Value::Object(obj))
    }

    /// User-visible Error and AggregateError construction. Build guest own
    /// data properties with exact nonenumerable descriptors, preserving
    /// absence vs explicit undefined on the options bag.
    pub fn vm_construct_error_from_args(&mut self,name:&str,argv:&[Value])->Result<Value,String>{
        if !crate::vm::helpers::is_error_ctor(name){
            return Err("TypeError: not an error constructor".into());
        }
        // SuppressedError has a distinct (error,suppressed,message,options)
        // constructor contract; leave it on the pre-existing path until the
        // dedicated disposal/continuation implementation owns that change.
        if name=="SuppressedError" {
            let msg=argv.first().filter(|v|!matches!(v,Value::Undefined))
                .map(crate::vm::helpers::render).unwrap_or_default();
            return self.vm_make_error(name,&msg);
        }
        let is_aggregate=name=="AggregateError";
        let message=argv.get(if is_aggregate{1}else{0});
        let provided_message=message.filter(|v|!matches!(v,Value::Undefined));
        let msg=match provided_message{
            None=>None,
            Some(Value::Symbol(_))=>return Err("TypeError: cannot convert Symbol error message to string".into()),
            Some(v)=>{
                let text=if let Some(d)=crate::vm::helpers::bigint_digits(&self.heap,v){d.to_string()}
                    else{crate::vm::helpers::render(v)};
                Some(text)
            },
        };
        let error=self.vm_make_error(name,msg.as_deref().unwrap_or(""))?;
        let Value::Object(o)=error else{unreachable!()};
        // vm_make_error intentionally omits an empty message for internal
        // exceptions. A *guest* explicit empty message instead has an own
        // nonenumerable, writable, configurable property.
        if msg.as_deref()==Some("") {
            self.shape_transition_add(o,"message",Value::String(String::new().into()))?;
            self.property_attrs.insert((o.0,"message".into()),(true,false,true));
        }
        if let Some(options)=argv.get(if is_aggregate{2}else{1}){
            if self.reflect_object(options){
                if self.vm_is_proxy(options){
                    return Err("TypeError: Error options proxy requires VM HasProperty continuation".into());
                }
                let key=Value::String("cause".into());
                if self.vm_has_prop(options.clone(),key.clone())? {
                    let cause=match self.vm_get_prop_or_accessor(options.clone(),key)? {
                        crate::vm::ops_classes::PropOutcome::Value(v)=>v,
                        _=>return Err("TypeError: Error cause getter requires VM continuation".into()),
                    };
                    self.shape_transition_add(o,"cause",cause)?;
                    self.property_attrs.insert((o.0,"cause".into()),(true,false,true));
                }
            }
        }
        if is_aggregate {
            let source=argv.first().cloned().unwrap_or(Value::Undefined);
            if matches!(source,Value::Undefined|Value::Null){
                return Err("TypeError: AggregateError errors argument is not iterable".into());
            }
            let iter=self.intl_iterator_get(source)?;
            let mut values=Vec::new();
            while let Some(v)=self.intl_iterator_step(&iter)?{
                if values.len()>=crate::vm::intl_support::ARRAY_ELEM_CAP {
                    return Err("RangeError: AggregateError iterable size exceeded".into());
                }
                values.push(v);
            }
            let array=self.make_array_value(values);
            self.shape_transition_add(o,"errors",array)?;
            self.property_attrs.insert((o.0,"errors".into()),(true,false,true));
        }
        Ok(Value::Object(o))
    }

    pub(crate) fn vm_construct_suppressed_error(&mut self, args:&[Value])->Result<Value,String>{
        let message=args.get(2).cloned().unwrap_or(Value::Undefined);
        let has_message=!matches!(message,Value::Undefined);
        let text=if has_message {
            // Objects need observable ToPrimitive/ToString, not a debug rendering.
            // Reject the unsupported continuation rather than silently skip effects.
            if matches!(message,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}) {
                return Err("TypeError: SuppressedError message requires observable ToString continuation".into());
            }
            if matches!(message,Value::Symbol(_)){
                return Err("TypeError: Cannot convert Symbol to string".into());
            }
            Some(crate::vm::helpers::render(&message))
        } else {None};
        let mut keys=Vec::<String>::new();
        let mut values=Vec::<Value>::new();
        if let Some(s)=text{ keys.push("message".into()); values.push(Value::String(s.into())); }
        keys.push("error".into());
        values.push(args.first().cloned().unwrap_or(Value::Undefined));
        keys.push("suppressed".into());
        values.push(args.get(1).cloned().unwrap_or(Value::Undefined));
        let n=values.len();
        let shape=self.heap.create_shape("SuppressedError".into(),keys.clone(),
            vec![crate::vm::helpers::dynamic_field_type();n],0,
            crate::vm::helpers::object_elem_kind());
        let obj=self.heap.allocate(shape,n);
        let proto=self.builtin_proto_for("SuppressedError");
        let h=heap_get_mut(&mut self.heap,obj)?;
        h.fields=values;
        crate::vm::helpers::set_proto_link(h,Some(proto));
        for key in keys{self.property_attrs.insert((obj.0,key),(true,false,true));}
        Ok(Value::Object(obj))
    }

    /// `get_prop rd, ro, rk`: own field → prototype chain → undefined.
    /// Arrays: integer index reads the backing store, "length" reads the
    /// length; holes and OOB fall through to the prototype chain. Strings:
    /// integer index reads a code unit, "length" the UTF-16 length.
    pub(crate) fn object_static_key(name:&str)->bool{
        matches!(name,"groupBy"|"fromEntries"|"keys"|"getPrototypeOf"|"defineProperty"|"getOwnPropertyDescriptor"|"create"|"defineProperties"|"getOwnPropertyNames"|"getOwnPropertySymbols"|"assign"|"setPrototypeOf"|"freeze"|"is"|"entries"|"values"|"seal"|"preventExtensions"|"isExtensible"|"isSealed"|"isFrozen"|"hasOwn"|"getOwnPropertyDescriptors")
    }
    // Materialize just the Object constructor's implemented static methods.
    // Native call identity remains unchanged; canonical heap properties hold
    // their mutable descriptors and are traced by the VM's existing GC.
    //
    // This object is ALSO `%Object%`'s canonical own-property owner: the
    // descriptor, `delete`, `defineProperty` and own-key paths all read this
    // one physical record (`native_static_storage` returns it for
    // `method == "Object"`), so `Object.defineProperty(Object, "keys", …)`
    // mutates exactly what `Object.getOwnPropertyDescriptor(Object, "keys")`
    // and `Object.getOwnPropertyNames(Object)` report.
    //
    // Own-key ORDER is node's (verified against node v22.24.0): a function
    // object carries `length`, `name`, `prototype` first, then the statics in
    // the order the intrinsic defines them. `Object.getOwnPropertyNames`
    // walks shape field order, so insertion order here IS the observable
    // answer.
    pub(crate) fn object_static_properties(&mut self)->Result<ObjectRef,String>{
        if let Some(o)=self.object_static_storage{return Ok(o);}
        let names=["assign","getOwnPropertyDescriptor","getOwnPropertyDescriptors","getOwnPropertyNames","getOwnPropertySymbols","hasOwn","is","preventExtensions","seal","create","defineProperties","defineProperty","freeze","getPrototypeOf","setPrototypeOf","isExtensible","isFrozen","isSealed","keys","entries","fromEntries","values","groupBy"];
        // Resolve the intrinsic %Object.prototype% BEFORE the owner exists:
        // the owner is rooted through `object_static_storage` from the moment
        // it is allocated, but %Object.prototype% is materialized lazily and
        // may itself allocate.
        let proto=Value::Object(self.object_prototype());
        let Value::Object(o)=self.vm_new_object()? else{unreachable!()};
        crate::vm::helpers::set_proto_link(heap_get_mut(&mut self.heap,o)?,None);
        self.object_static_storage=Some(o);
        // `length`/`name` are {writable:false, enumerable:false,
        // configurable:true}; `prototype` is additionally non-configurable
        // (ES 10.2.5 / 20.1.2).
        for (k,v,attrs) in [
            ("length",Value::Int(1),(false,false,true)),
            ("name",Value::String("Object".into()),(false,false,true)),
            ("prototype",proto,(false,false,false)),
        ]{
            self.shape_transition_add(o,k,v)?;
            self.property_attrs.insert((o.0,k.into()),attrs);
        }
        for n in names{
            self.shape_transition_add(o,n,Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("Object.{n}")})?;
            self.property_attrs.insert((o.0,n.into()),(true,false,true));
        }
        Ok(o)
    }
    /// The complete own-key list of a builtin CONSTRUCTOR function object, in
    /// node's own-key order — the single source of truth for
    /// `[[OwnPropertyKeys]]` (`Object.getOwnPropertyNames`, `Reflect.ownKeys`,
    /// `Object.getOwnPropertySymbols`), `Object.keys`, `"k" in C`,
    /// `Object.getOwnPropertyDescriptor(C, k)` and `delete C.k`.
    ///
    /// A native constructor is a real ECMAScript function object: its own
    /// properties are `length`, `name`, `prototype` and then every static in
    /// the order the intrinsic defines them (each list verified against node
    /// v22.24.0 by `Object.getOwnPropertyNames`). The `@@species` accessor is
    /// deliberately NOT listed here — it is a SYMBOL key, which
    /// `[[OwnPropertyKeys]]` orders after every string key, so
    /// [`Self::builtin_ctor_sidecar_fields`] appends it.
    ///
    /// `None` means "not a constructor this table owns", and the caller keeps
    /// its pre-existing (virtual) behaviour. That is what makes a PARTIAL key
    /// list impossible: a constructor is either listed here in full or not
    /// listed at all.
    ///
    /// Two intentional supersets of node v22.24.0 are recorded, both features
    /// this engine really implements and already answers through
    /// `Object.getOwnPropertyDescriptor`:
    ///   * `Uint8Array.fromBase64` / `.fromHex` (Uint8Array-from-base64),
    ///   * `Error.isError` (ES error-brand predicate).
    /// `%Error%`'s V8 host hooks (`captureStackTrace`, `prepareStackTrace`,
    /// `stackTraceLimit`) are NOT implemented by this engine and are
    /// therefore absent rather than advertised.
    pub(crate) fn builtin_ctor_own_keys(method:&str)->Option<&'static [&'static str]>{
        // Explicitly typed slices: every arm then has the same type, so the
        // table can never depend on array-to-slice coercion at the call site.
        const FN3: &[&str]=&["length","name","prototype"];
        const FN_ERROR: &[&str]=&["length","name","prototype","isError"];
        const TA: &[&str]=&["length","name","prototype","BYTES_PER_ELEMENT"];
        const TA_UINT8: &[&str]=&["length","name","prototype","BYTES_PER_ELEMENT",
            "fromBase64","fromHex"];
        const OBJECT: &[&str]=&["length","name","prototype","assign",
            "getOwnPropertyDescriptor","getOwnPropertyDescriptors","getOwnPropertyNames",
            "getOwnPropertySymbols","hasOwn","is","preventExtensions","seal","create",
            "defineProperties","defineProperty","freeze","getPrototypeOf","setPrototypeOf",
            "isExtensible","isFrozen","isSealed","keys","entries","fromEntries","values",
            "groupBy"];
        const ARRAY: &[&str]=&["length","name","prototype","isArray","from","of","fromAsync"];
        const ARRAYBUFFER: &[&str]=&["length","name","prototype","isView"];
        const MAP: &[&str]=&["length","name","prototype","groupBy"];
        const DATE: &[&str]=&["length","name","prototype","now","parse","UTC"];
        const NUMBER: &[&str]=&["length","name","prototype","isFinite","isInteger","isNaN",
            "isSafeInteger","parseFloat","parseInt","MAX_VALUE","MIN_VALUE","NaN",
            "NEGATIVE_INFINITY","POSITIVE_INFINITY","MAX_SAFE_INTEGER","MIN_SAFE_INTEGER",
            "EPSILON"];
        const STRING: &[&str]=&["length","name","prototype","fromCharCode","fromCodePoint",
            "raw"];
        const BIGINT: &[&str]=&["length","name","prototype","asUintN","asIntN"];
        const SYMBOL: &[&str]=&["length","name","prototype","for","keyFor","asyncIterator",
            "hasInstance","isConcatSpreadable","iterator","match","matchAll","replace",
            "search","species","split","toPrimitive","toStringTag","unscopables","dispose",
            "asyncDispose"];
        const PROXY: &[&str]=&["length","name","revocable"];
        // The concrete typed-array constructors share `length`/`name`/
        // `prototype`/`BYTES_PER_ELEMENT`; `from`/`of` are INHERITED from the
        // abstract %TypedArray% (node agrees: they are not own keys).
        if crate::vm::helpers::is_typed_array_name(method){
            return Some(if method=="Uint8Array"{TA_UINT8}else{TA});
        }
        Some(match method{
            "Object"=>OBJECT,
            "Function"=>FN3,
            "Array"=>ARRAY,
            "ArrayBuffer"=>ARRAYBUFFER,
            "Map"=>MAP,
            "Date"=>DATE,
            "Number"=>NUMBER,
            "String"=>STRING,
            "BigInt"=>BIGINT,
            "Symbol"=>SYMBOL,
            "Error"=>FN_ERROR,
            "Proxy"=>PROXY,
            // `SharedArrayBuffer`/`Set`/`WeakMap`/`WeakSet`/`Boolean`/
            // `%RegExp%` and every Error subclass other than `%Error%` itself
            // own exactly the three function keys, plus (for the collections)
            // the @@species accessor appended by the record builder.
            "SharedArrayBuffer"|"Set"|"WeakMap"|"WeakSet"|"Boolean"|"RegExp"
            |"TypeError"|"RangeError"|"SyntaxError"|"ReferenceError"|"EvalError"
            |"URIError"|"AggregateError"=>FN3,
            _=>return None,
        })
    }
    /// The constructors that really own a `%Ctor%[@@species]` accessor whose
    /// getter answers its receiver. `%Promise%`, `%RegExp%` and the abstract
    /// `%TypedArray%` own one too but are materialized by their own dedicated
    /// branches, so they are not listed here.
    pub(crate) fn builtin_ctor_has_species(method:&str)->bool{
        matches!(method,"Array"|"ArrayBuffer"|"SharedArrayBuffer"|"Map"|"Set")
    }
    /// The intrinsic-method tag of the `@@species` accessor that constructor
    /// `method` publishes.
    ///
    /// `%SharedArrayBuffer%` shares `%ArrayBuffer%`'s tag: every such accessor
    /// only returns its `this` value, and `builtin_call` dispatches the
    /// intrinsic species getters from an explicit tag list that has no arm for
    /// the `SharedArrayBuffer.` spelling — so reading
    /// `SharedArrayBuffer[@@species]` answered "unknown builtin method"
    /// instead of the constructor. One tag serving several constructors is the
    /// existing rule: a single `TypedArray.get [Symbol.species]` serves every
    /// concrete typed array.
    fn species_getter_method(method:&str)->String{
        let owner=if method=="SharedArrayBuffer"{"ArrayBuffer"}else{method};
        format!("{owner}.get [Symbol.species]")
    }
    /// True for a builtin constructor whose own string AND symbol keys are
    /// backed by one canonical physical property owner, i.e. whose
    /// `[[OwnPropertyKeys]]` must be answered from that owner rather than
    /// from the exotic virtual path (which has no key list at all and could
    /// only answer `[]` or a TypeError).
    pub(crate) fn builtin_ctor_enumerable_sidecar(method:&str)->bool{
        (Self::builtin_ctor_own_keys(method).is_some() || matches!(method,"DataView"|"TypedArray"))
            && crate::vm::realms::split_realm_builtin(method).is_none()
    }
    /// ES 21.1.2 numeric constant of `%Number%` / `%Math%`-style tables.
    fn number_constant(name:&str)->f64{
        match name{
            "MAX_VALUE"=>f64::MAX,
            "MIN_VALUE"=>f64::from_bits(1),
            "MAX_SAFE_INTEGER"=>9007199254740991.0,
            "MIN_SAFE_INTEGER"=>-9007199254740991.0,
            "EPSILON"=>f64::EPSILON,
            "NaN"=>f64::NAN,
            "POSITIVE_INFINITY"=>f64::INFINITY,
            _=>f64::NEG_INFINITY,
        }
    }
    /// The full own-property record of builtin constructor `method`:
    /// `(key, value, (writable, enumerable, configurable))` in node's order.
    ///
    /// Every value is EXACTLY what the constructor's pre-existing virtual read
    /// answers, so materializing this record cannot change a single property
    /// value — it only supplies the physical owner that
    /// `[[GetOwnProperty]]`, `[[OwnPropertyKeys]]` and `[[Delete]]` require.
    fn builtin_ctor_sidecar_fields(&mut self,method:&str)
        ->Result<Vec<(String,Value,(bool,bool,bool))>,String>
    {
        let keys=Self::builtin_ctor_own_keys(method).ok_or("not a builtin constructor")?;
        let name=builtin_fn_name(method).ok_or("missing native constructor name")?;
        let length=builtin_fn_length(method).ok_or("missing native constructor arity")?;
        // %Object%'s `prototype` is the realm's canonical %Object.prototype%;
        // every other constructor's is the cached `{X}Prototype` object. Both
        // are the identities the virtual `prototype` read answers.
        //
        // `%Proxy%` owns no `prototype` at all (ES 28.2.1), so it is not
        // materialized here. Compute lazily: `builtin_proto_for` allocates.
        let prototype=if keys.contains(&"prototype"){
            if method=="Object"{Value::Object(self.object_prototype())}
            else{Value::Object(self.builtin_proto_for(method))}
        }else{Value::Undefined};
        let mut fields:Vec<(String,Value,(bool,bool,bool))>=Vec::with_capacity(keys.len()+1);
        for k in keys{
            let (value,attrs)=match *k{
                "length"=>(Value::Int(length),(false,false,true)),
                "name"=>(Value::String(name.clone().into()),(false,false,true)),
                "prototype"=>(prototype.clone(),(false,false,false)),
                // ES 23.2.3.1: non-writable, non-enumerable, non-configurable.
                "BYTES_PER_ELEMENT"=>
                    (Value::Int(crate::vm::helpers::typed_array_bpe(method) as i32),
                        (false,false,false)),
                // ES 21.1.2 numeric constants: read-only, non-enumerable,
                // non-configurable.
                "MAX_VALUE"|"MIN_VALUE"|"NaN"|"NEGATIVE_INFINITY"|"POSITIVE_INFINITY"
                |"MAX_SAFE_INTEGER"|"MIN_SAFE_INTEGER"|"EPSILON"=>
                    (Value::Float(Self::number_constant(*k)),(false,false,false)),
                // `Number.parseInt`/`parseFloat` ARE the global functions
                // (ES 21.1.2.13/.14); the shared method tag preserves that
                // identity (`Number.parseInt === parseInt`).
                "parseInt"|"parseFloat"=>(Value::BuiltinMethod{
                    receiver:Box::new(Value::Null),method:(*k).to_string()},(true,false,true)),
                // ES 20.4.2: every well-known symbol is
                // {writable:false, enumerable:false, configurable:false}.
                _ if method=="Symbol" && crate::runtime::symbol::well_known_symbol(*k).is_some()=>
                    (Value::Symbol(crate::runtime::symbol::well_known_symbol(*k)
                        .ok_or("missing well-known symbol")?),(false,false,false)),
                _=>(Value::BuiltinMethod{receiver:Box::new(Value::Null),
                    method:format!("{method}.{}",*k)},(true,false,true)),
            };
            fields.push(((*k).to_string(),value,attrs));
        }
        if Self::builtin_ctor_has_species(method){
            let species=crate::runtime::symbol::well_known_symbol("species")
                .ok_or("missing @@species symbol")?;
            fields.push((format!("«get»@@symbol:{species}"),
                Value::BuiltinMethod{receiver:Box::new(Value::Null),
                    method:Self::species_getter_method(method)},
                (false,false,true)));
        }
        Ok(fields)
    }
    /// Materialize observable native-function properties on the canonical heap.
    /// Reuses the ordinary property descriptor, mutation and GC machinery;
    /// there is no parallel ECMAScript object representation.
    pub(crate) fn temporal_static_key(method:&str,key:&str)->bool{
        crate::vm::ops_classes::is_constructible_builtin(method)
            && method.starts_with("Temporal.")
            && (matches!(key,"from"|"compare")
                || (method=="Temporal.Instant" && matches!(key,
                    "fromEpochMilliseconds"|"fromEpochNanoseconds"|"prototype")))
    }
    /// [[GetOwnProperty]] store of a native function/namespace value.
    ///
    /// A `Value::BuiltinMethod` carries no heap link, so its own properties
    /// live in HEAP RECORDS reached through `native_static_objects`:
    ///
    /// * the **canonical sidecar** — the immutable intrinsic record
    ///   (`Array.from`, `Error.isError`, `%Object%`'s statics, …), built by
    ///   `native_canonical_storage` for exactly the keys the intrinsics
    ///   publish; and
    /// * the **expando bag** — a plain ordinary object created the first time
    ///   a guest defines a property the intrinsic does not publish
    ///   (`Object.defineProperty(Array, "x", …)`, `Array.zz = 5`).
    ///
    /// Every own-property consumer (Get, [[GetOwnProperty]], [[HasProperty]],
    /// [[Set]], [[Delete]], define, ownKeys) reads through THIS function, so
    /// the two records can never disagree. Only a key the record actually
    /// OWNS is answered, so an inherited `call`/`apply`/`__proto__` still
    /// resolves through the real `[[Prototype]]`.
    pub(crate) fn native_static_storage(&mut self,obj:&Value,key:&PropKey)->Result<Option<ObjectRef>,String>{
        if let Some(o)=self.native_canonical_storage(obj,key)?{return Ok(Some(o));}
        let Some(bag)=self.builtin_expando(obj,false)? else{return Ok(None)};
        // Borrowed key: `prop_key_name` cloned the name (one `String`
        // allocation) and `Value::String(…into())` wrapped it, purely to ask
        // "does the bag own this key". The bag is a plain ordinary object, so
        // that question is answered without materialising either.
        let name=key_name_ref(key);
        if self.vm_has_own_prop_name(bag,&name)?{
            return Ok(Some(bag));
        }
        Ok(None)
    }

    /// The canonical (intrinsic) sidecar of `obj`, when it owns `key`.
    /// Never creates anything; the expando bag is layered on top by
    /// [`Self::native_static_storage`].
    pub(crate) fn native_canonical_storage(&mut self,obj:&Value,key:&PropKey)->Result<Option<ObjectRef>,String>{
        let Value::BuiltinMethod{method,..}=obj else{return Ok(None);};
        // Test262's [[IsHTMLDDA]] value is a callable host exotic object,
        // not a primitive. Its falsy/typeof/loose-equality behavior belongs
        // to ToBoolean/typeof/IsLooselyEqual, but own symbol properties must
        // use the same ordinary descriptor machinery as native functions.
        // The canonical sidecar is traced by native_static_objects, allowing
        // getters, deletion and descriptor flags without losing callability.
        if method=="$262.IsHTMLDDA" {
            if let Some(o)=self.native_static_objects.get(method){return Ok(Some(*o));}
            let names=vec!["length".to_string(),"name".to_string()];
            let shape=self.heap.create_shape("Object".into(),names,
                vec![crate::vm::helpers::dynamic_field_type();2],
                0,crate::vm::helpers::object_elem_kind());
            let owner=self.heap.try_allocate(shape,2)?;
            heap_get_mut(&mut self.heap,owner)?.fields=vec![
                Value::Int(0),Value::String("IsHTMLDDA".into())];
            for key in ["length","name"] {
                self.property_attrs.insert((owner.0,key.into()),(false,false,true));
            }
            self.native_static_objects.insert(method.clone(),owner);
            return Ok(Some(owner));
        }
        // Object is a native *function object* even when represented by a
        // BuiltinMethod call tag. A foreign Object constructor can acquire
        // a user-created own @@species data property, and Get and
        // GetOwnPropertyDescriptor must both observe the SAME canonical
        // property owner. Keep the owner scoped to this tagged Realm so
        // mutations never leak across realm globals.
        if let Some((_home,"Object"))=crate::vm::realms::split_realm_builtin(method){
            if let PropKey::Name(k)=key {
                if k==species_symbol_key() {
                    if let Some(o)=self.native_static_objects.get(method){return Ok(Some(*o));}
                    let Value::Object(owner)=self.vm_new_object()? else{unreachable!()};
                    self.native_static_objects.insert(method.clone(),owner);
                    return Ok(Some(owner));
                }
            }
        }
        // Realm-tagged Array and ArrayBuffer constructors own independent
        // static descriptor storage. Mutating the foreign constructor's
        // @@species accessor must never mutate the primary constructor or
        // another realm's intrinsic function object. This sidecar participates
        // in the same descriptor, moving-GC and shape machinery as all other
        // native static function property owners.
        if let Some((home,base))=crate::vm::realms::split_realm_builtin(method){
            if matches!(base,"Array"|"ArrayBuffer"){
                let PropKey::Name(k)=key else{return Ok(None)};
                let species_key=species_symbol_key();
                let relevant=k==species_key || (base=="Array" &&
                    matches!(k.as_str(),"isArray"|"from"|"of"|"fromAsync"))
                    || (base=="ArrayBuffer" && k=="isView");
                if !relevant{return Ok(None);}
                if let Some(o)=self.native_static_objects.get(method){return Ok(Some(*o));}
                let mut names=vec![format!("«get»{species_key}")];
                if base=="Array"{
                    names.extend(["isArray","from","of","fromAsync"].map(String::from));
                }else{names.push("isView".into());}
                let shape=self.heap.create_shape("Object".into(),names.clone(),
                    vec![crate::vm::helpers::dynamic_field_type();names.len()],
                    0,crate::vm::helpers::object_elem_kind());
                let owner=self.heap.try_allocate(shape,names.len())?;
                for (i,key) in names.iter().enumerate(){
                    let species_getter=key.starts_with("«get»");
                    let builtin=if species_getter{format!("{base}.get [Symbol.species]")}
                        else{format!("{base}.{key}")};
                    let name=crate::vm::realms::realm_builtin_name(home,&builtin);
                    heap_get_mut(&mut self.heap,owner)?.fields[i]=Value::BuiltinMethod{
                        receiver:Box::new(Value::Null),method:name};
                    self.property_attrs.insert((owner.0,
                        key.strip_prefix("«get»").unwrap_or(key).into()),
                        (!species_getter,false,true));
                }
                self.native_static_objects.insert(method.clone(),owner);
                return Ok(Some(owner));
            }
        }
        // ECMA-402 native functions must be real, persistent function property
        // owners. Their metadata and static methods are ordinary own
        // descriptors, not ephemeral synthesized values. Store these on the
        // existing heap (one canonical Function object storage per intrinsic).
        // Keep bound instance format/compare closures out of this shared
        // storage: they have individual identities and captured receivers.
        if method=="ThrowTypeError" {
            if let Some(o)=self.native_static_objects.get(method){return Ok(Some(*o));}
            let names=vec!["length".into(),"name".into()];
            let shape=self.heap.create_shape("Object".into(),names,
                vec![crate::vm::helpers::dynamic_field_type();2],0,crate::vm::helpers::object_elem_kind());
            let o=self.heap.try_allocate(shape,2)?;
            let h=heap_get_mut(&mut self.heap,o)?;
            h.fields=vec![Value::Int(0),Value::String(String::new().into())];
            crate::runtime::object::prevent_extensions(h);
            for k in ["length","name"]{self.property_attrs.insert((o.0,k.into()),(false,false,false));}
            self.native_static_objects.insert(method.clone(),o);
            return Ok(Some(o));
        }
        let intl_function=crate::vm::intl_support::intl_function_metadata(method);
        let intl_bound=method.ends_with(".boundFormat")||method.ends_with(".boundCompare");
        // A Promise resolving function is a new callable identity for each
        // Promise constructor, even though it shares the intrinsic method
        // dispatcher. Store name/length on an individual GC-traced native
        // sidecar keyed by its canonical resolving-cell owner. Reuse the
        // existing ephemeron machinery: metadata must not root the Promise
        // or cause a leak, and owner/sidecar remap together at compaction.
        let promise_resolving_function=matches!(method.as_str(),
            "PromiseInternal.resolve"|"PromiseInternal.reject"|"PromiseInternal.combineElementFulfill"|"PromiseInternal.combineElementReject");
        let bound_metadata=if promise_resolving_function {
            Some((String::new(),1))
        } else {intl_function.clone()};
        if intl_bound || promise_resolving_function {
            // Native bound-function metadata lives only as long as its
            // captured owner is alive, never as a shared intrinsic sidecar.
            if let (Some((name,length)),Value::BuiltinMethod{receiver,..})=(bound_metadata.as_ref(),obj) {
                if let Value::Object(owner)=receiver.as_ref() {
                    let identity=(method.clone(),*owner);
                    if let Some(p)=self.intl_bound_function_objects.get(&identity) {
                        return Ok(Some(*p));
                    }
                    let names=["length".to_owned(),"name".to_owned()];
                    let shape=self.heap.create_shape("Object".into(),names.to_vec(),
                        vec![crate::vm::helpers::dynamic_field_type();2],0,
                        crate::ir::types::ElemKind::PackedObject);
                    let sidecar=self.heap.try_allocate(shape,2)?;
                    heap_get_mut(&mut self.heap,sidecar)?.fields=vec![
                        Value::Int(*length),Value::String(name.clone().into())
                    ];
                    for key in names {
                        self.property_attrs.insert((sidecar.0,key),(false,false,true));
                    }
                    self.intl_bound_function_objects.insert(identity,sidecar);
                    return Ok(Some(sidecar));
                }
            }
        }
        if let Some((name,length))=intl_function.filter(|_|!intl_bound) {
            if let Some(o)=self.native_static_objects.get(method){return Ok(Some(*o));}
            let ctor=crate::vm::intl_support::is_intl_constructor(method);
            let mut names=vec!["length".to_string(),"name".to_string()];
            if ctor{names.push("prototype".into());}
            if ctor && method!="Intl.Locale"{names.push("supportedLocalesOf".into());}
            let shape=self.heap.create_shape("Object".into(),names.clone(),
                vec![crate::vm::helpers::dynamic_field_type();names.len()],
                0,crate::ir::types::ElemKind::PackedObject);
            let o=self.heap.try_allocate(shape,names.len())?;
            for (i,k) in names.iter().enumerate(){
                let (value,attrs)=match k.as_str(){
                    "length"=>(Value::Int(length),(false,false,true)),
                    "name"=>(Value::String(name.clone().into()),(false,false,true)),
                    "prototype"=>(Value::Object(self.builtin_proto_for(method)),(false,false,false)),
                    "supportedLocalesOf"=>(Value::BuiltinMethod{
                        receiver:Box::new(Value::Null),method:format!("{method}.supportedLocalesOf")
                    },(true,false,true)),
                    _=>unreachable!(),
                };
                heap_get_mut(&mut self.heap,o)?.fields[i]=value;
                self.property_attrs.insert((o.0,k.clone()),attrs);
            }
            self.native_static_objects.insert(method.clone(),o);
            return Ok(Some(o));
        }
        // Canonical own-properties of native resource-management functions.
        // A persistent property owner is required here: ordinary virtual
        // name/length lookup cannot implement Object.getOwnPropertyDescriptor,
        // writable/configurable guards, delete, or constructor.prototype.
        // Call/apply/bind continue through Function.prototype, not this store.
        // Atomics namespace operations are real native functions. Their
        // own name/length descriptors participate in ordinary [[GetOwnProperty]]
        // and mutation just like resource-management functions. The sidecars
        // are rooted and shared with ordinary VM native-function metadata.
        let atomics_function=method.starts_with("Atomics.") && builtin_fn_length(method).is_some();
        // Every intrinsic Promise prototype function and the @@species
        // getter is a mutable, ordinary function object. A virtual
        // name/length response cannot implement DeleteProperty or
        // DefineOwnProperty, both of which Test262 observes. Keep a
        // *persistent* heap sidecar per intrinsic function identity.
        let promise_method_function=matches!(method.as_str(),
            "Promise.then"|"Promise.catch"|"Promise.finally"|
            "Promise.get [Symbol.species]"|
            "Promise.resolve"|"Promise.reject"|
            "Promise.all"|"Promise.allSettled"|"Promise.any"|"Promise.race"|
            "Promise.withResolvers"|"PromiseInternal.capability");
        let resource_function=atomics_function || promise_method_function || matches!(method.as_str(),"TypedArray"|"DataView")
            || matches!(method.as_str(),"WeakRef"|"WeakRefProto.deref"|"FinalizationRegistry"|"FinalizationRegistryProto.register"|"FinalizationRegistryProto.unregister"|"DisposableStack"|"AsyncDisposableStack"|"SuppressedError"|"Promise.try"|"Promise.allKeyed"|"Promise.allSettledKeyed")
            || method.starts_with("DisposableStackProto.")
            || method.starts_with("AsyncDisposableStackProto.");
        // Canonical %%Promise%% owns its constructor metadata and all
        // static methods, backed by one heap Function sidecar. In particular
        // ordinary DefineProperty(Promise, 'resolve', getter) must be visible
        // to every subsequent Get, not rejected or served from a virtual
        // always-intrinsic method table. The @@species accessor is represented
        // by the same «get» convention as Map/Set.
        // The cached `&'static str` twin of this spelling. The inline `format!`
        // allocated a fresh `String` on EVERY call to this function (it sits
        // above the `method=="Object"` early return), which is the exact cost
        // `species_symbol_key` exists to remove.
        let promise_species=species_symbol_key();
        let promise_static=method=="Promise" &&
            matches!(key,PropKey::Name(n) if matches!(n.as_str(),
                "length"|"name"|"prototype"|"all"|"allSettled"|"allKeyed"|
                "allSettledKeyed"|"any"|"race"|"reject"|"resolve"|"try"|"withResolvers") || n.as_str()==promise_species);
        if resource_function || promise_static {
            let PropKey::Name(prop)=key else{return Ok(None)};
            if resource_function && !matches!(prop.as_str(),"name"|"length"|"prototype")
                && !(method=="TypedArray" && matches!(prop.as_str(),"from"|"of") || method=="TypedArray" && prop.as_str()==promise_species){
                return Ok(None);
            }
            if resource_function && prop=="prototype" && !matches!(method.as_str(),"TypedArray"|"DataView"|"WeakRef"|"FinalizationRegistry"|"DisposableStack"|"AsyncDisposableStack"|"SuppressedError"){
                return Ok(None);
            }
            if let Some(o)=self.native_static_objects.get(method){return Ok(Some(*o));}
            let mut fields=Vec::<(String,Value,(bool,bool,bool))>::new();
            if resource_function {
                let name=builtin_fn_name(method).ok_or("missing native resource function name")?;
                let length=builtin_fn_length(method).ok_or("missing native resource function arity")?;
                // Ordinary native functions define length before name.
                // The insertion order is directly observable through
                // Object.getOwnPropertyNames and Reflect.ownKeys.
                fields.push(("length".into(),Value::Int(length),(false,false,true)));
                fields.push(("name".into(),Value::String(name.into()),(false,false,true)));
                if matches!(method.as_str(),"TypedArray"|"DataView") {
                    fields.push(("prototype".into(),Value::Object(self.builtin_proto_for(method)),
                        (false,false,false)));
                }
                if method=="TypedArray" {
                    // node's own-key order for the abstract %TypedArray% is
                    // `length`, `name`, `prototype`, `of`, `from`, then the
                    // @@species accessor (symbols last) — verified against
                    // node v22.24.0 through
                    // `Object.getOwnPropertyNames(Object.getPrototypeOf(Int8Array))`.
                    for n in ["of","from"] {
                        fields.push((n.into(),Value::BuiltinMethod{
                            receiver:Box::new(Value::Null),method:format!("TA.{n}")
                        },(true,false,true)));
                    }
                    fields.push((format!("«get»{promise_species}"),Value::BuiltinMethod{
                        receiver:Box::new(Value::Null),
                        method:"TypedArray.get [Symbol.species]".into(),
                    },(false,false,true)));
                }
                if method=="WeakRef" {
                    fields.push(("prototype".into(),Value::Object(self.vm_weak_ref_proto()),
                        (false,false,false)));
                }
                if method=="FinalizationRegistry" {
                    fields.push(("prototype".into(),Value::Object(self.vm_finalization_proto()),
                        (false,false,false)));
                }
                if method=="DisposableStack"{
                    fields.push(("prototype".into(),Value::Object(self.vm_disposable_proto()),
                        (false,false,false)));
                }
                if method=="AsyncDisposableStack"{
                    fields.push(("prototype".into(),Value::Object(self.vm_async_stack_proto()),
                        (false,false,false)));
                }
                if method=="SuppressedError"{
                    fields.push(("prototype".into(),Value::Object(self.builtin_proto_for("SuppressedError")),
                        (false,false,false)));
                }
            }else{
                // Spec native Function own property order: length before
                // name, then prototype. A shared sidecar is required for
                // GetOwnPropertyDescriptor, Delete, DefineProperty and OwnKeys.
                fields.push(("length".into(),Value::Int(1),(false,false,true)));
                fields.push(("name".into(),Value::String("Promise".into()),(false,false,true)));
                fields.push(("prototype".into(),Value::Object(self.builtin_proto_for("Promise")),(false,false,false)));
                // node v22.24.0 own-key order: all, allSettled, any, race,
                // resolve, reject, withResolvers. The engine's own extensions
                // (`try`, `allKeyed`, `allSettledKeyed`) follow, so node's
                // relative order is preserved exactly.
                for op in ["all","allSettled","any","race","resolve","reject","withResolvers","try","allKeyed","allSettledKeyed"]{
                    fields.push((op.into(),Value::BuiltinMethod{
                        receiver:Box::new(Value::Null),method:format!("Promise.{op}")},
                        (true,false,true)));
                }
                fields.push((format!("«get»{promise_species}"),Value::BuiltinMethod{
                    receiver:Box::new(Value::Null),method:"Promise.get [Symbol.species]".into()},
                    (false,false,true)));
            }
            let keys=fields.iter().map(|x|x.0.clone()).collect::<Vec<_>>();
            let shape=self.heap.create_shape("Object".into(),keys,
                vec![crate::vm::helpers::dynamic_field_type();fields.len()],
                0,crate::vm::helpers::object_elem_kind());
            let o=self.heap.try_allocate(shape,fields.len())?;
            for (i,(key,value,attrs)) in fields.into_iter().enumerate(){
                heap_get_mut(&mut self.heap,o)?.fields[i]=value;
                self.property_attrs.insert((o.0,
                    key.strip_prefix("«get»").unwrap_or(&key).to_string()),attrs);
            }
            self.native_static_objects.insert(method.clone(),o);
            return Ok(Some(o));
        }
        // Annex B: %RegExp% itself owns observable, reconfigurable static
        // accessors. Every alias must be the same persistent heap property
        // owner (not a virtual value), including descriptor and delete paths.
        // Keep construction, species, name and prototype on this very same
        // canonical owner rather than losing them after the first accessor.
        if method=="RegExp"{
            let PropKey::Name(_) = key else{return Ok(None)};
            if let Some(o)=self.native_static_objects.get(method){return Ok(Some(*o));}
            let native=|m:String|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:m};
            let mut fields:Vec<(String,Value,(bool,bool,bool))>=vec![
                ("length".into(),Value::Int(2),(false,false,true)),
                ("name".into(),Value::String("RegExp".into()),(false,false,true)),
                ("prototype".into(),Value::Object(self.builtin_proto_for("RegExp")),(false,false,false)),
                // Preserve the pre-existing RegExp.escape static method. It
                // is a writable/configurable own function; the sidecar must
                // not hide it when materializing Annex-B legacy accessors.
                ("escape".into(),native("RegExp.escape".into()),(true,false,true)),
            ];
            for n in ["input","$_","lastMatch","$&","lastParen","$+",
                "leftContext","$`","rightContext","$'",
                "$1","$2","$3","$4","$5","$6","$7","$8","$9"]{
                fields.push((format!("«get»{n}"),native(format!("RegExpLegacy.get {n}")),
                    (false,false,true)));
                if matches!(n,"input"|"$_"){
                    fields.push((format!("«set»{n}"),native(format!("RegExpLegacy.set {n}")),
                        (false,false,true)));
                }
            }
            let species=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("species").unwrap());
            fields.push((format!("«get»{species}"),native("RegExp.get [Symbol.species]".into()),
                (false,false,true)));
            let keys=fields.iter().map(|(k,..)|k.clone()).collect::<Vec<_>>();
            let shape=self.heap.create_shape("Object".into(),keys,
                vec![crate::vm::helpers::dynamic_field_type();fields.len()],
                0,crate::vm::helpers::object_elem_kind());
            let o=self.heap.try_allocate(shape,fields.len())?;
            for (i,(key,value,attrs)) in fields.into_iter().enumerate(){
                heap_get_mut(&mut self.heap,o)?.fields[i]=value;
                self.property_attrs.insert((o.0,key.strip_prefix("«get»")
                    .or_else(||key.strip_prefix("«set»")).unwrap_or(&key).into()),attrs);
            }
            self.native_static_objects.insert("RegExp".into(),o);
            return Ok(Some(o));
        }
        // ---- Builtin CONSTRUCTOR function objects ------------------------
        // Every constructor the VM exposes as a `Value::BuiltinMethod` is a
        // real ECMAScript function object, so its `length`, `name`,
        // `prototype` and statics are ORDINARY own properties. Serving them
        // only through the virtual read path left `[[GetOwnProperty]]`,
        // `[[OwnPropertyKeys]]` and `[[Delete]]` with no owner at all: that is
        // why `Object.getOwnPropertyNames(ArrayBuffer)` answered `[]` and
        // `Reflect.ownKeys(Int8Array)` raised. Both are WRONG answers, not
        // missing features.
        //
        // The record is complete (see `builtin_ctor_own_keys`): a constructor
        // is either fully listed there — every node key plus the engine's own
        // extensions, in node's order — or not listed at all, so a PARTIAL key
        // list can never be produced. A realm-tagged constructor keeps its
        // realm-scoped storage above and is deliberately excluded.
        if method!="RegExp" {
            if let Some(keys)=Self::builtin_ctor_own_keys(method){
                // A realm-tagged constructor keeps the realm-scoped storage
                // materialized above; its tagged spelling is never a table
                // name, so this is belt-and-braces only.
                if crate::vm::realms::split_realm_builtin(method).is_some(){return Ok(None);}
                let PropKey::Name(k)=key else{return Ok(None)};
                // %Proxy% owns no `prototype` at all (ES 28.2.1). The gate has
                // to cover the key so the sidecar — which has no such slot —
                // answers its ABSENCE, instead of the generic virtual
                // `prototype` arm inventing a non-standard one.
                let absent_prototype=method=="Proxy" && k=="prototype";
                let is_species=Self::builtin_ctor_has_species(method)
                    && k==species_symbol_key();
                if !absent_prototype && !is_species && !keys.iter().any(|c|*c==k.as_str()){return Ok(None);}
                // %Object%'s statics already have one canonical owner, shared
                // with `Object.defineProperty(Object, "keys", …)` and the realm
                // reflection code, so reuse it rather than shadowing it with a
                // second record that would silently diverge on mutation.
                if method=="Object"{return self.object_static_properties().map(Some);}
                if let Some(o)=self.native_static_objects.get(method){return Ok(Some(*o));}
                // Build the whole record BEFORE the owner exists (the
                // `prototype` value can lazily materialize a prototype object),
                // then root the owner and fill it. Filling never allocates.
                let fields=self.builtin_ctor_sidecar_fields(method)?;
                let names=fields.iter().map(|f|f.0.clone()).collect::<Vec<_>>();
                let shape=self.heap.create_shape("Object".into(),names,
                    vec![crate::vm::helpers::dynamic_field_type();fields.len()],
                    0,crate::vm::helpers::object_elem_kind());
                let o=self.heap.try_allocate(shape,fields.len())?;
                self.native_static_objects.insert(method.clone(),o);
                for (i,(k,value,attrs)) in fields.into_iter().enumerate(){
                    heap_get_mut(&mut self.heap,o)?.fields[i]=value;
                    self.property_attrs.insert((o.0,
                        k.strip_prefix("«get»").unwrap_or(&k).to_string()),attrs);
                }
                return Ok(Some(o));
            }
        }
        let PropKey::Name(key)=key else{return Ok(None);};
        let regexp=matches!(method.as_str(),"RegExp.exec"|"RegExp.test");
        let species_key=species_symbol_key();
        // %Map%, %Set%, %Array%, %ArrayBuffer%, %RegExp% and %TypedArray% all
        // carry a real @@species accessor whose getter returns the receiver.
        let species=matches!(method.as_str(),"Map"|"Set"|"Array"|"ArrayBuffer"|"RegExp"|"TypedArray")
            && key==species_key;
        // Iterator static methods are mutable own data properties, rather
        // than synthesized read-only BuiltinMethod names. Their identity,
        // writable/configurable attributes, deletion and replacement must
        // be backed by the canonical heap property storage.
        let iterator_static=method=="Iterator" &&
            matches!(key.as_str(),"from"|"concat"|"zip"|"zipKeyed");
        // Date and Array.fromAsync statics share the canonical native
        // own-property heap store with iterators and builtins.
        let date_static=method=="Date" && matches!(key.as_str(),"now"|"parse"|"UTC");
        let number_static=method=="Number" && matches!(key.as_str(),"isNaN"|"isFinite"|"isInteger"|"isSafeInteger"|"parseInt"|"parseFloat");
        let string_static=method=="String" && matches!(key.as_str(),"raw"|"fromCharCode"|"fromCodePoint");
        let bigint_static=method=="BigInt" && matches!(key.as_str(),"asIntN"|"asUintN");
        let error_static=method=="Error" && key=="isError";
        // Array statics are ordinary configurable data properties, shared by
        // every reference to the Array constructor. The old virtual-only
        // representation could report a descriptor but ignored subsequent
        // define/delete/write, breaking verifyProperty(Array, "of"/"from").
        // Materialize the WHOLE static group together so fromAsync and
        // @@species never shadow each other after first lookup.
        let array_static=method=="Array" && matches!(key.as_str(),"from"|"of"|"isArray"|"fromAsync");
        // %Symbol%'s well-known symbols are real own properties
        // ({writable:false, enumerable:false, configurable:false}), so
        // GetOwnPropertyDescriptor / hasOwnProperty / OwnKeys must see them
        // — the virtual read path alone answered Get but made every
        // `verifyProperty(Symbol, 'iterator', …)` test fail.
        let symbol_static=method=="Symbol" &&
            matches!(key.as_str(),"name"|"length"|"prototype"|"for"|"keyFor"
                |"toPrimitive"|"iterator"|"toStringTag"|"hasInstance"|"isConcatSpreadable"
                |"species"|"match"|"replace"|"search"|"split"|"unscopables"
                |"asyncIterator"|"dispose"|"asyncDispose"|"matchAll");
        // ArrayBuffer.isView is a persistent, writable/configurable OWN
        // property of the native constructor, not a prototype method.
        let arraybuffer_isview=method=="ArrayBuffer" && key=="isView";
        if !Self::temporal_static_key(method,key)
            && !(regexp && matches!(key.as_str(),"name"|"length"))
            && !species && !iterator_static && !date_static && !array_static && !arraybuffer_isview
            && !number_static && !bigint_static && !string_static && !error_static && !symbol_static {return Ok(None);}
        if let Some(o)=self.native_static_objects.get(method){return Ok(Some(*o));}
// One constructor can own several static keys at once — %Array% has
         // both `fromAsync` and @@species, %ArrayBuffer% both `isView` and
         // @@species — so the sidecar is the union of every applicable key
         // rather than the first match. A first-match sidecar would shadow
         // the other statics for the lifetime of the cached object.
         // Invariant: every gated key of a family implies the WHOLE family, so
         // the owner cached above can never be missing a gated key.
         let mut names:Vec<String>=Vec::new();
         // The %Array% static-method sidecar and its @@species accessor are
         // one persistent property owner. Install BOTH regardless of which
         // property is queried first; otherwise Array.of then Array[@@species]
         // lost the species getter (an observable semantic regression).
         // %ArrayBuffer% owns the same kind of pair — `isView`, a writable
         // configurable data property, plus the @@species accessor — so it
         // installs the union too, in one fixed order (string key before the
         // symbol key, matching the spec own-property order), no matter which
         // of the two is read first. Deriving the sidecar from the queried
         // key alone silently deleted the other property for the lifetime of
         // the cached owner; because `ArrayBuffer.prototype.slice` reads
         // @@species internally, a single `slice()` on any buffer used to
         // turn `ArrayBuffer.isView` into `undefined` process-wide.
         if arraybuffer_isview || method=="ArrayBuffer" {names.push("isView".into());}
         if species || method=="Array" || method=="ArrayBuffer" {names.push(format!("«get»{species_key}"));}
         if method=="Array"{
             names.extend(["isArray","from","of","fromAsync"].map(String::from));
         }
         if iterator_static {names.extend(["from","concat","zip","zipKeyed"].map(String::from));}
         if regexp {names.push("length".to_string());names.push("name".to_string());}
         if date_static {names.extend(["now","parse","UTC"].map(String::from));}
         if number_static {names.extend(["isNaN","isFinite","isInteger","isSafeInteger","parseInt","parseFloat"].map(String::from));}
         if bigint_static {names.extend(["asIntN".into(),"asUintN".into()]);}
         if string_static {names.extend(["fromCharCode","fromCodePoint","raw"].map(String::from));}
         if error_static {names.push("isError".into());}
         if symbol_static {
             // Spec own-property order: length, name, prototype, then the
             // statics in source order. The well-known symbols follow the
             // spec table's alphabetical order (node agrees).
             names.extend(["length","name","prototype","for","keyFor"].map(String::from));
             names.extend(["asyncDispose","asyncIterator","dispose","hasInstance","isConcatSpreadable",
                 "iterator","match","matchAll","replace","search","species","split",
                 "toPrimitive","toStringTag","unscopables"].map(String::from));
         }
         if names.is_empty() {
             names.extend(["from","compare","fromEpochMilliseconds","fromEpochNanoseconds","prototype"]
                 .into_iter().filter(|k|Self::temporal_static_key(method,k))
                 .map(str::to_owned));
         }
        let shape=self.heap.create_shape("Object".into(),names.clone(),
            vec![crate::vm::helpers::dynamic_field_type();names.len()],
            0,crate::ir::types::ElemKind::PackedObject);
        let o=self.heap.try_allocate(shape,names.len())?;
        for (i,k) in names.iter().enumerate(){
            let value=if k.starts_with("«get»"){
                Value::BuiltinMethod{receiver:Box::new(Value::Null),
                    method:format!("{method}.get [Symbol.species]")}
            }else if symbol_static && crate::runtime::symbol::well_known_symbol(&k).is_some(){
                Value::Symbol(crate::runtime::symbol::well_known_symbol(&k).unwrap())
            }else if symbol_static && k=="length"{
                // `Symbol ( description )` — the parameter is optional.
                Value::Int(0)
            }else if symbol_static && k=="name"{
                Value::String("Symbol".into())
            }else if regexp{
                if k=="length"{Value::Int(1)}else{Value::String(builtin_fn_name(method).ok_or("missing native name")?.into())}
            }else if k=="prototype"{Value::Object(self.builtin_proto_for(method))}
                else{Value::BuiltinMethod{receiver:Box::new(Value::Null),
                    // ES Number.parseInt/parseFloat are the *same function*
                    // objects as the corresponding global aliases.
                    method:if number_static && matches!(k.as_str(),"parseInt"|"parseFloat"){
                        k.clone()
                    }else{format!("{method}.{k}")}
                }};
            heap_get_mut(&mut self.heap,o)?.fields[i]=value;
            self.property_attrs.insert((o.0,
                k.strip_prefix("«get»").unwrap_or(k).to_string()),
                if k.starts_with("«get»") || regexp{(false,false,true)}
                else if symbol_static && crate::runtime::symbol::well_known_symbol(&k).is_some(){
                    // ES: every well-known symbol is {writable:false,
                    // enumerable:false, configurable:false}.
                    (false,false,false)
                }
                else if symbol_static && matches!(k.as_str(),"length"|"name"){(false,false,true)}
                else if k=="prototype"{(false,false,false)}else{(true,false,true)});
        }
        self.native_static_objects.insert(method.clone(),o);
        Ok(Some(o))
    }

    /// Reserved `native_static_objects` key for the expando bag of a native
    /// function value. The `«…»` form can never collide with an intrinsic
    /// method name, so the tracing/remap loops that walk that map see an
    /// ordinary extra GC root and nothing else.
    /// Probe a reserved `<prefix><method>` key of `native_static_objects`
    /// without materialising the concatenated name.
    ///
    /// The map is a `HashMap<String, _>`, so it can only be probed by a
    /// `Borrow<str>` of its key — the concatenation has to exist somewhere.
    /// It used to be a `format!` per probe, i.e. a `malloc`/`free` pair on
    /// every builtin-receiver read that reached the sidecar path (5 % of such
    /// a read in `malloc`). ONE thread-local buffer is reused instead: the
    /// bytes are still copied and the map still hashes and compares them, so
    /// the answer is byte-identical; only the allocator traffic is gone.
    ///
    /// Re-entrancy: the closure only runs a hash-map probe, which never calls
    /// back into the engine, so the buffer cannot be borrowed twice.
    fn reserved_sidecar(&self,prefix:&str,method:&str)->Option<ObjectRef>{
        // No expando was ever installed, so no key can be present: answer
        // without the thread-local borrow, the key build and the probe. This
        // is the state of every program that never mutates a builtin, and the
        // probe is reached per level by the for-in witness walk.
        if self.native_static_objects.is_empty(){
            return None;
        }
        RESERVED_KEY_BUF.with(|b|{
            let mut b=b.borrow_mut();
            b.clear();
            b.push_str(prefix);
            b.push_str(method);
            self.native_static_objects.get(b.as_str()).copied()
        })
    }
    fn builtin_expando_key(method:&str)->String{format!("{}{method}",Self::BUILTIN_EXPANDO_PREFIX)}
    /// Reserved key for the holder object recording an overridden
    /// `[[Prototype]]` of a native function value.
    fn builtin_proto_key(method:&str)->String{format!("{}{method}",Self::BUILTIN_PROTO_PREFIX)}
    /// Prefixes of the two reserved key families. They are `«…»` names, so
    /// they can never collide with an intrinsic method name; the tracing and
    /// relocation loops that walk `native_static_objects` therefore see an
    /// ordinary extra GC root and nothing else.
    ///
    /// A store is created only when a guest MUTATES a native function value,
    /// so a program that never does pays nothing: a non-`BuiltinMethod`
    /// receiver returns from both lookups at their first line.
    const BUILTIN_EXPANDO_PREFIX:&'static str="«expando»";
    const BUILTIN_PROTO_PREFIX:&'static str="«proto-link»";
    /// The field name of the `[[Prototype]]` value inside that holder. It is
    /// an internal `«…»` slot, so it is never enumerated as an own key.
    const BUILTIN_PROTO_SLOT:&'static str="«prototype-link»";

    /// The expando bag of `obj` — the ordinary heap object that stores own
    /// properties a guest defined on a native function value beyond the
    /// intrinsics it publishes. `create` allocates it on first use (the bag is
    /// reached only through `native_static_objects`, so it is a moving-GC root
    /// from the moment it exists and remaps with every other sidecar).
    pub(crate) fn builtin_expando(&mut self,obj:&Value,create:bool)->Result<Option<ObjectRef>,String>{
        let Value::BuiltinMethod{method,..}=obj else{return Ok(None);};
        if let Some(o)=self.reserved_sidecar(Self::BUILTIN_EXPANDO_PREFIX,method){return Ok(Some(o));}
        if !create{return Ok(None);}
        let k=Self::builtin_expando_key(method);
        // A NON-EXTENSIBLE intrinsic must not gain a new store: refusing here
        // is what makes `Object.defineProperty(frozenBuiltin, "x", …)` throw and
        // `Reflect.defineProperty` answer `false` instead of silently creating a
        // writable slot on an object the guest made non-extensible.
        if !self.builtin_accepts_new_properties(obj)?{return Ok(None);}
        let Value::Object(bag)=self.vm_new_object()? else{return Ok(None)};
        // The bag is pure internal storage: it is never handed to the guest as
        // a value, so its own `[[Prototype]]` stays null (no chain walks it).
        if let Ok(h)=crate::vm::helpers::heap_get_mut(&mut self.heap,bag){
            crate::vm::helpers::set_proto_link(h,None);
        }
        self.native_static_objects.insert(k,bag);
        Ok(Some(bag))
    }

    /// [[IsExtensible]]-gate for the expando store: false for %ThrowTypeError%
    /// and for a native value whose canonical record was sealed/frozen.
    fn builtin_accepts_new_properties(&mut self,obj:&Value)->Result<bool,String>{
        let Value::BuiltinMethod{method,..}=obj else{return Ok(false)};
        if method=="ThrowTypeError"{return Ok(false);}
        if let Some(c)=self.native_canonical_storage(obj,&PropKey::Name("length".into()))?{
            if !crate::runtime::object::is_extensible(crate::vm::helpers::heap_get(&self.heap,c)?){
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The `[[Prototype]]` recorded for a native function value, if a guest
    /// mutation installed one. `None` means "the intrinsic table decides".
    pub(crate) fn builtin_proto_override(&mut self,obj:&Value)->Option<Value>{
        let Value::BuiltinMethod{method,..}=obj else{return None;};
        let holder=*self.native_static_objects.get(&Self::builtin_proto_key(method))?;
        let h=crate::vm::helpers::heap_get(&self.heap,holder).ok()?;
        let idx=self.heap.get_shape(h.shape_id)?.field_names.iter()
            .position(|n|n==Self::BUILTIN_PROTO_SLOT)?;
        h.fields.get(idx).cloned()
    }

    /// Store `proto` as the real `[[Prototype]]` of a native function value.
    /// The holder is a fresh ordinary object with one `«prototype-link»`
    /// field, so the value is traced (and relocated) by the existing GC.
    fn set_builtin_proto_override(&mut self,obj:&Value,proto:Value)->Result<(),String>{
        let Value::BuiltinMethod{method,..}=obj else{
            return Err("TypeError: prototype mutation target is not a native function".into());
        };
        let k=Self::builtin_proto_key(method);
        let holder=match self.native_static_objects.get(&k){
            Some(o)=>*o,
            None=>{
                let Value::Object(o)=self.vm_new_object()? else{
                    return Err("TypeError: prototype holder allocation failed".into());
                };
                self.native_static_objects.insert(k,o);
                o
            }
        };
        self.set_prop_object(holder,&PropKey::Name(Self::BUILTIN_PROTO_SLOT.into()),proto)?;
        Ok(())
    }

    /// ES `[[SetPrototypeOf]]` for a value that is not a heap object.
    ///
    /// Returns `Ok(false)` when the operation is REFUSED by the target (a
    /// non-extensible target, or a cycle) — the caller decides whether that is
    /// a `TypeError` (`Object.setPrototypeOf`, `__proto__ =`) or the return
    /// value `false` (`Reflect.setPrototypeOf`). `Err` is reserved for the
    /// cases ES raises on: a non-object target, or a prototype that is neither
    /// an Object nor null.
    ///
    /// A `Value::BuiltinMethod` has no heap link, so its `[[Prototype]]` is
    /// stored in a sidecar holder ([`Self::builtin_proto_override`]) and the
    /// intrinsic table is bypassed. `%ThrowTypeError%` is the one frozen
    /// intrinsic object node ships, so a retarget there is refused.
    pub(crate) fn builtin_set_proto(&mut self,obj:&Value,proto:&Value)->Result<bool,String>{
        let Value::BuiltinMethod{method,..}=obj else{return Ok(false)};
        if !matches!(proto,Value::Null|Value::Object(_)|Value::BuiltinMethod{..}){
            return Err(self.proto_type_error(proto));
        }
        if method=="ThrowTypeError"{return Ok(false);}
        if let Some(current)=self.builtin_proto_override(obj){
            if current==*proto{return Ok(true);}
        }
        if !self.builtin_is_extensible(obj)?{return Ok(false);}
        if !self.builtin_proto_change_is_acyclic(obj,proto)?{return Ok(false);}
        self.set_builtin_proto_override(obj,proto.clone())?;
        Ok(true)
    }

    /// `Object.prototype`-style message for a prototype that is neither an
    /// Object nor null (node's exact text for the same call).
    fn proto_type_error(&mut self,proto:&Value)->String{
        format!("TypeError: Object prototype may only be an Object or null: {}",
            self.render_value(proto))
    }

    /// True when the prototype chain starting at `proto` cannot reach
    /// `target`. Both links are followed: heap objects through their encoded
    /// link (plus a class object's callable «super» slot), native function
    /// values through their recorded override or — when none is installed —
    /// through the same intrinsic table `vm_object_get_prototype_of` answers
    /// from. The hop bound keeps a pathological guest-made cycle finite.
    fn builtin_proto_change_is_acyclic(&mut self,target:&Value,proto:&Value)->Result<bool,String>{
        let mut hop=proto.clone();
        for _ in 0..64{
            if Self::same_builtin_identity(&hop,target){return Ok(false);}
            match hop{
                Value::Object(o)=>{
                    // A class object's real [[Prototype]] may be a callable
                    // superclass recorded in its «super» slot, so read both
                    // views before following the chain.
                    let (link,sup)={
                        let h=crate::vm::helpers::heap_get(&self.heap,o)?;
                        let sup=if crate::vm::helpers::shape_name_of(&self.heap,o).as_deref()==Some("Class"){
                            match h.fields.get(2){
                                Some(v@Value::BuiltinMethod{..})=>Some(v.clone()),
                                _=>None,
                            }
                        }else{None};
                        (crate::vm::helpers::proto_of(h),sup)
                    };
                    if let Some(v)=sup{
                        if Self::same_builtin_identity(&v,target){return Ok(false);}
                    }
                    let Some(p)=link else{return Ok(true);};
                    hop=Value::Object(p);
                }
                Value::BuiltinMethod{..}=>{
                    if let Some(v)=self.builtin_proto_override(&hop){hop=v;continue;}
                    hop=self.vm_object_get_prototype_of(hop)?;
                }
                _=>return Ok(true),
            }
        }
        // Unbounded chain: refuse rather than install a cycle.
        Ok(false)
    }

    /// Identity test for two values on a prototype chain. Objects compare by
    /// heap index; a native function value compares by its intrinsic method
    /// tag, which is exactly the key its `[[Prototype]]` override is stored
    /// under (the receiver is an invocation detail, not identity).
    fn same_builtin_identity(a:&Value,b:&Value)->bool{
        match (a,b){
            (Value::Object(x),Value::Object(y))=>x==y,
            (Value::BuiltinMethod{method:m1,..},Value::BuiltinMethod{method:m2,..})=>m1==m2,
            _=>false,
        }
    }

    /// [[IsExtensible]] of a native function value: the expando bag carries
    /// the flag once the guest materialized it (see
    /// [`Self::builtin_integrity`]); until then the value is extensible.
    pub(crate) fn builtin_is_extensible(&mut self,obj:&Value)->Result<bool,String>{
        let Value::BuiltinMethod{method,..}=obj else{return Ok(false)};
        if method=="ThrowTypeError"{return Ok(false);}
        if let Some(bag)=self.builtin_expando(obj,false)?{
            return Ok(crate::runtime::object::is_extensible(
                crate::vm::helpers::heap_get(&self.heap,bag)?));
        }
        Ok(true)
    }

    /// `Object.preventExtensions/seal/freeze/isExtensible/isSealed/isFrozen`
    /// for a native function value. The intrinsics it publishes are ordinary
    /// own properties, so the operation is applied to BOTH records that hold
    /// them (the canonical sidecar and the expando bag) — that is what makes
    /// `Object.freeze(Array)` refuse a later define of an existing static
    /// exactly as node does. Returns the value node returns (the target for
    /// the mutating operations, the boolean for the queries).
    pub(crate) fn builtin_integrity(&mut self,obj:Value,op:&str)->Result<Value,String>{
        let Value::BuiltinMethod{method,..}=&obj else{
            return Err("TypeError: intrinsic integrity target is not a native function".into());
        };
        if method=="ThrowTypeError"{
            return Ok(match op{"isExtensible"=>Value::Bool(false),"isSealed"|"isFrozen"=>Value::Bool(true),_=>obj});
        }
        // The canonical record is materialized through the same lookup every
        // own-property read uses, so freezing never invents a second store.
        let canonical=self.native_canonical_storage(&obj,&PropKey::Name("length".into()))?;
        match op{
            "isExtensible"=>{
                let mut ext=true;
                for r in [canonical,self.builtin_expando(&obj,false)?].into_iter().flatten(){
                    if !crate::runtime::object::is_extensible(crate::vm::helpers::heap_get(&self.heap,r)?){ext=false;}
                }
                Ok(Value::Bool(ext))
            }
            "isSealed"|"isFrozen"=>{
                // Without a canonical record the value publishes its own
                // properties only virtually, so it can never be reported
                // sealed/frozen (it may also have no own property at all).
                let Some(canonical)=canonical else{return Ok(Value::Bool(false));};
                let mut yes=matches!(self.vm_object_integrity(Value::Object(canonical),op)?,Value::Bool(true));
                if let Some(bag)=self.builtin_expando(&obj,false)?{
                    yes&=matches!(self.vm_object_integrity(Value::Object(bag),op)?,Value::Bool(true));
                }
                Ok(Value::Bool(yes))
            }
            _=>{
                // A mutation must be able to reach EVERY own property, or it
                // would report success while leaving the intrinsic statics
                // writable. A value whose own properties are purely virtual
                // therefore keeps the fail-closed dispatch (unchanged).
                let Some(canonical)=canonical else{
                    return Err("TypeError: intrinsic integrity dispatch pending".into());
                };
                let bag=self.builtin_expando(&obj,true)?
                    .ok_or("TypeError: intrinsic integrity dispatch pending")?;
                self.vm_object_integrity(Value::Object(canonical),op)?;
                self.vm_object_integrity(Value::Object(bag),op)?;
                Ok(obj)
            }
        }
    }
    pub fn vm_get_prop(&mut self, obj: Value, key: Value) -> Result<Value, String> {
        // Thin owned wrapper: the implementation borrows both operands so a
        // caller that already holds them (the environment-chain walk, which
        // reads one property per hop) never pays a `Value::String` clone.
        self.vm_get_prop_ref(&obj, &key)
    }

    /// A property key as node spells it inside an error message.
    ///
    /// The VM encodes a Symbol key as `@@symbol:<id>` (`helpers::to_prop_key`);
    /// that id is engine identity and must never reach the guest, so an
    /// encoded symbol key prints as `Symbol(description)` — exactly what node
    /// prints (`null[Symbol('kk')]` ⇒ `(reading 'Symbol(kk)')`). Every other
    /// key is already its own canonical string form (`prop_key_name`), which
    /// for an integer index is the decimal text node prints too.
    fn message_key_text(&self, key: &PropKey) -> String {
        let name = crate::vm::helpers::prop_key_name(key);
        if let Some(id) = name
            .strip_prefix("@@symbol:")
            .and_then(|n| n.parse::<u64>().ok())
        {
            return self.symbol_text(id);
        }
        // A class private name is stored as `«priv»#x` (or `«p<fid>»#x` for a
        // per-class brand). The compiler prefix is engine storage; node prints
        // the source-level `#x` (`Cannot use 'in' operator to search for '#x'
        // in null`), which is exactly the tail after the prefix.
        if crate::vm::helpers::is_private_key(&name) {
            if let Some(rest) = name.strip_prefix("«priv»") {
                return rest.to_string();
            }
            if let Some(rest) = name.strip_prefix("«p") {
                if let Some(at) = rest.find('»') {
                    return rest[at + '»'.len_utf8()..].to_string();
                }
            }
        }
        name
    }

    /// `Symbol(description)` for symbol id `id`, from the realm's own symbol
    /// registry — the guest-visible description, never the internal id.
    pub(crate) fn symbol_text(&self, id: u64) -> String {
        match self.symbol_registry.description(id) {
            Some(units) => format!("Symbol({})", String::from_utf16_lossy(&units)),
            None => "Symbol()".to_string(),
        }
    }

    /// `render`, except that a Symbol prints its guest-visible description.
    ///
    /// `helpers::render` deliberately refuses to spell a symbol's id (it has no
    /// registry), so a local symbol renders as `Symbol()`. Everywhere the
    /// interpreter itself builds a message it DOES have the registry, and node
    /// prints the description (`Object.create(Symbol('d'))` ⇒ `…: Symbol(d)`).
    fn render_value(&self, v: &Value) -> String {
        match v {
            Value::Symbol(id) => self.symbol_text(*id),
            _ => crate::vm::helpers::render(v),
        }
    }

    /// node's `Cannot read properties of <receiver> (reading '<key>')`.
    ///
    /// The receiver is named by its JS type (`null` / `undefined`), never by
    /// the VM's `Value` debug form, and the property name is part of the
    /// message — both are guest-visible in node (V8 11+).
    fn nullish_read_error(&self, obj: &Value, key: &PropKey) -> String {
        let what = if matches!(obj, Value::Null) { "null" } else { "undefined" };
        format!(
            "TypeError: Cannot read properties of {what} (reading '{}')",
            self.message_key_text(key)
        )
    }

    /// node's `Cannot set properties of <receiver> (setting '<key>')`.
    fn nullish_write_error(&self, obj: &Value, key: &PropKey) -> String {
        let what = if matches!(obj, Value::Null) { "null" } else { "undefined" };
        format!(
            "TypeError: Cannot set properties of {what} (setting '{}')",
            self.message_key_text(key)
        )
    }

    /// node's RequireObjectCoercible message, shared by `Object.keys` and
    /// friends, `Object.prototype.hasOwnProperty.call(null, …)` and the
    /// `delete` operator on a nullish base.
    fn require_object_coercible_error() -> String {
        "TypeError: Cannot convert undefined or null to object".to_string()
    }

    /// Synchronous, Proxy-aware `[[Get]]` for internal callers that cannot
    /// suspend (the `ArrayIterator` reading `length` and the current index —
    /// `ops_iter::iterator_length` / `vm_array_iterator_next`). A plain
    /// `vm_get_prop` treats a Proxy as an ordinary `«proxyTarget»/«proxyHandler»`
    /// object and answers `undefined`, so an array Proxy iterated exactly zero
    /// times (`for (x of new Proxy([1,2,3], {}))`).
    ///
    /// A Proxy whose handler provably carries no `get` trap forwards `[[Get]]`
    /// to its target with the Proxy as receiver — the exact spec answer
    /// (ES [[Get]] step: GetMethod(handler,"get") is undefined ⇒ forward), and
    /// purely synchronous. Any case that would need to run guest code (a `get`
    /// trap may be present, a nested Proxy target, a forwarded accessor, or a
    /// revoked Proxy) DECLINES with a TypeError rather than inventing a value
    /// the real trap would have produced: a synchronous reader must never
    /// answer a wrong result. Non-Proxy values take the ordinary path,
    /// unchanged.
    pub(crate) fn vm_get_prop_proxy_aware(&mut self, obj: Value, key: Value) -> Result<Value, String> {
        if let Value::Object(o) = &obj {
            let is_proxy = heap_get(&self.heap, *o)
                .map(|h| h.flags & crate::runtime::object::PROXY_INSTANCE != 0)
                .unwrap_or(false);
            if is_proxy {
                return self.proxy_sync_get(*o, &key);
            }
        }
        self.vm_get_prop(obj, key)
    }

    /// The trap-free `[[Get]]` forward for a Proxy (see
    /// [`Self::vm_get_prop_proxy_aware`]).
    fn proxy_sync_get(&mut self, o: ObjectRef, key: &Value) -> Result<Value, String> {
        self.proxy_sync_get_recv(o, key, Value::Object(o))
    }

    /// `proxy_sync_get` carrying the [[Get]] *receiver*: when a trap-free Proxy
    /// forwards to another trap-free Proxy, the original receiver survives the
    /// whole chain (ES [[Get]] threads `Receiver` through every forward).
    fn proxy_sync_get_recv(&mut self, o: ObjectRef, key: &Value, recv: Value) -> Result<Value, String> {
        let h = heap_get(&self.heap, o)?;
        let target = h.fields.first().cloned().unwrap_or(Value::Undefined);
        let handler = h.fields.get(1).cloned().unwrap_or(Value::Undefined);
        if !self.reflect_object(&handler) {
            return Err("TypeError: Cannot perform 'get' on a proxy that has been revoked".into());
        }
        let Value::Object(t) = &target else {
            return Err("TypeError: Proxy get requires a suspended VM continuation".into());
        };
        if self.handler_chain_may_have_trap(&handler, "get") {
            // GetMethod(handler,"get") may be a guest callable; honoring it
            // needs a suspended continuation this reader does not have.
            return Err("TypeError: Proxy get trap requires a suspended VM continuation".into());
        }
        // A nested Proxy target needs ITS own `get` trap; recurse only while
        // that Proxy is also provably trap-free (same receiver throughout).
        let target_is_proxy = heap_get(&self.heap, *t)
            .map(|th| th.flags & crate::runtime::object::PROXY_INSTANCE != 0)
            .unwrap_or(true);
        if target_is_proxy {
            return self.proxy_sync_get_recv(*t, key, recv);
        }
        // `%TypedArray%.prototype.length` (and byteLength/byteOffset/buffer)
        // is an inherited ACCESSOR: the ordinary walk would answer it from the
        // view as a virtual own property, but here the Receiver is the Proxy,
        // which has no `[[TypedArrayName]]` slot — that MUST be a TypeError.
        // Only the four string keys can name it; the guard is one enum test,
        // so the common (non-typed-array) forward pays nothing extra.
        if let Value::String(name) = key {
            if self.ta_has_inherited_accessor(*t, name.as_str()) {
                return self.ta_proto_accessor_value(name.as_str(), &recv);
            }
        }
        // Walk the target's chain with the receiver threaded through. If the
        // chain itself meets another Proxy, its `get` trap must run — which
        // this synchronous reader cannot do — so decline rather than skip it.
        match self.vm_get_until_proxy(target, key, recv)? {
            Ok(crate::vm::ops_classes::PropOutcome::Value(v)) => Ok(v),
            Ok(crate::vm::ops_classes::PropOutcome::Getter(..)) => {
                Err("TypeError: Proxy forwarded getter requires a suspended VM continuation".into())
            }
            Err(_proxy) => {
                Err("TypeError: Proxy get requires a suspended VM continuation".into())
            }
        }
    }

    /// Run one `%TypedArray%.prototype` accessor — `length`, `byteLength`,
    /// `byteOffset` or `buffer` — against an explicit Receiver.
    ///
    /// These four are inherited ACCESSORS whose brand check is on the
    /// Receiver, not on the object that holds the accessor. A Proxy has no
    /// `[[TypedArrayName]]` internal slot, so `new Proxy(ta,{}).length` and
    /// `Reflect.get(ta,"length",proxy)` MUST throw a TypeError (node does);
    /// a real typed array used as the Receiver answers its own value
    /// (`Reflect.get(new Int8Array(3),"length",new Int8Array(5))` is 5).
    ///
    /// The ordinary walk answers these keys early as *virtual own properties
    /// of the view* (`ta_prop`), which is exactly right when the Receiver IS
    /// that view and wrong for every forwarding path. Those paths call this
    /// function instead, so the answer is single-sourced with the
    /// `TA.get …` builtin getter.
    pub(crate) fn ta_proto_accessor_value(&self, name: &str, receiver: &Value) -> Result<Value, String> {
        let bad = || "TypeError: incompatible TypedArray getter receiver".to_string();
        let Value::Object(o) = receiver else { return Err(bad()); };
        let sn = crate::vm::helpers::shape_name_of(&self.heap, *o)
            .filter(|s| crate::vm::helpers::is_typed_array_name(s))
            .ok_or_else(bad)?;
        match name {
            "buffer" => Ok(Value::Object(self.ta_view(*o).ok_or_else(bad)?.0)),
            "length" => Ok(Value::Int(self.ta_length(*o) as i32)),
            "byteLength" => Ok(Value::Number(
                (self.ta_length(*o) * crate::vm::helpers::typed_array_bpe(&sn)) as f64,
            )),
            "byteOffset" => {
                let (b, off, len) = self.ta_view(*o).ok_or_else(bad)?;
                let offset = if self
                    .buffers
                    .view_length(b.0, off, len.unwrap_or(0),
                        crate::vm::helpers::typed_array_bpe(&sn), len.is_none())
                    .is_some() { off } else { 0 };
                Ok(Value::Number(offset as f64))
            }
            _ => Err("TypeError: unknown TypedArray getter".into()),
        }
    }

    /// `true` when `name` on typed-array view `t` really resolves to the
    /// inherited `%TypedArray%.prototype` accessor: neither the view itself
    /// nor a prototype hop BEFORE `%TypedArray%.prototype` owns the key
    /// (a user override, a subclass prototype property, delete/redefine, or
    /// a named sidecar property all shadow it and take the ordinary walk).
    /// A non-typed-array `t`, key or an unrepresentable hop (Proxy, a nested
    /// typed array, a chain that never reaches `%TypedArray%.prototype`)
    /// answers `false`: the caller then keeps the ordinary algorithm.
    pub(crate) fn ta_has_inherited_accessor(&mut self, t: ObjectRef, name: &str) -> bool {
        if !matches!(name, "length" | "byteLength" | "byteOffset" | "buffer") {
            return false;
        }
        if crate::vm::helpers::shape_name_of(&self.heap, t)
            .is_none_or(|s| !crate::vm::helpers::is_typed_array_name(&s))
        {
            return false;
        }
        if self.heap.array_named_property(t, name).is_some() {
            return false;
        }
        let ta_proto = self.builtin_proto_for("TypedArray");
        let mut cur = heap_get(&self.heap, t).ok().and_then(proto_of);
        let mut hops = 0usize;
        while let Some(p) = cur {
            hops += 1;
            if hops > 256 { return false; }
            if p == ta_proto { return true; }
            if self.heap.array_named_property(p, name).is_some() { return false; }
            let Ok(h) = heap_get(&self.heap, p) else { return false; };
            if h.flags & crate::runtime::object::PROXY_INSTANCE != 0 { return false; }
            if let Some(sh) = self.heap.get_shape(h.shape_id) {
                if crate::vm::helpers::is_typed_array_name(&sh.name) { return false; }
                if sh.field_names.iter().any(|f| f == name
                    || f.strip_prefix("«get»") == Some(name)
                    || f.strip_prefix("«set»") == Some(name)
                    || f.strip_prefix("«m»") == Some(name))
                {
                    return false;
                }
            }
            cur = proto_of(h);
        }
        false
    }

    /// Borrowed-receiver/key `GetProp`. Identical semantics to
    /// [`Self::vm_get_prop`]; see the comment there for the guard order.
    pub(crate) fn vm_get_prop_ref(&mut self, obj: &Value, key: &Value) -> Result<Value, String> {
        // VM callers commonly know both operands are an ordinary Object and
        // a primitive String. Take the same guarded own-data lane as GetProp
        // BEFORE converting the key into an owned PropKey. This removes one
        // temporary String allocation and a second heap resolution for an
        // exact own slot; exotic keys, Proxy, getters and module namespace
        // stay on the original observable algorithm.
        if let (Value::Object(o), Value::String(n)) = (obj, key) {
            if let Some(v) = self.try_fast_ordinary_own_load_name(*o, n) {
                return Ok(v);
            }
            // A repeated holderless miss on this shape/key answers `undefined`
            // without the walk, its per-hop prefix scans, or the key clone
            // below (see `NEG_CACHE`). The verdict is re-verified against the
            // live shape chain on every hit, so it can never be stale.
            if neg_cache_enabled() && n.is_ascii() && neg_absent_verdict(&self.heap, *o, n) {
                return Ok(Value::Undefined);
            }
        }
        // The Symbol twin of that lane, for the same reason: the generic path
        // below derives `@@symbol:<id>` with `format!` (one `String`
        // allocation per read) and then asks `get_prop_object` for exactly the
        // answer `try_fast_ordinary_own_load_name` gives. Nothing between here
        // and there can answer for a heap Object first: the two
        // `Value::BuiltinMethod` receiver tests cannot match an Object, and
        // `native_static_storage` (canonical sidecar plus expando bag) returns
        // `None` for every non-`BuiltinMethod` receiver. So an own-data hit IS
        // the answer; every other Symbol case (a miss, a Proxy, an accessor,
        // an exotic store) keeps the unchanged algorithm.
        if let (Value::Object(o), Value::Symbol(id)) = (obj, key) {
            let mut buf = [0u8; SYMBOL_KEY_MAX];
            let name = encoded_symbol_key_name(*id, &mut buf);
            if let Some(v) = self.try_fast_ordinary_own_load_name(*o, name) {
                return Ok(v);
            }
        }
        // A primitive String receiver with the primitive String key "length"
        // is the second hottest property read after an own object field
        // (`s.length` in a loop). Answer it BEFORE `prop_key`, which clones
        // the key String on every access. The generic path below reaches the
        // identical `Value::Int(vm_str_len(s))` answer for this exact
        // (receiver, key) pair with no intervening side effect: every guard
        // between here and the `Value::String` match arm either does not
        // match a primitive receiver or is side-effect free (`prop_key`
        // cannot fail for a String key, and `native_static_storage` returns
        // `None` for a non-BuiltinMethod without allocating). Every other
        // string key — an index, a method name, an annex-B name, a symbol —
        // keeps the original observable algorithm, so no answer changes.
        if let (Value::String(s), Value::String(n)) = (obj, key) {
            if n == "length" {
                return Ok(Value::Int(s.len_units() as i32));
            }
        }
        if let Value::BuiltinMethod{method,..}=obj {
            if let Some((home,base))=crate::vm::realms::split_realm_builtin(method){
                return self.vm_realm_builtin_get(home,base,obj.clone(),key.clone());
            }
        }
        // Every `Object.assign(...)` (and every other %Object% static) re-reads
        // the builtin off the constructor. The canonical route below allocates
        // a `PropKey` `String` and walks the whole `native_canonical_storage`
        // chain only to reach `object_static_properties()` and answer one own
        // data field. %Object%'s static record is a plain ordinary object whose
        // own keys are exactly `builtin_ctor_own_keys("Object")`, and
        // `get_prop_object` would answer it with this same guarded own-data
        // read, so a hit is the identical value. Anything else — a deleted key
        // (shape no longer ordinary), an accessor, a frozen record, a
        // not-yet-built record — declines here and the unchanged algorithm runs.
        if let (Value::BuiltinMethod{method,..}, Value::String(n)) = (obj, key) {
            if method.as_str()=="Object" {
                if let Some(keys)=Self::builtin_ctor_own_keys("Object") {
                    if keys.iter().any(|c| *c==n.as_str()) {
                        if let Some(owner)=self.object_static_storage {
                            if let Some(v)=self.try_fast_ordinary_own_load_name(owner,n) {
                                return Ok(v);
                            }
                        }
                    }
                }
            }
        }
        let key = prop_key(key)?;
        // Intl native functions have a canonical own-property store, but
        // Function.prototype.call/apply/bind must remain inherited functions.
        // A user-defined own override (even undefined) still shadows them.
        if let (Value::BuiltinMethod{method,..},PropKey::Name(n))=(obj,&key) {
            if (crate::vm::intl_support::intl_function_metadata(method).is_some()
                || matches!(method.as_str(),"PromiseInternal.resolve"|"PromiseInternal.reject"|"WeakRef"|"WeakRefProto.deref"|"FinalizationRegistry"|"FinalizationRegistryProto.register"|"FinalizationRegistryProto.unregister"))
                && matches!(n.as_str(),"call"|"apply"|"bind") {
                if let Some(o)=self.native_static_storage(obj,&key)? {
                    if self.vm_has_own_prop(Value::Object(o),Value::String(n.clone().into()))? {
                        return self.get_prop_object(o,&key);
                    }
                }
                return Ok(Value::BuiltinMethod{
                    receiver:Box::new(obj.clone()),method:format!("FunctionProto.{n}")
                });
            }
        }
        // %Map% and %Set% have a real @@species accessor whose getter
        // returns the receiver. Ordinary property access must invoke it,
        // not expose its stored getter function as a property value.
        // %Array%, %ArrayBuffer%, %SharedArrayBuffer%, %RegExp% and
        // %TypedArray% share the same accessor shape.
        if let Value::BuiltinMethod{method,..}=obj{
            if matches!(method.as_str(),"Map"|"Set"|"Array"|"ArrayBuffer"|"SharedArrayBuffer"|"RegExp"|"TypedArray") &&
                matches!(&key,PropKey::Name(k) if k==species_symbol_key()){
                return Ok(obj.clone());
            }
        }
        if let Some(o)=self.native_static_storage(obj,&key)?{
            // An intrinsic's native sidecar stores OWN function properties,
            // not its Function.prototype inheritance. In particular native
            // functions must still inherit Object.prototype helpers such as
            // hasOwnProperty, even if their sidecar has no such own slot.
            let inherited_helper=matches!(&key,PropKey::Name(n) if matches!(n.as_str(),
                "hasOwnProperty"|"propertyIsEnumerable"|"isPrototypeOf"|"valueOf"|"toString"));
            if !inherited_helper || self.vm_has_own_prop_name(o,&key_name_ref(&key))? {
                return self.get_prop_object(o,&key);
            }
        }
        match obj {
            Value::Object(o) => self.get_prop_object(*o, &key),
            Value::Utf16String(units) => match &key {
                PropKey::Index(i) => Ok(if *i < 0 { Value::Undefined } else {
                    units.get(*i as usize).map(|&u| Value::from_utf16_units(vec![u]))
                        .unwrap_or(Value::Undefined)
                }),
                PropKey::Name(n) if n == "length" => Ok(Value::Int(units.len() as i32)),
                _ => {
                    let proto = self.builtin_proto_for("String");
                    self.get_prop_object(proto, &key)
                }
            },
            Value::String(s) => match &key {
                PropKey::Index(i) => Ok(if *i < 0 {
                    Value::Undefined
                } else {
                    s.unit(*i as usize).map(|u| Value::from_utf16_units(vec![u]))
                        .unwrap_or(Value::Undefined)
                }),
                PropKey::Name(n) if n == "length" => Ok(Value::Int(s.len_units() as i32)),
                _ => {
                    let proto = self.builtin_proto_for("String");
                    self.get_prop_object(proto, &key)
                }
            },
            Value::Int(i) => match &key {
                PropKey::Name(n) if n == "toString" => {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(obj.clone()),
                        method: "Number.toString".to_string(),
                    })
                }
                PropKey::Name(n) if matches!(n.as_str(),"toFixed"|"toExponential"|"toPrecision") => {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(obj.clone()),
                        method: format!("Number.{n}"),
                    })
                }
                PropKey::Name(n) if n == "valueOf" => {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(obj.clone()),
                        method: "Number.valueOf".to_string(),
                    })
                }
                _ => Ok(Value::Undefined),
            },
            Value::Float(f) => match &key {
                PropKey::Name(n) if n == "toString" => {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(obj.clone()),
                        method: "Number.toString".to_string(),
                    })
                }
                PropKey::Name(n) if matches!(n.as_str(),"toFixed"|"toExponential"|"toPrecision") => {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(obj.clone()),
                        method: format!("Number.{n}"),
                    })
                }
                PropKey::Name(n) if n == "valueOf" => {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(obj.clone()),
                        method: "Number.valueOf".to_string(),
                    })
                }
                _ => Ok(Value::Undefined),
            },
            Value::Number(f) => match &key {
                PropKey::Name(n) if n == "toString" => {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(obj.clone()),
                        method: "Number.toString".to_string(),
                    })
                }
                PropKey::Name(n) if matches!(n.as_str(),"toFixed"|"toExponential"|"toPrecision") => {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(obj.clone()),
                        method: format!("Number.{n}"),
                    })
                }
                PropKey::Name(n) if n == "valueOf" => {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(obj.clone()),
                        method: "Number.valueOf".to_string(),
                    })
                }
                _ => Ok(Value::Undefined),
            },
            Value::Symbol(_)=>match &key{
                PropKey::Name(n) if n=="valueOf"=>Ok(Value::BuiltinMethod{receiver:Box::new(obj.clone()),method:"Symbol.valueOf".into()}),
                PropKey::Name(n) if n==&format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap())=>Ok(Value::BuiltinMethod{receiver:Box::new(obj.clone()),method:"Symbol.toPrimitive".into()}),
                PropKey::Name(n) if n=="toString"=>Ok(Value::BuiltinMethod{receiver:Box::new(obj.clone()),method:"Symbol.toString".into()}),
                // `description` is an INHERITED accessor, not a direct
                // registry read. vm_get_prop_or_accessor boxes primitive
                // symbols for prototype lookup and invokes the current
                // getter with the original primitive receiver, observing
                // override and deletion of Symbol.prototype.description.
                _=>Ok(Value::Undefined),
            },
            Value::Bool(b) => match &key {
                PropKey::Name(n) if n == "toString" => {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(obj.clone()),
                        method: "Boolean.toString".to_string(),
                    })
                }
                PropKey::Name(n) if n == "valueOf" => {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(obj.clone()),
                        method: "Boolean.valueOf".to_string(),
                    })
                }
                _ => Ok(Value::Undefined),
            },
            Value::Null | Value::Undefined => Err(self.nullish_read_error(obj, &key)),
            // Builtin namespace objects: `Symbol.iterator` and friends are
            // well-known symbol values; `Object.keys` / `Object.getPrototypeOf`
            // / `Object.prototype` are served here; `call`/`apply` on any
            // builtin method value wrap it as Function.prototype.call/apply.
            Value::BuiltinMethod { method, .. } => {
                if let PropKey::Name(n)=&key {
                    if method=="Object" && Self::object_static_key(n){
                        let o=self.object_static_properties()?;
                        return self.get_prop_object(o,&key);
                    }
                    if self.temporal_builtin_deleted.contains(&(method.clone(),n.clone())) {
                        // A deleted own function name/length exposes the
                        // inherited Function.prototype defaults.
                        if method.starts_with("Reflect.")||object_function_metadata(method){
                            if n=="name"{return Ok(Value::String(String::new().into()));}
                            if n=="length"{return Ok(Value::Int(0));}
                        }
                        return Ok(Value::Undefined);
                    }
                    if let Some((native_name,native_length))=
                        crate::runtime::temporal::function_metadata(method).or_else(|| {
                            Some((builtin_fn_name(method)?, builtin_fn_length(method)? as _))
                        })
                    {
                        if n=="name" {return Ok(Value::String(native_name.into()));}
                        if n=="length" {return Ok(Value::Number(native_length as f64));}
                    }
                }
                match (method.as_str(), &key) {
                ("Proxy",PropKey::Name(n)) if n=="revocable"=>{
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Proxy.revocable".into()})
                }
                (m,PropKey::Name(n)) if m.starts_with("Intl.") && n=="supportedLocalesOf"
                    && crate::vm::intl_support::is_intl_constructor(m) =>
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("{m}.supportedLocalesOf")}),
                ("Iterator",PropKey::Name(n)) if matches!(n.as_str(),"from"|"concat"|"zip"|"zipKeyed") => Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("Iterator.{n}")}),
                ("Iterator", PropKey::Name(n)) if n=="prototype" => Ok(Value::Object(self.builtin_proto_for("Iterator"))),
                ("Symbol", PropKey::Name(n)) if n=="prototype" => Ok(Value::Object(self.builtin_proto_for("Symbol"))),
                ("Symbol", PropKey::Name(n)) => Ok(match crate::vm::helpers::well_known_symbol(n) {
                    // `Symbol.name`/`Symbol.length` are the function's own
                    // properties, not well-known symbol keys.
                    Some(id) if n != "name" && n != "length" => Value::Symbol(id),
                    _ if n == "name" => Value::String("Symbol".into()),
                    _ if n == "length" => Value::Int(0),
                    _ if n == "for" || n == "keyFor" => Value::BuiltinMethod {
                        receiver: Box::new(Value::Null),
                        method: format!("Symbol.{n}"),
                    },
                    _ => Value::Undefined,
                }),
                ("Number",PropKey::Name(n)) if matches!(n.as_str(),"isNaN"|"isFinite"|"isInteger"|"isSafeInteger")=>{
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("Number.{n}")})
                }
                ("Number",PropKey::Name(n)) if matches!(n.as_str(),"parseInt"|"parseFloat")=>{
                    Ok(crate::vm::helpers::builtin_global(n).unwrap_or(Value::Undefined))
                }
                ("Number",PropKey::Name(n)) if matches!(n.as_str(),"MAX_VALUE"|"MIN_VALUE"|"MAX_SAFE_INTEGER"|"MIN_SAFE_INTEGER"|"EPSILON"|"NaN"|"POSITIVE_INFINITY"|"NEGATIVE_INFINITY")=>{
                    Ok(Value::Float(match n.as_str(){
                        "MAX_VALUE"=>f64::MAX,"MIN_VALUE"=>f64::from_bits(1),
                        "MAX_SAFE_INTEGER"=>9007199254740991.0,"MIN_SAFE_INTEGER"=>-9007199254740991.0,
                        "EPSILON"=>f64::EPSILON,"NaN"=>f64::NAN,
                        "POSITIVE_INFINITY"=>f64::INFINITY,_=>f64::NEG_INFINITY
                    }))
                }
                ("RegExp",PropKey::Name(n)) if n=="escape"=>{
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"RegExp.escape".into()})
                }
                ("String",PropKey::Name(n)) if matches!(n.as_str(),"fromCharCode"|"fromCodePoint")=>{
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("String.{n}")})
                }
                ("Math",PropKey::Name(n)) if matches!(n.as_str(),"E"|"PI"|"LN2"|"LN10"|"LOG2E"|"LOG10E"|"SQRT2"|"SQRT1_2")=>{
                    use std::f64::consts::*;
                    Ok(Value::Float(match n.as_str(){
                        "E"=>E,"PI"=>PI,"LN2"=>LN_2,"LN10"=>LN_10,
                        "LOG2E"=>LOG2_E,"LOG10E"=>LOG10_E,"SQRT2"=>SQRT_2,_=>FRAC_1_SQRT_2
                    }))
                }
                ("BigInt",PropKey::Name(n)) if matches!(n.as_str(),"asIntN"|"asUintN")=>{
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("BigInt.{n}")})
                }
                ("Uint8Array",PropKey::Name(n)) if matches!(n.as_str(),"fromBase64"|"fromHex")=>{
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("Uint8Array.{n}")})
                }
                (m,PropKey::Name(n)) if crate::vm::helpers::is_typed_array_name(m)&&n=="BYTES_PER_ELEMENT"=>{
                    Ok(Value::Int(crate::vm::helpers::typed_array_bpe(m) as i32))
                }
                (m,PropKey::Name(n)) if (m=="TypedArray"||crate::vm::helpers::is_typed_array_name(m))&&matches!(n.as_str(),"from"|"of")=>{
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("TA.{n}")})
                }
                ("Date",PropKey::Name(n)) if matches!(n.as_str(),"hasOwnProperty"|"propertyIsEnumerable")=>{
                    Ok(Value::BuiltinMethod{receiver:Box::new(obj.clone()),method:format!("ObjectProto.{n}")})
                }
                ("Array",PropKey::Name(n)) if n=="from"||n=="fromAsync"=>{
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("Array.{n}")})
                }
                ("Array",PropKey::Name(n)) if n=="of"=>{
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Array.of".into()})
                }
                ("Map", PropKey::Name(n)) if n=="groupBy" =>
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Map.groupBy".into()}),
                ("Array", PropKey::Name(n)) if n == "isArray" => {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(Value::Null),
                        method: "Array.isArray".to_string(),
                    })
                }
                ("Reflect",PropKey::Name(n)) if reflect_method(n)=>{
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("Reflect.{n}")})
                }
                ("Reflect",PropKey::Name(n)) if n==&format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").unwrap())=>{
                    Ok(Value::String("Reflect".into()))
                }
                ("Object", PropKey::Name(n))
                    if matches!(
                        n.as_str(),
                        "groupBy" | "fromEntries" | "keys" | "getPrototypeOf" | "defineProperty" | "getOwnPropertyDescriptor"
                            | "create" | "defineProperties" | "getOwnPropertyNames" | "getOwnPropertySymbols" | "assign" | "setPrototypeOf" | "freeze"
                            | "is" | "entries" | "values" | "seal" | "preventExtensions"
                            | "isExtensible" | "isSealed" | "isFrozen" | "hasOwn" | "getOwnPropertyDescriptors"
                    ) =>
                {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(Value::Null),
                        method: format!("Object.{n}"),
                    })
                }
                // `Math.<fn>` / `JSON.<fn>` — static namespace methods.
                ("Math", PropKey::Name(n))
                    if matches!(
                        n.as_str(),
                        "abs" | "acos" | "acosh" | "asin" | "asinh" | "atan" | "atanh" | "atan2"
                            | "cbrt" | "ceil" | "clz32" | "cos" | "cosh" | "exp" | "expm1"
                            | "floor" | "fround" | "f16round" | "hypot" | "imul" | "log" | "log1p" | "log2"
                            | "log10" | "max" | "min" | "pow" | "random" | "round" | "sign"
                            | "sin" | "sinh" | "sqrt" | "tan" | "tanh" | "trunc" | "sumPrecise"
                    ) =>
                {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(Value::Null),
                        method: format!("Math.{n}"),
                    })
                }
                ("JSON", PropKey::Name(n)) if matches!(n.as_str(), "stringify" | "parse" | "rawJSON" | "isRawJSON") => {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(Value::Null),
                        method: format!("JSON.{n}"),
                    })
                }
                // `Date.now` / `Date.parse` / `Date.UTC` — static namespace
                // methods on the Date constructor (ES §21.4.3/§21.4.4).
                ("Date", PropKey::Name(n))
                    if matches!(n.as_str(), "now" | "parse" | "UTC") =>
                {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(Value::Null),
                        method: format!("Date.{n}"),
                    })
                }
                ("Object", PropKey::Name(n)) if n == "prototype" => {
                    let p = self.object_prototype();
                    Ok(Value::Object(p))
                }
                // Any other builtin constructor's `prototype` (Function,
                // Array, Map, …): the cached `{X}Prototype` object.
                (m, PropKey::Name(n))
                    if n == "prototype"
                        && (crate::vm::helpers::BUILTIN_GLOBALS.contains(&m)
                            || matches!(m,"TypedArray"|"GeneratorFunction"|"AsyncFunction"|"AsyncGeneratorFunction") || crate::vm::helpers::is_typed_array_name(m) || m.starts_with("Temporal.") || crate::vm::intl_support::is_intl_constructor(m)) =>
                {
                    let p = self.builtin_proto_for(m);
                    Ok(Value::Object(p))
                }

                (m, PropKey::Name(n))
                    if m.starts_with("Temporal.")
                        && (matches!(n.as_str(),"from" | "compare")
                            || (m=="Temporal.Instant" && matches!(n.as_str(),"fromEpochMilliseconds"|"fromEpochNanoseconds"))) =>
                {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(Value::Null),
                        method: format!("{m}.{n}"),
                    })
                }

                // Promise static methods: reject, resolve, all, race, allSettled, any
                ("Promise", PropKey::Name(n)) if n=="try"=>
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Promise.try".into()}),
                ("Promise", PropKey::Name(n)) if n=="withResolvers"=>
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Promise.withResolvers".into()}),
                ("Promise", PropKey::Name(n))
                    if matches!(n.as_str(), "reject" | "resolve" | "all" | "race" | "allSettled" | "any") =>
                {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(Value::Null),
                        method: format!("Promise.{n}"),
                    })
                }
                // ES RestrictedFunctionProperties: every native FUNCTION value
                // inherits %Function.prototype%'s poison `caller`/`arguments`
                // accessors, so a read throws exactly as node does
                // (`Array.caller` → TypeError). Namespace values (Math, JSON,
                // Reflect) are not functions and keep answering `undefined`,
                // which is why the guard is the same callability test the
                // `[[Set]]` funnel uses. An own property of either name (a
                // guest `Object.defineProperty(Array, "caller", …)`) is owned by
                // the sidecar/bag and was already answered above.
                (_, PropKey::Name(n))
                    if matches!(n.as_str(), "caller" | "arguments")
                        && builtin_fn_name_is_some(method) =>
                {
                    Err("TypeError: restricted arguments callee".into())
                }
                // `name` / `length` on any builtin FUNCTION value (a
                // constructor or a dotted method). The test262 harness reads
                // `ExpectedError.name` in `assert.throws`, so a missing `name`
                // turns every expected-throw failure into an unreadable
                // "Expected a undefined" message. Namespace objects (Math,
                // JSON, Reflect) are not functions and answer undefined.
                (_, PropKey::Name(n)) if n == "name" => Ok(match builtin_fn_name(method) {
                    Some(nm) => Value::String(nm.into()),
                    None => Value::Undefined,
                }),
                (_, PropKey::Name(n)) if n == "length" => Ok(match builtin_fn_length(method) {
                    Some(l) => Value::Int(l),
                    None => Value::Undefined,
                }),
                (_, PropKey::Name(n)) if matches!(n.as_str(), "call" | "apply" | "bind") => {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(obj.clone()),
                        method: format!("FunctionProto.{n}"),
                    })
                }
                // Builtin function values inherit Object.prototype through
                // Function.prototype. This includes legacy RegExp and Temporal
                // methods; generic native method dispatch must not lose the
                // inherited own-property helpers.
                (_,PropKey::Name(n)) if matches!(n.as_str(),
                    "hasOwnProperty"|"propertyIsEnumerable"|"isPrototypeOf"|"valueOf")=>
                    Ok(Value::BuiltinMethod{receiver:Box::new(obj.clone()),
                        method:format!("ObjectProto.{n}")}),
                (_,PropKey::Name(n)) if n=="toString"=>
                    Ok(Value::BuiltinMethod{receiver:Box::new(obj.clone()),
                        method:if builtin_fn_name_is_some(method) || crate::runtime::temporal::function_metadata(method).is_some(){
                            "FunctionProto.toString".into()
                        }else{"ObjectProto.toString".into()}}),
                // A typed-array constructor has no own @@species; it
                // inherits the accessor from the abstract %TypedArray%
                // intrinsic, whose getter returns its `this` value. Reading
                // `Uint8Array[Symbol.species]` therefore has to reach the
                // parent constructor and answer with the *original*
                // receiver, not with %TypedArray% itself.
                (m,PropKey::Name(n))
                    if crate::vm::helpers::is_typed_array_name(m)
                        && n==&format!("@@symbol:{}",
                            crate::runtime::symbol::well_known_symbol("species").unwrap())=>
                    Ok(obj.clone()),
                // All native constructor functions have [[Prototype]] =
                // %Function.prototype%. In particular a guest data property
                // added to Function.prototype must be visible through Array,
                // String and Function themselves, while remaining inherited
                // (Object.hasOwn(Array, key) is false). Ordinary scalar data
                // reads reuse the canonical prototype and heap descriptor;
                // no hardcoded guest values or synthetic own properties.
                (_,PropKey::Name(n)) if builtin_fn_name_is_some(method) => {
                    let parent=self.builtin_proto_for("Function");
                    if self.vm_has_own_prop(Value::Object(parent),Value::String(n.clone().into()))?{
                        self.get_prop_object(parent,&key)
                    }else{Ok(Value::Undefined)}
                },
                _ => Ok(Value::Undefined),
                }
            },
            // A user closure answers Function.prototype's call/apply/bind
            // with itself as the receiver.
            Value::Closure { .. } => match &key {
                PropKey::Name(n) if matches!(n.as_str(), "call" | "apply" | "bind"|"toString") => {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(obj.clone()),
                        method: format!("FunctionProto.{n}"),
                    })
                }
                PropKey::Name(n) if matches!(n.as_str(),"hasOwnProperty"|"propertyIsEnumerable"|"isPrototypeOf"|"valueOf")=>
                    Ok(Value::BuiltinMethod{receiver:Box::new(obj.clone()),method:format!("ObjectProto.{n}")}),
                _ => Ok(Value::Undefined),
            },
            _ => Ok(Value::Undefined), // boxed primitive lookup finds nothing
        }
    }

    /// The cached `Object.prototype` object (shape "Object"): its
    /// `toString` is the `ObjectProto.toString` builtin (ES
    /// Object.prototype.toString → "[object Tag]").
    /// Per spec, Object.prototype's [[Class]] is "Object", so
    /// Object.prototype.toString.call(Object.prototype) returns "[object Object]".
    pub fn object_prototype(&mut self) -> ObjectRef {
        if let Some(p) = self.builtin_protos.get("ObjectPrototype") {
            return *p;
        }
        // Use the base "Object" shape (id 1) so that shape_name_of returns "Object"
        let shape_id = self.object_shape();
        let obj = self.heap.allocate(shape_id, 0);
        // Object.prototype's prototype is null
        if let Ok(mut h) = crate::vm::helpers::heap_get_mut(&mut self.heap, obj) {
            crate::vm::helpers::set_proto_link(&mut h, None);
        }
        self.builtin_protos.insert("ObjectPrototype".to_string(), obj);
        // Own-property ORDER is observable (`Object.getOwnPropertyNames`,
        // `Reflect.ownKeys`, `for-in`), and node's %Object.prototype% reports
        // `constructor, __defineGetter__, __defineSetter__, hasOwnProperty,
        // __lookupGetter__, __lookupSetter__, isPrototypeOf,
        // propertyIsEnumerable, toString, valueOf, __proto__, toLocaleString`.
        // `toLocaleString` therefore comes AFTER the Annex B `__proto__`
        // accessor, so the key order — and the parallel field vector below —
        // is split around it instead of being one flat method list.
        let methods=["constructor","__defineGetter__","__defineSetter__","hasOwnProperty",
            "__lookupGetter__","__lookupSetter__","isPrototypeOf","propertyIsEnumerable",
            "toString","valueOf"];
        let mut names:Vec<String>=methods.iter().map(|m|m.to_string()).collect();
        // Annex B Object.prototype.__proto__ is a genuine inherited
        // accessor, not an enumerable value slot or a magic string key.
        names.push("«get»__proto__".into());
        names.push("«set»__proto__".into());
        names.push("toLocaleString".into());
        let shape=self.heap.create_shape("Object".into(),names,
            vec![crate::vm::helpers::dynamic_field_type();methods.len()+3],0,crate::vm::helpers::object_elem_kind());
        let h=self.heap.get_mut(obj);
        h.shape_id=shape;
        h.fields=methods.iter().map(|m|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:if *m=="constructor"{"Object".into()}else{format!("ObjectProto.{m}")}}).collect();
        h.fields.push(Value::BuiltinMethod{
            receiver:Box::new(Value::Null),method:"ObjectProto.__proto__get".into()
        });
        h.fields.push(Value::BuiltinMethod{
            receiver:Box::new(Value::Null),method:"ObjectProto.__proto__set".into()
        });
        h.fields.push(Value::BuiltinMethod{
            receiver:Box::new(Value::Null),method:"ObjectProto.toLocaleString".into()
        });
        for m in methods{self.property_attrs.insert((obj.0,m.into()),(true,false,true));}
        self.property_attrs.insert((obj.0,"toLocaleString".into()),(true,false,true));
        self.property_attrs.insert((obj.0,"__proto__".into()),(false,false,true));
        obj
    }

    /// The inherited-property verdict for a receiver that is **not** a heap
    /// object: a native function value (`Array`, `Array.prototype.push`, …) or
    /// a native namespace object (`Math`, `JSON`, `Reflect`, `Intl`, …).
    ///
    /// Such a value is an ordinary JS Object with a real `[[Prototype]]` —
    /// node answers `%Function.prototype%` for `Array.__proto__`, the `Error`
    /// constructor for `TypeError.__proto__`, `%TypedArray%` for
    /// `Int8Array.__proto__` and `%Object.prototype%` for `Math.__proto__` —
    /// but it carries no heap link, so `get_prop_or_accessor_walk` has nowhere
    /// to start and the value read used to stop at `undefined`.
    ///
    /// `vm_object_get_prototype_of` is the single source of that link (the
    /// very answer `Object.getPrototypeOf`/`Reflect.getPrototypeOf` return),
    /// so the two spellings cannot diverge. The walk then continues from the
    /// resolved `[[Prototype]]` with the ORIGINAL receiver as the accessor
    /// receiver: `__proto__` is an own ACCESSOR of `%Object.prototype%`, two
    /// hops up, so it must be invoked (never returned as a function value) —
    /// that is what makes `Array.__proto__` answer `%Function.prototype%`, and
    /// what lets `new Proxy(Array,{}).__proto__` reach the proxy's
    /// `getPrototypeOf` trap with the proxy as `this`.
    ///
    /// `None` means "this helper has no answer"; the caller keeps its own.
    ///
    /// `recv` is the `[[Get]]` receiver, which is NOT always `obj`:
    /// `Reflect.get(Array, "__proto__", proxy)` must run the inherited getter
    /// with the proxy as `this` (so its `getPrototypeOf` trap runs), exactly
    /// as the ordinary accessor walk does.
    pub(crate) fn builtin_inherited_lookup(
        &mut self,
        obj: &Value,
        key: &PropKey,
        recv: Value,
    ) -> Result<Option<crate::vm::ops_classes::PropOutcome>, String> {
        use crate::vm::ops_classes::PropOutcome;
        if !matches!(obj, Value::BuiltinMethod { .. }) {
            return Ok(None);
        }
        // The chain above a native function value is at most
        // `%Function.prototype% -> %Object.prototype% -> null`; an error
        // constructor inserts `Error` and a typed-array constructor inserts
        // `%TypedArray%`. Eight hops is far beyond any of them, and the bound
        // keeps a pathological guest-made cycle from looping.
        let mut hop = obj.clone();
        for _ in 0..8 {
            let parent = self.vm_object_get_prototype_of(hop.clone())?;
            match parent {
                Value::Null | Value::Undefined => return Ok(None),
                Value::Object(p) => {
                    return Ok(Some(self.get_prop_or_accessor_object(p, key, recv)?));
                }
                Value::BuiltinMethod { .. } => {
                    // This hop is itself a native function value whose OWN
                    // properties live in its GC-traced sidecar (`Error.name`,
                    // `Error.isError`, …). Only an own slot shadows the rest of
                    // the chain; an inherited accessor is found by continuing.
                    if let Some(own) = self.builtin_method_own_value(&parent, key)? {
                        return Ok(Some(PropOutcome::Value(own)));
                    }
                    hop = parent;
                }
                _ => return Ok(None),
            }
        }
        Ok(None)
    }

    /// The OWN property `key` of a native function value as a plain value, or
    /// `None` when it owns no such property. Mirrors the own-slot sources the
    /// generic builtin read consults (the static sidecar), never the inherited
    /// ones — `builtin_inherited_lookup` continues up the chain on `None`.
    fn builtin_method_own_value(
        &mut self,
        obj: &Value,
        key: &PropKey,
    ) -> Result<Option<Value>, String> {
        let Some(sidecar) = self.native_static_storage(obj, key)? else {
            return Ok(None);
        };
        let name = crate::vm::helpers::prop_key_name(key);
        if !self.vm_has_own_prop(Value::Object(sidecar), crate::vm::helpers::prop_key_value(key))? {
            return Ok(None);
        }
        Ok(Some(self.get_prop_object(sidecar, key)?))
    }

    /// True when some object on `start`'s prototype chain (inclusive) carries
    /// an own shape field named exactly `n`. Used to keep the builtin-method
    /// table from shadowing a user override installed on a builtin
    /// prototype: the VM materializes no `Array.prototype` methods as own
    /// fields, so a reassignment such as
    /// `Array.prototype[Symbol.iterator] = function* () { … }` creates the
    /// only own field on that prototype — and it must win over the table
    /// (spec OrdinaryGet: own properties are found before the table's
    /// shape-based answer would apply).
    pub fn chain_has_own_field(
        &self,
        start: ObjectRef,
        n: &str,
    ) -> Result<bool, String> {
        let mut cur = Some(start);
        let mut hops = 0usize;
        while let Some(c) = cur {
            hops += 1;
            if hops > 256 {
                break;
            }
            // One GC-safe object resolution per prototype hop. This helper
            // runs on property misses and must not re-resolve a moving handle
            // for the shape scan and then AGAIN for the prototype link.
            // Shapes are immutable; reuse the same exact-key/shape-guarded
            // own-slot cache as ordinary property loads.
            let h = heap_get(&self.heap, c)?;
            if let Some(shape) = self.heap.get_shape(h.shape_id) {
                if cached_own_field_slot(&self.heap, shape, n).is_some() {
                    return Ok(true);
                }
            }
            cur = proto_of(h);
        }
        Ok(false)
    }

    /// True when `n` was deleted (via `DelProp`) from some object on `start`'s
    /// prototype chain and the key is one the builtin fast path would serve.
    /// Used to suppress `builtin_method_for` so a deleted builtin-served
    /// property (e.g. `Array.prototype[Symbol.iterator]`) reads as `undefined`
    /// instead of being re-materialised.
    pub fn chain_has_deleted_prop(&self, start: ObjectRef, n: &str) -> bool {
        if self.deleted_builtin_props.is_empty() {
            return false;
        }
        let mut cur = Some(start);
        let mut hops = 0usize;
        while let Some(c) = cur {
            hops += 1;
            if hops > 256 {
                break;
            }
            if self.deleted_builtin_props.contains(&(c.0, n.to_string())) {
                return true;
            }
            let Ok(h) = heap_get(&self.heap, c) else { break };
            cur = proto_of(h);
        }
        false
    }

    pub(crate) fn string_exotic_primitive(&self,o:ObjectRef)->Option<&Value>{
        let h=heap_get(&self.heap,o).ok()?;
        let sh=self.heap.get_shape(h.shape_id)?;
        if sh.field_names.first().map(String::as_str)!=Some("«prim»"){return None;}
        let v=h.fields.first()?;
        matches!(v,Value::String(_)|Value::Utf16String(_)).then_some(v)
    }
    pub(crate) fn string_exotic_own(&self,o:ObjectRef,key:&PropKey)->Option<crate::runtime::object::PropertyDesc>{
        let v=self.string_exotic_primitive(o)?;
        // The key name is borrowed, not cloned: this runs on every
        // string-receiver read that is not an own index/length (`s.trim`,
        // `s.charAt`, …) and the clone was one `String` allocation per read.
        let name=key_name_ref(key);
        crate::runtime::string::string_exotic_descriptor(v,&name)
    }

    pub(crate) fn is_module_namespace(&self,o:ObjectRef)->bool{
        heap_get(&self.heap,o).ok().and_then(|h|self.heap.get_shape(h.shape_id)).is_some_and(|s|s.name=="ModuleNamespace")
    }

    /// Every ordinary-string operation on a deferred namespace invokes
    /// GetModuleExportsList and therefore EvaluateSync, including an unknown
    /// export name. Symbol-like keys and `then` are special and do not wake
    /// the module. Return the live identity after any moving-GC safepoint.
    pub(crate) fn defer_namespace_trigger(&mut self,o:ObjectRef,
        key:Option<&PropKey>)->Result<ObjectRef,String>{
        let Some(id)=self.deferred_namespace_id(o) else{return Ok(o)};
        if matches!(key,Some(PropKey::Name(n)) if
            n=="then" || n.starts_with("@@symbol:")){return Ok(o);}
        self.vm_activate_deferred_sync(id)?;
        self.module_deferred_namespaces.get(&id).cloned()
            .and_then(|ns|match ns {Value::Object(updated)=>Some(updated),_=>None})
            .ok_or_else(||"missing rooted deferred namespace after evaluation".into())
    }

    // Namespace fields contain traced binding records, never copied export
    // values. The only ordinary own field is @@toStringTag.
    pub(crate) fn module_namespace_value(&mut self,o:ObjectRef,key:&PropKey)->Result<Option<Value>,String>{
        let name=crate::vm::helpers::prop_key_name(key);
        // On deferred namespaces, even an unknown *ordinary string* key
        // calls GetModuleExportsList/EvaluateSync. Symbol-like keys and the
        // special `then` key never activate the module.
        if name=="then"&&self.deferred_namespace_id(o).is_some(){
            return Ok(Some(Value::Undefined));
        }
        let obj=self.defer_namespace_trigger(o,Some(key))?;
        let h=heap_get(&self.heap,obj)?;
        let sh=self.heap.get_shape(h.shape_id).ok_or("missing namespace shape")?;
        let Some(idx)=sh.field_names.iter().position(|k|k==&name) else{return Ok(None);};
        let slot=h.fields.get(idx).cloned().ok_or("missing namespace slot")?;
        if idx+1==sh.field_names.len(){return Ok(Some(slot));}
        let Value::Object(record)=slot else{return Err("invalid namespace binding record".into());};
        let h=heap_get(&self.heap,record)?;
        let [target,name]=h.fields.as_slice() else{return Err("invalid namespace binding".into());};
        let target=target.clone();let name=name.clone();
        if matches!(name,Value::Undefined){return Ok(Some(target));}
        let v=self.vm_get_prop(target,name)?;
        if matches!(v,Value::TdzSentinel){return Err("ReferenceError: module binding is uninitialized".into());}
        Ok(Some(v))
    }

    /// Fast existing own DATA read. Still checks a live object, live shape,
    /// live slot and exotic/sidecar guards for EVERY read. No prototype
    /// assumption is needed: an existing own data field wins before any
    /// inherited property by ECMAScript OrdinaryGet.
    ///
    /// Cached entries carry only slot offsets and names, never raw heap
    /// addresses; compaction, realm reuse and shape transitions are safe.
    pub(crate) fn try_fast_ordinary_own_load(
        &self, o:ObjectRef, key:&PropKey,
    )->Option<Value>{
        let PropKey::Name(n)=key else{return None;};
        self.try_fast_ordinary_own_load_name(o,n)
    }

    /// Borrowed string lookup, avoiding ToPropertyKey String allocation on
    /// proven primitive-string own-field loads. Other JS key types retain
    /// ordinary coercion and observable conversion sequencing.
    pub(crate) fn try_fast_ordinary_own_load_name(
        &self, o:ObjectRef, n:&str,
    )->Option<Value>{
        // `is_private_key` only ever matches names beginning with the
        // private `«` prefix (both of its patterns start with it), so the
        // leading-marker test below is a strict superset: dropping the
        // second call removes one outlined call per property access
        // without changing a single answer.
        // Both markers below are non-ASCII (`«` is U+00AB; PROP_KEY_ESCAPE is
        // U+10FFFE), so an all-ASCII key - the overwhelming common case - can
        // match neither. One `is_ascii()` scan (SIMD over the key) replaces the
        // leading-byte test plus the `contains` memchr for ASCII names; a
        // non-ASCII key still runs both checks unchanged.
        if !n.is_ascii() {
            if n.starts_with('«') {return None;}
            // A literal U+10FFFE is stored doubled in `Shape::field_names`; a raw
            // guest spelling must never be compared with storage names directly.
            if crate::vm::helpers::has_prop_key_escape(n) {return None;}
        }
        // Inline the `heap_get` bounds check instead of calling the
        // `Result<&HeapObject, String>` helper: the helper's error path builds
        // a `String`, which forces every call site to carry drop glue and a
        // landing pad for a value that is never produced on this path. The
        // check and the resolved reference are identical.
        if o.0 >= self.heap.object_count() { return None; }
        let h=self.heap.get(o);
        if h.flags & crate::runtime::object::PROXY_INSTANCE!=0{return None;}
        let shape=self.heap.get_shape(h.shape_id)?;
        // Dense array element lane: on a real Array, `a[i]` / `a["i"]` for a
        // canonical index is exactly the own data slot at `head + i`. A hole
        // (`TdzSentinel`), an out-of-range index, an element descriptor or the
        // named-property sidecar keeps the generic walk, which is the only
        // path that can answer those.
        if shape.flags == crate::vm::helpers::FLAG_ARRAY && shape.name.as_bytes() == b"Array" {
            if let Some(i) = crate::vm::helpers::canonical_array_index(n) {
                if i >= 0
                    && !crate::runtime::object::has_indexed_descriptors(h)
                    && h.flags & crate::runtime::object::ARRAY_NAMED_PROPERTIES == 0
                {
                    let slot = i as usize + crate::runtime::object::array_head(h);
                    if let Some(v) = h.fields.get(slot) {
                        if !matches!(v, Value::TdzSentinel) {
                            property_ic_direct_load();
                            return Some(clone_value(v));
                        }
                    }
                }
            }
            // `length`, a hole, an out-of-range index or an exotic element
            // store: the walk owns those answers.
            return None;
        }
        // ADMISSION, memoised per `(heap owner, shape id)`.
        //
        // The verdict "this immutable shape is plainly ordinary" is a pure
        // function of the shape, so it is answered from the dense thread-local
        // memo with one load instead of the shape-name / flags / engine-marker
        // chase below. `ADMIT_DECLINE` is a verdict the original checks also
        // reach (return `None`); `ADMIT_EXACT` — a dense-index name, an
        // engine-marker first field, or any memo miss — runs the ORIGINAL code
        // verbatim, so a shape whose treatment depends on the key or on the
        // live global-environment object never takes the memo's word for it.
        let admit = {
            let owner = self.heap.owner_id();
            let mut verdict = if shape_admit_on() {
                shape_admit_probe(owner, shape.id)
            } else {
                ADMIT_EXACT
            };
            if verdict == ADMIT_UNKNOWN {
                verdict = shape_admit_verdict(shape);
                shape_admit_record(owner, shape.id, verdict);
            }
            verdict
        };
        if admit == ADMIT_DECLINE {
            return None;
        }
        // A plainly ordinary shape with an empty field list has no own data
        // slot by construction (dense-index shapes are `ADMIT_EXACT`, never
        // `ADMIT_ORDINARY`), so `cached_own_field_slot` would scan an empty
        // list and answer `None`. Skip the call and its hash-index probe.
        if admit == ADMIT_ORDINARY && shape.field_names.is_empty() {
            return None;
        }
        if admit == ADMIT_EXACT {
            // A dense index object's shape name is `«idx:N»` — the only
            // ordinary-eligible name family that begins with 0xc2. Every other
            // shape name starts with a different byte, so one byte test keeps
            // this call off the hot path entirely.
            if shape.name.as_bytes().first() == Some(&0xc2) {
                // A dense index object's own properties are exactly the canonical
                // indices 0..k, and `fields[i]` is the value of own property `i`.
                if let Some(k)=index_shape_count(shape){
                    return crate::runtime::property_key::canonical_index(n)
                        .filter(|&i|i<k)
                        .map(|i|clone_value(&h.fields[i]));
                }
            }
            // ONE byte test on the shape name answers the whole ordinary-object
            // predicate. The eligible names are exactly "Object" and "shape+*";
            // every exotic family — ArrayBuffer/SharedArrayBuffer, the eleven
            // TypedArray constructors, DataView, Arguments, Closure, Class,
            // ModuleNamespace, Intl.* and every `«…»` marker shape — begins
            // with a different byte, so a first-byte mismatch rejects them all
            // before any full-name compare runs, and the one compare that does
            // run is an inlined fixed-width load rather than a `memcmp` call.
            let name_bytes = shape.name.as_bytes();
            // Same admitted class as `shape_admit_verdict`, including the
            // interned `PropertyDescriptor` shape.
            let ordinary = if ownprop_fast_on() {
                match name_bytes.first().copied() {
                    Some(b'O') => name_bytes.len() == 6 && name_bytes == b"Object",
                    Some(b's') => name_bytes.len() >= 6 && name_bytes.starts_with(b"shape+"),
                    Some(b'P') => name_bytes.len() == 17 && name_bytes == b"PropertyDescriptor",
                    _ => false,
                }
            } else {
                shape.name == "Object"
                    || shape.name.starts_with("shape+")
                    || shape.name == "PropertyDescriptor"
            };
            // A delete-derived descriptor (`shape-…`) is the same object's own
            // field list under another name: `vm_del_prop` copies the shape and
            // only renames it. The Tier-1 runtime handler writes a transfer
            // holder into the global record and deletes it again on every park,
            // so after the first park the record rests on `shape-baseline-frame`
            // for the rest of the run. Declining it sent EVERY global binding
            // read through the generic `get_prop_object` walk, which
            // re-materialises the key `String` and re-walks the chain: measured
            // on the getter probe, `direct_loads` fell from 2,000,003 to 238 of
            // 2,000,000 reads. The store lane
            // (`vm_fast_ordinary_own_store_slot`) and the site-IC learn
            // admission (`ic_own_load_core`) already admit it for a live
            // environment record; this is the read twin of that rule. It is a
            // NAME filter only: the slot still comes from the immutable shape's
            // own field list and every per-object guard below still runs, so
            // this lane can only answer what the walk answers.
            let resting_env = !ordinary
                && name_bytes.starts_with(b"shape-")
                && self.env_record(o, shape);
            if shape.flags!=0 || !(ordinary || resting_env) {
                return None;
            }
            // Environment records (`«outer»`-first lexical envs, `«this»`-first
            // global env) hold their bindings as plain data fields too, so they
            // qualify for this same guarded direct load. Every other guard is
            // unchanged, so anything that does not pass them still walks.
            // Testing the leading marker FIRST keeps the ordinary-object case
            // free of the two full key comparisons `env_is_record` performs:
            // neither environment marker can match a field that does not begin
            // with the private `«` prefix, so a non-marker first field already
            // proves `env_is_record` would answer false.
            let first_field = shape.field_names.first();
            let env_record = match first_field {
                Some(f) if f.starts_with('«') => self.env_is_record(o,shape),
                _ => false,
            };
            if !env_record && first_field.is_some_and(|f|f.starts_with('«')) {
                return None;
            }
        }
        // Read the immutable shape slot.
        //
        // The two sidecar probes that used to run here are PROVABLY
        // redundant once the shape is known ordinary. A `BufferTable` entry
        // is only ever created for an object whose shape name is
        // "ArrayBuffer" or "SharedArrayBuffer" — `vm_alloc_buffer_max` is
        // the sole writer and every one of its call sites passes one of
        // those two literals (a TypedArray *view* is never in the table;
        // only its backing ArrayBuffer is, and that object carries the
        // "ArrayBuffer" shape). A mapped-arguments entry is only ever
        // created for an object whose shape name is "Arguments"
        // (`vm_make_arguments`). Neither name passes the `ordinary` test
        // above, so an ordinary-shaped object can never carry either
        // sidecar, and the two hash probes could only ever answer "absent".
        let slot=cached_own_field_slot(&self.heap,shape,n)?;
        if !ownprop_fast_on()
            && (self.buffers.get(o.0).is_some() || self.heap.arguments_map(o).is_some())
        {
            return None;
        }
        let val=clone_value(h.fields.get(slot)?);
        property_ic_direct_load();
        Some(val)
    }

    fn get_prop_object(&mut self, mut cur: ObjectRef, key: &PropKey) -> Result<Value, String> {
        if let Some(v)=self.try_fast_ordinary_own_load(cur,key){return Ok(v);}
        let original=cur;
        // Private names never resolve to `undefined`: a receiver whose whole
        // prototype chain lacks the key fails the brand check with a
        // TypeError (spec PrivateGet). The chain is still walked because the
        // VM installs private *methods* on the class prototype under the
        // non-enumerable `«m»` prefix.
        let private_key = matches!(key, PropKey::Name(n) if crate::vm::helpers::is_private_key(n));
        // Hops of the walk in progress, kept only while every hop is a plain
        // ordinary object (see `NEG_CACHE`).
        let mut rec_chain = [0u32; NEG_MAX_HOPS];
        let mut rec_len = 0usize;
        let mut rec_on = neg_cache_enabled()
            && !private_key
            && matches!(key, PropKey::Name(n)
                if !n.is_empty() && n.len() <= NEG_KEY_INLINE && n.is_ascii());
        loop {
            // ONE GC-safe object resolution per prototype hop. The shape id,
            // the shape's flags, the field count, the module-namespace
            // predicate, the string-exotic own descriptor, the
            // buffer/typed-array shape predicates, the class predicate and
            // the prototype link are all read from this single borrow:
            // `is_module_namespace` and `string_exotic_own` each resolved
            // this same handle again, the shape was looked up twice more
            // for the flags and the exotic predicates, and the hop's
            // prototype link resolved the header a SECOND time below.
            //
            // The prototype link and the canonical «super» slot are safe to
            // read here because every path from this borrow to the walk's
            // tail is provably side-effect free: the namespace, string-
            // exotic, buffer (`vm_buffer_property`, `&self`) and typed-array
            // (`ta_prop`, pure reads) branches either return or fall through
            // without executing guest code or mutating a header, the array
            // and own-field reads are pure table lookups, and the
            // builtin-method guards (`chain_has_own_field`,
            // `chain_has_deleted_prop`, `collection_size_getter` — all
            // `&self`) never call into JavaScript. An `ObjectRef` is a
            // stable semantic index into the heap's slot table (the
            // collector forwards slots in place), so the link stays valid
            // even if a later hop's exotic handler allocates.
            let (shape_id, flags, nfields, module_ns, string_own, is_view, typed_shape,
                 next, is_class, super_slot, plain_hop) = {
                let h = heap_get(&self.heap, cur)?;
                // obj_flags() independently resolves this same heap handle
                // and then reads shape.flags. We already hold the validated
                // object and can read the exact authoritative shape flag.
                let shape = self.heap.get_shape(h.shape_id);
                let flags = shape.map(|shape| shape.flags).unwrap_or(0);
                // Both predicates are answered from the shape and the first
                // field already in hand, in the same order the helpers used.
                let module_ns = shape.is_some_and(|s| s.name == "ModuleNamespace");
                let string_own = shape
                    .filter(|s| s.field_names.first().map(String::as_str) == Some("«prim»"))
                    .and_then(|_| h.fields.first())
                    .filter(|v| matches!(v, Value::String(_) | Value::Utf16String(_)))
                    .and_then(|v| {
                        let name = key_name_ref(key);
                        crate::runtime::string::string_exotic_descriptor(v, &name)
                    });
                // Avoid allocating/cloning the shape name on every ordinary
                // inherited property miss. Only exotic buffer and typed-array
                // shapes require these specialised virtual property handlers.
                // The first byte rules out every ordinary shape name before
                // the eleven-way typed-array constructor match runs: all
                // eleven names begin with I, U, F or B.
                let is_view = shape.is_some_and(|s| s.name == "DataView");
                let typed_shape = shape
                    .filter(|s| matches!(s.name.as_bytes().first(), Some(b'I' | b'U' | b'F' | b'B'))
                        && crate::vm::helpers::is_typed_array_name(&s.name))
                    .map(|s| s.name.clone());
                // The prototype link, the class predicate and the canonical
                // «super» slot all come from one resolution of this handle.
                // `shape_name_of` cloned the shape's `name` String on every hop
                // just to compare it with "Class"; the borrowed comparison needs
                // no allocation and reads the same live shape.
                let is_class = shape.is_some_and(|s| s.name.as_bytes() == b"Class");
                let plain_hop = shape.is_some_and(|s| neg_plain_hop(s, h.flags));
                (h.shape_id, flags, h.fields.len(), module_ns, string_own, is_view, typed_shape,
                 proto_of(h), is_class, if is_class { h.fields.get(2).cloned() } else { None }, plain_hop)
            };
            if rec_on {
                if !plain_hop || rec_len >= NEG_MAX_HOPS {
                    rec_on = false;
                } else {
                    rec_chain[rec_len] = shape_id;
                    rec_len += 1;
                }
            }
            if module_ns {return Ok(self.module_namespace_value(cur,key)?.unwrap_or(Value::Undefined));}
            if let Some(d)=string_own {return Ok(d.value.unwrap_or(Value::Undefined));}
            if is_view || self.buffers.get(cur.0).is_some() {
                if let Some(v)=self.vm_buffer_property(cur,key)?{return Ok(v);}
            }
            if let Some(sn)=typed_shape {
                let name=key_name_ref(key);
                if let Some(d)=self.heap.array_named_property(cur,&name){
                    if d.accessor()&&!matches!(d.get,Some(Value::Undefined)|None){return Err("TypeError: named typed array getter requires callback dispatch".into());}
                    return Ok(d.value.clone().unwrap_or(Value::Undefined));
                }
                if let Some(v)=self.ta_prop(&sn,cur,key,flags,nfields)?{return Ok(v);}
            }
            if flags & crate::vm::helpers::FLAG_ARRAY != 0 {
                let name=key_name_ref(key);
                if let Some(d)=self.heap.array_named_property(cur,&name){
                    if d.accessor() && !matches!(d.get,Some(Value::Undefined)|None){
                        return Err("TypeError: named array getter requires callback dispatch".into());
                    }
                    return Ok(d.value.clone().unwrap_or(Value::Undefined));
                }

                // A string key that is a canonical array index reads the
                // backing store: `a["1"]` === `a[1]` (ES §10.4.2.1).
                let idx = match key {
                    PropKey::Index(i) => Some(*i),
                    PropKey::Name(n) => crate::vm::helpers::canonical_array_index(n),
                    _ => None,
                };
                if let Some(i) = idx {
                    if i>=0 {
                        if let Some(pair)=self.heap.indexed_accessor(cur,i as usize){
                            return if matches!(pair.get,Value::Undefined){Ok(Value::Undefined)}
                                else{Err("TypeError: indexed getter requires callback dispatch".into())};
                        }
                    }
                    if i >= 0 && (i as usize) < nfields {
                        // A front-gap array (see `runtime::object::array_head`)
                        // keeps its dead prefix in the backing store, so the
                        // logical index is `i + head`; the gap is zero for
                        // every other object.
                        let slot = {
                            let h = heap_get(&self.heap, cur)?;
                            let head = crate::runtime::object::array_head(h);
                            h.fields.get(i as usize + head).cloned()
                        };
                        if let Some(v) = slot {
                            if !matches!(v, Value::TdzSentinel) {
                                return Ok(v);
                            }
                        }
                    }
                    // hole / OOB: fall through to the prototype chain
                }
                if let PropKey::Name(n) = &key {
                    if n == "length" {
                        return Ok(crate::vm::helpers::int_or_float(self.heap.array_length(cur) as i64));
                    }
                }
            }
            // The shape is BORROWED, not cloned: `Shape::clone` allocates the
            // `name` String plus the `field_names`/`field_types` Vecs, and
            // this runs on every property read.
            if let Some(shape) = self.heap.get_shape(shape_id) {
                // An array-index key on an ordinary object is the canonical
                // string key (`o[1]` reads the own property "1"), so the
                // shape lookup is keyed by name (arrays consumed `Index`
                // above, against their backing store). A `Name` key is used
                // in place — no `prop_key_name` clone on the hot path.
                let index_owned;
                let n: &str = match key {
                    PropKey::Name(n) => n.as_str(),
                    PropKey::Index(i) => {
                        index_owned = i.to_string();
                        &index_owned
                    }
                };
                if let Some(idx) = cached_own_field_slot(&self.heap,shape,n) {
                    // Inlined fixed-width compare: `String == &str` lowers to
                    // a `memcmp` call, and this runs on every generic
                    // own-field hit.
                    if shape.name.as_bytes() == b"Arguments" {
                        if let Some(v) = self.heap.mapped_argument_value(cur, n) { return Ok(v); }
                    }
                    let v = clone_value(&heap_get(&self.heap, cur)?.fields[idx]);
                    return Ok(v);
                }
                if n=="size"{
                    if let Some(i)=shape.field_names.iter().position(|f|f=="«get»size"){
                        let v=&heap_get(&self.heap,cur)?.fields[i];
                        if let Value::BuiltinMethod{method,..}=v{
                            if matches!(method.as_str(),"MapProto.get size"|"SetProto.get size"){
                                return self.collection_size_getter(method,&Value::Object(original));
                            }
                        }
                        return Err("TypeError: size getter requires callback dispatch".into());
                    }
                }
                // Methods are stored with "«m»" prefix for non-enumerable attribute.
                // Check for the prefixed name.
                if let Some(idx) = shape
                    .field_names
                    .iter()
                    .position(|f| slot_matches(f, METHOD_PREFIX, n))
                {
                    let v = clone_value(&heap_get(&self.heap, cur)?.fields[idx]);
                    return Ok(v);
                }
                // Builtin method table for special shapes (shared with
                // the accessor-dispatch walk below). A user override
                // installed further up the chain (e.g. a reassigned
                // `Array.prototype[Symbol.iterator]`) wins: the chain is
                // still walked so the own field is found there. A deletion
                // (`delete Array.prototype[Symbol.iterator]`) suppresses
                // the fast path too, so the read resolves to `undefined`.
                // The builtin table is an exact, side-effect-free name test.
                // Most ordinary names are NOT builtins. Previously every
                // failed own-property read walked the *entire* prototype
                // chain here, then walked it AGAIN in the normal loop below,
                // just to decide whether to synthesize a nonexistent builtin.
                // Only pay for override/deletion/prototype guards when a
                // real builtin method has actually been recognized.
                //
                // The name is RESOLVED first and the payload is materialised
                // only on the arm that actually returns it: the guards below
                // read the live chain (`chain_has_own_field`), and on this
                // engine's materialised builtin prototypes they are true for
                // every array/string/collection method — the synthesized
                // value would be built, discarded and freed on every such
                // read. Resolution is allocation-free, so a suppressed read
                // now costs nothing. Nothing observable moves: the guards
                // were already side-effect free, and the materialised value is
                // byte-identical (`spec.value` builds the same
                // `Box<receiver>` + name the old code built eagerly).
                if let Some(spec) = builtin_method_spec(&shape.name, n) {
                    // The synthesized answer below also depends on
                    // `deleted_builtin_props`, which is not part of any shape,
                    // so this hop can never back an absent-key verdict.
                    rec_on = false;
                    let overridden = self.chain_has_own_field(cur, n)?;
                    let deleted = self.chain_has_deleted_prop(cur, n);
                    // A normal Object inherits Object.prototype's methods,
                    // but Object.create(null) does not. The intrinsic
                    // Object.prototype itself (null [[Prototype]]) still has
                    // own virtual builtins, so exempt that exact heap identity.
                    // A lexical/global ENVIRONMENT RECORD is an internal
                    // compiler structure with a NULL [[Prototype]] (see
                    // `detach_env_proto`), so it inherits nothing either: a
                    // routed read of a name the record does not own must keep
                    // walking the `«outer»` chain instead of being answered
                    // here with a synthesized `ObjectProto.*` method. The
                    // `<main>` global record deliberately keeps
                    // `Object.prototype`, so the null-prototype test below
                    // still exempts it.
                    let null_plain_object=(shape.name.as_bytes() == b"Object"
                        || self.env_is_record(cur,shape))
                        && proto_of(heap_get(&self.heap,cur)?).is_none()
                        && self.builtin_protos.get("ObjectPrototype")!=Some(&cur);
                    if !overridden && !deleted && !null_plain_object {
                        return Ok(spec.value(&Value::Object(cur)));
                    }
                }
            }
            // The prototype link, the class predicate and the canonical
            // «super» slot were read from this hop's single borrow above.
            match next {
                Some(p) => {
                    // A class object's [[Prototype]] IS its superclass
                    // constructor, and a BUILTIN superclass is a callable
                    // Value rather than a heap ObjectRef, so `proto_of`
                    // cannot encode it: the ordinary hop would land on
                    // %Function.prototype% and skip the superclass's statics
                    // entirely. Delegate the read instead, but only when a
                    // next prototype exists, so a getter already invoked on
                    // this object is not invoked twice.
                    if is_class {
                        if let Some(v@Value::BuiltinMethod{..})=super_slot {
                            // An inherited native `@@species` accessor answers
                            // its receiver — this class — so this plain walk
                            // must not answer the superclass the accessor sits
                            // on (`A[@@species] === A` for
                            // `class A extends Array {}`). A DATA species is
                            // that value; a guest getter is left to the
                            // accessor-dispatching walk.
                            if let Some(plain)=self.native_species_plain_value(
                                &v,Value::Object(original),key)?{return Ok(plain);}
                            let r=self.vm_get_prop(v,crate::vm::helpers::prop_key_value(key))?;
                            if !matches!(r,Value::Undefined) { return Ok(r); }
                        }
                    }
                    cur = p;
                }
                None => {
                    // Builtin constructors are callable Values, not heap
                    // ObjectRefs; a derived class retains its inherited
                    // constructor in the canonical «super» slot.
                    if is_class {
                        if let Some(v@Value::BuiltinMethod{..})=super_slot {
                            if let Some(plain)=self.native_species_plain_value(
                                &v,Value::Object(original),key)?{return Ok(plain);}
                            return self.vm_get_prop(v,crate::vm::helpers::prop_key_value(key));
                        }
                    }
                    if private_key {
                        return Err(format!(
                            "TypeError: Cannot read private member {} from an object whose class did not declare it",
                            self.message_key_text(key)
                        ));
                    }
                    if rec_on && rec_len > 0 {
                        if let PropKey::Name(n) = key {
                            neg_absent_record(&self.heap, original, n.as_str(), &rec_chain[..rec_len]);
                        }
                    }
                    return Ok(Value::Undefined)
                }
            }
        }
    }

    /// `define_field ro, rk, rv` — the class field-initializer write: add an
    /// own private field under its internal «…»-marked key (spec
    /// PrivateFieldAdd). Unlike `set_prop` this never brand-checks (the field
    /// comes into existence here) and never dispatches an accessor. A
    /// non-private key is refused: ordinary fields go through `set_prop`.
    /// Install an own field with [[DefineOwnProperty]] semantics: no
    /// accessor dispatch and no brand check. This is what a class field
    /// initializer (`this.x = …` in the spec's ClassFieldDefinitionEvaluation
    /// → CreateDataPropertyOrThrow) and an object-literal data property need —
    /// a [[Set]] would instead run an inherited accessor with the same name
    /// and silently DROP the field (node: with
    /// `Object.defineProperty(Object.prototype, 'constructor', {set})`,
    /// `{constructor: 1}` still has an own `constructor`).
    pub fn vm_define_field(&mut self, obj: Value, key: Value, val: Value) -> Result<(), String> {
        // A String key is BORROWED in place: `prop_key` clones it, and
        // DefineField runs once per object field — one String allocation
        // per field of every object literal. Any other key kind keeps the
        // exact original normalization and error.
        let owned_encoded;
        let owned;
        let n: &str = match &key {
            Value::String(s) if !crate::vm::helpers::has_prop_key_escape(s) => s.as_str(),
            Value::String(s) => {
                owned_encoded = crate::vm::helpers::well_formed_key_storage_name(s.as_str());
                owned_encoded.as_str()
            }
            _ => {
                owned = prop_key(&key)?;
                match &owned {
                    PropKey::Name(nm) => nm.as_str(),
                    PropKey::Index(i) => {
                        // A runtime-computed numeric class-field key
                        // (`class { [n] = v }` with an integer `n`) is
                        // ToPropertyKey'd to its canonical string, exactly as
                        // a constant `[10]` is by the lowering: define field
                        // "10" rather than reject it as a non-string key.
                        owned_encoded = i.to_string();
                        owned_encoded.as_str()
                    }
                }
            }
        };
        let Value::Object(o) = &obj else {
            return Err(format!(
                "TypeError: cannot add a private field to a non-object: {}",
                self.render_value(&obj)
            ));
        };
        let o = *o;
        // CreateDataPropertyOrThrow — the define a class field initializer and
        // an object-literal data property perform — is [[DefineOwnProperty]]
        // with {writable: true, enumerable: true, configurable: true}, so it
        // carries two rejections a bare slot write must not skip:
        //
        //   * a NON-configurable own property of the same name cannot be
        //     redefined as configurable. `class D extends B { [1] = 2 }` over
        //     an index B's constructor pinned with `configurable: false`
        //     throws in node, and an array's own `length` is always
        //     non-configurable, so `class A extends Array { ["length"] = 5 }`
        //     throws too;
        //   * a NON-extensible receiver cannot gain a property, so
        //     `Object.preventExtensions(this)` in a base constructor makes
        //     every field define of a derived class throw.
        //
        // Private fields are exempt: PrivateFieldAdd appends to the receiver's
        // private-element list, which neither rule governs, and a
        // re-initialization must keep overwriting the existing slot.
        let (slot, is_array, extensible) = {
            let h = heap_get(&self.heap, o)?;
            let shape = self.heap.get_shape(h.shape_id);
            let slot = shape.and_then(|s| cached_own_field_slot(&self.heap,s,n));
            let is_array = shape.is_some_and(|s| s.flags & crate::vm::helpers::FLAG_ARRAY != 0);
            (slot, is_array, crate::runtime::object::is_extensible(h))
        };
        if !crate::vm::helpers::is_private_key(n) && !n.starts_with('\u{ab}') {
            // An array keeps its elements and named properties outside the
            // shape, so its own descriptor — `length`, an index, a pinned
            // name — is asked for directly.
            let array_own = if is_array { self.dense_array_current(o, n)? } else { None };
            let pinned = array_own.as_ref().is_some_and(|d| d.configurable == Some(false))
                || self
                    .property_attrs
                    .get(&crate::vm::fast_hash::attr_key(o.0, n))
                    .is_some_and(|a| !a.2);
            if pinned {
                return Err(format!(
                    "TypeError: Cannot redefine property: {}",
                    self.message_key_text(&prop_key(&key)?)
                ));
            }
            if slot.is_none() && array_own.is_none() && !extensible {
                return Err(format!(
                    "TypeError: Cannot define property {}, object is not extensible",
                    self.message_key_text(&prop_key(&key)?)
                ));
            }
        }
        // Already present (a re-initialization, e.g. a derived class running
        // the same field twice): overwrite in place, never duplicate the slot.
        if let Some(idx) = slot {
            heap_get_mut(&mut self.heap, o)?.fields[idx] = val;
            return Ok(());
        }
        // A dense index object (or a pristine object receiving its first index)
        // takes the O(1) append. DefineField has [[DefineOwnProperty]]
        // semantics — no accessor dispatch and no brand check — so an append
        // needs no prototype-chain proof.
        if let Some(i)=crate::runtime::property_key::canonical_index(n) {
            if self.try_index_object_write(o, i, n, &val, true)? { return Ok(()); }
        }
        self.shape_transition_add(o, n, val)
    }

    /// `set_prop rd, ro, rk, rv`: own write with shape transition when the key
    /// is new; arrays route integer keys to the backing store and "length" to
    /// a resize. Result: Bool (strict-mode success). Returns Err (TypeError)
    /// on null/undefined receivers.
    pub fn vm_set_prop(&mut self, obj: Value, key: Value, val: Value) -> Result<bool, String> {
        // Guarded own-data store lane.
        //
        // `set_binding_in_env` — every write to a binding an OUTER environment
        // owns, i.e. a global `var` written from a nested function or from a
        // getter — funnels through here, and it used to pay the whole generic
        // route for a write that lands on an existing own data field:
        // `prop_key` clones the key `String`, `vm_set_prop_keyed` re-tests
        // every engine key prefix, and `vm_set_until_proxy` walks the [[Set]]
        // chain before `set_prop_object` writes the slot the caller already
        // named.
        //
        // `vm_fast_ordinary_own_store_slot` is the interpreter's own guarded
        // store admission (the one `ic_own_store_core` uses). Its guards are a
        // strict subset of the generic route's — no Proxy, no array, no own
        // `«get»`/`«set»` marker, no non-writable descriptor row, no buffer /
        // mapped-arguments / array-named sidecar, a proven own data slot, and
        // an ordinary or environment-record shape — so a hit writes exactly
        // the slot `set_prop_object` would have written and reports the same
        // `true`; an own data field shadows any inherited accessor, which is
        // why the prototype chain is not consulted (ES OrdinarySet step 2).
        // A decline keeps the original route byte for byte.
        if let (Value::Object(o), Value::String(n)) = (&obj, &key) {
            if let Some(slot) = self.vm_fast_ordinary_own_store_slot(*o, n) {
                if let Ok(h) = heap_get_mut(&mut self.heap, *o) {
                    if let Some(field) = h.fields.get_mut(slot) {
                        *field = val;
                        return Ok(true);
                    }
                }
            }
        }
        let key = prop_key(&key)?;
        self.vm_set_prop_keyed(obj, &key, val)
    }

    /// `vm_set_prop` for a key that is ALREADY normalized.
    ///
    /// Exactly `vm_set_prop` after its `prop_key` step: the same checks, in the
    /// same order. The generic property walk owns a `PropKey` already, and it
    /// used to hand it back through `key_value` — a fresh `Value::String`
    /// allocation that `prop_key` then cloned a second time — on every write
    /// that reached the walk. Calling this instead removes both allocations and
    /// changes no answer: `prop_key(key_value(k)) == *k` for every `PropKey`
    /// (`Name` maps to `String`/`String`, `Index` to `Int`/`Int`).
    pub(crate) fn vm_set_prop_keyed(&mut self, obj: Value, key: &PropKey, val: Value) -> Result<bool, String> {
        if let (Value::Object(o),PropKey::Name(k))=(&obj,key) {
            if let Some(raw)=k.strip_prefix("«privpf-bulk»") {
                let h=heap_get(&self.heap,*o)?;
                let shape=self.heap.get_shape(h.shape_id).ok_or("missing class marker environment")?;
                if shape.field_names.first().is_none_or(|n|n!="«outer»")
                    || !shape.field_names.iter().any(|n|n=="«class»")
                    || !shape.field_names.iter().any(|n|n=="«privnames»") {
                    return Err("TypeError: bulk class binding requires class environment".into());
                }
                let names:Vec<String>=serde_json::from_str(raw)
                    .map_err(|e|format!("invalid class metadata: {e}"))?;
                if names.len()<512 || names.iter().collect::<std::collections::HashSet<_>>().len()!=names.len() {
                    return Err("invalid duplicate bulk class names".into());
                }
                let (sn,mut fields,mut types,flags,kind)=(shape.name.clone(),shape.field_names.clone(),
                    shape.field_types.clone(),shape.flags,shape.elem_kind);
                let present:std::collections::HashSet<_>=fields.iter().cloned().collect();
                for name in &names {
                    let field=format!("«privpf:{name}»");
                    if present.contains(&field){return Err("duplicate class marker field".into());}
                    fields.push(field);
                    types.push(crate::vm::helpers::dynamic_field_type());
                }
                let shape_id=self.heap.create_shape(sn,fields,types,flags,kind);
                let h=heap_get_mut(&mut self.heap,*o)?;
                h.shape_id=shape_id;
                h.fields.extend(std::iter::repeat(val).take(names.len()));
                return Ok(true);
            }
        }
        // Class private names are scoped to *class evaluation*. A function
        // may evaluate the same class AST multiple times, each requiring
        // independent brands. The lowerer seeds this private metadata once
        // per newly allocated Class; turn its compiler prefix into a fresh
        // globally unique numeric prefix, still recognized as a private key.
        let val = if matches!(&key,PropKey::Name(k) if k=="«privpf»")
            && matches!(&obj,Value::Object(o) if
                crate::vm::helpers::shape_name_of(&self.heap,*o).as_deref()==Some("Class"))
            && matches!(&val,Value::String(s) if s.starts_with("«p") && s.ends_with('»'))
        {
            crate::vm::ops_objects::fresh_class_private_brand()
        } else {val};
        if let Value::Object(o)=&obj{
            // Iterator's constructor and @@toStringTag inherited setters
            // implement SetterThatIgnoresPrototypeProperties. Assigning to
            // the home prototype *itself* always throws, not an own data
            // overwrite. Derived objects still get normal own shadow fields.
            // No temporary String allocation for the overwhelmingly common
            // non-symbol property names: the suffix comparison remains an
            // exact canonical-spelling comparison.
            let tag=crate::runtime::symbol::well_known_symbol("toStringTag");
            if matches!(&key,PropKey::Name(k)
                if k=="constructor" || k.strip_prefix("@@symbol:")
                    .is_some_and(|s|s.parse::<u64>().ok()==tag))
                && *o==self.builtin_proto_for("Iterator"){
                return Err("TypeError: cannot overwrite Iterator prototype accessor".into());
            }
        }
        if let Value::BuiltinMethod{method,..}=&obj{
            let species=crate::runtime::symbol::well_known_symbol("species");
            // Every INTRINSIC CONSTRUCTOR whose `@@species` is a getter the
            // engine answers virtually (the abstract %TypedArray% and each
            // concrete `Int8Array`…`BigUint64Array` constructor inherit it, and
            // a typed constructor publishes no own `@@species` row) is read-only
            // through ordinary assignment: node refuses the write, silently in
            // sloppy code and with a `TypeError` in strict code. Without the
            // typed-array family here the computed-key path (`vm_set_elem` →
            // this function) silently invented a writable own row.
            if (matches!(method.as_str(),"Map"|"Set"|"Array"|"ArrayBuffer"|"SharedArrayBuffer"|"RegExp"|"TypedArray")
                    || crate::vm::helpers::is_typed_array_name(method)) &&
                matches!(&key,PropKey::Name(k) if k.strip_prefix("@@symbol:")
                    .is_some_and(|s|s.parse::<u64>().ok()==species)){
                if self.cur_strict(){return Err("TypeError: read-only intrinsic @@species getter".into());}
                return Ok(false);
            }
        }
        if let Some(o)=self.native_static_storage(&obj,key)?{return self.set_prop_object(o,key,val);}
        if let Value::BuiltinMethod{method,..}=&obj{
            let n=crate::vm::helpers::prop_key_name(key);
            if n=="prototype" && matches!(method.as_str(),
                "Temporal.Duration"|"Temporal.PlainDate"|"Temporal.PlainTime"|
                "Temporal.PlainDateTime"|"Temporal.PlainYearMonth"|
                "Temporal.PlainMonthDay"|"Temporal.Instant"|"Temporal.ZonedDateTime") {
                if self.cur_strict(){return Err("TypeError: read-only Temporal constructor prototype".into());}
                return Ok(false);
            }
            if method=="Date"&&n=="prototype"{
                if self.cur_strict(){return Err("TypeError: read-only Date.prototype".into());}
                return Ok(false);
            }
            if method=="Object" && Self::object_static_key(&n){
                let o=self.object_static_properties()?;
                return self.set_prop_object(o,key,val);
            }
            if crate::vm::helpers::is_typed_array_name(method)&&n=="BYTES_PER_ELEMENT"{
                if self.cur_strict(){return Err("TypeError: read-only intrinsic property".into());}
                return Ok(false);
            }
            // Same eligibility as the descriptor path: `name`/`length` are
            // non-writable virtual rows, so every route to this funnel (the
            // computed-key path `obj[key] = v` reaches it through `vm_set_elem`)
            // must refuse the write instead of storing a shadowing own row.
            if builtin_has_fn_metadata(method) && matches!(n.as_str(),"name"|"length")
                && !self.temporal_builtin_deleted.contains(&(method.clone(),n)){
                if self.cur_strict(){return Err("TypeError: read-only intrinsic property".into());}
                return Ok(false);
            }
            // Ordinary [[Set]] on a native function value: a key its intrinsics
            // do not publish becomes a real own property (node: `Array.zz = 5`
            // then reads 5). The storage is the same expando bag every other
            // own-property operation reads, and a NON-EXTENSIBLE native value
            // refuses the write exactly like an ordinary object.
            if let Some(bag)=self.builtin_expando(&obj,true)?{
                return self.set_prop_object(bag,key,val);
            }
            if self.cur_strict(){return Err("TypeError: Cannot add property, object is not extensible".into());}
            return Ok(false);
        }
        match &obj {
            Value::Object(o) => self.set_prop_object(*o, key, val),
            Value::Null | Value::Undefined => Err(self.nullish_write_error(&obj, key)),
            _ => Ok(true), // sloppy-mode primitive write: silently ignored
        }
    }

    /// ES `OrdinarySet` for a native function value — the ONE `[[Set]]` funnel
    /// behind every assignment whose receiver is a `Value::BuiltinMethod`.
    ///
    /// Such a value carries no heap link: its own properties live in the two
    /// heap records [`Self::native_static_storage`] resolves (the canonical
    /// intrinsic sidecar and the expando bag), and its `[[Prototype]]` is the
    /// intrinsic table's link or a guest override
    /// ([`Self::builtin_proto_override`]). `[[Set]]` therefore has to run the
    /// three steps an ordinary receiver runs, against those records:
    ///
    /// 1. an OWN property decides the write — an accessor dispatches its
    ///    setter (with the native value as `this`), a non-writable data row is
    ///    refused, a writable one is stored;
    /// 2. otherwise the `[[Prototype]]` chain decides it — an inherited setter
    ///    runs, an inherited getter-only accessor or non-writable data property
    ///    refuses (`%Function.prototype%`'s `caller`/`arguments` poison
    ///    included);
    /// 3. otherwise the property is CREATED in the expando bag, or refused when
    ///    the value is non-extensible.
    ///
    /// Before this funnel the generic walker's `_` arm answered
    /// `SetOutcome::Done(true)` for every native function value that was not on
    /// a short allow-list, i.e. it reported SUCCESS while storing nothing:
    /// `Array.zz = 5` left `Array.zz` `undefined`, `"zz" in Array` false and
    /// `Object.keys(Array)` empty (node: `5`, `true`, `["zz"]`), and
    /// `Array.obj = {}` then made `Array.obj.q = 1` abort the process. Step 3 is
    /// the store `builtinmut` built; this function is the dispatch reaching it.
    ///
    /// Fail-closed: a refusal is `Err` (a strict `TypeError`) in strict code and
    /// `Done(false)` (the silent sloppy no-op) in sloppy code — never a
    /// success, and never a dropped write where node stores.
    pub(crate) fn vm_set_prop_builtin(
        &mut self,
        obj: &Value,
        key: &PropKey,
        val: Value,
    ) -> Result<crate::vm::ops_classes::SetOutcome, String> {
        use crate::vm::ops_classes::SetOutcome;
        let recv = obj.clone();
        let name = crate::vm::helpers::prop_key_name(key);
        // 1. Own property: the one record that owns `key`, or `None`.
        if let Some(record) = self.native_static_storage(obj, key)? {
            if let Some(verdict) =
                self.builtin_store_accessor_verdict(&recv, record, &name, &val)?
            {
                return Ok(verdict);
            }
            return Ok(SetOutcome::Done(self.set_prop_object(record, key, val)?));
        }
        // 2. Inherited property. The chain above a native function value is
        //    `%TypedArray%? -> %Function.prototype% -> %Object.prototype% ->
        //    null`, so the hop bound is never reached by a real chain; it only
        //    keeps a guest-made cycle finite.
        let mut hop = self.vm_object_get_prototype_of(recv.clone())?;
        for _ in 0..16 {
            match hop.clone() {
                Value::Null | Value::Undefined => break,
                Value::BuiltinMethod { .. } => {
                    // A native constructor's own `[[Prototype]]` (`Int8Array` →
                    // `%TypedArray%`) publishes ordinary own statics.
                    if let Some(record) = self.native_static_storage(&hop, key)? {
                        if let Some(verdict) =
                            self.builtin_store_accessor_verdict(&recv, record, &name, &val)?
                        {
                            return Ok(verdict);
                        }
                        if self.builtin_store_data_read_only(record, &name) {
                            return self.builtin_store_refusal(&name);
                        }
                        break;
                    }
                    hop = self.vm_object_get_prototype_of(hop)?;
                }
                Value::Object(p) => match self.builtin_store_inherited_hop(&recv, p, &name, &val)? {
                    BuiltinSetHop::Verdict(v) => return Ok(v),
                    BuiltinSetHop::Create => break,
                    BuiltinSetHop::Next => {
                        hop = proto_of(heap_get(&self.heap, p)?)
                            .map(Value::Object)
                            .unwrap_or(Value::Null);
                    }
                },
                _ => break,
            }
        }
        // 3. No physical record owns the key. A property the value publishes
        //    ONLY virtually — a synthesized descriptor such as
        //    `Reflect[@@toStringTag]` or a native `name`/`length` row — still
        //    decides the write exactly as its descriptor says: an accessor
        //    dispatches its setter (or refuses), a non-writable data row
        //    refuses, and a WRITABLE row is shadowed by a real own property in
        //    the bag (every read consults the bag before the virtual answer).
        let desc = self.vm_object_get_own_property_descriptor(
            recv.clone(),
            crate::vm::helpers::prop_key_value(key),
        )?;
        if !matches!(desc, Value::Undefined) {
            let get = self.vm_get_prop(desc.clone(), Value::String("get".into()))?;
            let set = self.vm_get_prop(desc.clone(), Value::String("set".into()))?;
            if !matches!(get, Value::Undefined) || !matches!(set, Value::Undefined) {
                if Self::builtin_store_is_callable(&self.heap, &set) {
                    return Ok(SetOutcome::Setter(set, recv, val));
                }
                return self.builtin_store_refusal(&name);
            }
            if !matches!(
                self.vm_get_prop(desc, Value::String("writable".into()))?,
                Value::Bool(true)
            ) {
                return self.builtin_store_refusal(&name);
            }
        }
        // 4. Create the own property. The expando bag refuses to exist on a
        //    non-extensible value and `vm_set_prop_keyed` turns that into the
        //    sloppy-silent / strict-`TypeError` split node performs.
        Ok(SetOutcome::Done(self.vm_set_prop_keyed(recv, key, val)?))
    }

    /// The `[[Set]]` verdict for an own property of a native function value that
    /// lives in `record` (the canonical sidecar or the expando bag): `Some`
    /// when the property is an ACCESSOR, `None` when it is a plain data row (the
    /// caller stores it, and `set_prop_object` applies the writability rule).
    fn builtin_store_accessor_verdict(
        &mut self,
        recv: &Value,
        record: ObjectRef,
        name: &str,
        val: &Value,
    ) -> Result<Option<crate::vm::ops_classes::SetOutcome>, String> {
        use crate::vm::ops_classes::SetOutcome;
        let (setter, has_getter) = {
            let h = heap_get(&self.heap, record)?;
            let mut setter = None;
            let mut has_getter = false;
            if let Some(shape) = self.heap.get_shape(h.shape_id) {
                let mut slot = None;
                for (i, field) in shape.field_names.iter().enumerate() {
                    if slot.is_none() && slot_matches(field, SETTER_PREFIX, name) {
                        slot = Some(i);
                    }
                    if !has_getter && slot_matches(field, GETTER_PREFIX, name) {
                        has_getter = true;
                    }
                }
                if let Some(i) = slot {
                    setter = h.fields.get(i).cloned();
                }
            }
            (setter, has_getter)
        };
        let Some(f) = setter else {
            // No setter: a getter-only accessor refuses the write exactly like
            // the `_` arm of the generic walk does for an ordinary object.
            if has_getter {
                return self.builtin_store_refusal(name).map(Some);
            }
            return Ok(None);
        };
        if matches!(&f, Value::BuiltinMethod { method, .. } if method == "ThrowTypeError") {
            // %Function.prototype%'s `caller`/`arguments` poison pill: writing
            // through it throws, and `Array.caller = 1` is no exception.
            if self.restricted_property_applies(recv) {
                return Err("TypeError: restricted arguments callee".into());
            }
            return Ok(Some(SetOutcome::Done(false)));
        }
        if Self::builtin_store_is_callable(&self.heap, &f) {
            return Ok(Some(SetOutcome::Setter(f, recv.clone(), val.clone())));
        }
        // A non-callable `«set»` slot cannot be invoked: the write has no
        // effect, which is what a getter-only accessor does too.
        self.builtin_store_refusal(name).map(Some)
    }

    /// True when the own data property `name` of `record` is non-writable.
    fn builtin_store_data_read_only(&self, record: ObjectRef, name: &str) -> bool {
        matches!(
            self.property_attrs
                .get(&crate::vm::fast_hash::attr_key(record.0, name))
                .copied(),
            Some((false, _, _))
        )
    }

    /// The `[[Set]]` verdict for ONE inherited ordinary-object hop `p` (see
    /// [`BuiltinSetHop`]). Mirrors the object walk's own rules — accessor
    /// dispatch first, then getter-only refusal, then the data row — but never
    /// walks past `p` itself.
    fn builtin_store_inherited_hop(
        &mut self,
        recv: &Value,
        p: ObjectRef,
        name: &str,
        val: &Value,
    ) -> Result<BuiltinSetHop, String> {
        use crate::vm::ops_classes::SetOutcome;
        // An engine-managed array-named property on the hop (an accessor, or a
        // non-writable data descriptor) decides the write the same way a shape
        // row does; it is checked FIRST because it lives outside the shape.
        if let Some(d) = self.heap.array_named_property(p, name) {
            if d.accessor() {
                let f = d.set.clone().unwrap_or(Value::Undefined);
                if matches!(f, Value::Undefined) {
                    return self
                        .builtin_store_refusal(name)
                        .map(BuiltinSetHop::Verdict);
                }
                return Ok(BuiltinSetHop::Verdict(SetOutcome::Setter(
                    f,
                    recv.clone(),
                    val.clone(),
                )));
            }
            if d.writable == Some(false) {
                return self
                    .builtin_store_refusal(name)
                    .map(BuiltinSetHop::Verdict);
            }
            return Ok(BuiltinSetHop::Create);
        }
        let (setter, has_getter, has_data) = {
            let h = heap_get(&self.heap, p)?;
            let mut setter = None;
            let mut has_getter = false;
            let mut has_data = false;
            if let Some(shape) = self.heap.get_shape(h.shape_id) {
                let mut slot = None;
                for (i, field) in shape.field_names.iter().enumerate() {
                    if slot.is_none() && slot_matches(field, SETTER_PREFIX, name) {
                        slot = Some(i);
                    }
                    if !has_getter && slot_matches(field, GETTER_PREFIX, name) {
                        has_getter = true;
                    }
                }
                if let Some(i) = slot {
                    setter = h.fields.get(i).cloned();
                }
                // Engine method slots (`«m»x`) are not own data properties of
                // `x`, so `cached_own_field_slot` is the right probe: a method
                // on a prototype must not block the own write.
                if slot.is_none() && !has_getter {
                    has_data = cached_own_field_slot(&self.heap, shape, name)
                        .is_some_and(|i| h.fields.get(i).is_some());
                }
            }
            (setter, has_getter, has_data)
        };
        if let Some(f) = setter {
            if matches!(&f, Value::BuiltinMethod { method, .. } if method == "ThrowTypeError") {
                if self.restricted_property_applies(recv) {
                    return Err("TypeError: restricted arguments callee".into());
                }
                return Ok(BuiltinSetHop::Verdict(SetOutcome::Done(false)));
            }
            if Self::builtin_store_is_callable(&self.heap, &f) {
                return Ok(BuiltinSetHop::Verdict(SetOutcome::Setter(
                    f,
                    recv.clone(),
                    val.clone(),
                )));
            }
        }
        if has_getter {
            return self
                .builtin_store_refusal(name)
                .map(BuiltinSetHop::Verdict);
        }
        if has_data {
            if self.builtin_store_data_read_only(p, name) {
                return self
                    .builtin_store_refusal(name)
                    .map(BuiltinSetHop::Verdict);
            }
            return Ok(BuiltinSetHop::Create);
        }
        Ok(BuiltinSetHop::Next)
    }

    /// A refused `[[Set]]`: the sloppy-mode silent no-op, or the strict-mode
    /// `TypeError` node raises.
    fn builtin_store_refusal(
        &self,
        name: &str,
    ) -> Result<crate::vm::ops_classes::SetOutcome, String> {
        if self.cur_strict() {
            return Err(format!(
                "TypeError: Cannot assign to read only property '{name}' of object"
            ));
        }
        Ok(crate::vm::ops_classes::SetOutcome::Done(false))
    }

    /// ES `IsCallable` for the values that can occupy a `«set»` slot.
    fn builtin_store_is_callable(heap: &Heap, f: &Value) -> bool {
        matches!(f, Value::Closure { .. } | Value::BuiltinMethod { .. })
            || matches!(f, Value::Object(o) if crate::vm::helpers::is_closure(heap, *o))
    }

    pub(crate) fn set_prop_object(&mut self, o: ObjectRef, key: &PropKey, val: Value) -> Result<bool, String> {
        // Resolve the live object header and its shape ONCE, and answer the
        // module-namespace and string-exotic receiver predicates from that
        // same borrow. The former path called `is_module_namespace` and
        // `string_exotic_own` first — each re-resolving the header AND the
        // shape — and then resolved both a third time below: three header
        // resolutions and three shape lookups per ordinary property write.
        // Both predicates are pure reads of the shape name and the first
        // field, so folding them here changes no answer and no ordering
        // (namespace still rejects before the string-exotic check, exactly
        // as before). `prop_key_name` — which allocates for an Index key —
        // still runs only for a real string exotic: the «prim» first-field
        // test short-circuits first, as `string_exotic_own` already did.
        let (shape_id, shape_flags, typed_shape, module_ns, string_own) = {
            let h = heap_get(&self.heap, o)?;
            let sh = self.heap.get_shape(h.shape_id);
            let flags = sh.map(|s| s.flags).unwrap_or(0);
            // Ordinary-object writes must not allocate a cloned shape-name
            // String merely to discover that this is *not* a typed array.
            // Preserve the owned name only on the uncommon typed-array branch,
            // which mutates the heap and cannot retain a borrowed shape string.
            let typed = sh.and_then(|s|
                crate::vm::helpers::is_typed_array_name(&s.name).then(|| s.name.clone()));
            let module_ns = sh.is_some_and(|s| s.name == "ModuleNamespace");
            let string_own = sh
                .filter(|s| s.field_names.first().map(String::as_str) == Some("«prim»"))
                .and_then(|_| h.fields.first())
                .filter(|v| matches!(v, Value::String(_) | Value::Utf16String(_)))
                .and_then(|v| crate::runtime::string::string_exotic_descriptor(
                    v,
                    &crate::vm::helpers::prop_key_name(key),
                ));
            (h.shape_id, flags, typed, module_ns, string_own)
        };
        if module_ns {
            // Module-namespace [[Set]] returns false without GetModuleExportsList.
            // Even a string-keyed Set on `import defer` must not evaluate it.
            if self.cur_strict(){return Err("TypeError: module namespace is read-only".into());}
            return Ok(false);
        }
        if string_own.is_some(){
            if self.cur_strict(){return Err("TypeError: read-only string exotic property".into());}
            return Ok(false);
        }
        if let Some(sn)=typed_shape{
            let name=crate::vm::helpers::prop_key_name(key);
            if let Some(n)=crate::runtime::property_key::canonical_numeric_index(&name){
                let i=crate::runtime::property_key::valid_integer_index(n,self.ta_length(o)).unwrap_or(usize::MAX);
                self.ta_set_elem(&sn,o,i,val)?;
                return Ok(true);
            }
            let old=self.heap.array_named_property(o,&name);
            if old.is_some_and(|d|d.accessor()){return Err("TypeError: typed array setter requires callback dispatch".into());}
            if old.is_some_and(|d|d.writable==Some(false))||
                (old.is_none()&&matches!(name.as_str(),"length"|"byteLength"|"byteOffset"|"buffer"|"BYTES_PER_ELEMENT")){
                if self.cur_strict(){return Err("TypeError: read-only typed array property".into());}
                return Ok(false);
            }
            let d=if old.is_some(){crate::runtime::object::PropertyDesc{value:Some(val),..Default::default()}}
                else{crate::runtime::object::PropertyDesc{value:Some(val),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()}};
            let ok=self.apply_array_named_descriptor(o,&name,&d)?;
            if !ok&&self.cur_strict(){return Err("TypeError: typed array write rejected".into());}
            return Ok(ok);
        }
        let flags = shape_flags;
        if flags & crate::vm::helpers::FLAG_ARRAY != 0 {
            // A string key that is a canonical array index writes the backing
            // store: `a["1"] = v` === `a[1] = v` (ES §10.4.2.1).
            let idx = match key {
                PropKey::Index(i) if (0..4_294_967_295).contains(i) => Some(*i),
                PropKey::Name(n) => crate::vm::helpers::canonical_array_index(n),
                _ => None,
            };
            if let Some(i) = idx {
                return crate::vm::ops_arrays::vm_set_elem_index(self, o, i, val);
            }
            if let PropKey::Name(n) = &key {
                if n == "length" {
                    return self.set_array_length(o, &val);
                }
            }
            let name=crate::vm::helpers::prop_key_name(key);
            if !name.starts_with('«') && !crate::vm::helpers::is_private_key(&name) &&
                self.heap.get_shape(heap_get(&self.heap,o)?.shape_id).is_some_and(|s|s.name=="Array" && s.field_names.is_empty()) {
                let old=self.heap.array_named_property(o,&name);
                if old.is_some_and(|d|d.accessor()){
                    return Err("TypeError: named array setter requires callback dispatch".into());
                }
                let d=if old.is_some(){
                    crate::runtime::object::PropertyDesc{value:Some(val),..Default::default()}
                }else{
                    crate::runtime::object::PropertyDesc{value:Some(val),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()}
                };
                if old.is_some_and(|d|d.writable==Some(false)) || !self.apply_array_named_descriptor(o,&name,&d)?{
                    if self.cur_strict(){return Err("TypeError: array property write rejected".into());}
                    return Ok(false);
                }
                return Ok(true);
            }
        }
        // A canonical-index key on a plain object takes the O(1) dense-index
        // path when the object holds nothing but indices. Everything else — a
        // jump past the end, a recorded attribute, an inherited setter, a
        // non-extensible receiver — declines here and lands on the generic
        // path below, which produces the same shape, slot and value.
        if self.try_index_object_set(o, key, &val)? { return Ok(true); }
        // An array-index key on an ordinary object IS the canonical string
        // key: `o[1] = v` writes the own property "1" (ES §10.4.2.1), and a
        // negative index is the string "-1". Arrays consumed `Index` above,
        // against their backing store.
        // Normalize the key ONCE, borrowed: an Index key materializes its
        // canonical string ("-1" for a negative index); a Name key is used
        // in place. The former code cloned the key String here and then
        // cloned it a second time in the engine-define match below — two
        // heap allocations per ordinary property write.
        let owned_key: Option<String> = match &key {
            PropKey::Index(i) => Some(i.to_string()),
            PropKey::Name(_) => None,
        };
        let key_name: &str = match &key {
            PropKey::Name(n) => n.as_str(),
            PropKey::Index(_) => owned_key.as_deref().unwrap_or(""),
        };
        // Private names are own-only (spec PrivateSet): write in place when the
        // receiver carries the key, otherwise fail the brand check with a
        // TypeError. A shape transition here would silently install the field
        // on a foreign object, which is a wrong answer, not a fallback.
        if crate::vm::helpers::is_private_key(key_name) {
            // Borrowed, not cloned: only the slot index is needed.
            let slot = self
                .heap
                .get_shape(shape_id)
                .and_then(|s| cached_own_field_slot(&self.heap,s,key_name));
            if let Some(idx) = slot {
                heap_get_mut(&mut self.heap, o)?.fields[idx] = val;
                return Ok(true);
            }
            return Err(format!(
                "TypeError: Cannot write private member {} to an object whose class did not declare it",
                self.message_key_text(key)
            ));
        }
        // The lowerer marks engine-defined properties with key prefixes:
        //   `«m»`    — non-enumerable, writable (ES methods, static fields,
        //              `proto.constructor`)
        //   `«nw»`   — non-enumerable, NON-writable (a class object's own
        //              `length`/`name`, which ES creates non-writable —
        //              `C.name = "x"` is a silent no-op in sloppy code and a
        //              TypeError in strict code; both stay configurable)
        //   `«sf»`   — a public static FIELD: enumerable, writable,
        //              configurable, and an engine define so it can
        //              REDEFINE a class built-in in place (`class C {
        //              static name = 1 }` replaces the non-writable
        //              built-in `name` — node: `C.name` → 1,
        //              `Object.keys(C)` → ["name"])
        //   `«nc»`   — non-enumerable, NON-writable AND NON-configurable (a
        //              class object's own `prototype`: ES creates it
        //              {writable: false, enumerable: false, configurable:
        //              false}, so `delete C.prototype` is false and
        //              `Object.defineProperty(C, 'prototype', …)` throws)
        //   `«cget»`/`«cset»` — class accessors (non-enumerable), stored in the
        //              `«get»`/`«set»` slots the accessor walk reads
        // All of them are engine defines, so they bypass the user-level
        // writability check: a static member may redefine a class object's
        // built-in `name`/`length`/`prototype` in place (ES
        // OrdinaryDefineOwnProperty on an existing configurable property),
        // which is what makes `class C { static name() {} }` shadow the
        // built-in. User assignments arrive unprefixed and are still checked.
        let mut engine_define = false;
        // For an engine define: the attrs to record and the PLAIN name they
        // belong to (an accessor stores under `«get»`/`«set»` but its
        // descriptor belongs to the plain name).
        let mut define_attrs: (bool, bool, bool) = (false, false, false);
        let mut attr_name: Option<String> = None;
        // Engine-defined keys rewrite the storage slot («sf»x stores as x,
        // «cget»x stores as «get»x); a plain key stores under its own name.
        // The plain case borrows `key_name` — no allocation at all.
        let derived: Option<String> = if let Some(plain) = key_name.strip_prefix("«sf»") {
            let plain = plain.to_string();
            define_attrs = (true, true, true);
            attr_name = Some(plain.clone());
            engine_define = true;
            Some(plain)
        } else if let Some(plain) = key_name.strip_prefix("«nc»") {
            let plain = plain.to_string();
            define_attrs = (false, false, false);
            attr_name = Some(plain.clone());
            engine_define = true;
            Some(plain)
        } else if let Some(plain) = key_name.strip_prefix("«nw»") {
            let plain = plain.to_string();
            define_attrs = (false, false, true);
            attr_name = Some(plain.clone());
            engine_define = true;
            Some(plain)
        } else if key_name.starts_with("«m»") {
            // "«m»" is 3 Unicode chars but 6 bytes in UTF-8; use char-based slicing.
            let plain: String = key_name.chars().skip(3).collect();
            define_attrs = (true, false, true);
            attr_name = Some(plain.clone());
            engine_define = true;
            Some(plain)
        } else if let Some(rest) = key_name.strip_prefix("«cget»") {
            // `«cget»`/`«cset»` are 3-char prefixes but 7 bytes in UTF-8:
            // match on the whole prefix and rebuild the storage slot.
            define_attrs = (true, false, true);
            attr_name = Some(rest.to_string());
            engine_define = true;
            Some(format!("«get»{rest}"))
        } else if let Some(rest) = key_name.strip_prefix("«cset»") {
            define_attrs = (true, false, true);
            attr_name = Some(rest.to_string());
            engine_define = true;
            Some(format!("«set»{rest}"))
        } else {
            None
        };
        let storage: &str = derived.as_deref().unwrap_or(key_name);
        // ES §10.1.9 ValidateAndApplyPropertyDescriptor: an engine define that
        // REDEFINES an existing own NON-configurable property with an
        // incompatible descriptor is a TypeError. This is what makes
        // `class C { static ['prototype']() {} }` throw — the class object's
        // own `prototype` is {writable:false, enumerable:false,
        // configurable:false} and a method define wants {writable:true, …,
        // configurable:true} (node: "Classes may not have a static property
        // named 'prototype'"). The class built-ins `name`/`length` are
        // configurable, so `static name() {}` / `static name = 1` still
        // shadow them, and an identical re-define (the lowerer's own
        // idempotent `«nc»prototype`) is accepted.
        if engine_define && !crate::runtime::object::is_extensible(heap_get(&self.heap,o)?) {
            let exists=self.heap.get_shape(heap_get(&self.heap,o)?.shape_id)
                .is_some_and(|s|s.field_names.iter().any(|f| f==storage));
            if !exists {return Err("TypeError: cannot add property to non-extensible object".into());}
        }
        if engine_define {
            if let Some(n) = &attr_name {
                if let Some(&(w, e, c)) = self.property_attrs.get(&crate::vm::fast_hash::attr_key(o.0, &n)) {
                    if !c {
                        let (nw, ne, nc) = define_attrs;
                        if nc || nw != w || ne != e {
                            return Err(format!(
                                "TypeError: Cannot redefine property: {n}"
                            ));
                        }
                    }
                }
                self.property_attrs
                    .insert((o.0, n.clone()), define_attrs);
            }
        }
        // ES §10.1.9 / §9.1.9.2: a write to an existing own non-writable data
        // property is a TypeError in strict code and a silent no-op in sloppy
        // code. The lowerer's `«m»` marker and the function `name`/`length`
        // properties are recorded non-writable, so this is what makes
        // `f.name = "x"` throw inside a strict function / class body.
        if !engine_define
            && matches!(
                self.property_attrs.get(&crate::vm::fast_hash::attr_key(o.0, storage)).copied(),
                Some((false, _, _))
            )
        {
            if self.cur_strict() {
                return Err(format!(
                    "TypeError: Cannot assign to read only property '{}' of object",
                    self.message_key_text(key)
                ));
            }
            return Ok(false);
        }
        // Own named property: write in place or transition the shape.
        //
        // The shape is only READ here — to find the slot index for `n` — so
        // it is borrowed, never cloned. `Shape::clone` allocates the `name`
        // String plus the `field_names`/`field_types` Vecs, and this runs on
        // EVERY property write (a top-level loop writing a global pays it
        // per iteration). Resolve the index while the borrow is alive, then
        // take the mutable borrow for the store. The shape id was resolved
        // once at entry above.
        {
            let slot = self
                .heap
                .get_shape(shape_id)
                .and_then(|s| cached_own_field_slot(&self.heap,s,storage));
            if let Some(idx) = slot {
                if self.heap.arguments_map(o).is_some() { self.heap.set_mapped_argument_value(o, storage, &val); }
                heap_get_mut(&mut self.heap, o)?.fields[idx] = val;
                return Ok(true);
            }
        }
        if !crate::runtime::object::is_extensible(heap_get(&self.heap,o)?) {
            if self.cur_strict() || engine_define {
                return Err("TypeError: cannot add property to non-extensible object".into());
            }
            return Ok(false);
        }
        self.shape_transition_add(o, storage, val)?;
        Ok(true)
    }

    /// The dense-index-object shape for `k` own index properties. Interned,
    /// so repeated calls with the same `k` return the same id — two objects
    /// that grew the same index sequence share one shape, exactly as the
    /// incremental path shared them.
    fn index_object_shape(&mut self, k: usize) -> u32 {
        self.heap.create_shape(
            format!("{INDEX_SHAPE_PREFIX}{k}»"),
            vec![],
            vec![],
            0,
            crate::vm::helpers::object_elem_kind(),
        )
    }

    /// The canonical array index a property key names, if any. A `Name` key
    /// must be the canonical decimal spelling: `o["007"]` is the string key
    /// "007", never index 7 (ES §10.4.2.1).
    #[inline]
    fn canonical_index_key(key: &PropKey) -> Option<usize> {
        match key {
            PropKey::Index(i) => {
                if *i >= 0 && *i < 4_294_967_295 { Some(*i as usize) } else { None }
            }
            PropKey::Name(n) => crate::runtime::property_key::canonical_index(n),
        }
    }

    /// Materialise a dense index object's implied key list into a real shape:
    /// `field_names` becomes ["0", …, "k-1"] (plus `extra` when a key is being
    /// added), named `shape+<last key>` — byte-for-byte the shape the
    /// incremental transition path would have built. O(k), once.
    fn materialize_index_object(&mut self, o: ObjectRef, extra: Option<&str>) -> Result<u32, String> {
        let k = heap_get(&self.heap, o)?.fields.len();
        if k == 0 && extra.is_none() {
            // Nothing is implied: an empty dense index object IS a pristine
            // `Object`.
            let id = self.object_shape();
            heap_get_mut(&mut self.heap, o)?.shape_id = id;
            return Ok(id);
        }
        let mut names: Vec<String> = Vec::with_capacity(k + extra.is_some() as usize);
        for i in 0..k {
            names.push(i.to_string());
        }
        let last = match extra {
            Some(key) => {
                names.push(key.to_string());
                key.to_string()
            }
            None => (k - 1).to_string(),
        };
        let types = vec![crate::vm::helpers::dynamic_field_type(); names.len()];
        let new_id = self.heap.create_shape(
            format!("shape+{last}"),
            names,
            types,
            0,
            crate::vm::helpers::object_elem_kind(),
        );
        heap_get_mut(&mut self.heap, o)?.shape_id = new_id;
        self.heap.settle_shape(new_id);
        Ok(new_id)
    }

    /// May a NEW own index property be created on `o` without consulting the
    /// prototype chain? Mirrors the dense-array append proof: an inherited
    /// accessor, or any own numeric property on a prototype link, sends the
    /// write back to the generic [[Set]] path. Every link is re-checked on
    /// every write — guest code may mutate a prototype between writes.
    fn index_append_chain_ok(&self, o: ObjectRef) -> Result<bool, String> {
        let mut p = proto_of(heap_get(&self.heap, o)?);
        let mut hops = 0usize;
        while let Some(parent) = p {
            hops += 1;
            if hops > 256 {
                return Ok(false);
            }
            let h = heap_get(&self.heap, parent)?;
            let Some(sh) = self.heap.get_shape(h.shape_id) else { return Ok(false) };
            if h.flags & crate::runtime::object::PROXY_INSTANCE != 0
                || !matches!(sh.name.as_str(), "ObjectPrototype" | "Object")
                || crate::runtime::object::has_indexed_descriptors(h)
                || sh.field_names.iter().any(|name| {
                    let name = name
                        .strip_prefix("«get»")
                        .or_else(||name.strip_prefix("«set»"))
                        .unwrap_or(name);
                    name.as_bytes().first().is_some_and(|b| b.is_ascii_digit())
                        && crate::runtime::property_key::canonical_index(name).is_some()
                })
                || self.heap.array_named(parent).is_some_and(|entries| {
                    entries.iter().any(|(name, _)| {
                        name.as_bytes().first().is_some_and(|b| b.is_ascii_digit())
                            && crate::runtime::property_key::canonical_index(name).is_some()
                    })
                })
            {
                return Ok(false);
            }
            p = proto_of(h);
        }
        Ok(true)
    }

    /// O(1) canonical-index write on a plain object: append the next index, or
    /// overwrite an existing one. Returns Ok(false) when the caller must take
    /// the generic path — declining is always sound, and the generic path
    /// produces exactly the same shape, slot and value.
    ///
    /// `define` selects [[DefineOwnProperty]] semantics (no prototype
    /// consultation, no brand check); otherwise this is a plain [[Set]].
    fn try_index_object_write(
        &mut self,
        o: ObjectRef,
        i: usize,
        key_name: &str,
        val: &Value,
        define: bool,
    ) -> Result<bool, String> {
        let (shape_id, nfields, obj_flags) = {
            let h = heap_get(&self.heap, o)?;
            (h.shape_id, h.fields.len(), h.flags)
        };
        // A pristine `Object` takes its first index here; an existing dense
        // index object appends or overwrites. Every other shape — arrays,
        // typed arrays, closures, class objects, branded natives,
        // environments, Proxies — keeps the generic path.
        let (entering, count) = {
            let Some(shape) = self.heap.get_shape(shape_id) else { return Ok(false) };
            let entering =
                shape.name == "Object" && shape.field_names.is_empty() && nfields == 0;
            (entering, index_shape_count(shape))
        };
        if !entering && count.is_none() {
            return Ok(false);
        }
        {
            let Some(shape) = self.heap.get_shape(shape_id) else { return Ok(false) };
            if shape.flags != 0 || shape.elem_kind != crate::vm::helpers::object_elem_kind() {
                return Ok(false);
            }
        }
        if obj_flags
            & (crate::runtime::object::PROXY_INSTANCE
                | crate::runtime::object::ARRAY_LENGTH_OVERRIDE
                | crate::runtime::object::ARRAY_NAMED_PROPERTIES)
            != 0
            || crate::runtime::object::has_indexed_descriptors(heap_get(&self.heap, o)?)
        {
            return Ok(false);
        }
        // A recorded attribute (non-writable, non-enumerable, an accessor)
        // makes this a descriptor write, not a plain store.
        if self
            .property_attrs
            .get(&crate::vm::fast_hash::attr_key(o.0, key_name))
            .is_some()
        {
            return Ok(false);
        }
        if let Some(k) = count {
            if i < k {
                // Own data property: shadows any inherited accessor.
                heap_get_mut(&mut self.heap, o)?.fields[i] = val.clone();
                return Ok(true);
            }
            if i != k {
                // A jump past the end keeps the generic path, which stores a
                // far index as an ordinary named field.
                return Ok(false);
            }
        } else if i != 0 {
            return Ok(false);
        }
        if !crate::runtime::object::is_extensible(heap_get(&self.heap, o)?) {
            return Ok(false);
        }
        // A NEW own index property must not be intercepted by an inherited
        // setter or an own numeric property on the prototype chain.
        if !define && !self.index_append_chain_ok(o)? {
            return Ok(false);
        }
        let next = match count {
            Some(k) => self.index_object_shape(k + 1),
            None => self.index_object_shape(1),
        };
        let h = heap_get_mut(&mut self.heap, o)?;
        h.shape_id = next;
        h.fields.push(val.clone());
        Ok(true)
    }

    /// [[Set]] fast path for a canonical-index key on a plain object.
    #[inline]
    fn try_index_object_set(
        &mut self,
        o: ObjectRef,
        key: &PropKey,
        val: &Value,
    ) -> Result<bool, String> {
        let Some(i) = Self::canonical_index_key(key) else { return Ok(false) };
        let owned;
        let key_name: &str = match key {
            PropKey::Name(n) => n.as_str(),
            PropKey::Index(_) => {
                owned = i.to_string();
                &owned
            }
        };
        self.try_index_object_write(o, i, key_name, val, false)
    }

    /// The CleanAdd lane: perform `o[n] = val` as a plain own-property ADD
    /// when that is provably the exact semantics of the generic route.
    ///
    /// Returns `Ok(None)` when the add was performed (the caller answers
    /// `Done(true)`), or `Ok(Some(val))` — handing the value straight back, no
    /// clone — when any guard fails and the unchanged generic walk must run.
    /// It never answers `Done(false)` and never raises: a clean add always
    /// succeeds, and every case that could fail or run guest code is declined.
    ///
    /// The guards are exactly the ones `vm_set_prop_walk` + `set_prop_object`
    /// apply to a plain add, and no others: the receiver is an ordinary,
    /// extensible, non-Proxy, non-array object with a plain `Object`/`shape+…`
    /// shape; the key is a plain guest name (never private, symbol, engine or
    /// a canonical index); the receiver has no own slot, no accessor marker
    /// and no descriptor row for the key; and the prototype chain has no
    /// `«set»`/`«get»` slot and no non-writable row for the key. Everything
    /// else — freezing, sealed objects, inherited setters, `Proxy` receivers,
    /// class fields, indexed appends — stays on the generic path.
    pub(crate) fn vm_fast_ordinary_clean_add(
        &mut self,
        o: ObjectRef,
        n: &str,
        val: Value,
    ) -> Result<Option<Value>, String> {
        if !clean_add_enabled() {
            return Ok(Some(val));
        }
        // Storage names for lone-surrogate keys contain the escape marker;
        // declining here keeps raw guest spellings out of the shape store.
        if crate::vm::helpers::has_prop_key_escape(n) {
            return Ok(Some(val));
        }
        let kb = n.as_bytes();
        // Engine-private names all begin with `«` (UTF-8 0xC2), and a key
        // outside the inline buffer is never cached: both keep the generic
        // route (which answers them byte-identically).
        if kb.is_empty()
            || kb.len() > CLEAN_ADD_KEY_INLINE
            || kb[0] == 0xc2
            || kb[0] == b'@'
            || n == "constructor"
            || crate::vm::helpers::is_private_key(n)
        {
            return Ok(Some(val));
        }
        // A canonical array index is not a named field: `o[0] = v` on an
        // ordinary object stays on the dense-index / generic path.
        if (kb[0].is_ascii_digit() || kb[0] == b'-')
            && crate::runtime::property_key::canonical_index(n).is_some()
        {
            return Ok(Some(val));
        }
        let owner = self.heap.owner_id();
        let (shape_id, proto_ref, field_count) = {
            let h = heap_get(&self.heap, o)?;
            if h.flags & (crate::runtime::object::PROXY_INSTANCE | crate::vm::helpers::FLAG_ARRAY) != 0
            {
                return Ok(Some(val));
            }
            if !crate::runtime::object::is_extensible(h) {
                return Ok(Some(val));
            }
            (
                h.shape_id,
                proto_of(h).map(|p| p.0 as u32).unwrap_or(CLEAN_ADD_NO_PROTO),
                h.fields.len(),
            )
        };
        let bucket = clean_add_bucket(owner, shape_id, proto_ref, kb);
        // A descriptor row for this exact (object, key) means the add is not a
        // plain one — a non-writable row, an engine define, a deleted-then-
        // re-added non-configurable slot — so it keeps the generic walk. The
        // row index answers "this object owns no descriptor row at all" (the
        // overwhelmingly common case for a fresh object) without a bucket walk.
        if !self.property_attrs.is_empty()
            && self
                .property_attrs
                .get(&crate::vm::fast_hash::attr_key(o.0, n))
                .is_some()
        {
            return Ok(Some(val));
        }
        // Hot hit: the recorded entry was built from this exact immutable
        // parent shape id, so the parent shape's own admission rules (ordinary
        // name/flags, no internal first field) cannot change while it is live;
        // validating the child is O(1) because child shapes are immutable and
        // the prefix relationship was proven when the entry was recorded.
        if let Some(e) = {
            let cached = CLEAN_ADD.with(|c| c[bucket].get());
            if cached.matches(owner, shape_id, proto_ref, kb)
                && cached.attrs_epoch == self.property_attrs.epoch()
                && clean_add_chain_holds(&self.heap, &cached)
                && self.heap.get_shape(shape_id).is_some_and(|p| {
                    p.field_names.len() == field_count
                        && !p.name.starts_with('«')
                        && clean_add_child_matches_fast(&self.heap, p, cached.child_id, n)
                })
            {
                Some(cached)
            } else {
                None
            }
        } {
            // Byte-identical to the transition PIC's hit: same child shape,
            // same appended slot, no descriptor row, no guest code.
            let h = heap_get_mut(&mut self.heap, o)?;
            h.shape_id = e.child_id;
            h.fields.push(val);
            clean_add_note(true);
            return Ok(None);
        }
        // Cold half: prove the add once for this (shape, [[Prototype]], key)
        // and record it.
        {
            let Some(parent) = self.heap.get_shape(shape_id) else {
                return Ok(Some(val));
            };
            if parent.flags != 0
                || !(parent.name == "Object" || parent.name.starts_with("shape+"))
                || parent.field_names.first().is_some_and(|f| f.starts_with('«'))
                || parent.field_names.len() > CLEAN_ADD_MAX_PARENT_FIELDS
                // The field vector must line up with the shape exactly, or the
                // appended slot would not be the slot the child shape names.
                || parent.field_names.len() != field_count
            {
                return Ok(Some(val));
            }
            if cached_own_field_slot(&self.heap, parent, n).is_some() {
                return Ok(Some(val));
            }
            let specials = crate::vm::ops_classes::cached_special_slots(&self.heap, parent, n);
            if specials.blocks_clean_add() {
                return Ok(Some(val));
            }
        }
        let attrs_epoch = self.property_attrs.epoch();
        let start = proto_of(heap_get(&self.heap, o)?);
        let Some((hops, terminal_data, hop_ref, hop_shape)) =
            clean_add_chain_derive(&self.heap, &self.property_attrs, start, n)
        else {
            return Ok(Some(val));
        };
        // Transition: the shared transition PIC first (the same relationship
        // `shape_transition_add` itself takes on a hit), the generic builder on
        // a miss — which is exactly what the generic route would have called.
        let cached_child = cached_shape_transition(&self.heap, shape_id, n, TRANS_TAG_SET).filter(|c| {
            self.heap
                .get_shape(shape_id)
                .is_some_and(|p| clean_add_child_matches(&self.heap, p, *c, n))
        });
        let child_id = match cached_child {
            Some(child) => {
                let h = heap_get_mut(&mut self.heap, o)?;
                h.shape_id = child;
                h.fields.push(val);
                child
            }
            None => {
                self.shape_transition_add(o, n, val)?;
                heap_get(&self.heap, o)?.shape_id
            }
        };
        if child_id != 0
            && child_id != shape_id
            && hops as usize <= CLEAN_ADD_MAX_HOPS
            && self
                .heap
                .get_shape(shape_id)
                .is_some_and(|p| clean_add_child_matches(&self.heap, p, child_id, n))
        {
            let mut e = CleanAddEntry::EMPTY;
            e.heap_id = owner;
            e.parent_id = shape_id;
            e.proto_ref = proto_ref;
            e.child_id = child_id;
            e.attrs_epoch = attrs_epoch;
            e.key_len = kb.len() as u8;
            e.key[..kb.len()].copy_from_slice(kb);
            e.hops = hops;
            e.terminal_data = terminal_data;
            e.hop_ref = hop_ref;
            e.hop_shape = hop_shape;
            CLEAN_ADD.with(|c| c[bucket].set(e));
        }
        clean_add_note(false);
        Ok(None)
    }
}

// ---------------------------------------------------------------------------
// Delete transition cache: O(1) ordinary data-field delete
// ---------------------------------------------------------------------------
//
// Deleting an own data property from an ordinary object deterministically
// maps `(parent shape, key)` to `(child shape, slot)`: the child is the
// parent's field list with that one slot removed, named `shape-<key>`. The
// shapes are interned and immutable, so a small TLS cache keyed on the exact
// `(heap owner, parent shape id, key)` triple answers the whole transition
// without cloning the descriptor, re-hashing its field list, or interning a
// new shape. Every hit is re-validated against the live shapes (parent field
// at the slot is still `key`, child is live and one field shorter), so a
// retired/reclaimed descriptor can never be handed back.
const DEL_KEY_INLINE: usize = 23;
const DEL_TRANS_BUCKETS: usize = 1024;
const DEL_TRANS_ENTRIES: usize = DEL_TRANS_BUCKETS * 2;

#[derive(Clone, Copy)]
struct DelTransEntry {
    heap_id: u64,
    parent_id: u32,
    child_id: u32,
    slot: u32,
    key_len: u8,
    key: [u8; DEL_KEY_INLINE],
}

impl DelTransEntry {
    const EMPTY: DelTransEntry = DelTransEntry {
        heap_id: 0,
        parent_id: 0,
        child_id: 0,
        slot: 0,
        key_len: 0,
        key: [0; DEL_KEY_INLINE],
    };
    #[inline]
    fn matches(&self, owner: u64, parent: u32, key: &[u8]) -> bool {
        self.child_id != 0
            && self.heap_id == owner
            && self.parent_id == parent
            && self.key_len as usize == key.len()
            && inline_bytes_eq(&self.key[..key.len()], key)
    }
}

thread_local! {
    static DEL_TRANS: [std::cell::Cell<DelTransEntry>; DEL_TRANS_ENTRIES] =
        const { [const { std::cell::Cell::new(DelTransEntry::EMPTY) }; DEL_TRANS_ENTRIES] };
}

#[inline]
fn del_trans_bucket(owner: u64, parent: u32, key: &[u8]) -> usize {
    ((owner as usize).wrapping_mul(0x517cc1b7)
        ^ (parent as usize).wrapping_mul(0x9e3779b1)
        ^ (key.first().copied().unwrap_or(0) as usize).wrapping_mul(0x45d9f3b)
        ^ (key.last().copied().unwrap_or(0) as usize).wrapping_mul(0x119de1f3)
        ^ key.len().wrapping_mul(0x27d4eb2f))
        & (DEL_TRANS_BUCKETS - 1)
}

/// The cached child shape and removed slot for deleting `n` from a shape
/// produced by an ordinary data-field delete, or `None` to take the generic
/// path. Re-validates against the live immutable shapes on every hit.
#[inline]
fn cached_shape_delete(
    heap: &crate::reference::interpreter::Heap,
    parent_id: u32,
    n: &str,
) -> Option<(u32, usize)> {
    let kb = n.as_bytes();
    if kb.is_empty() || kb.len() > DEL_KEY_INLINE || kb[0] == 0xc2 {
        return None;
    }
    let owner = heap.owner_id();
    let bucket = del_trans_bucket(owner, parent_id, kb) * 2;
    DEL_TRANS.with(|entries| {
        for w in 0..2 {
            let way = entries[bucket + w].get();
            if !way.matches(owner, parent_id, kb) {
                continue;
            }
            let Some(p) = heap.get_shape(parent_id) else { continue };
            let slot = way.slot as usize;
            if p.field_names.get(slot).map(|f| f.as_str()) != Some(n) {
                continue;
            }
            let Some(c) = heap.get_shape(way.child_id) else { continue };
            if c.flags == p.flags
                && c.elem_kind == p.elem_kind
                && c.name.starts_with("shape-")
                && c.field_names.len() + 1 == p.field_names.len()
                && !builtin_method_serves(&p.name, n)
            {
                return Some((way.child_id, slot));
            }
        }
        None
    })
}

#[inline]
fn remember_shape_delete(
    heap: &crate::reference::interpreter::Heap,
    parent_id: u32,
    n: &str,
    child_id: u32,
    slot: usize,
) {
    let kb = n.as_bytes();
    if kb.is_empty() || kb.len() > DEL_KEY_INLINE || kb[0] == 0xc2 {
        return;
    }
    let owner = heap.owner_id();
    let bucket = del_trans_bucket(owner, parent_id, kb) * 2;
    let mut e = DelTransEntry::EMPTY;
    e.heap_id = owner;
    e.parent_id = parent_id;
    e.child_id = child_id;
    e.slot = slot as u32;
    e.key_len = kb.len() as u8;
    e.key[..kb.len()].copy_from_slice(kb);
    DEL_TRANS.with(|entries| {
        let w0 = entries[bucket].get();
        if w0.child_id == 0 || w0.matches(owner, parent_id, kb) {
            entries[bucket].set(e);
        } else {
            entries[bucket + 1].set(e);
        }
    });
}

// ---------------------------------------------------------------------------
// `delete` by `«del»` tombstone: O(1) removal of one field of a wide object
// ---------------------------------------------------------------------------
//
// Removing a field from a descriptor rebuilds its whole field list one slot
// shorter — `Vec<String>`, `Vec<Type>` and `Vec<u32>` in the descriptor plus
// the object's `Vec<Value>` — so deleting N keys from ONE object is O(N^2).
// The `delete_prop` probe (20 000 adds, then 20 000 deletes) took 36 s against
// node's 0.07 s. The reference tier already answers this very operator by
// RENAMING the slot to `«del»<name>` instead of removing it (see
// `reference::interpreter::delete_own_prop`), and every own-key enumeration
// (`own_string_names`, hence Object.keys / for-in / JSON / spread /
// getOwnPropertyNames), own-slot lookup, `in` and `[[GetOwnProperty]]` path
// skips a `«`-prefixed name, so a renamed slot is invisible to the guest.
// Renaming keeps the delete O(1): the slot holds its position, so no vector
// shifts and the object's `fields` stays aligned with the descriptor.
//
// Fail-closed: only a plain ordinary descriptor of at least
// `TOMBSTONE_DELETE_MIN_FIELDS` fields is eligible. Narrower receivers (where
// the exact removal is already cheap and leaves no hidden slot), any
// `«get»`/`«set»`/`«m»` slot for the key, any builtin-served name, and every
// exotic brand (index-shaped, typed array, Date/Map/RegExp/Intl/...) take the
// exact path unchanged.
const TOMBSTONE_DELETE_MIN_FIELDS: usize = 32;
/// Storage name a deleted field keeps from its old position.
const TOMBSTONE_PREFIX: &str = "«del»";
/// Name of the descriptor built only to absorb an own-slot index this path
/// does not want to carry. Un-interned, empty, attached to no object.
const TOMBSTONE_ABSORB_NAME: &str = "«tombstone-absorb»";

/// Ways in [`TOMBSTONE_CARRY`].
const TOMBSTONE_CARRY_WAYS: usize = 16;

thread_local! {
    /// Per-chain bookkeeping for the descriptor that owns the own-slot index:
    /// how many redundant index entries the chain has appended, and how many
    /// `«del»` tombstones its field list carries.
    ///
    /// A tombstone delete hands the descriptor's own-slot index over to the
    /// child (`Heap::take_shape_fields` → `Heap::create_shape_uninterned`, the
    /// same O(1) vector MOVE the property-add path uses), and every hand-off
    /// appends one entry for the predecessor's last field. Positions never move
    /// on this path, so the index keeps answering in O(1) — but a chain that
    /// never stopped inheriting would eventually fill the table and make the
    /// next insert spin. The table is sized to at least twice the field count
    /// and the field count does not change here, so a chain is safe while it
    /// has appended fewer than `fields` entries; past that (and for a chain
    /// this LANE did not start, i.e. an index inherited across a property add)
    /// the index is dropped and rebuilt lazily once — O(fields) amortised over
    /// `fields` deletes, and a miss only ever costs time.
    static TOMBSTONE_CARRY: [std::cell::Cell<(u64, u32, u32, u32)>; TOMBSTONE_CARRY_WAYS] =
        const { [const { std::cell::Cell::new((0, 0, 0, 0)) }; TOMBSTONE_CARRY_WAYS] };
}

/// How many entries one own-slot index may take from one tombstone chain
/// before it is dropped and rebuilt once by the next lookup.
///
/// Every hand-off appends one entry for the predecessor's last field, and a
/// loop that deletes an object's keys in insertion order never changes that
/// field: every appended entry lands on the SAME home slot, so the linear-probe
/// run grows by one per delete and the hand-off alone becomes quadratic
/// (MEASURED: without a split, 90 % of `delete_prop`'s 3.7 s at 80 000 deletes
/// was the probe of this insert). Splitting the chain after `d` appends bounds
/// one period at the O(fields) rebuild the next `field_slot` performs anyway
/// plus `d^2/2` probe steps, i.e. `fields/d + d/2` probe-equivalents per
/// delete, minimised at `d = sqrt(2*fields * rebuild_cost / probe_cost)`.
/// MEASURED on the same probe: one rebuild entry (name hash + insert) costs
/// ~16x one probe step, hence the factor 4 over `sqrt(2*fields)`.
#[inline]
fn tombstone_append_budget(fields: usize) -> u32 {
    let ideal = (4.0 * ((fields.saturating_mul(2)) as f64).sqrt()) as u32;
    // Never let the periodic appends fill the table: `build_field_index` sizes
    // it to at least `2*fields`, so `fields/2` appended entries always leave a
    // free slot to probe — a full table would spin in that insert loop.
    ideal.clamp(4, (fields / 2).max(4) as u32)
}

/// `(own-slot-index appends, tombstones)` for the chain that owns `shape_id`,
/// or `None` when this thread never recorded it (a chain started elsewhere, or
/// a way evicted by a 16-way collision).
#[inline]
fn tombstone_chain_state(heap: &Heap, shape_id: u32) -> Option<(u32, u32)> {
    let (owner, id, appends, tombs) =
        TOMBSTONE_CARRY.with(|c| c[(shape_id as usize) & (TOMBSTONE_CARRY_WAYS - 1)].get());
    (id == shape_id && id != 0 && owner == heap.owner_id()).then_some((appends, tombs))
}

#[inline]
fn note_tombstone_chain(heap: &Heap, shape_id: u32, appends: u32, tombs: u32) {
    let owner = heap.owner_id();
    TOMBSTONE_CARRY.with(|c| {
        c[(shape_id as usize) & (TOMBSTONE_CARRY_WAYS - 1)]
            .set((owner, shape_id, appends, tombs));
    });
}

impl Interpreter {

    /// Shape transition: add one field (new shape id, extended field list),
    /// then store `val` in the new slot.
    ///
    /// This is the ONLY place a shape descriptor is cloned, and it runs only
    /// when the key is genuinely new (a write to an existing field never gets
    /// here). The field Vecs are MOVED out of that one clone instead of being
    /// cloned a second time, and the parent's `name` comes along so the
    /// "Class" preservation below needs no second lookup.
    pub fn shape_transition_add(&mut self, o: ObjectRef, name: &str, val: Value) -> Result<(), String> {
        let use_transition_ic=property_transition_ic_enabled();
        // The live shape id is read HERE, once, and is the only id this
        // function ever acts on: a cached transition is consulted for exactly
        // the shape the receiver carries right now, and the same id keys the
        // record on the generic path. Nothing above this point may act on a
        // shape id resolved elsewhere.
        let old_id=heap_get(&self.heap,o)?.shape_id;
        // A dense index object's keys are implied by position: materialise the
        // implied list PLUS this key — byte-for-byte the shape the incremental
        // transition would have built — and store the value in the new slot.
        // Retiring is not a concern: that shape holds no field storage.
        if self.heap.get_shape(old_id).and_then(|s|index_shape_count(s)).is_some(){
            self.materialize_index_object(o,Some(name))?;
            heap_get_mut(&mut self.heap,o)?.fields.push(val);
            return Ok(());
        }
        if use_transition_ic {
            if let Some(new_id)=cached_shape_transition(&self.heap,old_id,name,TRANS_TAG_SET){
                let h=heap_get_mut(&mut self.heap,o)?;
                h.shape_id=new_id;
                h.fields.push(val);
                return Ok(());
            }
        }
        let (old_id, flags, elem_kind, old_name, mut names, mut types, hashes_opt, parent_has_special) = {
            let shape_id = heap_get(&self.heap, o)?.shape_id;
            let (s_len, s_elem_kind, s_name) = {
                let s = self
                    .heap
                    .get_shape(shape_id)
                    .ok_or_else(|| format!("shape {} not found", shape_id))?;
                (s.field_names.len(), s.elem_kind, s.name.clone())
            };
            let flags = obj_flags(&self.heap, o)?;
            // Reclaim-or-move: when this object is the EXCLUSIVE user of a
            // large predecessor shape, MOVE its field vectors into the child
            // instead of deep-cloning them. Cloning a `Vec<String>` per add is
            // O(fields) heap work, so growing one object to N keys was O(N²)
            // (`object_many_keys` probe: 39 s for 20 000 adds). Exclusivity is
            // the same arena ground truth the retirement proof below uses
            // (`shape_has_other_user`), so this can never steal a field list
            // another object still shares. `take_shape_fields` performs the
            // exact bookkeeping `retire_shape` does (drops the intern-index
            // entry, renames to the retired prefix, releases the accounted
            // bytes) while handing the vectors back, so the predecessor is
            // already retired and the post-attach block skips it (its emptied
            // field list is below `SHAPE_RETIRE_MIN_FIELDS`).
            // An UNINTERNED predecessor needs no arena scan: it was created by
            // this very path for exactly one object and is never published to
            // the transition cache, so nothing else can carry it (see
            // `Heap::shape_is_uninterned`). Scanning the arena per add made
            // every wide add O(live objects) — a 20 000-key object grown while
            // 20 000 other objects were alive took 35 s instead of 0.6 s.
            let exclusive_large = s_len >= SHAPE_RETIRE_MIN_FIELDS
                && (self.heap.shape_is_uninterned(shape_id)
                    || (self.heap.object_count() <= crate::runtime::value::shape_scan_limit()
                        && !self.heap.shape_has_other_user(shape_id, o)));
            let parent_has_special = self
                .heap
                .get_shape(shape_id)
                .is_some_and(|s| s.has_special_names);
            let (names, types, hashes_opt) = if exclusive_large {
                match self.heap.take_shape_fields(shape_id) {
                    Some((n, t, h)) => (n, t, Some(h)),
                    None => {
                        let s = self
                            .heap
                            .get_shape(shape_id)
                            .ok_or_else(|| format!("shape {} not found", shape_id))?;
                        (s.field_names.clone(), s.field_types.clone(), None)
                    }
                }
            } else {
                let s = self
                    .heap
                    .get_shape(shape_id)
                    .ok_or_else(|| format!("shape {} not found", shape_id))?;
                (s.field_names.clone(), s.field_types.clone(), None)
            };
            (shape_id, flags, s_elem_kind, s_name, names, types, hashes_opt, parent_has_special)
        };
        if types.len()!=names.len() {types=vec![crate::vm::helpers::dynamic_field_type();names.len()];}
        names.push(name.to_string());
        types.push(crate::vm::helpers::dynamic_field_type());
        // A shape transition must not erase an object's *internal brand*.
        // Number/String/Boolean/BigInt/Symbol wrapper instances carry the
        // [[NumberData]]/[[StringData]]/... primitive in the reserved «prim»
        // field. If a guest adds a method such as valueOf or toString, the
        // old shape+<name> rename loses that brand and ToPrimitive / JSON
        // serialization can silently treat the wrapper as an ordinary
        // object. Keep the brand across own-property additions, just as we
        // preserve Class, Arguments, Promise and other exotic shapes.
        let new_name = if matches!(old_name.as_str(),
            "Class" | "Arguments" | "Generator" | "AsyncGenerator" | "Promise" |
            "WeakRef" | "FinalizationRegistry" | "NumberObj" | "StringObj" |
            "BooleanObj" | "BigIntObj" | "SymbolObj")
            || Self::integrity_native_brand(&old_name) {
            old_name
        } else {
            format!("shape+{}", name)
        };
        let has_special_names = parent_has_special
            || crate::runtime::value::field_is_special_name(name);
        let new_id = if let Some(mut hashes) = hashes_opt {
            // EXCLUSIVE wide move: append the one new hash and create an
            // un-interned descriptor (O(1)) instead of re-deriving the whole
            // digest in `create_shape` (O(fields)).
            hashes.push(crate::runtime::value::field_name_hash(name));
            self.heap.create_shape_uninterned(new_name, names, types, hashes, flags, elem_kind, has_special_names)
        } else {
            self.heap.create_shape(new_name, names, types, flags, elem_kind)
        };
        // A tombstone chain's own-slot-index budget survives a property ADD:
        // this child inherits the same table (one appended entry, exactly like
        // the delete hand-off), so the next delete can keep answering in O(1).
        // Only an un-interned child with a KNOWN parent chain is recorded: an
        // over-count merely drops the index sooner, an under-count would let
        // the table fill, so an unknown chain stays unknown (fail-safe).
        if self.heap.shape_is_uninterned(new_id) {
            if let Some((appends, tombs)) = tombstone_chain_state(&self.heap, old_id) {
                note_tombstone_chain(&self.heap, new_id, appends.saturating_add(1), tombs);
            }
        }
        // An UNINTERNED child stays exclusive to this object: publishing it
        // here would let another object that re-acquired the parent shape
        // (through `create_shape`'s dedup) follow this cached transition into
        // the same descriptor, and the next add here would then MOVE a field
        // list that object is still reading. The scan-free exclusivity proof
        // above rests on this, so the publish is skipped for an uninterned
        // child; an interned child is shared state by design and is published
        // exactly as before.
        if use_transition_ic && !self.heap.shape_is_uninterned(new_id) {
            remember_shape_transition(&self.heap,old_id,name,new_id,TRANS_TAG_SET);
        }
        // The invariant this line pins: the id the intern just returned is
        // still LIVE. `create_shape` can never *return* a released descriptor,
        // and the in-flight shield keeps a retirement from emptying one while
        // it is in a caller's hand, so a failure here means one of those two
        // guarantees was broken — loudly, in every test run, instead of as a
        // field list that silently loses its prefix. See
        // `runtime::value::SHAPE_HANDOUT_SHIELD` and
        // `runtime::value::Heap::shape_is_released`.
        debug_assert!(
            !self.heap.shape_is_released(new_id),
            "in-flight shape {new_id} was reclaimed between the intern and the attach"
        );
        // ATTACH FIRST, then ask for the predecessor's reclamation.
        //
        // The header write used to come last, with the retirement request in
        // between, and that order is what shipped a silent wrong answer: the
        // request can resolve the whole pending batch AND run the retention
        // budget's reclamation pass, which reads the object arena as ground
        // truth for "does anything carry this shape?". While `o` still carried
        // `old_id`, `new_id` was referenced by nothing the arena could see — a
        // deduped id is old, so the newest-id guard could not shield it either
        // — and a reclaim that walked down to it emptied the descriptor the
        // very next statement attached. The object then continued its chain
        // from an EMPTY field list, so `o` ended up with the tail of its own
        // names (`{k0..k999}` answered `Object.keys().length === 877`, first
        // key `k123`, and every lookup returned the wrong slot). The arena is
        // ground truth only once `o` carries `new_id`, and attaching first also
        // costs nothing: the proof below is unchanged, because the object has
        // left `old_id` either way.
        {
            let h = heap_get_mut(&mut self.heap, o)?;
            h.shape_id = new_id;
            h.fields.push(val);
        }
        // The header write above IS the attach, so the in-flight shield can let
        // go of this id: from here the object arena is its authority.
        self.heap.settle_shape(new_id);
        // Reclaim the predecessor's field storage when this object was its
        // last user. Without this, an object that grows N properties makes
        // the shape table retain 1+2+…+N field entries (O(N²) memory), which
        // aborted the process on test262's `start-unicode-*` files (each
        // declares thousands of global `var`s). The scan is the ground truth
        // for exclusivity, so this can never reclaim a shape another object
        // still uses; it is skipped while the predecessor is small (retaining
        // a short field list is cheap) or the object table is large enough
        // that scanning it would cost more than the memory reclaimed.
        if new_id != old_id {
            let worth = self
                .heap
                .get_shape(old_id)
                .is_some_and(|s| s.field_names.len() >= SHAPE_RETIRE_MIN_FIELDS);
            if worth {
                if shape_retire_immediate() {
                    // A/B arm: the whole-arena scan on every transition, i.e.
                    // one O(objects) pass per property addition (still bounded
                    // by the same arena-size policy, so the arm cannot turn a
                    // huge heap quadratic).
                    if self.heap.object_count() <= crate::runtime::value::shape_scan_limit()
                        && !self.heap.shape_has_other_user(old_id, o)
                    {
                        self.heap.retire_shape(old_id);
                    }
                } else {
                    // The same proof — "is `o` this shape's only user?" — is
                    // asked of the arena in one batched pass every
                    // `SHAPE_RETIRE_BATCH` candidates instead of once per
                    // addition. Exactness is unchanged: the pass reads every
                    // live object's shape id, so a shape is released only
                    // when `o` is its only remaining user.
                    self.heap.request_shape_retire(old_id, o);
                }
            }
        }
        Ok(())
    }

    /// Dense ArraySetLength, with descending deletion and blocked-shrink
    /// semantics. Sparse/observable coercion paths still require dispatch.
    fn set_array_length(&mut self, o: ObjectRef, val: &Value) -> Result<bool, String> {
        use crate::runtime::object::PropertyDesc;
        if !self.array_length_writable(o) {
            if self.cur_strict(){return Err("TypeError: read-only array length".into());}
            return Ok(false);
        }
        let d=PropertyDesc{value:Some(val.clone()),..Default::default()};
        let ok=self.apply_dense_array_length(o,&d)?;
        if !ok && self.cur_strict(){return Err("TypeError: blocked array length shrink".into());}
        Ok(ok)
    }

    pub(crate) fn array_length_writable(&self,o:ObjectRef)->bool {
        self.property_attrs.get(&crate::vm::fast_hash::attr_key(o.0, "length")).map_or(true,|a|a.0)
    }

    pub(crate) fn apply_array_named_descriptor(&mut self,o:ObjectRef,key:&str,d:&crate::runtime::object::PropertyDesc)->Result<bool,String>{
        use crate::runtime::object::{property_compatible,property_merge,is_extensible};
        let old=self.heap.array_named_property(o,key).cloned();
        if !property_compatible(is_extensible(heap_get(&self.heap,o)?),d,old.as_ref(),|a,b|crate::vm::helpers::same_value_heap(&self.heap,a,b)){
            return Ok(false);
        }
        let next=property_merge(d,old);
        self.heap.set_array_named_property(o,key.into(),next);
        Ok(true)
    }

    fn dense_array_current(&self,o:ObjectRef,key:&str)->Result<Option<crate::runtime::object::PropertyDesc>,String>{
        use crate::runtime::object::PropertyDesc;
        let h=heap_get(&self.heap,o)?;
        if key=="length" {
            return Ok(Some(PropertyDesc{value:Some(crate::vm::helpers::int_or_float(self.heap.array_length(o) as i64)),
                writable:Some(self.array_length_writable(o)),enumerable:Some(false),configurable:Some(false),..Default::default()}));
        }
        let Some(i)=crate::runtime::property_key::canonical_index(key) else{return Ok(self.heap.array_named_property(o,key).cloned());};
        if let Some(d)=self.heap.array_named_property(o,key){return Ok(Some(d.clone()));}
        let (w,e,c)=self.property_attrs.get(&crate::vm::fast_hash::attr_key(o.0, key)).copied().unwrap_or((true,true,true));
        if let Some(pair)=self.heap.indexed_accessor(o,i){
            return Ok(Some(PropertyDesc{get:Some(pair.get.clone()),set:Some(pair.set.clone()),
                enumerable:Some(e),configurable:Some(c),..Default::default()}));
        }
        // Front-gap arrays keep a dead prefix, so the logical index is
        // `i + head` (zero for every other object).
        let head=crate::runtime::object::array_head(h);
        let Some(v)=h.fields.get(i + head).filter(|v|!matches!(v,Value::TdzSentinel)) else{return Ok(None);};
        Ok(Some(PropertyDesc{value:Some(v.clone()),writable:Some(w),enumerable:Some(e),configurable:Some(c),..Default::default()}))
    }

    fn apply_dense_array_length(&mut self,o:ObjectRef,d:&crate::runtime::object::PropertyDesc)->Result<bool,String>{
        use crate::runtime::object::{property_compatible,mark_indexed_descriptors};
        // A front gap is materialized first: the growth/truncation below is
        // written against a store whose logical index is its physical index
        // (`fields.len()` is the length), and a `length` write is not a hot
        // path for a shifted array.
        self.array_head_flush(o)?;
        let mut next=d.clone();
        let old_len=self.heap.array_length(o);
        let requested=if let Some(v)=&d.value {
            // Only primitive conversion is callback-free.
            let n=crate::runtime::coercion::primitive_to_number(v)
                .ok_or("TypeError: array length coercion continuation required")??;
            if !n.is_finite() || n<0.0 || n>4294967295.0 || n.fract()!=0.0 {
                return Err("RangeError: invalid array length".into());
            }
            next.value=Some(crate::vm::helpers::int_or_float(n as i64));
            n as usize
        } else {old_len};
        let old=self.dense_array_current(o,"length")?;
        if !property_compatible(true,&next,old.as_ref(),|a,b|crate::vm::helpers::same_value_heap(&self.heap,a,b)){
            return Ok(false);
        }
        let writable=d.writable.unwrap_or(self.array_length_writable(o));
        // Match the reference interpreter's small-growth policy. Sparse
        // length changes never allocate or visit billions of absent indices.
        let dense=heap_get(&self.heap,o)?.fields.len();
        let custom=crate::runtime::object::has_indexed_descriptors(heap_get(&self.heap,o)?);
        let mut actual=requested;
        if requested<old_len {
            let mut sparse:Vec<_>=self.heap.array_named(o).into_iter().flatten()
                .filter_map(|(k,_)|crate::runtime::property_key::canonical_index(k))
                .filter(|&i|i>=requested && i<old_len).collect();
            sparse.sort_unstable();
            for i in sparse.into_iter().rev(){
                let key=i.to_string();
                if self.heap.array_named_property(o,&key).is_some_and(|d|d.configurable==Some(false)){
                    actual=i+1;break;
                }
                self.heap.remove_array_named_property(o,&key);
            }
            if custom && actual<dense {
                for i in (actual..dense).rev(){
                    let k=(o.0,i.to_string());
                    if self.property_attrs.get(&k).is_some_and(|a|!a.2){actual=i+1;break;}
                    self.property_attrs.remove(&k);
                    self.heap.remove_indexed_accessor(o,i);
                }
            }
        }
        let grow_dense=actual>dense && old_len==dense && actual-dense<=16384;
        let h=heap_get_mut(&mut self.heap,o)?;
        if grow_dense {
            h.fields.try_reserve(actual-dense).map_err(|_|"RangeError: array allocation failed".to_string())?;
            h.fields.resize(actual,Value::TdzSentinel);
        } else if actual<dense {h.fields.truncate(actual);}
        if !writable || custom || d.writable.is_some() {
            mark_indexed_descriptors(h);
            self.property_attrs.insert((o.0,"length".into()),(writable,false,false));
        }
        self.heap.set_array_logical_length(o,actual);
        Ok(actual==requested)
    }

    fn apply_dense_array_descriptor(&mut self,o:ObjectRef,key:&str,d:&crate::runtime::object::PropertyDesc)->Result<bool,String>{
        use crate::runtime::object::{property_compatible,property_merge,mark_indexed_descriptors,is_extensible};
        if key=="length"{return self.apply_dense_array_length(o,d);}
        // A front gap is materialized first: an indexed descriptor write is
        // resolved against physical slots below, and it is never a hot path for
        // a shifted array.
        self.array_head_flush(o)?;
        let Some(i)=crate::runtime::property_key::canonical_index(key) else{return self.apply_array_named_descriptor(o,key,d);};
        let h=heap_get(&self.heap,o)?;
        let dense=h.fields.len();
        let len=self.heap.array_length(o);
        let old=self.dense_array_current(o,key)?;
        if !property_compatible(is_extensible(h),d,old.as_ref(),|a,b|crate::vm::helpers::same_value_heap(&self.heap,a,b)){
            return Ok(false);
        }
        let next=property_merge(d,old);
        if i>=len && !self.array_length_writable(o){return Ok(false);}
        if i>=dense && (self.heap.array_length_override(o).is_some() || i-dense>16384) {
            self.heap.set_array_named_property(o,key.into(),next);
            self.heap.set_array_logical_length(o,len.max(i+1));
            return Ok(true);
        }
        let h=heap_get_mut(&mut self.heap,o)?;
        if i>=dense {
            h.fields.try_reserve(i+1-dense).map_err(|_|"RangeError: array allocation failed".to_string())?;
            h.fields.resize(i+1,Value::TdzSentinel);
        }
        let accessor=next.accessor();
        h.fields[i]=if accessor {Value::TdzSentinel}else{next.value.unwrap_or(Value::Undefined)};
        mark_indexed_descriptors(h);
        if accessor {
            self.heap.set_indexed_accessor(o,i,crate::runtime::value::IndexedAccessor{
                get:next.get.unwrap_or(Value::Undefined),set:next.set.unwrap_or(Value::Undefined)});
        } else {self.heap.remove_indexed_accessor(o,i);}
        self.property_attrs.insert((o.0,key.into()),(next.writable.unwrap_or(false),next.enumerable.unwrap_or(false),next.configurable.unwrap_or(false)));
        Ok(true)
    }

    /// `del_prop rd, ro, rk`: remove an own property (shape transition that
    /// drops the field). Deleting a non-existent property returns true.
    /// Remove one own shape field (by its exact storage-slot name) and its
    /// recorded attributes. Shared by `vm_del_prop`'s plain-key and
    /// accessor-slot paths.
    pub(crate) fn del_shape_field(&mut self, o: ObjectRef, slot: &str) -> Result<(), String> {
        // A dense index object's keys are implied by position: materialise the
        // list first so the named slot exists to delete.
        if self.heap.get_shape(heap_get(&self.heap,o)?.shape_id).and_then(|s|index_shape_count(s)).is_some(){
            self.materialize_index_object(o,None)?;
        }
        let shape_id = heap_get(&self.heap, o)?.shape_id;
        let Some(shape) = self.heap.get_shape(shape_id).cloned() else {
            return Ok(());
        };
        let Some(idx) = shape.field_names.iter().position(|f| f == slot) else {
            return Ok(());
        };
        // One clone per actual deletion; the field Vecs are MOVED out of it.
        let elem_kind = shape.elem_kind;
        let mut names = shape.field_names;
        let mut types = shape.field_types;
        if types.len()!=names.len() {types=vec![crate::vm::helpers::dynamic_field_type();names.len()];}
        names.remove(idx);
        types.remove(idx);
        let new_id = self.heap.create_shape(
            if matches!(shape.name.as_str(),"Arguments"|"Generator"|"AsyncGenerator"|"Promise") || Self::integrity_native_brand(&shape.name) { shape.name } else { format!("shape-{slot}") },
            names,
            types,
            obj_flags(&self.heap, o)?,
            elem_kind,
        );
        let h = heap_get_mut(&mut self.heap, o)?;
        h.shape_id = new_id;
        h.fields.remove(idx);
        self.property_attrs.remove(&(o.0, slot.to_string()));
        Ok(())
    }

    /// Hide one own data field of a wide ordinary object behind a `«del»`
    /// tombstone instead of rebuilding the field list one slot shorter (see
    /// [`TOMBSTONE_PREFIX`]).
    ///
    /// `Ok(true)` means the delete is done; `Ok(false)` means the receiver is
    /// not eligible and the caller must take the exact path.
    fn tombstone_delete(
        &mut self,
        o: ObjectRef,
        shape_id: u32,
        name: &str,
    ) -> Result<bool, String> {
        let (idx, flags, elem_kind, has_special) = {
            let Some(shape) = self.heap.get_shape(shape_id) else {
                return Ok(false);
            };
            if shape.field_names.len() < TOMBSTONE_DELETE_MIN_FIELDS {
                return Ok(false);
            }
            let plain = shape.name == "Object"
                || shape.name.starts_with("shape+")
                || shape.name.starts_with("shape-");
            if !plain
                || index_shape_count(shape).is_some()
                || crate::vm::helpers::is_typed_array_name(&shape.name)
                || Self::integrity_native_brand(&shape.name)
                || builtin_method_serves(&shape.name, name)
            {
                return Ok(false);
            }
            // A `«get»`/`«set»`/`«m»` slot for this key is real storage the
            // delete has to REMOVE, not hide. `has_special_names` is exactly
            // "some field is one of those three families", so a plain wide
            // descriptor skips the scan entirely.
            if shape.has_special_names
                && shape.field_names.iter().any(|f| {
                    slot_matches(f, GETTER_PREFIX, name)
                        || slot_matches(f, SETTER_PREFIX, name)
                        || slot_matches(f, METHOD_PREFIX, name)
                })
            {
                return Ok(false);
            }
            let Some(idx) = shape.field_slot(name) else {
                return Ok(false);
            };
            // Both paths below rebuild `fields` from the descriptor's order, so
            // a receiver whose two vectors are out of step takes the exact path.
            if heap_get(&self.heap, o)?.fields.len() != shape.field_names.len() {
                return Ok(false);
            }
            (idx, shape.flags, shape.elem_kind, shape.has_special_names)
        };
        // MOVING the predecessor's vectors out (instead of deep-cloning them)
        // is only sound while no other object carries this descriptor. The
        // object arena is the ground truth, and an un-interned descriptor is
        // exclusive by construction (`Heap::shape_is_uninterned`), which is the
        // same proof the property-add path uses.
        let moved = if self.heap.shape_is_uninterned(shape_id)
            || (self.heap.object_count() <= crate::runtime::value::shape_scan_limit()
                && !self.heap.shape_has_other_user(shape_id, o))
        {
            self.heap.take_shape_fields(shape_id)
        } else {
            self.heap.get_shape(shape_id).map(|s| {
                (
                    s.field_names.clone(),
                    s.field_types.clone(),
                    s.field_hashes.clone(),
                )
            })
        };
        // `take_shape_fields` retires the predecessor, so from here the delete
        // completes: `idx` came from that very descriptor, and the vectors
        // below are its field list.
        let Some((mut names, mut types, mut hashes)) = moved else {
            return Ok(false);
        };
        if types.len() != names.len() {
            types = vec![crate::vm::helpers::dynamic_field_type(); names.len()];
        }
        if hashes.len() != names.len() {
            hashes = names
                .iter()
                .map(|n| crate::runtime::value::field_name_hash(n))
                .collect();
        }
        debug_assert!(idx < names.len(), "tombstone slot {idx} outside {} fields", names.len());
        let (chain_appends, tombs) = match tombstone_chain_state(&self.heap, shape_id) {
            Some((appends, tombs)) => (Some(appends), tombs),
            // Unknown chain: count the tombstones once instead of guessing. A
            // wrong count only mis-times a compaction, never an answer.
            None => (
                None,
                names.iter().filter(|n| n.starts_with(TOMBSTONE_PREFIX)).count() as u32,
            ),
        };
        // Bounded growth. A `«del»` slot is kept for the object's lifetime, so
        // an object whose keys churn would grow its field list, its own-slot
        // index and its memory without bound (MEASURED before this guard:
        // 200 000 add/delete pairs on a 64-field object cost 113 MB and 10x
        // node's time). Once tombstones reach the live field count the list is
        // rebuilt without them: O(fields), and only after `live` deletes, so a
        // delete stays O(1) amortised.
        if tombs.saturating_add(1) >= (names.len() as u32).saturating_sub(tombs) {
            self.compact_after_delete(o, name, names, types, hashes, flags, elem_kind)?;
            return Ok(true);
        }
        if idx < names.len() && idx < hashes.len() {
            // The suffix keeps every tombstone name DISTINCT. A loop that
            // re-adds and re-deletes the same key would otherwise pile up
            // identically named tombstones, and `build_field_index` /
            // `create_shape_uninterned` probe from ONE home slot per hash — a
            // same-name run turns every later insert into a walk of that run
            // (MEASURED: with the plain `«del»<name>` form, an add/delete
            // churn loop on a wide object cost 4.38 s against 0.37 s before
            // this lane, all of it in that walk).
            let tomb = format!("{TOMBSTONE_PREFIX}{name}»{shape_id}");
            hashes[idx] = crate::runtime::value::field_name_hash(&tomb);
            names[idx] = tomb;
        }
        let carried = match chain_appends {
            Some(appends) if appends < tombstone_append_budget(names.len()) => {
                Some(appends + 1)
            }
            _ => None,
        };
        if carried.is_none() {
            // Consume the inherited own-slot index: `create_shape_uninterned`
            // appends to whatever `take_shape_fields` handed over, and this
            // descriptor is the way to drop it instead.
            let _ = self.heap.create_shape_uninterned(
                TOMBSTONE_ABSORB_NAME.to_string(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                0,
                elem_kind,
                false,
            );
        }
        let new_id = self.heap.create_shape_uninterned(
            format!("shape-{name}"),
            names,
            types,
            hashes,
            flags,
            elem_kind,
            has_special,
        );
        note_tombstone_chain(&self.heap, new_id, carried.unwrap_or(0), tombs.saturating_add(1));
        // ATTACH FIRST, then settle: the object arena is the authority for the
        // new id from the header write on (see `shape_transition_add`).
        {
            let h = heap_get_mut(&mut self.heap, o)?;
            h.shape_id = new_id;
            if let Some(slot) = h.fields.get_mut(idx) {
                *slot = Value::Undefined;
            }
        }
        self.heap.settle_shape(new_id);
        if !self.property_attrs.is_empty() {
            self.property_attrs
                .remove(&crate::vm::fast_hash::attr_key(o.0, name));
        }
        self.heap.unmap_argument(o, name);
        Ok(true)
    }

    /// Rebuild the receiver's descriptor with only its live fields (minus
    /// `name`) and drop the tombstone slots from its `fields` vector.
    ///
    /// [`Self::tombstone_delete`] calls this once tombstones would outnumber
    /// live fields, so a churning key set cannot grow one object's field list
    /// without bound. `names`/`types`/`hashes` are the predecessor's field
    /// list, already moved (or cloned) by the caller.
    #[allow(clippy::too_many_arguments)]
    fn compact_after_delete(
        &mut self,
        o: ObjectRef,
        name: &str,
        names: Vec<String>,
        types: Vec<crate::ir::types::Type>,
        hashes: Vec<u32>,
        flags: u16,
        elem_kind: crate::ir::types::ElemKind,
    ) -> Result<(), String> {
        let mut keep = Vec::with_capacity(names.len());
        let mut new_names = Vec::with_capacity(names.len());
        let mut new_types = Vec::with_capacity(names.len());
        let mut new_hashes = Vec::with_capacity(names.len());
        for (i, n) in names.into_iter().enumerate() {
            let live = !n.starts_with(TOMBSTONE_PREFIX) && n.as_str() != name;
            keep.push(live);
            if live {
                new_types.push(
                    types
                        .get(i)
                        .cloned()
                        .unwrap_or_else(crate::vm::helpers::dynamic_field_type),
                );
                new_hashes.push(
                    hashes
                        .get(i)
                        .copied()
                        .unwrap_or_else(|| crate::runtime::value::field_name_hash(&n)),
                );
                new_names.push(n);
            }
        }
        let has_special = new_names
            .iter()
            .any(|f| crate::runtime::value::field_is_special_name(f));
        // Consume any own-slot index `take_shape_fields` left pending: it
        // answers in the slot numbers this rebuild just changed, so it must not
        // be inherited by the compacted child (an empty descriptor drops it).
        let _ = self.heap.create_shape_uninterned(
            TOMBSTONE_ABSORB_NAME.to_string(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0,
            elem_kind,
            false,
        );
        let new_id = self.heap.create_shape_uninterned(
            format!("shape-{name}"),
            new_names,
            new_types,
            new_hashes,
            flags,
            elem_kind,
            has_special,
        );
        {
            let h = heap_get_mut(&mut self.heap, o)?;
            let mut kept = Vec::with_capacity(keep.len());
            for (i, v) in std::mem::take(&mut h.fields).into_iter().enumerate() {
                if keep.get(i).copied().unwrap_or(true) {
                    kept.push(v);
                }
            }
            h.shape_id = new_id;
            h.fields = kept;
        }
        self.heap.settle_shape(new_id);
        note_tombstone_chain(&self.heap, new_id, 0, 0);
        if !self.property_attrs.is_empty() {
            self.property_attrs
                .remove(&crate::vm::fast_hash::attr_key(o.0, name));
        }
        self.heap.unmap_argument(o, name);
        Ok(())
    }

    pub fn vm_del_prop(&mut self, obj: Value, key: Value) -> Result<bool, String> {
        let key = prop_key(&key)?;
        if let Some(o)=self.native_static_storage(&obj,&key)?{
            return self.vm_del_prop(Value::Object(o),crate::vm::helpers::prop_key_value(&key));
        }
        if matches!(&obj,Value::BuiltinMethod{method,..} if method=="Object") &&
            Self::object_static_key(&crate::vm::helpers::prop_key_name(&key)){
            let o=self.object_static_properties()?;
            return self.vm_del_prop(Value::Object(o),crate::vm::helpers::prop_key_value(&key));
        }

        if let Value::BuiltinMethod{method,..}=&obj {
            // Number's numerical constants are non-configurable own data
            // properties. A successful delete must return false, including
            // under strict syntax, without modifying the property.
            if method=="Number" && matches!(&key,PropKey::Name(n) if matches!(n.as_str(),
                "EPSILON"|"MAX_VALUE"|"MIN_VALUE"|"MAX_SAFE_INTEGER"|"MIN_SAFE_INTEGER"
                |"NaN"|"POSITIVE_INFINITY"|"NEGATIVE_INFINITY")) {return Ok(false);}
            if matches!(&key,PropKey::Name(n) if n=="prototype") && matches!(method.as_str(),
                "Temporal.Duration"|"Temporal.PlainDate"|"Temporal.PlainTime"|
                "Temporal.PlainDateTime"|"Temporal.PlainYearMonth"|
                "Temporal.PlainMonthDay"|"Temporal.Instant"|"Temporal.ZonedDateTime") {return Ok(false);}
            if method=="Date"&&matches!(&key,PropKey::Name(n) if n=="prototype"){return Ok(false);}
            if crate::vm::helpers::is_typed_array_name(method)&&matches!(&key,PropKey::Name(n) if n=="BYTES_PER_ELEMENT"){return Ok(false);}
            // A native function's own `name`/`length` are virtual metadata
            // served from the arity table, so a plain `Ok(true)` here would
            // report a successful delete while the next read re-materialises
            // the value. Record the deletion instead: [[Get]] and
            // [[GetOwnProperty]] both consult `temporal_builtin_deleted`, so
            // the property really disappears (ES 20.2.4.6 / 20.2.4.7 make
            // both configurable, hence always deletable). The eligibility
            // test is exactly the one [[Get]] uses, so a builtin whose
            // name/length are not served virtually is untouched.
            if let PropKey::Name(n)=&key {
                if matches!(n.as_str(),"name"|"length") && builtin_has_fn_metadata(method)
                {
                    self.temporal_builtin_deleted.insert((method.clone(),n.clone()));
                    return Ok(true);
                }
            }
            if crate::runtime::temporal::function_metadata(method).is_some() || collection_function_metadata(method).is_some() ||
                ((method.starts_with("BigInt.")||method.starts_with("Number."))
                    && builtin_fn_length(method).is_some()) ||
                (method.starts_with("Reflect.") && builtin_fn_length(method).is_some()) ||object_function_metadata(method) {
                if let PropKey::Name(n)=&key {
                    if matches!(n.as_str(),"name"|"length") {
                        self.temporal_builtin_deleted.insert((method.clone(),n.clone()));
                    }
                }
                return Ok(true);
            }
        }
        match &obj {
            Value::Object(o) => {
                let mut o = *o;
                let name_cow: std::borrow::Cow<'_, str> = match &key {
                    PropKey::Name(n) => std::borrow::Cow::Borrowed(n.as_str()),
                    PropKey::Index(i) => std::borrow::Cow::Owned(i.to_string()),
                };
                let name: &str = &name_cow;
                if self.is_module_namespace(o){
                    o=self.defer_namespace_trigger(o,Some(&key))?;
                    return Ok(!self.heap.get_shape(heap_get(&self.heap,o)?.shape_id).is_some_and(|s|s.field_names.iter().any(|f|f==name)));
                }
                if self.string_exotic_own(o,&key).is_some(){return Ok(false);}
                if crate::vm::helpers::shape_name_of(&self.heap,o).is_some_and(|s|crate::vm::helpers::is_typed_array_name(&s)){
                    if let Some(n)=crate::runtime::property_key::canonical_numeric_index(name){
                        return Ok(crate::runtime::property_key::valid_integer_index(n,self.ta_length(o)).is_none());
                    }
                }
                if let Some(d)=self.heap.array_named_property(o,name){
                    if d.configurable==Some(false){return Ok(false);}
                    self.heap.remove_array_named_property(o,name);
                    return Ok(true);
                }

                let attrs_non_config = !self.property_attrs.is_empty()
                    && self.property_attrs.get(&crate::vm::fast_hash::attr_key(o.0, name))
                        .is_some_and(|&(_,_,c)|!c);
                if attrs_non_config {return Ok(false);}
                if name=="length" && obj_flags(&self.heap,o)? & crate::vm::helpers::FLAG_ARRAY != 0 {return Ok(false);}
                // An array index deletes the element (leaving a hole), not a
                // named field: `delete a[1]` keeps `a.length` and makes
                // `1 in a` false (ES §10.4.2.2).
                let flags = obj_flags(&self.heap, o)?;
                if flags & crate::vm::helpers::FLAG_ARRAY != 0 {
                    let idx = match &key {
                        PropKey::Index(i) if (0..4_294_967_295).contains(i) => Some(*i),
                        PropKey::Name(n) => crate::vm::helpers::canonical_array_index(n),
                        _ => None,
                    };
                    if let Some(i) = idx {
                        if i >= 0 {
                            let head = crate::runtime::object::array_head(heap_get(&self.heap, o)?);
                            let h = heap_get_mut(&mut self.heap, o)?;
                            let slot = i as usize + head;
                            if slot < h.fields.len() {
                                h.fields[slot] = Value::TdzSentinel;
                                self.property_attrs.remove(&(o.0,i.to_string()));
                                self.heap.remove_indexed_accessor(o,i as usize);
                            }
                        }
                        return Ok(true);
                    }
                }
                // A dense index object's keys are implied by position:
                // materialise the list first so the slot scan below finds the
                // field to delete.
                {
                    let sid = heap_get(&self.heap, o)?.shape_id;
                    if self.heap.get_shape(sid).and_then(|s|index_shape_count(s)).is_some(){
                        self.materialize_index_object(o,None)?;
                    }
                }
                let shape_id = heap_get(&self.heap, o)?.shape_id;
                // Wide ordinary own data field: hide the slot (`«del»`
                // tombstone) instead of rebuilding the field list one slot
                // shorter. O(1) per delete instead of O(fields).
                if flags
                    & (crate::vm::helpers::FLAG_ARRAY | crate::vm::helpers::FLAG_CLOSURE)
                    == 0
                    && self.tombstone_delete(o, shape_id, name)?
                {
                    return Ok(true);
                }
                // Cached ordinary data-field delete transition (O(1) on hit).
                if let Some((child_id, slot)) = cached_shape_delete(&self.heap, shape_id, name) {
                    let h = heap_get_mut(&mut self.heap, o)?;
                    h.shape_id = child_id;
                    h.fields.remove(slot);
                    self.heap.settle_shape(child_id);
                    if !self.property_attrs.is_empty() {
                        self.property_attrs.remove(&crate::vm::fast_hash::attr_key(o.0, name));
                    }
                    self.heap.unmap_argument(o, name);
                    return Ok(true);
                }
                let (mut get_slot, mut set_slot, mut serve_builtin, mut ordinary_for_cache) =
                    (false, false, false, false);
                if let Some(shape) = self.heap.get_shape(shape_id) {
                    // An accessor lives in the `«get»<n>`/`«set»<n>` storage
                    // slots, so `delete o.x` must remove those (both, when the
                    // property has a getter AND a setter) — otherwise the
                    // property survives and `isConfigurable` (which deletes and
                    // re-checks) reports a configurable accessor as
                    // non-configurable.
                    for pfx in [GETTER_PREFIX, SETTER_PREFIX] {
                        if shape.field_names.iter().any(|f| slot_matches(f, pfx, name)) {
                            if pfx == GETTER_PREFIX { get_slot = true; } else { set_slot = true; }
                        }
                    }
                    serve_builtin = builtin_method_serves(&shape.name, name);
                    ordinary_for_cache = shape.name == "Object" || shape.name.starts_with("shape+");
                }
                if get_slot || set_slot {
                    if get_slot { let s = format!("{GETTER_PREFIX}{name}"); self.del_shape_field(o, &s)?; }
                    if set_slot { let s = format!("{SETTER_PREFIX}{name}"); self.del_shape_field(o, &s)?; }
                    if !self.property_attrs.is_empty() {
                        self.property_attrs.remove(&crate::vm::fast_hash::attr_key(o.0, name));
                    }
                }
                let current_shape_id = heap_get(&self.heap, o)?.shape_id;
                let plan = self.heap.get_shape(current_shape_id).and_then(|s| {
                    let idx = s.field_names.iter().position(|f| f == name)?;
                    let preserve = matches!(s.name.as_str(),"Arguments"|"Generator"|"AsyncGenerator"|"Promise")
                        || Self::integrity_native_brand(&s.name);
                    let new_name = if preserve { s.name.clone() } else { format!("shape-{name}") };
                    Some((idx, s.elem_kind, s.flags, new_name,
                        s.field_names.clone(), s.field_types.clone()))
                });
                if let Some((idx, elem_kind, shape_flags, new_name, mut names, mut types)) = plan {
                    if types.len()!=names.len() {types=vec![crate::vm::helpers::dynamic_field_type();names.len()];}
                    names.remove(idx);
                    types.remove(idx);
                    let new_id = self.heap.create_shape(new_name, names, types, shape_flags, elem_kind);
                    let h = heap_get_mut(&mut self.heap, o)?;
                    h.shape_id = new_id;
                    h.fields.remove(idx);
                    self.heap.settle_shape(new_id);
                    if !self.property_attrs.is_empty() {
                        self.property_attrs.remove(&crate::vm::fast_hash::attr_key(o.0, name));
                    }
                    if ordinary_for_cache && !serve_builtin && current_shape_id == shape_id {
                        remember_shape_delete(&self.heap, current_shape_id, name, new_id, idx);
                    }
                }
                self.heap.unmap_argument(o, name);
                // Record the deletion when the key is one the builtin
                // fast path (`builtin_method_for`) would re-serve from
                // this shape — e.g. `delete Array.prototype
                // [Symbol.iterator]`. Without this the fast path
                // re-materialises the builtin on the next read; with it,
                // `get_prop_object` suppresses the fast path and the read
                // returns `undefined`, matching node.
                if serve_builtin {
                    self.deleted_builtin_props.insert((o.0, name.to_string()));
                }
                Ok(true)
            }
            Value::Null | Value::Undefined => Err(Self::require_object_coercible_error()),
            _ => Ok(true),
        }
    }

    /// `has_prop rd, ro, rk` — the `in` operator: own + prototype chain.
    pub fn vm_has_prop(&mut self, obj: Value, key: Value) -> Result<bool, String> {
        self.vm_has_prop_walk::<false>(obj,&key).map(|r|r.unwrap_or(false))
    }
    pub(crate) fn vm_has_prop_until_proxy(&mut self,obj:Value,key:&Value)->Result<Result<bool,ObjectRef>,String>{
        self.vm_has_prop_walk::<true>(obj,key)
    }
    /// True while this frame is running the internal Proxy `[[HasProperty]]`
    /// forward — the `Reflect.has(target, key)` that the Proxy continuation in
    /// `ops_async` issues when the handler has no `has` trap (the continuation
    /// is parked on the caller frame, so it is the innermost entry here).
    ///
    /// `#x in obj` (ES §7.3.13 `PrivateElementFind`) is not `[[HasProperty]]`:
    /// a private name lives in a private environment record, so the check never
    /// looks through a Proxy, and the Proxy itself carries no brand. The
    /// register VM reaches that forward as an ordinary `[[HasProperty]]` of the
    /// *target*, so this is the one place the two can be told apart; a private
    /// name arriving through the forward is answered `false` (the object the
    /// operator asked about is the Proxy), which is node's answer for
    /// `#x in new Proxy(instance, {})`.
    fn proxy_has_forward_in_flight(&self) -> bool {
        self.frames.last().is_some_and(|f| {
            matches!(
                f.pending_reflect.last(),
                Some(crate::vm::ops_async::ReflectContinuation::ProxyProperty {
                    stage: crate::vm::ops_async::ProxyPropertyStage::Forward,
                    ..
                })
            )
        })
    }
    fn vm_has_prop_walk<const DISPATCH:bool>(&mut self,obj:Value,key:&Value)->Result<Result<bool,ObjectRef>,String>{
        // `ToPropertyKey` of a BigInt primitive is its decimal spelling
        // (`1n in {1: 1}` is `"1" in {1: 1}` → true, node and this engine's
        // reference interpreter both answer true). A BigInt is a heap object
        // here, so `prop_key` — which has no heap — can only render it as
        // `[object Object]`; the conversion therefore happens where the digits
        // are reachable, exactly as `Reflect.has` already does it
        // (`ops_async::vm_reflect_call` rewrites a BigInt key to its digits
        // before the same walk). Only the BigInt primitive shape matches
        // (`helpers::bigint_digits`), so `Object(1n)` — an ordinary wrapper
        // object — keeps the unchanged `prop_key` route.
        let normalized_key = match key {
            // Only an object-shaped key can be the BigInt primitive; every
            // other key kind (string, symbol, integer index, boolean) takes
            // the unchanged, allocation-free `prop_key` route, so a hot
            // `"x" in o` pays nothing for this.
            Value::Object(_) => match crate::vm::helpers::bigint_digits(&self.heap,key) {
                Some(digits) => PropKey::Name(digits.to_string()),
                None => prop_key(key)?,
            },
            _ => prop_key(key)?,
        };
        if let Some(o)=self.native_static_storage(&obj,&normalized_key)?{
            // Recursive lookup takes a guest Value, not the converted PropKey.
            match self.vm_has_prop_walk::<DISPATCH>(Value::Object(o),key)?{
                // A native sidecar is a bare OWN-property store, not the whole
                // function object: when the key is absent there a FUNCTION
                // value still inherits from %Function.prototype% (`"call" in
                // Symbol`, `"hasOwnProperty" in Intl.NumberFormat`), so the
                // walk continues below instead of answering `false` here.
                // A non-function namespace (Math, JSON, Reflect) has no such
                // inheritance and ends the walk with `false`.
                Ok(false)=>if !matches!(&obj,Value::BuiltinMethod{method,..}
                    if builtin_fn_name_is_some(method)){return Ok(Ok(false));},
                hit=>return Ok(hit),
            }
        }
        // An array-index key is the canonical string key for ordinary
        // objects (`1 in {1: 1}` → true), and a string that is a canonical
        // array index reads an array's backing store.
        let key = PropKey::Name(crate::vm::helpers::prop_key_name(&normalized_key));
        // A private brand check is answered by the object that was asked, never
        // by a Proxy's target (see `proxy_has_forward_in_flight`).
        if matches!(&key, PropKey::Name(n) if crate::vm::helpers::is_private_key(n))
            && self.proxy_has_forward_in_flight()
        {
            return Ok(Ok(false));
        }
        // A BigInt value is a heap object in this engine (`bigint_digits`) but
        // a PRIMITIVE in ECMAScript, so `in` must reject it: ES §13.10.1 step 5
        // requires an Object on the right, and node throws
        // `Cannot use 'in' operator to search for 'x' in 1` for `"x" in 1n`.
        // The digit string is the value node's message prints.
        if let Some(digits) = crate::vm::helpers::bigint_digits(&self.heap,&obj) {
            let digits=digits.to_string();
            return Err(format!(
                "TypeError: Cannot use 'in' operator to search for '{}' in {}",
                self.message_key_text(&key),
                digits
            ));
        }
        match &obj {
            Value::Object(o) => {
                let mut cur = *o;
                loop {
                    if self.is_module_namespace(cur){
                        cur=self.defer_namespace_trigger(cur,Some(&key))?;
                    }
                    let (shape_id, flags, nfields, is_class) = {
                        let h = heap_get(&self.heap, cur)?;
                        if DISPATCH && h.flags&crate::runtime::object::PROXY_INSTANCE!=0{return Ok(Err(cur));}
                        // Preserve the effective shape flags, without a
                        // second heap_get for obj_flags on every prototype hop.
                        // The class predicate comes from the SAME resolution:
                        // a class object's `[[Prototype]]` is its superclass
                        // constructor, which this walk has to consult below
                        // when that superclass is a builtin.
                        let (flags,is_class)=match self.heap.get_shape(h.shape_id){
                            Some(shape)=>(shape.flags,shape.name.as_bytes()==b"Class"),
                            None=>(0,false),
                        };
                        (h.shape_id, flags, h.fields.len(), is_class)
                    };
                    if self.is_module_namespace(cur){
                        let name=crate::vm::helpers::prop_key_name(&key);
                        return Ok(Ok(self.heap.get_shape(shape_id).is_some_and(|s|s.field_names.contains(&name))));
                    }
                    if self.string_exotic_own(cur,&key).is_some(){return Ok(Ok(true));}
                    if self.heap.get_shape(shape_id).is_some_and(|s|crate::vm::helpers::is_typed_array_name(&s.name)){
                        if let PropKey::Name(n)=&key{
                            if self.heap.array_named_property(cur,n).is_some(){return Ok(Ok(true));}
                            if let Some(i)=crate::runtime::property_key::canonical_numeric_index(n){
                                return Ok(Ok(crate::runtime::property_key::valid_integer_index(i,self.ta_length(cur)).is_some()));
                            }
                            if matches!(n.as_str(),"length"|"byteLength"|"byteOffset"|"buffer"|"BYTES_PER_ELEMENT"|"constructor"){return Ok(Ok(true));}
                        }
                    }
                    if flags & crate::vm::helpers::FLAG_ARRAY != 0 {
                        if let PropKey::Name(n) = &key {
                            if self.heap.array_named_property(cur,n).is_some(){return Ok(Ok(true));}

                            if n == "length" {
                                return Ok(Ok(true));
                            }
                            if let Some(i) = crate::vm::helpers::canonical_array_index(n) {
                                if self.heap.indexed_accessor(cur,i as usize).is_some(){return Ok(Ok(true));}

                                if i >= 0 && (i as usize) < nfields {
                                    // Front-gap arrays: the logical index is
                                    // `i + head` in the backing store.
                                    let slot = {
                                        let h = heap_get(&self.heap, cur)?;
                                        let head = crate::runtime::object::array_head(h);
                                        h.fields.get(i as usize + head).cloned()
                                    };
                                    if let Some(v) = slot {
                                        if !matches!(v, Value::TdzSentinel) {
                                            return Ok(Ok(true));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Borrowed, not cloned: `in` only looks for the slot.
                    if let (PropKey::Name(n), Some(shape)) =
                        (&key, self.heap.get_shape(shape_id))
                    {
                        // A dense index object's own properties are exactly
                        // the canonical indices 0..k.
                        if let Some(k)=index_shape_count(shape){
                            if crate::runtime::property_key::canonical_index(n).is_some_and(|i|i<k){
                                return Ok(Ok(true));
                            }
                        }
                        if shape.field_names.iter().any(|f| f == n) {
                            return Ok(Ok(true));
                        }
                        // accessor slots («get»<n> / «set»<n>) also make the
                        // property present for `in` (node: `"x" in {get x(){}}` → true)
                        if shape
                            .field_names
                            .iter()
                            .any(|f| slot_matches(f, GETTER_PREFIX, n) || slot_matches(f, SETTER_PREFIX, n))
                        {
                            return Ok(Ok(true));
                        }
                    }
                    match proto_of(heap_get(&self.heap, cur)?) {
                        Some(p) => {
                            // A class object's [[Prototype]] IS its superclass
                            // constructor, and a BUILTIN superclass is a
                            // callable `Value` the heap prototype link cannot
                            // express (`vm_new_class` leaves the link at
                            // %Function.prototype% and records the real
                            // superclass in the «super» slot). Its own static
                            // properties are reachable only through that slot,
                            // so `Symbol.species in (class A extends Array {})`
                            // is true and `"from" in A` follows %Array%.
                            if is_class {
                                if let Some(sup@Value::BuiltinMethod{..})=
                                    heap_get(&self.heap, cur)?.fields.get(2).cloned(){
                                    let sup_key=crate::vm::helpers::prop_key_value(&key);
                                    match self.vm_has_prop_walk::<DISPATCH>(sup,&sup_key)?{
                                        // No native constructor is a Proxy, so
                                        // this cannot be a trap answer, but it
                                        // is propagated unchanged rather than
                                        // guessed at.
                                        Err(trap)=>return Ok(Err(trap)),
                                        Ok(true)=>return Ok(Ok(true)),
                                        Ok(false)=>{}
                                    }
                                }
                            }
                            cur = p
                        }
                        None => return Ok(Ok(false)),
                    }
                }
            }
            Value::Null | Value::Undefined => Err(format!(
                "TypeError: Cannot use 'in' operator to search for '{}' in {}",
                self.message_key_text(&key),
                if matches!(obj, Value::Null) { "null" } else { "undefined" }
            )),
            _ => {
                // A native FUNCTION value is a real function object even
                // though it is represented by a call tag: it owns `length` and
                // `name` (and `prototype` when it is a constructor) and
                // inherits the rest of %Function.prototype% — `call`, `apply`,
                // `bind`, `toString`, `constructor`, `caller`, `arguments`,
                // `@@hasInstance` and, through it, %Object.prototype%. node:
                // `"name" in parseInt` and `"call" in parseInt` are true,
                // `"prototype" in parseInt` is false.
                //
                // Everything else that reaches this arm is a PRIMITIVE — a
                // Number, String, Boolean or Symbol — and `in` requires an
                // Object on the right (ES §13.10.1 step 5), so node throws
                // `TypeError: Cannot use 'in' operator to search for 'x' in 1`.
                // A String is no exception: `ToObject("abc")` exists, but the
                // operator never calls it, so `"x" in "abc"` throws in node
                // (and in this engine's reference interpreter). Answering
                // `false` there was a WRONG-KIND result.
                if let Value::BuiltinMethod{method,..}=&obj {
                    // A concrete typed-array constructor owns no `@@species`,
                    // `from` or `of`; it inherits them from the abstract
                    // `%TypedArray%` (ES 23.2.3.1–23.2.3.3), whose own
                    // properties are exactly `length`, `name`, `prototype`,
                    // `from`, `of` and the `@@species` accessor. `in` must see
                    // that inheritance too: `Symbol.species in Uint8Array`,
                    // `"from" in Uint8Array` and `"of" in Uint8Array` are true
                    // in node (and in this engine's reference interpreter),
                    // which is how `vm_get_prop` already answers those reads.
                    if crate::vm::helpers::is_typed_array_name(method) {
                        if let PropKey::Name(n) = &key {
                            if matches!(n.as_str(), "from" | "of") {
                                return Ok(Ok(true));
                            }
                            if n.starts_with("@@symbol:")
                                && n[9..].parse::<u64>().ok()
                                    == crate::runtime::symbol::well_known_symbol("species") {
                                return Ok(Ok(true));
                            }
                        }
                    }
                    if builtin_fn_name_is_some(method) {
                        if let PropKey::Name(n)=&key {
                            // Own `length`/`name`: exactly the metadata
                            // `vm_get_prop` serves for a native function (so
                            // `delete Function.prototype.name` cannot make
                            // `"name" in parseInt` false).
                            if matches!(n.as_str(),"length"|"name")
                                && (crate::runtime::temporal::function_metadata(method).is_some()
                                    || (builtin_fn_name_is_some(method)
                                        && builtin_fn_length(method).is_some())) {
                                return Ok(Ok(true));
                            }
                            // Own `prototype`: every constructible native is a
                            // real constructor with a `prototype` object.
                            // %Proxy% is callable and constructible but
                            // deliberately owns none, and %Symbol%/%BigInt%
                            // are the two non-constructible intrinsics that
                            // still expose one.
                            if n=="prototype" {
                                let base = crate::vm::realms::split_realm_builtin(method)
                                    .map_or(method.as_str(),|(_,base)|base);
                                if (crate::vm::ops_classes::is_constructible_builtin(method)
                                        && base!="Proxy")
                                    || matches!(base,"Symbol"|"BigInt") {
                                    return Ok(Ok(true));
                                }
                            }
                        }
                        // Own STATIC properties of a native constructor —
                        // `"assign" in Object`, `"isArray" in Array`,
                        // `"BYTES_PER_ELEMENT" in Uint8Array`, `"isError" in
                        // Error`. Answered from the SAME key table that backs
                        // the constructor's [[OwnPropertyKeys]] and
                        // [[GetOwnProperty]] (`builtin_ctor_own_keys`), so `in`
                        // can never disagree with `Object.keys(Object)` or
                        // `getOwnPropertyDescriptor`. `from`/`of` of a concrete
                        // typed-array constructor are NOT in that table and are
                        // answered above, where the inherited %TypedArray%
                        // statics live.
                        if let (Some(keys), PropKey::Name(n)) =
                            (Self::builtin_ctor_own_keys(method), &key)
                        {
                            if keys.iter().any(|k| *k == n.as_str()) {
                                return Ok(Ok(true));
                            }
                        }
                        // `%Ctor%[@@species]` is a real own accessor on the
                        // constructors that have one (ES 23.1.2.5, 24.1.4.3,
                        // 25.1.4.3, 25.2.4.3, 25.4.4.3). Most of those are
                        // materialised by their native static-storage branch
                        // above; `%SharedArrayBuffer%` has none, so consult the
                        // table that names them.
                        if Self::builtin_ctor_has_species(method)
                            && matches!(&key, PropKey::Name(n) if n.starts_with("@@symbol:")
                                && n[9..].parse::<u64>().ok()
                                    == crate::runtime::symbol::well_known_symbol("species"))
                        {
                            return Ok(Ok(true));
                        }
                        // Inherited properties: walk the real %Function.prototype%
                        // (whose own shape carries call/apply/bind/toString/
                        // constructor/caller/arguments/@@hasInstance and whose
                        // [[Prototype]] is %Object.prototype%), so deletions and
                        // user mutations of the intrinsic are observed too.
                        let parent=self.builtin_proto_for("Function");
                        // The walk takes a guest Value, not the local PropKey.
                        let parent_key=crate::vm::helpers::prop_key_value(&key);
                        return Ok(self.vm_has_prop_walk::<DISPATCH>(
                            Value::Object(parent),&parent_key)?);
                    }
                    return Ok(Ok(false));
                }
                // A closure value is a function object as well: it answers the
                // inherited %Function.prototype% names (its heap form is what
                // carries `length`/`name`/`prototype`).
                if matches!(obj,Value::Closure{..}) {
                    let parent=self.builtin_proto_for("Function");
                    let parent_key=crate::vm::helpers::prop_key_value(&key);
                    return Ok(self.vm_has_prop_walk::<DISPATCH>(
                        Value::Object(parent),&parent_key)?);
                }
                Err(format!(
                    "TypeError: Cannot use 'in' operator to search for '{}' in {}",
                    self.message_key_text(&key),
                    self.render_value(&obj)
                ))
            }
        }
    }

    /// `get_proto rd, ro` — [[GetPrototypeOf]]: Object or Null.
    pub fn vm_get_proto(&mut self, obj: Value) -> Result<Value, String> {
        if matches!(obj,Value::BuiltinMethod{..}) {
            // A native function value's [[Prototype]] is the intrinsic table
            // answer unless a guest mutation recorded an override; the checked
            // form is the one `Object.getPrototypeOf` and
            // `Reflect.getPrototypeOf` share.
            return self.vm_object_get_prototype_of(obj);
        }
        match &obj {
            Value::Object(o) => {
                // A class object's [[Prototype]] IS its superclass
                // constructor (ES ClassDefinitionEvaluation sets `ctorParent`
                // to the superclass), and a BUILTIN superclass is a callable
                // Value the heap link cannot express — `vm_new_class` leaves
                // the link at %Function.prototype% and records the real
                // superclass in the «super» slot, which `vm_set_proto` keeps
                // in sync with every retarget. Reading it here is what makes
                // `super.m` inside a STATIC member of `class C extends
                // Uint8Array` resolve on the superclass instead of on
                // %Function.prototype%.
                let h = heap_get(&self.heap, *o)?;
                if proto_of(h).is_none() { return Ok(Value::Null); }
                if crate::vm::helpers::shape_name_of(&self.heap,*o).as_deref()==Some("Class") {
                    if let Some(v@Value::BuiltinMethod{..}) = h.fields.get(2) { return Ok(v.clone()); }
                }
                Ok(match proto_of(h) { Some(p) => Value::Object(p), None => Value::Null })
            }
            Value::BuiltinMethod{..} => Ok(Value::Null), // handled above
            Value::Null | Value::Undefined => {
                Err(Self::require_object_coercible_error())
            }
            _ => Ok(Value::Null), // primitives: wrapper prototype (skeleton: null)
        }
    }

    /// `set_proto ro, rp` — [[SetPrototypeOf]]; proto must be Object or Null.
    ///
    /// Fails with a `TypeError` when the operation is refused, which is what
    /// `Object.setPrototypeOf` and the Annex B `__proto__` setter do. The
    /// `Reflect` spelling needs the boolean instead, so it calls
    /// [`Self::vm_set_proto_checked`] directly.
    pub fn vm_set_proto(&mut self, obj: Value, proto: Value) -> Result<(), String> {
        match self.vm_set_proto_checked(obj, proto)? {
            true => Ok(()),
            false => Err("TypeError: cyclic prototype value or non-extensible target".into()),
        }
    }

    /// ES OrdinarySetPrototypeOf semantics, answer-as-value: `Ok(true)` when
    /// the `[[Prototype]]` now is `proto`, `Ok(false)` when the target REFUSED
    /// (a non-extensible target or a cycle), `Err` for the cases ES raises on
    /// (a nullish target, or a prototype that is neither an Object nor null).
    ///
    /// Both a heap object and a native function value are handled here — one
    /// entry point for every spelling (`Object.setPrototypeOf`,
    /// `Reflect.setPrototypeOf`, `__proto__ =`) so they cannot disagree.
    pub(crate) fn vm_set_proto_checked(&mut self, obj: Value, proto: Value) -> Result<bool, String> {
        match (&obj, &proto) {
            (Value::Object(o), Value::Object(p)) => {
                let h=heap_get(&self.heap,*o)?;
                if proto_of(h)==Some(*p) {return Ok(true);}
                if !crate::runtime::object::is_extensible(h) {return Ok(false);}
                if !crate::runtime::object::ordinary_proto_change_is_acyclic(&self.heap, *o, Some(*p)) {
                    return Ok(false);
                }
                set_proto_link(heap_get_mut(&mut self.heap, *o)?, Some(*p));
                // A class object records its superclass in the «super» slot
                // as well as the heap link, and ES GetSuperConstructor reads
                // the [[Prototype]] — so a retarget to a real object must
                // move the slot too, or `super()` would still construct the
                // old superclass and the accessors would report a stale one.
                if crate::vm::helpers::shape_name_of(&self.heap,*o).as_deref()==Some("Class") {
                    if let Some(s)=heap_get_mut(&mut self.heap,*o)?.fields.get_mut(2) { *s = Value::Object(*p); }
                }
                Ok(true)
            }
            (Value::Object(o), Value::Null) => {
                let h=heap_get(&self.heap,*o)?;
                if proto_of(h).is_none() {return Ok(true);}
                if !crate::runtime::object::is_extensible(h) {return Ok(false);}
                set_proto_link(heap_get_mut(&mut self.heap, *o)?, None);
                // A class object records its superclass in the «super» slot
                // as well as the heap link; ES GetSuperConstructor reads the
                // [[Prototype]], so a null retarget must clear the slot too
                // or `super()` would still construct the old superclass.
                if crate::vm::helpers::shape_name_of(&self.heap,*o).as_deref()==Some("Class") {
                    if let Some(s)=heap_get_mut(&mut self.heap,*o)?.fields.get_mut(2) { *s = Value::Null; }
                }
                Ok(true)
            }
            (Value::Object(o), Value::BuiltinMethod{..}) => {
                // ES SetPrototypeOf only requires the new prototype to be an
                // Object, and a builtin function IS an Object — so
                // `Object.setPrototypeOf(C, parseInt)` must succeed, not
                // refuse. `proto_of` encodes a prototype as a heap index and
                // therefore cannot represent a callable Value. For a CLASS
                // object the superclass constructor already lives in the
                // «super» slot, and that slot is exactly what the property
                // walk and GetSuperConstructor read, so retargeting it is
                // both sufficient and keeps the two views consistent.
                if crate::vm::helpers::shape_name_of(&self.heap,*o).as_deref()!=Some("Class") {
                    // A callable prototype is legal per ES, but only a class
                    // object has a slot that can hold one: `proto_of` encodes
                    // the prototype as a heap index, so an ordinary object
                    // cannot store a native function value as its
                    // [[Prototype]]. Refuse with a CATCHABLE TypeError — never
                    // an internal error, which the driver would report as a
                    // spec-violating process failure (node answers here).
                    return Err(
                        "TypeError: callable prototype cannot be installed on an ordinary object"
                            .into(),
                    );
                }
                if !crate::runtime::object::is_extensible(heap_get(&self.heap,*o)?) {
                    return Ok(false);
                }
                if let Some(s)=heap_get_mut(&mut self.heap,*o)?.fields.get_mut(2) { *s = proto.clone(); }
                Ok(true)
            }
            (Value::BuiltinMethod{..}, _) => {
                // A native function value is an ordinary (extensible) object
                // with a writable [[Prototype]]: `Object.setPrototypeOf(Array,
                // o)` rewrites the link node rewrites, and every read —
                // `Object.getPrototypeOf`, `Reflect.getPrototypeOf`,
                // `Array.__proto__`, `Array.foo` — follows it because they all
                // derive from `vm_object_get_prototype_of`.
                self.builtin_set_proto(&obj,&proto)
            }
            (Value::Object(_), other) => {
                Err(self.proto_type_error(other))
            }
            (Value::Null | Value::Undefined, _) => {
                Err("TypeError: Object.setPrototypeOf called on null or undefined".to_string())
            }
            _ => Ok(true), // primitive receiver: no-op (sloppy),
        }
    }

    /// Own-property **existence** of a plain ordinary object, with no
    /// `PropertyDescriptor` materialisation.
    ///
    /// `[[HasOwnProperty]]` is a yes/no question, but the only implementation
    /// was `vm_object_get_own_property_descriptor(…).is_some()`: answering
    /// "does this object own this key" interned a fresh `PropertyDescriptor`
    /// shape (SipHash over its name and two `Vec`s), allocated a four-field
    /// heap object, filled it, and dropped it on the next line. Measured on a
    /// sidecar read that reaches this probe (`Number.zzz` after the guest
    /// created an expando bag, `Array[Symbol.species]`): ~0.6 µs of a 3.1 µs
    /// read, with `malloc`/`cfree`/`create_shape_indexed`/`sip::write` all
    /// attributable to the throw-away descriptor.
    ///
    /// This answers the SAME three own slots the descriptor path answers from
    /// — the data field `n` and the `«get»n` / `«set»n` accessor markers,
    /// resolved by one `shape_own_slot_triple` whose every component is
    /// `Shape::field_slot` (defined to equal `field_names.iter().position()`,
    /// first occurrence, byte-exact compare) — plus the dense-index family.
    ///
    /// ## Fail-closed
    ///
    /// `None` means "not answered here" and the caller runs the unchanged
    /// canonical descriptor path. It declines for every object whose own
    /// properties are not plainly ordinary storage:
    ///
    /// * a Proxy instance (`PROXY_INSTANCE`), a flagged shape (closure,
    ///   arguments, …), a shape with an engine-marker first field (environment
    ///   records, `«prim»` string boxes, `«super»` class slots);
    /// * every exotic shape family — `Array`, the typed arrays, `Arguments`,
    ///   `ModuleNamespace`, `StringObj`, `PropertyDescriptor`, `Temporal.*`;
    /// * an object whose field list is not the shape's field list (partially
    ///   built), and any object carrying a buffer backing or mapped-arguments
    ///   entry.
    ///
    /// A `«get»`/`«set»` slot is an own property (an accessor), so it answers
    /// `true` — exactly as the descriptor path does; a deleted key is gone
    /// from `field_names`, so it answers `false` — exactly as the descriptor
    /// path does.
    fn ordinary_own_prop_exists(&self, o: ObjectRef, n: &str) -> Option<bool> {
        if crate::vm::helpers::has_prop_key_escape(n) {
            return None;
        }
        if o.0 >= self.heap.object_count() {
            return None;
        }
        let h = self.heap.get(o);
        if h.flags & crate::runtime::object::PROXY_INSTANCE != 0 {
            return None;
        }
        let shape = self.heap.get_shape(h.shape_id)?;
        // A dense index object's own properties are exactly the canonical
        // indices 0..k — the same arm, answering the same predicate, as the
        // descriptor path's `canonical_index_key(..).filter(|i| i < k)`.
        if let Some(k) = index_shape_count(shape) {
            return Some(
                crate::runtime::property_key::canonical_index(n).is_some_and(|i| i < k),
            );
        }
        let name_bytes = shape.name.as_bytes();
        let ordinary = match name_bytes.first().copied() {
            Some(b'O') => name_bytes.len() == 6 && name_bytes == b"Object",
            Some(b's') => name_bytes.len() >= 6 && name_bytes.starts_with(b"shape+"),
            _ => false,
        };
        if !ordinary || shape.flags != 0 {
            return None;
        }
        if h.fields.len() != shape.field_names.len() {
            return None;
        }
        // A plain ordinary shape with no field at all owns no key: answer it
        // here rather than walking the canonical descriptor path.
        if shape.field_names.is_empty() {
            return Some(false);
        }
        // An environment record stores bindings as plain data fields, but its
        // first field is an engine marker and its key space is the scope, not
        // an ordinary property store: decline so the canonical walk decides.
        if shape.field_names[0].starts_with('«') {
            return None;
        }
        if self.buffers.get(o.0).is_some() || self.heap.arguments_map(o).is_some() {
            return None;
        }
        let (data, getter, setter) = shape_own_slot_triple(shape, n);
        Some(data.is_some() || getter.is_some() || setter.is_some())
    }

    /// Own-property enumerability of a plain ordinary object, allocation-free.
    ///
    /// The descriptor path answers this from `property_attrs` keyed on the
    /// plain name for BOTH storage forms (data slot and `«get»`/`«set»`
    /// accessor pair), defaulting to `true`; this reads that same row. The one
    /// caller-visible exception is the global environment object, whose
    /// standard function bindings are recorded non-enumerable by rule rather
    /// than by a row — that object is declined by the caller.
    fn ordinary_own_enumerable(&self, o: ObjectRef, n: &str) -> bool {
        self.property_attrs
            .get(&crate::vm::fast_hash::attr_key(o.0, n))
            .map(|a| a.1)
            .unwrap_or(true)
    }

    /// `[[HasOwnProperty]](obj, key)` — `Object.hasOwn`, `Reflect.has`,
    /// `in`, and every internal "does this store own the key" probe.
    ///
    /// Guard recipe: GuardNotNull → GuardShape → GuardOwnProperty. An ordinary
    /// object answers from [`Self::ordinary_own_prop_exists`] without any
    /// allocation; every other receiver (a `BuiltinMethod`'s virtual statics, a
    /// string exotic, a typed array, a module namespace, a Proxy — whose
    /// `getOwnPropertyDescriptor` trap MUST run) runs the unchanged canonical
    /// `[[GetOwnProperty]]`.
    pub(crate) fn vm_has_own_prop(
        &mut self, obj: Value, key: Value
    ) -> Result<bool, String> {
        if let (Value::Object(o), Value::String(s)) = (&obj, &key) {
            if let Some(exists) = self.ordinary_own_prop_exists(*o, s.as_str()) {
                return Ok(exists);
            }
        }
        let desc = self.vm_object_get_own_property_descriptor(obj, key)?;
        Ok(!matches!(desc, Value::Undefined))
    }

    /// [`Self::vm_has_own_prop`] for a heap object and a borrowed key name —
    /// the call shape of the sidecar/expando probes, which used to build a
    /// `String` (and then a `Value::String`) purely to run the existence test.
    pub(crate) fn vm_has_own_prop_name(
        &mut self, o: ObjectRef, name: &str,
    ) -> Result<bool, String> {
        if let Some(exists) = self.ordinary_own_prop_exists(o, name) {
            return Ok(exists);
        }
        self.vm_has_own_prop(Value::Object(o), crate::vm::helpers::key_storage_value(name))
    }

    pub(crate) fn vm_prop_is_enumerable(
        &mut self, obj: Value, key: Value
    ) -> Result<bool, String> {
        if let (Value::Object(o), Value::String(s)) = (&obj, &key) {
            let o = *o;
            if let Some(exists) = self.ordinary_own_prop_exists(o, s.as_str()) {
                // The global environment object's standard function bindings
                // are non-enumerable by rule, not by an attribute row, so it
                // always takes the descriptor path.
                let is_global = matches!(&self.global_env, Some(Value::Object(g)) if *g == o);
                if !is_global {
                    return Ok(exists && self.ordinary_own_enumerable(o, s.as_str()));
                }
            }
        }
        let desc = self.vm_object_get_own_property_descriptor(obj, key)?;
        if matches!(desc, Value::Undefined) {
            return Ok(false);
        }
        let value = self.vm_get_prop(desc, Value::String("enumerable".into()))?;
        Ok(matches!(value, Value::Bool(true)))
    }

    /// The interned `PropertyDescriptor` shape for a descriptor field layout.
    ///
    /// `create_shape` re-digests the shape name, the four field names and four
    /// `Type`s and probes the intern index for every descriptor it
    /// materialises, and the descriptor path runs several times per copied
    /// key. The id is cached per thread and re-validated against the LIVE
    /// shape before reuse, so a heap that restarts shape ids can only cost a
    /// re-intern. A four-field shape is far below `SHAPE_RETIRE_MIN_FIELDS`,
    /// so it is never retired (and therefore never renamed) under us.
    pub(crate) fn descriptor_shape(&mut self, accessor: bool) -> u32 {
        let fields = if accessor {
            &ACCESSOR_DESCRIPTOR_FIELDS
        } else {
            &DATA_DESCRIPTOR_FIELDS
        };
        let cached = if accessor {
            ACCESSOR_DESCRIPTOR_SHAPE.with(|c| c.get())
        } else {
            DATA_DESCRIPTOR_SHAPE.with(|c| c.get())
        };
        if cached != 0 {
            if let Some(sh) = self.heap.get_shape(cached) {
                if sh.name == "PropertyDescriptor"
                    && sh.flags == 0
                    && sh.field_names.len() == 4
                    && sh.field_names[0] == fields[0]
                    && sh.field_names[1] == fields[1]
                    && sh.field_names[2] == fields[2]
                    && sh.field_names[3] == fields[3]
                {
                    return cached;
                }
            }
        }
        let id = self.heap.create_shape(
            "PropertyDescriptor".into(),
            fields.iter().map(|f| (*f).to_string()).collect(),
            vec![crate::vm::helpers::dynamic_field_type(); 4],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        if accessor {
            ACCESSOR_DESCRIPTOR_SHAPE.with(|c| c.set(id));
        } else {
            DATA_DESCRIPTOR_SHAPE.with(|c| c.set(id));
        }
        id
    }

    /// `[[GetOwnProperty]]` for a plain ordinary object's own DATA property,
    /// answered without walking the canonical descriptor route.
    ///
    /// The canonical route clones the key twice, probes the native sidecars,
    /// resolves three marker slots and interns a `PropertyDescriptor` shape
    /// for a question whose answer is one field slot, one attribute row and a
    /// four-slot object. `Object.assign` asks it once per copied key and a
    /// `Reflect.set` on an existing slot asks it twice more, so the interning
    /// and the throw-away allocation dominated the copy.
    ///
    /// Fail-closed exactly like [`Self::ordinary_own_prop_exists`]: `None`
    /// means "not answered here" and the caller runs the unchanged canonical
    /// path. It declines for a key with an engine escape, a Proxy instance, a
    /// flagged shape, a dense index shape, an engine-marker first field, a
    /// partially built field list, a buffer-backed or mapped-arguments object,
    /// every exotic shape family (`Array`, typed arrays, `Arguments`,
    /// `ModuleNamespace`, the boxed primitives, `Temporal.*`), the global
    /// environment object (whose standard function bindings are non-enumerable
    /// by rule, not by an attribute row) and any key with a `«get»`/`«set»`
    /// marker (an accessor descriptor).
    ///
    /// A key this object does not own is answered `undefined` here: every
    /// remaining arm of the canonical route is exotic, so a plainly ordinary
    /// shape can only reach its final `Ok(Value::Undefined)`. That is the arm
    /// `Reflect.set` asks three times per copied key — twice on the target and
    /// once per prototype hop — while `Object.assign` is copying.
    fn ordinary_own_data_descriptor(
        &mut self,
        o: ObjectRef,
        n: &str,
    ) -> Result<Option<Value>, String> {
        if crate::vm::helpers::has_prop_key_escape(n) {
            return Ok(None);
        }
        if o.0 >= self.heap.object_count() {
            return Ok(None);
        }
        let (value, attrs) = {
            let h = self.heap.get(o);
            if h.flags & crate::runtime::object::PROXY_INSTANCE != 0 {
                return Ok(None);
            }
            let Some(shape) = self.heap.get_shape(h.shape_id) else {
                return Ok(None);
            };
            let name = shape.name.as_str();
            if shape.flags != 0
                || index_shape_count(shape).is_some()
                || name == "Array"
                || name == "Arguments"
                || name == "ModuleNamespace"
                || name.starts_with("Temporal.")
                || matches!(name, "StringObj" | "NumberObj" | "BooleanObj" | "SymbolObj")
                || crate::vm::helpers::is_typed_array_name(name)
            {
                return Ok(None);
            }
            if h.fields.len() != shape.field_names.len() {
                return Ok(None);
            }
            if self.buffers.get(o.0).is_some() || self.heap.arguments_map(o).is_some() {
                return Ok(None);
            }
            if matches!(&self.global_env, Some(Value::Object(g)) if *g == o) {
                return Ok(None);
            }
            // The accessor markers are the only field names that begin with
            // `«`, so a shape whose field names carry none cannot own one: skip both
            // marker probes.
            if shape.field_names.iter().any(|f| f.starts_with('«'))
                && (shape_marker_slot(shape, ACCESSOR_GET_MARKER, n).is_some()
                    || shape_marker_slot(shape, ACCESSOR_SET_MARKER, n).is_some())
            {
                return Ok(None);
            }
            let Some(idx) = shape.field_slot(n) else {
                return Ok(Some(Value::Undefined));
            };
            let value = h.fields[idx].clone();
            let attrs = self
                .property_attrs
                .get(&crate::vm::fast_hash::attr_key(o.0, n))
                .copied()
                .unwrap_or((true, true, true));
            (value, attrs)
        };
        let ds = self.descriptor_shape(false);
        let r = self.heap.allocate(ds, 4);
        {
            let d = heap_get_mut(&mut self.heap, r)?;
            d.fields[0] = value;
            d.fields[1] = Value::Bool(attrs.0);
            d.fields[2] = Value::Bool(attrs.1);
            d.fields[3] = Value::Bool(attrs.2);
        }
        Ok(Some(Value::Object(r)))
    }

    pub fn vm_object_get_own_property_descriptor(
        &mut self,
        obj: Value,
        prop: Value,
    ) -> Result<Value, String> {
        if let (Value::Object(o), Value::String(n)) = (&obj, &prop) {
            if let Some(d) = self.ordinary_own_data_descriptor(*o, n.as_str())? {
                return Ok(d);
            }
        }
        let key = prop_key(&prop)?;
        if let Some(o)=self.native_static_storage(&obj,&key)?{
            return self.vm_object_get_own_property_descriptor(Value::Object(o),
                crate::vm::helpers::prop_key_value(&key));
        }
        // An array-index key is the canonical string key for ordinary
        // objects (`Object.getOwnPropertyDescriptor(o, 1)` describes "1").
        let key = PropKey::Name(crate::vm::helpers::prop_key_name(&key));
        if matches!(obj,Value::String(_)|Value::Utf16String(_)){
            if let Some(d)=crate::runtime::string::string_exotic_descriptor(&obj,&crate::vm::helpers::prop_key_name(&key)){
                let ds=self.heap.create_shape("PropertyDescriptor".into(),vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],
                    vec![crate::vm::helpers::dynamic_field_type();4],0,crate::ir::types::ElemKind::PackedObject);
                let r=self.heap.allocate(ds,4);
                heap_get_mut(&mut self.heap,r)?.fields=vec![d.value.unwrap_or(Value::Undefined),Value::Bool(false),Value::Bool(d.enumerable.unwrap_or(false)),Value::Bool(false)];
                return Ok(Value::Object(r));
            }
        }
        if let Value::BuiltinMethod { method, .. }=&obj {
            if let PropKey::Name(k)=&key {
                if method=="Object" && Self::object_static_key(k){
                    let o=self.object_static_properties()?;
                    return self.vm_object_get_own_property_descriptor(Value::Object(o),crate::vm::helpers::key_storage_value(k));
                }

                if self.temporal_builtin_deleted.contains(&(method.clone(),k.clone())) {
                    return Ok(Value::Undefined);
                }
                if method=="Reflect" && (reflect_method(k)||k==&format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").unwrap())){
                    let tag=!reflect_method(k);
                    let ds=self.heap.create_shape("PropertyDescriptor".into(),
                        vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],
                        vec![crate::vm::helpers::dynamic_field_type();4],0,crate::ir::types::ElemKind::PackedObject);
                    let r=self.heap.allocate(ds,4);
                    let value=if tag{Value::String("Reflect".into())}else{Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("Reflect.{k}")}};
                    heap_get_mut(&mut self.heap,r)?.fields=vec![value,Value::Bool(!tag),Value::Bool(false),Value::Bool(true)];
                    return Ok(Value::Object(r));
                }
                if method=="Uint8Array"&&matches!(k.as_str(),"fromBase64"|"fromHex"){
                    let ds=self.heap.create_shape("PropertyDescriptor".into(),vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],
                        vec![crate::vm::helpers::dynamic_field_type();4],0,crate::ir::types::ElemKind::PackedObject);
                    let r=self.heap.allocate(ds,4);
                    heap_get_mut(&mut self.heap,r)?.fields=vec![Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("Uint8Array.{k}")},Value::Bool(true),Value::Bool(false),Value::Bool(true)];
                    return Ok(Value::Object(r));
                }
                if crate::vm::helpers::is_typed_array_name(method)&&k=="BYTES_PER_ELEMENT"{
                    let ds=self.heap.create_shape("PropertyDescriptor".into(),
                        vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],
                        vec![crate::vm::helpers::dynamic_field_type();4],0,crate::ir::types::ElemKind::PackedObject);
                    let r=self.heap.allocate(ds,4);
                    heap_get_mut(&mut self.heap,r)?.fields=vec![Value::Int(crate::vm::helpers::typed_array_bpe(method) as i32),Value::Bool(false),Value::Bool(false),Value::Bool(false)];
                    return Ok(Value::Object(r));
                }
                // Number's own numeric constants are real read-only,
                // non-enumerable, non-configurable properties (ES 21.1.2).
                if method=="Number" && matches!(k.as_str(),
                    "EPSILON"|"MAX_VALUE"|"MIN_VALUE"|"MAX_SAFE_INTEGER"|"MIN_SAFE_INTEGER"
                    |"NaN"|"POSITIVE_INFINITY"|"NEGATIVE_INFINITY")
                {
                    let value=self.vm_get_prop(obj.clone(), Value::String(k.clone().into()))?;
                    let ds=self.heap.create_shape("PropertyDescriptor".into(),
                        vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],
                        vec![crate::vm::helpers::dynamic_field_type();4],
                        0,crate::ir::types::ElemKind::PackedObject);
                    let d=self.heap.allocate(ds,4);
                    heap_get_mut(&mut self.heap,d)?.fields=vec![
                        value,Value::Bool(false),Value::Bool(false),Value::Bool(false)
                    ];
                    return Ok(Value::Object(d));
                }
                // Temporal constructors expose a non-writable, non-enumerable,
                // non-configurable own `prototype` data property, just like
                // other intrinsic constructors. The ordinary property getter
                // already materializes the exact realm-local prototype; use
                // that same identity rather than creating a fresh object.
                if k=="prototype" && matches!(method.as_str(),
                    "Temporal.Duration"|"Temporal.PlainDate"|"Temporal.PlainTime"|
                    "Temporal.PlainDateTime"|"Temporal.PlainYearMonth"|
                    "Temporal.PlainMonthDay"|"Temporal.Instant"|"Temporal.ZonedDateTime") {
                    let prototype=self.vm_get_prop(obj.clone(),Value::String("prototype".into()))?;
                    let ds=self.heap.create_shape("PropertyDescriptor".into(),
                        vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],
                        vec![crate::vm::helpers::dynamic_field_type();4],0,
                        crate::ir::types::ElemKind::PackedObject);
                    let desc=self.heap.allocate(ds,4);
                    heap_get_mut(&mut self.heap,desc)?.fields=vec![prototype,Value::Bool(false),Value::Bool(false),Value::Bool(false)];
                    return Ok(Value::Object(desc));
                }
                // Constructor `.prototype` is an own frozen data property,
                // not merely a virtual lookup. Report the same cached
                // prototype identity as `Constructor.prototype`.
                if k=="prototype" && (matches!(method.as_str(),
                    "Object"|"Function"|"Array"|"String"|"Boolean"|"Number"|
                    "Symbol"|"BigInt"|"RegExp"|"Map"|"Set"|"WeakMap"|
                    "WeakSet"|"Promise"|"ArrayBuffer"|"SharedArrayBuffer"|
                    "GeneratorFunction"|"AsyncFunction"|"AsyncGeneratorFunction"|
                    "DataView"|"Error"|"EvalError"|"RangeError"|
                    "ReferenceError"|"SyntaxError"|"TypeError"|"URIError")
                    || crate::vm::helpers::is_typed_array_name(method)) {
                    let p=if method=="Object"{self.object_prototype()}
                        else{self.builtin_proto_for(method)};
                    let ds=self.heap.create_shape("PropertyDescriptor".into(),
                        vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],
                        vec![crate::vm::helpers::dynamic_field_type();4],
                        0,crate::ir::types::ElemKind::PackedObject);
                    let desc=self.heap.allocate(ds,4);
                    heap_get_mut(&mut self.heap,desc)?.fields=vec![
                        Value::Object(p),Value::Bool(false),Value::Bool(false),Value::Bool(false)
                    ];
                    return Ok(Value::Object(desc));
                }
                if matches!(method.as_str(),"Iterator"|"Map"|"Set"|"WeakMap"|"WeakSet")&&k=="prototype"{
                    let proto=self.builtin_proto_for(method);
                    let ds=self.heap.create_shape("PropertyDescriptor".into(),
                        vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],
                        vec![crate::vm::helpers::dynamic_field_type();4],0,crate::ir::types::ElemKind::PackedObject);
                    let d=self.heap.allocate(ds,4);
                    heap_get_mut(&mut self.heap,d)?.fields=vec![Value::Object(proto),
                        Value::Bool(false),Value::Bool(false),Value::Bool(false)];
                    return Ok(Value::Object(d));
                }
                if method=="Iterator"&&matches!(k.as_str(),"from"|"concat"|"zip"|"zipKeyed"){
                    let shape=self.heap.create_shape("PropertyDescriptor".into(),
                        vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],
                        vec![crate::vm::helpers::dynamic_field_type();4],0,
                        crate::ir::types::ElemKind::PackedObject);
                    let d=self.heap.allocate(shape,4);
                    heap_get_mut(&mut self.heap,d)?.fields=vec![
                        Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("Iterator.{k}")},
                        Value::Bool(true),Value::Bool(false),Value::Bool(true)];
                    return Ok(Value::Object(d));
                }
                if method=="Date"&&k=="prototype"{
                    let proto=self.builtin_proto_for("Date");
                    let ds=self.heap.create_shape("PropertyDescriptor".into(),vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],
                        vec![crate::vm::helpers::dynamic_field_type();4],0,crate::ir::types::ElemKind::PackedObject);
                    let desc=self.heap.allocate(ds,4);
                    heap_get_mut(&mut self.heap,desc)?.fields=vec![Value::Object(proto),Value::Bool(false),Value::Bool(false),Value::Bool(false)];
                    return Ok(Value::Object(desc));
                }
                if method=="Date"&&matches!(k.as_str(),"now"|"parse"|"UTC"){
                    let ds=self.heap.create_shape("PropertyDescriptor".into(),
                        vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],
                        vec![crate::vm::helpers::dynamic_field_type();4],0,crate::ir::types::ElemKind::PackedObject);
                    let desc=self.heap.allocate(ds,4);
                    heap_get_mut(&mut self.heap,desc)?.fields=vec![
                        Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("Date.{k}")},
                        Value::Bool(true),Value::Bool(false),Value::Bool(true),
                    ];
                    return Ok(Value::Object(desc));
                }
                if method=="Array"&&matches!(k.as_str(),"from"|"of"|"isArray"){
                    let ds=self.heap.create_shape("PropertyDescriptor".into(),
                        vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],
                        vec![crate::vm::helpers::dynamic_field_type();4],0,crate::ir::types::ElemKind::PackedObject);
                    let r=self.heap.allocate(ds,4);
                    heap_get_mut(&mut self.heap,r)?.fields=vec![Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("Array.{k}")},Value::Bool(true),Value::Bool(false),Value::Bool(true)];
                    return Ok(Value::Object(r));
                }
                if method=="Proxy"&&k=="revocable"{
                    let ds=self.heap.create_shape("PropertyDescriptor".into(),
                        vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],
                        vec![crate::vm::helpers::dynamic_field_type();4],0,crate::ir::types::ElemKind::PackedObject);
                    let r=self.heap.allocate(ds,4);
                    heap_get_mut(&mut self.heap,r)?.fields=vec![Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Proxy.revocable".into()},Value::Bool(true),Value::Bool(false),Value::Bool(true)];
                    return Ok(Value::Object(r));
                }
                if matches!(k.as_str(),"name"|"length") {
                    if let Some((native_name,native_length))=
                        crate::runtime::temporal::function_metadata(method)
                        .or_else(||collection_function_metadata(method))
                        .or_else(||crate::vm::intl_support::intl_function_metadata(method)
                            .map(|(name,length)|(name,length as u32)))
                        .or_else(|| {
                            // Every recognized builtin function has own name/length
                            // descriptors, even when it is not an Object/Reflect method.
                            let arity=builtin_fn_length(method)?;
                            Some((builtin_fn_name(method)?,arity as u32))
                        })
                    {
                        let desc_shape=self.heap.create_shape(
                            "PropertyDescriptor".into(),
                            vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],
                            vec![crate::vm::helpers::dynamic_field_type();4],0,
                            crate::ir::types::ElemKind::PackedObject,
                        );
                        let desc=self.heap.allocate(desc_shape,4);
                        let h=heap_get_mut(&mut self.heap,desc)?;
                        h.fields[0]=if k=="name" {Value::String(native_name.into())} else {Value::Number(native_length as f64)};
                        h.fields[1]=Value::Bool(false);
                        h.fields[2]=Value::Bool(false);
                        h.fields[3]=Value::Bool(true);
                        return Ok(Value::Object(desc));
                    }
                }
            }
        }
        match &obj {
            Value::Object(o) => {
                let o = *o;
                if self.is_module_namespace(o){
                    let Some(value)=self.module_namespace_value(o,&key)? else{return Ok(Value::Undefined);};
                    let tag=crate::vm::helpers::prop_key_name(&key).starts_with("@@symbol:");
                    let ds=self.heap.create_shape("PropertyDescriptor".into(),vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],vec![crate::vm::helpers::dynamic_field_type();4],0,crate::ir::types::ElemKind::PackedObject);
                    let r=self.heap.allocate(ds,4);
                    heap_get_mut(&mut self.heap,r)?.fields=vec![value,Value::Bool(!tag),Value::Bool(!tag),Value::Bool(false)];
                    return Ok(Value::Object(r));
                }
                if let Some(d)=self.string_exotic_own(o,&key){
                    let ds=self.heap.create_shape("PropertyDescriptor".into(),vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],
                        vec![crate::vm::helpers::dynamic_field_type();4],0,crate::ir::types::ElemKind::PackedObject);
                    let r=self.heap.allocate(ds,4);
                    heap_get_mut(&mut self.heap,r)?.fields=vec![d.value.unwrap_or(Value::Undefined),Value::Bool(false),Value::Bool(d.enumerable.unwrap_or(false)),Value::Bool(false)];
                    return Ok(Value::Object(r));
                }
                let shape_id = heap_get(&self.heap, o)?.shape_id;
                // A dense index object's own properties are exactly the
                // canonical indices 0..k, all default data properties.
                if let Some(k)=self.heap.get_shape(shape_id).and_then(|s|index_shape_count(s)){
                    if let Some(i)=Self::canonical_index_key(&key).filter(|&i|i<k){
                        let v=heap_get(&self.heap,o)?.fields[i].clone();
                        // A recorded attribute (freeze/seal/defineProperty)
                        // overrides the default descriptor.
                        let (w,e,c)=if let PropKey::Name(n)=&key{
                            self.property_attrs.get(&crate::vm::fast_hash::attr_key(o.0, n))
                                .copied().unwrap_or((true,true,true))
                        }else{(true,true,true)};
                        let ds=self.heap.create_shape("PropertyDescriptor".into(),
                            vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],
                            vec![crate::vm::helpers::dynamic_field_type();4],0,
                            crate::ir::types::ElemKind::PackedObject);
                        let r=self.heap.allocate(ds,4);
                        heap_get_mut(&mut self.heap,r)?.fields=
                            vec![v,Value::Bool(w),Value::Bool(e),Value::Bool(c)];
                        return Ok(Value::Object(r));
                    }
                    return Ok(Value::Undefined);
                }
                let shape = self
                    .heap
                    .get_shape(shape_id)
                    .ok_or_else(|| format!("shape {} not found", shape_id))?;
                if let PropKey::Name(n) = &key {
                    if (shape.name=="Array" && shape.field_names.is_empty())||crate::vm::helpers::is_typed_array_name(&shape.name) {
                        let d=if crate::vm::helpers::is_typed_array_name(&shape.name){
                            if let Some(i)=crate::runtime::property_key::canonical_numeric_index(n){
                                if let Some(i)=crate::runtime::property_key::valid_integer_index(i,self.ta_length(o)){
                                    Some(crate::runtime::object::PropertyDesc{value:Some(self.ta_get_elem(o,i)?),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()})
                                }else{None}
                            }else{self.heap.array_named_property(o,n).cloned()}
                        }else{self.dense_array_current(o,n)?};
                        let Some(d)=d else{return Ok(Value::Undefined);};
                        let (names,v0,v1)=if d.accessor(){
                            (vec!["get".into(),"set".into(),"enumerable".into(),"configurable".into()],
                             d.get.unwrap_or(Value::Undefined),d.set.unwrap_or(Value::Undefined))
                        }else{
                            (vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()],
                             d.value.unwrap_or(Value::Undefined),Value::Bool(d.writable.unwrap_or(false)))
                        };
                        let ds=self.heap.create_shape("PropertyDescriptor".into(),names,
                            vec![crate::vm::helpers::dynamic_field_type();4],0,crate::ir::types::ElemKind::PackedObject);
                        let r=self.heap.allocate(ds,4);
                        heap_get_mut(&mut self.heap,r)?.fields=vec![v0,v1,
                            Value::Bool(d.enumerable.unwrap_or(false)),Value::Bool(d.configurable.unwrap_or(false))];
                        return Ok(Value::Object(r));
                    }
                    // Virtualize only Temporal properties that do NOT
                    // exist as real own slots. Materialized prototype methods
                    // must report their exact stored identity and descriptor
                    // attributes (otherwise d.value !== p.toString).
                    //
                    // The three own slots this arm can answer from — the data
                    // field `n` and the two accessor markers — are resolved
                    // ONCE, without allocating: the former predicate built
                    // `format!("«get»{n}")` and `format!("«set»{n}")` for EVERY
                    // COMPARED FIELD, so describing the i-th key of a k-field
                    // object cost ~2i heap allocations and the whole
                    // `Object.assign` copy of a 400-key source paid ~800
                    // allocations per key (measured: 9.9 % of the run in
                    // `malloc` under `format_inner`). One resolution now
                    // answers the Temporal gate, the accessor arm and the data
                    // arm, and each slot is `Shape::field_slot`'s answer, which
                    // is defined to equal `field_names.iter().position()`.
                    let (data_slot, getter_slot, setter_slot) = shape_own_slot_triple(shape, n);
                    if data_slot.is_none() && getter_slot.is_none() && setter_slot.is_none() {
                    if let Some(typ)=shape.name.strip_prefix("Temporal.")
                        .and_then(|s|s.strip_suffix("Prototype"))
                    {
                        if let Some(getter)=crate::runtime::temporal::prototype_field_kind(typ,n) {
                            let fields=if getter {
                                vec!["get".into(),"set".into(),"enumerable".into(),"configurable".into()]
                            } else {
                                vec!["value".into(),"writable".into(),"enumerable".into(),"configurable".into()]
                            };
                            let native=Value::BuiltinMethod{
                                receiver:Box::new(if getter {Value::Null}else{Value::Object(o)}),
                                method:if getter {format!("TemporalGetter.{typ}.{n}")}else{format!("Temporal.{typ}.{n}")},
                            };
                            let ds=self.heap.create_shape(
                                "PropertyDescriptor".into(),fields,
                                vec![crate::vm::helpers::dynamic_field_type();4],0,
                                crate::ir::types::ElemKind::PackedObject,
                            );
                            let desc=self.heap.allocate(ds,4);
                            let value=heap_get_mut(&mut self.heap,desc)?;
                            value.fields[0]=native;
                            value.fields[1]=if getter {Value::Undefined}else{Value::Bool(true)};
                            value.fields[2]=Value::Bool(false);
                            value.fields[3]=Value::Bool(true);
                            return Ok(Value::Object(desc));
                        }
                    }
                    }
                    // Accessor slots first: a `«get»<n>`/`«set»<n>` pair is an
                    // accessor property even when no plain data field `n`
                    // exists (class accessors install only the slots).
                    let gi = getter_slot;
                    let si = setter_slot;
                    if gi.is_some() || si.is_some() {
                        let getter = match gi {
                            Some(i) => h_get_field(&self.heap, o, i)?,
                            None => Value::Undefined,
                        };
                        let setter = match si {
                            Some(i) => h_get_field(&self.heap, o, i)?,
                            None => Value::Undefined,
                        };
                        let desc_shape = self.descriptor_shape(true);
                        let desc_obj = self.heap.allocate(desc_shape, 4);
                        {
                            // Enumerability: a class accessor records
                            // {enumerable: false} (the `«cget»` marker), an
                            // object-literal accessor records nothing and is
                            // enumerable, and `Object.defineProperty` records
                            // its descriptor's flags.
                            // Borrowed key: the descriptor side table answers
                            // the same `(object, key)` pair without building a
                            // temporary `String` on every accessor descriptor
                            // read, and a proven absence is answered from its
                            // negative memo.
                            let enumerable = self
                                .property_attrs
                                .get(&crate::vm::fast_hash::attr_key(o.0, &n))
                                .map(|a| a.1)
                                .unwrap_or(true);
                            let configurable = self
                                .property_attrs
                                .get(&crate::vm::fast_hash::attr_key(o.0, &n))
                                .map(|a| a.2)
                                .unwrap_or(true);
                            let h = heap_get_mut(&mut self.heap, desc_obj)?;
                            h.fields[0] = getter;
                            h.fields[1] = setter;
                            h.fields[2] = Value::Bool(enumerable);
                            h.fields[3] = Value::Bool(configurable);
                        }
                        return Ok(Value::Object(desc_obj));
                    }
                    if let Some(idx) = data_slot {
                        let h = heap_get(&self.heap, o)?;
                        let value = if shape.name == "Arguments" {
                            self.heap.mapped_argument_value(o, n).unwrap_or_else(|| h.fields[idx].clone())
                        } else { h.fields[idx].clone() };
                        // Attributes: methods (the lowerer's `«m»` marker) are
                        // recorded non-enumerable.
                        let is_standard_global_builtin = matches!(
                            self.global_env.as_ref(), Some(Value::Object(global)) if *global == o
                        ) && matches!(
                            &value,
                            Value::BuiltinMethod { method, .. }
                                if method == n && matches!(n.as_str(),
                                    "eval" | "parseInt" | "parseFloat" | "isNaN" | "isFinite"
                                    | "encodeURI" | "encodeURIComponent" | "decodeURI"
                                    | "decodeURIComponent" | "escape" | "unescape"
                                )
                        );
                        let attrs = self
                            .property_attrs
                            .get(&crate::vm::fast_hash::attr_key(o.0, &n))
                            .copied()
                            .unwrap_or(if is_standard_global_builtin {
                                (true, false, true)
                            } else {
                                (true, true, true)
                            });
                        // Build descriptor object: { value, writable, enumerable, configurable }
                        let desc_shape = self.descriptor_shape(false);
                        let desc_obj = self.heap.allocate(desc_shape, 4);
                        {
                            let h = heap_get_mut(&mut self.heap, desc_obj)?;
                            h.fields[0] = value;
                            h.fields[1] = Value::Bool(attrs.0);
                            h.fields[2] = Value::Bool(attrs.1);
                            h.fields[3] = Value::Bool(attrs.2);
                        }
                        return Ok(Value::Object(desc_obj));
                    }
                }
                Ok(Value::Undefined)
            }
            Value::Null | Value::Undefined => Err(Self::require_object_coercible_error()),
            _ => Ok(Value::Undefined), // primitives have no own properties
        }
    }

    /// Materialized ordinary properties, including symbol and accessor slots.
    /// Exotic objects and virtual intrinsics need their own dispatch.
    // These ordinary objects have native internal slots, not exotic
    // property semantics. Keep the brand across public shape changes.
    pub(crate) fn integrity_native_brand(name:&str)->bool{
        matches!(name,"Date"|"Map"|"Set"|"WeakMap"|"WeakSet"|"ArrayBuffer"|"SharedArrayBuffer"|"DataView"|"RegExp")
            || crate::vm::helpers::is_error_ctor(name)
            // Intl instances carry canonical [[Initialized*]] slots in their
            // hidden fields. A public shape change (extra property, delete,
            // defineProperty, freeze) must not erase this native brand.
            // Restrict preservation to the ten genuine Intl constructor
            // shapes; proto-only imitators never acquire their internal slots.
            || crate::vm::intl_support::is_intl_constructor(name)
    }
    fn ordinary_integrity_keys(&self,o:ObjectRef)->Result<Vec<(String,bool)>,String>{
        let h=heap_get(&self.heap,o)?;
        let sh=self.heap.get_shape(h.shape_id).ok_or("missing integrity shape")?;
        if sh.name=="Array" && sh.field_names.is_empty() {
            let mut keys:Vec<_>=h.fields.iter().enumerate()
                .filter(|(i,v)|!matches!(v,Value::TdzSentinel)||self.heap.indexed_accessor(o,*i).is_some())
                .map(|(i,_)|(i.to_string(),self.heap.indexed_accessor(o,i).is_some())).collect();
            keys.push(("length".into(),false));
            if let Some(entries)=self.heap.array_named(o){keys.extend(entries.iter().map(|(k,d)|(k.clone(),d.accessor())));}
            return Ok(keys);
        }
        let closure=sh.flags==crate::vm::helpers::FLAG_CLOSURE;
        // A dense index object's own properties are exactly the canonical
        // indices 0..k, all default data properties: no accessors, no
        // per-key attributes.
        if let Some(k)=index_shape_count(sh){
            return Ok((0..k).map(|i|(i.to_string(),false)).collect());
        }
        let boxed=matches!(sh.name.as_str(),"StringObj"|"NumberObj"|"BooleanObj"|"SymbolObj");
        if (sh.flags!=0 && !closure) || h.fields.len()!=sh.field_names.len()
            || !(closure || boxed || Self::integrity_native_brand(&sh.name) || sh.name=="Object" || sh.name=="Arguments" || sh.name.starts_with("shape+") || sh.name.starts_with("shape-") || sh.name=="PropertyDescriptor" || sh.name=="RawJSON")
            || self.builtin_protos.values().any(|r|*r==o) {
            return Err("TypeError: integrity operation requires exotic object dispatch".into());
        }
        let mut keys:Vec<(String,bool)>=Vec::new();
        // `pos` maps each distinct key to its index in `keys`, so merging a
        // getter/setter pair is O(1) instead of an O(fields) `keys` rescan
        // that made freeze/seal/isFrozen key enumeration O(N^2). It records
        // the first insertion of a key — exactly matching the original
        // `iter().find` (first match) — and the accessor flag is OR-merged
        // into that same entry.
        let mut pos:crate::vm::fast_hash::FxHashMap<String,usize>=crate::vm::fast_hash::FxHashMap::default();
        for slot in &sh.field_names {
            if closure && matches!(slot.as_str(),"fid"|"env"){continue;}
            let (key,accessor)=if let Some(k)=slot.strip_prefix("«get»").or_else(||slot.strip_prefix("«set»")) {
                (k,true)
            } else if let Some(k)=slot.strip_prefix("«m»") {(k,false)}
            else if slot.starts_with('«') || crate::vm::helpers::is_private_key(slot) {continue;}
            else {(slot.as_str(),false)};
            if let Some(&i)=pos.get(key) {keys[i].1|=accessor;}
            else {pos.insert(key.into(),keys.len());keys.push((key.into(),accessor));}
        }
        Ok(keys)
    }

    pub(crate) fn vm_object_integrity(&mut self,obj:Value,op:&str)->Result<Value,String>{
        use crate::runtime::object::{is_extensible,prevent_extensions};
        if matches!(&obj,Value::BuiltinMethod{method,..} if method=="ThrowTypeError"){
            return Ok(match op{"isExtensible"=>Value::Bool(false),"isFrozen"|"isSealed"=>Value::Bool(true),_=>obj});
        }
        let o=match &obj {
            Value::Object(o) if crate::vm::helpers::bigint_digits(&self.heap,&obj).is_none()=>*o,
            Value::BuiltinMethod{..}=>return self.builtin_integrity(obj,op),
            Value::Closure{..}=>return match op {
                "isExtensible"=>Ok(Value::Bool(true)),
                "isSealed"|"isFrozen"=>Ok(Value::Bool(false)),
                _=>Err("TypeError: intrinsic integrity dispatch pending".into()),
            },
            _=>return Ok(match op {
                "isExtensible"=>Value::Bool(false),
                "isSealed"|"isFrozen"=>Value::Bool(true),
                _=>obj,
            }),
        };
        if self.is_module_namespace(o){
            let names=self.own_string_names(o,false)?;
            if matches!(op,"isSealed"|"isFrozen"|"seal"|"freeze"){
                for name in &names{self.module_namespace_value(o,&PropKey::Name(name.clone()))?;}
            }
            return match op{
                "isExtensible"=>Ok(Value::Bool(false)),"isSealed"=>Ok(Value::Bool(true)),
                "isFrozen"=>Ok(Value::Bool(names.is_empty())),
                "freeze" if !names.is_empty()=>Err("TypeError: cannot freeze module namespace".into()),
                _=>Ok(obj)
            };
        }
        let extensible=is_extensible(heap_get(&self.heap,o)?);
        // Queries on still-extensible objects do not need own-key enumeration.
        // Mutating exotic objects remains explicitly unsupported.
        if op=="isExtensible" {return Ok(Value::Bool(extensible));}
        if extensible && matches!(op,"isSealed"|"isFrozen") {return Ok(Value::Bool(false));}
        // A TypedArray is an Integer-Indexed exotic object. Its canonical
        // numeric index properties (the elements) are ALWAYS present,
        // non-configurable and writable, and [[PreventExtensions]] never
        // touches them. So, exactly as node answers:
        //  * preventExtensions only clears [[Extensible]];
        //  * seal clears [[Extensible]] and makes every NAMED own property
        //    non-configurable — it never has to rewrite an element, and it
        //    SUCCEEDS for any length (`Object.seal(new Int8Array(3))`);
        //  * freeze is a TypeError while the view has elements, because a
        //    writable non-configurable element cannot be made non-writable
        //    (node: `Cannot freeze array buffer views with elements`); an
        //    empty view freezes like an ordinary object;
        //  * isSealed/isFrozen state that same rule — an element is writable,
        //    so a view with elements is never frozen.
        // Sending these objects through the ordinary key enumeration cannot
        // work: it would treat the elements as ordinary own properties (and
        // previously refused outright with an "exotic object" TypeError).
        if crate::vm::helpers::shape_name_of(&self.heap,o).is_some_and(|s|crate::vm::helpers::is_typed_array_name(&s)){
            let elements=self.ta_length(o);
            let named:Vec<(String,crate::runtime::object::PropertyDesc)>=
                self.heap.array_named(o).unwrap_or_default().to_vec();
            let sealed=|d:&crate::runtime::object::PropertyDesc|d.configurable==Some(false);
            let frozen=|d:&crate::runtime::object::PropertyDesc|
                d.configurable==Some(false)&&(d.accessor()||d.writable==Some(false));
            match op{
                "preventExtensions"=>{
                    prevent_extensions(heap_get_mut(&mut self.heap,o)?);
                    return Ok(obj);
                }
                "isSealed"=>return Ok(Value::Bool(!extensible&&named.iter().all(|(_,d)|sealed(d)))),
                "isFrozen"=>return Ok(Value::Bool(!extensible&&elements==0
                    &&named.iter().all(|(_,d)|frozen(d)))),
                "seal"=>{
                    prevent_extensions(heap_get_mut(&mut self.heap,o)?);
                    for (key,mut d) in named{
                        d.configurable=Some(false);
                        self.heap.set_array_named_property(o,key,d);
                    }
                    return Ok(obj);
                }
                "freeze"=>{
                    if elements!=0{
                        return Err("TypeError: Cannot freeze array buffer views with elements".into());
                    }
                    prevent_extensions(heap_get_mut(&mut self.heap,o)?);
                    for (key,mut d) in named{
                        d.configurable=Some(false);
                        if !d.accessor(){d.writable=Some(false);}
                        self.heap.set_array_named_property(o,key,d);
                    }
                    return Ok(obj);
                }
                _=>{}
            }
        }
        // Promise [[PromiseState]] and [[PromiseResult]] are internal slots,
        // not ordinary ECMAScript own properties.  An untouched Promise has
        // no own keys: sealing/freezing it must preserve both mutable slots
        // (settlement is still observable after Object.freeze(p)).  This
        // optimized path is valid only for the exact original shape; promises
        // with user-added properties use ordinary descriptor semantics.
        if self.promise_shape_id == Some(heap_get(&self.heap,o)?.shape_id) {
            return match op {
                "isSealed" | "isFrozen" => Ok(Value::Bool(!extensible)),
                "preventExtensions" | "seal" | "freeze" => {
                    prevent_extensions(heap_get_mut(&mut self.heap,o)?);
                    Ok(obj)
                }
                _ => Err("unknown Promise integrity operation".into()),
            };
        }
        let keys=self.ordinary_integrity_keys(o)?;
        // A dense index object's keys are implied by position: materialise the
        // list first so the per-key attribute records written below name real
        // fields (and every later read observes them through the ordinary
        // path).
        if self.heap.get_shape(heap_get(&self.heap,o)?.shape_id)
            .and_then(|s|index_shape_count(s)).is_some(){
            self.materialize_index_object(o,None)?;
        }
        match op {
            "isSealed"|"isFrozen"=>{
                let frozen=op=="isFrozen";
                Ok(Value::Bool(!extensible && keys.iter().all(|(k,accessor)|{
                    if let Some(d)=self.heap.array_named_property(o,k){
                        return d.configurable==Some(false) && (!frozen || d.accessor() || d.writable==Some(false));
                    }
                    let default=if k=="length" && crate::vm::helpers::is_array(&self.heap,o){(true,false,false)}else{(true,true,true)};
                    let (w,_,c)=self.property_attrs.get(&crate::vm::fast_hash::attr_key(o.0, &k)).copied().unwrap_or(default);
                    !c && (!frozen || *accessor || !w)
                })))
            }
            "preventExtensions"|"seal"|"freeze"=>{
                prevent_extensions(heap_get_mut(&mut self.heap,o)?);
                let array=crate::vm::helpers::is_array(&self.heap,o);
                if array {crate::runtime::object::mark_indexed_descriptors(heap_get_mut(&mut self.heap,o)?);}
                if op!="preventExtensions" {
                    for (k,accessor) in keys {
                        if let Some(mut d)=self.heap.array_named_property(o,&k).cloned(){
                            d.configurable=Some(false);
                            if op=="freeze" && !d.accessor(){d.writable=Some(false);}
                            self.heap.set_array_named_property(o,k,d);
                            continue;
                        }
                        if op=="freeze" && !accessor {
                            if let Some(value)=self.heap.mapped_argument_value(o,&k) {
                                let h=heap_get(&self.heap,o)?;
                                let slot=self.heap.get_shape(h.shape_id).and_then(|sh|sh.field_names.iter().position(|n|n==&k));
                                if let Some(i)=slot {heap_get_mut(&mut self.heap,o)?.fields[i]=value;}
                                self.heap.unmap_argument(o,&k);
                            }
                        }
                        let default=if array && k=="length"{(true,false,false)}else{(true,true,true)};
                        let attrs=self.property_attrs.entry((o.0,k)).or_insert(default);
                        attrs.2=false;
                        if op=="freeze" && !accessor {attrs.0=false;}
                    }
                }
                Ok(obj)
            }
            _=>Err("unknown integrity operation".into()),
        }
    }

    /// Callback-free descriptor acquisition and ordinary named property
    /// definition. The caller owns callback continuations; None means the
    /// existing VM dispatch must handle an exotic target or callback.
    pub(crate) fn vm_try_ordinary_define_property(&mut self, obj: &Value, prop: &Value, desc: &Value) -> Result<Option<Value>, String> {
        match self.vm_try_define_boolean(obj,prop,desc)?{
            Some(true)=>Ok(Some(obj.clone())),
            Some(false)=>Err("TypeError: Cannot redefine property".into()),
            None=>Ok(None),
        }
    }

    pub(crate) fn vm_try_define_boolean(&mut self,obj:&Value,prop:&Value,desc:&Value)->Result<Option<bool>,String>{
        use crate::runtime::object::PropertyDesc;
        use crate::vm::ops_classes::PropOutcome;
        let Value::Object(o) = obj else { return Ok(None); };
        let Value::Object(dobj) = desc else { return Err("TypeError: property descriptor must be an object".into()); };
        if crate::vm::helpers::bigint_digits(&self.heap, desc).is_some() {
            return Err("TypeError: property descriptor must be an object".into());
        }
        let key = crate::vm::helpers::prop_key_name(&prop_key(prop)?);
        // A dense index object's keys are implied by position: materialise the
        // list first so the ordinary merge path below finds the existing field
        // and inherits its descriptor (ES ValidateAndApplyPropertyDescriptor),
        // instead of treating the key as absent and resetting it to defaults.
        if self.heap.get_shape(heap_get(&self.heap,*o)?.shape_id)
            .and_then(|s|index_shape_count(s)).is_some(){
            self.materialize_index_object(*o,None)?;
        }
        let h = heap_get(&self.heap,*o)?;
        let sh = self.heap.get_shape(h.shape_id).ok_or("missing target shape")?;
        // A class object carries FLAG_CLASS and stores its own `name`/`length`
        // as plain fields (the lowerer's `«nw»` define records the attrs under
        // the plain name). `Object.defineProperty(C,"name",{value:"ZZ"})` must
        // therefore take the ordinary merge path — missing descriptor fields
        // inherit from the CURRENT descriptor (ES ValidateAndApply…) — instead
        // of the generic continuation, which reset them to defaults.
        let class_metadata = sh.flags & crate::vm::helpers::FLAG_CLASS != 0
            && !key.starts_with('«') && !key.starts_with('#');
        // Do not interpret dense elements, internal slots or virtual
        // intrinsic properties as ordinary shape fields.
        let dense=sh.name=="Array" && sh.field_names.is_empty() && !key.starts_with('«') && !crate::vm::helpers::is_private_key(&key);
        if !dense && !crate::vm::helpers::is_typed_array_name(&sh.name) && ((sh.flags != 0 && !class_metadata) || h.fields.len()!=sh.field_names.len()
            || !(sh.name=="Object" || sh.name=="Class" || sh.name=="Arguments" || Self::integrity_native_brand(&sh.name) || typed_array_prototype_shape(&sh.name) || matches!(sh.name.as_str(),"StringObj"|"NumberObj"|"BooleanObj"|"SymbolObj") || sh.name.starts_with("shape+") || sh.name.starts_with("shape-"))
            || key.starts_with('«') || key.starts_with('#')) {
            return Ok(None);
        }
        if self.builtin_protos.values().any(|p|p==o) && builtin_method_serves(&sh.name,&key) {
            return Ok(None);
        }
        let dh=heap_get(&self.heap,*dobj)?;
        let ds=self.heap.get_shape(dh.shape_id).ok_or("missing descriptor shape")?;
        if ds.flags!=0 || !(ds.name=="Object" || ds.name.starts_with("shape+") || ds.name.starts_with("shape-")) {
            return Ok(None);
        }
        let mut d=PropertyDesc::default();
        for k in ["enumerable","configurable","value","writable","get","set"] {
            let kv=Value::String(k.into());
            match self.vm_has_prop_until_proxy(desc.clone(),&kv)?{
                Ok(false)=>continue,
                Ok(true)=>{},
                Err(_)=>return Ok(None),
            }
            let v=match self.vm_get_until_proxy(desc.clone(),&kv,desc.clone())?{
                Ok(PropOutcome::Value(v))=>v,
                Ok(PropOutcome::Getter(..))|Err(_)=>return Ok(None),
            };
            match k {
                "enumerable"=>d.enumerable=Some(crate::vm::helpers::to_boolean_heap(&self.heap,&v)),
                "configurable"=>d.configurable=Some(crate::vm::helpers::to_boolean_heap(&self.heap,&v)),
                "value"=>d.value=Some(v),
                "writable"=>d.writable=Some(crate::vm::helpers::to_boolean_heap(&self.heap,&v)),
                "get"|"set"=>{
                    let callable=matches!(&v,Value::Closure{..}) ||
                        matches!(&v,Value::Object(r) if crate::vm::helpers::is_closure(&self.heap,*r));
                    if !callable && !matches!(v,Value::Undefined) {
                        // The current continuation only supports VM closures;
                        // defer callable builtin/bound/class cases to dispatch.
                        if matches!(&v,Value::BuiltinMethod{method,..} if builtin_fn_name_is_some(method))
                            || matches!(&v,Value::Object(r) if crate::vm::helpers::is_class(&self.heap,*r) || crate::vm::helpers::has_bound_function_fields(&self.heap,*r)) { return Ok(None); }
                        return Err(format!("TypeError: descriptor {k} is not callable"));
                    }
                    if k=="get" {d.get=Some(v);} else {d.set=Some(v);}
                }
                _=>unreachable!(),
            }
        }
        if d.accessor() && d.data() {return Err("TypeError: invalid property descriptor".into());}
        self.vm_apply_normalized_descriptor(*o,&key,&d)
    }

    /// Append a plain data property to `o`, reusing the descriptor path's
    /// transition cache.
    ///
    /// The child shape is byte-for-byte the one the generic descriptor block
    /// builds: the parent's `field_names` plus `key`, `field_types` all
    /// dynamic, and the parent's `name` / `flags` / `elem_kind` — the
    /// descriptor path never renames a shape, unlike `shape_transition_add`.
    /// Only the COST differs: the relation is remembered under
    /// [`TRANS_TAG_DEFINE`], so the k-th add of a growing object is O(1)
    /// instead of O(k).
    ///
    /// FAIL-CLOSED: a cache miss runs the same clone-and-`create_shape` the
    /// generic block runs, so both routes produce the identical shape, slot
    /// order and value. Callers must have proved that the key has no existing
    /// spelling of any kind and that `o`'s field vector agrees with its shape.
    fn append_data_property(&mut self, o: ObjectRef, key: &str, val: Value) -> Result<u32, String> {
        let parent = heap_get(&self.heap, o)?.shape_id;
        if let Some(child) = cached_shape_transition(&self.heap, parent, key, TRANS_TAG_DEFINE) {
            let h = heap_get_mut(&mut self.heap, o)?;
            h.shape_id = child;
            h.fields.push(val);
            return Ok(child);
        }
        let (name, mut names, mut types, flags, elem_kind) = {
            let s = self
                .heap
                .get_shape(parent)
                .ok_or_else(|| format!("shape {parent} not found"))?
                .clone();
            (s.name, s.field_names, s.field_types, s.flags, s.elem_kind)
        };
        if types.len() != names.len() {
            types = vec![crate::vm::helpers::dynamic_field_type(); names.len()];
        }
        names.push(key.to_string());
        types.push(crate::vm::helpers::dynamic_field_type());
        let child = self.heap.create_shape(name, names, types, flags, elem_kind);
        {
            let h = heap_get_mut(&mut self.heap, o)?;
            h.shape_id = child;
            h.fields.push(val);
        }
        remember_shape_transition(&self.heap, parent, key, child, TRANS_TAG_DEFINE);
        Ok(child)
    }

    /// Record the attribute row of one own property.
    ///
    /// A row equal to the default - writable, enumerable, configurable - carries
    /// no information: every reader defaults an absent row to exactly that
    /// triple, and the table's row-index gate answers "this object owns no rows"
    /// in O(1) while the table stays empty for it. Writing the redundant row
    /// instead made EVERY ordinary property write grow the hashed table and
    /// pushed every later attribute probe on that object through a real bucket
    /// walk. `Object.assign` creates one such property per copied key on a
    /// fresh target. A write that leaves the default triple therefore drops any
    /// stale row instead; `remove` is a no-op when there is none.
    #[inline]
    fn record_attr_row(&mut self, o: ObjectRef, key: &str, attrs: (bool, bool, bool)) {
        if attrs == (true, true, true) {
            self.property_attrs
                .remove(&crate::vm::fast_hash::attr_key(o.0, key));
        } else {
            self.property_attrs.insert((o.0, key.to_string()), attrs);
        }
    }

    /// Callback-free [[DefineOwnProperty]], shared by Object and Reflect.
    pub(crate) fn vm_apply_normalized_descriptor(&mut self,o:ObjectRef,key:&str,d:&crate::runtime::object::PropertyDesc)->Result<Option<bool>,String>{
        use crate::runtime::object::{PropertyDesc,property_compatible,property_merge};
        if self.is_module_namespace(o){
            let Some(value)=self.module_namespace_value(o,&PropKey::Name(key.into()))? else{return Ok(Some(false));};
            let tag=key.starts_with("@@symbol:");
            let old=PropertyDesc{value:Some(value),writable:Some(!tag),enumerable:Some(!tag),configurable:Some(false),..Default::default()};
            let same=|a:&Value,b:&Value|crate::vm::helpers::same_value_heap(&self.heap,a,b);
            return Ok(Some(property_compatible(false,d,Some(&old),same)&&
                (tag||(!d.accessor()&&d.writable!=Some(false)&&d.value.as_ref().is_none_or(|v|same(v,old.value.as_ref().unwrap()))))));
        }
        // A descriptor write is not a plain index store: materialise the
        // implied key list first so the descriptor applies to a real field,
        // exactly as the incremental path would have built it.
        if self.heap.get_shape(heap_get(&self.heap,o)?.shape_id)
            .and_then(|s|index_shape_count(s)).is_some(){
            self.materialize_index_object(o,None)?;
        }
        let obj=Value::Object(o);
        let o=&o;
        // The key stays BORROWED. Every use below is a read, and this path runs
        // once per copied key, so the `to_string()` only bought one `String`
        // allocation per ordinary property write.
        if let Some(prim)=self.string_exotic_primitive(*o){
            if let Some(old)=crate::runtime::string::string_exotic_descriptor(prim,key){
                return Ok(Some(property_compatible(false,d,Some(&old),|a,b|crate::vm::helpers::same_value_heap(&self.heap,a,b))));
            }
        }
        let h=heap_get(&self.heap,*o)?;
        let sh=self.heap.get_shape(h.shape_id).ok_or("missing target shape")?;
        let dense=sh.name=="Array" && sh.field_names.is_empty() && !key.starts_with('«') && !crate::vm::helpers::is_private_key(key);
        if dense {return Ok(Some(self.apply_dense_array_descriptor(*o,key,d)?));}
        if crate::vm::helpers::is_typed_array_name(&sh.name){
            let sn=sh.name.clone();
            if let Some(n)=crate::runtime::property_key::canonical_numeric_index(key){
                let Some(i)=crate::runtime::property_key::valid_integer_index(n,self.ta_length(*o)) else{return Ok(Some(false));};
                if d.accessor()||d.configurable==Some(false)||d.enumerable==Some(false)||d.writable==Some(false){return Ok(Some(false));}
                if let Some(v)=&d.value{self.ta_set_elem(&sn,*o,i,v.clone())?;}
                return Ok(Some(true));
            }
            return Ok(Some(self.apply_array_named_descriptor(*o,key,d)?));
        }
        let closure_metadata=sh.flags==crate::vm::helpers::FLAG_CLOSURE && !matches!(key,"fid"|"env");
        // Class objects (FLAG_CLASS) own plain `name`/`length` fields; their
        // partial descriptors must merge with the current descriptor here
        // rather than fall through to the defaulting continuation.
        let class_metadata=sh.flags & crate::vm::helpers::FLAG_CLASS != 0
            && !key.starts_with('«') && !key.starts_with('#');
        if (sh.flags!=0 && !closure_metadata && !class_metadata) || h.fields.len()!=sh.field_names.len() ||
            !(closure_metadata||class_metadata||sh.name=="FunctionPrototype"||sh.name=="Object"||sh.name=="Class"||Self::integrity_native_brand(&sh.name)||matches!(sh.name.as_str(),"Arguments"|"Generator"|"AsyncGenerator"|"Promise"|"AsyncGeneratorPrototype"|"AsyncGeneratorFunctionPrototype"|"AsyncIteratorPrototype"|"BigIntPrototype"|"SymbolPrototype"|"PromisePrototype"|"ArrayIteratorPrototype"|"StringIteratorPrototype"|"TAIteratorPrototype"|"GeneratorPrototype"|"GeneratorFunctionPrototype"|"AsyncFunctionPrototype")||typed_array_prototype_shape(&sh.name)||matches!(sh.name.as_str(),"StringObj"|"NumberObj"|"BooleanObj"|"SymbolObj")||sh.name.starts_with("shape+")||sh.name.starts_with("shape-")||sh.name=="PropertyDescriptor")
            || key.starts_with('«') || key.starts_with('#') {return Ok(None);}
        if sh.name!="FunctionPrototype" && self.builtin_protos.values().any(|p|p==o) && builtin_method_serves(&sh.name,key){return Ok(None);}


        let h=heap_get(&self.heap,*o)?;
        let sh=self.heap.get_shape(h.shape_id).ok_or("missing target shape")?;
        let (di,gi,si)=(sh.field_slot(key).or_else(||shape_marker_slot(sh,"«m»",key)),
            shape_marker_slot(sh,ACCESSOR_GET_MARKER,key),
            shape_marker_slot(sh,ACCESSOR_SET_MARKER,key));
        // Every slot index this key could occupy, ascending and deduplicated.
        // Computed HERE (before any mutable borrow) so the plain-append fast
        // path below can take the heap mutably; it is a pure read of the
        // immutable shape either way.
        let mut indices:Vec<_>=[di,shape_marker_slot(sh,"«m»",key),gi,si].into_iter().flatten().collect();
        indices.sort_unstable();indices.dedup();
        let (w,e,c)=self.property_attrs.get(&crate::vm::fast_hash::attr_key(o.0, key)).copied().unwrap_or((true,true,true));
        let old=if gi.is_some()||si.is_some(){
            Some(PropertyDesc{enumerable:Some(e),configurable:Some(c),
                get:Some(gi.map(|i|h.fields[i].clone()).unwrap_or(Value::Undefined)),
                set:Some(si.map(|i|h.fields[i].clone()).unwrap_or(Value::Undefined)),..Default::default()})
        }else{di.map(|i|PropertyDesc{enumerable:Some(e),configurable:Some(c),writable:Some(w),value:Some(if sh.name=="Arguments" { self.heap.mapped_argument_value(*o,key).unwrap_or_else(||h.fields[i].clone()) } else {h.fields[i].clone()}),..Default::default()})};
        if !property_compatible(crate::runtime::object::is_extensible(h),&d,old.as_ref(),|a,b|crate::vm::helpers::same_value_heap(&self.heap,a,b)) {
            return Ok(Some(false));
        }
        let next=property_merge(&d,old);
        let attrs=(next.writable.unwrap_or(false),next.enumerable.unwrap_or(false),next.configurable.unwrap_or(false));
        // For unchanged data layouts do not clone the entire object.
        if !next.accessor() && gi.is_none() && si.is_none() {
            if let Some(i)=di {
                heap_get_mut(&mut self.heap,*o)?.fields[i]=next.value.unwrap_or(Value::Undefined);
                if self.heap.arguments_map(*o).is_some() {
                    if let Some(v)=&d.value { self.heap.set_mapped_argument_value(*o,key,v); }
                    if d.writable==Some(false) { self.heap.unmap_argument(*o,key); }
                }
                self.record_attr_row(*o,key,attrs);
                return Ok(Some(true));
            }
        }
        // A PLAIN DATA APPEND: the key has no existing spelling of any kind
        // (no data slot, no `«m»` method row, no `«get»`/`«set»` marker) and
        // the merged descriptor carries no accessor, so the block below would
        // build exactly "parent field_names + key, field_types all dynamic,
        // the parent's name / flags / elem_kind" and append the value. That is
        // a relationship the transition cache can remember: the k-th add of a
        // growing object then copies its field list ONCE instead of re-cloning
        // and re-interning it on every add (measured on `Object.assign` into a
        // fresh `{}`: `Vec<String>::clone` 25.6 % inclusive, `malloc` 26.2 %,
        // SipHash 9.3 % of the whole copy).
        //
        // FAIL-CLOSED: on a cache miss this runs the same clone-and-intern as
        // the generic block and returns the same shape, so the two routes
        // cannot diverge; the append bookkeeping below is byte-for-byte the
        // generic block's (`arguments` remap and the attrs row included).
        let plain_append = property_transition_ic_enabled()
            && !next.accessor()
            && gi.is_none()
            && si.is_none()
            && di.is_none()
            && h.fields.len()==sh.field_names.len();
        if plain_append {
            let value = next.value.as_ref().map(|v| clone_value(v)).unwrap_or(Value::Undefined);
            self.append_data_property(*o, key, value)?;
            if self.heap.arguments_map(*o).is_some() {
                if let Some(v)=&d.value { self.heap.set_mapped_argument_value(*o,key,v); }
                if d.writable==Some(false) { self.heap.unmap_argument(*o,key); }
            }
            self.record_attr_row(*o,key,attrs);
            return Ok(Some(true));
        }
        // Preserve the creation position across descriptor-kind changes.
        //
        // The target's shape and field vector are re-resolved here rather than
        // reused from the borrows above, so the plain-append fast path could
        // hold the heap mutably. `indices` was computed there, before it.
        let mut shape = self
            .heap
            .get_shape(heap_get(&self.heap, *o)?.shape_id)
            .ok_or("missing target shape")?
            .clone();
        let mut fields = heap_get(&self.heap, *o)?.fields.clone();
        if shape.field_types.len()!=shape.field_names.len() {
            shape.field_types=vec![crate::vm::helpers::dynamic_field_type();shape.field_names.len()];
        }
        let insert=indices.first().copied().unwrap_or(fields.len());
        for i in indices.into_iter().rev() {shape.field_names.remove(i);shape.field_types.remove(i);fields.remove(i);}
        let slots=if next.accessor() {
            vec![(format!("«get»{key}"),next.get.unwrap_or(Value::Undefined)),
                 (format!("«set»{key}"),next.set.unwrap_or(Value::Undefined))]
        } else {vec![(key.to_string(),next.value.unwrap_or(Value::Undefined))]};
        for (offset,(name,val)) in slots.into_iter().enumerate() {
            let i=insert+offset;shape.field_names.insert(i,name);shape.field_types.insert(i,crate::vm::helpers::dynamic_field_type());fields.insert(i,val);
        }
        let sid=self.heap.create_shape(shape.name,shape.field_names,shape.field_types,shape.flags,shape.elem_kind);
        let h=heap_get_mut(&mut self.heap,*o)?;
        h.shape_id=sid;h.fields=fields;
        if self.heap.arguments_map(*o).is_some() {
            if let Some(v)=&d.value { self.heap.set_mapped_argument_value(*o,key,v); }
            if d.accessor() || d.writable==Some(false) { self.heap.unmap_argument(*o,key); }
        }
        self.record_attr_row(*o,key,attrs);
        Ok(Some(true))
    }

    /// `Object.defineProperty(obj, prop, desc)` — defines or modifies an own
    /// property. Guard recipe: GuardNotNull → GuardShape → GuardWritable → StoreDescriptor.
    pub fn vm_object_define_property(
        &mut self,
        obj: Value,
        prop: Value,
        desc: Value,
    ) -> Result<Value, String> {
        let key = prop_key(&prop)?;
        if let Some(o)=self.native_static_storage(&obj,&key)?{
            // DefineOwnProperty on a native constructor's visible own
            // properties changes the shared canonical heap descriptor.
            // Return the *original* function, never the sidecar storage.
            self.vm_object_define_property(Value::Object(o),prop,desc)?;
            return Ok(obj);
        }
        match &obj {
            Value::Object(o) => {
                let o = *o;
                let desc_obj = match &desc {
                    Value::Object(d) => *d,
                    _ => return Err("TypeError: Property descriptor must be an object".into()),
                };
                // Extract descriptor fields
                let (value, writable, enumerable, configurable) = {
                    let h = heap_get(&self.heap, desc_obj)?;
                    let shape_id = h.shape_id;
                    let shape = self.heap.get_shape(shape_id).ok_or("descriptor shape not found")?;
                    let get_field = |name: &str| -> Result<Value, String> {
                        shape
                            .field_names
                            .iter()
                            .position(|f| f == name)
                            .map(|idx| h.fields[idx].clone())
                            .ok_or_else(|| format!("descriptor missing field: {name}"))
                    };
                    (
                        get_field("value")?,
                        get_field("writable").and_then(|v| match v {
                            Value::Bool(b) => Ok(b),
                            _ => Ok(true),
                        })?,
                        get_field("enumerable").and_then(|v| match v {
                            Value::Bool(b) => Ok(b),
                            _ => Ok(true),
                        })?,
                        get_field("configurable").and_then(|v| match v {
                            Value::Bool(b) => Ok(b),
                            _ => Ok(true),
                        })?,
                    )
                };
                // For now, we only support data properties with writable=true
                if !writable {
                    return Err("defineProperty: non-writable properties not supported in skeleton".into());
                }
                if !configurable {
                    return Err("defineProperty: non-configurable properties not supported in skeleton".into());
                }
                // Write the property (shape transition if new)
                if let PropKey::Name(n) = &key {
                    let shape_id = heap_get(&self.heap, o)?.shape_id;
                    // Borrowed, not cloned: only the slot index is read.
                    let slot = self
                        .heap
                        .get_shape(shape_id)
                        .and_then(|s| s.field_names.iter().position(|f| f == n));
                    if let Some(idx) = slot {
                        heap_get_mut(&mut self.heap, o)?.fields[idx] = value;
                        return Ok(obj);
                    }
                    self.shape_transition_add(o, n, value)?;
                }
                Ok(obj)
            }
            Value::Null | Value::Undefined => {
                Err("TypeError: Object.defineProperty called on non-object".to_string())
            }
            _ => Err("TypeError: Object.defineProperty called on non-object".into()),
        }
    }

    /// Own string keys of `o`, in shape order, as a fresh Vec.
    ///
    /// A `«get»<n>`/`«set»<n>` accessor slot stands for the property `<n>`.
    /// Internal «…» / symbol / private slots never appear. With
    /// `enumerable_only`, non-enumerable data properties (methods, class
    /// accessors, `Object.defineProperty` defaults) are skipped. Array
    /// elements follow the named fields in index order, holes excluded.
    /// Own string names of a Proxy's TARGET, answered only when the handler
    /// provably carries no `ownKeys` trap.
    ///
    /// A Proxy owns no ordinary shape slots — its only fields are the internal
    /// `«proxyTarget»/`«proxyHandler»` pair — so the generic scan in
    /// `own_string_names` answers the empty list for one. ES
    /// [[OwnPropertyKeys]] on a Proxy first runs `GetMethod(handler,
    /// "ownKeys")`; when that trap is ABSENT the operation forwards to the
    /// target, so the target's own names are the exact spec answer.
    ///
    /// `None` is returned for every non-Proxy object and for every Proxy whose
    /// trap presence cannot be proven without running guest code (a trap is
    /// present, an accessor shadows the name, the handler or the target is
    /// itself a Proxy, or the chain is too deep). In every one of those cases
    /// the caller keeps its previous answer unchanged, so no existing result
    /// moves: only the provably-trap-free Proxy gains the target's names.
    fn proxy_forwarded_own_names(
        &self,
        o: ObjectRef,
        enumerable_only: bool,
    ) -> Option<Vec<String>> {
        let h = heap_get(&self.heap, o).ok()?;
        if h.flags & crate::runtime::object::PROXY_INSTANCE == 0 {
            return None;
        }
        let target = h.fields.first().cloned()?;
        let handler = h.fields.get(1).cloned()?;
        let Value::Object(t) = &target else { return None };
        // A nested Proxy target needs its own trap, which this synchronous
        // `&self` reader must not run.
        if heap_get(&self.heap, *t)
            .ok()?
            .flags & crate::runtime::object::PROXY_INSTANCE
            != 0
        {
            return None;
        }
        if self.handler_chain_may_have_trap(&handler, "ownKeys") {
            return None;
        }
        self.own_string_names(*t, enumerable_only).ok()
    }

    /// May `name` resolve to a property anywhere on `handler`'s prototype
    /// chain? A pure shape walk that never runs guest code: an own data field,
    /// an own `«get»`/`«set»` accessor slot, a named sidecar entry, or a Proxy
    /// anywhere on the chain all answer `true`, because each can make
    /// `GetMethod(handler, name)` return a callable this `&self` reader is not
    /// allowed to invoke. A chain that ends in `null` with no such slot answers
    /// `false`.
    fn handler_chain_may_have_trap(&self, handler: &Value, name: &str) -> bool {
        let get = format!("«get»{name}");
        let set = format!("«set»{name}");
        let mut cur = match handler {
            Value::Object(o) => Some(*o),
            // A non-object handler cannot own the trap, but `GetMethod` on it
            // is not this function's question: stay conservative.
            _ => return true,
        };
        for _ in 0..256 {
            let Some(o) = cur else { return false };
            let Ok(h) = heap_get(&self.heap, o) else { return true };
            if h.flags & crate::runtime::object::PROXY_INSTANCE != 0 {
                return true;
            }
            if let Some(shape) = self.heap.get_shape(h.shape_id) {
                if shape
                    .field_names
                    .iter()
                    .any(|f| f == name || f == &get || f == &set)
                {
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

    pub(crate) fn own_string_names(
        &self,
        o: ObjectRef,
        enumerable_only: bool,
    ) -> Result<Vec<String>, String> {
        // Single heap access: check proxy flag and extract everything needed.
        let h = heap_get(&self.heap, o)?;
        if h.flags & crate::runtime::object::PROXY_INSTANCE != 0 {
            if let Some(names) = self.proxy_forwarded_own_names(o, enumerable_only) {
                return Ok(names);
            }
        }
        let shape = self.heap.get_shape(h.shape_id)
            .ok_or_else(|| format!("shape {} not found", h.shape_id))?;
        if shape.name=="ModuleNamespace"{
            return Ok(shape.field_names.iter().take(shape.field_names.len().saturating_sub(1)).cloned().collect());
        }
        let nfields = h.fields.len();
        let flags = shape.flags;
        if let Some(k)=index_shape_count(shape){
            let mut out:Vec<String>=Vec::with_capacity(k);
            let has_attr_rows = enumerable_only && enum_fast_on()
                && self.property_attrs.has_rows_for(o.0);
            for i in 0..k {
                let name=i.to_string();
                if has_attr_rows
                    && self.property_attrs
                    .get(&crate::vm::fast_hash::attr_key(o.0, &name)).is_some_and(|a|!a.1){
                    continue;
                }
                out.push(name);
            }
            return Ok(out);
        }
        let is_closure = flags & crate::vm::helpers::FLAG_CLOSURE != 0;
        // Inline string_exotic check to avoid redundant heap_get+get_shape
        // in the hot-path guards below.
        let is_string_exotic = shape.field_names.first().map(String::as_str) == Some("«prim»");
        // Packed-array fast path.
        if enum_fast_on()
            && flags & crate::vm::helpers::FLAG_ARRAY != 0
            && shape.field_names.is_empty()
            && !crate::vm::helpers::is_typed_array_name(&shape.name)
            && !is_string_exotic
            && !is_closure
            && !self.property_attrs.has_rows_for(o.0)
        {
            let named_none = self.heap.array_named(o).is_none();
            if named_none
                && crate::runtime::object::array_head(h) == 0
                && !h.fields.iter().any(|f| matches!(f, Value::TdzSentinel))
            {
                let n = h.fields.len();
                let mut out: Vec<String> =
                    Vec::with_capacity(n + if !enumerable_only { 1 } else { 0 });
                for i in 0..n {
                    out.push(i.to_string());
                }
                if !enumerable_only {
                    out.push("length".into());
                }
                return Ok(out);
            }
        }
        // Fast path for plain ordinary objects.
        if enum_fast_on() && !self.property_attrs.has_rows_for(o.0)
            && flags & crate::vm::helpers::FLAG_ARRAY == 0
            && !crate::vm::helpers::is_typed_array_name(&shape.name)
            && !is_string_exotic
            && !is_closure
        {
            let mut fast: Vec<String> = Vec::with_capacity(nfields.min(shape.field_names.len()));
            let mut internal = false;
            let mut needs_order = false;
            for n in shape.field_names.iter().take(nfields) {
                if n.starts_with('\u{00AB}')
                    || n.starts_with("@@symbol:")
                    || n.starts_with("@@sym:")
                    || n.starts_with('#')
                {
                    internal = true;
                    break;
                }
                if !needs_order && n.as_bytes().first().is_some_and(|b| b.is_ascii_digit()) {
                    needs_order = true;
                }
                fast.push(n.clone());
            }
            if !internal {
                if needs_order {
                    crate::vm::ops_iter::order_own_keys(&mut fast);
                }
                return Ok(fast);
            }
        }
        let mut out: Vec<String> = Vec::new();
        let mut seen: crate::vm::fast_hash::FxHashSet<String> = crate::vm::fast_hash::FxHashSet::default();
        let typed=crate::vm::helpers::is_typed_array_name(&shape.name);
        if typed{
            for i in 0..self.ta_length(o) {
                let s=i.to_string();
                seen.insert(s.clone());
                out.push(s);
            }
        }
        if let Some(n)=self.string_exotic_primitive(o).and_then(crate::runtime::string::string_exotic_len){
            for i in 0..n {
                let s=i.to_string();
                seen.insert(s.clone());
                out.push(s);
            }
            if !enumerable_only{out.push("length".into());seen.insert("length".to_string());}
        }
        for (idx, n) in shape.field_names.iter().enumerate() {
            if idx >= nfields {
                break;
            }
            if is_closure && (n == "fid" || n == "env") {
                continue;
            }
            let name = match accessor_slot_key(n) {
                Some(plain) => plain,
                None => {
                    if n.starts_with('\u{00AB}')
                        || n.starts_with("@@symbol:")
                        || n.starts_with("@@sym:")
                        || n.starts_with('#')
                    {
                        continue;
                    }
                    n.clone()
                }
            };
            if seen.contains(&name) {
                continue;
            }
            if !enumerable_only
                || self
                    .property_attrs
                    .get(&crate::vm::fast_hash::attr_key(o.0, &name))
                    .map(|a| a.1)
                    .unwrap_or(true)
            {
                seen.insert(name.clone());
                out.push(name);
            }
        }
        if flags & crate::vm::helpers::FLAG_ARRAY != 0 {
            let fields = h.fields.clone();
            let head = crate::runtime::object::array_head(h);
            for (i, f) in fields.iter().enumerate().skip(head) {
                let index = i - head;
                if matches!(f, Value::TdzSentinel) && self.heap.indexed_accessor(o,index).is_none() {
                    continue;
                }
                let k = index.to_string();
                if enumerable_only && self.property_attrs.get(&crate::vm::fast_hash::attr_key(o.0, &k)).is_some_and(|a|!a.1) {continue;}
                if !seen.contains(&k) {
                    seen.insert(k.clone());
                    out.push(k);
                }
            }
        }
        if flags & crate::vm::helpers::FLAG_ARRAY != 0 || typed {
            if !typed && !enumerable_only && !seen.contains("length"){out.push("length".into());seen.insert("length".to_string());}
            if let Some(entries)=self.heap.array_named(o){
                for (k,d) in entries{
                    if k.starts_with("@@symbol:")||k.starts_with("@@sym:"){continue;}
                    if (!enumerable_only||d.enumerable==Some(true)) && !seen.contains(k){seen.insert(k.clone());out.push(k.clone());}
                }
            }
        }
        crate::vm::ops_iter::order_own_keys(&mut out);
        let bound_fn = !is_closure
            && shape.field_names.iter().any(|n| n == "\u{00AB}target\u{00BB}")
            && crate::vm::helpers::has_bound_function_fields(&self.heap, o);
        order_fn_names(is_closure || bound_fn, &mut out);
        Ok(out)
    }
    /// Own enumerable string keys of `o`, in shape order, as a fresh Vec.
    /// A `«get»<n>`/`«set»<n>` accessor slot stands for the property `<n>`
    /// and is enumerated when `property_attrs` marks `<n>` enumerable (an
    /// object-literal accessor is; a class accessor and an
    /// `Object.defineProperty` accessor default are not). Internal «…» /
    /// symbol / private slots never appear, and non-enumerable data
    /// properties (methods) are skipped. Array elements follow the named
    /// fields in index order, holes excluded.
    pub(crate) fn own_enumerable_names(&self, o: ObjectRef) -> Result<Vec<String>, String> {
        self.own_string_names(o, true)
    }

    /// `Object.keys(obj)` — returns an array of own enumerable property names.
    /// Guard recipe: GuardNotNull → GuardShape → EnumerateOwnKeys.
    // String exotic own indices are UTF-16 code-unit indices, not bytes
    // or Unicode scalar indices. Enumerate without allocating a wrapper.
    pub(crate) fn primitive_string_names(obj:&Value,enumerable_only:bool)->Option<Vec<String>>{
        let len=match obj{
            Value::String(s)=>s.len_units(),
            Value::Utf16String(s)=>s.len(),
            _=>return None,
        };
        let mut names:Vec<String>=(0..len).map(|i|i.to_string()).collect();
        if !enumerable_only{names.push("length".into());}
        Some(names)
    }
    /// `Object.keys` key values for an ordinary object whose enumeration is a
    /// pure function of its descriptor, from the [`KEY_LISTS`] cache or freshly
    /// built. `None` means "take the general own-name walk".
    fn cached_plain_key_values(
        &self,
        o: ObjectRef,
    ) -> Result<Option<std::sync::Arc<Vec<Value>>>, String> {
        if !enum_fast_on() {
            return Ok(None);
        }
        let (shape_id, nfields) = {
            let h = heap_get(&self.heap, o)?;
            if h.flags & crate::runtime::object::PROXY_INSTANCE != 0 {
                return Ok(None);
            }
            (h.shape_id, h.fields.len())
        };
        if self.property_attrs.has_rows_for(o.0) {
            return Ok(None);
        }
        let owner = self.heap.owner_id();
        if let Some(keys) = key_list_lookup(&self.heap, owner, shape_id, nfields) {
            return Ok(Some(keys));
        }
        let built = match self.heap.get_shape(shape_id) {
            Some(shape) => plain_enum_key_values(shape, nfields),
            None => None,
        };
        let Some((field_len, keys)) = built else {
            return Ok(None);
        };
        let keys = std::sync::Arc::new(keys);
        key_list_store(owner, shape_id, nfields, field_len, keys.clone());
        Ok(Some(keys))
    }

    pub fn vm_object_keys(&mut self, obj: Value) -> Result<Value, String> {
        if let Value::BuiltinMethod{method,..}=&obj {
            // Enumeration of native functions must use the same physical
            // property owner as [[GetOwnProperty]], [[Set]], and [[Delete]].
            // Only known descriptor-backed intrinsic families opt into this;
            // unknown builtin methods retain their existing exotic path.
            let sidecar_intrinsic=method=="ThrowTypeError" || method=="Promise" || method.starts_with("Promise.")
                || method=="Symbol"
                || matches!(method.as_str(),"PromiseInternal.capability"|"PromiseInternal.resolve"|"PromiseInternal.reject"|"PromiseInternal.combineElementFulfill"|"PromiseInternal.combineElementReject")
                || method.starts_with("Atomics.")
                || matches!(method.as_str(),"WeakRef"|"WeakRefProto.deref"|"FinalizationRegistry"|"FinalizationRegistryProto.register"|"FinalizationRegistryProto.unregister"|"DisposableStack"|"AsyncDisposableStack"|"SuppressedError")
                || method.starts_with("DisposableStackProto.")
                || method.starts_with("AsyncDisposableStackProto.");
            // A builtin CONSTRUCTOR owns its key list physically (see
            // `builtin_ctor_own_keys`), so its enumeration must be answered
            // from that owner instead of the exotic virtual path.
            if sidecar_intrinsic || Self::builtin_ctor_enumerable_sidecar(method)
                || crate::vm::intl_support::intl_function_metadata(method).is_some() {
                if let Some(o)=self.native_static_storage(&obj,&PropKey::Name("length".into()))?{
                    let mut base:Vec<Value>=self.own_enumerable_names(o)?
                        .into_iter().map(|s|crate::vm::helpers::key_storage_value(&s)).collect();
                    if let Some(bag)=self.builtin_expando(&obj,false)?{
                        let extra:Vec<Value>=self.own_enumerable_names(bag)?
                            .into_iter().map(|s|crate::vm::helpers::key_storage_value(&s)).collect();
                        Self::merge_extra_own_keys(&mut base,extra);
                    }
                    return self.vm_array_from_values(base);
                }
            }
        }
        if let Some(names)=Self::primitive_string_names(&obj,true){
            return self.vm_array_from_values(names.into_iter().map(|s| Value::String(s.into())).collect());
        }

        match &obj {
            Value::Object(o) => {
                let mut o = *o;
                if self.is_module_namespace(o){o=self.defer_namespace_trigger(o,None)?;}
                let classy = obj_flags(&self.heap, o)
                    .map(|f| f & crate::vm::helpers::FLAG_CLASS != 0)
                    .unwrap_or(false);
                // Shape-determined enumeration: copy the cached key values
                // into the fresh array instead of rebuilding the key list.
                if !classy {
                    if let Some(keys) = self.cached_plain_key_values(o)? {
                        let array_shape = self.array_shape();
                        let array_obj = self.heap.allocate(array_shape, keys.len());
                        {
                            let h = heap_get_mut(&mut self.heap, array_obj)?;
                            for (slot, k) in h.fields.iter_mut().zip(keys.iter()) {
                                *slot = k.clone();
                            }
                        }
                        return Ok(Value::Object(array_obj));
                    }
                }
                let mut names = self.own_enumerable_names(o)?;
                if self.is_module_namespace(o){for name in &names{self.module_namespace_value(o,&PropKey::Name(name.clone()))?;}}
                order_class_names(classy, &mut names);
                // Create array with the names
                let array_shape = self.array_shape();
                let array_obj = self.heap.allocate(array_shape, names.len());
                {
                    let h = heap_get_mut(&mut self.heap, array_obj)?;
                    for (i, name) in names.into_iter().enumerate() {
                        h.fields[i] = crate::vm::helpers::key_storage_value(&name);
                    }
                }
                Ok(Value::Object(array_obj))
            }
            Value::Null | Value::Undefined => Err(Self::require_object_coercible_error()),
            // A native function value outside the descriptor-backed families
            // enumerates the properties a guest added (the expando bag).
            Value::BuiltinMethod{..} => {
                let mut base:Vec<Value>=Vec::new();
                let extra=self.builtin_expando_own_keys(&obj)?;
                Self::merge_extra_own_keys(&mut base,extra);
                let mut values=Vec::with_capacity(base.len());
                for k in base{
                    if self.vm_prop_is_enumerable(obj.clone(),k.clone())?{
                        values.push(k);
                    }
                }
                self.vm_array_from_values(values)
            }
            _ => {
                let array_shape = self.array_shape();
                Ok(Value::Object(self.heap.allocate(array_shape, 0))) // primitives: empty array
            }
        }
    }

    /// ES `[[OwnPropertyKeys]]` of an ordinary heap object as a value list:
    /// string keys in shape order (accessor slots collapsed to the property
    /// name they stand for), then symbol keys. `%Array.prototype%`-style
    /// exotic stores and module namespaces are the caller's business.
    fn own_keys_values(&mut self,o:ObjectRef)->Result<Vec<Value>,String>{
        let mut keys:Vec<Value>=self.own_string_names(o,false)?
            .into_iter().map(|s|crate::vm::helpers::key_storage_value(&s)).collect();
        let h=heap_get(&self.heap,o)?;
        let sh=self.heap.get_shape(h.shape_id).ok_or("missing ownKeys shape")?;
        let mut symbols=Vec::new();
        // Dedup by symbol id through a hash set instead of a `Vec::contains`
        // scan. The accessor-pair collapse below yields the same id twice per
        // `«get»`/`«set»` pair, and the linear scan made
        // [[OwnPropertyKeys]] quadratic in the number of symbol keys: an object
        // with 600 symbol keys enumerated 3.5x slower per call than one with
        // 300. First appearance still wins, so the key order is unchanged.
        let mut seen_symbols=crate::vm::fast_hash::FxHashSet::<u64>::default();
        let mut push_symbol=|n:&str|{
            if let Some(id)=n.strip_prefix("@@symbol:").or_else(||n.strip_prefix("@@sym:")).and_then(|s|s.parse().ok()){
                if seen_symbols.insert(id){symbols.push(Value::Symbol(id));}
            }
        };
        // Symbol-keyed accessor slots use the same internal get/set names as
        // string accessors. Expose one symbol own key, rather than
        // leaking/hiding the internal slot name. Borrowed: this scan runs for
        // every own key and used to allocate one `String` per field name.
        for n in sh.field_names.iter().map(|n|n.as_str()) {
            push_symbol(n.strip_prefix("«get»").or_else(||n.strip_prefix("«set»")).unwrap_or(n));
        }
        for (k,_) in self.heap.array_named(o).into_iter().flatten() { push_symbol(k.as_str()); }
        keys.extend(symbols);
        Ok(keys)
    }

    /// Own keys a guest added to a native function value beyond the intrinsics
    /// it publishes (the expando bag), string keys first then symbols — the
    /// tail of `[[OwnPropertyKeys]]`. Empty when nothing was ever added, so a
    /// program that never mutates a builtin pays one map lookup.
    fn builtin_expando_own_keys(&mut self,obj:&Value)->Result<Vec<Value>,String>{
        let Some(bag)=self.builtin_expando(obj,false)? else{return Ok(Vec::new());};
        self.own_keys_values(bag)
    }

    /// The expando bag of the native function value `method` names, for a
    /// READ-ONLY caller that cannot allocate one.
    ///
    /// [`Self::builtin_expando`] needs `&mut self` because it may create the
    /// bag; the for-in walk's witness probe and its sync-vs-driver admission
    /// test are `&self`, and both must see the same physical record
    /// `[[GetOwnProperty]]` reads. This is the allocation-free lookup they use,
    /// so a program that never mutates a builtin pays one hash probe.
    pub(crate) fn builtin_expando_ref(&self,method:&str)->Option<ObjectRef>{
        self.reserved_sidecar(Self::BUILTIN_EXPANDO_PREFIX,method)
    }

    /// The own STRING keys of a native function value level, in ES
    /// `[[OwnPropertyKeys]]` order, as `(all, enumerable)` with
    /// `enumerable ⊆ all`.
    ///
    /// `for-in` needs both halves of a level's own key list: `all` decides
    /// which names the level claims (and therefore shadows on every deeper
    /// level — an own non-enumerable shadow is exactly why `all` exists), and
    /// `enumerable` decides which of those it may yield. A
    /// `Value::BuiltinMethod` carries no heap link, so its own keys live in the
    /// canonical intrinsic record plus the expando bag. Answering from the very
    /// functions `Object.getOwnPropertyNames` and `Object.keys` answer from is
    /// what guarantees `for-in` and `Object.keys` can never disagree — neither
    /// about membership nor about order.
    pub(crate) fn builtin_level_keys(&mut self,obj:&Value)
        ->Result<(Vec<String>,Vec<String>),String>
    {
        let all_v=self.vm_object_get_own_property_names(obj.clone())?;
        let en_v=self.vm_object_keys(obj.clone())?;
        let grab=|v:&Value,heap:&Heap|->Vec<String>{
            let Value::Object(a)=v else{return Vec::new();};
            if a.0 >= heap.object_count(){return Vec::new();}
            heap.get(*a).fields.iter().filter_map(|f|
                crate::vm::helpers::key_value_storage_name(f)).collect()
        };
        let all=grab(&all_v,&self.heap);
        // Keep `enumerable` a subset of `all` in `all`'s order, so the claim
        // that "equal lengths means nothing on this level is non-enumerable"
        // stays exactly true for a native level too.
        let mut en:Vec<String>=grab(&en_v,&self.heap);
        en.retain(|n|all.contains(n));
        Ok((all,en))
    }

    /// The own string keys a native function value publishes VIRTUALLY: the
    /// `length`/`name` pair every intrinsic function object owns as a real
    /// (non-writable, non-enumerable, configurable) data property, in node's
    /// order (`length` first). Empty for a value that is not a function — a
    /// namespace such as `Reflect`/`Atomics` has neither — and for a key the
    /// guest already deleted (`temporal_builtin_deleted` is the same table
    /// [[Get]] and [[GetOwnProperty]] consult, so a deleted name really
    /// disappears from the key list too).
    fn builtin_virtual_fn_keys(&self,obj:&Value)->Vec<Value>{
        let Value::BuiltinMethod{method,..}=obj else{return Vec::new();};
        if !builtin_fn_name_is_some(method){return Vec::new();}
        ["length","name"].into_iter()
            .filter(|k|!self.temporal_builtin_deleted.contains(&(method.clone(),(*k).into())))
            .map(|k|Value::String(k.into())).collect()
    }

    /// Merge the own keys a guest added to a native function value into an
    /// ordinary `[[OwnPropertyKeys]]` list in ES order: an array index sorts
    /// before every string key, so indices are inserted at the FRONT in
    /// ascending numeric order while everything else is appended in creation
    /// order. (`Object.defineProperty(Array, "0", …)` therefore lists "0"
    /// before `length`, exactly as node does.)
    fn merge_extra_own_keys(base:&mut Vec<Value>,extra:Vec<Value>){
        let index_of=|v:&Value|->Option<usize>{match v{
            Value::String(s)=>crate::runtime::property_key::canonical_index(s.as_str()),
            _=>None}};
        let (mut idxs,rest):(Vec<Value>,Vec<Value>)=extra.into_iter()
            .filter(|v|!base.contains(v))
            .partition(|v|index_of(v).is_some());
        if idxs.is_empty(){base.extend(rest);return;}
        idxs.sort_by_key(|v|index_of(v).unwrap_or(usize::MAX));
        let mut merged=Vec::with_capacity(base.len()+idxs.len()+rest.len());
        merged.append(&mut idxs);
        merged.append(base);
        merged.extend(rest);
        *base=merged;
    }

    /// The single heap record that stores EVERY own property `props` defines on
    /// a native function value — the canonical sidecar when the intrinsic
    /// publishes all of them, else the expando bag. `None` when the call mixes
    /// both records (it then needs per-key dispatch) or when `props` is not a
    /// plain ordinary object.
    ///
    /// Resolving the record up front is what lets `Object.defineProperties`
    /// keep ES's two-phase ordering (validate every descriptor, then commit)
    /// against the physical store instead of replaying descriptors.
    pub(crate) fn builtin_define_many_record(&mut self,target:&Value,props:&Value)->Result<Option<ObjectRef>,String>{
        if !matches!(target,Value::BuiltinMethod{..}){return Ok(None);}
        let Value::Object(p)=props else{return Ok(None);};
        if self.vm_is_proxy(props){return Ok(None);}
        let names=self.own_enumerable_names(*p)?;
        let mut record:Option<ObjectRef>=None;
        for name in &names{
            let pk=PropKey::Name(name.clone());
            let found=match self.native_canonical_storage(target,&pk)?{
                Some(o)=>o,
                // Not published by the intrinsic: it lands in the bag.
                None=>match self.builtin_expando(target,true)?{
                    Some(o)=>o,
                    None=>return Ok(None),
                },
            };
            match record{
                None=>record=Some(found),
                Some(r) if r==found=>{},
                // Two different physical records: the caller must dispatch per
                // key instead of committing against one store.
                Some(_)=>return Ok(None),
            }
        }
        match record{
            Some(o)=>Ok(Some(o)),
            // No own enumerable keys: nothing to define. An empty bag is a
            // harmless no-op store and keeps the answer (`target`) exact.
            None=>Ok(self.builtin_expando(target,true)?),
        }
    }

    pub(crate) fn vm_reflect_own_keys(&mut self,target:Value)->Result<Value,String>{
        if let Value::BuiltinMethod{method,..}=&target {
            // Enumeration of native functions must use the same physical
            // property owner as [[GetOwnProperty]], [[Set]], and [[Delete]].
            // Only known descriptor-backed intrinsic families opt into this;
            // unknown builtin methods retain their existing exotic path.
            let sidecar_intrinsic=method=="ThrowTypeError" || method=="Promise" || method.starts_with("Promise.")
                || method=="Symbol"
                || matches!(method.as_str(),"PromiseInternal.capability"|"PromiseInternal.resolve"|"PromiseInternal.reject"|"PromiseInternal.combineElementFulfill"|"PromiseInternal.combineElementReject")
                || method.starts_with("Atomics.")
                || matches!(method.as_str(),"WeakRef"|"WeakRefProto.deref"|"FinalizationRegistry"|"FinalizationRegistryProto.register"|"FinalizationRegistryProto.unregister"|"DisposableStack"|"AsyncDisposableStack"|"SuppressedError")
                || method.starts_with("DisposableStackProto.")
                || method.starts_with("AsyncDisposableStackProto.");
            if sidecar_intrinsic || Self::builtin_ctor_enumerable_sidecar(method)
                || crate::vm::intl_support::intl_function_metadata(method).is_some() {
                if let Some(o)=self.native_static_storage(&target,&PropKey::Name("length".into()))?{
                    // The canonical record answers first; the expando bag holds
                    // the properties a guest added afterwards, so node's own-key
                    // order (intrinsics, then creation order) is preserved.
                    let mut keys=self.own_keys_values(o)?;
                    let extra=self.builtin_expando_own_keys(&target)?;
                    Self::merge_extra_own_keys(&mut keys,extra);
                    return self.vm_array_from_values(keys);
                }
            }
        }
        let mut keys=Vec::new();
        if let Value::Object(mut o)=target{
            if self.is_module_namespace(o){o=self.defer_namespace_trigger(o,None)?;}
            keys.extend(self.own_keys_values(o)?);
        }else if matches!(&target,Value::BuiltinMethod{method,..} if method=="Reflect"){
            keys.extend(["apply","construct","defineProperty","deleteProperty","get","getOwnPropertyDescriptor","getPrototypeOf","has","isExtensible","ownKeys","preventExtensions","set","setPrototypeOf"].into_iter().map(|s|Value::String(s.into())));
            keys.push(Value::Symbol(crate::runtime::symbol::well_known_symbol("toStringTag").unwrap()));
        }else if let Value::BuiltinMethod{method,..}=&target{
            if !method.starts_with("Reflect."){
                // A native function value outside the descriptor-backed
                // families answers the two own keys every native function
                // publishes virtually (`length`, `name`) and then the
                // properties a guest actually added (the expando bag), in
                // node's order. It used to answer ONLY the bag — `[]` with
                // none, and a fail-closed `TypeError` from the empty case,
                // where node answers `["length","name"]`.
                let base=self.builtin_virtual_fn_keys(&target);
                if base.is_empty(){
                    let extra=self.builtin_expando_own_keys(&target)?;
                    if extra.is_empty(){return Err("TypeError: Reflect.ownKeys exotic target requires dispatch".into());}
                    Self::merge_extra_own_keys(&mut keys,extra);
                    return self.vm_array_from_values(keys);
                }
                keys.extend(base);
                let extra=self.builtin_expando_own_keys(&target)?;
                Self::merge_extra_own_keys(&mut keys,extra);
                return self.vm_array_from_values(keys);
            }
            keys.extend(["length","name"].into_iter().filter(|k|!self.temporal_builtin_deleted.contains(&(method.clone(),(*k).into()))).map(|k|Value::String(k.into())));
        }else{return Err("TypeError: Reflect.ownKeys exotic target requires dispatch".into());}
        self.vm_array_from_values(keys)
    }

    pub fn vm_object_get_own_property_names(&mut self, obj: Value) -> Result<Value, String> {
        if let Value::BuiltinMethod{method,..}=&obj {
            // Enumeration of native functions must use the same physical
            // property owner as [[GetOwnProperty]], [[Set]], and [[Delete]].
            // Only known descriptor-backed intrinsic families opt into this;
            // unknown builtin methods retain their existing exotic path.
            let sidecar_intrinsic=method=="ThrowTypeError" || method=="Promise" || method.starts_with("Promise.")
                || method=="Symbol"
                || matches!(method.as_str(),"PromiseInternal.capability"|"PromiseInternal.resolve"|"PromiseInternal.reject"|"PromiseInternal.combineElementFulfill"|"PromiseInternal.combineElementReject")
                || method.starts_with("Atomics.")
                || matches!(method.as_str(),"WeakRef"|"WeakRefProto.deref"|"FinalizationRegistry"|"FinalizationRegistryProto.register"|"FinalizationRegistryProto.unregister"|"DisposableStack"|"AsyncDisposableStack"|"SuppressedError")
                || method.starts_with("DisposableStackProto.")
                || method.starts_with("AsyncDisposableStackProto.");
            if sidecar_intrinsic || Self::builtin_ctor_enumerable_sidecar(method)
                || crate::vm::intl_support::intl_function_metadata(method).is_some() {
                if let Some(o)=self.native_static_storage(&obj,&PropKey::Name("length".into()))?{
                    // Canonical own keys first, then the properties a guest
                    // added (the expando bag) — node's order exactly.
                    let mut names=self.own_string_names(o,false)?;
                    let flags=obj_flags(&self.heap,o)?;
                    if flags & crate::vm::helpers::FLAG_ARRAY != 0 && !names.contains(&"length".to_string()) {
                        names.push("length".to_string());
                    }
                    let classy=flags & crate::vm::helpers::FLAG_CLASS != 0;
                    order_class_names(classy,&mut names);
                    let fnny=flags & crate::vm::helpers::FLAG_CLOSURE != 0;
                    order_fn_names(fnny,&mut names);
                    let mut base:Vec<Value>=names.into_iter()
                        .map(|s|crate::vm::helpers::key_storage_value(&s)).collect();
                    if let Some(bag)=self.builtin_expando(&obj,false)?{
                        let extra:Vec<Value>=self.own_string_names(bag,false)?
                            .into_iter().map(|s|crate::vm::helpers::key_storage_value(&s)).collect();
                        Self::merge_extra_own_keys(&mut base,extra);
                    }
                    return Ok(self.make_array_value(base));
                }
            }
        }
        if let Some(names)=Self::primitive_string_names(&obj,false){
            return self.vm_array_from_values(names.into_iter().map(|s| Value::String(s.into())).collect());
        }

        let mut names: Vec<String> = Vec::new();
        match &obj {
            Value::Object(o) => {
                let mut o = *o;
                if self.is_module_namespace(o){o=self.defer_namespace_trigger(o,None)?;}
                // Accessor slots (`«get»x`/`«set»x`) stand for the property
                // `x`, so a class or object-literal accessor IS an own
                // property name (node: getOwnPropertyNames({get x(){}}) →
                // ["x"]); every other internal «…» slot is skipped.
                names = self.own_string_names(o, false)?;
                let flags = obj_flags(&self.heap, o)?;
                if flags & crate::vm::helpers::FLAG_ARRAY != 0 {
                    if !names.contains(&"length".to_string()) {
                        names.push("length".to_string());
                    }
                }
            }
            Value::Null | Value::Undefined => {
                return Err(Self::require_object_coercible_error())
            }
            // A native function value outside the descriptor-backed families
            // owns only what a guest added (the expando bag) — plus the two
            // own keys EVERY native function publishes virtually: `length`
            // and `name` (node's order, `length` first, then the properties the
            // guest added in creation order). Without them
            // `Object.getOwnPropertyNames(Array.prototype.push)` answered `[]`
            // where node answers `["length","name"]`.
            Value::BuiltinMethod{..} => {
                let mut base:Vec<Value>=self.builtin_virtual_fn_keys(&obj);
                let extra=self.builtin_expando_own_keys(&obj)?;
                Self::merge_extra_own_keys(&mut base,extra);
                return Ok(self.make_array_value(base));
            }
            _ => {} // primitives: empty list
        }
        if let Value::Object(o) = &obj {
            let classy = obj_flags(&self.heap, *o).map(|f| f & crate::vm::helpers::FLAG_CLASS != 0).unwrap_or(false);
            order_class_names(classy, &mut names);
            let fnny = obj_flags(&self.heap, *o).map(|f| f & crate::vm::helpers::FLAG_CLOSURE != 0).unwrap_or(false);
            order_fn_names(fnny, &mut names);
        }
        Ok(self.make_array_value(names.into_iter().map(|s| crate::vm::helpers::key_storage_value(&s)).collect()))
    }

    /// `JSON.stringify(value)` (ES §24.5.2) for the values the VM produces:
    /// arrays serialize element-wise (holes/undefined → null), objects skip
    /// internal/symbol/private keys and undefined/function values, strings
    /// are quoted, non-finite numbers become null.
    ///
    /// **Unused by the live path**: `JSON.stringify` is served by the
    /// resumable driver in `vm::ops_async` (`vm_json_stringify_start`), whose
    /// walk is an explicit heap stack. This eager helper recurses on the Rust
    /// stack, so its `depth > 32` bound is a stack-safety bound and must NOT
    /// be raised or removed — a caller that needs a deep value must use the
    /// driver. Keep it at 32 until the last caller is confirmed gone.
    pub fn vm_json_stringify(
        &mut self,
        v: &Value,
        _replacer: Option<Value>,
        _space: Option<Value>,
        depth: usize,
    ) -> Result<String, String> {
        if depth > 32 {
            return Err("TypeError: Converting circular structure to JSON".into());
        }
        Ok(match v {
            Value::Undefined => return Ok("undefined".to_string()),
            Value::Null => "null".to_string(),
            Value::Bool(b) => b.to_string(),
            Value::Int(i) => i.to_string(),
            Value::Float(f) => if f.is_finite(){crate::vm::helpers::js_number_to_string(*f)}else{"null".into()},
            Value::Number(n) => {
                if n.is_finite() {
                    crate::vm::helpers::js_number_to_string(*n)
                } else {
                    "null".to_string()
                }
            }
            Value::String(s) => crate::vm::helpers::json_quote(s),
            Value::Utf16String(u)=>crate::runtime::string::json_quote_units(u),
            Value::Symbol(_) => return Ok("undefined".to_string()),
            Value::Closure { .. } | Value::BuiltinMethod { .. } => {
                return Ok("undefined".to_string())
            }
            Value::TdzSentinel => "null".to_string(),
            Value::Object(o) => {
                let o = *o;
                let (shape_flags, obj_flags, fields, shape_field_names) = {
                    let h = heap_get(&self.heap, o)?;
                    let shape = self.heap.get_shape(h.shape_id)
                        .ok_or_else(|| format!("shape {} not found", h.shape_id))?;
                    let nfields = h.fields.len();
                    (
                        shape.flags,
                        h.flags,
                        h.fields.clone(),
                        if nfields <= shape.field_names.len() && nfields <= 32 {
                            shape.field_names.iter().take(nfields).cloned().collect::<Vec<String>>()
                        } else {
                            Vec::new()
                        },
                    )
                };
                if shape_flags & (crate::vm::helpers::FLAG_CLOSURE | crate::vm::helpers::FLAG_CLASS) != 0 {
                    return Ok("undefined".to_string());
                }
                if shape_field_names.iter().any(|f| f.as_bytes().first() == Some(&0xC2)) {
                    let mut has_target = false;
                    let mut has_this = false;
                    let mut has_args = false;
                    for f in &shape_field_names {
                        match f.as_str() {
                            "\u{00AB}target\u{00BB}" => has_target = true,
                            "\u{00AB}this\u{00BB}" => has_this = true,
                            "\u{00AB}args\u{00BB}" => has_args = true,
                            _ => {}
                        }
                        if has_target && has_this && has_args { break; }
                    }
                    if has_target && has_this && has_args {
                        return Ok("undefined".to_string());
                    }
                }
                if shape_flags & crate::vm::helpers::FLAG_ARRAY != 0 {
                    let nfields = fields.len();
                    let mut out = String::with_capacity(nfields * 4 + 2);
                    out.push('[');
                    for (idx, f) in fields.iter().enumerate() {
                        if idx > 0 { out.push(','); }
                        match f {
                            Value::Undefined | Value::Null | Value::TdzSentinel => {
                                out.push_str("null");
                            }
                            Value::Int(i) => {
                                out.push_str(&i.to_string());
                            }
                            Value::Float(fl) if fl.is_finite() => {
                                out.push_str(&crate::vm::helpers::js_number_to_string(*fl));
                            }
                            Value::Number(n) if n.is_finite() => {
                                out.push_str(&crate::vm::helpers::js_number_to_string(*n));
                            }
                            Value::Bool(b) => {
                                out.push_str(b.to_string().as_str());
                            }
                            Value::String(s) => {
                                crate::vm::helpers::json_quote_into(&mut out, s.as_str());
                            }
                            Value::Object(child) => {
                                let s = self.vm_json_stringify(&Value::Object(*child), None, None, depth + 1)
                                    .unwrap_or_else(|_| "null".to_string());
                                out.push_str(if s == "undefined" { "null" } else { &s });
                            }
                            other => {
                                let s = self.vm_json_stringify(other, None, None, depth + 1)
                                    .unwrap_or_else(|_| "null".to_string());
                                out.push_str(if s == "undefined" { "null" } else { &s });
                            }
                        }
                    }
                    out.push(']');
                    out
                } else {
                    let nfields = fields.len();
                    let can_fast = !self.property_attrs.has_rows_for(o.0)
                        && obj_flags & crate::runtime::object::PROXY_INSTANCE == 0
                        && nfields == shape_field_names.len();
                    if can_fast {
                        let mut out = String::with_capacity(nfields * 8 + 2);
                        out.push('{');
                        let mut first = true;
                        for (i, fname) in shape_field_names.iter().enumerate() {
                            if fname.as_bytes().first() == Some(&0xC2) {
                                continue;
                            }
                            if fname.starts_with("@@symbol:")
                                || fname.starts_with("@@sym:")
                                || fname.starts_with('#')
                            {
                                continue;
                            }
                            let val = &fields[i];
                            if matches!(val,
                                Value::Undefined | Value::Closure { .. }
                                | Value::BuiltinMethod { .. } | Value::Symbol(_)
                            ) {
                                continue;
                            }
                            let vs = match val {
                                Value::Int(i) => i.to_string(),
                                Value::Float(fl) if fl.is_finite() => crate::vm::helpers::js_number_to_string(*fl),
                                Value::Number(n) if n.is_finite() => crate::vm::helpers::js_number_to_string(*n),
                                Value::Bool(b) => b.to_string(),
                                Value::String(s) => crate::vm::helpers::json_quote(s.as_str()),
                                Value::Null => "null".to_string(),
                                Value::Object(child) => self.vm_json_stringify(&Value::Object(*child), None, None, depth + 1)?,
                                other => self.vm_json_stringify(other, None, None, depth + 1)?,
                            };
                            if vs == "undefined" { continue; }
                            if !first { out.push(','); }
                            first = false;
                            crate::vm::helpers::json_quote_into(&mut out, fname.as_str());
                            out.push(':');
                            out.push_str(&vs);
                        }
                        out.push('}');
                        out
                    } else {
                        let names = self.own_enumerable_names(o)?;
                        let mut out = String::with_capacity(names.len() * 8 + 2);
                        out.push('{');
                        let mut first = true;
                        for n in &names {
                            let key = crate::vm::helpers::key_storage_value(n);
                            let val = self.vm_get_prop(v.clone(), key.clone())?;
                            if matches!(val,
                                Value::Undefined | Value::Closure { .. }
                                | Value::BuiltinMethod { .. } | Value::Symbol(_)
                            ) {
                                continue;
                            }
                            let vs = self.vm_json_stringify(&val, None, None, depth + 1)?;
                            if vs == "undefined" { continue; }
                            if !first { out.push(','); }
                            first = false;
                            match &key {
                                Value::String(s) => crate::vm::helpers::json_quote_into(&mut out, s.as_str()),
                                Value::Utf16String(u) => { let q = crate::runtime::string::json_quote_units(u); out.push_str(&q); }
                                _ => crate::vm::helpers::json_quote_into(&mut out, n.as_str()),
                            }
                            out.push(':');
                            out.push_str(&vs);
                        }
                        out.push('}');
                        out
                    }
                }
            }
        })
    }
    pub fn vm_object_get_prototype_of(&mut self, obj: Value) -> Result<Value, String> {
        let wrapper = match &obj {
            Value::Int(_) | Value::Float(_) | Value::Number(_) => Some("Number"),
            Value::Bool(_) => Some("Boolean"),
            Value::String(_) | Value::Utf16String(_) => Some("String"),
            Value::Symbol(_) => Some("Symbol"),
            Value::Object(_) if crate::vm::helpers::bigint_digits(&self.heap, &obj).is_some() => Some("BigInt"),
            _ => None,
        };
        if let Some(name) = wrapper {
            return Ok(Value::Object(self.builtin_proto_for(name)));
        }
        if let Value::BuiltinMethod { method, .. } = &obj {
            // A guest mutation (`Object.setPrototypeOf(Array, o)`,
            // `Reflect.setPrototypeOf`, `Array.__proto__ = o`) records the
            // real link in a sidecar holder; it overrides the intrinsic table
            // for every reader — this function is the single source
            // `Object.getPrototypeOf`, `Reflect.getPrototypeOf`, `__proto__`
            // and the builtin property walk resolve through.
            if let Some(p)=self.builtin_proto_override(&obj) { return Ok(p); }
            if let Some((home,base))=crate::vm::realms::split_realm_builtin(method){
                if matches!(base,"Math"|"JSON"|"Reflect"|"Atomics"|"Temporal"|"Intl"){
                    return Ok(Value::Object(self.vm_realm_prototype(home,"Object")?));
                }
                if crate::vm::helpers::is_error_ctor(base) && base!="Error" {
                    return Ok(Value::BuiltinMethod{
                        receiver:Box::new(Value::Null),
                        method:crate::vm::realms::realm_builtin_name(home,"Error"),
                    });
                }
                return Ok(Value::Object(self.vm_realm_prototype(home,"Function")?));
            }
            if matches!(method.as_str(), "Math" | "JSON" | "Reflect" | "Atomics" | "Temporal" | "Intl") {
                return Ok(Value::Object(self.object_prototype()));
            }
            if matches!(method.as_str(), "EvalError" | "RangeError" | "ReferenceError" | "SyntaxError" | "TypeError" | "URIError" | "AggregateError" | "SuppressedError") {
                return Ok(Value::BuiltinMethod { receiver: Box::new(Value::Null), method: "Error".into() });
            }
            if crate::vm::helpers::is_typed_array_name(method){
                return Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TypedArray".into()});
            }
            // %GeneratorFunction%, %AsyncFunction% and
            // %AsyncGeneratorFunction% inherit the *Function constructor*
            // (not %Function.prototype%), per their intrinsic constructor
            // chains. Individual function *instances* inherit their own
            // specialized FunctionPrototype object instead.
            if matches!(method.as_str(),"GeneratorFunction"|"AsyncFunction"|"AsyncGeneratorFunction"){
                return Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Function".into()});
            }
            if crate::runtime::temporal::function_metadata(method).is_some() || builtin_fn_name_is_some(method) {
                return Ok(Value::Object(self.builtin_proto_for("Function")));
            }
        }
        match &obj {
            Value::Object(o) => {
                // A class object's [[Prototype]] IS its superclass
                // constructor (ES ClassDefinitionEvaluation sets `ctorParent`
                // to the superclass), and a BUILTIN superclass is a callable
                // Value that `proto_of` cannot encode — the heap link points
                // at %Function.prototype% instead. Read the real superclass
                // out of the «super» slot so this accessor agrees with the
                // property walk, which delegates to the very same slot. An
                // explicit `Object.setPrototypeOf(C, null)` still wins: the
                // heap link is the only record of a null [[Prototype]].
                let h = heap_get(&self.heap,*o)?;
                if proto_of(h).is_none() { return Ok(Value::Null); }
                if crate::vm::helpers::shape_name_of(&self.heap,*o).as_deref()==Some("Class") {
                    if let Some(v@Value::BuiltinMethod{..}) = h.fields.get(2) { return Ok(v.clone()); }
                }
                Ok(proto_of(h).map(Value::Object).unwrap_or(Value::Null))
            }
            Value::Null | Value::Undefined => Err(Self::require_object_coercible_error()),
            _ => Ok(Value::Null),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::interpreter::Value;
    use crate::vm::interpreter::Interpreter;

    /// The allocation-free resolver must answer exactly what the eager
    /// `Value`-building form answered: same eligibility, same method name,
    /// same receiver (including the `Error`-constructor arm's `Null`), and
    /// `builtin_method_serves` must agree with `builtin_method_for().is_some()`.
    #[test]
    fn builtin_method_spec_matches_the_materialised_form() {
        let recv = Value::Int(7);
        let shapes = [
            "Array", "ArrayPrototype", "Object", "shape+2", "Closure",
            "BoundFunction", "FunctionPrototype", "BigInt", "Proxy", "Error",
            "TypeError", "Generator", "ArrayIterator", "String",
            "Temporal.PlainDate", "Temporal.Duration", "Map",
        ];
        let names = [
            "push", "pop", "map", "toString", "toLocaleString", "valueOf",
            "hasOwnProperty", "call", "apply", "bind", "values", "keys",
            "entries", "next", "constructor", "length", "name", "trim",
            "@@symbol:18446744073709551613", "@@symbol:0", "«m»x", "nope",
        ];
        for shape in shapes {
            for name in names {
                let eager = builtin_method_for(shape, name, &recv);
                let spec = builtin_method_spec(shape, name);
                assert_eq!(eager.is_some(), spec.is_some(), "{shape}.{name}");
                assert_eq!(
                    eager.is_some(),
                    builtin_method_serves(shape, name),
                    "{shape}.{name}"
                );
                let built = spec.map(|s| s.value(&recv));
                assert_eq!(built, eager, "{shape}.{name}");
            }
        }
        // The two receiver kinds: bound to the read's receiver, or `Null`.
        assert_eq!(
            builtin_method_for("Array", "push", &recv),
            Some(Value::BuiltinMethod {
                receiver: Box::new(Value::Int(7)),
                method: "Array.push".into(),
            })
        );
        assert_eq!(
            builtin_method_for("TypeError", "constructor", &recv),
            Some(Value::BuiltinMethod {
                receiver: Box::new(Value::Null),
                method: "TypeError".into(),
            })
        );
        assert_eq!(
            builtin_method_for("Object", "toString", &recv),
            Some(Value::BuiltinMethod {
                receiver: Box::new(Value::Int(7)),
                method: "ObjectProto.toString".into(),
            })
        );
    }

    /// The `@@symbol:` suffix constant is the canonical decimal spelling of
    /// `ops_iter::SYMBOL_ITERATOR`, exactly the `String` the old comparison
    /// formatted on every read.
    #[test]
    fn symbol_iterator_suffix_matches_the_formatted_id() {
        assert_eq!(
            SYMBOL_ITERATOR_SUFFIX,
            crate::vm::ops_iter::SYMBOL_ITERATOR.to_string()
        );
    }

    /// `builtin_fn_name` / `builtin_fn_name_ref` / `builtin_fn_name_is_some`
    /// are one answer in three shapes: the borrowed form, the owned form and
    /// the verdict can never disagree.
    #[test]
    fn builtin_fn_name_ref_agrees_with_the_owned_form() {
        let methods = [
            "Array.push", "Object.keys", "String.trim", "Math.abs", "Math",
            "JSON", "TypeError", "ThrowTypeError", "ErrorProto.get stack",
            "ErrorProto.set stack", "ObjectProto.__proto__get",
            "ObjectProto.__proto__set", "Symbol.get description",
            "FunctionProto.hasInstance", "DateProto.[Symbol.toPrimitive]",
            "RegExp.[Symbol.match]", "RegExp.[Symbol.replace]",
            "StringProto.values", "RegExpLegacy.get lastIndex",
            "RegExpLegacy.set lastIndex", "AB.get byteLength",
            "TA.get length", "IteratorProto.identity",
            "IteratorProto.get [Symbol.toStringTag]",
            "IteratorProto.set [Symbol.toStringTag]",
            "IteratorProto.dispose", "AsyncIteratorProto.identity",
            "AsyncIteratorProto.[Symbol.asyncDispose]",
            "Map.get [Symbol.species]", "Array.get [Symbol.species]",
            "PromiseInternal.resolve", "PromiseInternal.combineElementReject",
            "new:Array", "«m»x", "", "Intl.NumberFormat",
            "Intl.getCanonicalLocales", "Array.", ".push",
        ];
        for m in methods {
            let owned = builtin_fn_name(m);
            let borrowed = builtin_fn_name_ref(m);
            assert_eq!(owned.is_some(), borrowed.is_some(), "{m}");
            assert_eq!(owned.is_some(), builtin_fn_name_is_some(m), "{m}");
            assert_eq!(
                owned.as_deref(),
                borrowed.as_ref().map(|c| c.as_ref()),
                "{m}"
            );
        }
    }

    fn make_interpreter() -> Interpreter {
        Interpreter::new()
    }

    /// The stack-buffer marker probe must answer exactly what the two
    /// `format!("«get»{n}")` / `format!("«set»{n}")` lookups it replaces
    /// answered — for a present marker, an absent one, and a name whose
    /// length would once have overflowed the fixed buffer.
    #[test]
    fn accessor_marker_probe_matches_the_allocating_form() {
        let mut vm = make_interpreter();
        let keys: Vec<String> = vec![
            "«get»alpha".into(),
            "«set»beta".into(),
            "plain".into(),
            "«m»gamma".into(),
        ];
        let shape = vm.heap.create_shape(
            "Object".into(),
            keys.clone(),
            vec![crate::vm::helpers::dynamic_field_type(); keys.len()],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let o = vm.heap.allocate(shape, keys.len());
        for (i, k) in keys.iter().enumerate() {
            vm.heap.get_mut(o).fields[i] = Value::String(k.clone().into());
        }
        let sh = vm.heap.get_shape(shape).unwrap();
        for name in ["alpha", "beta", "gamma", "plain", "missing"] {
            let expected = {
                let get = format!("«get»{name}");
                let set = format!("«set»{name}");
                cached_own_field_slot(&vm.heap, sh, &get).is_some()
                    || cached_own_field_slot(&vm.heap, sh, &set).is_some()
            };
            assert_eq!(
                shape_has_accessor_marker(&vm.heap, sh, name),
                expected,
                "marker probe disagreed for {name}"
            );
        }
        // A long name must not panic and must agree with the allocating form.
        let long = "z".repeat(60);
        let expected = {
            let get = format!("«get»{long}");
            cached_own_field_slot(&vm.heap, sh, &get).is_some()
        };
        assert_eq!(shape_has_accessor_marker(&vm.heap, sh, &long), expected);
        // The slot-returning form must equal the allocating `position()` — for
        // present markers, absent ones, names past the stack-buffer bound
        // (which take the allocating fallback), and a marker stored at a slot
        // that also has a plain field of the same guest name.
        for prefix in [ACCESSOR_GET_MARKER, ACCESSOR_SET_MARKER] {
            for name in ["alpha", "beta", "gamma", "plain", "missing", long.as_str()] {
                let eager = format!("{prefix}{name}");
                assert_eq!(
                    shape_marker_slot(sh, prefix, name),
                    sh.field_names.iter().position(|f| f == &eager),
                    "{prefix}{name}"
                );
            }
        }
        // Any prefix is looked up the same way: `«m»gamma` is a real slot.
        assert_eq!(shape_marker_slot(sh, "«m»", "gamma"), Some(3));
        assert_eq!(shape_marker_slot(sh, ACCESSOR_GET_MARKER, "beta"), None);
        assert_eq!(shape_marker_slot(sh, ACCESSOR_SET_MARKER, "beta"), Some(1));
    }

    /// The once-only own-slot resolution used by the descriptor path must equal
    /// the three independent `field_names` scans it replaced, on a wide shape
    /// (the `Object.assign` case: 400 dynamic keys) and with every combination
    /// of present/absent data field and accessor markers.
    #[test]
    fn own_slot_triple_equals_the_three_linear_scans() {
        let mut vm = make_interpreter();
        let mut names: Vec<String> = (0..400).map(|i| format!("k{i}")).collect();
        names.push("«get»acc".into());
        names.push("both".into());
        names.push("«get»both".into());
        names.push("«set»both".into());
        let shape = vm.heap.create_shape(
            "Object".into(),
            names.clone(),
            vec![crate::vm::helpers::dynamic_field_type(); names.len()],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let sh = vm.heap.get_shape(shape).unwrap();
        let scan = |name: &str| sh.field_names.iter().position(|f| f == name);
        let mut probes: Vec<String> = vec![
            "k0".into(), "k399".into(), "k400".into(), "acc".into(), "both".into(),
            "missing".into(), "".into(), "«get»acc".into(),
        ];
        probes.extend((0..400).map(|i| format!("k{i}")));
        for name in &probes {
            let (data, get, set) = shape_own_slot_triple(sh, name);
            assert_eq!(data, scan(name), "data slot for {name}");
            assert_eq!(get, scan(&format!("«get»{name}")), "getter slot for {name}");
            assert_eq!(set, scan(&format!("«set»{name}")), "setter slot for {name}");
        }
        // The three answers are the CALLER's own-slot facts: `both` has a data
        // field and both markers, `acc` only a getter.
        assert_eq!(shape_own_slot_triple(sh, "both"), (Some(401), Some(402), Some(403)));
        assert_eq!(shape_own_slot_triple(sh, "acc"), (None, Some(400), None));
    }

    /// The own-slot cache bucket must spread a single shape's dynamic keys.
    /// The first-byte/last-byte/length hash this replaced mapped `k0`…`k399`
    /// onto 30 buckets, so a 2-way table evicted on every access.
    #[test]
    fn own_slot_bucket_spreads_dynamic_keys_of_one_shape() {
        let mut buckets = std::collections::HashSet::new();
        for i in 0..400 {
            buckets.insert(own_slot_bucket(7, 42, &format!("k{i}")));
        }
        assert!(
            buckets.len() >= 256,
            "400 dynamic keys occupied only {} buckets",
            buckets.len()
        );
        // ... and the answer is still a valid bucket index for every key
        // shape, including empty and long names.
        let mid_key = "x".repeat(23);
        let long_key = "y".repeat(200);
        for name in ["", "a", "k", mid_key.as_str(), long_key.as_str()] {
            assert!(own_slot_bucket(u64::MAX, u32::MAX, name) < OWN_SLOT_BUCKETS);
        }
    }

    /// A sequence of descriptor-path property ADDs must stay O(1) amortised:
    /// the transition cache answers the same child shape, and that child is
    /// byte-identical to what the generic clone-and-intern block builds — the
    /// parent's NAME is preserved (the `shape+<key>` convention belongs to the
    /// plain `[[Set]]` add and must not leak in here).
    #[test]
    fn descriptor_append_reuses_the_transition_cache() {
        let mut vm = make_interpreter();
        let shape0 = vm.object_shape();
        let a = vm.heap.allocate(shape0, 0);
        let b = vm.heap.allocate(shape0, 0);
        let keys = ["x", "y", "z", "w"];
        let mut ids: Vec<Vec<u32>> = Vec::new();
        for o in [a, b] {
            let mut per_object = Vec::new();
            for k in keys {
                per_object.push(vm.append_data_property(o, k, Value::Int(1)).unwrap());
            }
            ids.push(per_object);
        }
        // Both objects walked the same add sequence, so every add must have
        // landed on the SAME interned shape (the second walk is all cache hits).
        assert_eq!(ids[0], ids[1], "the transition cache must return the same shapes");
        let h = heap_get(&vm.heap, a).unwrap();
        let sh = vm.heap.get_shape(h.shape_id).unwrap();
        assert_eq!(sh.name, "Object", "the descriptor path never renames a shape");
        assert_eq!(sh.field_names, keys.iter().map(|k| k.to_string()).collect::<Vec<_>>());
        assert_eq!(sh.field_types.len(), keys.len());
        assert_eq!(h.fields, vec![Value::Int(1); keys.len()]);
        // Two DIFFERENT keys appended from the same parent must produce
        // different children, and the object must end up carrying both keys in
        // append order.
        let c = vm.heap.allocate(shape0, 0);
        let c1 = vm.append_data_property(c, "x", Value::Int(2)).unwrap();
        let c2 = vm.append_data_property(c, "y", Value::Int(3)).unwrap();
        assert_ne!(c1, c2);
        assert_eq!(
            vm.heap.get_shape(c2).unwrap().field_names,
            vec!["x".to_string(), "y".to_string()]
        );
        assert_eq!(
            heap_get(&vm.heap, c).unwrap().fields,
            vec![Value::Int(2), Value::Int(3)]
        );
    }

    /// The two add conventions must never share a cache entry: the plain
    /// `[[Set]]` add renames the child `shape+<key>`, the descriptor add keeps
    /// the parent name, and each must get ITS OWN child for the same
    /// `(parent, key)` pair.
    #[test]
    fn set_and_descriptor_appends_keep_distinct_children() {
        let mut vm = make_interpreter();
        let shape0 = vm.object_shape();
        let a = vm.heap.allocate(shape0, 0);
        let b = vm.heap.allocate(shape0, 0);
        vm.shape_transition_add(a, "k", Value::Int(1)).unwrap();
        let via_define = vm.append_data_property(b, "k", Value::Int(2)).unwrap();
        let via_set = heap_get(&vm.heap, a).unwrap().shape_id;
        assert_ne!(via_set, via_define, "the conventions must not collide");
        assert_eq!(vm.heap.get_shape(via_set).unwrap().name, "shape+k");
        assert_eq!(vm.heap.get_shape(via_define).unwrap().name, "Object");
        // ... and each shape carries exactly one key with its own value.
        assert_eq!(heap_get(&vm.heap, a).unwrap().fields, vec![Value::Int(1)]);
        assert_eq!(heap_get(&vm.heap, b).unwrap().fields, vec![Value::Int(2)]);
    }

    /// A retention/reclamation pass must never truncate a field list of an
    /// object that is being grown.
    ///
    /// This is the shipped regression in `runtime::value`'s shape store: with
    /// successive growing objects (`{k0..k399}`, then 700, 800 and 1000 keys)
    /// the runtime answered `Object.keys(o).length === 877` for the 1000-key
    /// object, `first === "k123"`, and EVERY lookup returned the wrong slot —
    /// both tiers, deterministically. The cause was the ordering inside
    /// `shape_transition_add`: the id the intern just returned was not yet
    /// attached when the retirement request resolved its batch, so the
    /// reclamation pass could empty it and the object continued its chain from
    /// an empty field list. The budget is set to ZERO here so every flush
    /// reclaims everything it legally can, which makes the window trivially
    /// reachable and the test deterministic.
    #[test]
    fn a_reclamation_pass_never_truncates_a_growing_objects_field_list() {
        let mut vm = make_interpreter();
        // Build the first chain with retirement effectively OFF, so the WHOLE
        // chain survives (`SHAPE_RETAIN_BUDGET_BYTES` is what makes the shapes
        // of object #1 reusable by object #2 in the first place).
        vm.heap.set_shape_retain_budget(usize::MAX);
        let shape0 = vm.object_shape();
        let mut walkers = Vec::new();
        let first = vm.heap.allocate(shape0, 0);
        for i in 0..400 {
            vm.shape_transition_add(first, &format!("k{i}"), Value::Int(i as i32))
                .unwrap();
        }
        walkers.push(first);
        // Now every flush reclaims everything it legally can. Every later
        // walker repeats the same names, so each of its interns is a DEDUP hit
        // on an OLD descriptor — the ids the newest-id guard cannot shield and
        // the exact ids a pending retirement candidate names.
        vm.heap.set_shape_retain_budget(0);
        for _ in 0..3 {
            let o = vm.heap.allocate(shape0, 0);
            for i in 0..400 {
                vm.shape_transition_add(o, &format!("k{i}"), Value::Int(i as i32))
                    .unwrap();
            }
            walkers.push(o);
        }
        for (w, &o) in walkers.iter().enumerate() {
            let h = heap_get(&vm.heap, o).unwrap();
            assert_eq!(h.fields.len(), 400, "walker {w} lost field values");
            let s = vm.heap.get_shape(h.shape_id).unwrap();
            assert_eq!(
                s.field_names.len(),
                400,
                "walker {w} lost a prefix of its own field names"
            );
            for i in 0..400 {
                assert_eq!(
                    s.field_slot(&format!("k{i}")),
                    Some(i),
                    "walker {w}: key k{i} must resolve to slot {i}"
                );
                assert_eq!(h.fields[i], Value::Int(i as i32), "walker {w}: slot {i}");
            }
        }
    }

    /// Sequence B of the same regression: the object that loses its prefix is
    /// the one under construction when the bookkeeping trips, which need not be
    /// the widest one — a SHORT object built after a long one is just as
    /// exposed. A mixed crescendo (up, then down, then up again) pins that no
    /// size threshold is involved: every object keeps every key.
    #[test]
    fn every_object_keeps_every_key_through_mixed_crescendos() {
        let mut vm = make_interpreter();
        vm.heap.set_shape_retain_budget(usize::MAX);
        let shape0 = vm.object_shape();
        let mut objs: Vec<(ObjectRef, usize)> = Vec::new();
        let first = vm.heap.allocate(shape0, 0);
        for i in 0..400 {
            vm.shape_transition_add(first, &format!("k{i}"), Value::Int(i as i32))
                .unwrap();
        }
        objs.push((first, 400));
        vm.heap.set_shape_retain_budget(0);
        for &n in &[480usize, 300, 450, 350, 500, 260] {
            let o = vm.heap.allocate(shape0, 0);
            for i in 0..n {
                vm.shape_transition_add(o, &format!("k{i}"), Value::Int(i as i32))
                    .unwrap();
            }
            objs.push((o, n));
        }
        for (o, n) in &objs {
            let h = heap_get(&vm.heap, *o).unwrap();
            let s = vm.heap.get_shape(h.shape_id).unwrap();
            assert_eq!(s.field_names.len(), *n, "n={n}: field list truncated");
            assert_eq!(h.fields.len(), *n, "n={n}: field values truncated");
            for i in 0..*n {
                assert_eq!(s.field_slot(&format!("k{i}")), Some(i), "n={n}: key k{i}");
                assert_eq!(h.fields[i], Value::Int(i as i32), "n={n}: slot {i}");
            }
        }
    }

    /// Stress: build and abandon many large unique-name objects, interleaved
    /// with real collections, and verify EVERY key of EVERY object still live.
    ///
    /// Every other round repeats the previous round's names, so the shape table
    /// sees both fresh chains and dedup hits, and every round is wide enough
    /// (`>= 256` fields) that the retirement passes are allowed to act.
    #[test]
    fn unique_name_objects_keep_every_key_across_reclamation_and_collection() {
        let mut vm = make_interpreter();
        // Round 0 is built with retirement OFF so its whole chain survives;
        // from round 1 on every flush reclaims everything it legally can, which
        // is the pressure the regression needs. Odd rounds reuse the previous
        // round's name space (all-DEDUP chain), even rounds start a new one.
        vm.heap.set_shape_retain_budget(usize::MAX);
        let shape0 = vm.object_shape();
        let mut live: Vec<(ObjectRef, usize, String)> = Vec::new();
        for round in 0..8usize {
            let src = if round % 2 == 0 { round } else { round - 1 };
            let prefix = format!("r{src}_");
            let n = 300 + round * 20;
            let o = vm.heap.allocate(shape0, 0);
            for i in 0..n {
                vm.shape_transition_add(o, &format!("{prefix}{i}"), Value::Int(i as i32))
                    .unwrap();
            }
            live.push((o, n, prefix));
            if round == 0 {
                vm.heap.set_shape_retain_budget(0);
            }
            // A real mark/sweep cycle with every retained object rooted: the
            // parked roots keep the objects alive, so a field list that vanishes
            // here is the shape store's fault, never the collector's.
            let hidden: Vec<Value> = live.iter().map(|(o, _, _)| Value::Object(*o)).collect();
            let _ = vm.collect_garbage(&hidden);
            for (obj, n, p) in &live {
                let h = heap_get(&vm.heap, *obj)
                    .unwrap_or_else(|_| panic!("round {round}: live object was collected"));
                let s = vm.heap.get_shape(h.shape_id).unwrap();
                assert_eq!(s.field_names.len(), *n, "round {round}: {p}* truncated");
                assert_eq!(h.fields.len(), *n, "round {round}: {p}* values truncated");
                for i in 0..*n {
                    assert_eq!(
                        s.field_slot(&format!("{p}{i}")),
                        Some(i),
                        "round {round}: key {p}{i} lost"
                    );
                    assert_eq!(h.fields[i], Value::Int(i as i32), "round {round}: {p}{i}");
                }
            }
        }
    }

    /// `clone_value` must be observationally identical to `Value::clone`
    /// for every variant, allocating ones included.
    #[test]
    fn clone_value_matches_value_clone() {
        let samples: Vec<Value> = vec![
            Value::Undefined,
            Value::Null,
            Value::Bool(true),
            Value::Int(-7),
            Value::Float(1.5),
            Value::Number(2.5),
            Value::String("hello".into()),
            Value::Utf16String(vec![0xd83d, 0xde00].into()),
            Value::Object(crate::reference::interpreter::ObjectRef(3)),
            Value::Symbol(99),
            Value::Closure { func: 1, env: 2 },
            Value::BuiltinMethod {
                receiver: Box::new(Value::Int(1)),
                method: "ArrayProto.push".into(),
            },
            Value::TdzSentinel,
        ];
        for v in &samples {
            assert_eq!(&clone_value(v), v);
            // The source must be untouched (no double-owner aliasing).
            assert_eq!(v, &samples[samples.iter().position(|x| x == v).unwrap()]);
        }
        // A String clone must be an independent allocation.
        let orig = Value::String("mutate".into());
        let copy = clone_value(&orig);
        if let (Value::String(a), Value::String(b)) = (&orig, &copy) {
            assert_eq!(a, b);
        } else {
            panic!("expected strings");
        }
    }

    /// The ordinary-shape predicate must accept exactly "Object" and
    /// "shape+*", and reject every exotic family by its first byte.
    #[test]
    fn ordinary_shape_name_predicate_is_exact() {
        let mk = |name: &str| {
            let mut vm = make_interpreter();
            let shape = vm.heap.create_shape(
                name.into(),
                vec!["a".into()],
                vec![crate::vm::helpers::dynamic_field_type(); 1],
                0,
                crate::ir::types::ElemKind::PackedObject,
            );
            let o = vm.heap.allocate(shape, 1);
            vm.heap.get_mut(o).fields[0] = Value::Int(1);
            (vm, o)
        };
        for ok in ["Object", "shape+a", "shape+a+b+c"] {
            let (vm, o) = mk(ok);
            let got = vm.try_fast_ordinary_own_load_name(o, "a");
            assert_eq!(got, Some(Value::Int(1)), "{ok} must serve the direct lane");
        }
        for bad in [
            "ArrayBuffer", "SharedArrayBuffer", "Uint8Array", "Float64Array",
            "DataView", "Arguments", "Closure", "Class", "ModuleNamespace",
            "Intl.Locale", "ObjectX", "shape", "shapes+", "object",
        ] {
            let (vm, o) = mk(bad);
            assert_eq!(
                vm.try_fast_ordinary_own_load_name(o, "a"),
                None,
                "{bad} must keep the generic path"
            );
        }
    }

    #[test]
    fn test_object_keys() {
        let mut vm = make_interpreter();
        // Create an object with properties
        let obj_shape = vm.heap.create_shape(
            "TestObj".into(),
            vec!["a".into(), "b".into(), "c".into()],
            vec![crate::vm::helpers::dynamic_field_type(); 3],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let obj = vm.heap.allocate(obj_shape, 3);
        {
            let h = vm.heap.get_mut(obj);
            h.fields[0] = Value::Int(1);
            h.fields[1] = Value::Int(2);
            h.fields[2] = Value::Int(3);
        }
        let result = vm.vm_object_keys(Value::Object(obj)).unwrap();
        match result {
            Value::Object(arr) => {
                let h = vm.heap.get(arr);
                assert_eq!(h.fields.len(), 3);
                assert_eq!(h.fields[0], Value::String("a".into()));
                assert_eq!(h.fields[1], Value::String("b".into()));
                assert_eq!(h.fields[2], Value::String("c".into()));
            }
            _ => panic!("Expected array"),
        }
    }

    #[test]
    fn cached_object_keys_tracks_per_object_enumerability() {
        let mut vm = make_interpreter();
        let shape = vm.heap.create_shape(
            "CachedKeys".into(),
            vec!["a".into(), "b".into()],
            vec![crate::vm::helpers::dynamic_field_type(); 2],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let first = vm.heap.allocate(shape, 2);
        let second = vm.heap.allocate(shape, 2);
        fn names(vm: &mut Interpreter, o: ObjectRef) -> Vec<Value> {
            match vm.vm_object_keys(Value::Object(o)).unwrap() {
                Value::Object(a) => vm.heap.get(a).fields.clone(),
                _ => panic!("Object.keys must answer an array"),
            }
        }
        let both = vec![Value::String("a".into()), Value::String("b".into())];
        assert_eq!(names(&mut vm, first), both);
        assert_eq!(names(&mut vm, first), both, "a repeated call is the same list");
        // Enumerability is per object, not per descriptor: the second object
        // must not be answered from the first object's cached key list.
        vm.property_attrs.insert((second.0, "a".to_string()), (true, false, true));
        assert_eq!(names(&mut vm, second), vec![Value::String("b".into())]);
        assert_eq!(names(&mut vm, first), both);
    }

    #[test]
    fn test_object_get_own_property_descriptor() {
        let mut vm = make_interpreter();
        let obj_shape = vm.heap.create_shape(
            "TestObj".into(),
            vec!["x".into()],
            vec![crate::vm::helpers::dynamic_field_type()],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let obj = vm.heap.allocate(obj_shape, 1);
        {
            let h = vm.heap.get_mut(obj);
            h.fields[0] = Value::Int(42);
        }
        let result = vm.vm_object_get_own_property_descriptor(Value::Object(obj), Value::String("x".into())).unwrap();
        match result {
            Value::Object(desc) => {
                let h = vm.heap.get(desc);
                assert_eq!(h.fields.len(), 4);
                assert_eq!(h.fields[0], Value::Int(42)); // value
                assert_eq!(h.fields[1], Value::Bool(true)); // writable
                assert_eq!(h.fields[2], Value::Bool(true)); // enumerable
                assert_eq!(h.fields[3], Value::Bool(true)); // configurable
            }
            _ => panic!("Expected descriptor object"),
        }
    }

    #[test]
    fn test_object_define_property() {
        let mut vm = make_interpreter();
        let obj_shape = vm.heap.create_shape(
            "TestObj".into(),
            vec![],
            vec![],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let obj = vm.heap.allocate(obj_shape, 0);
        // Create descriptor
        let desc_shape = vm.heap.create_shape(
            "PropertyDescriptor".into(),
            vec!["value".into(), "writable".into(), "enumerable".into(), "configurable".into()],
            vec![crate::vm::helpers::dynamic_field_type(); 4],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let desc = vm.heap.allocate(desc_shape, 4);
        {
            let h = vm.heap.get_mut(desc);
            h.fields[0] = Value::Int(100);
            h.fields[1] = Value::Bool(true);
            h.fields[2] = Value::Bool(true);
            h.fields[3] = Value::Bool(true);
        }
        let result = vm.vm_object_define_property(Value::Object(obj), Value::String("y".into()), Value::Object(desc)).unwrap();
        match result {
            Value::Object(o) => {
                let h = vm.heap.get(o);
                assert_eq!(h.fields.len(), 1);
                assert_eq!(h.fields[0], Value::Int(100));
            }
            _ => panic!("Expected object"),
        }
    }

    #[test]
    fn test_object_get_prototype_of() {
        let mut vm = make_interpreter();
        let obj_shape = vm.heap.create_shape(
            "TestObj".into(),
            vec![],
            vec![],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let obj = vm.heap.allocate(obj_shape, 0);
        let result = vm.vm_object_get_prototype_of(Value::Object(obj)).unwrap();
        assert_eq!(result, Value::Null);
    }

    /// A lexical ENVIRONMENT RECORD (`«outer»`-first, NULL [[Prototype]] —
    /// see `detach_env_proto`) must not answer a routed read of the five
    /// `ObjectProto.*` names that `builtin_method_for` synthesizes for
    /// `shape+*` objects. The record is an internal compiler structure that
    /// inherits nothing, so the read has to miss and let the caller keep
    /// walking the `«outer»` chain (a captured binding named `valueOf`, …).
    #[test]
    fn env_record_does_not_synthesize_object_proto_methods() {
        let mut vm = make_interpreter();
        // The record owns only its `«outer»` link, exactly like a
        // lowerer-built captured-local environment.
        let shape = vm.heap.create_shape(
            "Object".into(),
            vec!["«outer»".into()],
            vec![crate::vm::helpers::dynamic_field_type()],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let env = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(env).fields[0] = Value::Null;
        // NULL [[Prototype]], as `detach_env_proto` installs.
        crate::runtime::object::set_proto_link(vm.heap.get_mut(env), None);
        assert!(vm.env_is_record(env, vm.heap.get_shape(
            vm.heap.get(env).shape_id).unwrap()));

        for name in [
            "valueOf",
            "hasOwnProperty",
            "isPrototypeOf",
            "propertyIsEnumerable",
            "toLocaleString",
        ] {
            let got = vm
                .vm_get_prop(Value::Object(env), Value::String(name.into()))
                .unwrap();
            assert_eq!(
                got,
                Value::Undefined,
                "env record must not serve ObjectProto.{name}"
            );
        }
        // `toString` was never synthesized for `shape+*`; unchanged.
        assert_eq!(
            vm.vm_get_prop(Value::Object(env), Value::String("toString".into()))
                .unwrap(),
            Value::Undefined
        );
    }

    /// An ordinary `shape+*` object still inherits the real
    /// `Object.prototype` methods: the widened escape is env-record-only.
    #[test]
    fn ordinary_shape_plus_object_still_inherits_object_proto_methods() {
        let mut vm = make_interpreter();
        let shape = vm.heap.create_shape(
            "shape+plain".into(),
            vec!["a".into()],
            vec![crate::vm::helpers::dynamic_field_type()],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let obj = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(obj).fields[0] = Value::Int(1);
        for name in ["valueOf", "hasOwnProperty", "isPrototypeOf"] {
            let got = vm
                .vm_get_prop(Value::Object(obj), Value::String(name.into()))
                .unwrap();
            assert!(
                matches!(&got, Value::BuiltinMethod { method, .. }
                    if method == &format!("ObjectProto.{name}")),
                "ordinary object must still inherit ObjectProto.{name}, got {got:?}"
            );
        }
    }

    /// `%ArrayBuffer%` owns TWO static properties — the `isView` data
    /// property and the `@@species` accessor — so its lazily-created sidecar
    /// must always carry both, in the same order, no matter which one the
    /// program reads first.
    ///
    /// Regression: the sidecar used to be built from the queried key alone
    /// (`species || method=="Array"` / `if arraybuffer_isview`), so the first
    /// read cached an owner that permanently lacked the other property
    /// (`typeof ArrayBuffer.isView` → "undefined", or the reverse). Because
    /// `ArrayBuffer.prototype.slice` reads `@@species` internally, one
    /// `slice()` on ANY buffer disabled `ArrayBuffer.isView` process-wide.
    #[test]
    fn arraybuffer_sidecar_always_owns_both_isview_and_species() {
        fn ctor() -> Value {
            Value::BuiltinMethod {
                receiver: Box::new(Value::Null),
                method: "ArrayBuffer".to_string(),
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
        // Every field name of the materialised owner, in slot order.
        fn field_names(vm: &Interpreter, owner: ObjectRef) -> Vec<String> {
            let h = heap_get(&vm.heap, owner).expect("sidecar header");
            vm.heap
                .get_shape(h.shape_id)
                .expect("sidecar shape")
                .field_names
                .clone()
        }
        let species_slot = format!("«get»@@symbol:{}",
            crate::runtime::symbol::well_known_symbol("species").unwrap());

        // Both read orders, on a fresh realm each, must reach the SAME owner
        // content and the SAME slot order (state, not just answer, identity).
        let mut orders: Vec<Vec<String>> = Vec::new();
        for species_first in [true, false] {
            let mut vm = make_interpreter();
            // The queried key itself (never the internal `«get»` slot name).
            let first = if species_first {
                species_key()
            } else {
                PropKey::Name("isView".into())
            };
            let owner = vm
                .native_static_storage(&ctor(), &first)
                .expect("sidecar probe")
                .expect("ArrayBuffer owns a descriptor-backed sidecar");
            // The SECOND key resolves to the very same owner (one owner per
            // constructor, never a second sidecar).
            for second in [PropKey::Name("isView".into()), species_key()] {
                assert_eq!(
                    vm.native_static_storage(&ctor(), &second).expect("probe"),
                    Some(owner),
                    "one ArrayBuffer sidecar owner"
                );
            }
            let names = field_names(&vm, owner);
            // The sidecar also carries the constructor's own `length`, `name`
            // and `prototype`, so the invariant defended here is the ORDER of
            // the two descriptor-backed keys, not the full field list.
            assert!(
                names.len() >= 2
                    && names[names.len() - 2] == "isView"
                    && names[names.len() - 1].as_str() == species_slot.as_str(),
                "sidecar must own isView then the @@species accessor, got {names:?}"
            );
            orders.push(names);

            // [[GetOwnProperty]] of both keys is a real descriptor, and each
            // keeps its own kind: `isView` is a data property, `@@species` an
            // accessor. A data property must never be reported as a getter.
            let view = vm
                .vm_object_get_own_property_descriptor(ctor(), Value::String("isView".into()))
                .expect("isView descriptor");
            assert_eq!(
                vm.vm_get_prop(view.clone(), Value::String("writable".into())).unwrap(),
                Value::Bool(true)
            );
            assert_eq!(
                vm.vm_get_prop(view.clone(), Value::String("enumerable".into())).unwrap(),
                Value::Bool(false)
            );
            assert_eq!(
                vm.vm_get_prop(view, Value::String("configurable".into())).unwrap(),
                Value::Bool(true)
            );
            let sp = vm
                .vm_object_get_own_property_descriptor(ctor(), species_symbol())
                .expect("@@species descriptor");
            assert_eq!(
                vm.vm_get_prop(sp.clone(), Value::String("enumerable".into())).unwrap(),
                Value::Bool(false)
            );
            assert_eq!(
                vm.vm_get_prop(sp.clone(), Value::String("configurable".into())).unwrap(),
                Value::Bool(true)
            );
            assert!(
                matches!(
                    vm.vm_get_prop(sp, Value::String("get".into())).unwrap(),
                    Value::BuiltinMethod { .. }
                ),
                "@@species must stay an accessor with a getter"
            );
            // And the observable reads themselves never lose a property.
            assert!(
                matches!(
                    vm.vm_get_prop(ctor(), Value::String("isView".into())).unwrap(),
                    Value::BuiltinMethod { method, .. } if method == "ArrayBuffer.isView"
                ),
                "ArrayBuffer.isView must stay callable"
            );
        }
        assert_eq!(orders[0], orders[1], "read order must not change the owner");
    }

    /// `in` on a primitive right-hand side and on a native function value.
    ///
    /// ES §13.10.1 step 5 requires an Object on the right of `in`, so every
    /// primitive (Number, String, Boolean, Symbol — and BigInt, which this
    /// engine stores as a heap object but which ECMAScript defines as a
    /// primitive) is a `TypeError`, spelled exactly as node v22.24.0 spells
    /// it. A native function value, by contrast, is a real function object:
    /// it answers its own `length`/`name`/`prototype`/static keys and then
    /// inherits the rest of `%Function.prototype%`. Every expected answer
    /// below was measured against node v22.24.0.
    #[test]
    fn has_prop_rejects_primitives_and_walks_native_function_prototypes() {
        let mut vm = make_interpreter();
        let key = |k: &str| Value::String(k.into());

        // ---- every primitive right-hand side throws node's exact message.
        let symbol = crate::runtime::symbol::well_known_symbol("iterator").unwrap();
        let bigint = vm.vm_make_bigint("-7".to_string());
        let primitives = [
            (Value::Int(1), "1"),
            (Value::Float(1.5), "1.5"),
            (Value::Bool(true), "true"),
            (Value::String("abc".into()), "abc"),
            (Value::Symbol(symbol), "Symbol(Symbol.iterator)"),
            (bigint, "-7"),
        ];
        for (value, printed) in primitives {
            let err = vm
                .vm_has_prop(value.clone(), key("x"))
                .expect_err(&format!("`x in {printed}` must throw"));
            assert_eq!(
                err,
                format!("TypeError: Cannot use 'in' operator to search for 'x' in {printed}"),
                "{value:?}"
            );
        }
        // A class private name is reported source-level (`#x`), never with the
        // compiler's `«priv»` storage prefix — exactly what node prints.
        let err = vm
            .vm_has_prop(Value::Int(1), key("«priv»#x"))
            .expect_err("`#x in 1` must throw");
        assert_eq!(
            err,
            "TypeError: Cannot use 'in' operator to search for '#x' in 1"
        );

        // ---- native function values (node v22.24.0).
        fn probe(vm: &mut Interpreter, method: &str, k: &str) -> bool {
            let v = Value::BuiltinMethod {
                receiver: Box::new(Value::Null),
                method: method.into(),
            };
            vm.vm_has_prop(v, Value::String(k.into()))
                .unwrap_or_else(|e| panic!("{method}.{k}: {e}"))
        }
        for (method, k) in [
            // own metadata and the inherited %Function.prototype% chain
            ("parseInt", "name"),
            ("parseInt", "length"),
            ("parseInt", "call"),
            ("parseInt", "apply"),
            ("parseInt", "bind"),
            ("parseInt", "toString"),
            ("parseInt", "constructor"),
            ("parseInt", "hasOwnProperty"),
            ("parseInt", "valueOf"),
            // own statics, answered from the constructor's own-key table
            ("Array", "from"),
            ("Array", "isArray"),
            ("Array", "prototype"),
            ("Array", "call"),
            ("Object", "assign"),
            ("Object", "create"),
            ("Object", "prototype"),
            ("Uint8Array", "name"),
            ("Uint8Array", "prototype"),
            ("Uint8Array", "BYTES_PER_ELEMENT"),
            // `from`/`of` are INHERITED from the abstract %TypedArray%
            ("Uint8Array", "from"),
            ("Uint8Array", "of"),
            ("Proxy", "call"),
            ("Proxy", "revocable"),
            ("SharedArrayBuffer", "prototype"),
        ] {
            assert!(probe(&mut vm, method, k), "{method}.{k} must be present");
        }
        for (method, k) in [
            // parseInt is not a constructor; %Proxy% owns no `prototype`.
            ("parseInt", "prototype"),
            ("Proxy", "prototype"),
            ("parseInt", "nope"),
        ] {
            assert!(!probe(&mut vm, method, k), "{method}.{k} must be absent");
        }
        // `@@species` on every constructor that owns the accessor, including
        // %SharedArrayBuffer%, which has no native static-storage branch.
        let species = format!(
            "@@symbol:{}",
            crate::runtime::symbol::well_known_symbol("species").unwrap()
        );
        for method in ["Array", "SharedArrayBuffer", "Map", "Set", "RegExp", "Uint8Array"] {
            assert!(
                probe(&mut vm, method, &species),
                "{method}[@@species] must be present"
            );
        }

        // ---- real objects keep answering: own slots, accessor slots (without
        // running the getter), and a null prototype ending the walk.
        let shape = vm.heap.create_shape(
            "Object".into(),
            vec!["x".into(), "«get»y".into()],
            vec![crate::vm::helpers::dynamic_field_type(); 2],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let o = vm.heap.allocate(shape, 2);
        set_proto_link(vm.heap.get_mut(o), None);
        let o = Value::Object(o);
        assert_eq!(vm.vm_has_prop(o.clone(), key("x")), Ok(true));
        assert_eq!(vm.vm_has_prop(o.clone(), key("y")), Ok(true), "accessor slot");
        assert_eq!(
            vm.vm_has_prop(o, key("toString")),
            Ok(false),
            "a null [[Prototype]] ends the walk"
        );

        // ---- `ToPropertyKey(1n)` is "1", so a BigInt KEY is legal and finds
        // the property (`1n in {1: …}` → true, node and the reference
        // interpreter; the same walk `Reflect.has` already answers).
        let shape = vm.heap.create_shape(
            "Object".into(),
            vec!["1".into()],
            vec![crate::vm::helpers::dynamic_field_type()],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let one = vm.heap.allocate(shape, 1);
        set_proto_link(vm.heap.get_mut(one), None);
        let bigint_one = vm.vm_make_bigint("1".to_string());
        assert_eq!(
            vm.vm_has_prop(Value::Object(one), bigint_one),
            Ok(true),
            "ToPropertyKey(1n) is \"1\""
        );
    }

    /// The stack-buffer spelling of a Symbol property key must be byte for
    /// byte what `helpers::prop_key` builds, for every id — including the
    /// well-known ones, whose 20-digit ids are the longest names the VM
    /// derives on its own.
    #[test]
    fn encoded_symbol_key_buffer_matches_the_formatted_spelling() {
        let ids = [
            0u64,
            1,
            7,
            42,
            999,
            u64::from(u32::MAX),
            crate::runtime::symbol::well_known_symbol("iterator").unwrap(),
            crate::runtime::symbol::well_known_symbol("species").unwrap(),
            u64::MAX,
        ];
        for id in ids {
            let mut buf = [0u8; SYMBOL_KEY_MAX];
            assert_eq!(
                encoded_symbol_key_name(id, &mut buf),
                format!("@@symbol:{id}"),
                "symbol id {id}"
            );
        }
    }

    /// `GetProp(o, symbol)` answers the object's own symbol-keyed DATA field
    /// (through the allocation-free lane) and still answers `undefined` for a
    /// symbol the object does not own: the lane may only shortcut a hit.
    #[test]
    fn symbol_keyed_own_data_read_answers_the_own_field() {
        let mut vm = make_interpreter();
        let shape = vm.heap.create_shape(
            "shape+@@symbol:1".into(),
            vec!["@@symbol:1".into()],
            vec![crate::vm::helpers::dynamic_field_type()],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let o = vm.heap.allocate(shape, 1);
        set_proto_link(vm.heap.get_mut(o), None);
        vm.heap.get_mut(o).fields[0] = Value::Int(7);
        assert_eq!(
            vm.vm_get_prop(Value::Object(o), Value::Symbol(1)),
            Ok(Value::Int(7)),
            "own symbol-keyed data field"
        );
        assert_eq!(
            vm.vm_get_prop(Value::Object(o), Value::Symbol(2)),
            Ok(Value::Undefined),
            "an unowned symbol key still walks the chain"
        );
    }

    /// `[[OwnPropertyKeys]]` reports each symbol own key exactly once, in
    /// first-appearance order: a `«get»`/`«set»` pair for one
    /// symbol collapses to that single symbol, and a symbol-keyed slot is never
    /// spelled as a string key. The collapse is a hash-set insert, so the scan
    /// stays linear in the number of symbol-keyed fields.
    #[test]
    fn own_keys_collapse_a_symbol_accessor_pair_to_one_key() {
        let mut vm = make_interpreter();
        let shape = vm.heap.create_shape(
            "shape+@@symbol:1+@@symbol:2+«get»@@symbol:3+«set»@@symbol:3".into(),
            vec![
                "@@symbol:1".into(),
                "@@symbol:2".into(),
                "«get»@@symbol:3".into(),
                "«set»@@symbol:3".into(),
            ],
            vec![crate::vm::helpers::dynamic_field_type(); 4],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let o = vm.heap.allocate(shape, 4);
        set_proto_link(vm.heap.get_mut(o), None);
        assert_eq!(
            vm.own_keys_values(o),
            Ok(vec![Value::Symbol(1), Value::Symbol(2), Value::Symbol(3)]),
            "one own key per symbol, in first-appearance order"
        );
    }
}
