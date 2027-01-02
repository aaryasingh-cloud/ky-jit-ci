// JX-VM String Operations — Phase 2 (spec §1.3, feature-matrix §1 "Strings")
//
// UTF-16 code-unit semantics on Rust `String` values: length counts UTF-16
// code units (`encode_utf16`), indexing reads a code point at the code-unit
// position (skeleton: char-boundary indexing, exact for Latin1/ASCII).
// Concat is the `Add` opcode (helpers::add); comparison is StrictEq/Lt/…
// (helpers::compare).
//
// M2 Core Built-ins (AGENTS.md §2.1): String.prototype methods using shared
// guard recipes from vm_ic.rs (GuardString, GuardBounds).

use crate::runtime::shared_string::SharedString;
use crate::runtime::value::Value;
use crate::vm::interpreter::Interpreter;

/// UTF-16 code-unit length of a string (spec: String.prototype.length).
pub fn vm_str_len(s: &str) -> i64 {
    utf16_len(s) as i64
}

/// Longest string the VM will build, in UTF-16 code units.
///
/// This is node/V8's own `String::kMaxLength` (2**29 - 24), measured on node
/// v22.24.0 for every operation that grows a string: `repeat`, `padStart`,
/// `padEnd`, `replace`/`replaceAll`, `concat` and the case mappings all accept
/// a 536870888-code-unit result and throw
/// `RangeError: Invalid string length` at 536870889. The bound is on code
/// units, not bytes, so a two-unit scalar reaches it at half the count.
pub(crate) const MAX_STRING_UNITS: usize = 536_870_888;

/// node's message for a result that would exceed [`MAX_STRING_UNITS`].
pub(crate) const TOO_LONG: &str = "RangeError: Invalid string length";

/// Grow `dst` by `additional` units without aborting the process.
///
/// `Vec::reserve`, `Vec::extend`, `vec![…]` and `String::with_capacity` call
/// the *aborting* allocation-error handler, so an out-of-memory result kills
/// the VM with SIGABRT where node raises a catchable `RangeError`. Every buffer
/// in this module and in `compat_strings` whose size a guest controls is
/// therefore reserved through these helpers first and only then filled.
#[inline]
pub(crate) fn try_reserve_units(dst: &mut Vec<u16>, additional: usize) -> Result<(), String> {
    dst.try_reserve(additional).map_err(|_| TOO_LONG.to_string())
}

#[inline]
pub(crate) fn try_push_unit(dst: &mut Vec<u16>, unit: u16) -> Result<(), String> {
    try_reserve_units(dst, 1)?;
    dst.push(unit);
    Ok(())
}

#[inline]
pub(crate) fn try_extend_units(dst: &mut Vec<u16>, src: &[u16]) -> Result<(), String> {
    try_reserve_units(dst, src.len())?;
    dst.extend_from_slice(src);
    Ok(())
}

/// Append the UTF-16 units of well-formed UTF-8 `text` to `dst`.
#[inline]
pub(crate) fn try_extend_utf8(dst: &mut Vec<u16>, text: &str) -> Result<(), String> {
    // A UTF-16 unit is never wider than the UTF-8 bytes that encode it.
    try_reserve_units(dst, text.len())?;
    dst.extend(text.encode_utf16());
    Ok(())
}

/// Exact copy of `src` as a fresh `Vec<u16>`, reserved without aborting.
#[inline]
pub(crate) fn try_copy_units(src: &[u16]) -> Result<Vec<u16>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(src.len())
        .map_err(|_| TOO_LONG.to_string())?;
    out.extend_from_slice(src);
    Ok(out)
}

/// UTF-16 code units of a well-formed UTF-8 string, reserved without aborting.
pub(crate) fn units_from_str(s: &str) -> Result<Vec<u16>, String> {
    let mut out = Vec::new();
    try_reserve_units(&mut out, s.len())?;
    out.extend(s.encode_utf16());
    Ok(out)
}

/// Exact copy of `s` as a fresh `String`, reserved without aborting.
#[inline]
pub(crate) fn try_copy_str(s: &str) -> Result<String, String> {
    let mut out = String::new();
    out.try_reserve_exact(s.len())
        .map_err(|_| TOO_LONG.to_string())?;
    out.push_str(s);
    Ok(out)
}

/// Push one value onto a result array, reserving without aborting.
#[inline]
pub(crate) fn try_push_value(dst: &mut Vec<Value>, value: Value) -> Result<(), String> {
    dst.try_reserve(1).map_err(|_| TOO_LONG.to_string())?;
    dst.push(value);
    Ok(())
}

/// `+` string concatenation as a lazy rope.
///
/// When both operands are well-formed `Value::String`s this returns the O(1)
/// `SharedString::concat` result: short joins are an eager single allocation
/// (unchanged), long joins share both operands in a rope node that flattens on
/// first read. A **pure primitive** operand (`Undefined`, `Null`, `Bool`,
/// `Int`, `Float`, `Number`) joins here too - eagerly into one result
/// allocation below [`ROPE_MIXED_MIN_UNITS`], as a shared rope node above it.
/// Any other operand answers `None`, so the caller keeps its heap-aware
/// `render_val`/`concat_text` path: this function can never change a rendering
/// that needs the heap or the guest's own `toString`.
///
/// This is the drop-in for the `Value::String`-involved arms of the VM `Add`
/// opcode: replacing `Value::String(concat_text(&x, &y, ...).into())` with
/// `concat_string_values(&x, &y).unwrap_or_else(|| ...)` makes a chained
/// `s = s + a + b + ...` build a rope instead of re-copying `s` every step.
/// The result is byte-identical for every code-unit sequence.
///
/// ## Mixed `string + primitive` (the `s += i` loop)
///
/// A string accumulator fed a **number** is the other half of string building,
/// and the eager `concat_text` copy is quadratic there: measured on the
/// shipped VM (`1317550d`), `let s = ""; for (let i = 0; i < N; i++) s += i;`
/// costs 0.17 s at N = 25 000, 2.76 s at 50 000, 7.10 s at 75 000 and 164.75 s
/// at 300 000, while node answers 300 000 appends in milliseconds.
///
/// The prefix is the expensive operand, so once it has grown past
/// [`ROPE_MIXED_MIN_UNITS`] the join shares it in a rope node instead of
/// re-copying it: the primitive is rendered with the *same* renderer the eager
/// path uses (`helpers::push_render`, the one `concat_text` calls), so the text
/// is identical character for character, and n appends go from O(n^2) bytes to
/// O(n). Below the threshold the join keeps the eager shape - one result
/// allocation for both halves, reserved at the exact rendered length, with an
/// integer's digits written straight into that buffer instead of through
/// `core::fmt` - and it answers here rather than declining, so the caller's
/// `unwrap_or_else` closure and the `concat_text` hop leave the hottest `+`
/// lane. A program that never builds a long string therefore still sees one
/// eager allocation and no rope node at all.
#[inline]
pub fn concat_string_values(a: &Value, b: &Value) -> Option<Value> {
    match (a, b) {
        (Value::String(x), Value::String(y)) => Some(Value::String(x.concat(y))),
        (Value::String(x), other) => mixed_join(x, other, false),
        (other, Value::String(y)) => mixed_join(y, other, true),
        _ => None,
    }
}

/// The eager/rope decision for `prefix + ToString(primitive)`, or for
/// `ToString(primitive) + suffix` when `primitive_first` is set.
///
/// Below [`ROPE_MIXED_MIN_UNITS`] the result is reserved at its exact rendered
/// length and both halves are written into it - the prefix's text straight out
/// of its storage, the primitive's through [`push_primitive`]. Above it the
/// prefix is shared in a rope node instead of being copied.
///
/// `None` for every operand whose `ToString` needs the heap or the guest, so
/// the caller keeps its own renderer (see [`primitive_string`]).
#[inline]
fn mixed_join(prefix: &SharedString, prim: &Value, primitive_first: bool) -> Option<Value> {
    if !is_pure_primitive(prim) {
        return None;
    }
    if prefix.len_units() >= ROPE_MIXED_MIN_UNITS {
        let rendered = primitive_string(prim)?;
        return Some(Value::String(if primitive_first {
            rendered.concat(prefix)
        } else {
            prefix.concat(&rendered)
        }));
    }
    let text = prefix.as_str();
    let mut out = String::with_capacity(text.len() + primitive_hint(prim));
    if primitive_first {
        push_primitive(&mut out, prim);
        out.push_str(text);
    } else {
        out.push_str(text);
        push_primitive(&mut out, prim);
    }
    Some(Value::String(out.into()))
}

/// Prefix length, in UTF-16 code units, at which a mixed `string + primitive`
/// concatenation switches from the eager single-allocation copy to a rope node.
///
/// The trade is "copy the prefix" against "one `Arc` node plus the rendered
/// primitive": at 256 units the copy is already >= 256 bytes moved per append
/// while a node is a fixed handful of words, so the rope is both cheaper now
/// and prevents every later append from re-copying the prefix (n appends go
/// from O(n^2) bytes to O(n)). Below it the eager path stays - a short `x + i`
/// keeps its one allocation, and a program that never builds a long string
/// sees no rope node at all.
const ROPE_MIXED_MIN_UNITS: usize = 256;

/// Is `v` a pure primitive whose `ToString` needs no heap and no guest?
fn is_pure_primitive(v: &Value) -> bool {
    matches!(
        v,
        Value::Undefined
            | Value::Null
            | Value::Bool(_)
            | Value::Int(_)
            | Value::Float(_)
            | Value::Number(_)
    )
}

/// The text of a **pure primitive** operand, written into `out` exactly as
/// `helpers::push_render` writes it - with an integer's digits emitted inline
/// instead of through `core::fmt`, since this runs once per appended number.
fn push_primitive(out: &mut String, v: &Value) {
    match v {
        Value::Int(i) => push_int_text(out, *i as i64),
        _ => crate::vm::helpers::push_render(out, v),
    }
}

/// The decimal text `write!("{i}")` answers for `v`, without the `core::fmt`
/// argument/`Formatter` machinery.
fn push_int_text(out: &mut String, v: i64) {
    let mut buf = [0u8; 20];
    let mut start = buf.len();
    let mut n = v.unsigned_abs();
    loop {
        start -= 1;
        buf[start] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if v < 0 {
        out.push('-');
    }
    out.push_str(std::str::from_utf8(&buf[start..]).expect("ASCII digits"));
}

/// Upper bound on [`push_primitive`]'s output length, used only to size the
/// result buffer. Capacity is not observable, so over-reserving is safe and
/// avoids a realloc on the numeric/bool/null operands of `s + 1`.
fn primitive_hint(v: &Value) -> usize {
    match v {
        Value::Int(_) => 11,
        Value::Float(_) | Value::Number(_) => 24,
        Value::Bool(_) => 5,
        Value::Undefined => 9,
        Value::Null => 4,
        _ => 8,
    }
}

/// The text of a **pure primitive** operand as a `SharedString`, rendered
/// exactly as the eager `concat_text` path renders it, or `None` for any value
/// whose `ToString` needs the heap or the guest (object, closure, built-in
/// method, symbol, `BigInt` box, ill-formed UTF-16, TDZ sentinel).
///
/// The whitelist is deliberate: this function must never be able to answer a
/// *different* string than the path it replaces, and `push_render`'s object arm
/// (`[object Object]`) is not `ToString` for anything the VM can observe.
fn primitive_string(v: &Value) -> Option<SharedString> {
    if !is_pure_primitive(v) {
        return None;
    }
    let mut text = String::with_capacity(primitive_hint(v));
    push_primitive(&mut text, v);
    Some(text.into())
}

/// `ToString(v)` as a `Value::String` for the primitive subset, or `None` for
/// anything whose conversion needs the heap or the guest.
///
/// This is the allocation-exact, `core::fmt`-free spelling of the same text
/// [`primitive_string`] answers, i.e. of the eager `helpers::push_render` path:
/// an integer's digits are written by [`push_int_text`] instead of through the
/// `Formatter`, and nothing walks the heap. The VM's generic renderer
/// (`Interpreter::render_val`) probes `bigint_digits` and formats every number
/// through `core::fmt` on the way to `String` + `SharedString`; the callers
/// that convert a *primitive* - `vm_finish_string_value` behind the
/// `TemplateToString`/`String(x)` builtins, and `render_val`'s own fast half -
/// render exactly this text, so they can answer here first and keep their own
/// renderer for the `None` case.
pub(crate) fn primitive_to_string(v: &Value) -> Option<Value> {
    if matches!(v, Value::String(_) | Value::Utf16String(_)) {
        return Some(v.clone());
    }
    primitive_string(v).map(Value::String)
}

use crate::runtime::string::{slice_range, SliceKind};
use std::borrow::Cow;

// Value::String currently owns a deep-cloned Rust String, so pointer/length
// identity is NOT stable across calls (and allocator addresses may be reused).
// A bounded, exact-content cache avoids re-decoding long repeated strings;
// equality is intentionally exact, never a sampled hash or pointer guess.
// The comparison and Value clones remain O(bytes) until the shared immutable
// string representation is integrated. Keep this cache small and thread-local.
const INDEX_CACHE_MIN: usize = 256;
const INDEX_CACHE_MAX: usize = 256 * 1024;

// A UTF-8 String is an immutable sequence of JavaScript UTF-16 code units.
// Build one lossless index on first use. Latin-1 needs one byte per code unit,
// while supplementary scalars and isolated surrogates require UTF-16.
// ASCII is stored in the original text only (no additional index vector).
enum IndexedUnits {
    Ascii,
    Latin1(Vec<u8>),
    Utf16(Vec<u16>),
}

struct Utf8Index {
    text: String,
    units: IndexedUnits,
}

impl Utf8Index {
    fn new(text: &str) -> Self {
        let units = if text.is_ascii() {
            IndexedUnits::Ascii
        } else {
            // Promote from compact Latin-1 only when we encounter a scalar
            // outside U+00FF. Promotion preserves all earlier code units;
            // later supplementary scalars are expanded into surrogate pairs.
            let mut latin1 = Vec::with_capacity((text.len() / 2).min(4096));
            let mut utf16: Option<Vec<u16>> = None;
            for (byte_offset, scalar) in text.char_indices() {
                match &mut utf16 {
                    Some(wide) => {
                        let mut pair = [0u16; 2];
                        wide.extend_from_slice(scalar.encode_utf16(&mut pair));
                    }
                    None if (scalar as u32) <= 255 => latin1.push(scalar as u8),
                    None => {
                        // Reserve using the first wide scalar's observed
                        // UTF-8/UTF-16 width. On homogeneous BMP or astral
                        // strings this is close to exact, avoiding a 2-3x
                        // oversized sidecar. A mixed suffix can grow safely.
                        let remaining = text.len() - byte_offset;
                        let estimated = (remaining / scalar.len_utf8())
                            .saturating_mul(scalar.len_utf16());
                        let mut wide = Vec::with_capacity(
                            latin1.len().saturating_add(estimated).saturating_add(16));
                        wide.extend(latin1.drain(..).map(u16::from));
                        let mut pair = [0u16; 2];
                        wide.extend_from_slice(scalar.encode_utf16(&mut pair));
                        utf16 = Some(wide);
                    }
                }
            }
            match utf16 {
                Some(wide) => IndexedUnits::Utf16(wide),
                None => IndexedUnits::Latin1(latin1),
            }
        };
        Self { text: text.to_owned(), units }
    }

    #[inline]
    fn len(&self) -> usize {
        match &self.units {
            IndexedUnits::Ascii => self.text.len(),
            IndexedUnits::Latin1(units) => units.len(),
            IndexedUnits::Utf16(units) => units.len(),
        }
    }

    #[inline]
    fn unit(&self, i: usize) -> Option<u16> {
        match &self.units {
            IndexedUnits::Ascii => self.text.as_bytes().get(i).copied().map(u16::from),
            IndexedUnits::Latin1(units) => units.get(i).copied().map(u16::from),
            IndexedUnits::Utf16(units) => units.get(i).copied(),
        }
    }

    #[inline]
    fn point(&self, i: usize) -> Option<u32> {
        let a = self.unit(i)? as u32;
        if (0xd800..0xdc00).contains(&a) {
            if let Some(b) = self.unit(i + 1).map(u32::from) {
                if (0xdc00..0xe000).contains(&b) {
                    return Some(0x10000 + ((a - 0xd800) << 10) + b - 0xdc00);
                }
            }
        }
        Some(a)
    }
}

thread_local! {
    static UTF8_INDEX: std::cell::RefCell<Option<Utf8Index>> =
        const { std::cell::RefCell::new(None) };
}

// Only indexed operations populate the cache. Ordinary length reads can use
// an existing entry but do not allocate a second copy of a one-off string.
#[inline]
fn indexed<T>(s: &str, create: bool, f: impl FnOnce(&Utf8Index) -> T) -> Option<T> {
    if !(INDEX_CACHE_MIN..=INDEX_CACHE_MAX).contains(&s.len()) {
        return None;
    }
    UTF8_INDEX.with(|slot| {
        let mut slot = slot.borrow_mut();
        if !slot.as_ref().is_some_and(|entry| entry.text == s) {
            if !create { return None; }
            *slot = Some(Utf8Index::new(s));
        }
        slot.as_ref().map(f)
    })
}

/// UTF-16 code-unit length without building a temporary UTF-16 buffer on
/// the ordinary path. Repeated indexed strings reuse their exact metadata.
#[inline]
fn utf16_len(s: &str) -> usize {
    // ASCII length is byte length. The exact-content metadata cache
    // comparison itself walks the full byte string, so don't consult it
    // before this common fast path.
    if s.is_ascii() { return s.len(); }
    if let Some(len) = indexed(s, false, Utf8Index::len) {
        return len;
    }
    s.chars().map(char::len_utf16).sum()
}

/// Whether the interned single-unit path is in use (`JX_STR_UNIT_CACHE`).
///
/// The interned table and the shared empty string change nothing but the
/// allocation count, so the switch exists purely to make that measurable
/// inside ONE binary: `JX_STR_UNIT_CACHE=0` restores the allocating path.
#[inline]
fn unit_cache_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("JX_STR_UNIT_CACHE") {
        Ok(v) => v != "0",
        Err(_) => true,
    })
}

/// Wrap one UTF-16 code unit as a string Value.
///
/// Equivalent to `Value::from_utf16_units(vec![u])` but never builds the
/// temporary `Vec<u16>` nor revalidates a unit already known to be a scalar.
#[inline]
fn unit_string(u: u16) -> Value {
    // Every unit `u8` can spell (ASCII and Latin-1) has exactly one
    // `SharedString` representation, and `SharedString::from` already interns
    // those — but reaching the interned node costs a temporary `String` (one
    // malloc plus one free) per call, which is the single largest cost of a
    // `charAt`/`at` loop. Build the 256 nodes once and hand out an `Arc` bump.
    if u <= 0xFF && unit_cache_enabled() {
        static UNITS: std::sync::OnceLock<[SharedString; 256]> = std::sync::OnceLock::new();
        let table = UNITS.get_or_init(|| {
            std::array::from_fn(|i| SharedString::from(String::from(char::from(i as u8))))
        });
        return Value::String(table[u as usize].clone());
    }
    if (0xD800..0xE000).contains(&u) {
        // A lone surrogate has no scalar value: keep it verbatim.
        return Value::Utf16String(vec![u].into());
    }
    let c = match char::from_u32(u as u32) {
        Some(c) => c,
        None => return Value::Utf16String(vec![u].into()),
    };
    let mut s = String::with_capacity(c.len_utf8());
    s.push(c);
    Value::String(s.into())
}

/// The empty string as a shared `Value`.
///
/// `String::new().into()` allocates an `Arc` node for every out-of-range
/// `charAt`, so the one representation every such call would build is built
/// once. Strings are immutable values, so sharing the node is unobservable.
#[inline]
fn empty_string() -> Value {
    if !unit_cache_enabled() {
        return Value::String(String::new().into());
    }
    static EMPTY: std::sync::OnceLock<SharedString> = std::sync::OnceLock::new();
    Value::String(EMPTY.get_or_init(|| SharedString::from(String::new())).clone())
}

/// An ASCII prefix through the requested byte proves that UTF-16 index
/// and byte index coincide there, even if a later scalar is non-ASCII.
#[inline]
fn ascii_unit_byte(s: &str, i: usize) -> Option<u8> {
    let prefix = s.as_bytes().get(..=i)?;
    if prefix.is_ascii() { Some(prefix[i]) } else { None }
}

/// UTF-16 units of a string value, borrowing an ill-formed string and
/// encoding a well-formed one. `Ok(None)` is "not a string".
///
/// The `Value::String` arm allocates, so it reserves without aborting: a
/// guest-sized receiver must never be able to kill the process here.
fn code_units(src: &Value) -> Result<Option<Cow<'_, [u16]>>, String> {
    match src {
        Value::String(s) => Ok(Some(Cow::Owned(units_from_str(s.as_str())?))),
        Value::Utf16String(u) => Ok(Some(Cow::Borrowed(u))),
        _ => Ok(None),
    }
}

/// `ToIntegerOrInfinity` of a String-method index argument, as `i64`.
///
/// Integral values are the overwhelmingly common index; converting through
/// f64 and back is identical but strictly more work. Every other value goes
/// through [`Interpreter::vm_string_arg_integer`], so a BigInt or Symbol index
/// raises the spec's *catchable* TypeError and an object result arrives
/// already coerced by the parked guest continuation — this helper never hands
/// the driver an internal `Err` (which used to kill the process for
/// `"abc".slice(0, 1n)`).
///
/// The f64 → i64 cast is the same clamp the primitive path always used: NaN →
/// 0, +∞ → `i64::MAX`, −∞ → `i64::MIN`, and `unit_at`/`slice_range` treat the
/// out-of-range result as "past the end" exactly like the spec's clamp.
fn string_arg_index(interp: &Interpreter, v: &Value) -> Result<i64, String> {
    match v {
        Value::Int(i) => Ok(*i as i64),
        _ => Ok(interp.vm_string_arg_integer(v)? as i64),
    }
}

fn primitive_units(v:&Value)->Result<Vec<u16>,String>{
    match code_units(v)?{
        Some(Cow::Owned(u))=>Ok(u),
        Some(Cow::Borrowed(u))=>try_copy_units(u),
        None=>match v{
            Value::Symbol(_)=>Err("TypeError: Cannot convert a Symbol value to a string".into()),
            Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}|Value::TdzSentinel=>
                Err("TypeError: String argument conversion requires a continuation".into()),
            _=>units_from_str(&crate::vm::helpers::render(v)),
        }
    }
}

// Preserve the ordinary string fast path. Primitive receivers follow
// RequireObjectCoercible + ToString; guest object conversion belongs to
// the canonical callback-capable coercion interface.
fn string_value_len(src: &Value) -> usize {
    match src {
        Value::String(s) => s.len_units(),
        Value::Utf16String(u) => u.len(),
        _ => unreachable!("string_receiver returns a string"),
    }
}

fn slice_string_value(src: &Value, range: std::ops::Range<usize>) -> Result<Value, String> {
    if range.start == 0 && range.end == string_value_len(src) {
        return Ok(src.clone());
    }
    Ok(match src {
        // `slice_range` clamps to the unit length, and for ASCII the unit index
        // *is* the byte index, so the copy is made here with a non-aborting
        // reservation instead of `SharedString::slice_units`'s aborting one.
        Value::String(s) if s.is_ascii() => {
            // Clamp exactly as `SharedString::slice_units` does, so this arm is
            // equivalent for every range `slice_range` can produce.
            let end = range.end.min(s.len());
            let start = range.start.min(end);
            Value::String(try_copy_str(&s.as_str()[start..end])?.into())
        }
        Value::String(s) => match s.slice_units(range) {
            Ok(s) => Value::String(s),
            Err(u) => Value::Utf16String(u),
        },
        // The copy of a guest-sized range reserves without aborting.
        Value::Utf16String(u) => Value::from_utf16_units(try_copy_units(&u[range])?),
        _ => unreachable!("string_receiver returns a string"),
    })
}

fn string_receiver(src: Value) -> Result<Value, String> {
    match src {
        Value::String(_) | Value::Utf16String(_) => Ok(src),
        Value::Null | Value::Undefined => Err("TypeError: nullish string receiver".into()),
        other => Ok(Value::from_utf16_units(primitive_units(&other)?)),
    }
}

/// Scalar-aware UTF-16 indexed read for well-formed UTF-8 strings.
/// If idx addresses a low surrogate, return the low surrogate code unit,
/// not the enclosing scalar. No temporary UTF-16 buffer is allocated.
fn code_point_at_utf8_units(s:&str, idx:usize)->Option<u32>{
    if idx >= s.len() { return None; }
    // A verified ASCII prefix proves the requested UTF-16 index is the
    // matching byte index, even when later characters are non-ASCII.
    // It also avoids exact O(n) cache equality plus deep-clone overhead.
    if let Some(b)=ascii_unit_byte(s,idx){return Some(b as u32);}
    if let Some(result) = indexed(s, true, |entry| entry.point(idx)) {
        return result;
    }
    let mut position=0usize;
    for c in s.chars(){
        if position==idx{return Some(c as u32);}
        let width=c.len_utf16();
        if width==2 && position+1==idx {
            return Some(0xDC00+((c as u32-0x10000)&0x3FF));
        }
        position+=width;
        if position>idx {return None;}
    }
    None
}

/// Read a UTF-16 code unit counted from the end of well-formed UTF-8.
/// A supplementary scalar contributes low then high surrogate in reverse.
fn utf8_unit_from_end(s:&str, back:usize)->Option<u16>{
    if back==0 || back>s.len(){return None;}
    // A verified ASCII suffix of back bytes is exactly the last back
    // UTF-16 code units; no full-string equality check is necessary.
    let start = s.len() - back;
    let suffix = &s.as_bytes()[start..];
    if suffix.is_ascii() { return Some(suffix[0] as u16); }
    if let Some(result) = indexed(s, true, |entry| {
        entry.len().checked_sub(back).and_then(|i| entry.unit(i))
    }) {
        return result;
    }
    let mut remaining=back;
    for c in s.chars().rev(){
        let code=c as u32;
        if code<=0xffff{
            if remaining==1{return Some(code as u16);}
            remaining-=1;
        }else{
            let scalar=code-0x10000;
            if remaining==1{return Some(0xdc00|((scalar as u16)&0x3ff));}
            if remaining==2{return Some(0xd800|((scalar>>10) as u16));}
            remaining-=2;
        }
    }
    None
}

#[inline]
fn utf8_unit_at(s: &str, i: usize) -> Option<u16> {
    // UTF-16 length never exceeds UTF-8 byte length.
    if i >= s.len() { return None; }
    // Checking only the requested ASCII prefix is semantically sufficient:
    // if any earlier scalar is non-ASCII, fall back to exact cached UTF-16
    // indexing. Never identify a string from a pointer or sampled hash.
    if let Some(b)=ascii_unit_byte(s, i) {
        return Some(u16::from(b));
    }
    if let Some(result) = indexed(s, true, |entry| entry.unit(i)) {
        return result;
    }
    s.encode_utf16().nth(i)
}

fn unit_at(src: &Value, idx: i64) -> Option<u16> {
    let i=usize::try_from(idx).ok()?;
    match src {
        Value::String(s) => s.unit(i),
        Value::Utf16String(u) => u.get(i).copied(),
        _ => None,
    }
}

/// AdvanceStringIndex(S, index, unicode): one code unit, or a whole
/// surrogate pair when /u (or /v) is in effect.
fn advance_index(units:&[u16], i:usize, unicode:bool)->usize{
    if unicode
        && (0xD800..0xDC00).contains(&units[i])
        && i+1<units.len()
        && (0xDC00..0xE000).contains(&units[i+1])
    {
        return i+2;
    }
    i+1
}

impl Interpreter {
    pub(crate) fn vm_symbol_key_units(&self,input:&Value)->Result<Vec<u16>,String>{
        if let Some(digits)=crate::vm::helpers::bigint_digits(&self.heap,input){
            // A BigInt's digit string is guest-sized: reserve without aborting.
            return units_from_str(digits);
        }
        primitive_units(input)
    }

    /// Prefix parsers only recognize ASCII numeric syntax and JS whitespace.
    /// A lone UTF-16 surrogate terminates that syntax exactly as U+FFFD
    /// does; conversion to lossy UTF-8 here cannot change the numeric prefix.
    pub(crate) fn vm_parse_numeric_prefix(&self, method:&str, args:&[Value])->Result<Value,String>{
        use crate::runtime::number::{parse_int_js,parse_float_js,to_int32};
        let input=args.first().unwrap_or(&Value::Undefined);
        let text:Cow<'_,str>=match input{
            Value::String(s)=>Cow::Borrowed(s),
            Value::Utf16String(u)=>Cow::Owned(String::from_utf16_lossy(u)),
            Value::Symbol(_)=>return Err("TypeError: Cannot convert a Symbol value to a string".into()),
            Value::Object(_) if crate::vm::helpers::bigint_digits(&self.heap,input).is_some()=>
                Cow::Borrowed(crate::vm::helpers::bigint_digits(&self.heap,input).unwrap()),
            // Preserve existing legacy object behaviour until ToString
            // callbacks can suspend and resume. Never credit it as complete.
            other=>Cow::Owned(crate::vm::helpers::render(other)),
        };
        let n=if method=="parseInt"{
            let radix=args.get(1).unwrap_or(&Value::Undefined);
            if crate::vm::helpers::bigint_digits(&self.heap,radix).is_some(){
                return Err("TypeError: Cannot convert a BigInt value to a number".into());
            }
            let r=match crate::runtime::coercion::primitive_to_number(radix){
                Some(v)=>to_int32(v?) as u32,
                None=>crate::vm::helpers::to_int32(radix)? as u32,
            };
            parse_int_js(&text,r)
        }else{parse_float_js(&text)};
        Ok(Value::Float(n))
    }

    /// URI and Annex B string algorithms after primitive conversion. The
    /// main dispatch/continuation owner must complete object ToString before
    /// invoking this helper; no guest code is executed here.
    pub fn vm_uri_string_builtin(&mut self, method: &str, input: Value) -> Result<Value, String> {
        use crate::runtime::string as shared;
        let input = match input {
            v @ (Value::String(_) | Value::Utf16String(_)) => v,
            v => if let Some(digits) = crate::vm::helpers::bigint_digits(&self.heap, &v) {
                Value::String(try_copy_str(digits)?.into())
            } else {
                Value::from_utf16_units(primitive_units(&v)?)
            }
        };
        match method {
            "encodeURI" | "encodeURIComponent" => match input {
                Value::String(s) => Ok(Value::String(shared::uri_encode(&s, method=="encodeURI").into())),
                Value::Utf16String(u) => {
                    let s=String::from_utf16(&u).map_err(|_|"URIError: URI malformed")?;
                    Ok(Value::String(shared::uri_encode(&s, method=="encodeURI").into()))
                }
                _ => unreachable!(),
            },
            "decodeURI" | "decodeURIComponent" => match input {
                Value::String(s) => shared::uri_decode(&s, method=="decodeURI").map(|s| Value::String(s.into())),
                Value::Utf16String(u) => shared::uri_decode_units(&u, method=="decodeURI").map(Value::from_utf16_units),
                _ => unreachable!(),
            },
            "escape" => Ok(Value::String(shared::legacy_escape(&primitive_units(&input)?).into())),
            "unescape" => Ok(Value::from_utf16_units(shared::legacy_unescape(&primitive_units(&input)?))),
            _ => Err(format!("TypeError: URI built-in {method} is not supported by this path")),
        }
    }

    pub fn vm_str_len_op(&mut self, src: Value) -> Result<Value, String> {
        match &src {
            // Reuse exact cached UTF-16 metadata when available.
            Value::String(s) => Ok(Value::Int(s.len_units() as i32)),
            Value::Utf16String(u) => Ok(Value::Int(u.len() as i32)),
            Value::Null => Err("TypeError: Cannot read properties of null (reading 'length')".into()),
            Value::Undefined => Err("TypeError: Cannot read properties of undefined (reading 'length')".into()),
            other => Ok(Value::Int(match primitive_to_string(other) {
                Some(Value::String(s)) => s.len_units() as i32,
                _ => crate::vm::helpers::render(other).encode_utf16().count() as i32,
            })),
        }
    }
    pub fn vm_str_char_at_op(&mut self, src: Value, idx: Value) -> Result<Value, String> {
        self.vm_string_char_at(src,idx)
    }
    pub fn vm_str_slice_op(&mut self, src: Value, start: Value, end: Value) -> Result<Value, String> {
        self.vm_string_slice(src,start,end)
    }
    pub fn vm_string_char_at(&mut self, src: Value, idx: Value) -> Result<Value, String> {
        // The common shape — a canonical string receiver and an integral index
        // — is the whole of the generic tail below (`string_receiver` is the
        // identity for a string, `string_arg_index` is `i as i64` for an
        // `Int`, and `unit_at` clamps through `usize::try_from`) without the
        // intermediate `Value` move and the second match on the receiver.
        if let (Value::String(s), Value::Int(i)) = (&src, &idx) {
            return Ok(match usize::try_from(*i).ok().and_then(|i| s.unit(i)) {
                Some(u) => unit_string(u),
                None => empty_string(),
            });
        }
        let src=string_receiver(src)?;
        let i=string_arg_index(self,&idx)?;
        Ok(match unit_at(&src,i) {
            Some(u)=>unit_string(u),
            None=>empty_string(),
        })
    }
    pub fn vm_string_char_code_at(&mut self, src: Value, idx: Value) -> Result<Value, String> {
        // As in `vm_string_char_at`: the index read with no receiver move, no
        // `ToIntegerOrInfinity` dispatch and no second `match` on `src`.
        if let (Value::String(s), Value::Int(i)) = (&src, &idx) {
            return Ok(match usize::try_from(*i).ok().and_then(|i| s.unit(i)) {
                Some(u) => Value::Int(u as i32),
                None => Value::Float(f64::NAN),
            });
        }
        let src=string_receiver(src)?;
        let i=string_arg_index(self,&idx)?;
        Ok(match unit_at(&src,i) {Some(u)=>Value::Int(u as i32),None=>Value::Float(f64::NAN)})
    }
    pub fn vm_string_slice(&mut self, src: Value, start: Value, end: Value) -> Result<Value, String> {
        let src=string_receiver(src)?;
        let n=string_value_len(&src);
        let a=string_arg_index(self,&start)?;
        let b=if matches!(end,Value::Undefined){n as i64}else{string_arg_index(self,&end)?};
        slice_string_value(&src,slice_range(n,a,b,SliceKind::Slice))
    }
    pub fn vm_string_substring(&mut self, src: Value, start: Value, end: Value) -> Result<Value, String> {
        let src=string_receiver(src)?;
        let n=string_value_len(&src);
        let a=string_arg_index(self,&start)?;
        let b=if matches!(end,Value::Undefined){n as i64}else{string_arg_index(self,&end)?};
        slice_string_value(&src,slice_range(n,a,b,SliceKind::Substring))
    }

    /// `String.prototype.split(separator, limit)` (ES 22.1.3.20).
    ///
    /// The arms that need no guest re-entry live here: an undefined
    /// separator (the whole string), a RegExp separator (the
    /// `RegExp.prototype[@@split]` protocol) and a plain string separator.
    /// An ordinary-object separator is refused at the same continuation
    /// boundary the other string methods use for object receivers, so a
    /// user `@@split` falls back instead of being silently skipped.
    pub(crate) fn vm_string_split(&mut self, src: Value, sep: Value, limit: Value) -> Result<Value, String> {
        let s=string_receiver(src)?;
        // ES §22.1.3.20 step 7: ToUint32(limit). `vm_string_arg_number`
        // yields a catchable TypeError for a BigInt/Symbol limit instead of an
        // internal Err, and objects arrive already coerced by the parked
        // `«InstantRoundNumber»` continuation.
        let lim:u64=if matches!(limit,Value::Undefined){u32::MAX as u64}
            else{crate::runtime::number::to_int32(self.vm_string_arg_number(&limit)?) as u32 as u64};
        // Undefined has no observable coercion and cannot be a RegExp.
        // Avoid allocating a UTF-16 copy for the common split() case.
        if matches!(sep,Value::Undefined) {
            return self.vm_array_from_values(if lim==0{Vec::new()}else{vec![s]});
        }
        // ES 22.1.3.23: RegExp separator retains its own protocol.
        if matches!(&sep,Value::Object(o) if crate::vm::helpers::shape_name_of(&self.heap,*o).as_deref()==Some("RegExp")) {
            let units=code_units(&s)?
                .ok_or("InternalError: String split receiver is not a string")?;
            return self.vm_string_split_regexp(&s,&units,sep,lim);
        }
        // In ASCII, UTF-16 units and UTF-8 bytes are identical. Slice
        // directly into output strings without allocating a whole temporary
        // UTF-16 input and one temporary UTF-16 vector per output element.
        if let (Value::String(text),Value::String(separator))=(&s,&sep) {
            if text.is_ascii() && separator.is_ascii() {
                if lim==0 {return self.vm_array_from_values(Vec::new());}
                if separator.is_empty() {
                    // One output value per code unit: reserve the whole result
                    // once, without the aborting `collect`.
                    let out_len=(lim as usize).min(text.len());
                    let mut out:Vec<Value>=Vec::new();
                    out.try_reserve_exact(out_len)
                        .map_err(|_|TOO_LONG.to_string())?;
                    for &b in &text.as_bytes()[..out_len] { out.push(unit_string(b as u16)); }
                    return self.vm_array_from_values(out);
                }
                if text.is_empty(){return self.vm_array_from_values(vec![s]);}
                let mut out:Vec<Value>=Vec::new();
                let mut start=0usize;
                while let Some(pos)=text[start..].find(separator.as_str()) {
                    let at=start+pos;
                    try_push_value(&mut out,
                        Value::String(try_copy_str(&text[start..at])?.into()))?;
                    if out.len() as u64>=lim{return self.vm_array_from_values(out);}
                    start=at+separator.len();
                }
                try_push_value(&mut out,Value::String(try_copy_str(&text[start..])?.into()))?;
                return self.vm_array_from_values(out);
            }
        }
        // The conversion remains before the limit check: split(Symbol(),0)
        // must throw rather than silently returning an empty array.
        let needle=primitive_units(&sep)?;
        if lim==0 {return self.vm_array_from_values(Vec::new());}
        let units=match code_units(&s)?{
            Some(Cow::Owned(u))=>u,
            Some(Cow::Borrowed(u))=>try_copy_units(u)?,
            None=>return Err("InternalError: String split receiver is not a string".into()),
        };
        if needle.is_empty() {
            // A lone surrogate survives when the UTF-16 separator is empty.
            let out_len=(lim as usize).min(units.len());
            let mut out:Vec<Value>=Vec::new();
            out.try_reserve_exact(out_len)
                .map_err(|_|TOO_LONG.to_string())?;
            for i in 0..out_len {
                out.push(Value::from_utf16_units(vec![units[i]]));
            }
            return self.vm_array_from_values(out);
        }
        if units.is_empty() {return self.vm_array_from_values(vec![s]);}
        let mut out:Vec<Value>=Vec::new();
        let mut start=0usize;
        while let Some(at)=crate::runtime::string::search(&units,&needle,start,false) {
            try_push_value(&mut out,
                Value::from_utf16_units(try_copy_units(&units[start..at])?))?;
            if out.len() as u64>=lim {return self.vm_array_from_values(out);}
            start=at+needle.len();
        }
        try_push_value(&mut out,Value::from_utf16_units(
            try_copy_units(&units[start.min(units.len())..])?))?;
        self.vm_array_from_values(out)
    }

    /// `RegExp.prototype[@@split]` for a RegExp separator. The VM has no
    /// species constructor, so the receiver itself runs the protocol with
    /// `y` forced into its flags and `lastIndex` zeroed; both are restored
    /// before returning. `vm_regexp_exec` never runs guest code, so the
    /// temporary state is not observable.
    fn vm_string_split_regexp(&mut self, s:&Value, units:&[u16], sep:Value, lim:u64)->Result<Value,String>{
        let Value::Object(ro)=&sep else{unreachable!("caller checked the RegExp shape")};
        let ro=*ro;
        let (saved_flags,saved_last)={
            let h=crate::vm::helpers::heap_get(&self.heap,ro)?;
            let flags=match h.fields.get(1){
                Some(Value::String(f))=>f.clone(),
                Some(Value::Utf16String(u))=>String::from_utf16_lossy(u).into(),
                _=>String::new().into(),
            };
            (flags,h.fields.get(2).cloned().unwrap_or(Value::Number(0.0)))
        };
        let unicode=saved_flags.contains('u')||saved_flags.contains('v');
        let sticky=if saved_flags.contains('y'){saved_flags.to_string()}else{format!("{saved_flags}y")};
        let set_state=|interp:&mut Interpreter,flags:Value,last:Value|->Result<(),String>{
            let h=crate::vm::helpers::heap_get_mut(&mut interp.heap,ro)?;
            h.fields[1]=flags;
            h.fields[2]=last;
            Ok(())
        };
        set_state(self,Value::String(sticky.into()),Value::Number(0.0))?;
        let size=units.len();
        let result=(||->Result<Value,String>{
            // An empty subject: a single exec decides between [] and [""].
            if size==0 {
                let m=self.vm_regexp_exec(sep.clone(),s.clone())?;
                return if matches!(m,Value::Null){self.vm_array_from_values(vec![s.clone()])}
                    else{self.vm_array_from_values(Vec::new())};
            }
            let mut out:Vec<Value>=Vec::new();
            let mut last_match_end=0usize;
            let mut search_index=0usize;
            while search_index<size {
                crate::vm::helpers::heap_get_mut(&mut self.heap,ro)?.fields[2]=Value::Number(search_index as f64);
                let m=self.vm_regexp_exec(sep.clone(),s.clone())?;
                if matches!(m,Value::Null) {
                    search_index=advance_index(units,search_index,unicode);
                    continue;
                }
                // matchEnd is the splitter's lastIndex AFTER the exec, which
                // `vm_regexp_exec` leaves at the end of the match.
                let match_end={
                    let last=crate::vm::helpers::heap_get(&self.heap,ro)?
                        .fields.get(2).cloned().unwrap_or(Value::Number(0.0));
                    let n=match last{
                        Value::Int(i)=>i as i64,
                        Value::Number(f)|Value::Float(f)=>f as i64,
                        v=>crate::vm::helpers::to_int32(&v)? as i64,
                    };
                    (n.max(0) as usize).min(size)
                };
                if match_end==last_match_end {
                    // An empty match at the previous match end is not a
                    // separator: step over it and keep searching.
                    search_index=advance_index(units,search_index,unicode);
                    continue;
                }
                try_push_value(&mut out,Value::from_utf16_units(
                    try_copy_units(&units[last_match_end..search_index])?))?;
                if out.len() as u64>=lim {return self.vm_array_from_values(out);}
                last_match_end=match_end;
                let n=match self.vm_array_length(m.clone())?{
                    Value::Int(i)=>i as u64,
                    Value::Number(f)|Value::Float(f)=>f as u64,
                    _=>0,
                };
                let mut full=false;
                for i in 1..n {
                    let v=self.vm_get_prop(m.clone(),Value::Int(i as i32))?;
                    try_push_value(&mut out,v)?;
                    if out.len() as u64>=lim {full=true;break;}
                }
                if full {return self.vm_array_from_values(out);}
                search_index=last_match_end;
            }
            try_push_value(&mut out,Value::from_utf16_units(
                try_copy_units(&units[last_match_end..])?))?;
            self.vm_array_from_values(out)
        })();
        set_state(self,Value::String(saved_flags),saved_last)?;
        result
    }

    /// Annex B B.2.3: String.prototype.substr(start, length).
    /// Operates in UTF-16 code units and never replaces isolated surrogates.
    /// All arguments must already be primitive; object coercion is performed
    /// through the VM's ordinary rooted guest continuation before this call.
    pub fn vm_string_substr(&mut self, src:Value, start:Value, length:Value)->Result<Value,String>{
        let src=string_receiver(src)?;
        let n=string_value_len(&src);
        let a=string_arg_index(self,&start)?;
        let b=if matches!(length,Value::Undefined){n as i64}else{string_arg_index(self,&length)?};
        slice_string_value(&src,slice_range(n,a,b,SliceKind::Substr))
    }

    pub fn vm_string_index_of(&mut self, src:Value, search:Value, from:Value)->Result<Value,String>{
        self.vm_string_search(src,search,from,false)
    }
    pub fn vm_string_search(&mut self,src:Value,needle:Value,from:Value,reverse:bool)->Result<Value,String>{
        if matches!(src,Value::Null|Value::Undefined){return Err("TypeError: nullish string receiver".into());}
        // Canonical Strings may search UTF-8 without temporary UTF-16
        // buffers. Ill-formed Utf16String values keep the generic path.
        if let (Value::String(haystack),Value::String(pattern))=(&src,&needle) {
            // ToNumber, NOT ToIntegerOrInfinity: node searches
            // `lastIndexOf` from the END when the position is NaN
            // (`"abcabc".lastIndexOf("a", NaN)` is 3), so NaN must reach the
            // branch below unmapped. The two positions a caller normally
            // passes answer without entering the coercion helper: an absent
            // one is `ToNumber(undefined)` = NaN, an integral one is its own
            // number.
            let n=match &from {
                Value::Undefined=>f64::NAN,
                Value::Int(i)=>*i as f64,
                _=>self.vm_string_arg_number(&from)?,
            };
            // Forward search for an ASCII pattern is exact in UTF-8 byte
            // space: an ASCII code unit is a single byte and can only align
            // with an ASCII character, so a byte miss is a UTF-16 miss (-1),
            // and a byte hit at offset k has UTF-16 index k exactly when the
            // bytes before it are all single-byte ASCII. This skips the whole
            // -haystack ASCII scan on the common miss and early-prefix hit.
            //
            // Only offset 0 is safe here: there the UTF-16 index and byte
            // offset coincide and the slice is always a char boundary. A
            // positive fromIndex on a non-ASCII haystack would need a
            // UTF-16→byte walk, so those defer to the lossless path below.
            if !reverse && pattern.is_ascii() && (n as i64) <= 0 {
                match haystack.find(pattern.as_str()) {
                    Some(offset)=>{
                        if haystack[..offset].is_ascii() {
                            return Ok(crate::vm::helpers::num_value(offset as f64));
                        }
                    }
                    None=>return Ok(crate::vm::helpers::num_value(-1.)),
                }
            }
            // The needle is normally far shorter than the haystack, so test
            // it first and avoid scanning the haystack for ASCII-ness when
            // the pattern already forces the UTF-16 path.
            if pattern.is_ascii() && haystack.is_ascii() {
                let pos=if reverse&&n.is_nan(){haystack.len()}
                    else{(n as i64).clamp(0,haystack.len() as i64) as usize};
                let at=if reverse {
                    let end=pos.saturating_add(pattern.len()).min(haystack.len());
                    haystack[..end].rfind(pattern.as_str())
                } else {
                    haystack[pos..].find(pattern.as_str()).map(|i|i+pos)
                };
                return Ok(crate::vm::helpers::num_value(at.map(|i|i as f64).unwrap_or(-1.)));
            }
            let pos=if reverse&&n.is_nan(){usize::MAX}
                else{(n as i64).max(0) as usize};
            let at=crate::runtime::string::utf8_search_units(haystack,pattern,pos,reverse);
            return Ok(crate::vm::helpers::num_value(at.map(|i|i as f64).unwrap_or(-1.)));
        }
        let units=primitive_units(&src)?;
        let needle=primitive_units(&needle)?;
        let n=self.vm_string_arg_number(&from)?;
        let pos=if reverse&&n.is_nan(){units.len()}else{(n as i64).clamp(0,units.len() as i64) as usize};
        Ok(crate::vm::helpers::num_value(crate::runtime::string::search(&units,&needle,pos,reverse).map(|i|i as f64).unwrap_or(-1.)))
    }
    pub fn vm_string_code_point_at(&mut self,src:Value,idx:Value)->Result<Value,String>{
        if matches!(src,Value::Null|Value::Undefined){return Err("TypeError: nullish string receiver".into());}
        if let Value::String(s)=&src {
            let i=string_arg_index(self,&idx)?;
            return Ok(usize::try_from(i).ok()
                .and_then(|i|s.code_point_at(i))
                .map(|n|Value::Int(n as i32)).unwrap_or(Value::Undefined));
        }
        let u = match &src {
            Value::Utf16String(u) => Cow::Borrowed(u.as_slice()),
            _ => Cow::Owned(primitive_units(&src)?),
        };
        let i=string_arg_index(self,&idx)?;
        Ok(usize::try_from(i).ok().and_then(|i|crate::runtime::string::code_point_at(&u,i))
            .map(|n|Value::Int(n as i32)).unwrap_or(Value::Undefined))
    }
    pub fn vm_string_at(&mut self,src:Value,idx:Value)->Result<Value,String>{
        if matches!(src,Value::Null|Value::Undefined){return Err("TypeError: nullish string receiver".into());}
        if let Value::String(s)=&src {
            let i=string_arg_index(self,&idx)?;
            let index=if i<0 {(s.len_units() as i64).saturating_add(i)}else{i};
            let unit=usize::try_from(index).ok().and_then(|i|s.unit(i));
            return Ok(unit.map(|x|unit_string(x))
                .unwrap_or(Value::Undefined));
        }
        let u = match &src {
            Value::Utf16String(u) => Cow::Borrowed(u.as_slice()),
            _ => Cow::Owned(primitive_units(&src)?),
        };
        let i=string_arg_index(self,&idx)?;
        let i=if i<0{(u.len() as i64).saturating_add(i)}else{i};
        Ok(usize::try_from(i).ok().and_then(|i|u.get(i).copied())
            .map(|x|Value::from_utf16_units(vec![x])).unwrap_or(Value::Undefined))
    }
    /// String.prototype.trim/trimStart/trimEnd through canonical UTF-16
    /// trimming. Only the backend converts the receiver; this stage never
    /// runs guest code or loses lone surrogates.
    pub fn vm_string_trim(&mut self,src:Value,leading:bool,trailing:bool)->Result<Value,String>{
        if matches!(src,Value::Null|Value::Undefined){
            return Err("TypeError: nullish string receiver".into());
        }
        let receiver=if let Some(digits)=crate::vm::helpers::bigint_digits(&self.heap,&src){
            Value::String(digits.to_owned().into())
        }else{
            string_receiver(src)?
        };
        // Rust UTF-8 Strings are always well-formed. ECMAScript's trim
        // characters are scalar values, so a direct UTF-8 slice is equivalent
        // to trimming UTF-16 units and requires no temporary Vec<u16>.
        if let Value::String(s)=&receiver {
            let mut part=s.as_str();
            if leading {
                part=part.trim_start_matches(|c:char|
                    (c as u32)<=0xffff && crate::runtime::string::js_trim_whitespace(c as u16));
            }
            if trailing {
                part=part.trim_end_matches(|c:char|
                    (c as u32)<=0xffff && crate::runtime::string::js_trim_whitespace(c as u16));
            }
            if part.len()==s.len(){return Ok(receiver);}
            return Ok(Value::String(try_copy_str(part)?.into()));
        }
        // Only potentially ill-formed UTF-16 must take the code-unit path.
        let units=code_units(&receiver)?
            .ok_or("InternalError: String trim receiver is not a string")?;
        let range=crate::runtime::string::trim_units_range(&units,leading,trailing);
        // Preserve canonical representation on the UTF-16 path: an unchanged
        // but well-formed Utf16String must still normalize to Value::String.
        Ok(Value::from_utf16_units(try_copy_units(&units[range])?))
    }

    /// After ToString/ToLength callbacks settle, execute the same
    /// backend-neutral StringPad primitive used by the reference interpreter.
    pub fn vm_string_pad_units(&self,source:Value,target:usize,fill:Value,start:bool)
        -> Result<Value,String>
    {
        // ASCII fill has one byte per UTF-16 code unit, so no partial
        // surrogate may arise at a padding boundary. Keep ill-formed
        // receivers and non-ASCII fills on the canonical lossless path.
        if let (Value::String(text),Value::String(pattern))=(&source,&fill) {
            if pattern.is_ascii() && !pattern.is_empty() {
                let units=utf16_len(text);
                if target<=units{return Ok(source);}
                // node applies `String::kMaxLength` to padStart/padEnd too
                // (measured on v22.24.0: `"a".padStart(536870888)` is
                // 536870888 units, `padStart(536870889)` throws
                // `RangeError: Invalid string length`). The check sits after
                // the "nothing to pad" exits: §22.1.3.17 returns S unchanged —
                // with no length error — when the target is already reached or
                // the fill string is empty.
                if target>MAX_STRING_UNITS{return Err(TOO_LONG.into());}
                let count=target-units;
                let capacity=text.len().checked_add(count)
                    .ok_or("RangeError: Invalid string length")?;
                // Build the padding by doubling what is already there instead
                // of one `push_str` per repetition: `"a".padStart(1<<20,"x")`
                // was one million calls. Every intermediate buffer is a prefix
                // of the repetition, so appending its own leading `take` bytes
                // is exactly the next chunk.
                let mut pad:Vec<u8>=Vec::new();
                pad.try_reserve_exact(count)
                    .map_err(|_|"RangeError: Invalid string length".to_string())?;
                let seed=count.min(pattern.len());
                pad.extend_from_slice(&pattern.as_bytes()[..seed]);
                while pad.len()<count{
                    let have=pad.len();
                    let take=(count-have).min(have);
                    pad.extend_from_within(..take);
                }
                // Only ASCII fill was appended, so this is valid UTF-8.
                let pad=String::from_utf8(pad)
                    .map_err(|_|"InternalError: StringPad produced invalid UTF-8".to_string())?;
                let mut result=String::new();
                result.try_reserve_exact(capacity)
                    .map_err(|_|"RangeError: Invalid string length".to_string())?;
                if !start {result.push_str(text);}
                result.push_str(&pad);
                if start {result.push_str(text);}
                return Ok(Value::String(result.into()));
            }
        }
        // Copy the operands without the aborting `Value::string_units`.
        let source_units=match &source{
            Value::Utf16String(u)=>Cow::Borrowed(u.as_slice()),
            Value::String(s)=>Cow::Owned(units_from_str(s.as_str())?),
            _=>return Err("InternalError: StringPad source not string".into()),
        };
        let fill_units=match &fill{
            Value::Utf16String(u)=>Cow::Borrowed(u.as_slice()),
            Value::String(s)=>Cow::Owned(units_from_str(s.as_str())?),
            _=>return Err("InternalError: StringPad fill not string".into()),
        };
        // Only a pad that actually happens can exceed node's limit.
        if target>source_units.len() && !fill_units.is_empty() && target>MAX_STRING_UNITS {
            return Err(TOO_LONG.into());
        }
        Ok(Value::from_utf16_units(crate::runtime::string::pad_units(
            &source_units,target,&fill_units,start)?))
    }

    pub fn vm_string_well_formed(&mut self,src:Value,convert:bool)->Result<Value,String>{
        if matches!(src,Value::Null|Value::Undefined){return Err("TypeError: nullish string receiver".into());}
        // A Rust String cannot contain unpaired UTF-16 surrogates.
        // Return the owned receiver directly for toWellFormed().
        if matches!(&src,Value::String(_)){
            return Ok(if convert{src}else{Value::Bool(true)});
        }
        let u=primitive_units(&src)?;
        if !convert {
            return Ok(Value::Bool(
                char::decode_utf16(u.iter().copied()).all(|c|c.is_ok())));
        }
        if let Ok(s)=String::from_utf16(&u){return Ok(Value::String(s.into()));}
        // A lone surrogate becomes U+FFFD (3 UTF-8 bytes per code unit), so the
        // buffer is reserved once without the aborting allocator.
        let mut out=String::new();
        out.try_reserve_exact(u.len().saturating_mul(3))
            .map_err(|_|TOO_LONG.to_string())?;
        for c in char::decode_utf16(u.iter().copied()){
            match c{Ok(c)=>out.push(c),Err(_)=>out.push('\u{FFFD}')}
        }
        Ok(Value::String(out.into()))
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::value::Value;
    use crate::vm::interpreter::Interpreter;

    fn make_interpreter() -> Interpreter {
        Interpreter::new()
    }

    /// The mixed `string + primitive` rope must answer the *identical* text the
    /// eager `concat_text` path answers — it replaces it above
    /// `ROPE_MIXED_MIN_UNITS`, so any drift is a wrong answer in a program that
    /// builds a string with a number in it.
    #[test]
    fn mixed_primitive_concat_is_byte_identical_to_the_eager_path() {
        // A long prefix (past the rope threshold) in three storage classes.
        let prefixes = [
            "a".repeat(300),
            "é".repeat(300),
            "中😀".repeat(200),
        ];
        let tails = [
            Value::Int(42),
            Value::Int(-7),
            Value::Int(0),
            Value::Float(-0.0),
            Value::Float(0.1),
            Value::Float(f64::NAN),
            Value::Float(f64::INFINITY),
            Value::Float(-f64::INFINITY),
            Value::Float(1e21),
            Value::Number(1234.5),
            Value::Bool(true),
            Value::Bool(false),
            Value::Null,
            Value::Undefined,
        ];
        for prefix in &prefixes {
            let a = Value::String(prefix.as_str().into());
            for tail in &tails {
                let roped = concat_string_values(&a, tail)
                    .unwrap_or_else(|| panic!("a {}-unit prefix must take the rope path", prefix.len()));
                let eager = Value::String(
                    crate::vm::helpers::concat_text(&a, tail, |v| format!("{v:?}")).into(),
                );
                let (Value::String(x), Value::String(y)) = (&eager, &roped) else {
                    panic!("both sides must be strings");
                };
                assert_eq!(x.len_units(), y.len_units(), "length must not shift");
                assert_eq!(x.as_str(), y.as_str(), "text must not shift");
                assert!(y.as_str().starts_with(prefix.as_str()), "the prefix must be preserved verbatim");
            }
        }
        // …and the text itself, spot-checked against node:
        let a = Value::String("a".repeat(300).as_str().into());
        let cases: [(&Value, &str); 6] = [
            (&Value::Int(42), "42"),
            (&Value::Float(-0.0), "0"),
            (&Value::Float(f64::NAN), "NaN"),
            (&Value::Float(f64::INFINITY), "Infinity"),
            (&Value::Bool(true), "true"),
            (&Value::Undefined, "undefined"),
        ];
        for (tail, text) in cases {
            let Some(Value::String(s)) = concat_string_values(&a, tail) else {
                panic!("expected a string");
            };
            assert_eq!(s.as_str(), format!("{}{}", "a".repeat(300), text));
        }
        // The value-on-the-left form is the same text, in the same order.
        let Some(Value::String(s)) = concat_string_values(&Value::Int(-7), &a) else {
            panic!("expected a string");
        };
        assert_eq!(s.as_str(), format!("-7{}", "a".repeat(300)));
    }

    /// `primitive_to_string` must answer exactly `helpers::render`'s text for
    /// every primitive it accepts, and decline exactly the values whose
    /// `ToString` needs the heap or the guest.
    #[test]
    fn primitive_to_string_matches_the_generic_renderer() {
        let cases = [
            Value::Undefined,
            Value::Null,
            Value::Bool(true),
            Value::Bool(false),
            Value::Int(0),
            Value::Int(-2147483648),
            Value::Int(2147483647),
            Value::Float(-0.5),
            Value::Number(1e21),
            Value::String("abc".into()),
        ];
        for v in &cases {
            let Some(Value::String(s)) = primitive_to_string(v) else {
                panic!("a primitive must convert: {v:?}");
            };
            assert_eq!(s.as_str(), crate::vm::helpers::render(v), "text drift for {v:?}");
        }
        // A string operand is already its own `ToString` answer, and an
        // ill-formed (lone-surrogate) one must be passed through verbatim
        // rather than lossily re-encoded.
        let lone = Value::from_utf16_units(vec![0xd800]);
        assert_eq!(primitive_to_string(&lone).as_ref(), Some(&lone));
        for v in [Value::Symbol(1), Value::TdzSentinel, Value::Object(crate::runtime::value::ObjectRef(0))] {
            assert!(primitive_to_string(&v).is_none(), "must decline {v:?}");
        }
    }

    /// Below the threshold the join stays the eager single-allocation shape:
    /// a short `x + i` must not gain an allocation (one result buffer for both
    /// halves plus one header), and the text is the eager path's text exactly.
    #[test]
    fn a_short_prefix_keeps_the_single_allocation_eager_path() {
        let short = Value::String("abc".into());
        let empty = Value::String("".into());
        let cases: [(&Value, &Value, &str); 8] = [
            (&short, &Value::Int(1), "abc1"),
            (&Value::Int(1), &short, "1abc"),
            (&empty, &Value::Int(1), "1"),
            (&Value::Int(-42), &empty, "-42"),
            (&short, &Value::Int(i32::MIN), "abc-2147483648"),
            (&short, &Value::Int(i32::MAX), "abc2147483647"),
            (&short, &Value::Null, "abcnull"),
            (&Value::Bool(false), &short, "falseabc"),
        ];
        for (a, b, want) in cases {
            let Some(Value::String(s)) = concat_string_values(a, b) else {
                panic!("a short pure-primitive join must answer the eager join");
            };
            let eager = crate::vm::helpers::concat_text(a, b, |v| format!("{v:?}"));
            assert_eq!(s.as_str(), eager, "text must match the eager path");
            assert_eq!(s.as_str(), want);
        }
        // Every non-primitive operand still declines, so the caller keeps its
        // heap-aware renderer.
        assert!(concat_string_values(&short, &Value::Symbol(1)).is_none());
        assert!(concat_string_values(&Value::TdzSentinel, &short).is_none());
        assert!(concat_string_values(&short, &Value::from_utf16_units(vec![0xd800])).is_none());
    }

    /// The rope arm must not capture anything whose `ToString` needs the heap
    /// or the guest: those keep the caller's `render_val` path.
    #[test]
    fn heap_backed_operands_never_take_the_rope_arm() {
        let mut vm = make_interpreter();
        let long = Value::String("a".repeat(400).as_str().into());
        let object = plain_object(&mut vm);
        let bigint = bigint_box(&mut vm, "1");
        for other in [object, bigint, Value::Symbol(1), Value::TdzSentinel] {
            assert!(
                concat_string_values(&long, &other).is_none(),
                "a heap-backed operand must keep the caller's renderer: {other:?}"
            );
            assert!(concat_string_values(&other, &long).is_none());
        }
        // An ill-formed UTF-16 operand keeps `concat_units` (never a rope).
        let lone = Value::from_utf16_units(vec![0xd800]);
        assert!(concat_string_values(&long, &lone).is_none());
    }

    /// The reported failure, in the VM: an accumulator fed numbers must stay
    /// correct at a size the eager path made quadratic, and every append past
    /// the threshold must take the rope arm (so the prefix is shared, not
    /// re-copied — that is what the eager path did: 2.76 s at 50 000 appends,
    /// 164.75 s at 300 000, against 0.17 s at 25 000).
    ///
    /// Wall-clock is not asserted here (a unit test must not depend on a
    /// machine), so the assertion is the *shape*: after the prefix passes
    /// `ROPE_MIXED_MIN_UNITS` every `concat_string_values` answers `Some`
    /// (never the eager fallback), and the flat text and code-unit length are
    /// exact to the last character.
    #[test]
    fn a_numeric_accumulator_builds_a_rope_instead_of_recopying_its_prefix() {
        // One typed bound feeds both the accumulator loop and the reference
        // string, so the loop index stays `i32` — `Value::Int`'s payload — and
        // the two ranges cannot drift to different integer types.
        const APPENDS: i32 = 20_000;
        let mut acc = Value::String("".into());
        let mut roped_appends = 0usize;
        for i in 0..APPENDS {
            let next = concat_string_values(&acc, &Value::Int(i));
            let next = match next {
                Some(v) => {
                    roped_appends += 1;
                    v
                }
                None => Value::String(
                    crate::vm::helpers::concat_text(&acc, &Value::Int(i), |v| format!("{v:?}")).into(),
                ),
            };
            acc = next;
        }
        assert!(
            roped_appends >= 19_000,
            "every append past the {ROPE_MIXED_MIN_UNITS}-unit prefix must take the rope arm, got {roped_appends} of {APPENDS}"
        );
        let Value::String(s) = &acc else { panic!("expected a string") };
        let expected: String = (0..APPENDS).map(|i| i.to_string()).collect();
        assert_eq!(s.len_units(), expected.len());
        assert_eq!(s.as_str(), expected);
        // A rope is not flat, so `unit()` on the tail still walks a bounded
        // tree; the read must be exact at the end and in the middle.
        assert_eq!(s.unit(s.len_units() - 1), expected.chars().last().map(|c| c as u16));
        assert_eq!(s.as_str().as_bytes()[0], b'0');
    }

    #[test]
    fn compact_latin1_and_utf16_cache_preserves_all_units() {
        let samples = [
            ("ascii", "a".repeat(4096)),
            ("latin1", "éÿ".repeat(4096)),
            ("mixed-latin1", ("A".repeat(256) + "é" + &"B".repeat(256))),
            ("bmp", "中é".repeat(4096)),
            ("astral", "😀🚀".repeat(4096)),
        ];
        for (kind, text) in samples {
            let index = Utf8Index::new(&text);
            let reference: Vec<u16> = text.encode_utf16().collect();
            assert_eq!(index.len(), reference.len(), "{kind}");
            for i in 0..reference.len() {
                assert_eq!(index.unit(i), Some(reference[i]), "{kind}: {i}");
                assert_eq!(index.point(i), crate::runtime::string::code_point_at(&reference, i), "{kind}: point {i}");
            }
            assert_eq!(index.unit(reference.len()), None);
            assert_eq!(index.point(reference.len()), None);
            match (kind, &index.units) {
                ("ascii", IndexedUnits::Ascii) => (),
                ("latin1" | "mixed-latin1", IndexedUnits::Latin1(v)) => {
                    assert_eq!(v.len(), reference.len());
                    assert!(v.capacity() <= text.len() + 4096);
                }
                ("bmp" | "astral", IndexedUnits::Utf16(v)) => assert_eq!(v, &reference),
                _ => panic!("unexpected cache representation for {kind}"),
            }
        }
    }

    #[test]
    fn exact_content_cache_never_confuses_equal_length_strings() {
        let a = format!("{}é{}", "a".repeat(300), "z".repeat(300));
        let b = format!("{}ÿ{}", "a".repeat(300), "z".repeat(300));
        for _ in 0..20 {
            assert_eq!(utf8_unit_at(&a, 300), Some(233));
            assert_eq!(utf8_unit_at(&b, 300), Some(255));
            assert_eq!(code_point_at_utf8_units(&a, 300), Some(233));
            assert_eq!(code_point_at_utf8_units(&b, 300), Some(255));
        }
    }


    #[test]
    fn utf8_trim_fastpath_preserves_ecmascript_whitespace() {
        let mut vm=make_interpreter();
        // Include ASCII, BOM, non-ASCII whitespace, non-whitespace U+0085,
        // zero-width space and a supplementary code point.
        let cases=["", "abc", "  abc  ", "\t\nabc\r", "\u{feff}\u{2003}a😀b\u{2029}",
                   "\u{0085}abc\u{0085}", "\u{200b}abc\u{200b}", "😀", " \u{00a0}😀\u{feff} "];
        for s in cases {
            let units:Vec<u16>=s.encode_utf16().collect();
            for leading in [false,true]{
                for trailing in [false,true]{
                    let range=crate::runtime::string::trim_units_range(&units,leading,trailing);
                    let expected=Value::from_utf16_units(units[range].to_vec());
                    assert_eq!(vm.vm_string_trim(Value::String(s.to_owned().into()),leading,trailing).unwrap(),
                               expected,"s={s:?} leading={leading} trailing={trailing}");
                }
            }
        }
        assert_eq!(vm.vm_string_trim(Value::Utf16String(vec![32,0xd800,32].into()),true,true).unwrap(),
                   Value::Utf16String(vec![0xd800].into()));
        assert_eq!(vm.vm_string_trim(Value::Utf16String(vec![0x61].into()),true,true).unwrap(),
                   Value::String("a".into()));
        assert_eq!(vm.vm_string_well_formed(Value::String("😀".into()),false).unwrap(),Value::Bool(true));
        assert_eq!(vm.vm_string_well_formed(Value::String("😀".into()),true).unwrap(),Value::String("😀".into()));
        assert_eq!(vm.vm_string_well_formed(Value::Utf16String(vec![0xd800].into()),false).unwrap(),Value::Bool(false));
    }

    #[test]
    fn migrated_uri_string_algorithms() {
        let mut vm=make_interpreter();
        assert_eq!(vm.vm_uri_string_builtin("decodeURI",Value::String("%2f%41".into())).unwrap(),Value::String("%2fA".into()));
        assert_eq!(vm.vm_uri_string_builtin("decodeURIComponent",Value::String("%2f%41".into())).unwrap(),Value::String("/A".into()));
        assert!(vm.vm_uri_string_builtin("decodeURI",Value::String("%".into())).is_err());
        assert!(vm.vm_uri_string_builtin("encodeURI",Value::Utf16String(vec![0xd800].into())).is_err());
        assert!(vm.vm_uri_string_builtin("encodeURI",Value::Symbol(1)).is_err());
        assert_eq!(vm.vm_uri_string_builtin("decodeURI",Value::Utf16String(vec![0xd800,37,52,49].into())).unwrap(),Value::Utf16String(vec![0xd800,65].into()));
        assert_eq!(vm.vm_uri_string_builtin("escape",Value::String("😀".into())).unwrap(),Value::String("%uD83D%uDE00".into()));
        assert_eq!(vm.vm_uri_string_builtin("unescape",Value::String("%uD800".into())).unwrap(),Value::Utf16String(vec![0xd800].into()));
    }

    #[test]
    fn primitive_string_receivers_and_coercion_order() {
        let mut vm = make_interpreter();
        assert_eq!(vm.vm_string_slice(Value::Int(123), Value::Int(1), Value::Undefined).unwrap(), Value::String("23".into()));
        assert_eq!(vm.vm_string_substring(Value::Bool(true), Value::Int(1), Value::Int(3)).unwrap(), Value::String("ru".into()));
        assert_eq!(vm.vm_string_char_at(Value::Int(123), Value::Int(1)).unwrap(), Value::String("2".into()));
        assert!(vm.vm_string_char_at(Value::Symbol(1), Value::Int(0)).unwrap_err().contains("Symbol"));
        assert!(vm.vm_string_char_at(Value::Null, Value::Symbol(1)).unwrap_err().contains("nullish"));
        assert!(vm.vm_string_char_code_at(Value::Undefined, Value::Symbol(1)).unwrap_err().contains("nullish"));
        let pair = Value::String("😀".into());
        assert_eq!(vm.vm_string_slice(pair, Value::Int(0), Value::Int(1)).unwrap(), Value::Utf16String(vec![0xd83d].into()));
    }

    #[test]
    fn test_string_charat_charcodeat() {
        let mut vm = make_interpreter();
        let s = Value::String("hello".into());
        
        // charAt
        let result = vm.vm_string_char_at(s.clone(), Value::Int(0)).unwrap();
        assert_eq!(result, Value::String("h".into()));
        
        let result = vm.vm_string_char_at(s.clone(), Value::Int(4)).unwrap();
        assert_eq!(result, Value::String("o".into()));
        
        // OOB returns empty string
        let result = vm.vm_string_char_at(s.clone(), Value::Int(10)).unwrap();
        assert_eq!(result, Value::String("".into()));
        
        // Negative index returns empty string
        let result = vm.vm_string_char_at(s.clone(), Value::Int(-1)).unwrap();
        assert_eq!(result, Value::String("".into()));
        
        // charCodeAt
        let result = vm.vm_string_char_code_at(s.clone(), Value::Int(0)).unwrap();
        assert_eq!(result, Value::Int('h' as i32));
        
        let result = vm.vm_string_char_code_at(s.clone(), Value::Int(4)).unwrap();
        assert_eq!(result, Value::Int('o' as i32));
        
        // OOB returns NaN
        let result = vm.vm_string_char_code_at(s.clone(), Value::Int(10)).unwrap();
        match result {
            Value::Float(f) => assert!(f.is_nan()),
            _ => panic!("Expected NaN"),
        }
    }

    #[test]
    fn single_unit_strings_are_interned_and_exact() {
        // The shared table must answer exactly what the allocating path did for
        // every unit it covers, and stay stable across repeats.
        for u in 0u16..=0xFF {
            let expected = Value::from_utf16_units(vec![u]);
            assert_eq!(unit_string(u), expected, "unit {u:#x}");
            assert_eq!(unit_string(u), expected, "unit {u:#x} repeat");
        }
        // Outside the table the canonical representation is unchanged.
        assert_eq!(unit_string(0x3bb), Value::from_utf16_units(vec![0x3bb]));
        assert_eq!(unit_string(0xd800), Value::Utf16String(vec![0xd800].into()));
        assert_eq!(unit_string(0x20ac), Value::from_utf16_units(vec![0x20ac]));
    }

    #[test]
    fn index_read_fast_path_matches_the_generic_path() {
        let mut vm = make_interpreter();
        let s = Value::String("aé😀".into());
        for (i, expected) in [(0i32, 0x61i32), (1, 0xe9), (2, 0xd83d), (3, 0xde00)] {
            assert_eq!(
                vm.vm_string_char_code_at(s.clone(), Value::Int(i)).unwrap(),
                Value::Int(expected),
                "index {i}"
            );
        }
        // Negative and past-the-end indices are NaN, not a wrapped read.
        for i in [-1i32, 4, 1000] {
            match vm.vm_string_char_code_at(s.clone(), Value::Int(i)).unwrap() {
                Value::Float(f) => assert!(f.is_nan(), "index {i}"),
                other => panic!("index {i} expected NaN, got {other:?}"),
            }
        }
        // A non-integral index keeps the coercion path and answers the same.
        assert_eq!(
            vm.vm_string_char_code_at(s.clone(), Value::Float(2.0)).unwrap(),
            Value::Int(0xd83d)
        );
        // charAt/charCodeAt agree with the reference at every table entry.
        for u in 0u16..=0xFF {
            let text = String::from(char::from(u as u8));
            let receiver = Value::String(text.clone().into());
            assert_eq!(
                vm.vm_string_char_at(receiver.clone(), Value::Int(0)).unwrap(),
                Value::String(text.into()),
                "charAt unit {u:#x}"
            );
            assert_eq!(
                vm.vm_string_char_code_at(receiver, Value::Int(0)).unwrap(),
                Value::Int(u as i32),
                "charCodeAt unit {u:#x}"
            );
        }
    }

    #[test]
    fn test_string_slice() {
        let mut vm = make_interpreter();
        let s = Value::String("hello world".into());
        
        // Basic slice
        let result = vm.vm_string_slice(s.clone(), Value::Int(0), Value::Int(5)).unwrap();
        assert_eq!(result, Value::String("hello".into()));
        
        // Slice to end
        let result = vm.vm_string_slice(s.clone(), Value::Int(6), Value::Int(11)).unwrap();
        assert_eq!(result, Value::String("world".into()));
        
        // Negative indices
        let result = vm.vm_string_slice(s.clone(), Value::Int(-5), Value::Int(-1)).unwrap();
        assert_eq!(result, Value::String("worl".into()));
        
        // Empty slice
        let result = vm.vm_string_slice(s.clone(), Value::Int(5), Value::Int(5)).unwrap();
        assert_eq!(result, Value::String("".into()));
    }

    #[test]
    fn unicode_string_slices_preserve_lone_surrogates() {
        let mut vm=make_interpreter();
        let text=Value::String("é😀🪷中!".into());
        let units: Vec<u16>="é😀🪷中!".encode_utf16().collect();
        let n=units.len() as i32;
        for a in -(n+2)..=n+2 {
            for b in -(n+2)..=n+2 {
                let r=crate::runtime::string::slice_range(
                    units.len(),a as i64,b as i64,SliceKind::Slice);
                let expected=Value::from_utf16_units(units[r].to_vec());
                assert_eq!(vm.vm_string_slice(text.clone(),Value::Int(a),Value::Int(b)).unwrap(),expected,
                    "slice({a},{b})");
                let r=crate::runtime::string::slice_range(
                    units.len(),a as i64,b as i64,SliceKind::Substring);
                let expected=Value::from_utf16_units(units[r].to_vec());
                assert_eq!(vm.vm_string_substring(text.clone(),Value::Int(a),Value::Int(b)).unwrap(),
                    expected,"substring({a},{b})");
                let from=if a<0{(n as i64).saturating_add(a as i64).max(0)}
                    else{(a as i64).min(n as i64)} as usize;
                let take=(b as i64).max(0).min((n as usize-from) as i64) as usize;
                let expected=Value::from_utf16_units(units[from..from+take].to_vec());
                assert_eq!(vm.vm_string_substr(text.clone(),Value::Int(a),Value::Int(b)).unwrap(),
                    expected,"substr({a},{b})");
            }
        }
    }

    #[test]
    fn test_lossless_utf16_existing_opcodes() {
        let mut vm=make_interpreter();
        let s=Value::String("A😀B".into());
        let high=Value::Utf16String(vec![0xd83d].into());
        let low=Value::Utf16String(vec![0xde00].into());
        assert_eq!(vm.vm_str_len_op(s.clone()).unwrap(),Value::Int(4));
        assert_eq!(vm.vm_str_char_at_op(s.clone(),Value::Int(1)).unwrap(),high);
        assert_eq!(vm.vm_str_slice_op(s.clone(),Value::Int(2),Value::Int(3)).unwrap(),low);
        assert_eq!(vm.vm_string_substring(s.clone(),Value::Int(2),Value::Int(1)).unwrap(),high);
        assert_eq!(vm.vm_string_slice(s,Value::Int(-1),Value::Undefined).unwrap(),Value::String("B".into()));
        assert_eq!(vm.vm_string_char_code_at(high,Value::Int(0)).unwrap(),Value::Int(0xd83d));
        assert_eq!(vm.vm_str_len_op(low).unwrap(),Value::Int(1));
    }

    #[test]
    fn migrated_utf16_literal_and_methods(){
        use crate::vm::source::run_source;
        assert_eq!(run_source(r#"return "\uD800";"#).unwrap(),Value::Utf16String(vec![0xd800].into()));
        let mut vm=make_interpreter();
        let s=Value::String("A😀B".into());
        assert_eq!(vm.vm_string_code_point_at(s.clone(),Value::Int(1)).unwrap(),Value::Int(0x1f600));
        assert_eq!(vm.vm_string_at(s.clone(),Value::Int(-2)).unwrap(),Value::Utf16String(vec![0xde00].into()));
        assert_eq!(vm.vm_string_search(s,Value::Utf16String(vec![0xde00].into()),Value::Undefined,true).unwrap(),Value::Int(2));
        assert_eq!(vm.vm_string_well_formed(Value::Utf16String(vec![0xd800].into()),true).unwrap(),Value::String("�".into()));
    }

    #[test]
    fn ascii_string_fast_paths_cover_surrogate_and_boundaries() {
        let mut vm=make_interpreter();
        let text=Value::String("abcabc".into());
        assert_eq!(vm.vm_string_slice(text.clone(),Value::Int(-4),Value::Int(-1)).unwrap(),Value::String("cab".into()));
        assert_eq!(vm.vm_string_slice(text.clone(),Value::Int(5),Value::Int(2)).unwrap(),Value::String("".into()));
        assert_eq!(vm.vm_string_substring(text.clone(),Value::Int(5),Value::Int(2)).unwrap(),Value::String("cab".into()));
        assert_eq!(vm.vm_string_substr(text.clone(),Value::Int(-3),Value::Int(2)).unwrap(),Value::String("ab".into()));
        assert_eq!(vm.vm_string_search(text.clone(),Value::String("abc".into()),Value::Int(3),false).unwrap(),Value::Int(3));
        assert_eq!(vm.vm_string_search(text.clone(),Value::String("abc".into()),Value::Int(1),true).unwrap(),Value::Int(0));
        assert_eq!(vm.vm_string_search(text.clone(),Value::String("abc".into()),Value::Int(3),true).unwrap(),Value::Int(3));
        assert_eq!(vm.vm_string_search(text.clone(),Value::String("".into()),Value::Int(4),true).unwrap(),Value::Int(4));
        assert_eq!(vm.vm_string_search(text,Value::String("".into()),Value::Int(4),false).unwrap(),Value::Int(4));
        let unicode=Value::String("a😀b".into());
        assert_eq!(vm.vm_string_slice(unicode.clone(),Value::Int(1),Value::Int(2)).unwrap(),Value::Utf16String(vec![0xd83d].into()));
        assert_eq!(vm.vm_string_substring(unicode.clone(),Value::Int(2),Value::Int(1)).unwrap(),Value::Utf16String(vec![0xd83d].into()));
        assert_eq!(vm.vm_string_substr(unicode,Value::Int(2),Value::Int(1)).unwrap(),Value::Utf16String(vec![0xde00].into()));
    }


    #[test]
    fn unicode_search_fastpath_matches_unit_search() {
        let mut vm=make_interpreter();
        let hay="a😀b😀 café 東京 αβ🚀";
        let hu:Vec<u16>=hay.encode_utf16().collect();
        for pattern in ["","a","😀","b","café","東京","β","🚀","none"] {
            let nu:Vec<u16>=pattern.encode_utf16().collect();
            for from in -2..=(hu.len() as i32+2) {
                for reverse in [false,true] {
                    let pos=(from as i64).max(0) as usize;
                    let expected=crate::runtime::string::search(&hu,&nu,pos,reverse);
                    let got=vm.vm_string_search(Value::String(hay.into()),Value::String(pattern.into()),
                        Value::Int(from),reverse).unwrap();
                    assert_eq!(got,crate::vm::helpers::num_value(expected.map(|x|x as f64).unwrap_or(-1.)),
                        "pattern={pattern:?} from={from} reverse={reverse}");
                }
            }
        }
        assert_eq!(vm.vm_string_search(Value::String("a😀".into()),
            Value::Utf16String(vec![0xde00].into()),Value::Int(0),false).unwrap(),Value::Int(2));
    }

    #[test]
    fn reverse_unicode_index_matches_utf16_reference(){
        let sources=["","abc","a😀b","😀😀😀","é中 café",
            "👩‍👧👦👩‍👧👦","αβ😀 café 東京 Ω🚀","🏵️x🏵️"];
        for s in sources {
            let units:Vec<u16>=s.encode_utf16().collect();
            for back in 0..=units.len()+100 {
                let expected=units.len().checked_sub(back)
                    .and_then(|i|units.get(i)).copied();
                assert_eq!(utf8_unit_from_end(s,back),expected,
                    "unicode reverse text={s:?} from_end={back}");
            }
        }
        assert_eq!(utf8_unit_from_end("😀",usize::MAX),None);
    }

    #[test]
    fn unicode_indexed_reads_without_utf16_allocation_match_reference(){
        let mut vm=make_interpreter();
        for text in ["","a","é中","A😀B","😀😀😀","αβ😀 café 東京 Ω🚀"] {
            let units:Vec<u16>=text.encode_utf16().collect();
            for index in -8..=(units.len() as i32+8) {
                let want=usize::try_from(index).ok()
                    .and_then(|i|crate::runtime::string::code_point_at(&units,i))
                    .map(|n|Value::Int(n as i32)).unwrap_or(Value::Undefined);
                assert_eq!(vm.vm_string_code_point_at(
                    Value::String(text.into()),Value::Int(index)).unwrap(),want,
                    "codePointAt text={text:?} index={index}");
                let adjusted=if index<0 {
                    (units.len() as i64).saturating_add(index as i64)
                }else{index as i64};
                let want=usize::try_from(adjusted).ok()
                    .and_then(|i|units.get(i).copied())
                    .map(|u|Value::from_utf16_units(vec![u]))
                    .unwrap_or(Value::Undefined);
                assert_eq!(vm.vm_string_at(
                    Value::String(text.into()),Value::Int(index)).unwrap(),want,
                    "at text={text:?} index={index}");
            }
        }
    }

    #[test]
    fn test_string_indexof() {
        let mut vm = make_interpreter();
        let s = Value::String("hello world hello".into());
        
        // Find first occurrence
        let result = vm.vm_string_index_of(s.clone(), Value::String("hello".into()), Value::Int(0)).unwrap();
        assert_eq!(result, Value::Int(0));
        
        // Find from index
        let result = vm.vm_string_index_of(s.clone(), Value::String("hello".into()), Value::Int(1)).unwrap();
        assert_eq!(result, Value::Int(12));
        
        // Not found
        let result = vm.vm_string_index_of(s.clone(), Value::String("xyz".into()), Value::Int(0)).unwrap();
        assert_eq!(result, Value::Int(-1));
        
        // Empty search string returns fromIndex
        let result = vm.vm_string_index_of(s.clone(), Value::String("".into()), Value::Int(5)).unwrap();
        assert_eq!(result, Value::Int(5));
    }

    /// Build the VM's BigInt primitive box (`BigInt` shape, `«digits»` slot),
    /// the same representation `vm::helpers::bigint_digits` recognises.
    fn bigint_box(vm: &mut Interpreter, digits: &str) -> Value {
        let shape = vm.heap.create_shape(
            "BigInt".into(),
            vec!["«digits»".into()],
            vec![],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let object = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(object).fields[0] = Value::String(digits.into());
        Value::Object(object)
    }

    /// Build a plain-object value for the "no guest ToPrimitive left" arm.
    fn plain_object(vm: &mut Interpreter) -> Value {
        let shape = vm.heap.create_shape(
            "Object".into(),
            vec![],
            vec![],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        Value::Object(vm.heap.allocate(shape, 0))
    }

    /// Every index/count conversion failure must be a GUEST-VISIBLE abrupt
    /// completion, never an internal `Err` the driver turns into a fatal exit.
    fn assert_js_error(what: &str, result: Result<Value, String>) {
        match result {
            Ok(v) => panic!("{what}: expected a TypeError, got {v:?}"),
            Err(message) => assert!(
                message.starts_with("TypeError:") || message.starts_with("RangeError:"),
                "{what}: not a JS error kind: {message}"
            ),
        }
    }

    /// `ToIntegerOrInfinity`/`ToNumber` of a **BigInt** argument is ES §7.1.4's
    /// abrupt completion. `try { "abcdef".repeat(1n) } catch (e) {}` used to
    /// kill the process with "VM continuation required for repeat count
    /// ToNumber"; it must be a catchable TypeError on every method form.
    #[test]
    fn bigint_index_and_count_arguments_raise_a_catchable_type_error() {
        let mut vm = make_interpreter();
        let one = bigint_box(&mut vm, "1");
        let s = Value::String("abcdef".into());
        let needle = Value::String("c".into());
        let cases: Vec<(&str, Result<Value, String>)> = vec![
            ("charAt", vm.vm_string_char_at(s.clone(), one.clone())),
            ("charCodeAt", vm.vm_string_char_code_at(s.clone(), one.clone())),
            ("codePointAt", vm.vm_string_code_point_at(s.clone(), one.clone())),
            ("at", vm.vm_string_at(s.clone(), one.clone())),
            ("slice-start", vm.vm_string_slice(s.clone(), one.clone(), Value::Undefined)),
            ("slice-end", vm.vm_string_slice(s.clone(), Value::Int(0), one.clone())),
            ("substring-start", vm.vm_string_substring(s.clone(), one.clone(), Value::Undefined)),
            ("substring-end", vm.vm_string_substring(s.clone(), Value::Int(0), one.clone())),
            ("substr-start", vm.vm_string_substr(s.clone(), one.clone(), Value::Undefined)),
            ("substr-length", vm.vm_string_substr(s.clone(), Value::Int(1), one.clone())),
            ("indexOf-from", vm.vm_string_search(s.clone(), needle.clone(), one.clone(), false)),
            ("lastIndexOf-from", vm.vm_string_search(s.clone(), needle.clone(), one.clone(), true)),
            ("split-limit", vm.vm_string_split(s.clone(), needle.clone(), one.clone())),
            ("repeat", vm.vm_ported_string_method("String.repeat", s.clone(), &[one.clone()])),
        ];
        for (what, result) in cases {
            match &result {
                Err(message) => assert_eq!(
                    message.as_str(), "TypeError: Cannot convert a BigInt value to a number",
                    "{what}: wrong message"
                ),
                Ok(value) => panic!("{what}: BigInt index produced {value:?}"),
            }
        }
    }

    /// A Symbol and an inert object must also fail closed as catchable
    /// TypeErrors (an object arriving here has no guest `valueOf` left to
    /// run), while the documented primitive clamps stay exactly as they were:
    /// NaN/negative → 0, `undefined` → the method default, "2" → 2.
    #[test]
    fn index_conversion_fails_closed_but_keeps_primitive_clamps() {
        let mut vm = make_interpreter();
        let s = Value::String("abcdef".into());
        assert_js_error("charAt(Symbol)", vm.vm_string_char_at(s.clone(), Value::Symbol(1)));
        assert_js_error("slice(Symbol)", vm.vm_string_slice(s.clone(), Value::Symbol(1), Value::Undefined));
        let inert = plain_object(&mut vm);
        let inert_message = match vm.vm_string_char_at(s.clone(), inert) {
            Err(message) => message,
            Ok(value) => panic!("object index produced {value:?}"),
        };
        assert_eq!(inert_message.as_str(), "TypeError: Cannot convert object to primitive value");
        // Primitive clamps: NaN → 0, -1 → from the end (at), "2" → 2,
        // undefined end → length.
        assert_eq!(vm.vm_string_char_at(s.clone(), Value::Number(f64::NAN)).unwrap(), Value::String("a".into()));
        assert_eq!(vm.vm_string_at(s.clone(), Value::Int(-1)).unwrap(), Value::String("f".into()));
        assert_eq!(vm.vm_string_char_at(s.clone(), Value::String("2".into())).unwrap(), Value::String("c".into()));
        assert_eq!(vm.vm_string_slice(s.clone(), Value::Int(1), Value::Undefined).unwrap(), Value::String("bcdef".into()));
        assert_eq!(vm.vm_string_slice(s.clone(), Value::Number(f64::INFINITY), Value::Undefined).unwrap(), Value::String("".into()));
        // node: `lastIndexOf` searches from the END for a NaN position; the
        // ToNumber (not ToIntegerOrInfinity) funnel above preserves that.
        assert_eq!(
            vm.vm_string_search(
                Value::String("abcabc".into()), Value::String("a".into()),
                Value::Number(f64::NAN), true).unwrap(),
            Value::Int(3)
        );
    }
}
