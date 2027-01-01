// JX-VM Canonical Semantic Helpers — Phase 2 (FINAL.md §3.3, spec §0)
//
// Semantic authority: every opcode's runtime behavior is defined by exactly
// one canonical helper here. Bytecode dispatch (vm/interpreter.rs), IC misses,
// native generic calls and differential tests all call these. Optimized fast
// paths may implement a proven subset inline, but their slow path returns to
// the canonical helper.
//
// Determinism: pure functions of their inputs. No panics — malformed input
// yields `Err`.

use crate::ir::types::{ElemKind, Type};
use crate::runtime::value::{Heap, HeapObject, ObjectRef, Value};

/// Heap-object flag: object is an Array (matches the reference interpreter's
/// `0x10` ARRAY flag).
pub const FLAG_ARRAY: u16 = 0x10;
/// Heap-object flag: object is a closure (function) object with internal
/// slots `fields[0] = fid`, `fields[1] = env`.
pub const FLAG_CLOSURE: u16 = 0x20;
/// Heap-object flag: object is a class object (shape `"Class"`, fields
/// `["«ctor»", "prototype", "«super»"]` — `name`/`length`/`prototype` are
/// defined by the lowerer as ordinary non-writable properties, so a static
/// accessor can shadow them). Shape transitions
/// rename the shape, so class-ness is tracked by this flag, not the name.
pub const FLAG_CLASS: u16 = 0x40;

/// Name marker on a `BytecodeFunction` meaning "a closure created for this
/// function must NOT get a `prototype` property" (ECMAScript: arrow functions
/// and method definitions — class members other than the constructor,
/// object-literal methods/accessors — have no `prototype`; ordinary
/// functions and generators do, while an async function has none either).
/// The lowerer prefixes the function name with it; `vm_closure_env` reads it
/// at closure creation.
pub const NO_PROTO_MARKER: &str = "«noproto»";
/// Only arrow functions have a lexical receiver.
pub const ARROW_MARKER:&str="«arrow»";
/// A class-member body (method / accessor / constructor / static block, and
/// any direct-eval body or arrow lexically inside one) carries this name
/// marker: `super` inside it resolves through the «class» binding of the
/// enclosing class environment, exactly as `«home-method»` marks an
/// object-literal method (which resolves through «home-object»).
pub const CLASS_MEMBER_MARKER:&str="«class-member»";

/// Direct-eval `super` routing: which [[HomeObject]] the eval'd code reads.
/// `NONE` — the caller is not a method, so `super` is an early SyntaxError;
/// `HOME_OBJECT` — an object-literal method (reads «home-object»);
/// `CLASS` — a class member (reads «class»).
pub const SUPER_ROUTE_NONE:u8=0;
pub const SUPER_ROUTE_HOME_OBJECT:u8=1;
pub const SUPER_ROUTE_CLASS:u8=2;

/// The `super` route a direct eval inherits from its calling frame's name.
pub fn super_route_of_frame(name:&str)->u8{
    if name.contains(CLASS_MEMBER_MARKER){SUPER_ROUTE_CLASS}
    else if name.contains("«home-method»"){SUPER_ROUTE_HOME_OBJECT}
    else {SUPER_ROUTE_NONE}
}

pub fn has_arrow_marker(name:&str)->bool{
    let mut n=name;
    if let Some((_,_,_,len))=decode_fn_meta(n){n=&n[len..];}
    loop{
        if n.starts_with(ARROW_MARKER){return true;}
        if let Some(rest)=n.strip_prefix(NO_PROTO_MARKER)
            .or_else(||n.strip_prefix("«async»"))
            .or_else(||n.strip_prefix("«gen»"))
            .or_else(||n.strip_prefix("«home-method»"))
            .or_else(||n.strip_prefix(CLASS_MEMBER_MARKER)){n=rest;}else if let Some((_,tail))=split_mapped_arguments(n){n=tail;}else{return false;}
    }
}


/// Does this bytecode function name carry the no-prototype marker?
pub fn has_no_proto_marker(name: &str) -> bool {
    name.contains(NO_PROTO_MARKER)
}

/// Does this bytecode function name carry the generator marker?
pub fn has_gen_marker(name: &str) -> bool {
    name.contains("«gen»")
}

/// Does this bytecode function name carry the async marker?
pub fn has_async_marker(name: &str) -> bool {
    name.contains("«async»")
}

/// Encode a function's display `name`, `length` and strictness into a
/// name-marker prefix (`«meta:{namelen}:{name}:{length}:{strict};»`) that
/// `finish()` prepends to the BytecodeFunction name, so `vm_closure_env` can
/// stamp the closure object's `name`/`length` properties (ECMAScript
/// FunctionInitialize) and the interpreter can tell strict from sloppy code
/// (a write to a non-writable property is a TypeError only in strict mode).
/// `strict` is `1` for strict code, `0` for sloppy.
pub fn encode_fn_meta(display: &str, length: u32, strict: bool) -> String {
    format!(
        "«meta:{}:{}:{}:{};»",
        display.len(),
        display,
        length,
        u8::from(strict)
    )
}

/// Decode the `«meta:…;»` prefix: returns (display name, length, strict,
/// prefix byte length). None when the name carries no meta marker. A marker
/// without the strict digit (legacy) decodes as sloppy.
pub fn decode_fn_meta(name: &str) -> Option<(String, u32, bool, usize)> {
    let rest = name.strip_prefix("«meta:")?;
    let (nl, r) = rest.split_once(':')?;
    let nl: usize = nl.parse().ok()?;
    if r.len() < nl {
        return None;
    }
    let disp = r.get(..nl)?;
    let r2 = r.get(nl..)?;
    let r2 = r2.strip_prefix(':')?;
    // The tail is `{length}` or `{length}:{strict}`, then `;»`.
    let (nums, r3) = r2.split_once(';')?;
    let (len_str, strict_str) = match nums.split_once(':') {
        Some((l, s)) => (l, s),
        None => (nums, "0"),
    };
    let length: u32 = len_str.parse().ok()?;
    if !r3.starts_with('»') {
        return None;
    }
    let prefix_len = name.len() - r3.len() + 2; // the closing » is 2 bytes
    let strict = strict_str == "1";
    Some((disp.to_string(), length, strict, prefix_len))
}

/// Parameter metadata for MakeArguments. Kept after the existing display
/// metadata so NamedEvaluation can rewrite names without losing this data.
/// The bytecode instruction layout and version remain unchanged.
pub fn encode_mapped_arguments(params: &[String]) -> String {
    let payload = serde_json::to_string(params).expect("string parameters serialize");
    format!("«mapped-args:{}:{}»", payload.len(), payload)
}
fn split_mapped_arguments(name: &str) -> Option<(&str, &str)> {
    let (len, rest) = name.strip_prefix("«mapped-args:")?.split_once(':')?;
    let len: usize = len.parse().ok()?;
    let payload = rest.get(..len)?;
    let tail = rest.get(len..)?.strip_prefix('»')?;
    Some((payload, tail))
}
fn mapped_arguments_suffix(name: &str) -> Option<&str> {
    let (_, _, _, prefix) = decode_fn_meta(name)?;
    let mut rest = name.get(prefix..)?;
    // Object-literal method marking may insert NO_PROTO_MARKER here.
    while let Some(tail) = rest.strip_prefix(NO_PROTO_MARKER) { rest = tail; }
    Some(rest)
}
pub fn has_mapped_arguments_metadata(name: &str) -> bool {
    mapped_arguments_suffix(name).is_some_and(|s|s.starts_with("«mapped-args:"))
}
pub fn decode_mapped_arguments(name: &str) -> Option<Vec<String>> {
    let (_, _, strict, _) = decode_fn_meta(name)?;
    if strict { return None; }
    let (payload, _) = split_mapped_arguments(mapped_arguments_suffix(name)?)?;
    serde_json::from_str(payload).ok()
}

/// Strip the meta marker plus the «gen»/«async»/«noproto» markers off a
/// bytecode function name, leaving the raw display name.
pub fn display_fn_name(name: &str) -> &str {
    let mut n = name;
    if let Some((_, _, _, plen)) = decode_fn_meta(n) {
        n = &n[plen..];
    }
    loop {
        if let Some(r) = n.strip_prefix("«gen»") {
            n = r;
        } else if let Some(r) = n.strip_prefix("«async»") {
            n = r;
        } else if let Some(r) = n.strip_prefix(NO_PROTO_MARKER).or_else(||n.strip_prefix(ARROW_MARKER)).or_else(||n.strip_prefix("«home-method»")).or_else(||n.strip_prefix(CLASS_MEMBER_MARKER)) {
            n = r;
        } else if let Some((_, tail)) = split_mapped_arguments(n) {
            n = tail;
        } else {
            return n;
        }
    }
}

/// Is this heap object a class object?
pub fn is_class(heap: &Heap, obj: ObjectRef) -> bool {
    obj_flags(heap, obj).map(|f| f & FLAG_CLASS != 0).unwrap_or(false)
}

/// Is `n` an internal private-name storage key?
///
/// The lowerer stores every private name (`#x`) under a «…»-marked key so
/// ordinary string-keyed property operations never see it (private names are
/// not properties — spec 6.2.4): `«priv»#x` when the enclosing class is not
/// statically known, `«p<ctor-fid>»#x` otherwise (per-class, so a subclass
/// redeclaring `#x` never shadows the enclosing class's brand).
///
/// Such a key is own-only: reading or writing it on an object that does not
/// carry it is a TypeError (the brand check), never an `undefined` read and
/// never a shape transition that would silently install the field.
pub fn is_private_key(n: &str) -> bool {
    if let Some(rest) = n.strip_prefix("«priv»#") {
        return !rest.is_empty();
    }
    if let Some(rest) = n.strip_prefix("«p") {
        if let Some(at) = rest.find("»#") {
            let fid = &rest[..at];
            let name = &rest[at + "»#".len()..];
            return !fid.is_empty()
                && fid.bytes().all(|b| b.is_ascii_digit())
                && !name.is_empty();
        }
    }
    false
}

/// The shape name of a heap object (e.g. "Object", "Class", "Uint8Array").
pub fn shape_name_of(heap: &Heap, obj: ObjectRef) -> Option<String> {
    let h = heap.get(obj);
    heap.get_shape(h.shape_id).map(|s| s.name.clone())
}

/// Borrowed shape name — identical lookup to `shape_name_of` without the
/// String allocation. For hot predicates that only compare the name.
#[inline]
pub fn shape_name_ref<'a>(heap: &'a Heap, obj: ObjectRef) -> Option<&'a str> {
    let h = heap.get(obj);
    heap.get_shape(h.shape_id).map(|s| s.name.as_str())
}

/// Is `obj` a bound function (shape `"BoundFunction"`, or any shape carrying
/// the three `«target»`/`«this»`/`«args»` marker fields)?
///
/// One shape fetch answers both questions: `unwrap_bound` probes every guest
/// callee, and the previous form resolved the shape twice (once for the
/// borrowed name, once inside `has_bound_function_fields`) and cloned the
/// shape name into a `String` on each call.
#[inline]
pub fn is_bound_function_object(heap: &Heap, obj: ObjectRef) -> bool {
    let h = match heap_get(heap, obj) {
        Ok(h) => h,
        Err(_) => return false,
    };
    let Some(shape) = heap.get_shape(h.shape_id) else {
        return false;
    };
    if shape.name == "BoundFunction" {
        return true;
    }
    let mut has_target = false;
    let mut has_this = false;
    let mut has_args = false;
    for f in &shape.field_names {
        match f.as_str() {
            "«target»" => has_target = true,
            "«this»" => has_this = true,
            "«args»" => has_args = true,
            _ => {}
        }
        if has_target && has_this && has_args {
            return true;
        }
    }
    false
}

/// TypedArray constructor names (mirrors the reference interpreter's
/// `is_typed_array_name`).
pub fn is_typed_array_name(m: &str) -> bool {
    matches!(
        m,
        "Int8Array" | "Uint8Array" | "Uint8ClampedArray" | "Int16Array" | "Uint16Array"
            | "Int32Array" | "Uint32Array" | "Float32Array" | "Float64Array"
            | "BigInt64Array" | "BigUint64Array" | "Float16Array"
    )
}

/// Bytes per element for a TypedArray constructor name.
pub fn typed_array_bpe(m: &str) -> usize {
    crate::runtime::buffer::ElemType::from_ctor(m).map(|t|t.bpe()).unwrap_or(1)
}

/// Escape marker used by the property-key store for lone UTF-16 surrogates.
///
/// ECMAScript property keys are UTF-16 code-unit sequences, while
/// `Shape::field_names` stores Rust `String`s (well-formed UTF-8). A lone
/// surrogate has no UTF-8 spelling, so the store uses an injective encoding:
/// the noncharacter `U+10FFFE` introduces an escaped code point, while a
/// literal `U+10FFFE` is doubled. A lone surrogate `u` is stored as
/// `U+10FFFE` followed by the private-use scalar `U+F0000 + (u - 0xD800)`.
/// Well-formed text (including astral pairs) is stored verbatim except for
/// literal escape-marker escaping.
pub const PROP_KEY_ESCAPE: char = '\u{10fffe}';

/// Does `s` contain the literal storage-escape character U+10FFFE?
///
/// Byte-identical to `s.contains(PROP_KEY_ESCAPE)`, but a property key is
/// almost never non-ASCII: U+10FFFE's UTF-8 spelling starts with byte `0xF4`,
/// so an ASCII (or any no-`0xF4`) key is rejected by one byte scan without
/// running the generic multi-byte substring searcher over the whole string.
#[inline]
pub fn has_prop_key_escape(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == 0xF4 {
            return s.contains(PROP_KEY_ESCAPE);
        }
        i += 1;
    }
    false
}
const PROP_KEY_SURROGATE_BASE: u32 = 0xF0000;

/// The shape store's spelling of a property key given as UTF-16 code units.
pub fn utf16_key_storage_name(units: &[u16]) -> Result<String, String> {
    // Fast path: well-formed UTF-16 with no literal escape marker.
    if let Ok(s) = String::from_utf16(units) {
        if !has_prop_key_escape(&s) {
            return Ok(s);
        }
        let mut out = String::with_capacity(s.len() + 4);
        for c in s.chars() {
            if c == PROP_KEY_ESCAPE {
                out.push(PROP_KEY_ESCAPE);
                out.push(PROP_KEY_ESCAPE);
            } else {
                out.push(c);
            }
        }
        return Ok(out);
    }
    let mut out = String::with_capacity(units.len() + 4);
    let mut i = 0;
    while i < units.len() {
        let u = units[i];
        if (0xD800..=0xDBFF).contains(&u) {
            if let Some(&lo) = units.get(i + 1) {
                if (0xDC00..=0xDFFF).contains(&lo) {
                    let cp = 0x1_0000
                        + (((u as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                    let c = char::from_u32(cp).unwrap_or('\u{fffd}');
                    if c == PROP_KEY_ESCAPE {
                        out.push(PROP_KEY_ESCAPE);
                        out.push(PROP_KEY_ESCAPE);
                    } else {
                        out.push(c);
                    }
                    i += 2;
                    continue;
                }
            }
            out.push(PROP_KEY_ESCAPE);
            out.push(
                char::from_u32(PROP_KEY_SURROGATE_BASE + (u as u32 - 0xD800))
                    .unwrap_or('\u{fffd}'),
            );
            i += 1;
        } else if (0xDC00..=0xDFFF).contains(&u) {
            out.push(PROP_KEY_ESCAPE);
            out.push(
                char::from_u32(PROP_KEY_SURROGATE_BASE + 0x400 + (u as u32 - 0xDC00))
                    .unwrap_or('\u{fffd}'),
            );
            i += 1;
        } else {
            let c = char::from_u32(u as u32).unwrap_or('\u{fffd}');
            if c == PROP_KEY_ESCAPE {
                out.push(PROP_KEY_ESCAPE);
                out.push(PROP_KEY_ESCAPE);
            } else {
                out.push(c);
            }
            i += 1;
        }
    }
    Ok(out)
}

/// Storage spelling of a well-formed JS string key (escaping a literal
/// `U+10FFFE` so it can never alias a stored lone surrogate).
pub fn well_formed_key_storage_name(s: &str) -> String {
    if !has_prop_key_escape(s) {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len() + 4);
    for c in s.chars() {
        if c == PROP_KEY_ESCAPE {
            out.push(PROP_KEY_ESCAPE);
            out.push(PROP_KEY_ESCAPE);
        } else {
            out.push(c);
        }
    }
    out
}

/// Decode a stored property-key spelling back to UTF-16 code units, when it
/// uses the escape representation. `None` means the name is an ordinary
/// UTF-8 key (or an internal engine marker) with no lone surrogate.
pub fn key_storage_units(name: &str) -> Option<Vec<u16>> {
    if !has_prop_key_escape(name) {
        return None;
    }
    let mut out: Vec<u16> = Vec::with_capacity(name.len());
    let mut it = name.chars().peekable();
    while let Some(c) = it.next() {
        if c == PROP_KEY_ESCAPE {
            match it.peek().copied() {
                Some(PROP_KEY_ESCAPE) => {
                    it.next();
                    let mut buf = [0u16; 2];
                    out.extend_from_slice(PROP_KEY_ESCAPE.encode_utf16(&mut buf));
                }
                Some(d) if ('\u{F0000}'..='\u{F07FF}').contains(&d) => {
                    it.next();
                    out.push(0xD800 + (d as u32 - PROP_KEY_SURROGATE_BASE) as u16);
                }
                _ => {
                    // Malformed internal spelling: keep the marker literal
                    // without consuming the following character.
                    let mut buf = [0u16; 2];
                    out.extend_from_slice(c.encode_utf16(&mut buf));
                }
            }
        } else {
            let mut buf = [0u16; 2];
            out.extend_from_slice(c.encode_utf16(&mut buf));
        }
    }
    Some(out)
}

/// Materialize a stored property-key spelling as the guest-visible JS value.
pub fn key_storage_value(name: &str) -> Value {
    match key_storage_units(name) {
        Some(units) => Value::from_utf16_units(units),
        None => Value::String(name.to_string().into()),
    }
}

/// Storage spelling of a guest property-key value (`String` or `Utf16String`).
pub fn key_value_storage_name(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(well_formed_key_storage_name(s.as_str())),
        Value::Utf16String(u) => utf16_key_storage_name(u).ok(),
        _ => None,
    }
}

/// Internal dispatch guard for a guest key value. A raw `Value::String`
/// containing the store's escape marker can otherwise be compared directly
/// with a storage spelling by fast caches; representing the same UTF-16 units
/// as `Utf16String` forces every path through `prop_key`/the storage helpers
/// while remaining the same guest string (`strict_eq` is code-unit based).
pub fn internal_key_value(k: Value) -> Value {
    if let Value::String(s) = &k {
        if has_prop_key_escape(s) {
            let units: Vec<u16> = s.encode_utf16().collect();
            return Value::from_utf16_units(units);
        }
    }
    k
}

/// Guest-visible key value for a `PropKey` (Index canonicalizes to an Int).
pub fn prop_key_value(k: &PropKey) -> Value {
    match k {
        PropKey::Name(n) => key_storage_value(n),
        PropKey::Index(i) => Value::Int(*i as i32),
    }
}

/// ToPropertyKey (ES §7.1.16) for the value kinds the VM supports: strings
/// pass through, numbers canonicalize via `js_number_to_string`, bools and
/// symbols stringify. Objects would need ToPrimitive — a clean Err here
/// (sound refusal, never a guessed key).
pub fn to_prop_key(v: Value) -> Result<Value, String> {
    // Existing VM storage uses the encoded symbol key; keep this adapter
    // until the typed property-key storage migration is complete.
    Ok(match crate::runtime::property_key::primitive_key(v)? {
        Value::Symbol(id) => Value::String(format!("@@symbol:{id}").into()),
        // A well-formed Utf16String that happens to hold a valid code-unit
        // sequence becomes an ordinary String; a genuine lone-surrogate key
        // stays Utf16String so it never leaks the storage encoding to guest
        // code (the shape store encodes it at `prop_key`).
        Value::Utf16String(u) => match String::from_utf16(&u) {
            Ok(s) => Value::String(s.into()),
            Err(_) => Value::Utf16String(u),
        },
        key => key,
    })
}

pub use crate::runtime::object::{proto_of, set_proto_link};

pub fn is_array(heap: &Heap, obj: ObjectRef) -> bool {
    obj_flags(heap, obj).map(|f| f & FLAG_ARRAY != 0).unwrap_or(false)
}

pub fn is_closure(heap: &Heap, obj: ObjectRef) -> bool {
    obj_flags(heap, obj).map(|f| f & FLAG_CLOSURE != 0).unwrap_or(false)
}

/// Check if an object has the bound function fields («target», «this», «args»).
pub fn has_bound_function_fields(heap: &Heap, obj: ObjectRef) -> bool {
    let h = match heap_get(heap, obj) {
        Ok(h) => h,
        Err(_) => return false,
    };
    let shape = match heap.get_shape(h.shape_id) {
        Some(s) => s,
        None => return false,
    };
    // Check for the three bound function fields. One pass with early exit:
    // the previous three separate `any()` scans walked `field_names` three
    // times on every guest call (`unwrap_bound` probes each callee).
    let mut has_target = false;
    let mut has_this = false;
    let mut has_args = false;
    for f in &shape.field_names {
        match f.as_str() {
            "«target»" => has_target = true,
            "«this»" => has_this = true,
            "«args»" => has_args = true,
            _ => {}
        }
        if has_target && has_this && has_args {
            return true;
        }
    }
    false
}

/// Effective flags of an object: `Heap::allocate` zeroes the object's own
/// `flags`, so the ARRAY/CLOSURE markers live on the object's **shape**.
pub fn obj_flags(heap: &Heap, obj: ObjectRef) -> Result<u16, String> {
    let h = heap_get(heap, obj)?;
    Ok(heap.get_shape(h.shape_id).map(|s| s.flags).unwrap_or(0))
}

/// Heap-safe object read — `Heap::get` indexes directly, so guard the range
/// first (no panics on malformed input).
pub fn heap_get<'a>(heap: &'a Heap, obj: ObjectRef) -> Result<&'a HeapObject, String> {
    if obj.0 >= heap.object_count() {
        return Err(format!("object ref {} out of range ({} objects)", obj.0, heap.object_count()));
    }
    Ok(heap.get(obj))
}

pub fn heap_get_mut(heap: &mut Heap, obj: ObjectRef) -> Result<&mut HeapObject, String> {
    if obj.0 >= heap.object_count() {
        return Err(format!("object ref {} out of range ({} objects)", obj.0, heap.object_count()));
    }
    Ok(heap.get_mut(obj))
}

/// Render a value to its JS string form (ToString for primitives; objects
/// render as `[object Object]`-style tags in this closed-world skeleton).
///
/// This is `push_render` over a fresh buffer, so the two forms can never
/// drift; callers that are already building a string (the `+` concat arm) use
/// `push_render`/`concat_text` and skip this buffer entirely.
pub fn render(v: &Value) -> String {
    let mut out = String::new();
    push_render(&mut out, v);
    out
}

/// `render`'s exact text, appended to `out` with no intermediate `String`.
pub fn push_render(out: &mut String, v: &Value) {
    use std::fmt::Write as _;
    if let Some(p) = wrapper_prim(None, v) {
        push_render(out, &p);
        return;
    }
    match v {
        Value::Undefined => out.push_str("undefined"),
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        // `write!` formats straight into the buffer (no temporary String).
        Value::Int(i) => {
            let _ = write!(out, "{i}");
        }
        Value::Float(f) => push_number(out, *f),
        Value::Number(n) => push_number(out, *n),
        Value::String(s) => out.push_str(s.as_str()),
        Value::Utf16String(u) => out.push_str(&String::from_utf16_lossy(u)),
        Value::Symbol(id) => {
            // Never spell the internal id: it is engine identity, and the two
            // guests that legitimately see a symbol's descriptive string
            // (`String(sym)`, `sym.toString()`) go through the interpreter's
            // `SymbolRegistry` (ops_classes/ops_async), not this heap-free
            // renderer. A well-known symbol still renders exactly as node does
            // (`Symbol(Symbol.iterator)`); a local one renders without a
            // description rather than leaking `Symbol(1)`. Every ToString /
            // ToNumber site that could reach a symbol throws first (see
            // `SYMBOL_TO_STRING_ERROR` and `add`'s guard), so this arm is a
            // never-should-happen fallback, not a conversion.
            out.push_str("Symbol(");
            if let Some(name) = well_known_symbol_name(*id) {
                out.push_str("Symbol.");
                out.push_str(name);
            }
            out.push(')');
        }
        Value::Object(_) => out.push_str("[object Object]"),
        // A callable with no interpreter in reach (host-side rendering of a
        // synthesized `Function` parameter list) answers the ECMAScript
        // NativeFunction form, never an invented or truncated source text.
        Value::Closure { .. } => out.push_str("function () { [native code] }"),
        Value::BuiltinMethod { method, .. } => out.push_str(&builtin_method_source(method)),
        // Internal TDZ sentinel — never a normal JS value (erratum E: it must
        // never be exposed); `CheckTDZ` throws before any observable use.
        Value::TdzSentinel => out.push_str("<tdz-sentinel>"),
    }
}

/// ECMAScript Number::toString into `out`: the same Ryū JS formatter as
/// `js_number_to_string`, but formatted into a stack buffer instead of a
/// fresh `String`.
fn push_number(out: &mut String, f: f64) {
    let mut buffer = ryu_js::Buffer::new();
    out.push_str(buffer.format(f));
}

/// `+` concatenation text, built in ONE result allocation.
///
/// The old form was `format!("{}{}", render(a), render(b))`: one `String` per
/// operand, the result buffer, then the shared header. Here the result is
/// reserved at the exact rendered length and each operand's text is pushed
/// into it — a flat string operand is copied straight out of its storage, and
/// only a non-string operand goes through `render` (the caller's renderer, so
/// the VM keeps its heap-aware error/BigInt rendering).
pub fn concat_text(a: &Value, b: &Value, render: impl Fn(&Value) -> String) -> String {
    let mut out = String::with_capacity(text_hint(a) + text_hint(b));
    push_text(&mut out, a, &render);
    push_text(&mut out, b, &render);
    out
}

fn push_text(out: &mut String, v: &Value, render: &impl Fn(&Value) -> String) {
    match v {
        // Objects may render through the heap (BigInt digits, an error's
        // "Name: message"); every primitive is a pure rendering.
        Value::Object(_) => out.push_str(&render(v)),
        _ => push_render(out, v),
    }
}

/// Upper bound on `push_render`'s output length, used only to size the result
/// buffer. Capacity is not observable, so over-reserving is safe and avoids a
/// realloc on the numeric/bool/null operands of `s + 1`.
fn text_hint(v: &Value) -> usize {
    match v {
        Value::String(s) => s.as_str().len(),
        Value::Int(_) => 11,
        Value::Float(_) | Value::Number(_) => 24,
        Value::Bool(_) => 5,
        Value::Undefined => 9,
        Value::Null => 4,
        _ => 32,
    }
}

/// `+` concatenation in the ill-formed-UTF-16 representation: both operands'
/// raw code units in ONE vector (the old form built one vector per operand,
/// then joined them into a third).
pub fn concat_units(a: &Value, b: &Value, render: impl Fn(&Value) -> String) -> Value {
    let mut units: Vec<u16> = Vec::with_capacity(unit_hint(a) + unit_hint(b));
    push_units(&mut units, a, &render);
    push_units(&mut units, b, &render);
    Value::from_utf16_units(units)
}

fn push_units(units: &mut Vec<u16>, v: &Value, render: &impl Fn(&Value) -> String) {
    match v {
        Value::String(s) => units.extend(s.units()),
        Value::Utf16String(u) => units.extend_from_slice(u),
        // Non-string operand: ToString, then its code units (an error object
        // still renders as "Name: message" through the caller's renderer).
        _ => units.extend(render(v).encode_utf16()),
    }
}

fn unit_hint(v: &Value) -> usize {
    match v {
        Value::String(s) => s.len_units(),
        Value::Utf16String(u) => u.len(),
        _ => 8,
    }
}

/// The source text `Function.prototype.toString` answers for a builtin
/// function value. The `NativeFunction` production is
/// `function NativeFunctionAccessor? IdentifierName? ( FormalParameters ) { [ native code ] }`,
/// so the printed name is the builtin's PROPERTY name — the last segment of
/// the internal method string (`FunctionProto.apply` → `apply`,
/// `Temporal.PlainDate.from` → `from`) — and it is OPTIONAL: a name that is
/// not an IdentifierName (the Annex B `RegExp.$&` static accessors) prints
/// without one rather than as text no parser accepts. Printing the raw
/// internal string (`function FunctionProto.apply() { … }`) leaks engine
/// internals into observable output and fails test262's
/// `harness/nativeFunctionMatcher.js` grammar check.
pub fn builtin_method_source(method: &str) -> String {
    let bare = method.rsplit('.').next().unwrap_or(method);
    let bare = bare
        .strip_prefix("get ")
        .or_else(|| bare.strip_prefix("set "))
        .unwrap_or(bare);
    let mut chars = bare.chars();
    let printable = match chars.next() {
        Some(c) => is_id_start(c) && chars.all(is_id_continue),
        None => false,
    };
    if printable {
        format!("function {bare}() {{ [native code] }}")
    } else {
        "function () { [native code] }".to_string()
    }
}

/// ID_Start for the IdentifierName test in `builtin_method_source`.
pub(crate) fn is_id_start(c: char) -> bool {
    c == '_' || c == '$' || c.is_ascii_alphabetic() || (!c.is_ascii() && c.is_alphabetic())
}

/// ID_Continue for the IdentifierName test in `builtin_method_source`.
pub(crate) fn is_id_continue(c: char) -> bool {
    is_id_start(c) || c.is_ascii_digit() || c == '\u{200C}' || c == '\u{200D}'
}

/// ECMAScript Number::toString for the common cases (integral doubles print
/// without a decimal point).
pub use crate::runtime::number::js_number_to_string;

/// Recognize the VM's BigInt primitive representation, not boxed objects.
pub fn bigint_digits<'a>(heap:&'a Heap,v:&Value)->Option<&'a str>{
    let Value::Object(o)=v else{return None;};
    let obj=heap_get(heap,*o).ok()?;
    let shape=heap.get_shape(obj.shape_id)?;
    if shape.name!="BigInt"||shape.field_names.first().map(String::as_str)!=Some("«digits»"){return None;}
    match obj.fields.first(){Some(Value::String(s))=>Some(s),_=>None}
}

pub fn bigint_value(heap:&Heap,v:&Value)->Option<num_bigint::BigInt>{
    num_bigint::BigInt::parse_bytes(bigint_digits(heap,v)?.as_bytes(),10)
}

pub fn same_value_heap(heap:&Heap,a:&Value,b:&Value)->bool{
    match (bigint_digits(heap,a),bigint_digits(heap,b)){
        (Some(x),Some(y))=>x==y,
        (Some(_),None)|(None,Some(_))=>false,
        _=>same_value(a,b),
    }
}

/// Strict equality (===) with Int/Float coercion (spec §1.3).
pub fn strict_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Undefined, Value::Undefined) | (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Float(x)|Value::Number(x), Value::Float(y)|Value::Number(y)) => x == y,
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Utf16String(x),Value::Utf16String(y))=>x==y,
        (Value::Utf16String(x),Value::String(y))|(Value::String(y),Value::Utf16String(x))=>x.iter().copied().eq(y.encode_utf16()),
        (Value::Symbol(x), Value::Symbol(y)) => x == y,
        (Value::Object(x), Value::Object(y)) => x.0 == y.0,
        (Value::Closure { func: x, env: xe }, Value::Closure { func: y, env: ye }) => x == y && xe == ye,
        (Value::Int(x), Value::Float(y)|Value::Number(y)) | (Value::Float(y)|Value::Number(y), Value::Int(x)) => *x as f64 == *y,
        // Builtin method values are equal when they wrap the same method on
        // the same receiver (e.g. `e.constructor === ReferenceError` on a VM
        // error object, where both sides are the global builtin value).
        (
            Value::BuiltinMethod {
                method: x,
                receiver: rx,
            },
            Value::BuiltinMethod {
                method: y,
                receiver: ry,
            },
        ) => x == y && (matches!(x.as_str(), "ArrayProto.values") || strict_eq(rx, ry)),
        _ => false,
    }
}

/// Abstract equality (==) — strict on primitives, identity on objects, plus
/// primitive-wrapper coercion: `new Number(5) == 5` unwraps the wrapper
/// (ES §7.2.15: object vs primitive → ToPrimitive(object)).
pub fn abstract_eq(a: &Value, b: &Value) -> bool {
    if (crate::runtime::coercion::is_html_dda(a) && matches!(b,Value::Null|Value::Undefined)) || (crate::runtime::coercion::is_html_dda(b) && matches!(a,Value::Null|Value::Undefined)) { return true; }
    // Two objects compare by identity even when both box equal primitives.
    if matches!(a,Value::Object(_))&&matches!(b,Value::Object(_)){return strict_eq(a,b);}
    let ua = wrapper_prim(None, a).unwrap_or_else(|| a.clone());
    let ub = wrapper_prim(None, b).unwrap_or_else(|| b.clone());
    if matches!(ua, Value::Object(_)) || matches!(ub, Value::Object(_)) {
        return strict_eq(&ua, &ub);
    }
    // ES loose equality: null and undefined compare equal; a Boolean
    // is converted to a Number before the remaining primitive comparison.
    if matches!((&ua,&ub),(Value::Null,Value::Undefined)|(Value::Undefined,Value::Null)){return true;}
    if let Value::Bool(x)=ua{
        if !matches!(ub,Value::Bool(_)){return abstract_eq(&Value::Int(i32::from(x)),&ub);}
    }
    if let Value::Bool(y)=ub{
        if !matches!(ua,Value::Bool(_)){return abstract_eq(&ua,&Value::Int(i32::from(y)));}
    }
    // number == string → numeric comparison of the string
    if matches!((&ua, &ub), (Value::String(_), Value::Number(_) | Value::Int(_) | Value::Float(_)))
        || matches!((&ua, &ub), (Value::Number(_) | Value::Int(_) | Value::Float(_), Value::String(_)))
    {
        // The enclosing condition is exactly "one side is a String, the other
        // is numeric", so the `_` arm cannot be taken. It answers the
        // identity comparison instead of `unreachable!()`: a panic reachable
        // from a guest comparison would be a crash bug, and this fallback is
        // the same answer the code below would give.
        let (x, y) = match (&ua, &ub) {
            (Value::String(s), n) => (string_to_number(s), as_f64(n).unwrap_or(f64::NAN)),
            (n, Value::String(s)) => (as_f64(n).unwrap_or(f64::NAN), string_to_number(s)),
            _ => return strict_eq(&ua, &ub),
        };
        return x == y;
    }
    strict_eq(&ua, &ub)
}

/// ToNumber for primitives (objects would go through ToPrimitive — objects
/// route there via `vm::coerce`, which parks a guest `@@toPrimitive` /
/// `valueOf` / `toString` call). Strings parse per ES §7.1.4 StringToNumber
/// (same grammar as the reference interpreter's `string_to_number`): trim,
/// empty → 0, 0x/0o/0b prefixes, ±Infinity, else the f64 parser, else NaN.
///
/// # Failures are GUEST-VISIBLE TypeErrors, never internal errors
///
/// Every `Err` this function returns is an abrupt completion with a JS
/// error-kind prefix, so the interpreter materialises it as a real error
/// object and raises it through the handler table (`vm::helpers::js_exception`
/// → `Interpreter::unwind`): `try { +x } catch (e) {}` catches it and the
/// program continues. An *internal* message here (there used to be a
/// "… unsupported in Phase 2 skeleton" escape hatch) is a hard `Err` that
/// terminates the process, so a guest expression could kill the VM. There is
/// no such arm left: a value this heap-free helper cannot convert fails
/// closed with the spec's TypeError.
///
/// Every `Value` variant is accounted for:
/// * `Int`/`Float`/`Number`/`Bool`/`Null`/`Undefined`/`String`/`Symbol` →
///   `coercion::primitive_to_number` (Symbol → the spec's TypeError).
/// * `Utf16String` → also `primitive_to_number`: a value only carries this
///   variant when its code units are not well-formed UTF-8, i.e. when it
///   holds a lone surrogate, which is never white space and never parses
///   (`+"\uD800"` is NaN in node).
/// * `Closure`/`BuiltinMethod` → NaN (a function's ToPrimitive answers its
///   own source text, which never parses; see the note below).
/// * `Object` → ToPrimitive is guest code this function cannot run, so the
///   caller must have unwrapped a primitive wrapper first; an ordinary object
///   here is the spec's §7.1.1 step 5 exhaustion → TypeError. (The VM's
///   opcodes never take this arm for an ordinary object: `vm::coerce`'s
///   `needs_coercion` routes it through the re-entrant ToPrimitive first.)
/// * `TdzSentinel` → an uninitialised binding reached a numeric context
///   without its `CheckTDZ` guard; ReferenceError is the spec's answer.
pub fn as_f64(v: &Value) -> Result<f64, String> {
    // Inline the common numeric/primitive arms before the wrapper-object
    // probe and the coercion dispatch: predicate/loop code converts Int,
    // Float, Bool and Null millions of times per run, and those arms are
    // exactly what `primitive_to_number` answers below.
    match v {
        Value::Int(i) => return Ok(*i as f64),
        Value::Float(f) | Value::Number(f) => return Ok(*f),
        Value::Undefined => return Ok(f64::NAN),
        Value::Null => return Ok(0.0),
        Value::Bool(b) => return Ok(if *b { 1.0 } else { 0.0 }),
        _ => {}
    }
    if let Some(p) = wrapper_prim(None, v) {
        return as_f64(&p);
    }
    if let Some(result)=crate::runtime::coercion::primitive_to_number(v){return result;}
    match v {
        // ToNumber of a function object is NaN in node v22: ToPrimitive
        // (number hint) tries `valueOf` — Function.prototype.valueOf answers
        // the object itself, not a primitive — then `toString`, whose source
        // text never parses as a number. The VM cannot carry own properties
        // on these two variants (`vm_set_prop` silently ignores writes to
        // non-`Object` receivers, and `vm_get_prop` fabricates only
        // call/apply/bind on a closure), so no user-installed
        // `valueOf`/`toString`/`@@toPrimitive` can exist: NaN is exact here,
        // not a guess. (test262 switch/S12.11_A1_T4.js: `isNaN(parseInt)`
        // and `isNaN(isNaN)` must be `true`.)
        Value::BuiltinMethod { .. } | Value::Closure { .. } => Ok(f64::NAN),
        // `Value::Object` needs ToPrimitive (a user `valueOf`/`toString`/
        // `@@toPrimitive` is observable), which callers with VM access run
        // first (wrapper unwrap, then `vm::coerce`). Node's text for the
        // exhausted OrdinaryToPrimitive (ES §7.1.1 step 5) — e.g.
        // `+Object.create(null)` — and a CATCHABLE TypeError, not a fatal
        // refusal. (node v22: "Cannot convert object to primitive value".)
        Value::Object(_) => Err("TypeError: Cannot convert object to primitive value".into()),
        // Unreachable through the opcode lanes (every lexical read is guarded
        // by `CheckTDZ`), but never a panic and never a wrong number.
        Value::TdzSentinel => {
            Err("ReferenceError: Cannot access uninitialized variable".into())
        }
        // `primitive_to_number` above answers every remaining variant; keep
        // the arms explicit so adding a `Value` variant is a compile error
        // rather than a silent refusal.
        Value::Undefined
        | Value::Null
        | Value::Bool(_)
        | Value::Int(_)
        | Value::Float(_)
        | Value::Number(_)
        | Value::String(_)
        | Value::Utf16String(_)
        | Value::Symbol(_) => Err("TypeError: Cannot convert value to a number".into()),
    }
}

/// ES §7.1.4 StringToNumber (mirrors the reference interpreter's
/// `string_to_number` so both paths agree with node).
pub use crate::runtime::number::string_to_number;

/// ES §7.1.6 ToInt32: ToNumber, then modulo 2^32 (NaN/±Inf → 0).
pub fn to_int32(v: &Value) -> Result<i32, String> {
    Ok(crate::runtime::number::to_int32(as_f64(v)?))
}

/// ES §7.1.7 ToUint32 (same reduction, unsigned view).
pub fn to_uint32(v: &Value) -> Result<u32, String> {
    Ok(to_int32(v)? as u32)
}

/// Bitwise / shift operators (ES §13.5–13.7). Int op Int stays Int.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitOp {
    And,
    Or,
    Xor,
    Shl,
    Shr,
    UShr,
}

pub fn bit_binop(op: BitOp, a: Value, b: Value) -> Result<Value, String> {
    let x = to_int32(&a)?;
    let y = to_int32(&b)?;
    let r = match op {
        BitOp::And => x & y,
        BitOp::Or => x | y,
        BitOp::Xor => x ^ y,
        BitOp::Shl => x.wrapping_shl(y as u32),
        BitOp::Shr => x.wrapping_shr(y as u32),
        BitOp::UShr => {
            // The result is unsigned. Keep the i32 fast path when it fits;
            // f64 stores the remaining u32 values exactly, without boxing.
            let unsigned = (x as u32).wrapping_shr(y as u32);
            return Ok(if unsigned <= i32::MAX as u32 {
                Value::Int(unsigned as i32)
            } else {
                Value::Float(unsigned as f64)
            });
        }
    };
    Ok(Value::Int(r))
}

/// `**` (ES §13.8): numeric exponentiation, always a Float.
pub fn pow(a: Value, b: Value) -> Result<Value, String> {
    let (x, y) = (as_f64(&a)?, as_f64(&b)?);
    Ok(Value::Float(crate::runtime::math::pow(x, y)))
}

/// Names of the builtin globals the VM resolves when the global env object
/// does not carry the name (mirrors the reference interpreter's global set
/// for the subset the VM implements). Kept in one place so the lowerer
/// (which must accept these names at top level) and the interpreter (which
/// materialises their values) stay in sync.
/// Builtins that resolve at runtime through the env chain in FUNCTION
/// bodies only (not in `<main>`'s closed world): `print` — the host print
/// used by the test262 harness `$DONE` report. Keeping it out of
/// `BUILTIN_GLOBALS` means a top-level `print(...)` in `<main>` still makes
/// the VM tier decline cleanly (no double-print when an earlier tier
/// already produced output).
pub const RUNTIME_BUILTIN_GLOBALS: &[&str] = &["print"];

pub const BUILTIN_GLOBALS: &[&str] = &[
    "String",
    "Number",
    "BigInt",
    "Boolean",
    "Object",
    "Symbol",
    "Error",
    "TypeError",
    "RangeError",
    "SyntaxError",
    "ReferenceError",
    "EvalError",
    "URIError",
    "AggregateError",
    "SuppressedError",
    "NaN",
    "Infinity",
    // Constructible builtins the VM can subclass / construct (typed arrays
    // get a real minimal implementation in ops_classes.rs; the rest are
    // callable/constructible only where call_builtin supports them —
    // anything unsupported is a clean Err, never a wrong answer).
    "Int8Array",
    "Uint8Array",
    "Uint8ClampedArray",
    "Int16Array",
    "Uint16Array",
    "Int32Array",
    "Uint32Array",
    "Float32Array",
    "Float64Array",
    "BigInt64Array",
    "BigUint64Array",
    "Float16Array",
    "ArrayBuffer",
    "DataView",
    "Map",
    "Set",
    "Iterator",
    "DisposableStack",
    "AsyncDisposableStack",
    "WeakMap",
    "WeakSet",
    "WeakRef",
    "FinalizationRegistry",
    "Promise",
    "Array",
    "Function",
    "Date",
    "RegExp",
    "Proxy",
    "Reflect",
    "JSON",
    "Math",
    // Namespaces are materialized as canonical global objects rather than
    // builtin method values; the bytecode lowerer must still accept their
    // identifiers at top level.
    "Intl",
    "Atomics",
    // `eval` resolves to a builtin method value; direct `eval(...)` calls are
    // special-cased by the lowerer into the `Eval` opcode (caller scope),
    // while indirect eval goes through call_builtin (global scope).
    "eval",
    // Global function objects (installed on the VM global env as builtin
    // methods; call_builtin implements them).
    "parseInt",
    "parseFloat",
    "isNaN",
    "isFinite",
    "encodeURIComponent",
    "decodeURIComponent",
    "encodeURI",
    "decodeURI",
    "escape",
    "unescape",
    "SharedArrayBuffer",
    // ShadowRealm (ES proposal): a real per-realm constructor installed on
    // every realm's global object, including realms created by
    // `$262.createRealm`. See `vm/ops_shadowrealm.rs`.
    "ShadowRealm",
];

/// True when `name` is a builtin constructor the VM can construct through
/// the `«new:name»` marker (see `builtin_global`): the constructible builtins,
/// the Error constructors and the typed arrays.
pub fn is_constructible_name(name: &str) -> bool {
    crate::vm::ops_classes::is_constructible_builtin(name)
        || is_error_ctor(name)
        || is_typed_array_name(name)
        // ShadowRealm is constructible; its [[Construct]] is implemented in
        // `vm/realms::vm_construct_foreign_builtin` (the `«realm:…»` tag is
        // what routes `new ShadowRealm()` there).
        || name == "ShadowRealm"
}

/// Well-known symbol ids, identical to the reference interpreter's
/// `well_known_symbol` (so `Symbol.iterator` from source and the VM's
/// internal `SYMBOL_ITERATOR` are the same key).
pub use crate::runtime::symbol::well_known_symbol;

/// True for the Error-constructor names (callable with or without `new`).
pub fn is_error_ctor(m: &str) -> bool {
    matches!(
        m,
        "Error" | "TypeError" | "RangeError" | "SyntaxError" | "ReferenceError" | "EvalError"
            | "URIError" | "AggregateError" | "SuppressedError"
    )
}

/// If `err` is a JS abrupt-completion string of the form `"<Kind>: <msg>"`
/// (Kind an error-constructor name), split it into (kind, msg). Internal
/// (non-JS) errors return `None` and stay hard `Err`s.
pub fn js_exception(err: &str) -> Option<(&'static str, &str)> {
    const KINDS: &[&str] = &[
        "TypeError",
        "ReferenceError",
        "RangeError",
        "SyntaxError",
        "EvalError",
        "URIError",
        "AggregateError",
        "SuppressedError",
    ];
    for k in KINDS {
        if let Some(rest) = err.strip_prefix(k) {
            if let Some(msg) = rest.strip_prefix(": ") {
                return Some((k, msg));
            }
        }
    }
    None
}

/// The builtin value for a global name, if the VM provides one. Error
/// constructors and the conversion functions are `BuiltinMethod` values
/// dispatched by `ops_async::call_builtin`; `NaN`/`Infinity` are numbers.
pub fn builtin_global(name: &str) -> Option<Value> {
    match name {
        "«host:detachArrayBuffer»" => Some(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"$262.detachArrayBuffer".into()}),
        "«host:IsHTMLDDA»" => Some(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"$262.IsHTMLDDA".into()}),
        "«host:createRealm»" => Some(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"$262.createRealm".into()}),
        "NaN" => Some(Value::Float(f64::NAN)),
        "Infinity" => Some(Value::Float(f64::INFINITY)),
        // Host print (test262 harness $DONE reports through it): a builtin
        // method value; call_builtin renders the arguments to stdout.
        "print" => Some(Value::BuiltinMethod {
            receiver: Box::new(Value::Null),
            method: "print".to_string(),
        }),
        "String" | "Number" | "BigInt" | "Boolean" | "Object" | "Symbol" | "Error" | "TypeError"
        | "RangeError" | "SyntaxError" | "ReferenceError" | "EvalError" | "URIError"
        | "AggregateError" | "SuppressedError" => {
            Some(Value::BuiltinMethod {
                receiver: Box::new(Value::Null),
                method: name.to_string(),
            })
        }
        // ShadowRealm (ES proposal). The value carries the home-realm routing
        // tag that `realms::split_realm_builtin` consumes, so a bare
        // `ShadowRealm` read, a `ShadowRealm.prototype` read and
        // `new ShadowRealm()` all reach the owned interceptors in
        // `vm/realms.rs` (see `vm/ops_shadowrealm.rs`). The lowerer's
        // `«new:…»` marker resolves to the SAME value: `Instr::New` routes a
        // realm-tagged builtin through `vm_construct_foreign_builtin`.
        "ShadowRealm" | "«new:ShadowRealm»" => Some(Value::BuiltinMethod {
            receiver: Box::new(Value::Null),
            method: "«realm:0»ShadowRealm".into(),
        }),
        // Constructible / namespace builtins: a BuiltinMethod value; `new X()`
        // and calls dispatch through call_builtin (typed arrays are really
        // implemented; the rest clean-Err where unsupported).
        n if is_typed_array_name(n)
            || matches!(
                n,
                "ArrayBuffer" | "DataView" | "Map" | "Set" | "Iterator" | "WeakMap" | "WeakSet"
                    | "WeakRef" | "FinalizationRegistry" | "Promise" | "Array" | "Function" | "Date" | "RegExp" | "Proxy"
                    | "Reflect" | "JSON" | "Math" | "eval" | "SharedArrayBuffer"
            ) => Some(Value::BuiltinMethod {
            receiver: Box::new(Value::Null),
            method: n.to_string(),
        }),
        // Global function objects.
        n if matches!(
            n,
            "parseInt" | "parseFloat" | "isNaN" | "isFinite" | "encodeURIComponent"
                | "decodeURIComponent" | "encodeURI" | "decodeURI" | "escape" | "unescape"
        ) => Some(Value::BuiltinMethod {
            receiver: Box::new(Value::Null),
            method: n.to_string(),
        }),
        // `«new:X»` — the lowerer's marker for `new X(…)` where X is a builtin
        // constructor name: resolves to a BuiltinMethod whose method is
        // `new:X`, which call_builtin dispatches to vm_construct_builtin. This
        // keeps `new Builtin(…)` on the generic Call path (the interpreter's
        // inline New handler only special-cases Object/Error/typed arrays).
        n if n.starts_with("«new:") && n.ends_with('»') => {
            let inner = &n["«new:".len()..n.len() - '»'.len_utf8()];
            if is_constructible_name(inner) || inner.starts_with("Temporal.") {
                Some(Value::BuiltinMethod {
                    receiver: Box::new(Value::Null),
                    method: format!("new:{inner}"),
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Registry of primitive-wrapper objects (`new String/Number/Boolean(x)` →
/// StringObj/NumberObj/BooleanObj with a `«prim»` slot), keyed by object ref.
/// The free comparison/conversion helpers (`as_f64`, `render`,
/// `abstract_eq`) have no heap access, so wrappers register their wrapped
/// primitive here at construction time (in `vm_construct_builtin`); the
/// heap slot remains the source of truth for heap-aware readers.
pub fn wrapper_prims() -> &'static std::sync::Mutex<std::collections::HashMap<usize, Value>> {
    static REG: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<usize, Value>>> =
        std::sync::OnceLock::new();
    REG.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// If `v` is a primitive-wrapper object (StringObj/NumberObj/BooleanObj —
/// the shapes `new String/Number/Boolean(x)` build, mirroring the reference
/// interpreter), return the wrapped primitive (registry first, then the
/// heap `«prim»` slot when a heap is supplied).
pub fn wrapper_prim(heap: Option<&Heap>, v: &Value) -> Option<Value> {
    let Value::Object(o) = v else { return None; };
    if let Some(heap) = heap {
        // Object IDs are local to their arena. Never use the legacy global
        // cache for a heap-aware conversion: another isolate may use the
        // same numeric ObjectRef for an unrelated object.
        return heap.wrapped_primitive(*o);
    }
    // Legacy heap-free numeric/rendering helpers cannot inspect the owning
    // heap. Preserve their cache adapter until guest-call context is supplied.
    wrapper_prims().lock().ok()?.get(&o.0).cloned()
}

pub fn int_or_float(i: i64) -> Value {
    if i >= i32::MIN as i64 && i <= i32::MAX as i64 {
        Value::Int(i as i32)
    } else {
        Value::Float(i as f64)
    }
}

/// f64 → Value (integral values that fit i32 become Int, else Number).
pub fn num_value(f: f64) -> Value {
    // The integer representation cannot encode -0, which is observable
    // through SameValue and reciprocal division.
    if f == 0.0 && f.is_sign_negative() {
        return Value::Float(f);
    }
    if !f.is_nan() && f == f.trunc() && f.abs() < 2147483648.0 {
        Value::Int(f as i64 as i32)
    } else {
        Value::Number(f)
    }
}

/// ToNumber (ES §7.1.4) for the primitive subset the VM handles.
pub fn to_number(v: &Value) -> Result<f64, String> {
    as_f64(v)
}

/// SameValue: NaN equals NaN; the two signs of zero are distinct.
/// Int, Float and Number are representations of the same ECMAScript type.
pub fn same_value(a: &Value, b: &Value) -> bool {
    crate::runtime::coercion::numeric_same_value(a,b,false)
        .unwrap_or_else(||strict_eq(a,b))
}

/// JSON string quoting (ES §24.5.2.2 QuoteJSONString): escapes the mandatory
/// control characters plus `"` and `\\`.
pub use crate::runtime::string::{json_quote,json_quote_units};

/// Append `s` to `out` as a JSON string literal — the same bytes
/// [`json_quote`] returns, without the intermediate allocation. A string with
/// nothing to escape (the common case: identifiers, digits, ordinary text) is
/// `"` + the original bytes + `"`, exactly what the escaping loop produces for
/// those characters; anything else defers to `json_quote` so the escape table
/// lives in one place.
pub fn json_quote_into(out:&mut String,s:&str){
    if !s.bytes().any(|b|b<0x20||b==b'"'||b==b'\\'){
        out.push('"');
        out.push_str(s);
        out.push('"');
    }else{
        out.push_str(&json_quote(s));
    }
}

/// Append `units` to `out` as a Well-Formed JSON string literal — the same
/// bytes [`json_quote_units`] returns, without the intermediate allocation.
/// A code-unit sequence with nothing to escape and no lone surrogate decodes
/// to ordinary characters, so it is `"` + those characters + `"`.
pub fn json_quote_units_into(out:&mut String,units:&[u16]){
    let clean=units.iter().all(|&u|
        u>=0x20&&u!=0x22&&u!=0x5c&&!(0xd800..0xe000).contains(&u));
    if clean{
        out.push('"');
        for c in char::decode_utf16(units.iter().copied()).flatten(){ out.push(c); }
        out.push('"');
    }else{
        out.push_str(&json_quote_units(units));
    }
}

/// Append the ECMAScript `Number::toString` form of `f` (ES §6.1.6.1.20) —
/// byte-identical to [`js_number_to_string`] — without the intermediate
/// `String`: Ryū formats into a stack buffer.
pub fn json_push_number(out:&mut String,f:f64){
    push_number(out,f);
}

/// Append the canonical decimal form of `v` — byte-identical to `v.to_string()`
/// — without allocating a temporary `String`.
pub fn json_push_i64(out:&mut String,v:i64){
    let mut buf=[0u8;20];
    let mut i=buf.len();
    let mut m=v.unsigned_abs();
    loop{
        i-=1;
        buf[i]=b'0'+(m%10) as u8;
        m/=10;
        if m==0{ break; }
    }
    if v<0{ i-=1; buf[i]=b'-'; }
    if let Ok(text)=std::str::from_utf8(&buf[i..]){ out.push_str(text); }
}

/// A small JSON parser (ES §24.5.1) producing VM values on the given heap:
/// objects become ordinary objects, arrays become array objects.
/// Returns Err("SyntaxError: …") on malformed input (never panics).
pub fn json_parse(heap: &mut Heap, s: &str) -> Result<Value, String> {
    let bytes: Vec<char> = s.chars().collect();
    let mut p = JsonParser {
        chars: &bytes,
        pos: 0,
        heap,
    };
    p.skip_ws();
    let v = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.chars.len() {
        return Err("SyntaxError: Unexpected token in JSON".into());
    }
    Ok(v)
}

struct JsonParser<'a, 'h> {
    chars: &'a [char],
    pos: usize,
    heap: &'h mut Heap,
}

impl<'a, 'h> JsonParser<'a, 'h> {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }
    fn next(&mut self) -> Option<char> {
        let c = self.peek();
        if c.is_some() {
            self.pos += 1;
        }
        c
    }
    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(' ' | '\t' | '\n' | '\r')) {
            self.pos += 1;
        }
    }
    fn expect(&mut self, c: char) -> Result<(), String> {
        if self.next() == Some(c) {
            Ok(())
        } else {
            Err(format!("SyntaxError: Expected '{c}' in JSON"))
        }
    }
    fn parse_value(&mut self) -> Result<Value, String> {
        self.skip_ws();
        match self.peek() {
            Some('n') => self.parse_lit("null", Value::Null),
            Some('t') => self.parse_lit("true", Value::Bool(true)),
            Some('f') => self.parse_lit("false", Value::Bool(false)),
            Some('"') => Ok(Value::String(self.parse_string()?.into())),
            Some('[') => self.parse_array(),
            Some('{') => self.parse_object(),
            Some(c) if c == '-' || c.is_ascii_digit() => self.parse_number(),
            _ => Err("SyntaxError: Unexpected token in JSON".into()),
        }
    }
    fn parse_lit(&mut self, lit: &str, v: Value) -> Result<Value, String> {
        for c in lit.chars() {
            if self.next() != Some(c) {
                return Err("SyntaxError: Invalid literal in JSON".into());
            }
        }
        Ok(v)
    }
    fn parse_string(&mut self) -> Result<String, String> {
        self.expect('"')?;
        let mut out = String::new();
        loop {
            match self.next() {
                None => return Err("SyntaxError: Unterminated string in JSON".into()),
                Some('"') => return Ok(out),
                Some('\\') => match self.next() {
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some('/') => out.push('/'),
                    Some('b') => out.push('\u{08}'),
                    Some('f') => out.push('\u{0c}'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('u') => {
                        let mut code = 0u32;
                        for _ in 0..4 {
                            let c = self.next().ok_or("SyntaxError: Bad \\u escape")?;
                            code = code * 16
                                + c.to_digit(16).ok_or("SyntaxError: Bad \\u escape")?;
                        }
                        out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                    }
                    _ => return Err("SyntaxError: Bad escape in JSON".into()),
                },
                // Unescaped control characters U+0000..U+001F are never
                // legal JSONStringCharacters (ECMA-404).
                Some(c) if c <= '\u{001f}' =>
                    return Err("SyntaxError: unescaped control character in JSON".into()),
                Some(c) => out.push(c),
            }
        }
    }
    fn parse_number(&mut self) -> Result<Value, String> {
        // JSONNumber grammar is narrower than Rust's float parser. In
        // particular: no leading zero, missing fractional/exponent digits,
        // plus sign, hex, Infinity or NaN. Keep the full original token for
        // correctly rounded conversion and signed-zero preservation.
        let start = self.pos;
        if self.peek() == Some('-') {
            self.pos += 1;
        }
        match self.peek() {
            Some('0') => self.pos += 1,
            Some('1'..='9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return Err("SyntaxError: Invalid number in JSON".into()),
        }
        if self.peek() == Some('.') {
            self.pos += 1;
            if !matches!(self.peek(), Some('0'..='9')) {
                return Err("SyntaxError: Invalid fractional part in JSON".into());
            }
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some('+' | '-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some('0'..='9')) {
                return Err("SyntaxError: Invalid exponent in JSON".into());
            }
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        let text: String = self.chars[start..self.pos].iter().collect();
        text.parse::<f64>()
            .map(num_value)
            .map_err(|_| "SyntaxError: Invalid number in JSON".into())
    }
    fn parse_array(&mut self) -> Result<Value, String> {
        self.expect('[')?;
        let mut elems = Vec::new();
        self.skip_ws();
        if self.peek() == Some(']') {
            self.pos += 1;
            return Ok(self.make_array(elems));
        }
        loop {
            elems.push(self.parse_value()?);
            self.skip_ws();
            match self.next() {
                Some(',') => continue,
                Some(']') => return Ok(self.make_array(elems)),
                _ => return Err("SyntaxError: Expected ',' or ']' in JSON".into()),
            }
        }
    }
    fn make_array(&mut self, elems: Vec<Value>) -> Value {
        let shape = self.heap.create_shape(
            "Array".into(),
            vec![],
            vec![],
            crate::vm::helpers::FLAG_ARRAY,
            crate::ir::types::ElemKind::PackedObject,
        );
        let obj = self.heap.allocate(shape, elems.len());
        {
            let h = self.heap.get_mut(obj);
            for (i, v) in elems.into_iter().enumerate() {
                h.fields[i] = v;
            }
        }
        Value::Object(obj)
    }
    fn make_object(&mut self, pairs: Vec<(String, Value)>) -> Value {
        let names: Vec<String> = pairs.iter().map(|(k, _)| k.clone()).collect();
        let shape = self.heap.create_shape(
            "Object".into(),
            names,
            vec![crate::vm::helpers::dynamic_field_type(); pairs.len()],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let obj = self.heap.allocate(shape, pairs.len());
        {
            let h = self.heap.get_mut(obj);
            for (i, (_, v)) in pairs.into_iter().enumerate() {
                h.fields[i] = v;
            }
        }
        Value::Object(obj)
    }
    fn parse_object(&mut self) -> Result<Value, String> {
        self.expect('{')?;
        let mut pairs: Vec<(String, Value)> = Vec::new();
        self.skip_ws();
        if self.peek() == Some('}') {
            self.pos += 1;
            return Ok(self.make_object(pairs));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect(':')?;
            let val = self.parse_value()?;
            pairs.push((key, val));
            self.skip_ws();
            match self.next() {
                Some(',') => continue,
                Some('}') => return Ok(self.make_object(pairs)),
                _ => return Err("SyntaxError: Expected ',' or '}' in JSON".into()),
            }
        }
    }
}

/// `typeof` result string for a value (spec §1.2; the TDZ sentinel is
/// guarded by `CheckTDZ`/`TypeOf` before this is called).
pub(crate) fn is_proxy_revoker(heap:&Heap,o:ObjectRef)->bool{
    heap_get(heap,o).ok().is_some_and(crate::runtime::object::is_proxy_revoker)
}

pub(crate) fn is_proxy_callable(heap:&Heap,o:ObjectRef)->bool{
    heap_get(heap,o).ok().is_some_and(crate::runtime::object::is_proxy_callable)
}

pub fn type_of(v: &Value, heap: &Heap) -> String {
    if crate::runtime::coercion::is_html_dda(v) { return "undefined".into(); }
    match v {
        Value::Undefined => "undefined",
        Value::Null => "object",
        Value::Bool(_) => "boolean",
        Value::Int(_) | Value::Float(_) | Value::Number(_) => "number",
        Value::String(_)|Value::Utf16String(_) => "string",
        Value::Symbol(_) => "symbol",
        Value::Closure { .. } | Value::BuiltinMethod { .. } => "function",
        Value::Object(o) => {
            // A class object is callable/constructible: `typeof C` is
            // "function" (node), even though the VM stores it as an ordinary
            // heap object with the Class flag.
            if bigint_digits(heap,v).is_some(){
                "bigint"
            } else if is_closure(heap, *o) || is_class(heap, *o) || is_proxy_revoker(heap,*o) || is_proxy_callable(heap,*o)
                || has_bound_function_fields(heap, *o) {
                "function"
            } else {
                "object"
            }
        }
        Value::TdzSentinel => "undefined",
    }
    .to_string()
}

#[inline]
pub fn to_boolean_heap(heap:&Heap,v:&Value)->bool{
    if let Some(d)=bigint_digits(heap,v){d!="0"}else{to_boolean(v)}
}

/// ToBoolean — never throws (spec §1.2).
pub use crate::runtime::coercion::to_boolean;

/// Numeric binary operator (spec §1.3). Int op Int stays Int when it fits in
/// i32 (JS would widen to double on overflow — skeleton widens to Float).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

pub fn num_binop(op: NumOp, a: Value, b: Value) -> Result<Value, String> {
    if let (Value::Int(x), Value::Int(y)) = (&a, &b) {
        let (x, y) = (*x as i64, *y as i64);
        return Ok(match op {
            NumOp::Add => int_or_float(x.wrapping_add(y)),
            NumOp::Sub => int_or_float(x.wrapping_sub(y)),
            NumOp::Mul if (x == 0 && y < 0) || (y == 0 && x < 0) => Value::Float(-0.0),
            NumOp::Mul => int_or_float(x.wrapping_mul(y)),
            // JS `/` always produces a double (1/2 === 0.5, never 0): the
            // i32 operands convert to f64 exactly, so the division is the
            // correctly-rounded IEEE result. y == 0 → ±Infinity/NaN.
            NumOp::Div if y == 0 => Value::Float(x as f64 / 0.0),
            NumOp::Div => Value::Float(x as f64 / y as f64),
            NumOp::Mod if y == 0 => Value::Float(f64::NAN),
            NumOp::Mod => {
                let rem = x.wrapping_rem(y);
                if rem == 0 && x < 0 { Value::Float(-0.0) } else { int_or_float(rem) }
            },
        });
    }
    let (x, y) = (as_f64(&a)?, as_f64(&b)?);
    let r = match op {
        NumOp::Add => x + y,
        NumOp::Sub => x - y,
        NumOp::Mul => x * y,
        NumOp::Div => x / y,
        NumOp::Mod => x % y,
    };
    Ok(Value::Float(r))
}

/// node v22.24.0's text for ToString of a Symbol (ES §7.1.17 step 1): reached
/// by `+` when either operand is a String, by template literals, by
/// `String.prototype.concat`, by `Array.prototype.join` and by every other
/// ToString site — never by `String(sym)` / `sym.toString()`, which are the two
/// spellings ES carves out for symbols.
pub const SYMBOL_TO_STRING_ERROR: &str = "TypeError: Cannot convert a Symbol value to a string";

/// node v22.24.0's text for ToNumber of a Symbol (ES §7.1.4 step 1): reached by
/// `sym * 1`, `-sym`, `+sym`, `sym | 0`, `Number(sym)` and by `+` when neither
/// operand is a String.
pub const SYMBOL_TO_NUMBER_ERROR: &str = "TypeError: Cannot convert a Symbol value to a number";

/// The well-known symbol NAME for a well-known id (`Symbol.iterator` →
/// `"iterator"`), or `None` for a locally created / registered symbol.
///
/// Mirrors `runtime::symbol::SymbolRegistry::description`'s table: rendering a
/// symbol must never print its raw id, which is engine identity a guest can
/// observe (`Symbol(18446744073709551613)` for `Symbol.iterator` leaked the
/// u64 well-known id into stdout). This table needs no heap and no registry, so
/// the heap-free renderers below can spell a well-known symbol exactly the way
/// `Symbol.iterator.toString()` does.
pub fn well_known_symbol_name(id: u64) -> Option<&'static str> {
    const NAMES: [&str; 15] = [
        "toPrimitive",
        "iterator",
        "toStringTag",
        "hasInstance",
        "isConcatSpreadable",
        "species",
        "match",
        "replace",
        "search",
        "split",
        "unscopables",
        "asyncIterator",
        "dispose",
        "asyncDispose",
        "matchAll",
    ];
    NAMES
        .into_iter()
        .find(|name| crate::runtime::symbol::well_known_symbol(name) == Some(id))
}

/// `+` semantics: string concat if either side is a string, else numeric add.
pub fn add(a: Value, b: Value) -> Result<Value, String> {
    // ES §13.15.3 steps 7-9: once both operands are primitives, `+` applies
    // ToString to both when either is a String, and ToNumeric otherwise —
    // and BOTH conversions reject a Symbol (§7.1.17, §7.1.4). The concat
    // lanes below cannot throw (`concat_units`/`concat_text` answer a Value),
    // so without this guard the heap-free renderer spelled the symbol as its
    // internal id AND the abrupt completion was dropped:
    // `Symbol("d") + ""` answered `"Symbol(1)"` where node throws.
    if matches!(a, Value::Symbol(_)) || matches!(b, Value::Symbol(_)) {
        return Err(if matches!(a, Value::String(_) | Value::Utf16String(_))
            || matches!(b, Value::String(_) | Value::Utf16String(_))
        {
            SYMBOL_TO_STRING_ERROR.into()
        } else {
            SYMBOL_TO_NUMBER_ERROR.into()
        });
    }

    // ECMAScript strings are sequences of UTF-16 code units, including lone
    // surrogates. Never round-trip Utf16String through lossy UTF-8 rendering.
    if matches!(a, Value::Utf16String(_)) || matches!(b, Value::Utf16String(_)) {
        return Ok(concat_units(&a, &b, render));
    }
    if matches!(a, Value::String(_)) || matches!(b, Value::String(_)) {
        // Both well-formed strings: lazy rope, O(1) and flatten-on-read, so a
        // chained `s = s + a + b` is O(n) instead of re-copying the prefix.
        // A non-string operand falls back to the one-allocation eager render.
        if let Some(v) = crate::vm::ops_strings::concat_string_values(&a, &b) {
            return Ok(v);
        }
        return Ok(Value::String(concat_text(&a, &b, render).into()));
    }
    num_binop(NumOp::Add, a, b)
}

pub fn neg(v: Value) -> Result<Value, String> {
    match v {
        Value::Int(0) => Ok(Value::Float(-0.0)),
        Value::Int(i) => Ok(int_or_float(-(i as i64))),
        Value::Float(f) | Value::Number(f) => Ok(Value::Float(-f)),
        // Unary minus first runs ToNumber on primitive operands. Preserve
        // the optimized numeric arms and signed zero; reject objects whose
        // observable ToPrimitive needs a verified guest-call continuation.
        other => Ok(Value::Float(-as_f64(&other)?)),
    }
}

/// Ordered/equality comparison operators (spec §1.3).
#[derive(Debug, Clone, Copy)]
pub enum CmpOp {
    Eq,
    Ne,
    StrictEq,
    StrictNe,
    Lt,
    Le,
    Gt,
    Ge,
}

pub fn compare(op: CmpOp, a: &Value, b: &Value) -> Result<bool, String> {
    use CmpOp::*;
    match op {
        StrictEq => Ok(strict_eq(a, b)),
        StrictNe => Ok(!strict_eq(a, b)),
        Eq => Ok(abstract_eq(a, b)),
        Ne => Ok(!abstract_eq(a, b)),
        Lt | Le | Gt | Ge => {
            // Both operands are Strings ⇒ compare UTF-16 code units (ES
            // §7.2.13 step 3). `string_units` answers `Some` for exactly the
            // two String carriers, so this needs no `unreachable!()`: any
            // other shape falls through to the numeric branch, which is the
            // ToPrimitive-then-ToNumber path those values take.
            if let (Some(x), Some(y)) = (a.string_units(), b.string_units()) {
                Ok(match op{Lt=>x<y,Le=>x<=y,Gt=>x>y,_=>x>=y})
            } else {
                let (x, y) = (as_f64(a)?, as_f64(b)?);
                Ok(match op {
                    Lt => x < y,
                    Le => x <= y,
                    Gt => x > y,
                    _ => x >= y,
                })
            }
        }
    }
}

/// A property key, normalized from a JS value (spec: ToPropertyKey).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PropKey {
    /// String or symbol key.
    Name(String),
    /// Canonical numeric index (array element).
    Index(i64),
}

/// The ES [[BuiltinTag]] behind `Object.prototype.toString` (ES §19.1.3.6):
/// a fixed brand table, NOT the VM's internal shape name. A plain object
/// whose shape transitioned when a field was added (`Object+valueOf`) is
/// still "[object Object]", and every error constructor is "[object Error]"
/// regardless of its own name.
pub fn builtin_tag(shape_name: &str) -> String {
    if is_typed_array_name(shape_name) {
        return shape_name.to_string();
    }
    if is_error_ctor(shape_name) {
        return "Error".to_string();
    }
    match shape_name {
        "Array" | "Map" | "Set" | "WeakMap" | "WeakSet" | "WeakRef" | "FinalizationRegistry" | "Promise" | "Date" | "RegExp"
        | "Arguments" | "Function" | "Boolean" | "Number" | "String" | "Symbol" | "BigInt"
        | "ArrayBuffer" | "SharedArrayBuffer" | "DataView" | "Generator" => {
            shape_name.to_string()
        }
        _ => "Object".to_string(),
    }
}

/// `CanonicalNumericIndexString` (ES §7.1.17): the string form of an
/// array index — `"0"`, `"1"`, `"4294967294"`. Leading zeros, signs,
/// whitespace and out-of-range values are NOT canonical, so `a["01"]` is
/// an ordinary property, not element 1.
pub fn canonical_array_index(s: &str) -> Option<i64> {
    crate::runtime::property_key::canonical_index(s).map(|i|i as i64)
}

/// The canonical string form of a property key for shape/field lookups.
/// An array-index key on an ordinary object IS the string key: `o[1]`
/// reads the own property `"1"` (ES §10.4.2.1 / §13.3.2), and a negative
/// index is the string `"-1"` (never an array index). Only the array
/// backing-store paths consume `PropKey::Index` directly.
pub fn prop_key_name(k: &PropKey) -> String {
    match k {
        PropKey::Name(n) => n.clone(),
        PropKey::Index(i) => i.to_string(),
    }
}

/// `CanonicalNumericIndexString` of `prop_key(v)`'s NAME, computed WITHOUT
/// materialising the key string.
///
/// Exactly `prop_key(v).ok().and_then(|k| canonical_index(&prop_key_name(&k)))`
/// — the expression the interpreter evaluated on every element access — but an
/// integer key answers arithmetically (`Int(7)` is index 7) instead of
/// `"7".to_string()` parsed back, so a dense element read allocates nothing.
pub fn canonical_index_of_key(v: &Value) -> Option<i64> {
    match v {
        // `Value::Int` is i32: every non-negative value is a canonical index
        // (no leading zeros, and 2^31-1 < 2^32-1).
        Value::Int(i) => {
            let i = *i as i64;
            (i >= 0).then_some(i)
        }
        Value::Float(f) | Value::Number(f) => {
            let f = *f;
            if f.is_nan() || f.fract() != 0.0 || !(f.abs() < 9.007199254740992e15) {
                // The key name is `js_number_to_string(f)` for a non-integral,
                // non-finite or beyond-2^53 value — "1.5", "1e+21",
                // "Infinity", "9007199254740992" — never a canonical index
                // string (the last one is out of range).
                return None;
            }
            // Integral: `-0.0` canonicalises to index 0 ("0"), exactly like
            // `prop_key`, which folds it into `PropKey::Index(0)`.
            let i = f as i64;
            (0..4294967295).contains(&i).then_some(i)
        }
        Value::String(s) => canonical_array_index(s),
        // A key is a code-unit sequence: a well-formed one is its own spelling
        // and an unpaired surrogate can never be a canonical array index (the
        // only digits are ASCII), so an ill-formed key answers `None` without
        // inventing a lossy spelling for it (see `utf16_key_storage_name`).
        Value::Utf16String(u) => String::from_utf16(u).ok().and_then(|s| canonical_array_index(&s)),
        // Symbol/Bool/Null/Undefined/Object/Closure/… render to text that is
        // never a canonical index string ("@@symbol:1", "true", "null", …).
        _ => None,
    }
}

/// `true` when `prop_key(v)`'s name IS a canonical array index — the predicate
/// the interpreter's array guards test, without the key-string allocation.
pub fn key_is_canonical_index(v: &Value) -> bool {
    canonical_index_of_key(v).is_some()
}

pub fn prop_key(v: &Value) -> Result<PropKey, String> {
    match v {
        Value::String(s) => Ok(PropKey::Name(well_formed_key_storage_name(s.as_str()))),
        // A key is a UTF-16 code-unit sequence; the storage spelling encodes
        // lone surrogates injectively (see `utf16_key_storage_name`).
        Value::Utf16String(u) => Ok(PropKey::Name(utf16_key_storage_name(u)?)),
        Value::Symbol(id) => Ok(PropKey::Name(format!("@@symbol:{id}"))),
        Value::Int(i) => Ok(PropKey::Index(*i as i64)),
        Value::Float(f) => {
            if f.is_nan() {
                Ok(PropKey::Name("NaN".into()))
            } else if *f == f.trunc() && f.abs() < 9.007199254740992e15 {
                Ok(PropKey::Index(*f as i64))
            } else {
                Ok(PropKey::Name(js_number_to_string(*f)))
            }
        }
        other => Ok(PropKey::Name(render(other))),
    }
}

/// A fresh `Type` for a newly added (dynamically typed) field.
pub fn dynamic_field_type() -> Type {
    Type::JxValue
}

/// The element kind used for ordinary (object) arrays in this skeleton.
pub fn object_elem_kind() -> ElemKind {
    ElemKind::PackedObject
}




// ============================================================================
// VM heap collector
// ============================================================================
//
// `reference::interpreter::Heap` is an append-only arena: `allocate` pushes a
// `HeapObject` and returns its index, and nothing ever removes one. A
// long-running VM program therefore grows RSS without bound — `new Map()` in
// a 2e6-iteration loop retains every dead slot (measured 2.4 GiB peak RSS,
// against roughly 50 MiB for node on the same program), because each
// iteration allocates objects that die immediately.
//
// This is the collector the arena never had. It is a precise tracing
// collector over the arena's index space:
//
//   roots    every value slot the interpreter can still reach — frames
//            (`vm::frame`), the global environment, the uncaught exception,
//            builtin prototypes, suspended generators and the wrapper
//            registry — plus the `hidden` roots the caller supplies.
//   trace    `Value::Object`, a `BuiltinMethod` receiver (recursively), the
//            object's `fields`, and its prototype link (`aux` — `proto_of`).
//   sweep    dead slots hand their `fields` buffer back.
//   compact  when most of the arena is dead, the live objects are copied into
//            a fresh arena — shapes are replayed so shape ids are unchanged —
//            and every reference is remapped, including the index-keyed side
//            tables (`property_attrs`, `deleted_builtin_props`,
//            `suspended_gens`, `wrapper_prims`). Sweeping alone cannot bound
//            RSS: it leaves a dead `HeapObject` (~40 bytes) behind for every
//            allocation ever made.
//
// Soundness: an object is live iff it is reachable from the root set, so the
// root set has to be complete. That is why `collect_vm_heap` takes the
// `hidden` roots as an argument instead of guessing at them — see its doc
// comment.
//
// This lives beside `heap_get`/`heap_get_mut`/`proto_of` rather than in
// `gc/` because it is specific to this arena's representation (index
// addressing, `aux` proto links, the interpreter's index-keyed side tables);
// the tracing GC in `gc/generational.rs` is pointer-based and shares nothing
// with it. `src/lib.rs`'s module list is also frozen, so a new `gc/*.rs` file
// could not be declared without an out-of-scope edit.

use crate::vm::interpreter::Interpreter;

/// Outcome of one collection (`collect_vm_heap`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VmGcStats {
    /// Arena size before the collection.
    pub objects_before: usize,
    /// Arena size after — unchanged unless the arena was compacted.
    pub objects_after: usize,
    /// Objects reachable from the root set.
    pub live: usize,
    /// Objects that were dead.
    pub dead: usize,
    /// Field slots released by sweeping (one `Vec<Value>` per dead object);
    /// multiply by `size_of::<Value>()` for bytes.
    pub fields_freed: usize,
    /// True when the arena was compacted (objects moved, indices remapped).
    pub compacted: bool,
    /// Field-vector slots held by live objects at collection time.
    pub live_field_slots: usize,
    /// Field-vector slots held by dead objects at collection time.
    pub dead_field_slots: usize,
}

/// Append every heap object `v` can reach to `out`.
///
/// `Value::Object` is the only variant holding a reference directly.
/// `BuiltinMethod` wraps a receiver that may itself be an object (bound and
/// chained methods), so it is followed recursively. `Closure`'s `env` field
/// indexes an environment arena the VM does not have (always 0) and so holds
/// no heap reference.
pub fn push_value_roots(v: &Value, out: &mut Vec<ObjectRef>) {
    v.visit_object_refs(&mut |o| out.push(o));
}

/// `Option` flavour of `push_value_roots`.
pub fn push_opt_value_roots(v: Option<&Value>, out: &mut Vec<ObjectRef>) {
    if let Some(v) = v {
        push_value_roots(v, out);
    }
}

/// Rewrite the heap index inside `v` through `remap` (old index → new index).
///
/// Returns false when `v` points at an index the collector did not mark live;
/// the caller must not install such a remap.
pub fn remap_value_mut(v: &mut Value, remap: &[usize]) -> bool {
    v.remap_object_refs(remap)
}

/// `Option` flavour of `remap_value_mut`.
pub fn remap_opt_value_mut(v: Option<&mut Value>, remap: &[usize]) -> bool {
    match v {
        Some(v) => remap_value_mut(v, remap),
        None => true,
    }
}

/// Rewrite one object index through `remap`.
pub fn remap_ref_mut(o: &mut ObjectRef, remap: &[usize]) -> bool {
    match remap.get(o.0) {
        Some(&t) if t != usize::MAX => {
            o.0 = t;
            true
        }
        _ => false,
    }
}

/// Every heap object the interpreter can reach, minus the private state the
/// caller passes in as `hidden`, **and minus the parked-generator family**
/// (see `gather_vm_roots` for that one).
///
/// Parked generator frames are the one root family whose liveness is
/// *conditional*: a frame is live exactly while the Generator object that owns
/// it is reachable from the rest of the root set. A flat root list cannot say
/// that, so this function leaves them out and the moving collector closes the
/// condition itself (`close_suspended_generator_ephemerons`). Any other caller
/// that needs a flat, conservative root list must use `gather_vm_roots`, which
/// adds them unconditionally.
pub(crate) fn gather_vm_roots_without_suspended_generators(
    interp: &Interpreter,
    hidden: &[Value],
) -> Vec<ObjectRef> {
    let mut roots = Vec::new();
    for f in &interp.frames {
        roots.extend(f.gc_roots());
    }
    // Parked operation operands. `instanceof`'s `prototype` step and a `with`
    // lookup's `@@unscopables` step both clone their operands into these
    // interpreter-owned stacks and read them back *after* the guest call that
    // consults the getter or proxy trap returns. A collection inside that call
    // therefore has to see them exactly as it sees a frame register: not
    // rooting them lets a sweep free an object the parked site still needs, and
    // (worse) a compaction leaves the parked copy naming a slot the collector
    // no longer describes.
    for (_, _, l, r) in &interp.pending_iop {
        push_value_roots(l, &mut roots);
        push_value_roots(r, &mut roots);
    }
    for (_, pending) in &interp.pending_with_unscopables {
        push_value_roots(&pending.with_val, &mut roots);
        push_value_roots(&pending.name, &mut roots);
        push_opt_value_roots(pending.outer.as_ref(), &mut roots);
    }
    // Realm helper closures (`sr_helper`) are cached in this map and nowhere
    // else, so the map IS their owner: without a root the second helper call
    // after a collection would hand the caller a freed slot.
    for v in interp.shadowrealm_helpers.values() {
        push_value_roots(v, &mut roots);
    }
    interp.promise_job_roots(&mut roots);
    push_opt_value_roots(interp.global_env.as_ref(), &mut roots);
    push_opt_value_roots(interp.uncaught.as_ref(), &mut roots);
    roots.extend(interp.builtin_protos.values().copied());
    for realm in &interp.realms {
        realm.visit_values(|v|push_value_roots(v,&mut roots));
        roots.extend(realm.intrinsic_prototypes.values().copied());
    }
    roots.extend(interp.object_static_storage);
    roots.extend(interp.native_static_objects.values().copied());
    // WeakRef [[Target]] slots are deliberately absent from roots. Only
    // AddToKeptObjects targets live through the current ECMAScript Job.
    for v in &interp.weak_kept_alive {push_value_roots(v,&mut roots);}
    for cleanup in &interp.finalization_pending{
        push_value_roots(&cleanup.callback,&mut roots);
        push_value_roots(&cleanup.holdings,&mut roots);
    }
    if let Ok(reg) = wrapper_prims().lock() {
        for v in reg.values() {
            push_value_roots(v, &mut roots);
        }
    }
    for v in hidden {
        push_value_roots(v, &mut roots);
    }
    roots
}

/// Every heap object the interpreter can reach, minus the private state the
/// caller passes in as `hidden`.
/// Shared source of truth for semantic roots, used by both moving VM GC
/// and the native-entry owner bridge. A new root family must be added HERE;
/// do not maintain a separate incomplete native safepoint enumerator.
///
/// The parked-generator family is added **unconditionally** here, which is the
/// conservative answer the native pin bridges need: a generator suspended
/// while native code runs must not lose the values its frame holds, and a pin
/// bridge cannot run the moving collector's ephemeron fixpoint. The moving
/// collector itself does not call this function — it calls
/// `gather_vm_roots_without_suspended_generators` and closes the conditional
/// edge, so an abandoned generator is collectable (see the leak note on
/// `close_conditional_root_edges`).
pub(crate) fn gather_vm_roots(interp: &Interpreter, hidden: &[Value]) -> Vec<ObjectRef> {
    let mut roots = gather_vm_roots_without_suspended_generators(interp, hidden);
    for (idx, s) in &interp.suspended_gens {
        roots.extend(s.frame.gc_roots());
        s.trace_pending(&mut roots);
        roots.push(ObjectRef(*idx));
    }
    roots
}

/// How many rounds the joint conditional-edge fixpoint may take before the
/// collection declines to prune. Each round must make at least one previously
/// dead object live, so the number of rounds is bounded by the depth of the
/// longest chain of conditional edges — a generator whose frame holds another
/// generator, or a `yield*` delegation stack, which is one edge per level. A
/// real program is one or two rounds deep; the cap exists so a pathological
/// chain cannot turn one collection into O(n) full markings, and anything
/// deeper falls back to the conservative root set instead of being guessed at.
const MAX_CONDITIONAL_ROOT_ROUNDS: usize = 64;

/// Close the **conditional** (ephemeron) edges of one collection, to a fixed
/// point, and report whether the fixpoint converged.
///
/// Two tables hold an object weakly and its payload strongly, conditioned on
/// the weak key being reachable:
///
/// * `interp.suspended_gens` — key: the Generator object, value: the parked
///   `Frame` plus any suspended completion value. A generator can only ever be
///   resumed through its own object (`next`/`throw`/`return`), so the frame is
///   live **iff** that object is reachable. Rooting the frame (and the object)
///   unconditionally makes every abandoned suspended generator immortal:
///   measured 20 000 dropped generators per round ⇒ live objects +109 000 per
///   round and peak RSS 132.6 → 572.8 MB over 8 rounds, against 80.5 → 94.2 MB
///   for the same generators driven to completion.
/// * `interp.intl_bound_function_objects` / `interp.finalization_records` —
///   the sidecar/held-value edges the collector has always closed here.
///
/// The keys themselves are NEVER added as roots. Rounds repeat until no new
/// object becomes live. On non-convergence (`false`) the caller must fall back
/// to the conservative strong-root set and must not prune: keeping a dead
/// generator alive one extra cycle is a leak, while collecting a live one is a
/// crash or a wrong value.
fn close_conditional_root_edges(
    interp: &Interpreter,
    roots: &mut Vec<ObjectRef>,
    live: &mut Vec<bool>,
) -> bool {
    let has_intl = !interp.intl_bound_function_objects.is_empty()
        || !interp.finalization_records.is_empty();
    if interp.suspended_gens.is_empty() && !has_intl {
        return true;
    }
    // One flag per arena slot: a generator entry is traced at most once, and
    // only in the round in which its key first became live. Skipped entirely
    // for a program that parks no generator.
    let mut traced: Vec<bool> = if interp.suspended_gens.is_empty() {
        Vec::new()
    } else {
        vec![false; interp.heap.object_count()]
    };
    let mut additional: Vec<ObjectRef> = Vec::new();
    for _ in 0..=MAX_CONDITIONAL_ROOT_ROUNDS {
        additional.clear();
        for (idx, s) in &interp.suspended_gens {
            if traced.get(*idx).copied().unwrap_or(true) {
                continue;
            }
            if !live.get(*idx).copied().unwrap_or(false) {
                continue;
            }
            traced[*idx] = true;
            additional.extend(s.frame.gc_roots());
            s.trace_pending(&mut additional);
        }
        if has_intl {
            for ((_, owner), sidecar) in &interp.intl_bound_function_objects {
                if live.get(owner.0).copied().unwrap_or(false)
                    && !live.get(sidecar.0).copied().unwrap_or(false)
                {
                    additional.push(*sidecar);
                }
            }
            for (owner, regs) in &interp.finalization_records {
                if !live.get(owner.0).copied().unwrap_or(false) {
                    continue;
                }
                for reg in regs {
                    reg.holdings.visit_object_refs(&mut |o| {
                        if !live.get(o.0).copied().unwrap_or(false) {
                            additional.push(o);
                        }
                    });
                }
            }
        }
        if additional.is_empty() {
            return true;
        }
        // A round that only re-derives already-live roots changes nothing;
        // skip the re-mark in that case (the common "frame holds values that
        // are also reachable elsewhere" case).
        if !additional.iter().any(|r| !live.get(r.0).copied().unwrap_or(false)) {
            return true;
        }
        // Mark from just the new roots and merge: the live set is monotone, so
        // `live ∪ reachable(additional)` is exactly `reachable(roots ∪
        // additional)` — the same fixed point, without re-walking the whole
        // root list on every round. `roots` itself is kept complete because
        // the compactor fail-closed-validates that every root is live.
        roots.extend(additional.iter().copied());
        let more = interp.heap.mark_reachable(&additional);
        if more.len() != live.len() {
            return false;
        }
        for (slot, reachable) in live.iter_mut().zip(more.iter()) {
            *slot |= *reachable;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Weak collections (WeakMap / WeakSet) are EPHEMERONS, not strong edges
// ---------------------------------------------------------------------------
//
// `Heap::visit_object_edges` traces every field of every live object, so a
// weak collection's `«entries»` array — field 0, an ordinary heap array of
// `[key, value]` pair arrays — was a STRONG edge to its keys. Measured
// consequence (before this pass): 2 000 immediately dropped keys + 23
// collections left 4 111 live objects, byte-identical to a strong `Map`
// (control 111), i.e. a `WeakMap` never released a key, and the caching use
// case it exists for grew without bound.
//
// The rule implemented here is the standard ephemeron one, in three steps per
// collection:
//
//   1. MASK — before the first mark, hide each weak collection's `«entries»`
//      field (`Value::Undefined` in a field slot, restored immediately after
//      the mark). The mark then traverses the graph exactly as if the weak
//      storage were not an edge at all: a key reachable only from a `WeakMap`
//      is dead.
//   2. CLOSE — to a joint fixed point with the generator/Intl closure: an entry
//      whose key is live keeps its value, and a value can be another ephemeron's
//      key (or a Generator object, or an Intl sidecar owner), so the rounds
//      repeat. Values of entries whose key is dead contribute nothing.
//   3. SWEEP — tombstone (never compact: `gc::weak` B5.11) the entries whose key
//      the fixpoint proved dead, then mark the surviving storage so the
//      authoritative live set describes exactly what the collection still
//      holds: the surviving keys, their values, and the pair arrays. A key that
//      died and a value reachable ONLY through it become garbage in this same
//      cycle.
//
// FAIL-CLOSED, in both directions:
//
//   * a key the fixpoint cannot prove live is NOT tombstoned. `gc::weak::
//     weak_key_is_dead` treats a slotless key (symbol / closure / bound builtin)
//     and an id outside the live set as live, so the only entries removed are
//     ones whose object key was traced as unreachable;
//   * a key reachable ANYWHERE else (a frame, a closure, a promise job, a
//     generator frame, another collection's *live* value) is in the live set, so
//     it survives with its value;
//   * if the fixpoint does not settle inside `MAX_CONDITIONAL_ROOT_ROUNDS`, the
//     collection falls back to the exact pre-ephemeron census (every entry
//     strong, nothing tombstoned): it leaks one cycle and never collects a live
//     key.

/// `«entries»` handle of `o` when `o` is a `WeakMap`/`WeakSet`, else `None`.
///
/// The registry (`gc::weak` B5.12) only ever collects weak collections, so this
/// is a shape/brand re-check rather than a discovery step: it is what keeps a
/// stale id (or a collection whose `«…»` fields a future change renames) from
/// being swept by position.
fn weak_entries_handle(heap: &Heap, o: ObjectRef) -> Option<ObjectRef> {
    // `try_get`, not `heap_get`: a registered id is walked, not followed from a
    // reference this code already holds, so a released slot must be skipped
    // rather than panic the collector.
    let h = heap.try_get(o)?;
    let shape = heap.get_shape(h.shape_id)?;
    if shape.field_names.first().map(String::as_str) != Some("«entries»") {
        return None;
    }
    let k = shape.field_names.iter().position(|n| n == "«collectionKind»")?;
    match h.fields.get(k) {
        Some(Value::String(s)) if matches!(s.as_str(), "WeakMap" | "WeakSet") => {}
        _ => return None,
    }
    match h.fields.first() {
        Some(Value::Object(e)) => Some(*e),
        _ => None,
    }
}

/// Step 1's first half: hide every weak collection's `«entries»` field and
/// return the saved `(collection, entries)` pairs.
///
/// Nothing observes the heap between this call and
/// [`unmask_weak_storage`] — the mark in between only reads it — so the field
/// is restored unconditionally by the caller's next statement.
fn mask_weak_storage(interp: &mut Interpreter, cands: &[ObjectRef]) -> Vec<(ObjectRef, ObjectRef)> {
    let mut masked: Vec<(ObjectRef, ObjectRef)> = Vec::with_capacity(cands.len());
    for &o in cands {
        let Some(e) = weak_entries_handle(&interp.heap, o) else { continue };
        if interp.heap.try_get(o).is_none() {
            continue;
        }
        if let Ok(h) = heap_get_mut(&mut interp.heap, o) {
            if let Some(slot) = h.fields.first_mut() {
                *slot = Value::Undefined;
                masked.push((o, e));
            }
        }
    }
    masked
}

/// Restore the `«entries»` fields hidden by [`mask_weak_storage`].
fn unmask_weak_storage(interp: &mut Interpreter, masked: &[(ObjectRef, ObjectRef)]) {
    for &(o, e) in masked {
        if interp.heap.try_get(o).is_none() {
            continue;
        }
        if let Ok(h) = heap_get_mut(&mut interp.heap, o) {
            if let Some(slot) = h.fields.first_mut() {
                *slot = Value::Object(e);
            }
        }
    }
}

/// The key column of one weak collection's `«entries»` array.
///
/// `Some(slot)` for an object key; `None` for a key with no heap slot (symbol,
/// closure, bound builtin — immortal identity in this engine), for a position
/// that is already tombstoned or is not a pair, and for a pair the heap can no
/// longer resolve. Every `None` is "never dead" to the sweep, i.e. fail-closed.
fn weak_entry_keys(heap: &Heap, entries: ObjectRef) -> Vec<Option<usize>> {
    let Some(eh) = heap.try_get(entries) else { return Vec::new() };
    let mut keys = Vec::with_capacity(eh.fields.len());
    for item in &eh.fields {
        let slot = match item {
            Value::Object(pair) => match heap.try_get(*pair).and_then(|p| p.fields.first()) {
                Some(Value::Object(k)) => Some(k.0),
                _ => None,
            },
            _ => None,
        };
        keys.push(slot);
    }
    keys
}

/// Steps 2: close the ephemeron edges of the weak collections whose `«entries»`
/// field is hidden, to a joint fixed point with the generator/Intl closure.
///
/// An entry contributes its value to the live set exactly when its key is live.
/// A value can itself be a key of another entry, a `Generator` object (which
/// makes a parked frame live) or an Intl sidecar owner, so each round re-runs
/// `close_conditional_root_edges` after it marks: the two families share one
/// fixed point.
///
/// Every round re-reads every live collection's entries rather than tracing
/// each collection once: a key that only becomes live in round N (it was another
/// map's value) still has to contribute ITS value in round N+1, and a one-shot
/// trace would collect that value while `get()` could still reach it. The rounds
/// stop as soon as no new object becomes live, and a round that makes
/// progress makes at least one object live, so the work is bounded by
/// `MAX_CONDITIONAL_ROOT_ROUNDS` rounds over the live entries. `false` = the
/// fixpoint did not settle.
fn close_weak_ephemeron_edges(
    interp: &Interpreter,
    roots: &mut Vec<ObjectRef>,
    live: &mut Vec<bool>,
    masked: &[(ObjectRef, ObjectRef)],
) -> bool {
    let mut additional: Vec<ObjectRef> = Vec::new();
    for _ in 0..=MAX_CONDITIONAL_ROOT_ROUNDS {
        additional.clear();
        for &(o, e) in masked {
            if !live.get(o.0).copied().unwrap_or(false) {
                continue;
            }
            let Some(eh) = interp.heap.try_get(e) else { continue };
            for item in &eh.fields {
                let Value::Object(pair) = item else { continue };
                let key = interp
                    .heap
                    .try_get(*pair)
                    .and_then(|p| p.fields.first().cloned());
                let key_live = match key {
                    // A key with no heap slot (symbol / closure / bound builtin)
                    // is immortal here: its value is always kept.
                    Some(Value::Object(k)) => live.get(k.0).copied().unwrap_or(false),
                    Some(_) | None => true,
                };
                if key_live {
                    additional.push(*pair);
                }
            }
        }
        if additional.is_empty() {
            return true;
        }
        if !additional.iter().any(|r| !live.get(r.0).copied().unwrap_or(false)) {
            // Every value is already live: nothing left to close.
            return true;
        }
        // The live set is monotone, so marking from just the new anchors and
        // merging is the same fixed point as re-marking from every root.
        let more = interp.heap.mark_reachable(&additional);
        if more.len() != live.len() {
            return false;
        }
        for (slot, reachable) in live.iter_mut().zip(more.iter()) {
            *slot |= *reachable;
        }
        if !close_conditional_root_edges(interp, roots, live) {
            return false;
        }
    }
    false
}

/// Step 3: tombstone the entries whose key the fixpoint proved dead, then make
/// the surviving storage live in the authoritative live set.
///
/// Tombstoning is `Value::TdzSentinel` at the entry's own position — the same
/// slot value `delete` writes — so no position ever moves and the array length
/// never changes (`gc::weak` B5.11). `«size»` is reduced by exactly the number
/// of entries removed. Both the tombstoned pair and any value reachable only
/// through the dead key are then unreachable, which is the point of the pass.
///
/// Because the length does NOT change, the Map/Set key index
/// (`vm::ops_classes::MapKeyIndex`) cannot notice a sweep from the array it
/// indexes: [`crate::vm::ops_classes::note_weak_storage_changed`] bumps the
/// weak-storage generation whenever this pass removed anything, which is what
/// makes every index built before this cycle stale (and therefore rebuilt from
/// the live array before it can answer a `get`/`has`/`delete`).
///
/// The final mark starts from the surviving collections' `«entries»` arrays:
/// everything the roots reach without weak storage is already in `live`, so
/// `live ∪ reachable(surviving storage)` is exactly the full mark of the heap
/// with the dead entries gone. If the heap's arena changed shape under us (it
/// cannot: nothing here allocates), fall back to the full conservative mark.
fn sweep_weak_storage(
    interp: &mut Interpreter,
    roots: &[ObjectRef],
    live: &mut Vec<bool>,
    masked: &[(ObjectRef, ObjectRef)],
) -> usize {
    let mut removed = 0usize;
    let mut anchors: Vec<ObjectRef> = Vec::new();
    for &(o, e) in masked {
        if !live.get(o.0).copied().unwrap_or(false) {
            // An unreachable collection's storage dies with it; nothing to edit.
            continue;
        }
        if interp.heap.try_get(e).is_none() {
            continue;
        }
        anchors.push(e);
        let keys = weak_entry_keys(&interp.heap, e);
        if keys.is_empty() {
            continue;
        }
        let mut dead = 0usize;
        crate::gc::weak::sweep_weak_keys(&keys, live.as_slice(), &mut |pos| {
            if let Ok(h) = heap_get_mut(&mut interp.heap, e) {
                if let Some(slot) = h.fields.get_mut(pos) {
                    *slot = Value::TdzSentinel;
                    dead += 1;
                }
            }
        });
        if dead == 0 {
            continue;
        }
        let size = interp
            .heap
            .try_get(o)
            .and_then(|h| h.fields.get(1).cloned())
            .and_then(|v| as_f64(&v).ok())
            .unwrap_or(0.0) as i64;
        if interp.heap.try_get(o).is_some() {
            if let Ok(h) = heap_get_mut(&mut interp.heap, o) {
                if let Some(slot) = h.fields.get_mut(1) {
                    *slot = int_or_float((size - dead as i64).max(0));
                }
            }
        }
        removed += dead;
    }
    if removed > 0 {
        // The entry array of at least one live weak collection lost positions
        // this cycle without changing length. Invalidate every weak key index
        // built before now: a position table that still names a tombstoned
        // entry must never answer for a `get`.
        crate::vm::ops_classes::note_weak_storage_changed();
    }
    if !anchors.is_empty() {
        let more = interp.heap.mark_reachable(&anchors);
        if more.len() == live.len() {
            for (slot, reachable) in live.iter_mut().zip(more.iter()) {
                *slot |= *reachable;
            }
        } else {
            *live = interp.heap.mark_reachable(roots);
        }
    }
    // No dedicated diagnostics line: what this pass released is already in the
    // next `JX-GC:` census (`live`/`dead`/`reclaimed`, env-gated JX_GC_STATS=1),
    // and adding a print would add a `constraint_hygiene` violation for a
    // number that line already carries.
    removed
}

/// Install a compacted arena and remap every reference the interpreter — and
/// the process-global wrapper registry — holds into it.
///
/// Only called with a `remap` that `Heap::compact_live` verified, so every index
/// it rewrites is known to name a live object.
fn install_compacted(interp: &mut Interpreter, fresh: Heap, remap: &[usize]) {

    let __t = crate::runtime::value::gc_phase_enabled().then(std::time::Instant::now);
    let mut __marks: Vec<(&str, u128)> = Vec::new();
    if __t.is_some() {
        eprintln!("JX-GC-PHASE: install_before attrs={} deleted={} wrappers={} frames={} remap={}",
            interp.property_attrs.len(), interp.deleted_builtin_props.len(),
            wrapper_prims().lock().map(|r| r.len()).unwrap_or(0),
            interp.frames.len(), remap.len());
    }
    macro_rules! __mark { ($name:literal) => { if let Some(t) = __t {
        __marks.push(($name, t.elapsed().as_micros())); } } }
    interp.heap = fresh;
    __mark!("heap_assign");
    // The weak-collection registry (gc::weak B5.12) is keyed by object index,
    // exactly like the side tables below: a remembered collection that was
    // moved must be re-keyed or the next collection would sweep the wrong
    // object, and one that did not survive must be forgotten.
    crate::gc::weak::remap_weak_collections(interp.heap.owner_id(), remap);
    interp.buffers.remap_live(remap);
    __mark!("buffers");
    // RegExp program cache is advisory metadata, not a GC root. Retain only
    // owners that survived tracing and relocate their keys with the heap.
    let old_regexp=std::mem::take(&mut interp.regexp_slots);
    for (old,compiled) in old_regexp{
        if let Some(new)=remap.get(old).copied().filter(|n|*n!=usize::MAX){
            interp.regexp_slots.insert(new,compiled);
        }
    }
    // Native Temporal values contain no guest references, so their sidecar
    // maps must move with their live canonical heap owner and never root one.
    let old_temporal=std::mem::take(&mut interp.temporal_epoch_slots);
    for (old,native) in old_temporal{
        if let Some(new)=remap.get(old).copied().filter(|n|*n!=usize::MAX){
            interp.temporal_epoch_slots.insert(new,native);
        }
    }

    for f in &mut interp.frames {
        f.remap_refs(remap);
    }
    // Parked operation operands (see `gather_vm_roots_without_suspended_
    // generators`): each entry holds clones of the operands the resumed
    // instruction reads, so a compaction must relocate them here or the parked
    // site continues with an index that describes a different object.
    let old_iop = std::mem::take(&mut interp.pending_iop);
    for (depth, dst, mut l, mut r) in old_iop {
        if remap_value_mut(&mut l, remap) && remap_value_mut(&mut r, remap) {
            interp.pending_iop.push((depth, dst, l, r));
        }
    }
    let old_scopables = std::mem::take(&mut interp.pending_with_unscopables);
    for (depth, mut pending) in old_scopables {
        if remap_value_mut(&mut pending.with_val, remap)
            && remap_value_mut(&mut pending.name, remap)
            && remap_opt_value_mut(pending.outer.as_mut(), remap)
        {
            interp.pending_with_unscopables.push((depth, pending));
        }
    }
    let old_helpers = std::mem::take(&mut interp.shadowrealm_helpers);
    for (key, mut helper) in old_helpers {
        if remap_value_mut(&mut helper, remap) {
            interp.shadowrealm_helpers.insert(key, helper);
        }
    }
    __mark!("frames");

    // Suspended generators: the parked frame's values and the key (the
    // Generator object's index) both move. An entry whose object died is
    // dropped — nothing can resume it.
    let gens = std::mem::take(&mut interp.suspended_gens);
    for (idx, mut s) in gens {
        let target = match remap.get(idx).copied() {
            Some(t) if t != usize::MAX => t,
            _ => continue,
        };
        s.frame.remap_refs(remap);
        assert!(s.remap_pending(remap), "live suspended completion must relocate");
        interp.suspended_gens.insert(target, s);
    }

    interp.remap_promise_jobs(remap);
    remap_opt_value_mut(interp.global_env.as_mut(), remap);
    remap_opt_value_mut(interp.uncaught.as_mut(), remap);
    if let Some(r)=interp.object_static_storage.as_mut(){remap_ref_mut(r,remap);}
    for r in interp.builtin_protos.values_mut() {
        remap_ref_mut(r, remap);
    }
    for realm in &mut interp.realms {
        realm.visit_values_mut(|v|assert!(remap_value_mut(v,remap),
            "live realm intrinsic or global must remap"));
        for r in realm.intrinsic_prototypes.values_mut(){
            assert!(remap_ref_mut(r,remap),"live realm prototype must remap");
        }
    }
    for r in interp.native_static_objects.values_mut(){remap_ref_mut(r,remap);}
    __mark!("misc_roots");
    // The Intl ephemeron table was already pruned to live keys/values before
    // compaction. Re-key the surviving weak entries by actual relocated
    // physical addresses; neither owner nor sidecar is rooted by this table.
    // The live weak targets were already pruned BEFORE compaction. Relocate
    // both the owning WeakRef and each still-live target. Never resurrect a
    // dead target, invent an ordinary strong GC edge, or conflate identities.
    let old_weak=std::mem::take(&mut interp.weak_ref_targets);
    for (mut owner,mut target) in old_weak{
        if !remap_ref_mut(&mut owner,remap){continue;}
        if !remap_value_mut(&mut target,remap){target=Value::Undefined;}
        interp.weak_ref_targets.insert(owner,target);
    }
    for value in &mut interp.weak_kept_alive {
        assert!(remap_value_mut(value,remap),
            "AddToKeptObjects root must survive compaction");
    }
    // The FinalizationRegistry weak records were pruned before compaction.
    // The owning registry and strong held value relocate, but weak targets
    // and unregister tokens never become roots. Dead tokens were cleared.
    let old_finalizers=std::mem::take(&mut interp.finalization_records);
    for (mut owner,mut registrations) in old_finalizers{
        if !remap_ref_mut(&mut owner,remap){continue;}
        for r in &mut registrations {
            assert!(remap_value_mut(&mut r.holdings,remap),
                "reachable registry must keep its held value live");
            assert!(remap_value_mut(&mut r.target,remap),
                "live registration must have a marked target");
            if let Some(token)=r.token.as_mut(){
                if !remap_value_mut(token,remap){r.token=None;}
            }
        }
        interp.finalization_records.insert(owner,registrations);
    }
    for job in &mut interp.finalization_pending {
        assert!(remap_value_mut(&mut job.callback,remap),
            "finalization cleanup callback must be live");
        assert!(remap_value_mut(&mut job.holdings,remap),
            "finalization cleanup holdings must be live");
    }
    // The Intl ephemeron table was already pruned to live keys/values before
    // compaction. Re-key the surviving weak entries by actual relocated
    // physical addresses; neither owner nor sidecar is rooted by this table.
    let old_bound=std::mem::take(&mut interp.intl_bound_function_objects);
    for ((method,owner),sidecar) in old_bound {
        let (Some(&owner_new),Some(&sidecar_new))=
            (remap.get(owner.0),remap.get(sidecar.0)) else {continue;};
        if owner_new!=usize::MAX && sidecar_new!=usize::MAX {
            interp.intl_bound_function_objects.insert(
                (method,ObjectRef(owner_new)),ObjectRef(sidecar_new));
        }
    }

    // Per-object metadata keyed by heap index moves with its object; an entry
    // whose object died describes nothing and is dropped. `AttrTable::rekey`
    // does the same rewrite for `property_attrs` **and** carries its negative
    // memo across the same remap under a single epoch step, so the memo
    // survives the collection instead of being flushed by it. It reserves the
    // destination once internally, so this table (which can hold several
    // entries per live object) does not grow and rehash on the way in.
    interp.property_attrs.rekey(remap);
    let deleted = std::mem::take(&mut interp.deleted_builtin_props);
    if !deleted.is_empty() {
        interp.deleted_builtin_props.reserve(deleted.len());
        for (idx, key) in deleted {
            if let Some(t) = remap.get(idx).copied() {
                if t != usize::MAX {
                    interp.deleted_builtin_props.insert((t, key));
                }
            }
        }
    }
    __mark!("attrs_deleted");

    // The wrapper registry is process-global and keyed by object index, so it
    // can hold entries from more than one heap (a second interpreter in the
    // process, or a test running beside this one). An index past the end of
    // this heap's old arena cannot be one of ours, so it is carried over
    // untouched rather than remapped through a table that does not cover it.
    // Inside the range the entry is ours: it is remapped, or dropped when it
    // names a dead object — the heap `«prim»` slot remains the source of
    // truth for heap-aware readers (see `wrapper_prim`).
    if let Ok(mut reg) = wrapper_prims().lock() {
        // An empty registry (the common case for a workload that never boxes
        // a primitive) must not pay for a lock-protected take/rebuild.
        if !reg.is_empty() {
            let old = std::mem::take(&mut *reg);
            reg.reserve(old.len());
            for (idx, mut v) in old {
                if idx >= remap.len() {
                    reg.insert(idx, v);
                    continue;
                }
                let target = match remap.get(idx).copied() {
                    Some(t) if t != usize::MAX => t,
                    _ => continue,
                };
                if remap_value_mut(&mut v, remap) {
                    reg.insert(target, v);
                }
            }
        }
    }
    __mark!("wrapper_prims");
    if let Some(t) = __t {
        eprintln!("JX-GC-PHASE: install total={} us after(attrs,del,wrappers)={:?} {:?}",
            t.elapsed().as_micros(),
            (interp.property_attrs.len(), interp.deleted_builtin_props.len(),
             wrapper_prims().lock().map(|r| r.len()).unwrap_or(0)),
            __marks);
    }
}

/// Compact once at least this fraction of the arena is dead.
const GC_COMPACT_DEAD_NUM: usize = 1;
const GC_COMPACT_DEAD_DEN: usize = 2;
/// Never compact a heap smaller than this: the copy costs more than the sweep.
///
/// This is the "small heap" half of the compaction decision; `GC_COMPACT_DEAD_*`
/// is the fragmentation half. Both are needed, because a compaction and a plain
/// sweep do the same reclamation of the *payload* — both hand the dead objects'
/// field buffers to the recycle pool and both release their native handles, so
/// neither saves that work. What compaction adds is moving the live objects,
/// relocating every index-keyed side table and rebuilding the interpreter's
/// maps (`install_compacted`), and what it buys is the arena slots themselves.
/// A small arena cannot repay that, and a mostly-live arena has nothing to
/// reclaim, so those cycles sweep and leave the dead slots for a later cycle
/// (see `prune_dead_side_tables` for the side-table obligations of that path).
///
/// The floor is deliberately left where the pinned compaction contracts put it:
/// `semantic_compaction_keeps_vm_ordinary_family_physically_native` requires a
/// 330-object heap to compact, so a higher floor would be a contract change,
/// not a tuning change.
const GC_COMPACT_MIN_OBJECTS: usize = 256;

/// Collect the VM heap.
///
/// `hidden` must list every heap object reachable from interpreter state this
/// module cannot see. `Interpreter`'s private fields can hold object
/// references — `done` (the entry frame's result), the values in
/// `pending_stack` (an abrupt completion suspended while a finally block
/// runs), `gen_escape` (an exception leaving a resumed generator body) and
/// `gen_run` (the running Generator object) — and a collector that cannot see
/// them will free a live object. Callers inside `vm::interpreter` pass them
/// (see `gc_hidden_roots` there); a caller passing an empty slice is
/// asserting that none of them can be set, which holds only at quiescence —
/// no frame on the stack, no suspended completion, no generator resuming.
pub fn collect_vm_heap(interp: &mut Interpreter, hidden: &[Value]) -> VmGcStats {
    let started = std::time::Instant::now();
    let stats = collect_vm_heap_inner(interp, hidden);
    interp.heap.note_collection(
        stats.live,
        stats.dead,
        stats.fields_freed,
        stats.compacted,
        interp.heap.collection_threshold(),
    );
    if crate::runtime::value::gc_stats_enabled() {
        log_collection(interp, &stats, started.elapsed());
    }
    stats
}

/// One env-gated diagnostics line per collection (`JX_GC_STATS=1`, direct
/// runs only). It answers, per cycle: how much was live, how much was dead,
/// what the sweep reclaimed, what backing the heap still holds, where the
/// physical spaces stand, and what the collection cost in wall time.
fn log_collection(interp: &Interpreter, stats: &VmGcStats, pause: std::time::Duration) {
    use crate::runtime::value::{kib, process_rss_kib, SLOT_BYTES, VALUE_BYTES};
    let capacity = interp.heap.retained_capacity();
    let native = interp.heap.native_footprint();
    let live_bytes = (stats.live as u64 * SLOT_BYTES)
        + (stats.live_field_slots as u64 * VALUE_BYTES);
    let dead_bytes = (stats.dead as u64 * SLOT_BYTES)
        + (stats.dead_field_slots as u64 * VALUE_BYTES);
    let reclaimed = (stats.fields_freed as u64 * VALUE_BYTES)
        + if stats.compacted {
            (stats.objects_before - stats.objects_after) as u64 * SLOT_BYTES
        } else {
            0
        };
    let counters = interp.heap.gc_counters();
    eprintln!(
        "JX-GC: #{} live={} ({} KiB) dead={} ({} KiB) reclaimed={} KiB \
arena {}->{} compacted={} fields_freed={} \
retained_slots={} retained_fields={} ({} KiB) handles={} \
nursery_used={} KiB old_used={} KiB old_live={} KiB old_free={} KiB \
rss={} KiB pause={} us",
        counters.collections,
        stats.live,
        kib(live_bytes),
        stats.dead,
        kib(dead_bytes),
        kib(reclaimed),
        stats.objects_before,
        stats.objects_after,
        stats.compacted as usize,
        stats.fields_freed,
        capacity.object_slots,
        capacity.field_slots,
        kib(capacity.field_slots as u64 * VALUE_BYTES),
        interp.heap.handle_count(),
        kib(native.peak_nursery_used as u64),
        kib(native.peak_old_gen_used as u64),
        kib(native.peak_old_gen_live as u64),
        kib(interp.heap.old_gen_free_bytes() as u64),
        process_rss_kib(),
        pause.as_nanos() as u64 / 1000,
    );
}

fn collect_vm_heap_inner(interp: &mut Interpreter, hidden: &[Value]) -> VmGcStats {
    let objects_before = interp.heap.object_count();
    // Weak collections this heap constructed (registry B5.12). The collector
    // owns the list for this cycle; the survivors go back below and compaction
    // remaps them. Empty for a program that never built a `WeakMap`/`WeakSet`,
    // which is the whole cost of the pass for such a program.
    let heap_id = interp.heap.owner_id();
    let weak_cands: Vec<ObjectRef> = crate::gc::weak::take_weak_collections(heap_id)
        .into_iter()
        .map(ObjectRef)
        .collect();
    // The flat census leaves the parked-generator family out: a frame is live
    // only while its Generator object is, so it is closed below as a
    // conditional (ephemeron) edge instead of a root.
    // Weak collections are ephemerons too, and they are closed by the same
    // fixpoint: their `«entries»` field is hidden across this first mark
    // (`mask_weak_storage`) so a key reachable only from a weak map is dead
    // here, then restored — the mark is the only thing that ever saw the
    // masked field.
    let masked = mask_weak_storage(interp, &weak_cands);
    let mut roots = gather_vm_roots_without_suspended_generators(interp, hidden);
    let mut live = interp.heap.mark_reachable(&roots);
    unmask_weak_storage(interp, &masked);
    // Conditional marking (ephemeron semantics), to a joint fixed point:
    //
    //   * a bound function's descriptor sidecar stays alive only if the
    //     function's captured Intl formatter is reachable from real roots;
    //   * a parked generator frame stays alive only if its Generator object
    //     is reachable;
    //   * a weak collection entry's value stays alive only if its key is
    //     reachable (and the collection itself is).
    //     The tables' keys are NEVER added to the root list — that is exactly
    //     what made abandoned suspended generators, and dropped WeakMap keys,
    //     immortal.
    //
    // Sidecar properties, frames and entry values can reach another
    // conditional key, so the rounds repeat until no new object becomes live.
    let mut converged = close_conditional_root_edges(interp, &mut roots, &mut live);
    if converged && !masked.is_empty() {
        converged = close_weak_ephemeron_edges(interp, &mut roots, &mut live, &masked);
    }
    if !converged {
        // Fail-closed: the conditional closure did not settle inside the
        // round cap. Revert to the flat, conservative census (every parked
        // frame, every Generator object and every weak entry strongly rooted,
        // exactly the pre-ephemeron behaviour) and prune nothing. A dead
        // generator kept one more cycle is a leak; a collected live one is a
        // wrong value.
        for (idx, s) in &interp.suspended_gens {
            roots.extend(s.frame.gc_roots());
            s.trace_pending(&mut roots);
            roots.push(ObjectRef(*idx));
        }
        live = interp.heap.mark_reachable(&roots);
        // Nothing was tombstoned, so the storage is strong again and the next
        // cycle retries the closure. Only collections this (conservative)
        // census proves live are remembered: anything outside it is
        // unreachable now and forever, and its slot is about to be released —
        // an id that must never be walked again.
        let keep: Vec<usize> = weak_cands
            .iter()
            .map(|o| o.0)
            .filter(|id| live.get(*id).copied().unwrap_or(false))
            .collect();
        crate::gc::weak::restore_weak_collections(heap_id, &keep);
    } else {
        if !masked.is_empty() {
            // The count of tombstoned entries is already reflected in this
            // cycle's `live`/`dead` census, which is what the gates read.
            let _ = sweep_weak_storage(interp, &roots, &mut live, &masked);
        }
        // Remember exactly the collections that survived: an unreachable one
        // can never be reached again, so its storage is dead with it. A
        // collection that is live but could not be masked this cycle stays
        // registered too, so a transient shape oddity costs one retry rather
        // than losing the map forever.
        let survivors: Vec<usize> = weak_cands
            .iter()
            .map(|o| o.0)
            .filter(|id| live.get(*id).copied().unwrap_or(false))
            .collect();
        crate::gc::weak::restore_weak_collections(heap_id, &survivors);
    }
    if !interp.intl_bound_function_objects.is_empty() {
        interp.intl_bound_function_objects.retain(|(_,owner),sidecar| {
            live.get(owner.0).copied().unwrap_or(false)
                && live.get(sidecar.0).copied().unwrap_or(false)
        });
    }
    if converged && !interp.suspended_gens.is_empty() {
        // A Generator object that survived the closure is reachable, so its
        // parked frame is live and stays. An entry whose object is dead can
        // never be resumed — every resume path needs the object (`next`,
        // `throw`, `return`, `yield*` delegation, an async request queue that
        // lives in the object's own fields) — so the frame, its registers and
        // any suspended completion value die with it. This must run on EVERY
        // collection: the compacting path re-keys survivors, and the
        // sweep-only path used to leave dead entries (and their frames) in
        // place forever.
        interp.suspended_gens.retain(|idx,_| live.get(*idx).copied().unwrap_or(false));
    }
    // A registry itself may be collected, so its weak registration records
    // are not roots. If a live registry's target died, enqueue exactly one
    // cleanup callback with the strong holdings. The host job checkpoint
    // will run callbacks *outside* the GC and never in a nested frame.
    if !interp.finalization_records.is_empty() {
        let old_records=std::mem::take(&mut interp.finalization_records);
        for (owner,records) in old_records {
            if !live.get(owner.0).copied().unwrap_or(false){continue;}
            let callback=heap_get(&interp.heap,owner).ok()
                .and_then(|h|h.fields.first().cloned());
            let mut retained=Vec::new();
            for mut rec in records{
                let mut survived=true;
                rec.target.visit_object_refs(&mut |o|{
                    if !live.get(o.0).copied().unwrap_or(false){survived=false;}
                });
                if !survived{
                    if let Some(callback)=callback.clone(){
                        interp.finalization_pending.push_back(
                            crate::vm::ops_finalization::FinalizationCleanup{
                                callback,holdings:rec.holdings
                            });
                    }
                    continue;
                }
                if let Some(token)=rec.token.as_mut(){
                    let mut token_live=true;
                    token.visit_object_refs(&mut |o|{
                        if !live.get(o.0).copied().unwrap_or(false) {
                            token_live=false;
                        }
                    });
                    if !token_live{rec.token=None;}
                }
                retained.push(rec);
            }
            if !retained.is_empty(){interp.finalization_records.insert(owner,retained);}
        }
    }
    // WeakRef is not an ephemeron: reachability of the WeakRef itself does
    // not make [[Target]] live. If a target died, replace it with undefined,
    // keeping the live receiver's brand so deref() returns undefined rather
    // than an erroneous TypeError. Unreachable receivers are dropped.
    interp.weak_ref_targets.retain(|owner,target|{
        if !live.get(owner.0).copied().unwrap_or(false){return false;}
        let mut survived=true;
        target.visit_object_refs(&mut |o|{
            if !live.get(o.0).copied().unwrap_or(false){survived=false;}
        });
        if !survived{*target=Value::Undefined;}
        true
    });
    let live_count = live.iter().filter(|b| **b).count();
    let dead = objects_before.saturating_sub(live_count);
    let (live_field_slots, dead_field_slots) =
        interp.heap.field_slots_by_liveness(&live);

    let mut stats = VmGcStats {
        objects_before,
        objects_after: objects_before,
        live: live_count,
        dead,
        fields_freed: 0,
        compacted: false,
        live_field_slots,
        dead_field_slots,
    };

    let worth_compacting = objects_before >= GC_COMPACT_MIN_OBJECTS
        && dead * GC_COMPACT_DEAD_DEN >= objects_before * GC_COMPACT_DEAD_NUM;
    if worth_compacting {
        if let Some((fresh, remap)) = interp.heap.compact_live(&live, &roots) {
            install_compacted(interp, fresh, &remap);
            stats.compacted = true;
            stats.objects_after = interp.heap.object_count();
            return stats;
        }
    }

    stats.fields_freed = interp.heap.sweep_dead_fields(&live);
    // A sweep leaves the dead slots in the arena, so the index-keyed side
    // tables keep entries for them. They are harmless (arena indices are
    // never reused, so a stale entry can never be read for a live object),
    // but they retain their key `String`s and any backing store, so drop
    // them here rather than waiting for the next compaction.
    prune_dead_side_tables(interp, &live);
    if crate::runtime::value::gc_phase_enabled() {
        eprintln!("JX-GC-PHASE: sweep_only arena={} attrs={} deleted={} wrappers={}",
            stats.objects_before,
            interp.property_attrs.len(),
            interp.deleted_builtin_props.len(),
            wrapper_prims().lock().map(|r| r.len()).unwrap_or(0));
    }
    stats
}

/// Drop index-keyed side-table entries whose object is dead.
///
/// Only the sweep-only path needs this: the compacting path relocates every
/// one of these tables through `install_compacted`. Arena indices are never
/// reused, so a stale entry is not a correctness hazard — but it keeps its
/// key `String` (or a dead ArrayBuffer's bytes) alive until the next
/// compaction, and a sweep-only cycle is by definition one that chose to
/// leave dead slots behind.
fn prune_dead_side_tables(interp: &mut Interpreter, live: &[bool]) {
    #[inline]
    fn alive(live: &[bool], idx: usize) -> bool {
        live.get(idx).copied().unwrap_or(false)
    }
    // `retain_live`, not `retain`: only removals happen here, and a negative
    // memo claim can only be falsified by an insertion, so this collection
    // does not have to invalidate the memo. `retain` would go through
    // `DerefMut` and flush it on every sweep-only cycle.
    interp.property_attrs.retain_live(|idx| alive(live, idx));
    interp.deleted_builtin_props.retain(|(idx, _)| alive(live, *idx));
    interp.regexp_slots.retain(|idx, _| alive(live, *idx));
    interp.temporal_epoch_slots.retain(|idx, _| alive(live, *idx));
    // The wrapper registry is process-global, so an index past this arena's
    // end may belong to another heap in the process and is not ours to judge.
    if let Ok(mut reg) = wrapper_prims().lock() {
        if !reg.is_empty() {
            let n = live.len();
            reg.retain(|idx, _| *idx >= n || alive(live, *idx));
        }
    }
    // Backing stores are the one side table whose payload can be large; a
    // dead ArrayBuffer's bytes would otherwise stay resident until the next
    // compaction. An identity remap keeps live ids and drops dead ones.
    let mask: Vec<usize> = (0..live.len())
        .map(|i| if alive(live, i) { i } else { usize::MAX })
        .collect();
    interp.buffers.remap_live(&mask);
}

/// Collect when the arena has outgrown its budget, else do nothing.
///
/// This is the integration point for the dispatch loop: the loop calls it with
/// the hidden roots (`Interpreter::gc_hidden_roots`) and the collector
/// decides. After a collection the budget doubles, so collection cost stays
/// amortised O(1) per allocation and proportional to the live set rather than
/// to the allocation count.
///
/// Returns `None` when no collection ran.
pub fn gc_maybe_collect(interp: &mut Interpreter, hidden: &[Value]) -> Option<VmGcStats> {
    if !interp.heap.collection_due() {
        return None;
    }
    let stats = collect_vm_heap(interp, hidden);
    interp.heap.reset_collection_budget();
    Some(stats)
}

impl Interpreter {
    /// Collect the VM heap — `collect_vm_heap` as a method, taking the hidden
    /// roots the caller must supply.
    pub fn collect_garbage(&mut self, hidden: &[Value]) -> VmGcStats {
        collect_vm_heap(self, hidden)
    }
}

// ---------------------------------------------------------------------------
// Host `print` argument rendering (node `console.log` shape)
//
// `render` above is ToString and must stay ToString: `String(obj)` is
// `[object Object]`, `JSON.stringify` and `+` follow ToPrimitive, and every
// array/join/`String.fromCharCode` caller depends on that. node's
// `console.log` is a *different* operation: it inspects the value
// (`{ a: null }`, `[ 1, null, 2 ]`, `[Function: f]`, `-0`, `10n`,
// `Symbol(q)`), and the native tier already prints that shape through
// `runtime.c`'s `jx_print_*` helpers. Rendering a struct through `render`
// printed `[object Object]` — the whole value was lost — so the VM's host
// print goes through this renderer instead.
//
// Two properties are load-bearing:
//   * it never calls a guest `toString`/`valueOf` (node's printer inspects,
//     it does not coerce), so it is side-effect free and cannot reorder a
//     user callback;
//   * a value it does not model falls back to the engine's own text
//     (`render_val`: errors keep "Name: message", BigInt its digits) rather
//     than inventing something.
// ---------------------------------------------------------------------------

/// node `util.inspect`'s default depth: a container nested deeper than this
/// prints as `[Object]` / `[Array]`.
const INSPECT_MAX_DEPTH: usize = 2;
/// node's default `maxArrayLength` / `maxSetSize`.
const INSPECT_MAX_ITEMS: usize = 100;

/// One host-`print` argument, rendered the way node's `console.log` renders
/// it (a top-level string prints bare, a nested one is quoted).
pub fn print_arg_text(vm: &mut Interpreter, v: &Value) -> String {
    let mut out = String::new();
    push_print(vm, &mut out, v, 0, false);
    out
}

/// `print_arg_text` into an existing buffer (one allocation for all args).
pub fn push_print_arg(vm: &mut Interpreter, out: &mut String, v: &Value) {
    push_print(vm, out, v, 0, false);
}

fn push_print(vm: &mut Interpreter, out: &mut String, v: &Value, depth: usize, nested: bool) {
    use std::fmt::Write as _;
    // A primitive wrapper (`new Number(5)`) prints as its [[PrimitiveValue]]:
    // its own properties are not observable on these shapes.
    if let Some(p) = wrapper_prim(None, v) {
        return push_print(vm, out, &p, depth, nested);
    }
    match v {
        Value::Undefined | Value::TdzSentinel => out.push_str("undefined"),
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Int(i) => {
            let _ = write!(out, "{i}");
        }
        // node prints the sign of `-0` (Number::toString answers `0`); every
        // other number keeps the exact shortest round-trip form the engine
        // already prints through `js_number_to_string`.
        Value::Float(n) | Value::Number(n) => {
            if *n == 0.0 && n.is_sign_negative() {
                out.push_str("-0");
            } else {
                out.push_str(&js_number_to_string(*n));
            }
        }
        Value::String(s) => push_inspect_string(out, s.as_str(), nested),
        // `String::from_utf16_lossy` here is the same lossy decode the rest of
        // the printer uses; an ill-formed string cannot be printed exactly in
        // a UTF-8 host stream.
        Value::Utf16String(u) => push_inspect_string(out, &String::from_utf16_lossy(u), nested),
        Value::Symbol(id) => out.push_str(&symbol_inspect_text(vm, *id)),
        Value::Closure { .. } | Value::BuiltinMethod { .. } => {
            out.push_str(&callable_inspect_text(vm, v))
        }
        Value::Object(o) => push_object_inspect(vm, out, *o, depth),
    }
}

/// A string as node's printer shows it: bare at the top level (that is what
/// `console.log("x")` writes), single-quoted inside a container.
fn push_inspect_string(out: &mut String, s: &str, nested: bool) {
    if !nested {
        out.push_str(s);
        return;
    }
    out.push('\'');
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('\'');
}

/// `Symbol(description)`; the registry holds [[Description]], and the id alone
/// (`Symbol(1)`) is engine state a program must never see.
fn symbol_inspect_text(vm: &Interpreter, id: u64) -> String {
    let units = vm.symbol_registry.description(id);
    match units {
        Some(u) => format!("Symbol({})", String::from_utf16_lossy(&u)),
        None => "Symbol()".to_string(),
    }
}

/// node's text for a callable: `[Function: f]`, `[AsyncFunction: g]`,
/// `[GeneratorFunction: h]`, `[class X]`, and the `(anonymous)` forms. The
/// name comes from the VM's own [[SourceText]] (`vm_function_source_text`), so
/// this agrees with `Function.prototype.toString` by construction; when the
/// source text carries no name the answer is the anonymous form, never an
/// invented name.
fn callable_inspect_text(vm: &Interpreter, v: &Value) -> String {
    match vm.vm_function_source_text(v) {
        Ok(src) => inspect_from_function_source(&src),
        // A callable the VM cannot name (a proxy, a host builtin with no
        // source): node's anonymous forms, never a shape dump or an address.
        Err(_) => "[Function (anonymous)]".to_string(),
    }
}

/// Classify a `Function.prototype.toString` text into node's inspect form.
pub fn inspect_from_function_source(src: &str) -> String {
    let src = src.trim_start();
    let (kind, rest) = if let Some(r) = src.strip_prefix("async function*") {
        ("AsyncGeneratorFunction", r)
    } else if let Some(r) = src.strip_prefix("async function") {
        ("AsyncFunction", r)
    } else if let Some(r) = src.strip_prefix("function*") {
        ("GeneratorFunction", r)
    } else if let Some(r) = src.strip_prefix("function") {
        ("Function", r)
    } else if let Some(r) = src.strip_prefix("class") {
        return match identifier_after(r) {
            Some(name) => format!("[class {name}]"),
            None => "[class (anonymous)]".to_string(),
        };
    } else {
        // An arrow, a method shorthand, or a `[native code]` blob with no
        // leading keyword: node prints the anonymous function form.
        return "[Function (anonymous)]".to_string();
    };
    match identifier_after(rest) {
        Some(name) => format!("[{kind}: {name}]"),
        None => format!("[{kind} (anonymous)]"),
    }
}

/// The IdentifierName a source text starts with, skipping whitespace and the
/// `*` of a generator. `None` when the next token is not an identifier
/// (`(` for an anonymous function, `{` for a class body).
fn identifier_after(mut s: &str) -> Option<String> {
    s = s.trim_start();
    if let Some(rest) = s.strip_prefix('*') {
        s = rest.trim_start();
    }
    let mut chars = s.char_indices();
    let (_, first) = chars.next()?;
    if !is_id_start(first) {
        return None;
    }
    let mut end = s.len();
    for (i, c) in chars {
        if !is_id_continue(c) {
            end = i;
            break;
        }
    }
    Some(s[..end].to_string())
}

fn push_object_inspect(vm: &mut Interpreter, out: &mut String, o: ObjectRef, depth: usize) {
    // BigInt: the digits live in the object's single field.
    if let Some(d) = bigint_digits(&vm.heap, &Value::Object(o)) {
        out.push_str(d);
        out.push('n');
        return;
    }
    // An error keeps the engine's established `Name: message` text (node's
    // console would prepend a stack trace of its own frames, which is not a
    // property of the value).
    if let Some(kind) = vm.error_kind_of(o) {
        let text = vm
            .error_to_string(o, &kind)
            .unwrap_or_else(|_| kind.clone());
        out.push_str(&text);
        return;
    }
    // Callables that live in the heap: closures, classes, bound functions and
    // callable proxies.
    if is_closure(&vm.heap, o)
        || is_class(&vm.heap, o)
        || has_bound_function_fields(&vm.heap, o)
        || is_proxy_callable(&vm.heap, o)
    {
        out.push_str(&callable_inspect_text(vm, &Value::Object(o)));
        return;
    }
    if let Some(kind) = collection_kind_text(&vm.heap, o) {
        push_collection_inspect(vm, out, o, &kind, depth);
        return;
    }
    if let Some(name) = typed_array_name_text(&vm.heap, o) {
        push_typed_array_inspect(vm, out, o, &name);
        return;
    }
    if is_array(&vm.heap, o) {
        push_sequence_inspect(vm, out, o, depth);
        return;
    }
    push_plain_object_inspect(vm, out, o, depth);
}

/// `[ a, b ]` — the array's dense elements. A hole (the VM's `TdzSentinel`
/// slot, which every lexical read turns into `undefined`) prints as node's
/// `<N empty item(s)>`. `depth` beyond the cap prints `[Array]`, exactly like
/// node's default `depth: 2`.
fn push_sequence_inspect(vm: &mut Interpreter, out: &mut String, o: ObjectRef, depth: usize) {
    if depth > INSPECT_MAX_DEPTH {
        out.push_str("[Array]");
        return;
    }
    // Only the first `INSPECT_MAX_ITEMS` elements are copied: a 4M-element
    // array must not be cloned just to be printed. Named properties live in a
    // sidecar (`Heap::array_named`), never in `fields`, so `fields` holds
    // elements only.
    let (len, fields) = match heap_get(&vm.heap, o) {
        Ok(h) => {
            // `array_live_fields` skips a front-gap store's dead prefix, so the
            // length snapshot and the copied window stay aligned.
            let live = crate::runtime::object::array_live_fields(h);
            (
                vm.heap.array_length(o),
                live[..live.len().min(INSPECT_MAX_ITEMS)].to_vec(),
            )
        }
        Err(_) => {
            out.push_str("[Array]");
            return;
        }
    };
    let shown = len.min(INSPECT_MAX_ITEMS);
    if shown == 0 {
        out.push_str("[]");
        return;
    }
    out.push_str("[ ");
    let mut i = 0usize;
    let mut first = true;
    while i < shown {
        if !first {
            out.push_str(", ");
        }
        first = false;
        let hole = matches!(fields.get(i), None | Some(Value::TdzSentinel));
        if hole {
            let mut n = 1usize;
            while i + n < shown
                && matches!(fields.get(i + n), None | Some(Value::TdzSentinel))
            {
                n += 1;
            }
            if n == 1 {
                out.push_str("<1 empty item>");
            } else {
                out.push_str(&format!("<{n} empty items>"));
            }
            i += n;
        } else {
            push_print(vm, out, &fields[i], depth + 1, true);
            i += 1;
        }
    }
    if len > shown {
        out.push_str(&format!(", ... {} more items", len - shown));
    }
    out.push_str(" ]");
}

/// `{ k: v }` — the shape's own field names in slot order. A `«…»`-prefixed
/// name is internal (`«entries»`, `«indexId»`, `«target»`, …) and is not a
/// property, so it is never printed; an `@@symbol:<id>` key is the VM's encoded
/// Symbol key and prints as `[Symbol(description)]`.
///
/// A class instance carries node's constructor prefix (`Point { x: 1 }`). It is
/// read from the **prototype chain**, not from the VM shape: every ordinary
/// instance shape is named `"Object"` (`vm_new_object`), so the shape knows
/// nothing about the class. See [`ctor_prefix`] for the exact rule and for the
/// cases it refuses.
fn push_plain_object_inspect(vm: &mut Interpreter, out: &mut String, o: ObjectRef, depth: usize) {
    if depth > INSPECT_MAX_DEPTH {
        out.push_str("[Object]");
        return;
    }
    // A null [[Prototype]] is NOT marked (`[Object: null prototype] {}`): the
    // VM allocates a number of internal objects through the raw
    // `Heap::allocate`, which leaves the proto link unset, so "no link" does
    // not mean "guest-visible null prototype" here. Guessing the marker would
    // mislabel those objects; the plain form is what the native tier prints.
    let (names, fields) = match heap_get(&vm.heap, o) {
        Ok(h) => (
            vm.heap
                .get_shape(h.shape_id)
                .map(|s| s.field_names.clone())
                .unwrap_or_default(),
            h.fields.clone(),
        ),
        Err(_) => {
            out.push_str("[Object]");
            return;
        }
    };
    let visible: Vec<(&String, &Value)> = names
        .iter()
        .zip(fields.iter())
        .filter(|(n, _)| !is_internal_field_name(n.as_str()))
        .collect();
    let base = ctor_prefix(vm, o);
    if visible.is_empty() {
        if !base.is_empty() {
            out.push_str(&base);
            out.push(' ');
        }
        out.push_str("{}");
        return;
    }
    if !base.is_empty() {
        out.push_str(&base);
        out.push(' ');
    }
    out.push_str("{ ");
    for (i, (name, value)) in visible.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        push_property_key_inspect(vm, out, name.as_str());
        out.push_str(": ");
        push_print(vm, out, *value, depth + 1, true);
    }
    out.push_str(" }");
}

/// node's constructor name for the plain object `o`, or `""` when it has none.
///
/// This is `util.inspect`'s `getConstructorName` restricted to the answers a
/// prototype chain of **own data properties** gives without running guest code.
/// The immediate [[Prototype]] must hold an own data `constructor` that is a
/// function (a closure or a class object), that function's own data `prototype`
/// must be that same prototype, and its own data `name` must be a non-empty
/// string. `"Object"` is not a name: `Object.prototype.constructor` is the
/// `Object` constructor, and node prints `{}` for a plain object.
///
/// Everything else answers `""` — the plain `{ … }` form — and that is the
/// whole point of the rule:
///
///   * `Object.create(proto)` / `Object.create(null)` — the prototype is not a
///     constructor's own `prototype`;
///   * a prototype whose `constructor` is not a function (reassigned, deleted)
///     or is an *accessor* (`static get name`) — reading it would run guest
///     code, and a getter that throws must never make printing throw;
///   * a function whose `prototype` was replaced (`Foo.prototype = {}`), where
///     node falls back to the plain form;
///   * `Function.prototype.name` shadowed by a non-string.
///
/// Only the *immediate* prototype counts, matching node: an own `constructor`
/// on the instance itself never names it (`{constructor: F}` prints plain, and
/// so does `q.constructor = F`).
fn ctor_prefix(vm: &Interpreter, o: ObjectRef) -> String {
    // Only an ordinary object can be a class instance. An engine brand
    // (`Generator`, `AsyncGenerator`, `Promise`, `Arguments`, `Class`, a typed
    // array, `Date`, `RegExp`, …) is not — and the distinction matters: a
    // generator object's prototype *is* `gen.prototype`, so the chain below
    // would otherwise name it `gen`, where node prints
    // `Object [Generator] {}` and the VM printed `{}` before this rule existed.
    // The VM names a generic object `"Object"` and a property add/delete
    // transition `shape+k`/`shape-N`; every brand keeps its own name through
    // the transition, so this one check is what the brands are told apart by.
    let shape_name = match heap_get(&vm.heap, o) {
        Ok(h) => vm.heap.get_shape(h.shape_id).map(|s| s.name.as_str()),
        Err(_) => None,
    };
    if !shape_name.is_some_and(is_ordinary_object_shape) {
        return String::new();
    }
    let Some(proto) = heap_get(&vm.heap, o).ok().and_then(proto_of) else {
        return String::new();
    };
    let Some(ctor) = own_data_field(&vm.heap, proto, "constructor") else {
        return String::new();
    };
    // The constructor must be callable: a class object is a `Value::Object`
    // carrying `FLAG_CLASS`, an ES5 constructor is a closure object, and
    // anything else (a number, a string, a plain object assigned as
    // `constructor`) names nothing.
    let ctor_obj = match &ctor {
        Value::Object(c) if is_closure(&vm.heap, *c) || is_class(&vm.heap, *c) => *c,
        _ => return String::new(),
    };
    // `ctor.prototype === proto`: the constructor must describe *this*
    // prototype. A `constructor` field some object put on a literal prototype
    // (`Object.create({constructor: F})`) fails here, exactly as it does in
    // node.
    match own_data_field(&vm.heap, ctor_obj, "prototype") {
        Some(Value::Object(p)) if p == proto => {}
        _ => return String::new(),
    }
    match own_data_field(&vm.heap, ctor_obj, "name") {
        Some(Value::String(s)) if !s.as_str().is_empty() && s.as_str() != "Object" => {
            s.as_str().to_string()
        }
        _ => String::new(),
    }
}

/// Is `name` the shape name of a *generic* VM object — the `"Object"` shape
/// `vm_new_object` allocates, or the `shape+k` / `shape-N` shape a property
/// add or delete transitions it to?
///
/// Every engine brand keeps its own name through those transitions (`Generator`,
/// `Promise`, `Arguments`, `Class`, the typed arrays, `Date`, …), which is
/// exactly what makes this the discriminator between an ordinary object and an
/// exotic one — see `ctor_prefix`.
fn is_ordinary_object_shape(name: &str) -> bool {
    name == "Object" || name.starts_with("shape+") || name.starts_with("shape-")
}

/// `o`'s own **data** property `key`, or `None` when it has no own property
/// with that key or the key is an accessor pair.
///
/// An accessor is stored under the `«get»k`/`«set»k` slots
/// (`accessor_slot_key`), so this sees the data slot only — and refuses the
/// whole property when an accessor shares the key. That is what keeps a
/// throwing `static get name` from running while a value is printed.
fn own_data_field(heap: &Heap, o: ObjectRef, key: &str) -> Option<Value> {
    let h = heap_get(heap, o).ok()?;
    let shape = heap.get_shape(h.shape_id)?;
    if shape.field_names.iter().any(|n| {
        matches!(crate::vm::ops_objects::accessor_slot_key(n), Some(k) if k == key)
    }) {
        return None;
    }
    let idx = shape.field_names.iter().position(|n| n == key)?;
    h.fields.get(idx).cloned()
}

/// A property key as node prints it: bare when it is an IdentifierName,
/// single-quoted otherwise, and `[Symbol(d)]` for the VM's encoded symbol key.
fn push_property_key_inspect(vm: &Interpreter, out: &mut String, name: &str) {
    if let Some(id) = encoded_symbol_key(name) {
        out.push('[');
        out.push_str(&symbol_inspect_text(vm, id));
        out.push(']');
        return;
    }
    if is_identifier_name(name) {
        out.push_str(name);
    } else {
        push_inspect_string(out, name, true);
    }
}

/// The id in the VM's encoded Symbol property key (`@@symbol:<id>`), written by
/// `to_prop_key`.
fn encoded_symbol_key(name: &str) -> Option<u64> {
    name.strip_prefix("@@symbol:")?.parse().ok()
}

/// A `«…»`-marked shape field is engine storage, not a property (private
/// names, collection tables, bound-function slots).
fn is_internal_field_name(name: &str) -> bool {
    name.starts_with('«') && name.ends_with('»')
}

fn is_identifier_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if is_id_start(c) => {}
        _ => return false,
    }
    chars.all(is_id_continue)
}

/// `Map(n) { k => v }` / `Set(n) { v }` — the `«collectionKind»` marker names
/// the built-in collection whose `«entries»` field holds `[key, value]` pairs.
fn collection_kind_text(heap: &Heap, o: ObjectRef) -> Option<String> {
    let h = heap_get(heap, o).ok()?;
    let shape = heap.get_shape(h.shape_id)?;
    let i = shape.field_names.iter().position(|n| n == "«collectionKind»")?;
    match h.fields.get(i) {
        Some(Value::String(s)) => Some(s.as_str().to_string()),
        _ => None,
    }
}

fn push_collection_inspect(
    vm: &mut Interpreter,
    out: &mut String,
    o: ObjectRef,
    kind: &str,
    depth: usize,
) {
    if depth > INSPECT_MAX_DEPTH {
        out.push_str("[Object]");
        return;
    }
    // A weak collection's entries are not observable through any API, so node
    // prints the marker rather than an entry list.
    if kind.starts_with("Weak") {
        out.push_str(kind);
        out.push_str(" { <items unknown> }");
        return;
    }
    // Only the first `INSPECT_MAX_ITEMS` entries are copied (a large Map must
    // not be cloned just to be printed); the real entry count comes from the
    // live `«entries»` array, so the `Map(n)` header stays exact.
    let mut size = 0usize;
    let mut entries: Vec<Value> = Vec::new();
    if let Ok(h) = heap_get(&vm.heap, o) {
        if let Some(Value::Object(e)) = h.fields.first() {
            let e = *e;
            if let Ok(eh) = heap_get(&vm.heap, e) {
                size = eh.fields.len();
                entries = eh.fields[..size.min(INSPECT_MAX_ITEMS)].to_vec();
            }
        }
    }
    out.push_str(kind);
    out.push('(');
    out.push_str(&size.to_string());
    out.push(')');
    if size == 0 {
        out.push_str(" {}");
        return;
    }
    out.push_str(" { ");
    let shown = entries.len();
    for (i, entry) in entries.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let pair: Vec<Value> = match entry {
            Value::Object(e) => heap_get(&vm.heap, *e)
                .ok()
                .map(|h| h.fields.clone())
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        if kind == "Map" {
            push_print(vm, out, pair.first().unwrap_or(&Value::Undefined), depth + 1, true);
            out.push_str(" => ");
            push_print(vm, out, pair.get(1).unwrap_or(&Value::Undefined), depth + 1, true);
        } else {
            push_print(vm, out, pair.first().unwrap_or(&Value::Undefined), depth + 1, true);
        }
    }
    if size > shown {
        out.push_str(&format!(", ... {} more items", size - shown));
    }
    out.push_str(" }");
}

/// The typed-array constructor name of a `«buffer»`/`«off»`/`«len»` view.
fn typed_array_name_text(heap: &Heap, o: ObjectRef) -> Option<String> {
    let h = heap_get(heap, o).ok()?;
    let shape = heap.get_shape(h.shape_id)?;
    if !is_typed_array_name(&shape.name) {
        return None;
    }
    Some(shape.name.clone())
}

/// `Float64Array(2) [ 1.5, 2 ]` — node's view form. The length and the
/// elements come from the canonical reader, so a detached or out-of-bounds
/// view renders exactly the values a guest read would see (`undefined`).
fn push_typed_array_inspect(vm: &mut Interpreter, out: &mut String, o: ObjectRef, name: &str) {
    let len = vm.ta_length(o);
    out.push_str(name);
    out.push('(');
    out.push_str(&len.to_string());
    out.push(')');
    if len == 0 {
        out.push_str(" []");
        return;
    }
    let shown = len.min(INSPECT_MAX_ITEMS);
    out.push_str(" [ ");
    for i in 0..shown {
        if i > 0 {
            out.push_str(", ");
        }
        // Read one element, render it, drop it: no guest value is held across
        // a later element read (a BigInt element allocates, and this printer
        // holds no root of its own).
        let v = match vm.ta_fast_get(o, i) {
            Ok(v) => v,
            // An element whose bytes cannot be decoded reads as `undefined`
            // through the canonical reader, so print exactly that rather than
            // aborting the whole view.
            Err(_) => Value::Undefined,
        };
        push_print(vm, out, &v, 1, true);
    }
    if len > shown {
        out.push_str(&format!(", ... {} more items", len - shown));
    }
    out.push_str(" ]");
}

#[cfg(test)]
mod weak_ephemeron_gc_tests {
    use super::*;
    use crate::vm::interpreter::Interpreter;

    /// `new WeakMap()` on a fresh interpreter, with the unrooted predecessors a
    /// moving collection needs to actually relocate identities.
    fn vm_with_weakmap() -> (Interpreter, crate::runtime::value::ObjectRef) {
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        for _ in 0..3000 {
            vm.heap.allocate(shape, 1);
        }
        let Value::Object(wm) = vm.vm_construct_map_set("WeakMap", &[]).expect("WeakMap") else {
            panic!("constructor must answer an object")
        };
        // The interpreter cannot see this test's locals: an object that must
        // outlive a collection has to be in a real root family.
        vm.weak_kept_alive.push(Value::Object(wm));
        (vm, wm)
    }

    fn entries_of(vm: &Interpreter, wm: crate::runtime::value::ObjectRef) -> Vec<Value> {
        let h = vm.heap.get(wm);
        let Value::Object(e) = h.fields[0] else { panic!("weak map lost its «entries»") };
        vm.heap.get(e).fields.clone()
    }

    #[test]
    fn dropped_weak_key_is_collected_by_tombstone_never_compaction() {
        let (mut vm, wm) = vm_with_weakmap();
        let shape = vm.object_shape();
        let key = vm.heap.allocate(shape, 1);
        let val = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(val).fields[0] = Value::Int(4242);
        vm.vm_map_method(Value::Object(wm), "set", &[Value::Object(key), Value::Object(val)])
            .expect("set");
        // A WeakRef makes the value's death observable without a second root:
        // a WeakRef is not an ephemeron and never keeps its target alive.
        let wr = vm.heap.allocate(shape, 1);
        vm.weak_kept_alive.push(Value::Object(wr));
        vm.weak_ref_targets.insert(wr, Value::Object(val));
        assert_eq!(entries_of(&vm, wm).len(), 1);

        let stats = vm.collect_garbage(&[]);

        let Value::Object(wm_now) = vm.weak_kept_alive[0].clone() else { panic!() };
        let Value::Object(wr_now) = vm.weak_kept_alive[1].clone() else { panic!() };
        // The key was reachable ONLY from the weak map, so it is gone: the
        // lookup no longer finds it, at the same identity that was inserted.
        assert_eq!(
            vm.vm_map_method(Value::Object(wm_now), "has", &[Value::Object(key)]).unwrap(),
            Value::Bool(false),
            "a key reachable only from a WeakMap must be collected"
        );
        // ... and the storage is a tombstone at the SAME position, with the
        // array length unchanged and «size» decremented: nothing moved.
        let entries = entries_of(&vm, wm_now);
        assert_eq!(entries.len(), 1, "a weak sweep must never compact the entry array");
        assert_eq!(entries[0], Value::TdzSentinel, "the dead entry is tombstoned in place");
        assert_eq!(vm.heap.get(wm_now).fields[1], Value::Int(0), "«size» must follow");
        // The value was reachable only through the dead key.
        assert_eq!(
            vm.weak_ref_targets.get(&wr_now).cloned(),
            Some(Value::Undefined),
            "a value held only by a dead key must be collected"
        );
        // 3000 unrooted predecessors + pair + key + value are reclaimable.
        assert!(stats.dead > 2000, "the collection reclaimed nothing: {stats:?}");
        assert!(
            stats.live * 4 < stats.objects_before,
            "the weak entry (key + pair + value) must not stay live: {stats:?}"
        );
    }

    #[test]
    fn live_weak_key_survives_with_its_value_across_a_moving_collection() {
        let (mut vm, wm) = vm_with_weakmap();
        let shape = vm.object_shape();
        let key = vm.heap.allocate(shape, 1);
        let val = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(val).fields[0] = Value::Int(4242);
        vm.vm_map_method(Value::Object(wm), "set", &[Value::Object(key), Value::Object(val)])
            .expect("set");
        // The key is reachable from a real root, so the entry must survive and
        // keep its value alive — value-strongly-held-by-key semantics.
        vm.weak_kept_alive.push(Value::Object(key));

        let stats = vm.collect_garbage(&[]);

        let Value::Object(wm_now) = vm.weak_kept_alive[0].clone() else { panic!() };
        let Value::Object(key_now) = vm.weak_kept_alive[1].clone() else { panic!() };
        assert_eq!(
            vm.vm_map_method(Value::Object(wm_now), "has", &[Value::Object(key_now)]).unwrap(),
            Value::Bool(true),
            "a live key must never be collected"
        );
        let Value::Object(val_now) = vm
            .vm_map_method(Value::Object(wm_now), "get", &[Value::Object(key_now)])
            .expect("get")
        else {
            panic!("a value strongly held by a live key must survive")
        };
        assert_eq!(vm.heap.get(val_now).fields[0], Value::Int(4242));
        let entries = entries_of(&vm, wm_now);
        assert_eq!(entries.len(), 1);
        assert_eq!(vm.heap.get(wm_now).fields[1], Value::Int(1), "«size» unchanged");
        // Nothing was reclaimed: only the unrooted predecessors.
        assert!(stats.dead < 3000 + 8, "a live entry must not be swept: {stats:?}");
    }

    #[test]
    fn weak_ephemeron_chain_reaches_a_fixpoint() {
        // wm1: k1 -> v1, wm2: v1 -> v2. Only k1 is rooted, so v1 is live only
        // because k1 is, and v2 only because v1 is that map's key: one round
        // is not enough, and a one-shot trace would collect v2.
        let (mut vm, wm1) = vm_with_weakmap();
        let shape = vm.object_shape();
        let Value::Object(wm2) = vm.vm_construct_map_set("WeakMap", &[]).expect("WeakMap") else {
            panic!()
        };
        vm.weak_kept_alive.push(Value::Object(wm2));
        let k1 = vm.heap.allocate(shape, 1);
        let v1 = vm.heap.allocate(shape, 1);
        let v2 = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(v2).fields[0] = Value::Int(99);
        vm.vm_map_method(Value::Object(wm1), "set", &[Value::Object(k1), Value::Object(v1)])
            .expect("set wm1");
        vm.vm_map_method(Value::Object(wm2), "set", &[Value::Object(v1), Value::Object(v2)])
            .expect("set wm2");
        vm.weak_kept_alive.push(Value::Object(k1));

        let stats = vm.collect_garbage(&[]);
        assert!(stats.compacted, "a moving collection must exercise the remapped registry");

        let Value::Object(wm1_now) = vm.weak_kept_alive[0].clone() else { panic!() };
        let Value::Object(wm2_now) = vm.weak_kept_alive[1].clone() else { panic!() };
        let Value::Object(k1_now) = vm.weak_kept_alive[2].clone() else { panic!() };
        let Value::Object(v1_now) = vm
            .vm_map_method(Value::Object(wm1_now), "get", &[Value::Object(k1_now)])
            .expect("get v1")
        else {
            panic!("v1 must survive: its key is rooted")
        };
        assert_eq!(
            vm.vm_map_method(Value::Object(wm2_now), "has", &[Value::Object(v1_now)]).unwrap(),
            Value::Bool(true),
            "a key that is another weak map's live value must stay live"
        );
        let Value::Object(v2_now) = vm
            .vm_map_method(Value::Object(wm2_now), "get", &[Value::Object(v1_now)])
            .expect("get v2")
        else {
            panic!("v2 must survive: it is held by a live key")
        };
        assert_eq!(vm.heap.get(v2_now).fields[0], Value::Int(99));
    }
}

#[cfg(test)]
mod vm_gc_tests {
    use super::*;
    use crate::reference::interpreter::ObjectRef;
    use crate::vm::bytecode::Pc;
    use crate::vm::interpreter::{Frame, Interpreter};

    /// A frame holding `regs` and nothing else. The full struct literal is
    /// deliberate: a value-holding field added to `Frame` without being added
    /// to `gc_roots`/`remap_refs` breaks here too.
    fn frame_with_regs(regs: Vec<Value>) -> Frame {
        Frame {
            func: 0,
            regs,
            pc: Pc::new(0, 0),
            handlers: Vec::new(),
            pending: None,
            this_val: Value::Undefined,
            env: None,
            ctor_this: None,
            self_closure: None,
            yields: Vec::new(),
            args: Vec::new(),
            ctor_class: None,
            new_target_override: None,
            super_initialized: false,
            is_super_ctor_call: false,
            env_stack: Vec::new(),
            tpk_obj: None,
            tpk_stage: None,
            pending_mcall: None,
            pending_iter_proto: None,
            pending_collection: Vec::new(),
            pending_reflect: Vec::new(),
            is_iter_close: false,
            iter_close_throwing: false,
            ret_promise: None,
            gen_obj: None,
            is_gen_resume: false,
            gen_start: false,
        }
    }

    /// Serializes the collections below. A collection rewrites the
    /// process-global wrapper registry, so two must not overlap — otherwise
    /// one remaps the other's entries out from under it and the registry
    /// assertions flake.
    static GC_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Collect under `GC_TEST_LOCK`, asserting no hidden roots.
    fn collect(vm: &mut Interpreter) -> VmGcStats {
        let guard = GC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let stats = collect_vm_heap(vm, &[]);
        drop(guard);
        stats
    }

    /// `n` dead one-field objects, allocated first so that a compacting
    /// collection has to move the live ones (making remapping observable).
    fn allocate_garbage(vm: &mut Interpreter, shape: u32, n: usize) {
        for i in 0..n {
            let g = vm.heap.allocate(shape, 1);
            vm.heap.get_mut(g).fields[0] = Value::Int(i as i32);
        }
    }

    /// Parse, lower, verify and run `src` on `vm`, returning it afterwards.
    fn run_on(mut vm: Interpreter, src: &str) -> Interpreter {
        let prog = crate::frontend::parse(src).expect("parse");
        let lowered = crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&prog)
            .expect("lower");
        crate::vm::verify_module(&lowered.module).expect("verify");
        vm.run(&lowered.module).expect("run");
        vm
    }

    #[test]
    fn dead_objects_are_reclaimed_and_live_ones_survive() {
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        let keep = vm.heap.allocate(shape, 2);
        vm.heap.get_mut(keep).fields = vec![Value::Int(7), Value::String("keep".into())];
        for i in 0..100 {
            let g = vm.heap.allocate(shape, 4);
            vm.heap.get_mut(g).fields = vec![Value::Int(i), Value::Int(i), Value::Int(i), Value::Int(i)];
        }
        let mut f = frame_with_regs(vec![Value::Object(keep)]);
        f.args = vec![Value::Object(keep)];
        f.yields = vec![Value::Object(keep)];
        vm.frames.push(f);

        let before = vm.heap.object_count();
        let stats = collect(&mut vm);
        assert_eq!(stats.objects_before, before);
        assert_eq!(stats.live, 1);
        assert_eq!(stats.dead, before - 1);
        // Too small to compact, so the arena keeps its size and only the
        // dead objects' field buffers are released.
        assert!(!stats.compacted);
        assert_eq!(stats.objects_after, before);
        assert_eq!(stats.fields_freed, 100 * 4);
        // The live object is untouched, and reachable through every slot.
        assert_eq!(vm.heap.get(keep).fields[0], Value::Int(7));
        assert_eq!(vm.heap.get(keep).fields[1], Value::String("keep".into()));
        assert!(matches!(vm.frames[0].regs[0], Value::Object(o) if o == keep));
        assert!(matches!(vm.frames[0].args[0], Value::Object(o) if o == keep));
        assert!(matches!(vm.frames[0].yields[0], Value::Object(o) if o == keep));
    }

    #[test]
    fn compaction_rebounds_the_arena_and_remaps_indices() {
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        allocate_garbage(&mut vm, shape, 3000);
        // A chain of 8 live objects, each referencing the next.
        let mut chain = Vec::new();
        for _ in 0..8 {
            chain.push(vm.heap.allocate(shape, 1));
        }
        for w in chain.windows(2) {
            vm.heap.get_mut(w[0]).fields[0] = Value::Object(w[1]);
        }
        vm.frames.push(frame_with_regs(vec![Value::Object(chain[0])]));

        let before = vm.heap.object_count();
        let stats = collect(&mut vm);
        assert!(stats.compacted, "a 3000/3008 dead ratio must compact");
        assert_eq!(stats.live, 8);
        assert_eq!(stats.objects_after, 8);
        assert!(stats.objects_after < before);

        // Walk the chain through the remapped indices: the root moved, and so
        // did every link behind it.
        let mut cur = match vm.frames[0].regs[0] {
            Value::Object(o) => o,
            ref other => panic!("root was not remapped to an object: {other:?}"),
        };
        let mut seen = 0;
        loop {
            seen += 1;
            match vm.heap.get(cur).fields[0] {
                Value::Object(next) => cur = next,
                _ => break,
            }
        }
        assert_eq!(seen, 8, "the whole chain must survive, in order");
    }

    #[test]
    fn proxy_and_array_sidecar_flags_survive_actual_compaction() {
        use crate::runtime::object::{PropertyDesc,ARRAY_LENGTH_OVERRIDE,ARRAY_NAMED_PROPERTIES,PROXY_INSTANCE};
        let mut vm=Interpreter::new();
        let shape=vm.object_shape();
        allocate_garbage(&mut vm,shape,3000);
        let arr=vm.vm_array_from_values(vec![Value::Int(1),Value::Int(2)]).expect("array");
        let Value::Object(a)=arr else{panic!("expected array")};
        assert_eq!(vm.heap.get(a).flags&(ARRAY_LENGTH_OVERRIDE|ARRAY_NAMED_PROPERTIES),0);
        let child=vm.heap.allocate(shape,1);
        vm.heap.get_mut(child).fields[0]=Value::Int(99);
        vm.heap.set_array_named_property(a,"keep".into(),PropertyDesc{
            value:Some(Value::Object(child)),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()});
        vm.heap.set_array_logical_length(a,1000000);
        let handler=vm.vm_new_object().expect("handler");
        let pair=vm.vm_make_revocable(Value::Object(a),handler).expect("revocable");
        vm.frames.push(frame_with_regs(vec![Value::Object(a),pair]));
        let stats=collect(&mut vm);
        assert!(stats.compacted,"test must exercise moving collection");
        let Value::Object(a)=vm.frames[0].regs[0] else{panic!("missing remapped array")};
        let pair=vm.frames[0].regs[1].clone();
        assert_eq!(vm.heap.array_length(a),1000000);
        assert_eq!(vm.heap.get(a).flags&(ARRAY_LENGTH_OVERRIDE|ARRAY_NAMED_PROPERTIES),ARRAY_LENGTH_OVERRIDE|ARRAY_NAMED_PROPERTIES);
        let d=vm.heap.array_named_property(a,"keep").expect("live named property");
        let Some(Value::Object(child))=d.value else{panic!("missing remapped sidecar child")};
        assert_eq!(vm.heap.get(child).fields[0],Value::Int(99));
        let proxy=vm.vm_get_prop(pair.clone(),Value::String("proxy".into())).expect("proxy");
        let Value::Object(proxy_id)=proxy else{panic!("not proxy")};
        assert_ne!(vm.heap.get(proxy_id).flags&PROXY_INSTANCE,0);
        assert!(vm.vm_is_proxy(&proxy));
        assert_eq!(vm.heap.get(proxy_id).fields[0],Value::Object(a));
        let revoke=vm.vm_get_prop(pair,Value::String("revoke".into())).expect("revoke");
        let Value::Object(revoke_id)=revoke else{panic!("not revoker")};
        vm.vm_call_revoker(revoke_id).expect("revoke once");
        vm.vm_call_revoker(revoke_id).expect("revoke twice");
        assert!(vm.vm_is_proxy(&proxy));
        assert_eq!(vm.heap.get(proxy_id).fields,vec![Value::Null,Value::Null]);
        vm.heap.remove_array_named_property(a,"keep");
        vm.heap.set_array_logical_length(a,2);
        assert_eq!(vm.heap.get(a).flags&(ARRAY_LENGTH_OVERRIDE|ARRAY_NAMED_PROPERTIES),0);
        assert_eq!(vm.heap.array_length_override(a),None);
        assert!(vm.heap.array_named(a).is_none());
    }

    #[test]
    fn prototype_links_survive_collection() {
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        allocate_garbage(&mut vm, shape, 3000);
        let grand = vm.heap.allocate(shape, 1);
        let parent = vm.heap.allocate(shape, 1);
        let child = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(grand).fields[0] = Value::Int(1);
        vm.heap.get_mut(parent).fields[0] = Value::Int(2);
        vm.heap.get_mut(child).fields[0] = Value::Int(3);
        set_proto_link(vm.heap.get_mut(parent), Some(grand));
        set_proto_link(vm.heap.get_mut(child), Some(parent));
        vm.global_env = Some(Value::Object(child));

        let stats = collect(&mut vm);
        assert!(stats.compacted);
        let child = match vm.global_env {
            Some(Value::Object(o)) => o,
            ref other => panic!("global env was not remapped: {other:?}"),
        };
        let parent = proto_of(vm.heap.get(child)).expect("child kept its proto link");
        let grand = proto_of(vm.heap.get(parent)).expect("parent kept its proto link");
        assert_eq!(vm.heap.get(child).fields[0], Value::Int(3));
        assert_eq!(vm.heap.get(parent).fields[0], Value::Int(2));
        assert_eq!(vm.heap.get(grand).fields[0], Value::Int(1));
    }

    #[test]
    fn index_keyed_side_tables_follow_their_objects() {
        // The lock spans the whole test, not just the collection: the wrapper
        // registry is process-global and keyed by heap index, so a collection
        // running beside this one cannot tell our entry from its own and may
        // drop it. Holding the lock from the insert onward makes the entry
        // ours alone until the assertions have read it back.
        let guard = GC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        allocate_garbage(&mut vm, shape, 3000);
        let obj = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(obj).fields[0] = Value::Int(42);
        vm.property_attrs.insert((obj.0, "m".into()), (true, false, true));
        vm.deleted_builtin_props.insert((obj.0, "k".into()));
        wrapper_prims().lock().unwrap().insert(obj.0, Value::Int(42));
        vm.global_env = Some(Value::Object(obj));

        let stats = collect_vm_heap(&mut vm, &[]);
        assert!(stats.compacted);
        let new_idx = match vm.global_env {
            Some(Value::Object(o)) => o.0,
            ref other => panic!("global env was not remapped: {other:?}"),
        };
        assert_ne!(new_idx, obj.0, "the object must have moved");
        assert!(
            vm.property_attrs.contains_key(&(new_idx, "m".into())),
            "property_attrs must follow its object"
        );
        assert!(
            vm.deleted_builtin_props.contains(&(new_idx, "k".into())),
            "deleted_builtin_props must follow its object"
        );
        assert!(
            wrapper_prims().lock().unwrap().contains_key(&new_idx),
            "the wrapper registry must follow its object"
        );
        assert_eq!(vm.heap.get(ObjectRef(new_idx)).fields[0], Value::Int(42));
        drop(guard);
    }

    /// A parked generator body holds live values in its frame, and the
    /// generator object itself stays reachable through its own identity.
    /// Driven from a real program: `SuspendedGen`'s `pending` field has a
    /// private type, so it cannot be built by hand from here.
    #[test]
    fn suspended_generator_frames_are_roots() {
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        // Garbage first, so the generator's objects sit above it and must
        // move down when the arena is compacted.
        allocate_garbage(&mut vm, shape, 3000);
        vm = run_on(
            vm,
            "function* g() { var held = {v: 1}; yield held; } var it = g(); it.next();",
        );
        assert_eq!(
            vm.suspended_gens.len(),
            1,
            "the generator must still be parked at its yield"
        );
        let old_key = *vm.suspended_gens.keys().next().unwrap();

        let stats = collect(&mut vm);
        assert!(stats.compacted);
        let new_key = *vm.suspended_gens.keys().next().expect("entry survived");
        assert_ne!(new_key, old_key, "the generator object must have moved");

        // The generator object survived the move, and so did every value its
        // parked frame still holds — all of them must resolve inside the
        // compacted arena.
        let parked = &vm.suspended_gens[&new_key];
        assert!(new_key < vm.heap.object_count(), "the generator object is live");
        let roots = parked.frame.gc_roots();
        assert!(!roots.is_empty(), "the parked frame holds live values");
        for r in &roots {
            assert!(
                r.0 < vm.heap.object_count(),
                "a parked root must resolve after compaction"
            );
        }
        // The yielded `{v: 1}` object is among them, intact.
        assert!(
            roots.iter().any(|r| vm.heap.get(*r).fields == vec![Value::Int(1)]),
            "the object held across the yield must survive"
        );
    }

    /// The complement of the test above: a suspended generator the guest can no
    /// longer reach must be collectable.
    ///
    /// Before the conditional (ephemeron) root edge, every `suspended_gens`
    /// entry contributed its parked frame **and** its Generator object to the
    /// flat root list, and the only prune needed the object to die first — a
    /// cycle that never closed. Measured on 20 000 generators dropped after
    /// their first `yield`: live objects +109 000 per round, peak RSS
    /// 132.6 → 572.8 MB over eight rounds, against 80.5 → 94.2 MB for the same
    /// generators driven to completion.
    #[test]
    fn abandoned_suspended_generator_is_collectable() {
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        allocate_garbage(&mut vm, shape, 3000);
        vm = run_on(
            vm,
            "function* g() { var held = {v: 1}; yield held; } \
             var it = g(); it.next(); it = null;",
        );
        assert_eq!(
            vm.suspended_gens.len(),
            1,
            "the generator must still be parked at its yield"
        );
        let key = *vm.suspended_gens.keys().next().unwrap();

        // Precondition: `it = null` really did drop the guest's last
        // reference, so the Generator object is absent from the flat census
        // (which deliberately excludes the parked-generator family).
        let roots = gather_vm_roots_without_suspended_generators(&vm, &[]);
        let reachable = vm.heap.mark_reachable(&roots);
        assert!(
            !reachable.get(key).copied().unwrap_or(false),
            "`it = null` must drop the last guest reference to the generator"
        );

        collect(&mut vm);
        assert!(
            vm.suspended_gens.is_empty(),
            "an abandoned suspended generator must be pruned by the collection"
        );
    }

    /// The liveness rule is only usable if it never collects a generator the
    /// guest still holds. Resume across forced collections, read the frame
    /// locals back, and check an abandoned generator's `finally` never runs.
    /// The assertions live in the program: a lost frame value throws, and
    /// `run_on` fails the test on a `run` error.
    #[test]
    fn live_generator_resumes_across_collections_and_abandoned_finally_stays_quiet() {
        let mut vm = Interpreter::new();
        vm = run_on(
            vm,
            "var finally_ran = 0;
             function* live() {
                 var held = { v: 7 };
                 var got = yield held.v;
                 if (held.v !== 7) throw new Error('frame local lost across GC');
                 yield got + held.v;
             }
             function* abandoned() { try { yield 1; } finally { finally_ran++; } }
             var it = live();
             if (it.next().value !== 7) throw new Error('first yield');
             // Drop a generator the guest never resumes, then churn enough to
             // run several collections with a growing live set.
             (function () { var dead = abandoned(); dead.next(); })();
             var junk = [];
             for (var i = 0; i < 30000; i++) junk.push({ i: i });
             if (it.next(41).value !== 48) throw new Error('resumed value wrong');
             if (junk.length !== 30000) throw new Error('churn array damaged');
             junk = null;
             if (it.next().done !== true) throw new Error('generator did not complete');
             if (finally_ran !== 0) throw new Error('abandoned finally ran');",
        );
        // `it` finished inside the program and `dead` was dropped by the guest,
        // so one more collection must leave nothing parked — whether or not the
        // churn above already collected the abandoned entry.
        collect(&mut vm);
        assert!(
            vm.suspended_gens.is_empty(),
            "a completed or abandoned generator leaves no parked entry"
        );
    }

    #[test]
    fn hidden_roots_are_treated_as_live() {
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        allocate_garbage(&mut vm, shape, 3000);
        // Nothing public references this object — only the `hidden` argument
        // does, standing in for the interpreter's private state.
        let hidden_obj = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(hidden_obj).fields[0] = Value::String("pending".into());

        let guard = GC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let stats = collect_vm_heap(&mut vm, &[Value::Object(hidden_obj)]);
        drop(guard);
        assert_eq!(stats.live, 1);
        assert_eq!(stats.dead, 3000);
        // Compaction moved it, so find it by value rather than by index.
        let found = (0..vm.heap.object_count()).any(|i| {
            vm.heap.get(ObjectRef(i)).fields.first() == Some(&Value::String("pending".into()))
        });
        assert!(found, "a hidden root must never be collected");
    }

    #[test]
    fn builtin_method_receivers_are_roots() {
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        allocate_garbage(&mut vm, shape, 3000);
        let recv = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(recv).fields[0] = Value::Int(5);
        vm.uncaught = Some(Value::BuiltinMethod {
            receiver: Box::new(Value::Object(recv)),
            method: "toUpperCase".into(),
        });

        let stats = collect(&mut vm);
        assert_eq!(stats.live, 1);
        let recv = match vm.uncaught.as_ref() {
            Some(Value::BuiltinMethod { receiver, .. }) => match receiver.as_ref() {
                Value::Object(o) => *o,
                other => panic!("receiver was not remapped: {other:?}"),
            },
            other => panic!("uncaught was not remapped: {other:?}"),
        };
        assert_eq!(vm.heap.get(recv).fields[0], Value::Int(5));
    }

    /// A parked operation's operands are roots, and they relocate with the
    /// arena.
    ///
    /// `instanceof`'s `prototype` step (`vm_instanceof_proto_getter`, the
    /// proxy branch) and a `with` lookup's `@@unscopables` step both clone
    /// their operands into interpreter state, run a guest call that can
    /// allocate, and then read the clones back. `x instanceof
    /// Function.prototype` with a `prototype` getter that allocates used to
    /// answer `false` where node answers `true`: the collection inside the
    /// getter moved the left operand, and the parked copy still named the slot
    /// it had before.
    #[test]
    fn parked_operation_operands_are_roots_and_relocate() {
        use crate::vm::ops_calls::{WithStage, WithUnscopablesPending};
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        allocate_garbage(&mut vm, shape, 3000);
        let tagged = |vm: &mut Interpreter, n: i32| {
            let o = vm.heap.allocate(shape, 1);
            vm.heap.get_mut(o).fields[0] = Value::Int(n);
            o
        };
        let left = tagged(&mut vm, 17);
        let right = tagged(&mut vm, 18);
        let with_obj = tagged(&mut vm, 19);
        let outer = tagged(&mut vm, 20);
        let helper = tagged(&mut vm, 21);
        vm.pending_iop
            .push((0, 0, Value::Object(right), Value::Object(left)));
        vm.pending_with_unscopables.push((
            0,
            WithUnscopablesPending {
                with_val: Value::Object(with_obj),
                name: Value::String("x".into()),
                outer: Some(Value::Object(outer)),
                stage: WithStage::Unscopables,
            },
        ));
        vm.shadowrealm_helpers
            .insert((0, "body".into()), Value::Object(helper));

        let stats = collect(&mut vm);
        assert!(stats.compacted, "the test must exercise a moving collection");
        assert_eq!(stats.live, 5, "every parked operand must be a root");

        // Each parked slot now names the object it named before the move: the
        // right value at a *different* index, inside the compacted arena.
        let check = |vm: &Interpreter, v: &Value, old: ObjectRef, want: i32, what: &str| {
            let Value::Object(now) = v else { panic!("{what} stopped being an object") };
            assert_ne!(*now, old, "{what} must have moved");
            assert!(now.0 < vm.heap.object_count(), "{what} must resolve");
            assert_eq!(vm.heap.get(*now).fields[0], Value::Int(want), "{what} moved to the wrong slot");
        };
        let (_, _, l, r) = &vm.pending_iop[0];
        check(&vm, l, right, 17, "instanceof left operand");
        check(&vm, r, left, 18, "instanceof right operand");
        let (_, pending) = &vm.pending_with_unscopables[0];
        check(&vm, &pending.with_val, with_obj, 19, "with object");
        assert_eq!(pending.name, Value::String("x".into()));
        let Some(outer_now) = pending.outer.clone() else { panic!("outer chain lost") };
        check(&vm, &outer_now, outer, 20, "with outer env");
        let helper_now = vm.shadowrealm_helpers[&(0, "body".to_string())].clone();
        check(&vm, &helper_now, helper, 21, "realm helper closure");
    }

    #[test]
    fn stale_indices_do_not_panic_and_refuse_compaction() {
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        allocate_garbage(&mut vm, shape, 3000);
        let keep = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(keep).fields[0] = Value::Int(11);
        // A register holding an index the arena never had: the tracer must
        // skip it, and the compactor must refuse rather than build a heap it
        // cannot account for.
        let mut f = frame_with_regs(vec![Value::Object(ObjectRef(999_999)), Value::Object(keep)]);
        f.env_stack = vec![Some(Value::Object(ObjectRef(4_000_000)))];
        vm.frames.push(f);

        let stats = collect(&mut vm);
        assert!(!stats.compacted, "an unaccounted root must refuse compaction");
        assert_eq!(stats.live, 1);
        assert_eq!(vm.heap.get(keep).fields[0], Value::Int(11));
    }

    /// A heap below `GC_COMPACT_MIN_OBJECTS` sweeps instead of relocating, and
    /// that path must still do the collector's full job: release the dead
    /// objects' native handles and drop their index-keyed side-table entries
    /// instead of keeping them (with their key `String`s) until a later
    /// compaction that may never come.
    #[test]
    fn small_heap_sweeps_and_still_releases_handles_and_side_tables() {
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        let keep = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(keep).fields[0] = Value::Int(41);
        let dead = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(dead).fields[0] = Value::Int(42);
        // A per-object side-table entry for the object that is about to die,
        // and one for the object that must survive.
        vm.property_attrs.insert((dead.0, "gone".to_string()), (true, false, false));
        vm.property_attrs.insert((keep.0, "kept".to_string()), (true, false, false));

        let mut f = frame_with_regs(vec![Value::Object(keep)]);
        f.args = vec![Value::Object(keep)];
        vm.frames.push(f);
        let stats = collect(&mut vm);

        assert!(!stats.compacted,
            "a heap this small must sweep, not pay for a relocation");
        assert_eq!(vm.heap.get(keep).fields[0], Value::Int(41),
            "the live object must be untouched by a sweep");
        assert!(vm.property_attrs.contains_key(&(keep.0, "kept".to_string())),
            "a live object keeps its own side-table entries");
        assert!(!vm.property_attrs.contains_key(&(dead.0, "gone".to_string())),
            "a swept cycle must drop the dead object's side-table entries");
    }

    #[test]
    fn maybe_collect_respects_the_budget() {
        let mut vm = Interpreter::new();
        vm.heap.set_collection_threshold_for_test(4);
        let shape = vm.object_shape();
        allocate_garbage(&mut vm, shape, 8);
        // Wrapper registry operations still require the collection test lock.
        let guard = GC_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let first = gc_maybe_collect(&mut vm, &[]).is_some();
        let second = gc_maybe_collect(&mut vm, &[]).is_none();
        drop(guard);
        assert!(first, "8 objects is past a budget of 4");
        assert!(second, "the budget must grow past the collected heap");
    }

    /// The object whose fields include `tag` as a string value.
    fn find_by_tag(vm: &Interpreter, tag: &str) -> Option<ObjectRef> {
        let want = Value::String(tag.to_string().into());
        (0..vm.heap.object_count())
            .map(ObjectRef)
            .find(|r| vm.heap.get(*r).fields.contains(&want))
    }

    /// The first `Value::Int` field of `r`.
    fn int_field(vm: &Interpreter, r: ObjectRef) -> Option<i32> {
        vm.heap.get(r)
            .fields
            .iter()
            .find_map(|f| match f {
                Value::Int(i) => Some(*i),
                _ => None,
            })
    }

    /// The first `Value::Object` field of `r`.
    fn obj_field(vm: &Interpreter, r: ObjectRef) -> Option<ObjectRef> {
        vm.heap.get(r)
            .fields
            .iter()
            .find_map(|f| match f {
                Value::Object(o) => Some(*o),
                _ => None,
            })
    }

    /// The array object holding exactly `n` object elements.
    fn find_array(vm: &Interpreter, n: usize) -> ObjectRef {
        (0..vm.heap.object_count())
            .map(ObjectRef)
            .find(|r| {
                let f = &vm.heap.get(*r).fields;
                f.len() == n && f.iter().all(|v| matches!(v, Value::Object(_)))
            })
            .unwrap_or_else(|| panic!("no array of {n} object elements"))
    }

    /// Soundness stress: a live set held through the global environment, an
    /// array's element slots and a prototype chain, collected over and over
    /// while garbage is allocated between passes. Every pass re-reads the live
    /// set by value, so a single freed or mis-remapped object fails the test.
    #[test]
    fn stress_live_set_survives_repeated_collections() {
        let mut vm = run_on(
            Interpreter::new(),
            "var leaf = {tag: 'leaf', v: 1};\
             var mid = Object.create(leaf); mid.tag = 'mid'; mid.v = 2;\
             var top = Object.create(mid); top.tag = 'top'; top.v = 3;\
             var arr = [];\
             for (var i = 0; i < 200; i++) { arr.push({v: i}); }\
             var deep = {tag: 'd1', next: {tag: 'd2', next: {tag: 'd3', v: 999}}};",
        );
        let shape = vm.object_shape();

        // Checked before any collection, so a failure below is the
        // collector's, not the program's.
        let check = |vm: &Interpreter, pass: &str| {
            let top = find_by_tag(vm, "top").unwrap_or_else(|| panic!("{pass}: top is gone"));
            let mid = proto_of(vm.heap.get(top)).unwrap_or_else(|| panic!("{pass}: top lost its proto"));
            let leaf =
                proto_of(vm.heap.get(mid)).unwrap_or_else(|| panic!("{pass}: mid lost its proto"));
            assert_eq!(int_field(vm, top), Some(3), "{pass}: top.v");
            assert_eq!(int_field(vm, mid), Some(2), "{pass}: mid.v");
            assert_eq!(int_field(vm, leaf), Some(1), "{pass}: leaf.v");

            let arr = find_array(vm, 200);
            for (k, f) in vm.heap.get(arr).fields.iter().enumerate() {
                let o = match f {
                    Value::Object(o) => *o,
                    ref other => panic!("{pass}: element {k} is {other:?}"),
                };
                assert_eq!(int_field(vm, o), Some(k as i32), "{pass}: element {k}");
            }

            let d1 = find_by_tag(vm, "d1").unwrap_or_else(|| panic!("{pass}: d1 is gone"));
            let d2 = obj_field(vm, d1).unwrap_or_else(|| panic!("{pass}: d1 lost its next"));
            let d3 = obj_field(vm, d2).unwrap_or_else(|| panic!("{pass}: d2 lost its next"));
            assert_eq!(int_field(vm, d3), Some(999), "{pass}: deep chain value");
        };
        check(&vm, "before");

        for pass in 0..5 {
            allocate_garbage(&mut vm, shape, 3000);
            let stats = collect(&mut vm);
            assert!(stats.compacted, "pass {pass} should have compacted");
            assert_eq!(stats.live, stats.objects_after, "only live objects may remain");
            check(&vm, &format!("pass {pass}"));
        }
    }

    #[test]
    fn real_program_garbage_is_reclaimed() {
        let mut vm = run_on(
            Interpreter::new(),
            "var keep = {a: 1, b: 2}; var dead = 0; \
             for (var i = 0; i < 2000; i++) { dead = {x: i}; }",
        );
        let before = vm.heap.object_count();
        assert!(before > 500, "the program should allocate: {before}");

        let stats = collect(&mut vm);
        assert!(stats.dead > 0, "the loop's objects must be garbage");
        assert!(
            stats.live < before / 2,
            "most of the heap must be garbage: live={} before={before}",
            stats.live
        );
        assert!(
            stats.objects_after < before,
            "the arena must shrink: {} -> {}",
            before,
            stats.objects_after
        );

        // `keep` is reachable from the global environment and must be intact,
        // with its fields, after the collection.
        let env = match vm.global_env {
            Some(Value::Object(o)) => o,
            ref other => panic!("no global environment: {other:?}"),
        };
        let found = vm.heap.get(env).fields.iter().any(|f| {
            matches!(f, Value::Object(o) if vm.heap.get(o.clone()).fields == vec![Value::Int(1), Value::Int(2)])
        });
        assert!(found, "the live global `keep` object must survive collection");
    }
}

/// Symbol coercion: the `+`/ToPrimitive/ToNumber lanes must THROW node's
/// TypeError and must never spell the engine's internal symbol id.
#[cfg(test)]
mod symbol_coercion_tests {
    use super::*;
    use crate::vm::interpreter::Interpreter;

    /// Parse, lower, verify and run `src`. A guest throw escapes as `Err`, so
    /// reaching the end means the program completed.
    fn run(src: &str) {
        let prog = crate::frontend::parse(src).expect("parse");
        let lowered = crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&prog)
            .expect("lower");
        crate::vm::verify_module(&lowered.module).expect("verify");
        let mut vm = Interpreter::new();
        vm.run(&lowered.module).expect("run");
    }

    #[test]
    fn addition_rejects_a_symbol_with_the_spec_text() {
        // ES §13.15.3: `+` applies ToString when either operand is a String
        // (§7.1.17 rejects a Symbol) and ToNumeric otherwise (§7.1.4 rejects
        // it). Both used to answer a string instead: the heap-free concat lane
        // cannot throw, so it rendered the internal id (`Symbol(1)`).
        let s = Value::Symbol(1);
        let empty = Value::String(String::new().into());
        assert_eq!(add(s.clone(), empty.clone()).unwrap_err(), SYMBOL_TO_STRING_ERROR);
        assert_eq!(add(empty, s.clone()).unwrap_err(), SYMBOL_TO_STRING_ERROR);
        assert_eq!(add(s.clone(), Value::Int(1)).unwrap_err(), SYMBOL_TO_NUMBER_ERROR);
        assert_eq!(add(Value::Int(1), s.clone()).unwrap_err(), SYMBOL_TO_NUMBER_ERROR);
        assert_eq!(add(s.clone(), s.clone()).unwrap_err(), SYMBOL_TO_NUMBER_ERROR);
        // A well-known symbol is rejected exactly like a local one.
        let it = Value::Symbol(crate::runtime::symbol::well_known_symbol("iterator").unwrap());
        assert_eq!(add(it, Value::String("x".into())).unwrap_err(), SYMBOL_TO_STRING_ERROR);
    }

    #[test]
    fn the_heap_free_renderer_never_prints_a_symbol_id() {
        // `render` is ToString and a Symbol has no ToString, so every caller
        // that could reach one throws first; this fallback must still never
        // expose engine identity (`Symbol(1)` / `Symbol(18446744073709551613)`).
        assert_eq!(render(&Value::Symbol(1)), "Symbol()");
        assert_eq!(render(&Value::Symbol(u64::MAX - 2)), "Symbol(Symbol.iterator)");
        assert_eq!(
            well_known_symbol_name(crate::runtime::symbol::well_known_symbol("iterator").unwrap()),
            Some("iterator")
        );
        assert_eq!(well_known_symbol_name(1), None);
        // The description-carrying spellings are untouched: `String(sym)` and
        // `sym.toString()` go through the registry, not this renderer.
        assert_eq!(render(&Value::String("Symbol(d)".into())), "Symbol(d)");
    }

    #[test]
    fn a_lone_surrogate_key_is_preserved_and_never_folded_onto_another_key() {
        // ECMAScript property keys are UTF-16 code-unit sequences. The shape
        // store spells them with an injective encoding (`utf16_key_storage_name`)
        // so `"\ud800"`, `"\udc00"` and `"\ufffd"` stay three distinct keys.
        let lone = Value::from_utf16_units(vec![0xd800]);
        assert!(matches!(&lone, Value::Utf16String(_)));
        let stored = prop_key(&lone).unwrap();
        let PropKey::Name(name) = stored else { panic!("lone surrogate must be a name key") };
        assert_eq!(key_storage_value(&name), lone);
        assert_eq!(to_prop_key(lone.clone()).unwrap(), lone);
        assert_eq!(canonical_index_of_key(&lone), None);
        // The replacement character is a DIFFERENT key, spelled as itself.
        let replacement = Value::String("\u{fffd}".into());
        assert_eq!(prop_key(&replacement).unwrap(), PropKey::Name("\u{fffd}".into()));
        assert_ne!(prop_key(&replacement).unwrap(), prop_key(&lone).unwrap());
        // A well-formed astral pair is an ordinary key: exact, both directions.
        let pair = Value::from_utf16_units(vec![0xd83d, 0xde00]);
        assert_eq!(to_prop_key(pair.clone()).unwrap(), Value::String("😀".into()));
        assert_eq!(prop_key(&pair).unwrap(), PropKey::Name("😀".into()));
        // An unpaired LOW surrogate is distinct from an unpaired high one.
        let low = Value::from_utf16_units(vec![0xdc00]);
        assert_ne!(prop_key(&low).unwrap(), prop_key(&lone).unwrap());
        assert_eq!(key_storage_value(&match prop_key(&low).unwrap(){PropKey::Name(n)=>n,_=>unreachable!()}), low);
        // Storage spelling is an exact round trip for well-formed units.
        assert_eq!(utf16_key_storage_name(&[0xd800, 0xdc00]).unwrap(), "\u{10000}");
        assert_eq!(utf16_key_storage_name(&[]).unwrap(), "");
        // Round-trip arbitrary mixes of lone surrogates, astral pairs and text.
        for units in [
            vec![0xd800],
            vec![0xdc00],
            vec![0xd800, 0xdc00],
            vec![0x61, 0xd800, 0x62, 0xdfff],
            vec![0x61, 0xd800, 0x62, 0xdfff],
            vec![0x61, 0x62],
        ] {
            let v = Value::from_utf16_units(units.clone());
            let PropKey::Name(stored) = prop_key(&v).unwrap() else { panic!() };
            assert_eq!(key_storage_value(&stored), v);
            let expected_units = units;
            match key_storage_units(&stored) {
                Some(got) => assert_eq!(got, expected_units),
                None => assert!(String::from_utf16(&expected_units).is_ok()),
            }
        }
    }

    #[test]
    fn a_guest_lone_surrogate_key_is_accepted_and_distinct() {
        run("var o = {}; o['\\ud800'] = 1; o['\\udc00'] = 2; o['\\ufffd'] = 3; \
             if (o['\\ud800'] !== 1 || o['\\udc00'] !== 2 || o['\\ufffd'] !== 3) { throw new Error('distinct lone-surrogate keys failed'); } \
             var k = Object.keys(o); \
             if (k.length !== 3 || k[0].length !== 1 || k[0].charCodeAt(0) !== 0xd800 || k[1].charCodeAt(0) !== 0xdc00 || k[2] !== '\\ufffd') { throw new Error('key enumeration failed: ' + JSON.stringify(k)); } \
             if (JSON.stringify(o) !== '{\"\\\\ud800\":1,\"\\\\udc00\":2,\"\\ufffd\":3}') { throw new Error('JSON.stringify failed: ' + JSON.stringify(o)); } \
             var m = new Map(); m.set('\\ud800', 1); \
             if (m.get('\\ud800') !== 1 || m.size !== 1) { throw new Error('Map lone-surrogate key regressed'); }");
    }

    #[test]
    fn a_guest_symbol_concatenation_is_caught_and_execution_continues() {
        // The abrupt completion must be a REAL guest TypeError (never a host
        // `Err` that terminates the process) and the program must survive it.
        run("var s = Symbol('d'); var seen = 0; var after = 0; \
             try { var bad = s + ''; } catch (e) { if (e.name === 'TypeError') { seen = 1; } } \
             try { var bad2 = '' + s; } catch (e) { if (e.name === 'TypeError') { after = 1; } } \
             if (seen !== 1) { throw new Error('sym + \"\" was not a caught TypeError'); } \
             if (after !== 1) { throw new Error('\"\" + sym was not a caught TypeError'); } \
             if (String(s) !== 'Symbol(d)') { throw new Error('String(sym) regressed'); }");
    }
}
