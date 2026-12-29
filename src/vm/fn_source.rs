//! `Function.prototype.toString` — ECMAScript [[SourceText]] retention.
//!
//! ES §20.2.4.6 answers a callable's **original source text**: the exact
//! characters the parser saw, whitespace and comments included. Nothing may
//! be reconstructed, pretty-printed or guessed — a wrong answer is worse than
//! no answer, because `fn.toString()` is observable and every implicit
//! conversion (`String(fn)`, `` `${fn}` ``, `fn + ""`, `[fn].join()`,
//! `print(fn)`) routes through it.
//!
//! Where the text lives: `BytecodeFunction` retains a compressed **line** map
//! (`src_map`) only — no spans, no source string. So the exact text is
//! carried beside the bytecode, in this table: a per-interpreter
//! (`EvalCache`) map from function id to the source slice the front end
//! recorded in the AST (`frontend::ast::SourceSpan::as_str`).
//!
//! Registration sites:
//!   * `ops_async::vm_construct_function_kind` — the `Function` /
//!     `GeneratorFunction` / `AsyncFunction` / `AsyncGeneratorFunction`
//!     constructors synthesize their source text (`function anonymous(a\n)
//!     {\nreturn a\n}`), so the text is exact by construction;
//!   * `vm::eval` — a runtime-compiled module's functions can carry text the
//!     lowerer recorded for them;
//!   * the driver, for a whole program (see `STATUS.md` in the fix report for
//!     the one-step patch that threads `LoweredModule::fn_sources`).
//!
//! Fail-closed: a function with no registered text answers the
//! implementation-defined **NativeFunction** form the spec allows
//! (`function name() { [native code] }`), never invented source. Every entry
//! is validated against the `BytecodeFunction` it was registered for, so a
//! stale entry (an arena swap that did not re-register) can never answer for
//! a different function.

use std::rc::Rc;

use super::bytecode::BytecodeFunction;
use super::interpreter::Interpreter;
use crate::runtime::value::{Heap, ObjectRef, Value};

/// One registered source text plus the fingerprint of the function it
/// describes.
#[derive(Clone)]
struct FnSource {
    text: Rc<str>,
    fp: u64,
}

/// Bounded, per-interpreter `fid → [[SourceText]]` table.
///
/// Indexed by function id, so a lookup is one `Vec` bounds check plus one
/// `u64` compare. Functions with no retained text hold `None` (the common
/// case until the lowerer publishes spans) and cost nothing.
pub struct FnSourceTable {
    entries: Vec<Option<FnSource>>,
}

impl Default for FnSourceTable {
    fn default() -> Self {
        Self::new()
    }
}

impl FnSourceTable {
    pub fn new() -> FnSourceTable {
        FnSourceTable { entries: Vec::new() }
    }

    /// Drop every entry. Used when the whole function arena is replaced.
    #[allow(dead_code)]
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Install the texts for an arena that is about to become current:
    /// `texts[i]` describes `funcs[i]`. Entries are validated against `funcs`,
    /// so a later arena swap can never answer with this arena's text.
    pub fn set(&mut self, texts: &[Option<Rc<str>>], funcs: &[BytecodeFunction]) {
        self.entries.clear();
        self.entries.resize(funcs.len(), None);
        self.fill(0, texts, funcs);
    }

    /// Register texts for functions APPENDED at `offset` by a runtime compile
    /// (`eval`, `Function`). Existing indices are untouched: merges only
    /// append, so every earlier `fid` keeps its meaning.
    pub fn extend(&mut self, offset: usize, texts: &[Option<Rc<str>>], funcs: &[BytecodeFunction]) {
        if self.entries.len() < funcs.len() {
            self.entries.resize(funcs.len(), None);
        }
        self.fill(offset, texts, funcs);
    }

    fn fill(&mut self, offset: usize, texts: &[Option<Rc<str>>], funcs: &[BytecodeFunction]) {
        for (i, text) in texts.iter().enumerate() {
            let Some(text) = text else { continue };
            let fid = offset.saturating_add(i);
            let Some(func) = funcs.get(fid) else { continue };
            let Some(slot) = self.entries.get_mut(fid) else { continue };
            *slot = Some(FnSource {
                text: text.clone(),
                fp: fn_fingerprint(func),
            });
        }
    }

    /// The retained source text for `fid`, but only when the entry still
    /// describes `func` — a mismatch means the arena moved under the table,
    /// and the caller falls back instead of answering with stale text.
    pub fn get(&self, fid: u32, func: &BytecodeFunction) -> Option<Rc<str>> {
        let entry = self.entries.get(fid as usize)?.as_ref()?;
        if entry.fp != fn_fingerprint(func) {
            return None;
        }
        Some(entry.text.clone())
    }

    /// Number of retained texts (diagnostics/tests).
    pub fn len(&self) -> usize {
        self.entries.iter().filter(|e| e.is_some()).count()
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn hash_bytes(h: &mut u64, bytes: &[u8]) {
    for b in bytes {
        *h ^= u64::from(*b);
        *h = h.wrapping_mul(FNV_PRIME);
    }
}

fn hash_u32(h: &mut u64, v: u32) {
    hash_bytes(h, &v.to_le_bytes());
}

/// Structural fingerprint of a compiled function.
///
/// Identity is needed because the table outlives a single arena install: a
/// host may run a second module through the same interpreter without
/// re-registering, and a stale entry must not answer for a different
/// function. The fingerprint covers everything that decides the function's
/// text — its metadata name, arity, register count, its constant pool VALUES
/// and its opcode sequence — in O(instructions) with a tiny constant, so a
/// `toString` on a normal function costs a few microseconds at most.
///
/// This is a validator, not a hash table key: a collision only means the
/// entry is accepted for a function whose text is very likely the same one
/// anyway (identical name, arity, constants and opcodes).
pub fn fn_fingerprint(func: &BytecodeFunction) -> u64 {
    let mut h = FNV_OFFSET;
    hash_bytes(&mut h, func.name.as_bytes());
    hash_u32(&mut h, func.param_count);
    hash_u32(&mut h, func.register_count);
    hash_u32(&mut h, func.blocks.len() as u32);
    if let Ok(bytes) = bincode::serialize(&func.constants) {
        hash_bytes(&mut h, &bytes);
    }
    for block in &func.blocks {
        hash_u32(&mut h, block.instrs.len() as u32);
        for instr in &block.instrs {
            hash_u32(&mut h, u32::from(instr.opcode() as u8));
        }
    }
    h
}

/// `function <name>() { [native code] }` — the implementation-defined
/// `NativeFunction` form ES §20.2.4.6 allows when no source text is
/// available. The name is omitted when it is not an IdentifierName (an
/// accessor's `get x`, an engine-internal spelling), exactly like
/// [`super::helpers::builtin_method_source`].
pub fn native_fn_text(name: Option<&str>) -> String {
    match name {
        Some(n) if is_identifier_name(n) => format!("function {n}() {{ [native code] }}"),
        _ => "function () { [native code] }".to_string(),
    }
}

fn is_identifier_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) => super::helpers::is_id_start(c) && chars.all(super::helpers::is_id_continue),
        None => false,
    }
}

/// The source-visible name of a compiled function, when it has one.
///
/// `BytecodeFunction::name` carries the encoded metadata prefix
/// (`«meta:…»`), the argument/`«gen»`/`«async»`/arrow/class markers and, for
/// a method, a `«home-method»`/`«class-member»` suffix. Only the display
/// name the front end recorded is source text.
pub fn source_visible_name(name: &str) -> Option<String> {
    if let Some((display, _len, _strict, _used)) = super::helpers::decode_fn_meta(name) {
        if is_identifier_name(&display) {
            return Some(display);
        }
        return None;
    }
    let mut rest = name;
    loop {
        let stripped = rest
            .strip_prefix("«gen»")
            .or_else(|| rest.strip_prefix("«async»"))
            .or_else(|| rest.strip_prefix(super::helpers::NO_PROTO_MARKER))
            .or_else(|| rest.strip_prefix(super::helpers::ARROW_MARKER));
        match stripped {
            Some(r) => rest = r,
            None => break,
        }
    }
    // Everything from the first marker is metadata, not part of the name.
    let bare = rest.split('«').next().unwrap_or(rest);
    if is_identifier_name(bare) {
        Some(bare.to_string())
    } else {
        None
    }
}

/// The `fid` of a plain guest closure heap object (`["fid","env", …]`).
///
/// The field NAMES decide, not the flags: `FLAG_CLOSURE` aliases the Proxy
/// brand (both `0x20`), and bound functions / proxies / ShadowRealm wrappers
/// carry a different two-slot prefix.
fn plain_closure_fid(heap: &Heap, obj: ObjectRef) -> Option<u32> {
    let h = crate::vm::helpers::heap_get(heap, obj).ok()?;
    let shape = heap.get_shape(h.shape_id)?;
    if shape.field_names.len() < 2 || shape.field_names[0] != "fid" || shape.field_names[1] != "env" {
        return None;
    }
    match h.fields.first() {
        Some(Value::Int(i)) if *i >= 0 => u32::try_from(*i).ok(),
        Some(Value::Float(f)) | Some(Value::Number(f))
            if f.is_finite() && *f >= 0.0 && f.fract() == 0.0 && *f <= f64::from(u32::MAX) =>
        {
            Some(*f as u32)
        }
        _ => None,
    }
}

/// The class object's own `name` field, read WITHOUT running guest code (a
/// data slot scan, never a property read: `toString` has no observable
/// property accesses).
fn class_own_name(heap: &Heap, obj: ObjectRef) -> Option<String> {
    let h = crate::vm::helpers::heap_get(heap, obj).ok()?;
    let shape = heap.get_shape(h.shape_id)?;
    let i = shape.field_names.iter().position(|n| n == "name")?;
    match h.fields.get(i) {
        Some(Value::String(s)) if is_identifier_name(s) => Some(s.to_string()),
        _ => None,
    }
}

/// The `fid` of the constructor function a class object carries in its
/// `«ctor»` slot (a field of the `"Class"` shape — see `ops_classes`).
///
/// Read as a raw data slot, never through a property read: `toString` must not
/// run guest code. `None` when the slot is not installed yet (a class still
/// mid-definition), holds a non-closure (a builtin superclass link, the
/// `extends null` sentinel) or the object is not a class at all.
fn class_ctor_fid(heap: &Heap, obj: ObjectRef) -> Option<u32> {
    let h = crate::vm::helpers::heap_get(heap, obj).ok()?;
    let shape = heap.get_shape(h.shape_id)?;
    let i = shape.field_names.iter().position(|n| n == "«ctor»")?;
    match h.fields.get(i) {
        Some(Value::Closure { func, .. }) => Some(*func as u32),
        Some(Value::Object(o)) => plain_closure_fid(heap, *o),
        _ => None,
    }
}

/// Is `text` a class definition's source text?
///
/// This is the invariant that makes the class-object lookup safe: the lowerer
/// registers the CLASS span at a class's constructor `fid` (the constructor
/// function's source range *is* the class, ES §15.7.14), so a class object may
/// only answer a retained entry that begins with the `class` keyword. Anything
/// else means the entry describes a different construct (a stale arena, a
/// future registration change), and the caller answers the spec's
/// NativeFunction form instead of somebody else's text.
fn looks_like_class_text(text: &str) -> bool {
    text.trim_start().starts_with("class")
}

/// Maximum Proxy nesting `toString` follows. A chain deeper than this is
/// pathological; the NativeFunction form is a sound answer for it.
const MAX_PROXY_DEPTH: u8 = 8;

impl Interpreter {
    /// `[[SourceText]]` for a callable value (ES §20.2.4.6).
    ///
    /// Ordering follows node/V8, which is the behavioural oracle here:
    ///   * a builtin answers `function <property name>() { [native code] }`;
    ///   * a guest function answers its exact source text when it is
    ///     retained, and the NativeFunction form otherwise;
    ///   * a bound function answers `function () { [native code] }`;
    ///   * a Proxy answers the NativeFunction form, and a REVOKED Proxy
    ///     throws (node: "Cannot perform 'get' on a proxy that has been
    ///     revoked");
    ///   * `%Function.prototype%` itself answers `function () { [native code] }`.
    ///
    /// Every non-callable answer is a `TypeError`.
    pub(crate) fn vm_function_source_text(&self, v: &Value) -> Result<String, String> {
        match v {
            Value::BuiltinMethod { method, .. } => Ok(super::helpers::builtin_method_source(method)),
            Value::Closure { func, .. } => Ok(self.vm_closure_source_text(*func as u32)),
            Value::Object(o) => self.vm_object_callable_source_text(*o, 0),
            _ => Err(
                "TypeError: Function.prototype.toString requires that 'this' be a Function".into(),
            ),
        }
    }

    /// Source text for a function id in the current arena.
    fn vm_closure_source_text(&self, fid: u32) -> String {
        if let Some(text) = self.vm_closure_source_text_opt(fid) {
            return text;
        }
        let name = self
            .module
            .as_ref()
            .and_then(|m| m.functions.get(fid as usize))
            .and_then(|f| source_visible_name(&f.name));
        native_fn_text(name.as_deref())
    }

    /// The RETAINED source text for a function id, or `None` when nothing is
    /// registered for it (or the registered entry no longer describes that
    /// function — see `fn_fingerprint`).
    fn vm_closure_source_text_opt(&self, fid: u32) -> Option<String> {
        let module = self.module.as_ref()?;
        let func = module.functions.get(fid as usize)?;
        self.eval_cache.fn_source(fid, func).map(|t| t.to_string())
    }

    /// The retained [[SourceText]] of a class OBJECT: the class text the
    /// lowerer registered at its constructor function's `fid` — the same entry
    /// `C.prototype.constructor.toString()` answers, because a class's
    /// constructor function has the class's own source range (ES §15.7.14).
    ///
    /// Accepted only when the entry really is a class definition's text
    /// ([`looks_like_class_text`]); a class object must never answer a
    /// method's text or a truncated body. `None` falls back to the spec's
    /// NativeFunction form at the call site.
    fn vm_class_source_text(&self, obj: ObjectRef) -> Option<String> {
        let fid = class_ctor_fid(&self.heap, obj)?;
        let text = self.vm_closure_source_text_opt(fid)?;
        if looks_like_class_text(&text) {
            Some(text)
        } else {
            None
        }
    }

    fn vm_object_callable_source_text(
        &self,
        obj: ObjectRef,
        depth: u8,
    ) -> Result<String, String> {
        // A bound function's [[SourceText]] does not exist; node answers the
        // anonymous NativeFunction form whatever the target is.
        if crate::vm::helpers::has_bound_function_fields(&self.heap, obj) {
            return Ok(native_fn_text(None));
        }
        let flags = crate::vm::helpers::heap_get(&self.heap, obj)
            .map(|h| h.flags)
            .unwrap_or(0);
        if flags & crate::runtime::object::PROXY_INSTANCE != 0 {
            // A revoked Proxy has a null [[ProxyTarget]]; node throws.
            let target = crate::vm::helpers::heap_get(&self.heap, obj)
                .ok()
                .and_then(|h| h.fields.first().cloned());
            return match target {
                Some(Value::Null) | Some(Value::Undefined) | None => Err(
                    "TypeError: Cannot perform 'get' on a proxy that has been revoked".into(),
                ),
                // V8 answers the NativeFunction form for a Proxy of a
                // function rather than echoing the target's text (verified
                // against node v22.24.0), so no target text is used here.
                Some(_) if depth < MAX_PROXY_DEPTH => Ok(native_fn_text(None)),
                Some(_) => Ok(native_fn_text(None)),
            };
        }
        if self.vm_is_function_prototype(obj) {
            return Ok(native_fn_text(None));
        }
        if let Some(fid) = plain_closure_fid(&self.heap, obj) {
            return Ok(self.vm_closure_source_text(fid));
        }
        // A class object is callable and its [[SourceText]] is the CLASS text
        // (ES §15.7.14: the constructor function's source range is the class).
        // The lowerer registers exactly that text at the constructor's `fid`,
        // so the class object and `C.prototype.constructor` answer the same
        // text. A class with no retained text — a builtin, or one lowered from
        // a source the front end could not attribute — keeps the spec's
        // NativeFunction form named after the class.
        if crate::vm::helpers::is_class(&self.heap, obj) {
            if let Some(text) = self.vm_class_source_text(obj) {
                return Ok(text);
            }
            return Ok(native_fn_text(class_own_name(&self.heap, obj).as_deref()));
        }
        if crate::vm::helpers::is_proxy_revoker(&self.heap, obj)
            || crate::vm::helpers::is_proxy_callable(&self.heap, obj)
        {
            return Ok(native_fn_text(None));
        }
        Err("TypeError: Function.prototype.toString requires that 'this' be a Function".into())
    }

    /// `print(fn)` / host rendering of a callable: the same text
    /// `Function.prototype.toString` answers, so a host print never shows a
    /// shape dump or an address for a function value.
    pub(crate) fn vm_render_print_arg(&self, v: &Value) -> String {
        match v {
            Value::Closure { .. } | Value::BuiltinMethod { .. } => {
                self.vm_function_source_text(v).unwrap_or_else(|_| self.render_val(v))
            }
            Value::Object(o)
                if crate::vm::helpers::is_closure(&self.heap, *o)
                    || crate::vm::helpers::is_class(&self.heap, *o)
                    || crate::vm::helpers::has_bound_function_fields(&self.heap, *o)
                    || crate::vm::helpers::is_proxy_callable(&self.heap, *o) =>
            {
                self.vm_function_source_text(v).unwrap_or_else(|_| self.render_val(v))
            }
            _ => self.render_val(v),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::bytecode::{Block, BytecodeFunction};

    fn func(name: &str, param_count: u32) -> BytecodeFunction {
        BytecodeFunction {
            name: name.to_string(),
            param_count,
            register_count: 1,
            constants: Vec::new(),
            blocks: vec![Block { instrs: Vec::new() }],
            handlers: Vec::new(),
            markers: Vec::new(),
            src_map: Vec::new(),
        }
    }

    #[test]
    fn table_answers_registered_text_and_rejects_stale_entries() {
        let f0 = func("«meta:1:f:0:0;»f", 0);
        let f1 = func("g", 1);
        let funcs = vec![f0.clone(), f1.clone()];
        let mut table = FnSourceTable::new();
        table.set(&[Some(Rc::from("function f(){}")), None], &funcs);
        assert_eq!(
            table.get(0, &f0).as_deref(),
            Some("function f(){}"),
            "a registered function answers its exact text"
        );
        assert!(table.get(1, &f1).is_none(), "an unregistered function falls back");
        assert!(table.get(9, &f1).is_none(), "out-of-range fid falls back");
        // A DIFFERENT function at fid 0 (arena swapped without re-registering)
        // must not inherit the old text.
        let other = func("«meta:1:f:0:0;»f", 1);
        assert!(
            table.get(0, &other).is_none(),
            "a fingerprint mismatch falls back instead of answering stale text"
        );
    }

    #[test]
    fn extend_registers_only_appended_functions() {
        let f0 = func("a", 0);
        let f1 = func("b", 0);
        let funcs = vec![f0.clone(), f1.clone()];
        let mut table = FnSourceTable::new();
        table.set(&[Some(Rc::from("function a(){}"))], &funcs[..1]);
        table.extend(1, &[Some(Rc::from("function b(){}"))], &funcs);
        assert_eq!(table.get(0, &f0).as_deref(), Some("function a(){}"));
        assert_eq!(table.get(1, &f1).as_deref(), Some("function b(){}"));
    }

    #[test]
    fn native_form_keeps_identifier_names_only() {
        assert_eq!(native_fn_text(Some("map")), "function map() { [native code] }");
        assert_eq!(native_fn_text(Some("get x")), "function () { [native code] }");
        assert_eq!(native_fn_text(Some("")), "function () { [native code] }");
        assert_eq!(native_fn_text(None), "function () { [native code] }");
    }

    #[test]
    fn source_visible_name_strips_metadata_and_markers() {
        assert_eq!(
            source_visible_name("«meta:1:f:0:0;»f"),
            Some("f".to_string()),
            "the encoded metadata prefix is not part of the name"
        );
        assert_eq!(
            source_visible_name(&format!("{}{}", crate::vm::helpers::ARROW_MARKER, "")),
            None,
            "an anonymous arrow has no source name"
        );
        assert_eq!(source_visible_name("«gen»g"), Some("g".to_string()));
        assert_eq!(
            source_visible_name("«home-method»m"),
            None,
            "an unencoded home-method name is metadata, not source"
        );
    }

    /// A class object may only answer a retained entry that really is a class
    /// definition's text — never a member's span, never a function's text.
    /// (The differential against node v22.24.0 pins the end-to-end answers;
    /// this pins the guard that makes the lookup fail-closed.)
    #[test]
    fn class_text_guard_accepts_only_class_definitions() {
        assert!(looks_like_class_text("class{}"));
        assert!(looks_like_class_text("class A{}"));
        assert!(looks_like_class_text("class A extends B{ m(){} }"));
        assert!(looks_like_class_text("class { static s() {} }"));
        assert!(looks_like_class_text("  class C {}"));
        assert!(
            !looks_like_class_text("constructor(x) { this.x = x; }"),
            "a class's own-constructor METHOD span must never answer for the class"
        );
        assert!(!looks_like_class_text("m() { return 1; }"));
        assert!(!looks_like_class_text("function f() {}"));
        assert!(!looks_like_class_text(""));
    }
}
