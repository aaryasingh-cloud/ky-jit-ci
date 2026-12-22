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

/// Function objects expose their own properties in spec order (node:
/// getOwnPropertyNames(f) === ["length", "name", "prototype"]).
pub(crate) fn order_fn_names(is_fn: bool, names: &mut Vec<String>) {
    if !is_fn {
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

/// `Some(plain)` when `n` is a string-keyed accessor slot name
/// (`«get»a`/`«set»a` → `"a"`). Symbol-keyed accessors (`«get»@@sym:…`) and
/// every other internal slot answer `None`.
pub(crate) fn accessor_slot_key(n: &str) -> Option<String> {
    for p in ["«get»", "«set»"] {
        if let Some(rest) = n.strip_prefix(p) {
            if !rest.is_empty() && !rest.starts_with("@@") {
                return Some(rest.to_string());
            }
        }
    }
    None
}

pub(crate) fn builtin_method_for(shape_name: &str, n: &str, recv: Value) -> Option<Value> {
    let bm = |method: String| Value::BuiltinMethod {
        receiver: Box::new(recv.clone()),
        method,
    };


    if let Some(typ)=shape_name.strip_prefix("Temporal.") {
        let typ=typ.strip_suffix("Prototype").unwrap_or(typ);
        if crate::runtime::temporal::prototype_field_kind(typ,n)==Some(false) {
            return Some(bm(format!("Temporal.{typ}.{n}")));
        }
    }

    if let Some(t) = shape_name.strip_prefix("Temporal.") {
        let t=t.strip_suffix("Prototype").unwrap_or(t);
        if crate::runtime::temporal::extension_method(t,n) {
            return Some(bm(format!("Temporal.{t}.{n}")));
        }
    }

    if let Some(typ) = shape_name.strip_prefix("Temporal.") {
        let typ = typ.strip_suffix("Prototype").unwrap_or(typ);

        if matches!(
            typ,
            "PlainDate" | "PlainTime" | "PlainDateTime" | "PlainYearMonth"
        ) && matches!(n, "until" | "since" | "equals")
        {
            return Some(bm(format!("Temporal.{typ}.{n}")));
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
            return Some(bm(format!("Temporal.{name}.{n}")));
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
        sn if n == &format!("@@symbol:{}", crate::vm::ops_iter::SYMBOL_ITERATOR) => {
            if crate::vm::helpers::is_typed_array_name(sn) {
                None // inherited from the materialized %TypedArray%.prototype
            } else {
                match sn {
                    "Array" | "ArrayPrototype" => Some(bm("ArrayProto.values".to_string())),
                    // `Map.prototype[Symbol.iterator] === Map.prototype.entries`
                    // (ES §24.2.3.7) but `Set.prototype[Symbol.iterator] ===
                    // Set.prototype.values` (§24.3.3.7) — a Set iterates its
                    // values, not `[v, v]` pairs.
                    "Generator" | "ArrayIterator" | "StringIterator"
                    | "TAIterator" => {
                        Some(bm("IteratorSelf".to_string()))
                    }
                    _ => None,
                }
            }
        }
        "Generator" if matches!(n, "next" | "throw" | "return") => {
            Some(bm(format!("Generator.{n}")))
        }
        "Promise" | "PromisePrototype" if matches!(n, "then" | "catch" | "finally") => {
            Some(bm(format!("Promise.{n}")))
        }
        "ArrayIterator" | "StringIterator" | "TAIterator" if n == "next" => {
            Some(bm(format!("{shape_name}.next")))
        }
        "Object" if n == "toString" => Some(bm("ObjectProto.toString".to_string())),
        // Date methods are now materialized on the shared Date prototype.
        // Do not bypass observable prototype overrides with virtual methods.
        // Object.prototype's other core methods (used by the test262
        // propertyHelper harness: hasOwnProperty / propertyIsEnumerable).
        "Object"
            if matches!(n, "hasOwnProperty" | "propertyIsEnumerable" | "isPrototypeOf" | "valueOf") =>
        {
            Some(bm(format!("ObjectProto.{n}")))
        }
        // Function.prototype: call/apply/bind (bind materialises a
        // BoundFunction object; see call_builtin "FunctionProto.bind").
        "FunctionPrototype" if matches!(n, "call" | "apply" | "bind" | "toString") => {
            Some(bm(format!("FunctionProto.{n}")))
        }
        // Heap-allocated closure objects (shape "Closure") answer
        // Function.prototype's call/apply/bind.
        "Closure" if matches!(n, "call" | "apply" | "bind") => {
            Some(bm(format!("FunctionProto.{n}")))
        }
        // Bound functions still answer call/apply (dispatch through the
        // bound target with the bound this/args).
        "BoundFunction" if matches!(n, "call" | "apply") => {
            Some(bm(format!("FunctionProto.{n}")))
        }
        // Array.prototype methods with sound VM implementations
        // (push/pop/shift/unshift/slice/join). map/filter/forEach take
        // callbacks and are deliberately NOT wired: their ops_arrays stubs
        // do not invoke the callback, so exposing them would answer wrongly.
        "Array" | "ArrayPrototype"
            if matches!(n, "push" | "pop" | "shift" | "unshift" | "slice" | "join" | "sort" | "indexOf" | "lastIndexOf" | "includes" | "at") =>
        {
            Some(bm(format!("Array.{n}")))
        }
        // `Array.prototype.values/keys/entries` (values === [Symbol.iterator]).
        "ArrayPrototype" if matches!(n, "values" | "keys" | "entries") => {
            Some(bm(format!("ArrayProto.{n}")))
        }
        // Error objects (shape name is an error constructor name).
        sn if crate::vm::helpers::is_error_ctor(sn) => {
            if n == "toString" {
                Some(bm("Error.toString".to_string()))
            } else if n == "constructor" {
                Some(Value::BuiltinMethod {
                    receiver: Box::new(Value::Null),
                    method: sn.to_string(),
                })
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
            Some(bm(format!("ObjectProto.{n}")))
        }
        _ => None,
    }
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

pub fn builtin_fn_name(method: &str) -> Option<String> {
if method=="DateProto.[Symbol.toPrimitive]"{return Some("[Symbol.toPrimitive]".into());}
if matches!(method, "PromiseInternal.resolve" | "PromiseInternal.reject") {
    return Some(String::new());
}
// The lowerer's `new:X` construction markers and internal «…» markers are
// never observable as function values.
if method.starts_with("new:") || method.starts_with('«') {
    return None;
}
if let Some((_, last)) = method.rsplit_once('.') {
    return (!last.is_empty()).then(|| last.to_string());
}
if matches!(
    method,
    "Math" | "JSON" | "Reflect" | "Atomics" | "Temporal" | "Intl"
) {
    return None;
}
Some(method.to_string())
}

/// The `length` property (arity) of a builtin function value. Only the
/// builtins test262 actually inspects are tabulated; an unknown builtin
/// answers `undefined` rather than a guessed arity.
// Native function metadata is currently virtual. Keep eligibility shared
// between descriptor reads, dispatch and deletion for migrated collections.
pub(crate) fn collection_function_metadata(method:&str)->Option<(String,u32)>{
    if !matches!(method,"MapIterator.next"|"SetIterator.next"|"Symbol.for"|"Symbol.keyFor"|"Array.forEach"|"Array.some"|"Array.every"|"Array.find"|"Array.findIndex"|"Array.findLast"|"Array.findLastIndex"|"Array.reduce"|"Array.reduceRight"|"Array.map"|"Array.filter"|"Array.flatMap"|"Array.concat"|"Array.from"|"Array.toString")
        && !method.starts_with("AsyncGenerator.") && !method.starts_with("DateProto.") && !method.starts_with("Date.") && !method.starts_with("TA.") && !method.starts_with("StringHTML.") && !method.starts_with("RE.get ") && !matches!(method,"RegExp.test"|"RegExp.exec"|"RegExp.toString"|"RegExp.compile") && !method.starts_with("Uint8Proto.") && !matches!(method,"Uint8Array.fromBase64"|"Uint8Array.fromHex") && method!="TAIterator.next" && !method.starts_with("DataView.") && !matches!(method,"ArrayBuffer.resize"|"SharedArrayBuffer.grow"|"ArrayBuffer.transfer"|"ArrayBuffer.transferToFixedLength"|"ArrayBuffer.transferToImmutable") && !["MapProto.","SetProto.","WeakMapProto.","WeakSetProto."].iter().any(|p|method.starts_with(p)){
        return None;
    }
    Some((builtin_fn_name(method)?,builtin_fn_length(method)? as u32))
}

// Only virtual Object functions with registered arity participate here.
fn object_function_metadata(method:&str)->bool{
    (method=="Object"||method.starts_with("Object."))&&builtin_fn_length(method).is_some()
}

pub fn builtin_fn_length(method: &str) -> Option<i32> {
    if matches!(method,"RegExp.test"|"RegExp.exec"){return Some(1);}
    if method=="RegExp.toString"{return Some(0);}
    if method=="RegExp.compile"{return Some(2);}
    if method=="Date"{return Some(7);}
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
    if method=="Array.toString"{return Some(0);}
    if method=="Array.splice"{return Some(2);}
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
    if matches!(method,"ArrayBuffer.resize"|"SharedArrayBuffer.grow"|"ArrayBuffer.transfer"|"ArrayBuffer.transferToFixedLength"|"ArrayBuffer.transferToImmutable"){return Some(1);}
    if let Some(m)=method.strip_prefix("DataView."){
        let write=m.starts_with("set");
        if m.strip_prefix(if write{"set"}else{"get"}).and_then(crate::runtime::buffer::ElemType::from_dataview_suffix).is_some(){return Some(if write{2}else{1});}
    }

let n: i32 = match method {
    // Error constructors (spec: message parameter only).
    "Error" | "TypeError" | "RangeError" | "SyntaxError" | "ReferenceError" | "EvalError"
    | "URIError" | "SuppressedError" => 1,
    "AggregateError" => 2,
    // Constructors.
    "Object" | "Array" | "Function" | "Symbol" | "BigInt" | "String" | "Number" | "Boolean"
    | "Map" | "Set" | "Promise" | "ArrayBuffer" | "SharedArrayBuffer" | "RegExp" | "Date" => 1,
    "WeakMap" | "WeakSet" => 0,
    "Proxy" | "Proxy.revocable" => 2,
    // Global functions.
    "eval" | "parseFloat" | "isNaN" | "isFinite" | "encodeURIComponent" | "decodeURIComponent"
    | "encodeURI" | "decodeURI" | "escape" | "unescape" | "print" => 1,
    "RegExp.escape" => 1,
    "parseInt" | "BigInt.asIntN" | "BigInt.asUintN" => 2,
    // Object statics.
    "Object.keys" | "Object.values" | "Object.entries" | "Object.getPrototypeOf"
    | "Object.getOwnPropertyNames" | "Object.getOwnPropertySymbols" | "Object.freeze" | "Object.seal" | "Object.preventExtensions"
    | "Object.isExtensible" | "Object.isSealed" | "Object.isFrozen" => 1,
    "Object.getOwnPropertyDescriptor" | "Object.assign" | "Object.setPrototypeOf"
    | "Object.create" | "Object.is" | "Object.defineProperties" => 2,
    "Object.defineProperty" => 3,
    "Reflect.getPrototypeOf"|"Reflect.isExtensible"|"Reflect.ownKeys"|"Reflect.preventExtensions"=>1,
    "Reflect.get"|"Reflect.getOwnPropertyDescriptor"|"Reflect.has"|"Reflect.deleteProperty"|"Reflect.setPrototypeOf"|"Reflect.construct"=>2,
    "Reflect.set"|"Reflect.defineProperty"|"Reflect.apply"=>3,

    // Array statics.
    "Array.isArray" | "Array.from" | "Array.of" => 1,
    "Array.indexOf" | "Array.lastIndexOf" | "Array.includes" | "Array.at" | "Array.sort" | "Array.forEach" | "Array.some" | "Array.every" | "Array.find" | "Array.findIndex" | "Array.findLast" | "Array.findLastIndex" | "Array.reduce" | "Array.reduceRight" | "Array.map" | "Array.filter" | "Array.flatMap" | "Array.concat" => 1,
    // Math (variadic ones report their fixed arity, as in node).
    "Math.abs" | "Math.acos" | "Math.acosh" | "Math.asin" | "Math.asinh" | "Math.atan"
    | "Math.atanh" | "Math.cbrt" | "Math.ceil" | "Math.clz32" | "Math.cos" | "Math.cosh"
    | "Math.exp" | "Math.expm1" | "Math.floor" | "Math.fround" | "Math.f16round" | "Math.log" | "Math.log1p"
    | "Math.log2" | "Math.log10" | "Math.round" | "Math.sign" | "Math.sin" | "Math.sinh"
    | "Math.sqrt" | "Math.tan" | "Math.tanh" | "Math.trunc" => 1,
    "Math.atan2" | "Math.hypot" | "Math.imul" | "Math.max" | "Math.min" | "Math.pow" => 2,
    "Math.random" => 0,
    "String.valueOf" | "Number.valueOf" | "Boolean.valueOf" | "Symbol.valueOf" | "Symbol.toString" | "String.toString" => 0,
    "Symbol.toPrimitive" => 1,
    // JSON.
    "JSON.parse" => 2,
    "JSON.stringify" => 3,
    // Promise statics, prototype methods and resolving functions.
    "Promise.reject" | "Promise.resolve" | "Promise.all" | "Promise.race"
    | "Promise.allSettled" | "Promise.any" | "Promise.catch" | "Promise.finally"
    | "PromiseInternal.resolve" | "PromiseInternal.reject" => 1,
    "Promise.then" => 2,
    "Promise.withResolvers" => 0,
    "AsyncGenerator.next" | "AsyncGenerator.return" | "AsyncGenerator.throw" => 1,
    // Function.prototype.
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
    "MapIterator.next" | "SetIterator.next" | "MapProto.get size" | "SetProto.get size" => 0,
    "MapProto.forEach" | "SetProto.forEach" => 1,
    "MapProto.set" | "WeakMapProto.set" | "MapProto.getOrInsert" | "WeakMapProto.getOrInsert" | "MapProto.getOrInsertComputed" | "WeakMapProto.getOrInsertComputed" => 2,
    "WeakMapProto.get" | "WeakMapProto.has" | "WeakMapProto.delete" | "WeakSetProto.add" | "WeakSetProto.has" | "WeakSetProto.delete" => 1,
    "MapProto.get" | "MapProto.has" | "MapProto.delete" | "SetProto.add" | "SetProto.has"
    | "SetProto.delete" => 1,
    "MapProto.clear" | "SetProto.clear" | "MapProto.keys" | "MapProto.values"
    | "MapProto.entries" | "SetProto.keys" | "SetProto.values" | "SetProto.entries" => 0,
    // String statics.
    "String.fromCharCode" | "String.fromCodePoint" | "String.raw" => 1,
    _ => return None,
};
Some(n)
}

impl Interpreter {
    /// Allocate an ordinary object with the empty base shape and Object.prototype as proto.
    /// Contract `new_object rd`: alloc yes (safepoint), no reentrancy.
    pub fn vm_new_object(&mut self) -> Result<Value, String> {
        let shape = self.object_shape();
        let obj = self.heap.allocate(shape, 0);
        // Set prototype to Object.prototype
        let proto = self.object_prototype();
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
                h.fields[0] = Value::String(message.to_string());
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

    /// `get_prop rd, ro, rk`: own field → prototype chain → undefined.
    /// Arrays: integer index reads the backing store, "length" reads the
    /// length; holes and OOB fall through to the prototype chain. Strings:
    /// integer index reads a code unit, "length" the UTF-16 length.
    pub(crate) fn object_static_key(name:&str)->bool{
        matches!(name,"keys"|"getPrototypeOf"|"defineProperty"|"getOwnPropertyDescriptor"|"create"|"getOwnPropertyNames"|"getOwnPropertySymbols"|"assign"|"setPrototypeOf"|"freeze"|"is"|"entries"|"values"|"seal"|"preventExtensions"|"isExtensible"|"isSealed"|"isFrozen")
    }
    // Materialize just the Object constructor's implemented static methods.
    // Native call identity remains unchanged; canonical heap properties hold
    // their mutable descriptors and are traced by the VM's existing GC.
    pub(crate) fn object_static_properties(&mut self)->Result<ObjectRef,String>{
        if let Some(o)=self.object_static_storage{return Ok(o);}
        let names=["keys","getPrototypeOf","defineProperty","getOwnPropertyDescriptor","create","getOwnPropertyNames","getOwnPropertySymbols","assign","setPrototypeOf","freeze","is","entries","values","seal","preventExtensions","isExtensible","isSealed","isFrozen"];
        let Value::Object(o)=self.vm_new_object()? else{unreachable!()};
        crate::vm::helpers::set_proto_link(heap_get_mut(&mut self.heap,o)?,None);
        for n in names{
            self.shape_transition_add(o,n,Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("Object.{n}")})?;
            self.property_attrs.insert((o.0,n.into()),(true,false,true));
        }
        self.object_static_storage=Some(o);
        Ok(o)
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
    pub(crate) fn native_static_storage(&mut self,obj:&Value,key:&PropKey)->Result<Option<ObjectRef>,String>{
        let Value::BuiltinMethod{method,..}=obj else{return Ok(None);};
        let PropKey::Name(key)=key else{return Ok(None);};
        let regexp=matches!(method.as_str(),"RegExp.exec"|"RegExp.test");
        if !Self::temporal_static_key(method,key)
            && !(regexp && matches!(key.as_str(),"name"|"length")){return Ok(None);}
        if let Some(o)=self.native_static_objects.get(method){return Ok(Some(*o));}
        let names=if regexp {vec!["length".to_string(),"name".to_string()]}
            else{["from","compare","fromEpochMilliseconds","fromEpochNanoseconds","prototype"]
                .into_iter().filter(|k|Self::temporal_static_key(method,k))
                .map(str::to_owned).collect::<Vec<_>>()};
        let shape=self.heap.create_shape("Object".into(),names.clone(),
            vec![crate::vm::helpers::dynamic_field_type();names.len()],
            0,crate::ir::types::ElemKind::PackedObject);
        let o=self.heap.try_allocate(shape,names.len())?;
        for (i,k) in names.iter().enumerate(){
            let value=if regexp{
                if k=="length"{Value::Int(1)}else{Value::String(builtin_fn_name(method).ok_or("missing native name")?)}
            }else if k=="prototype"{Value::Object(self.builtin_proto_for(method))}
                else{Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("{method}.{k}")}};
            heap_get_mut(&mut self.heap,o)?.fields[i]=value;
            self.property_attrs.insert((o.0,k.clone()),if regexp{(false,false,true)}
                else if k=="prototype"{(false,false,false)}else{(true,false,true)});
        }
        self.native_static_objects.insert(method.clone(),o);
        Ok(Some(o))
    }
    pub fn vm_get_prop(&mut self, obj: Value, key: Value) -> Result<Value, String> {
        let key = prop_key(&key)?;
        if let Some(o)=self.native_static_storage(&obj,&key)?{return self.get_prop_object(o,&key);}
        match &obj {
            Value::Object(o) => self.get_prop_object(*o, &key),
            Value::Utf16String(units)=>match &key{
                PropKey::Name(n) if crate::runtime::annex_b_strings::HTML_METHODS.contains(&n.as_str())=>
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("StringHTML.{n}")}),
                PropKey::Name(n) if n=="length"=>Ok(Value::Int(units.len() as i32)),
                PropKey::Index(i)=>Ok(if *i>=0{
                    units.get(*i as usize).map(|u|match String::from_utf16(&[*u]){
                        Ok(s)=>Value::String(s),Err(_)=>Value::Utf16String(vec![*u])
                    }).unwrap_or(Value::Undefined)
                }else{Value::Undefined}),
                PropKey::Name(n) if matches!(n.as_str(),"toString"|"valueOf"|"charAt"|"charCodeAt"|"codePointAt"|"at"|"indexOf"|"lastIndexOf"|"slice"|"substring"|"isWellFormed"|"toWellFormed")=>
                    Ok(Value::BuiltinMethod{receiver:Box::new(obj.clone()),method:format!("String.{n}")}),
                _=>Ok(Value::Undefined)
            },
            Value::String(s) => match &key {
                PropKey::Name(n) if crate::runtime::annex_b_strings::HTML_METHODS.contains(&n.as_str())=>
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("StringHTML.{n}")}),
                PropKey::Index(i) => {
                    if *i >= 0 {
                        Ok(s.encode_utf16().nth(*i as usize).map(|u|match String::from_utf16(&[u]){
                            Ok(s)=>Value::String(s),Err(_)=>Value::Utf16String(vec![u])
                        }).unwrap_or(Value::Undefined))
                    } else {
                        Ok(Value::Undefined)
                    }
                }
                PropKey::Name(n) if n == "length" => {
                    Ok(Value::Int(s.encode_utf16().count() as i32))
                }
                // String.prototype methods on a primitive receiver: answer
                // with a BuiltinMethod bound to the string itself, dispatched
                // by `ops_async::call_builtin` (same pattern as Generator /
                // Promise / iterator shapes in get_prop_object).
                PropKey::Name(n)
                    if matches!(
                        n.as_str(),
                        "charAt" | "charCodeAt" | "codePointAt" | "at" | "indexOf" | "lastIndexOf" | "slice" | "substring" | "toString" | "valueOf" | "isWellFormed" | "toWellFormed"
                    ) =>
                {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(obj.clone()),
                        method: format!("String.{n}"),
                    })
                }
                // `"ab"[Symbol.iterator]` — a string iterator over the chars.
                PropKey::Name(n)
                    if n == &format!("@@symbol:{}", crate::vm::ops_iter::SYMBOL_ITERATOR) =>
                {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(obj.clone()),
                        method: "StringProto.values".to_string(),
                    })
                }
                _ => Ok(Value::Undefined),
            },
            Value::Int(i) => match &key {
                PropKey::Name(n) if n == "toString" => {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(obj.clone()),
                        method: "Number.toString".to_string(),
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
                PropKey::Name(n) if n == "valueOf" => {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(obj.clone()),
                        method: "Number.valueOf".to_string(),
                    })
                }
                _ => Ok(Value::Undefined),
            },
            Value::Symbol(id)=>match &key{
                PropKey::Name(n) if n=="valueOf"=>Ok(Value::BuiltinMethod{receiver:Box::new(obj.clone()),method:"Symbol.valueOf".into()}),
                PropKey::Name(n) if n==&format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap())=>Ok(Value::BuiltinMethod{receiver:Box::new(obj.clone()),method:"Symbol.toPrimitive".into()}),
                PropKey::Name(n) if n=="toString"=>Ok(Value::BuiltinMethod{receiver:Box::new(obj.clone()),method:"Symbol.toString".into()}),
                PropKey::Name(n) if n=="description"=>Ok(self.symbol_registry.description(*id)
                    .map(Value::from_utf16_units).unwrap_or(Value::Undefined)),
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
            Value::Null | Value::Undefined => {
                Err(format!("TypeError: get_prop of {obj:?}: cannot read property of null/undefined"))
            }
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
                            if n=="name"{return Ok(Value::String(String::new()));}
                            if n=="length"{return Ok(Value::Int(0));}
                        }
                        return Ok(Value::Undefined);
                    }
                    if let Some((native_name,native_length))=
                        crate::runtime::temporal::function_metadata(method).or_else(|| {
                            Some((builtin_fn_name(method)?, builtin_fn_length(method)? as _))
                        })
                    {
                        if n=="name" {return Ok(Value::String(native_name));}
                        if n=="length" {return Ok(Value::Number(native_length as f64));}
                    }
                }
                match (method.as_str(), &key) {
                ("Proxy",PropKey::Name(n)) if n=="revocable"=>{
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Proxy.revocable".into()})
                }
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
                ("Array",PropKey::Name(n)) if n=="from"=>{
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Array.from".into()})
                }
                ("Array",PropKey::Name(n)) if n=="of"=>{
                    Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Array.of".into()})
                }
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
                        "keys" | "getPrototypeOf" | "defineProperty" | "getOwnPropertyDescriptor"
                            | "create" | "getOwnPropertyNames" | "getOwnPropertySymbols" | "assign" | "setPrototypeOf" | "freeze"
                            | "is" | "entries" | "values" | "seal" | "preventExtensions"
                            | "isExtensible" | "isSealed" | "isFrozen"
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
                            | "sin" | "sinh" | "sqrt" | "tan" | "tanh" | "trunc"
                    ) =>
                {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(Value::Null),
                        method: format!("Math.{n}"),
                    })
                }
                ("JSON", PropKey::Name(n)) if matches!(n.as_str(), "stringify" | "parse") => {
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
                            || matches!(m,"TypedArray"|"AsyncGeneratorFunction") || crate::vm::helpers::is_typed_array_name(m) || m.starts_with("Temporal.")) =>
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
                // `name` / `length` on any builtin FUNCTION value (a
                // constructor or a dotted method). The test262 harness reads
                // `ExpectedError.name` in `assert.throws`, so a missing `name`
                // turns every expected-throw failure into an unreadable
                // "Expected a undefined" message. Namespace objects (Math,
                // JSON, Reflect) are not functions and answer undefined.
                (_, PropKey::Name(n)) if n == "name" => Ok(match builtin_fn_name(method) {
                    Some(nm) => Value::String(nm),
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
                _ => Ok(Value::Undefined),
                }
            },
            // A user closure answers Function.prototype's call/apply/bind
            // with itself as the receiver.
            Value::Closure { .. } => match &key {
                PropKey::Name(n) if matches!(n.as_str(), "call" | "apply" | "bind") => {
                    Ok(Value::BuiltinMethod {
                        receiver: Box::new(obj.clone()),
                        method: format!("FunctionProto.{n}"),
                    })
                }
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
        let methods=["constructor","toString","valueOf","hasOwnProperty","isPrototypeOf","propertyIsEnumerable"];
        let shape=self.heap.create_shape("Object".into(),methods.iter().map(|m|m.to_string()).collect(),
            vec![crate::vm::helpers::dynamic_field_type();methods.len()],0,crate::vm::helpers::object_elem_kind());
        let h=self.heap.get_mut(obj);
        h.shape_id=shape;
        h.fields=methods.iter().map(|m|Value::BuiltinMethod{receiver:Box::new(Value::Null),method:if *m=="constructor"{"Object".into()}else{format!("ObjectProto.{m}")}}).collect();
        for m in methods{self.property_attrs.insert((obj.0,m.into()),(true,false,true));}
        obj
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
            // Borrowed, not cloned: this walks the prototype chain on every
            // property-read miss, and `Shape::clone` allocates per hop.
            if let Some(shape) = self.heap.get_shape(heap_get(&self.heap, c)?.shape_id) {
                if shape.field_names.iter().any(|f| f == n) {
                    return Ok(true);
                }
            }
            cur = proto_of(heap_get(&self.heap, c)?);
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
        crate::runtime::string::string_exotic_descriptor(v,&crate::vm::helpers::prop_key_name(key))
    }

    pub(crate) fn is_module_namespace(&self,o:ObjectRef)->bool{
        heap_get(&self.heap,o).ok().and_then(|h|self.heap.get_shape(h.shape_id)).is_some_and(|s|s.name=="ModuleNamespace")
    }

    // Namespace fields contain traced binding records, never copied export
    // values. The only ordinary own field is @@toStringTag.
    pub(crate) fn module_namespace_value(&mut self,o:ObjectRef,key:&PropKey)->Result<Option<Value>,String>{
        let name=crate::vm::helpers::prop_key_name(key);
        let h=heap_get(&self.heap,o)?;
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

    fn get_prop_object(&mut self, mut cur: ObjectRef, key: &PropKey) -> Result<Value, String> {
        let original=cur;
        // Private names never resolve to `undefined`: a receiver whose whole
        // prototype chain lacks the key fails the brand check with a
        // TypeError (spec PrivateGet). The chain is still walked because the
        // VM installs private *methods* on the class prototype under the
        // non-enumerable `«m»` prefix.
        let private_key = matches!(key, PropKey::Name(n) if crate::vm::helpers::is_private_key(n));
        loop {
            let (shape_id, flags, nfields) = {
                let h = heap_get(&self.heap, cur)?;
                (h.shape_id, obj_flags(&self.heap, cur)?, h.fields.len())
            };
            if self.is_module_namespace(cur){return Ok(self.module_namespace_value(cur,key)?.unwrap_or(Value::Undefined));}
            if let Some(d)=self.string_exotic_own(cur,key){return Ok(d.value.unwrap_or(Value::Undefined));}
            // TypedArray element / length / byteLength / constructor reads.
            if let Some(sn) = crate::vm::helpers::shape_name_of(&self.heap, cur) {
                if let Some(v)=self.vm_buffer_property(cur,key)?{return Ok(v);}
                if crate::vm::helpers::is_typed_array_name(&sn) {
                    if let Some(d)=self.heap.array_named_property(cur,&crate::vm::helpers::prop_key_name(key)){
                        if d.accessor()&&!matches!(d.get,Some(Value::Undefined)|None){return Err("TypeError: named typed array getter requires callback dispatch".into());}
                        return Ok(d.value.clone().unwrap_or(Value::Undefined));
                    }
                    if let Some(v)=self.ta_prop(&sn,cur,key,flags,nfields)?{return Ok(v);}
                }
            }
            if flags & crate::vm::helpers::FLAG_ARRAY != 0 {
                if let Some(d)=self.heap.array_named_property(cur,&crate::vm::helpers::prop_key_name(key)){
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
                        let v = heap_get(&self.heap, cur)?.fields[i as usize].clone();
                        if !matches!(v, Value::TdzSentinel) {
                            return Ok(v);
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
                if let Some(idx) = shape.field_names.iter().position(|f| f == n) {
                    if shape.name == "Arguments" {
                        if let Some(v) = self.heap.mapped_argument_value(cur, n) { return Ok(v); }
                    }
                    let v = heap_get(&self.heap, cur)?.fields[idx].clone();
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
                    let v = heap_get(&self.heap, cur)?.fields[idx].clone();
                    return Ok(v);
                }
                // Builtin method table for special shapes (shared with
                // the accessor-dispatch walk below). A user override
                // installed further up the chain (e.g. a reassigned
                // `Array.prototype[Symbol.iterator]`) wins: the chain is
                // still walked so the own field is found there. A deletion
                // (`delete Array.prototype[Symbol.iterator]`) suppresses
                // the fast path too, so the read resolves to `undefined`.
                let overridden = self.chain_has_own_field(cur, n)?;
                let deleted = self.chain_has_deleted_prop(cur, n);
                if !overridden && !deleted {
                    if let Some(b) = builtin_method_for(&shape.name, n, Value::Object(cur)) {
                        return Ok(b);
                    }
                }
            }
            let next = proto_of(heap_get(&self.heap, cur)?);
            match next {
                Some(p) => cur = p,
                None => {
                    if private_key {
                        let PropKey::Name(n) = key else { unreachable!() };
                        return Err(format!(
                            "TypeError: Cannot read private member {n} from an object whose class did not declare it"
                        ));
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
        let key = prop_key(&key)?;
        let PropKey::Name(n) = &key else {
            return Err(format!(
                "TypeError: define_field of non-string key {key:?}"
            ));
        };
        let Value::Object(o) = &obj else {
            return Err(format!(
                "TypeError: define_field of {obj:?}: cannot add a private field to a non-object"
            ));
        };
        let o = *o;
        // Already present (a re-initialization, e.g. a derived class running
        // the same field twice): overwrite in place, never duplicate the slot.
        // The shape is only read to find the slot index, so borrow it —
        // cloning it allocates on every field define.
        let shape_id = heap_get(&self.heap, o)?.shape_id;
        let slot = self
            .heap
            .get_shape(shape_id)
            .and_then(|s| s.field_names.iter().position(|f| f == n));
        if let Some(idx) = slot {
            heap_get_mut(&mut self.heap, o)?.fields[idx] = val;
            return Ok(());
        }
        self.shape_transition_add(o, n, val)
    }

    /// `set_prop rd, ro, rk, rv`: own write with shape transition when the key
    /// is new; arrays route integer keys to the backing store and "length" to
    /// a resize. Result: Bool (strict-mode success). Returns Err (TypeError)
    /// on null/undefined receivers.
    pub fn vm_set_prop(&mut self, obj: Value, key: Value, val: Value) -> Result<bool, String> {
        let key = prop_key(&key)?;
        if let Some(o)=self.native_static_storage(&obj,&key)?{return self.set_prop_object(o,&key,val);}
        if let Value::BuiltinMethod{method,..}=&obj{
            let n=crate::vm::helpers::prop_key_name(&key);
            if method=="Date"&&n=="prototype"{
                if self.cur_strict(){return Err("TypeError: read-only Date.prototype".into());}
                return Ok(false);
            }
            if method=="Object" && Self::object_static_key(&n){
                let o=self.object_static_properties()?;
                return self.set_prop_object(o,&key,val);
            }
            if crate::vm::helpers::is_typed_array_name(method)&&n=="BYTES_PER_ELEMENT"{
                if self.cur_strict(){return Err("TypeError: read-only intrinsic property".into());}
                return Ok(false);
            }
            if ((method.starts_with("Reflect.") && builtin_fn_length(method).is_some())||object_function_metadata(method)) &&
                matches!(n.as_str(),"name"|"length") &&
                !self.temporal_builtin_deleted.contains(&(method.clone(),n)){
                if self.cur_strict(){return Err("TypeError: read-only intrinsic property".into());}
                return Ok(false);
            }
        }
        match &obj {
            Value::Object(o) => self.set_prop_object(*o, &key, val),
            Value::Null | Value::Undefined => Err(format!(
                "TypeError: set_prop of {obj:?}: cannot set property of null/undefined"
            )),
            _ => Ok(true), // sloppy-mode primitive write: silently ignored
        }
    }

    pub(crate) fn set_prop_object(&mut self, o: ObjectRef, key: &PropKey, val: Value) -> Result<bool, String> {
        if self.is_module_namespace(o){
            if self.cur_strict(){return Err("TypeError: module namespace is read-only".into());}
            return Ok(false);
        }
        if self.string_exotic_own(o,key).is_some(){
            if self.cur_strict(){return Err("TypeError: read-only string exotic property".into());}
            return Ok(false);
        }
        if let Some(sn)=crate::vm::helpers::shape_name_of(&self.heap,o).filter(|s|crate::vm::helpers::is_typed_array_name(s)){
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
        let flags = obj_flags(&self.heap, o)?;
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
        // An array-index key on an ordinary object IS the canonical string
        // key: `o[1] = v` writes the own property "1" (ES §10.4.2.1), and a
        // negative index is the string "-1". Arrays consumed `Index` above,
        // against their backing store.
        let key = PropKey::Name(crate::vm::helpers::prop_key_name(key));
        // Private names are own-only (spec PrivateSet): write in place when the
        // receiver carries the key, otherwise fail the brand check with a
        // TypeError. A shape transition here would silently install the field
        // on a foreign object, which is a wrong answer, not a fallback.
        if let PropKey::Name(n) = &key {
            if crate::vm::helpers::is_private_key(n) {
                // Borrowed, not cloned: only the slot index is needed.
                let shape_id = heap_get(&self.heap, o)?.shape_id;
                let slot = self
                    .heap
                    .get_shape(shape_id)
                    .and_then(|s| s.field_names.iter().position(|f| f == n));
                if let Some(idx) = slot {
                    heap_get_mut(&mut self.heap, o)?.fields[idx] = val;
                    return Ok(true);
                }
                return Err(format!(
                    "TypeError: Cannot write private member {n} to an object whose class did not declare it"
                ));
            }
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
        let key = match &key {
            PropKey::Name(n) if n.starts_with("«sf»") => {
                let plain = n.strip_prefix("«sf»").unwrap().to_string();
                define_attrs = (true, true, true);
                attr_name = Some(plain.clone());
                engine_define = true;
                PropKey::Name(plain)
            }
            PropKey::Name(n) if n.starts_with("«nc»") => {
                let plain = n.strip_prefix("«nc»").unwrap().to_string();
                define_attrs = (false, false, false);
                attr_name = Some(plain.clone());
                engine_define = true;
                PropKey::Name(plain)
            }
            PropKey::Name(n) if n.starts_with("«nw»") => {
                let plain = n.strip_prefix("«nw»").unwrap().to_string();
                define_attrs = (false, false, true);
                attr_name = Some(plain.clone());
                engine_define = true;
                PropKey::Name(plain)
            }
            PropKey::Name(n) if n.starts_with("«m»") => {
                // "«m»" is 3 Unicode chars but 6 bytes in UTF-8; use char-based slicing.
                let plain: String = n.chars().skip(3).collect();
                define_attrs = (true, false, true);
                attr_name = Some(plain.clone());
                engine_define = true;
                PropKey::Name(plain)
            }
            PropKey::Name(n) => {
                // `«cget»`/`«cset»` are 3-char prefixes but 7 bytes in UTF-8:
                // match on the whole prefix and rebuild the storage slot.
                if let Some(rest) = n.strip_prefix("«cget»") {
                    define_attrs = (true, false, true);
                    attr_name = Some(rest.to_string());
                    engine_define = true;
                    PropKey::Name(format!("«get»{rest}"))
                } else if let Some(rest) = n.strip_prefix("«cset»") {
                    define_attrs = (true, false, true);
                    attr_name = Some(rest.to_string());
                    engine_define = true;
                    PropKey::Name(format!("«set»{rest}"))
                } else {
                    key.clone()
                }
            }
            other => other.clone(),
        };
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
            let PropKey::Name(n)=&key else {unreachable!()};
            let exists=self.heap.get_shape(heap_get(&self.heap,o)?.shape_id)
                .is_some_and(|s|s.field_names.iter().any(|f| f==n));
            if !exists {return Err("TypeError: cannot add property to non-extensible object".into());}
        }
        if engine_define {
            if let Some(n) = &attr_name {
                if let Some(&(w, e, c)) = self.property_attrs.get(&(o.0, n.clone())) {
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
        if let PropKey::Name(n) = &key {
            if !engine_define
                && matches!(
                    self.property_attrs.get(&(o.0, n.clone())).copied(),
                    Some((false, _, _))
                )
            {
                if self.cur_strict() {
                    return Err(format!(
                        "TypeError: Cannot assign to read only property '{n}' of object"
                    ));
                }
                return Ok(false);
            }
        }
        // Own named property: write in place or transition the shape.
        //
        // The shape is only READ here — to find the slot index for `n` — so
        // it is borrowed, never cloned. `Shape::clone` allocates the `name`
        // String plus the `field_names`/`field_types` Vecs, and this runs on
        // EVERY property write (a top-level loop writing a global pays it
        // per iteration). Resolve the index while the borrow is alive, then
        // take the mutable borrow for the store.
        let shape_id = heap_get(&self.heap, o)?.shape_id;
        if let PropKey::Name(n) = &key {
            let slot = self
                .heap
                .get_shape(shape_id)
                .and_then(|s| s.field_names.iter().position(|f| f == n));
            if let Some(idx) = slot {
                if self.heap.arguments_map(o).is_some() { self.heap.set_mapped_argument_value(o, n, &val); }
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
        if let PropKey::Name(n) = &key {
            self.shape_transition_add(o, n, val)?;
            return Ok(true);
        }
        // Unreachable: `key` was normalized to a Name above.
        self.shape_transition_add(o, &crate::vm::helpers::prop_key_name(&key), val)?;
        Ok(true)
    }

    /// Shape transition: add one field (new shape id, extended field list),
    /// then store `val` in the new slot.
    ///
    /// This is the ONLY place a shape descriptor is cloned, and it runs only
    /// when the key is genuinely new (a write to an existing field never gets
    /// here). The field Vecs are MOVED out of that one clone instead of being
    /// cloned a second time, and the parent's `name` comes along so the
    /// "Class" preservation below needs no second lookup.
    pub fn shape_transition_add(&mut self, o: ObjectRef, name: &str, val: Value) -> Result<(), String> {
        let (old_id, flags, elem_kind, old_name, mut names, mut types) = {
            let h = heap_get(&self.heap, o)?;
            let s = self
                .heap
                .get_shape(h.shape_id)
                .ok_or_else(|| format!("shape {} not found", h.shape_id))?
                .clone();
            (
                s.id,
                obj_flags(&self.heap, o)?,
                s.elem_kind,
                s.name,
                s.field_names,
                s.field_types,
            )
        };
        let _ = old_id;
        if types.len()!=names.len() {types=vec![crate::vm::helpers::dynamic_field_type();names.len()];}
        names.push(name.to_string());
        types.push(crate::vm::helpers::dynamic_field_type());
        // Preserve the "Class" shape name across transitions: several ops
        // (instanceof, New, class-prototype reads) identify class objects by
        // shape name, and a transition must not hide that.
        let new_name = if matches!(old_name.as_str(), "Class" | "Arguments" | "Generator" | "AsyncGenerator" | "Promise") || Self::integrity_native_brand(&old_name) {
            old_name
        } else {
            format!("shape+{}", name)
        };
        let new_id = self.heap.create_shape(
            new_name,
            names,
            types,
            flags,
            elem_kind,
        );
        let h = heap_get_mut(&mut self.heap, o)?;
        h.shape_id = new_id;
        h.fields.push(val);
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
        self.property_attrs.get(&(o.0,"length".into())).map_or(true,|a|a.0)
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
        let (w,e,c)=self.property_attrs.get(&(o.0,key.into())).copied().unwrap_or((true,true,true));
        if let Some(pair)=self.heap.indexed_accessor(o,i){
            return Ok(Some(PropertyDesc{get:Some(pair.get.clone()),set:Some(pair.set.clone()),
                enumerable:Some(e),configurable:Some(c),..Default::default()}));
        }
        let Some(v)=h.fields.get(i).filter(|v|!matches!(v,Value::TdzSentinel)) else{return Ok(None);};
        Ok(Some(PropertyDesc{value:Some(v.clone()),writable:Some(w),enumerable:Some(e),configurable:Some(c),..Default::default()}))
    }

    fn apply_dense_array_length(&mut self,o:ObjectRef,d:&crate::runtime::object::PropertyDesc)->Result<bool,String>{
        use crate::runtime::object::{property_compatible,mark_indexed_descriptors};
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

    pub fn vm_del_prop(&mut self, obj: Value, key: Value) -> Result<bool, String> {
        let key = prop_key(&key)?;
        if let Some(o)=self.native_static_storage(&obj,&key)?{
            return self.vm_del_prop(Value::Object(o),Value::String(crate::vm::helpers::prop_key_name(&key)));
        }
        if matches!(&obj,Value::BuiltinMethod{method,..} if method=="Object") &&
            Self::object_static_key(&crate::vm::helpers::prop_key_name(&key)){
            let o=self.object_static_properties()?;
            return self.vm_del_prop(Value::Object(o),Value::String(crate::vm::helpers::prop_key_name(&key)));
        }

        if let Value::BuiltinMethod{method,..}=&obj {
            if method=="Date"&&matches!(&key,PropKey::Name(n) if n=="prototype"){return Ok(false);}
            if crate::vm::helpers::is_typed_array_name(method)&&matches!(&key,PropKey::Name(n) if n=="BYTES_PER_ELEMENT"){return Ok(false);}
            if crate::runtime::temporal::function_metadata(method).is_some() || collection_function_metadata(method).is_some() ||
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
                let o = *o;
                let name=crate::vm::helpers::prop_key_name(&key);
                if self.is_module_namespace(o){
                    return Ok(!self.heap.get_shape(heap_get(&self.heap,o)?.shape_id).is_some_and(|s|s.field_names.contains(&name)));
                }
                if self.string_exotic_own(o,&key).is_some(){return Ok(false);}
                if crate::vm::helpers::shape_name_of(&self.heap,o).is_some_and(|s|crate::vm::helpers::is_typed_array_name(&s)){
                    if let Some(n)=crate::runtime::property_key::canonical_numeric_index(&name){
                        return Ok(crate::runtime::property_key::valid_integer_index(n,self.ta_length(o)).is_none());
                    }
                }
                if let Some(d)=self.heap.array_named_property(o,&name){
                    if d.configurable==Some(false){return Ok(false);}
                    self.heap.remove_array_named_property(o,&name);
                    return Ok(true);
                }

                if self.property_attrs.get(&(o.0,name.clone())).is_some_and(|&(_,_,c)|!c){return Ok(false);}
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
                            let h = heap_get_mut(&mut self.heap, o)?;
                            if (i as usize) < h.fields.len() {
                                h.fields[i as usize] = Value::TdzSentinel;
                                self.property_attrs.remove(&(o.0,i.to_string()));
                                self.heap.remove_indexed_accessor(o,i as usize);
                            }
                        }
                        return Ok(true);
                    }
                }
                // An array-index key on an ordinary object IS the canonical
                // string key (`delete o[1]` deletes the own property "1").
                let key = PropKey::Name(crate::vm::helpers::prop_key_name(&key));
                let PropKey::Name(n) = &key else {
                    return Ok(true);
                };
                let shape_id = heap_get(&self.heap, o)?.shape_id;
                // The shape is only READ here (slot scan + shape name), so
                // borrow it: `del_shape_field` and `create_shape` need
                // `&mut self.heap` and cannot run under the borrow.
                let (slots, shape_name) = match self.heap.get_shape(shape_id) {
                    Some(shape) => {
                        // An accessor lives in the `«get»<n>`/`«set»<n>` storage
                        // slots, so `delete o.x` must remove those (both, when the
                        // property has a getter AND a setter) — otherwise the
                        // property survives and `isConfigurable` (which deletes and
                        // re-checks) reports a configurable accessor as
                        // non-configurable.
                        let mut slots: Vec<String> = Vec::new();
                        for pfx in [GETTER_PREFIX, SETTER_PREFIX] {
                            if shape.field_names.iter().any(|f| slot_matches(f, pfx, n)) {
                                slots.push(format!("{pfx}{n}"));
                            }
                        }
                        (slots, Some(shape.name.clone()))
                    }
                    None => (Vec::new(), None),
                };
                if !slots.is_empty() {
                    for s in &slots {
                        self.del_shape_field(o, s)?;
                    }
                    // The plain name's recorded attributes go too.
                    self.property_attrs.remove(&(o.0, n.clone()));
                }
                let current_shape_id = heap_get(&self.heap, o)?.shape_id;
                if let Some(s) = self.heap.get_shape(current_shape_id).cloned() {
                    let elem_kind = s.elem_kind;
                    if let Some(idx) = s.field_names.iter().position(|f| f == n) {
                        let mut names = s.field_names;
                        let mut types = s.field_types;
                        if types.len()!=names.len() {types=vec![crate::vm::helpers::dynamic_field_type();names.len()];}
                        names.remove(idx);
                        types.remove(idx);
                        let new_id = self.heap.create_shape(
                            if matches!(s.name.as_str(),"Arguments"|"Generator"|"AsyncGenerator"|"Promise") || Self::integrity_native_brand(&s.name) { s.name } else { format!("shape-{n}") },
                            names,
                            types,
                            obj_flags(&self.heap, o)?,
                            elem_kind,
                        );
                        let h = heap_get_mut(&mut self.heap, o)?;
                        h.shape_id = new_id;
                        h.fields.remove(idx);
                        // Drop the recorded attributes for the deleted key.
                        self.property_attrs.remove(&(o.0, n.clone()));
                    }
                }
                self.heap.unmap_argument(o, n);
                // Record the deletion when the key is one the builtin
                // fast path (`builtin_method_for`) would re-serve from
                // this shape — e.g. `delete Array.prototype
                // [Symbol.iterator]`. Without this the fast path
                // re-materialises the builtin on the next read; with it,
                // `get_prop_object` suppresses the fast path and the read
                // returns `undefined`, matching node.
                if let Some(sn) = shape_name {
                    if crate::vm::ops_objects::builtin_method_for(&sn, n, Value::Object(o)).is_some() {
                        self.deleted_builtin_props.insert((o.0, n.clone()));
                    }
                }
                Ok(true)
            }
            Value::Null | Value::Undefined => Err(format!(
                "TypeError: del_prop of {obj:?}"
            )),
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
    fn vm_has_prop_walk<const DISPATCH:bool>(&mut self,obj:Value,key:&Value)->Result<Result<bool,ObjectRef>,String>{
        let normalized_key = prop_key(key)?;
        if let Some(o)=self.native_static_storage(&obj,&normalized_key)?{
            // Recursive lookup takes a guest Value, not the converted PropKey.
            return self.vm_has_prop_walk::<DISPATCH>(Value::Object(o),&key_value(&normalized_key));
        }
        // An array-index key is the canonical string key for ordinary
        // objects (`1 in {1: 1}` → true), and a string that is a canonical
        // array index reads an array's backing store.
        let key = PropKey::Name(crate::vm::helpers::prop_key_name(&normalized_key));
        match &obj {
            Value::Object(o) => {
                let mut cur = *o;
                loop {
                    let (shape_id, flags, nfields) = {
                        let h = heap_get(&self.heap, cur)?;
                        if DISPATCH && h.flags&crate::runtime::object::PROXY_INSTANCE!=0{return Ok(Err(cur));}
                        (h.shape_id, obj_flags(&self.heap, cur)?, h.fields.len())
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
                                    let v = heap_get(&self.heap, cur)?.fields[i as usize].clone();
                                    if !matches!(v, Value::TdzSentinel) {
                                        return Ok(Ok(true));
                                    }
                                }
                            }
                        }
                    }
                    // Borrowed, not cloned: `in` only looks for the slot.
                    if let (PropKey::Name(n), Some(shape)) =
                        (&key, self.heap.get_shape(shape_id))
                    {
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
                        Some(p) => cur = p,
                        None => return Ok(Ok(false)),
                    }
                }
            }
            Value::Null | Value::Undefined => Err(format!(
                "TypeError: has_prop of {obj:?}"
            )),
            _ => Ok(Ok(false)),
        }
    }

    /// `get_proto rd, ro` — [[GetPrototypeOf]]: Object or Null.
    pub fn vm_get_proto(&mut self, obj: Value) -> Result<Value, String> {
        match &obj {
            Value::Object(o) => Ok(match proto_of(heap_get(&self.heap, *o)?) {
                Some(p) => Value::Object(p),
                None => Value::Null,
            }),
            Value::Null | Value::Undefined => {
                Err(format!("TypeError: get_proto of {obj:?}"))
            }
            _ => Ok(Value::Null), // primitives: wrapper prototype (skeleton: null)
        }
    }

    /// `set_proto ro, rp` — [[SetPrototypeOf]]; proto must be Object or Null.
    pub fn vm_set_proto(&mut self, obj: Value, proto: Value) -> Result<(), String> {
        match (&obj, &proto) {
            (Value::Object(o), Value::Object(p)) => {
                let h=heap_get(&self.heap,*o)?;
                if proto_of(h)==Some(*p) {return Ok(());}
                if !crate::runtime::object::is_extensible(h) {return Err("TypeError: non-extensible object prototype".into());}
                if !crate::runtime::object::ordinary_proto_change_is_acyclic(&self.heap, *o, Some(*p)) {
                    return Err("TypeError: cyclic prototype value".into());
                }
                set_proto_link(heap_get_mut(&mut self.heap, *o)?, Some(*p));
                Ok(())
            }
            (Value::Object(o), Value::Null) => {
                let h=heap_get(&self.heap,*o)?;
                if proto_of(h).is_none() {return Ok(());}
                if !crate::runtime::object::is_extensible(h) {return Err("TypeError: non-extensible object prototype".into());}
                set_proto_link(heap_get_mut(&mut self.heap, *o)?, None);
                Ok(())
            }
            (Value::Object(_), other) => {
                Err(format!("TypeError: set_proto to non-object {other:?}"))
            }
            (Value::Null | Value::Undefined, _) => {
                Err(format!("TypeError: set_proto of {obj:?}"))
            }
            _ => Ok(()), // primitive receiver: no-op (sloppy),
        }
    }

    /// `Object.getOwnPropertyDescriptor(obj, prop)` — returns a property
    /// descriptor object or undefined. Guard recipe: GuardNotNull → GuardShape
    /// → GuardOwnProperty → LoadDescriptor.
    pub(crate) fn vm_has_own_prop(
        &mut self, obj: Value, key: Value
    ) -> Result<bool, String> {
        let desc = self.vm_object_get_own_property_descriptor(obj, key)?;
        Ok(!matches!(desc, Value::Undefined))
    }

    pub(crate) fn vm_prop_is_enumerable(
        &mut self, obj: Value, key: Value
    ) -> Result<bool, String> {
        let desc = self.vm_object_get_own_property_descriptor(obj, key)?;
        if matches!(desc, Value::Undefined) {
            return Ok(false);
        }
        let value = self.vm_get_prop(desc, Value::String("enumerable".into()))?;
        Ok(matches!(value, Value::Bool(true)))
    }

    pub fn vm_object_get_own_property_descriptor(
        &mut self,
        obj: Value,
        prop: Value,
    ) -> Result<Value, String> {
        let key = prop_key(&prop)?;
        if let Some(o)=self.native_static_storage(&obj,&key)?{
            return self.vm_object_get_own_property_descriptor(Value::Object(o),
                Value::String(crate::vm::helpers::prop_key_name(&key)));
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
                    return self.vm_object_get_own_property_descriptor(Value::Object(o),Value::String(k.clone()));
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
                        .or_else(|| {
                            if !method.starts_with("Object.") && !method.starts_with("Reflect.") && method!="Object" && !matches!(method.as_str(),"Proxy"|"Proxy.revocable") {return None;}
                            Some((builtin_fn_name(method)?,builtin_fn_length(method)? as u32))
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
                        h.fields[0]=if k=="name" {Value::String(native_name)} else {Value::Number(native_length as f64)};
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
                    // Temporal prototype owns non-enumerable native accessors
                    // and methods even when the bytecode VM stores them virtually.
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
                    // Accessor slots first: a `«get»<n>`/`«set»<n>` pair is an
                    // accessor property even when no plain data field `n`
                    // exists (class accessors install only the slots).
                    let getter_name = format!("«get»{n}");
                    let setter_name = format!("«set»{n}");
                    let gi = shape.field_names.iter().position(|f| *f == getter_name);
                    let si = shape.field_names.iter().position(|f| *f == setter_name);
                    if gi.is_some() || si.is_some() {
                        let getter = match gi {
                            Some(i) => h_get_field(&self.heap, o, i)?,
                            None => Value::Undefined,
                        };
                        let setter = match si {
                            Some(i) => h_get_field(&self.heap, o, i)?,
                            None => Value::Undefined,
                        };
                        let desc_shape = self.heap.create_shape(
                            "PropertyDescriptor".into(),
                            vec![
                                "get".into(),
                                "set".into(),
                                "enumerable".into(),
                                "configurable".into(),
                            ],
                            vec![crate::vm::helpers::dynamic_field_type(); 4],
                            0,
                            crate::ir::types::ElemKind::PackedObject,
                        );
                        let desc_obj = self.heap.allocate(desc_shape, 4);
                        {
                            // Enumerability: a class accessor records
                            // {enumerable: false} (the `«cget»` marker), an
                            // object-literal accessor records nothing and is
                            // enumerable, and `Object.defineProperty` records
                            // its descriptor's flags.
                            let enumerable = self
                                .property_attrs
                                .get(&(o.0, n.clone()))
                                .map(|a| a.1)
                                .unwrap_or(true);
                            let configurable = self
                                .property_attrs
                                .get(&(o.0, n.clone()))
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
                    if let Some(idx) = shape.field_names.iter().position(|f| f == n) {
                        let h = heap_get(&self.heap, o)?;
                        let value = if shape.name == "Arguments" {
                            self.heap.mapped_argument_value(o, n).unwrap_or_else(|| h.fields[idx].clone())
                        } else { h.fields[idx].clone() };
                        // Attributes: methods (the lowerer's `«m»` marker) are
                        // recorded non-enumerable.
                        let attrs = self
                            .property_attrs
                            .get(&(o.0, n.clone()))
                            .copied()
                            .unwrap_or((true, true, true));
                        // Build descriptor object: { value, writable, enumerable, configurable }
                        let desc_shape = self.heap.create_shape(
                            "PropertyDescriptor".into(),
                            vec!["value".into(), "writable".into(), "enumerable".into(), "configurable".into()],
                            vec![crate::vm::helpers::dynamic_field_type(); 4],
                            0,
                            crate::ir::types::ElemKind::PackedObject,
                        );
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
            Value::Null | Value::Undefined => Err(format!(
                "TypeError: Object.getOwnPropertyDescriptor of {obj:?}"
            )),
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
        let boxed=matches!(sh.name.as_str(),"StringObj"|"NumberObj"|"BooleanObj"|"SymbolObj");
        if (sh.flags!=0 && !closure) || h.fields.len()!=sh.field_names.len()
            || !(closure || boxed || Self::integrity_native_brand(&sh.name) || sh.name=="Object" || sh.name=="Arguments" || sh.name.starts_with("shape+") || sh.name.starts_with("shape-") || sh.name=="PropertyDescriptor")
            || self.builtin_protos.values().any(|r|*r==o) {
            return Err("TypeError: integrity operation requires exotic object dispatch".into());
        }
        let mut keys:Vec<(String,bool)>=Vec::new();
        for slot in &sh.field_names {
            if closure && matches!(slot.as_str(),"fid"|"env"){continue;}
            let (key,accessor)=if let Some(k)=slot.strip_prefix("«get»").or_else(||slot.strip_prefix("«set»")) {
                (k,true)
            } else if let Some(k)=slot.strip_prefix("«m»") {(k,false)}
            else if slot.starts_with('«') || crate::vm::helpers::is_private_key(slot) {continue;}
            else {(slot.as_str(),false)};
            if let Some((_,a))=keys.iter_mut().find(|(k,_)|k==key) {*a|=accessor;}
            else {keys.push((key.into(),accessor));}
        }
        Ok(keys)
    }

    pub(crate) fn vm_object_integrity(&mut self,obj:Value,op:&str)->Result<Value,String>{
        use crate::runtime::object::{is_extensible,prevent_extensions};
        let o=match &obj {
            Value::Object(o) if crate::vm::helpers::bigint_digits(&self.heap,&obj).is_none()=>*o,
            Value::BuiltinMethod{..}|Value::Closure{..}=>return match op {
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
        // The currently supported TypedArrays have fixed inline lengths.
        // PreventExtensions does not enumerate or rewrite element slots.
        // Do not use ordinary seal/freeze for integer-indexed elements.
        if crate::vm::helpers::shape_name_of(&self.heap,o).is_some_and(|s|crate::vm::helpers::is_typed_array_name(&s)){
            if op=="preventExtensions"{
                prevent_extensions(heap_get_mut(&mut self.heap,o)?);
                return Ok(obj);
            }
            if self.ta_length(o)==0{
                let keys:Vec<_>=self.heap.array_named(o).unwrap_or_default().to_vec();
                if matches!(op,"isSealed"|"isFrozen"){
                    let frozen=op=="isFrozen";
                    return Ok(Value::Bool(!extensible && keys.iter().all(|(_,d)|d.configurable==Some(false)&&(!frozen||d.accessor()||d.writable==Some(false)))));
                }
                if matches!(op,"seal"|"freeze"){
                    prevent_extensions(heap_get_mut(&mut self.heap,o)?);
                    for (key,mut d) in keys{
                        d.configurable=Some(false);
                        if op=="freeze"&&!d.accessor(){d.writable=Some(false);}
                        self.heap.set_array_named_property(o,key,d);
                    }
                    return Ok(obj);
                }
            }
        }
        let keys=self.ordinary_integrity_keys(o)?;
        match op {
            "isSealed"|"isFrozen"=>{
                let frozen=op=="isFrozen";
                Ok(Value::Bool(!extensible && keys.iter().all(|(k,accessor)|{
                    if let Some(d)=self.heap.array_named_property(o,k){
                        return d.configurable==Some(false) && (!frozen || d.accessor() || d.writable==Some(false));
                    }
                    let default=if k=="length" && crate::vm::helpers::is_array(&self.heap,o){(true,false,false)}else{(true,true,true)};
                    let (w,_,c)=self.property_attrs.get(&(o.0,k.clone())).copied().unwrap_or(default);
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
        let h = heap_get(&self.heap,*o)?;
        let sh = self.heap.get_shape(h.shape_id).ok_or("missing target shape")?;
        // Do not interpret dense elements, internal slots or virtual
        // intrinsic properties as ordinary shape fields.
        let dense=sh.name=="Array" && sh.field_names.is_empty() && !key.starts_with('«') && !crate::vm::helpers::is_private_key(&key);
        if !dense && !crate::vm::helpers::is_typed_array_name(&sh.name) && (sh.flags != 0 || h.fields.len()!=sh.field_names.len()
            || !(sh.name=="Object" || sh.name=="Arguments" || Self::integrity_native_brand(&sh.name) || typed_array_prototype_shape(&sh.name) || matches!(sh.name.as_str(),"StringObj"|"NumberObj"|"BooleanObj"|"SymbolObj") || sh.name.starts_with("shape+") || sh.name.starts_with("shape-"))
            || key.starts_with('«') || key.starts_with('#')) {
            return Ok(None);
        }
        if self.builtin_protos.values().any(|p|p==o) && builtin_method_for(&sh.name,&key,obj.clone()).is_some() {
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
                        if matches!(&v,Value::BuiltinMethod{method,..} if builtin_fn_name(method).is_some())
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
        let obj=Value::Object(o);
        let o=&o;
        let key=key.to_string();
        if let Some(old)=self.string_exotic_own(*o,&PropKey::Name(key.clone())){
            return Ok(Some(property_compatible(false,d,Some(&old),|a,b|crate::vm::helpers::same_value_heap(&self.heap,a,b))));
        }
        let h=heap_get(&self.heap,*o)?;
        let sh=self.heap.get_shape(h.shape_id).ok_or("missing target shape")?;
        let dense=sh.name=="Array" && sh.field_names.is_empty() && !key.starts_with('«') && !crate::vm::helpers::is_private_key(&key);
        if dense {return Ok(Some(self.apply_dense_array_descriptor(*o,&key,d)?));}
        if crate::vm::helpers::is_typed_array_name(&sh.name){
            let sn=sh.name.clone();
            if let Some(n)=crate::runtime::property_key::canonical_numeric_index(&key){
                let Some(i)=crate::runtime::property_key::valid_integer_index(n,self.ta_length(*o)) else{return Ok(Some(false));};
                if d.accessor()||d.configurable==Some(false)||d.enumerable==Some(false)||d.writable==Some(false){return Ok(Some(false));}
                if let Some(v)=&d.value{self.ta_set_elem(&sn,*o,i,v.clone())?;}
                return Ok(Some(true));
            }
            return Ok(Some(self.apply_array_named_descriptor(*o,&key,d)?));
        }
        let closure_metadata=sh.flags==crate::vm::helpers::FLAG_CLOSURE && !matches!(key.as_str(),"fid"|"env");
        if (sh.flags!=0 && !closure_metadata) || h.fields.len()!=sh.field_names.len() ||
            !(closure_metadata||sh.name=="FunctionPrototype"||sh.name=="Object"||Self::integrity_native_brand(&sh.name)||matches!(sh.name.as_str(),"Arguments"|"Generator"|"AsyncGenerator"|"Promise"|"AsyncGeneratorPrototype"|"AsyncGeneratorFunctionPrototype"|"AsyncIteratorPrototype")||typed_array_prototype_shape(&sh.name)||matches!(sh.name.as_str(),"StringObj"|"NumberObj"|"BooleanObj"|"SymbolObj")||sh.name.starts_with("shape+")||sh.name.starts_with("shape-")||sh.name=="PropertyDescriptor")
            || key.starts_with('«') || key.starts_with('#') {return Ok(None);}
        if sh.name!="FunctionPrototype" && self.builtin_protos.values().any(|p|p==o) && builtin_method_for(&sh.name,&key,obj.clone()).is_some(){return Ok(None);}


        let h=heap_get(&self.heap,*o)?;
        let sh=self.heap.get_shape(h.shape_id).ok_or("missing target shape")?;
        let getter=format!("«get»{key}");
        let setter=format!("«set»{key}");
        let method=format!("«m»{key}");
        let pos=|k:&str|sh.field_names.iter().position(|n|n==k);
        let (di,gi,si)=(pos(&key).or_else(||pos(&method)),pos(&getter),pos(&setter));
        let (w,e,c)=self.property_attrs.get(&(o.0,key.clone())).copied().unwrap_or((true,true,true));
        let old=if gi.is_some()||si.is_some(){
            Some(PropertyDesc{enumerable:Some(e),configurable:Some(c),
                get:Some(gi.map(|i|h.fields[i].clone()).unwrap_or(Value::Undefined)),
                set:Some(si.map(|i|h.fields[i].clone()).unwrap_or(Value::Undefined)),..Default::default()})
        }else{di.map(|i|PropertyDesc{enumerable:Some(e),configurable:Some(c),writable:Some(w),value:Some(if sh.name=="Arguments" { self.heap.mapped_argument_value(*o,&key).unwrap_or_else(||h.fields[i].clone()) } else {h.fields[i].clone()}),..Default::default()})};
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
                    if let Some(v)=&d.value { self.heap.set_mapped_argument_value(*o,&key,v); }
                    if d.writable==Some(false) { self.heap.unmap_argument(*o,&key); }
                }
                self.property_attrs.insert((o.0,key),attrs);
                return Ok(Some(true));
            }
        }
        // Preserve the creation position across descriptor-kind changes.
        let mut shape=sh.clone();
        let mut fields=h.fields.clone();
        if shape.field_types.len()!=shape.field_names.len() {
            shape.field_types=vec![crate::vm::helpers::dynamic_field_type();shape.field_names.len()];
        }
        let mut indices:Vec<_>=[pos(&key),pos(&method),gi,si].into_iter().flatten().collect();
        indices.sort_unstable();indices.dedup();
        let insert=indices.first().copied().unwrap_or(fields.len());
        for i in indices.into_iter().rev() {shape.field_names.remove(i);shape.field_types.remove(i);fields.remove(i);}
        let slots=if next.accessor() {
            vec![(getter,next.get.unwrap_or(Value::Undefined)),(setter,next.set.unwrap_or(Value::Undefined))]
        } else {vec![(key.clone(),next.value.unwrap_or(Value::Undefined))]};
        for (offset,(name,val)) in slots.into_iter().enumerate() {
            let i=insert+offset;shape.field_names.insert(i,name);shape.field_types.insert(i,crate::vm::helpers::dynamic_field_type());fields.insert(i,val);
        }
        let sid=self.heap.create_shape(shape.name,shape.field_names,shape.field_types,shape.flags,shape.elem_kind);
        let h=heap_get_mut(&mut self.heap,*o)?;
        h.shape_id=sid;h.fields=fields;
        if self.heap.arguments_map(*o).is_some() {
            if let Some(v)=&d.value { self.heap.set_mapped_argument_value(*o,&key,v); }
            if d.accessor() || d.writable==Some(false) { self.heap.unmap_argument(*o,&key); }
        }
        self.property_attrs.insert((o.0,key),attrs);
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
            Value::Null | Value::Undefined => Err(format!(
                "TypeError: Object.defineProperty of {obj:?}"
            )),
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
    pub(crate) fn own_string_names(
        &self,
        o: ObjectRef,
        enumerable_only: bool,
    ) -> Result<Vec<String>, String> {
        let shape_id = heap_get(&self.heap, o)?.shape_id;
        let shape = self
            .heap
            .get_shape(shape_id)
            .ok_or_else(|| format!("shape {shape_id} not found"))?;
        if shape.name=="ModuleNamespace"{
            return Ok(shape.field_names.iter().take(shape.field_names.len().saturating_sub(1)).cloned().collect());
        }
        let nfields = heap_get(&self.heap, o)?.fields.len();
        let is_closure = obj_flags(&self.heap, o)? & crate::vm::helpers::FLAG_CLOSURE != 0;
        let mut out: Vec<String> = Vec::new();
        let typed=crate::vm::helpers::is_typed_array_name(&shape.name);
        if typed{out.extend((0..self.ta_length(o)).map(|i|i.to_string()));}
        if let Some(n)=self.string_exotic_primitive(o).and_then(crate::runtime::string::string_exotic_len){
            out.extend((0..n).map(|i|i.to_string()));
            if !enumerable_only{out.push("length".into());}
        }
        for (idx, n) in shape.field_names.iter().enumerate() {
            if idx >= nfields {
                break;
            }
            // Internal closure slots (the function id and the captured env)
            // are not properties: node's getOwnPropertyNames(f) is
            // ["length", "name", "prototype"].
            if is_closure && (n == "fid" || n == "env") {
                continue;
            }
            let name = match accessor_slot_key(n) {
                Some(plain) => plain,
                None => {
                    if n.starts_with('«')
                        || n.starts_with("@@symbol:")
                        || n.starts_with("@@sym:")
                        || n.starts_with('#')
                    {
                        continue;
                    }
                    n.clone()
                }
            };
            if out.contains(&name) {
                continue;
            }
            let enumerable = self
                .property_attrs
                .get(&(o.0, name.clone()))
                .map(|a| a.1)
                .unwrap_or(true);
            if enumerable || !enumerable_only {
                out.push(name);
            }
        }
        let flags = obj_flags(&self.heap, o)?;
        if flags & crate::vm::helpers::FLAG_ARRAY != 0 {
            let fields = heap_get(&self.heap, o)?.fields.clone();
            for (i, f) in fields.iter().enumerate() {
                if matches!(f, Value::TdzSentinel) && self.heap.indexed_accessor(o,i).is_none() {
                    continue; // hole: not an own key
                }
                let k = i.to_string();
                if enumerable_only && self.property_attrs.get(&(o.0,k.clone())).is_some_and(|a|!a.1) {continue;}
                if !out.contains(&k) {
                    out.push(k);
                }
            }
        }
        if flags & crate::vm::helpers::FLAG_ARRAY != 0 || typed {
            if !typed && !enumerable_only && !out.iter().any(|k|k=="length"){out.push("length".into());}
            if let Some(entries)=self.heap.array_named(o){
                for (k,d) in entries{
                    if k.starts_with("@@symbol:")||k.starts_with("@@sym:"){continue;}
                    if (!enumerable_only||d.enumerable==Some(true)) && !out.contains(k){out.push(k.clone());}
                }
            }
        }
        crate::vm::ops_iter::order_own_keys(&mut out);
        Ok(out)
    }

    /// Own enumerable string keys of `o`, in shape order, as a fresh Vec.
    ///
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
    fn primitive_string_names(obj:&Value,enumerable_only:bool)->Option<Vec<String>>{
        let len=match obj{
            Value::String(s)=>s.encode_utf16().count(),
            Value::Utf16String(s)=>s.len(),
            _=>return None,
        };
        let mut names:Vec<String>=(0..len).map(|i|i.to_string()).collect();
        if !enumerable_only{names.push("length".into());}
        Some(names)
    }
    pub fn vm_object_keys(&mut self, obj: Value) -> Result<Value, String> {
        if let Some(names)=Self::primitive_string_names(&obj,true){
            return self.vm_array_from_values(names.into_iter().map(Value::String).collect());
        }

        match &obj {
            Value::Object(o) => {
                let o = *o;
                let mut names = self.own_enumerable_names(o)?;
                if self.is_module_namespace(o){for name in &names{self.module_namespace_value(o,&PropKey::Name(name.clone()))?;}}
                let classy = obj_flags(&self.heap, o)
                    .map(|f| f & crate::vm::helpers::FLAG_CLASS != 0)
                    .unwrap_or(false);
                order_class_names(classy, &mut names);
                // Create array with the names
                let array_shape = self.array_shape();
                let array_obj = self.heap.allocate(array_shape, names.len());
                {
                    let h = heap_get_mut(&mut self.heap, array_obj)?;
                    for (i, name) in names.into_iter().enumerate() {
                        h.fields[i] = Value::String(name);
                    }
                }
                Ok(Value::Object(array_obj))
            }
            Value::Null | Value::Undefined => Err(format!("TypeError: Object.keys of {obj:?}")),
            _ => {
                let array_shape = self.array_shape();
                Ok(Value::Object(self.heap.allocate(array_shape, 0))) // primitives: empty array
            }
        }
    }

    /// `Object.getPrototypeOf(obj)` — returns the prototype of the object.
    /// Guard recipe: GuardNotNull → LoadPrototype.
    /// `Object.getOwnPropertyNames(obj)` — own string-keyed property names
    /// (enumerable and not), skipping internal «…» slots, symbol keys and
    /// private «priv»… names; arrays also list their element indices.
    pub(crate) fn vm_reflect_own_keys(&mut self,target:Value)->Result<Value,String>{
        let mut keys=Vec::new();
        if let Value::Object(o)=target{
            keys.extend(self.own_string_names(o,false)?.into_iter().map(Value::String));
            let h=heap_get(&self.heap,o)?;
            let sh=self.heap.get_shape(h.shape_id).ok_or("missing ownKeys shape")?;
            let mut symbols=Vec::new();
            for n in sh.field_names.iter().map(|n|accessor_slot_key(n).unwrap_or_else(||n.clone()))
                .chain(self.heap.array_named(o).into_iter().flatten().map(|(k,_)|k.clone())){
                if let Some(id)=n.strip_prefix("@@symbol:").or_else(||n.strip_prefix("@@sym:")).and_then(|s|s.parse().ok()){
                    let sym=Value::Symbol(id);
                    if !symbols.contains(&sym){symbols.push(sym);}
                }
            }
            keys.extend(symbols);
        }else if matches!(&target,Value::BuiltinMethod{method,..} if method=="Reflect"){
            keys.extend(["apply","construct","defineProperty","deleteProperty","get","getOwnPropertyDescriptor","getPrototypeOf","has","isExtensible","ownKeys","preventExtensions","set","setPrototypeOf"].into_iter().map(|s|Value::String(s.into())));
            keys.push(Value::Symbol(crate::runtime::symbol::well_known_symbol("toStringTag").unwrap()));
        }else if let Value::BuiltinMethod{method,..}=&target{
            if !method.starts_with("Reflect."){return Err("TypeError: Reflect.ownKeys exotic target requires dispatch".into());}
            keys.extend(["length","name"].into_iter().filter(|k|!self.temporal_builtin_deleted.contains(&(method.clone(),(*k).into()))).map(|k|Value::String(k.into())));
        }else{return Err("TypeError: Reflect.ownKeys exotic target requires dispatch".into());}
        self.vm_array_from_values(keys)
    }

    pub fn vm_object_get_own_property_names(&mut self, obj: Value) -> Result<Value, String> {
        if let Some(names)=Self::primitive_string_names(&obj,false){
            return self.vm_array_from_values(names.into_iter().map(Value::String).collect());
        }

        let mut names: Vec<String> = Vec::new();
        match &obj {
            Value::Object(o) => {
                let o = *o;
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
                return Err(format!("TypeError: Object.getOwnPropertyNames of {obj:?}"))
            }
            _ => {} // primitives: empty list
        }
        if let Value::Object(o) = &obj {
            let classy = obj_flags(&self.heap, *o).map(|f| f & crate::vm::helpers::FLAG_CLASS != 0).unwrap_or(false);
            order_class_names(classy, &mut names);
            let fnny = obj_flags(&self.heap, *o).map(|f| f & crate::vm::helpers::FLAG_CLOSURE != 0).unwrap_or(false);
            order_fn_names(fnny, &mut names);
        }
        Ok(self.make_array_value(names.into_iter().map(Value::String).collect()))
    }

    /// `JSON.stringify(value)` (ES §24.5.2) for the values the VM produces:
    /// arrays serialize element-wise (holes/undefined → null), objects skip
    /// internal/symbol/private keys and undefined/function values, strings
    /// are quoted, non-finite numbers become null.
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
                // Callable objects (closures, bound functions, class objects)
                // have no JSON representation: SerializeJSONProperty returns
                // undefined for them (ES §24.5.2), so `JSON.stringify(C)`,
                // `JSON.stringify(function(){})` and `JSON.stringify([f])`
                // (→ `[null]`) all agree with node. The unquoted sentinel
                // "undefined" is unambiguous: a real string value is always
                // emitted quoted by `json_quote`.
                if crate::vm::helpers::is_closure(&self.heap, o)
                    || crate::vm::helpers::is_class(&self.heap, o)
                    || crate::vm::helpers::has_bound_function_fields(&self.heap, o)
                {
                    return Ok("undefined".to_string());
                }
                if crate::vm::helpers::is_array(&self.heap, o) {
                    let fields = heap_get(&self.heap, o)?.fields.clone();
                    let parts: Vec<String> = fields
                        .iter()
                        .map(|f| match f {
                            Value::Undefined | Value::Null | Value::TdzSentinel => {
                                "null".to_string()
                            }
                            other => self
                                .vm_json_stringify(other, None, None, depth + 1)
                                .unwrap_or_else(|_| "null".to_string()),
                        })
                        // A callable element serializes to undefined, which
                        // an ARRAY renders as null (an object would skip it).
                        .map(|s| if s == "undefined" { "null".to_string() } else { s })
                        .collect();
                    format!("[{}]", parts.join(","))
                } else {
                    // Own enumerable string keys (accessor slots included, so
                    // a getter is invoked and its result serialized — node
                    // does the same); undefined/function values are skipped.
                    let names = self.own_enumerable_names(o)?;
                    let mut parts = Vec::new();
                    for n in names {
                        let val = self.vm_get_prop(v.clone(), Value::String(n.clone()))?;
                        if matches!(
                            val,
                            Value::Undefined
                                | Value::Closure { .. }
                                | Value::BuiltinMethod { .. }
                                | Value::Symbol(_)
                        ) {
                            continue;
                        }
                        let vs = self.vm_json_stringify(&val, None, None, depth + 1)?;
                        if vs != "undefined" {
                            parts.push(format!("{}:{}", crate::vm::helpers::json_quote(&n), vs));
                        }
                    }
                    format!("{{{}}}", parts.join(","))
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
            if matches!(method.as_str(), "Math" | "JSON" | "Reflect" | "Atomics" | "Temporal" | "Intl") {
                return Ok(Value::Object(self.object_prototype()));
            }
            if matches!(method.as_str(), "EvalError" | "RangeError" | "ReferenceError" | "SyntaxError" | "TypeError" | "URIError" | "AggregateError") {
                return Ok(Value::BuiltinMethod { receiver: Box::new(Value::Null), method: "Error".into() });
            }
            if crate::vm::helpers::is_typed_array_name(method){
                return Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TypedArray".into()});
            }
            if crate::runtime::temporal::function_metadata(method).is_some() || builtin_fn_name(method).is_some() {
                return Ok(Value::Object(self.builtin_proto_for("Function")));
            }
        }
        match &obj {
            Value::Object(o) => Ok(proto_of(heap_get(&self.heap, *o)?).map(Value::Object).unwrap_or(Value::Null)),
            Value::Null | Value::Undefined => Err(format!("TypeError: Object.getPrototypeOf of {obj:?}")),
            _ => Ok(Value::Null),
        }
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
}
