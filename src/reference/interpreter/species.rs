//! `Symbol.species` accessor machinery for builtin constructors, plus the
//! `SpeciesConstructor` abstract operation used by TypedArray prototype
//! methods (map/filter/slice/subarray).
//!
//! Cross-checked against node v22.23.5: the constructors that OWN a
//! `@@species` accessor are Array, RegExp, Promise, Map, Set, ArrayBuffer,
//! SharedArrayBuffer and the abstract %TypedArray% object (a heap object —
//! see `buffer_views.rs`). Concrete TypedArray constructors do NOT own it
//! (`Object.getOwnPropertyDescriptor(Int8Array, Symbol.species)` is
//! undefined) but inherit the %TypedArray% getter, so
//! `Int8Array[Symbol.species] === Int8Array`. Object/Function/String/
//! Number/Boolean/Symbol/BigInt/Date/Error own no @@species.
//!
//! The getter (`get [Symbol.species]`) returns its `this` value, has
//! `length` 0 and `name` "get [Symbol.species]", and the own descriptor is
//! { get, set: undefined, enumerable: false, configurable: true }. Because
//! the accessor is configurable, `C[Symbol.species] = v` and
//! `Object.defineProperty(C, Symbol.species, { get })` shadow it — those
//! writes land in the `bm_props` side table and are honored on read.
use super::{is_typed_array_name, symbol_key, well_known_symbol, Interpreter, ObjectRef, Value};
use crate::runtime::buffer::ElemType;

/// Constructors owning a `Symbol.species` accessor (method-string form).
pub(crate) fn species_own_ctor(method: &str) -> bool {
    matches!(
        method,
        "Array" | "RegExp" | "Promise" | "Map" | "Set" | "ArrayBuffer" | "SharedArrayBuffer"
    )
}

/// `builtin_own_key` hook for symbol keys: only @@species on an owning
/// constructor is an own key.
pub(crate) fn species_own_key(method: &str, k: &str) -> bool {
    if k.starts_with("@@sym:") {
        let species = symbol_key(well_known_symbol("species").unwrap_or(0));
        return k == species && !method.contains('.') && species_own_ctor(method);
    }
    false
}

/// Symbol id carried by a shape field name, looking through accessor slots
/// (`«get»@@sym:<id>` / `«set»@@sym:<id>`) so `Object.getOwnPropertySymbols`
/// reports accessor-owned symbols too.
pub(crate) fn sym_id_from_field(n: &str) -> Option<u64> {
    let n = n
        .strip_prefix("«get»")
        .or_else(|| n.strip_prefix("«set»"))
        .unwrap_or(n);
    n.strip_prefix("@@sym:")?.parse::<u64>().ok()
}

/// `name` of a builtin function value. The species getter is named
/// "get [Symbol.species]" — the leaf-after-dot rule would wrongly give
/// "species]" because the name itself contains a dot.
pub(crate) fn builtin_fn_name(method: &str) -> String {
    #[cfg(feature="test262-audit")]
    if method=="ShellSM.read"{return "readFile".into();}
    if let Some(op)=method.strip_prefix("RegExp.@"){return format!("[Symbol.{op}]");}
    if let Some((_,name))=method.split_once(".get "){return format!("get {name}");}
    if let Some((_,name))=method.split_once(".set "){return format!("set {name}");}
    if let Some((_,name))=method.split_once(".[Symbol."){return format!("[Symbol.{name}");}
    if matches!(method,"Intl.Collator.boundCompare"|"Intl.NumberFormat.boundFormat"|"Intl.DateTimeFormat.boundFormat"){return String::new();}

    if method=="AsyncIteratorProto.[Symbol.asyncDispose]"{return "[Symbol.asyncDispose]".into();}

    if matches!(method,"ThrowTypeError"|"Proxy.revoke"){return String::new();}
    if method=="AsyncIteratorProto.identity"{return "[Symbol.asyncIterator]".into();}
    if method=="IteratorProto.[Symbol.dispose]"{return "[Symbol.dispose]".into();}
    if method=="SymbolProto.toPrimitive"{return "[Symbol.toPrimitive]".into();}
    if method=="FunctionProto"{return String::new();}
    if method=="FunctionProto.hasInstance"{return "[Symbol.hasInstance]".into();}
    if let Some(name)=method.strip_prefix("Intl.").and_then(|m|m.split_once(".get ").map(|(_,n)|n)){return format!("get {name}");}
    if let Some(m)=method.strip_prefix("ObjectProto."){return m.into();}
    if let Some(m)=method.strip_prefix("TA.get ").or_else(||method.strip_prefix("AB.get ")).or_else(||method.strip_prefix("SAB.get ")).or_else(||method.strip_prefix("DV.get ")){return format!("get {m}");}

    if method=="IteratorProto.identity"{return "[Symbol.iterator]".into();}
    if method=="DateProto.[Symbol.toPrimitive]"{return "[Symbol.toPrimitive]".into();}
    if method.starts_with("PromiseInternal."){return String::new();}
    if method.ends_with(".get [Symbol.species]") {
        return "get [Symbol.species]".to_string();
    }
    method.rsplit('.').next().unwrap_or(method).to_string()
}

/// ID_Start for the IdentifierName test below. Everything the builtin tables
/// can name is ASCII, so the non-ASCII fallback only has to be permissive
/// enough not to reject a real identifier: any non-ASCII alphabetic character
/// counts as a start.
fn is_id_start(c: char) -> bool {
    c == '_' || c == '$' || c.is_ascii_alphabetic() || (!c.is_ascii() && c.is_alphabetic())
}

/// ID_Continue: digits join a name, and the two zero-width joiners are
/// ID_Continue in ECMAScript.
fn is_id_continue(c: char) -> bool {
    is_id_start(c) || c.is_ascii_digit() || c == '\u{200C}' || c == '\u{200D}'
}

/// True when `n` is a syntactically valid ECMAScript IdentifierName — a
/// non-empty ID_Start followed by ID_Continue characters.
pub(crate) fn is_identifier_name(n: &str) -> bool {
    let mut chars = n.chars();
    match chars.next() {
        Some(c) if is_id_start(c) => {}
        _ => return false,
    }
    chars.all(is_id_continue)
}

/// The source text `Function.prototype.toString` answers for a builtin
/// function value. The `NativeFunction` production is
/// `function NativeFunctionAccessor? IdentifierName? ( FormalParameters ) { [ native code ] }`,
/// so the name is optional: a builtin whose property name is *not* an
/// IdentifierName — the Annex B `RegExp.$&` / `$+` / `` $` `` / `$'` static
/// accessors, whose names contain `&`, `+` and quotes — must print without it
/// rather than emit text no parser accepts. A bracketed property name
/// (`[Symbol.species]`) is the grammar's other PropertyName form and prints
/// as-is.
pub(crate) fn builtin_native_source(name: &str) -> String {
    let bare = name
        .strip_prefix("get ")
        .or_else(|| name.strip_prefix("set "))
        .unwrap_or(name);
    let printable = is_identifier_name(bare) || (bare.starts_with('[') && bare.ends_with(']'));
    if !printable {
        "function () { [native code] }".to_string()
    } else {
        format!("function {name}() {{ [native code] }}")
    }
}

/// `length` of a builtin function value (ECMA-262 function-property tables).
/// The generic fallback is 1; only the entries whose real arity differs are
/// listed. `method` is the internal method string (`"RegExp"`,
/// `"Math.max"`, `"RegExp.toString"`, …).
/// `length` of a builtin function value (ECMA-262 function-property tables).
/// The generic fallback is 1; only entries whose real arity differs are
/// listed. `method` is the internal method string (`"RegExp"`,
/// `"Math.max"`, `"RegExp.toString"`, …). Values verified against node.
pub(crate) fn builtin_fn_arity(method: &str) -> usize {
    #[cfg(feature="test262-audit")]
    if matches!(method,"ShellJSC.drainMicrotasks"|"ShellSM.drainJobQueue"|"ShellD8.file.execute"){return 0;}
    #[cfg(feature="test262-audit")]
    if method=="ShellSM.evaluate"{return 2;}
    if method=="ShadowRealm"{return 0;}
    if method=="ShadowRealmProto.importValue"{return 2;}
    if method=="ShadowRealmProto.evaluate"{return 1;}
    if matches!(method,"StringProto.toString"|"StringProto.valueOf"|"BooleanProto.toString"|"BooleanProto.valueOf"|"SymbolProto.toString"|"SymbolProto.valueOf"|"FunctionProto.toString"){return 0;}
    if method=="SymbolProto.toPrimitive"{return 1;}
    // Public intrinsic metadata, shared by ordinary descriptor and property
    // reads. These are ECMAScript formal lengths, not implementation arities.
    match method {
        "ThrowTypeError"|"Proxy.revoke"|"AsyncIteratorProto.identity"|"AsyncIteratorProto.[Symbol.asyncDispose]"|"Symbol"|
        "BigIntProto.toString"|"BigIntProto.valueOf"|"BigIntProto.toLocaleString"|
        "NumberProto.valueOf"|"NumberProto.toLocaleString"=>return 0,
        "escape"|"unescape"|"BigInt"|"Symbol.for"|"Symbol.keyFor"|
        "Date.parse"|"Object.getOwnPropertyDescriptors"|"Object.getOwnPropertySymbols"|
        "encodeURI"|"encodeURIComponent"|"decodeURI"|"decodeURIComponent"|
        "Math.clz32"|"Promise.resolve"|"Promise.reject"|
        "Generator.next"|"Generator.return"|"Generator.throw"|
        "GeneratorProto.next"|"GeneratorProto.return"|"GeneratorProto.throw"|
        "AsyncGeneratorProto.next"|"AsyncGeneratorProto.return"|"AsyncGeneratorProto.throw"=>return 1,
        "AggregateError"|"BigInt.asIntN"|"BigInt.asUintN"|"Map.groupBy"|"Object.groupBy"|
        "Object.is"|"Object.hasOwn"|"Proxy.revocable"|"Reflect.deleteProperty"|
        "Reflect.getOwnPropertyDescriptor"|"Reflect.setPrototypeOf"|"TA.slice"|"TA.subarray"=>return 2,
        "Reflect.apply"|"Reflect.defineProperty"=>return 3,
        _=>{}
    }
    if method=="FunctionProto"{return 0;}
    if method=="RegExp.compile"{return 2;}
    if method.starts_with("RELegacy.get "){return 0;}
    if method=="FunctionProto.hasInstance"{return 1;}
    if let Some(m)=method.strip_prefix("StringHTML."){return usize::from(matches!(m,"anchor"|"fontcolor"|"fontsize"|"link"));}

    if matches!(method,"Map"|"WeakMap"|"WeakSet"|"Set"){return 0;}
    if let Some(m)=method.strip_prefix("MapProto.").or_else(||method.strip_prefix("WeakMapProto.")).or_else(||method.strip_prefix("WeakSetProto.")){
        return match m{"clear"|"entries"|"keys"|"values"|"get size"=>0,"set"|"getOrInsert"|"getOrInsertComputed"=>2,_=>1};
    }
    if let Some(m)=method.strip_prefix("SetProto."){return match m{"clear"|"entries"|"keys"|"values"|"get size"=>0,_=>1};}
    if method=="WeakRefProto.deref"{return 0;}
    if method=="FinalizationRegistryProto.register"{return 2;}
    if let Some(m)=method.strip_prefix("ObjectProto."){return match m{"toString"|"toLocaleString"|"valueOf"|"get __proto__"=>0,"__defineGetter__"|"__defineSetter__"=>2,_=>1};}
    if let Some(m)=method.strip_prefix("TA."){
        return match m{"keys"|"values"|"entries"|"reverse"|"toLocaleString"|"toReversed"=>0,"copyWithin"|"with"=>2,_ if m.starts_with("get ")=>0,_=>1};
    }
    if let Some(m)=method.strip_prefix("AB.").or_else(||method.strip_prefix("SAB.")){return if m.starts_with("get ")||m.starts_with("transfer"){0}else if m=="slice"||m=="sliceToImmutable"{2}else{1};}
    if let Some(m)=method.strip_prefix("DV."){return if m.starts_with("get "){0}else if m.starts_with("set"){2}else{1};}
    if method=="TypedArray.of"||method.ends_with("Array.of"){return 0;}

    if let Some(m)=method.strip_prefix("Uint8Proto."){return if matches!(m,"setFromHex"|"setFromBase64"){1}else{0};}
    if matches!(method,"Uint8Array.fromHex"|"Uint8Array.fromBase64"){return 1;}

    if matches!(method,"DisposableStack"|"AsyncDisposableStack"){return 0;}
    if method=="SuppressedError"{return 3;}
    if let Some(m)=method.strip_prefix("DisposableStackProto.").or_else(||method.strip_prefix("AsyncDisposableStackProto.")){
        return match m{"use"|"defer"=>1,"adopt"=>2,_=>0};
    }

    if matches!(method,"JSON.rawJSON"|"JSON.isRawJSON"){return 1;}
    if let Some(m)=method.strip_prefix("DateProto."){
        return match m{"setHours"|"setUTCHours"=>4,"setMinutes"|"setUTCMinutes"|"setFullYear"|"setUTCFullYear"=>3,"setSeconds"|"setUTCSeconds"|"setMonth"|"setUTCMonth"=>2,"[Symbol.toPrimitive]"|"toJSON"=>1,_ if m.starts_with("set")=>1,_=>0};
    }
    if method=="Date.UTC"{return 7;}
    if method=="Date.now"{return 0;}

    if let Some(m)=method.strip_prefix("Math.") {return match m{"random"=>0,"max"|"min"|"hypot"|"pow"|"atan2"|"imul"=>2,_=>1};}
    if let Some(m)=method.strip_prefix("Promise.") {return match m{"then"=>2,"withResolvers"=>0,_=>1};}
    if method=="PromiseInternal.finallyValue"{return 0;}
    if method=="PromiseInternal.capability"{return 2;}
    if method.starts_with("PromiseInternal.") {return 1;}
    if let Some(m)=method.strip_prefix("ArrayProto.") {
        return match m {"pop"|"shift"|"reverse"|"keys"|"values"|"entries"|"toString"|"toLocaleString"|"toReversed"|"flat"=>0,"slice"|"splice"|"copyWithin"|"with"|"toSpliced"=>2,_=>1};
    }
    if method=="LiveArrayIterator.next"||method.starts_with("IteratorHelper.")||method.starts_with("IteratorWrapper.")||method=="Iterator"||method=="Iterator.concat" {return 0;}
    if let Some(m)=method.strip_prefix("IteratorProto."){return if matches!(m,"identity"|"toArray"|"[Symbol.dispose]")||m.starts_with("get "){0}else{1};}
    match method {
        "RegExp" | "parseInt" | "Number.parseInt" | "Proxy" | "Reflect.get"
        | "Reflect.has" | "Reflect.construct" | "escape" | "unescape"
        | "Object.create" | "Object.assign" | "Object.getOwnPropertyDescriptor"
        | "Object.getOwnPropertySymbols" | "Object.defineProperties"
        | "Object.setPrototypeOf" | "JSON.parse"
        | "FunctionProto.apply" | "Function.prototype.apply"
        | "Object.prototype.__defineGetter__" | "Object.prototype.__defineSetter__"
        | "Object.prototype.__lookupGetter__" | "Object.prototype.__lookupSetter__"
        | "ObjectProto.__defineGetter__" | "ObjectProto.__defineSetter__"
        | "ObjectProto.__lookupGetter__" | "ObjectProto.__lookupSetter__"
        | "Array.prototype.with" | "Array.prototype.toSpliced"
        | "Array.prototype.slice" | "Array.prototype.copyWithin"
        | "Array.prototype.splice" | "Array.prototype.indexOf"
        | "Array.prototype.lastIndexOf" | "Array.prototype.includes"
        | "slice" | "copyWithin" | "splice" | "with" | "toSpliced"
        | "String.prototype.substring" | "String.prototype.substr"
        | "String.prototype.slice" | "String.prototype.split"
        | "String.prototype.replace" | "String.prototype.replaceAll"
        | "RegExp.prototype.compile" | "RegExp.prototype[Symbol.match]"
        | "RegExp.prototype[Symbol.matchAll]" | "RegExp.prototype[Symbol.replace]"
        | "RegExp.prototype[Symbol.search]" | "RegExp.prototype[Symbol.split]"
        | "Math.max" | "Math.min" | "Math.pow" | "Math.atan2" | "Math.imul"
        | "Math.hypot" | "Math.clz32" | "Error.captureStackTrace"
        | "Date.parse" | "Date.UTC" | "encodeURI" | "encodeURIComponent"
        | "decodeURI" | "decodeURIComponent" | "BigInt.asUintN"
        | "ArrayBuffer.prototype.slice" | "ArrayBuffer.prototype.resize"
        | "SharedArrayBuffer.prototype.slice" | "SharedArrayBuffer.prototype.grow"
        | "DataView.prototype.setFloat32" | "DataView.prototype.setFloat64"
        | "DataView.prototype.setInt8" | "DataView.prototype.setInt16"
        | "DataView.prototype.setInt32" | "DataView.prototype.setUint8"
        | "DataView.prototype.setUint16" | "DataView.prototype.setUint32"
        | "Atomics.store" | "Atomics.load" | "Atomics.exchange"
        | "Atomics.compareExchange" | "Atomics.add" | "Atomics.and"
        | "Atomics.or" | "Atomics.xor" | "Atomics.waitAsync"
        | "Map.prototype.set" | "Map.prototype.getOrInsert"
        | "Map.prototype.getOrInsertComputed" | "Set.prototype.union"
        | "Set.prototype.intersection" | "Set.prototype.difference"
        | "Set.prototype.symmetricDifference" | "WeakMap.prototype.set"
        | "WeakMap.prototype.getOrInsert" | "WeakMap.prototype.getOrInsertComputed"
        | "Promise.prototype.then" | "Promise.all" | "Promise.allSettled"
        | "Promise.any" | "Promise.race" | "Symbol.for" | "Symbol.keyFor"
        | "TypedArray.prototype.set" | "TypedArray.prototype.subarray"
        | "TypedArray.prototype.slice" | "TypedArray.prototype.copyWithin"
        | "TypedArray.prototype.with" | "TypedArray.prototype.fill"
        | "Intl.DateTimeFormat.prototype.formatRange"
        | "Intl.DateTimeFormat.prototype.formatRangeToParts"
        | "Temporal.Instant.prototype.since" | "Temporal.Instant.prototype.until"
        | "Temporal.ZonedDateTime.prototype.since"
        | "Temporal.ZonedDateTime.prototype.until"
        | "Temporal.PlainDate.prototype.since" | "Temporal.PlainDate.prototype.until"
        | "Temporal.PlainDateTime.prototype.since"
        | "Temporal.PlainDateTime.prototype.until"
        | "Temporal.PlainTime.prototype.since" | "Temporal.PlainTime.prototype.until"
        | "Temporal.PlainYearMonth.prototype.since"
        | "Temporal.PlainYearMonth.prototype.until" => 2,
        "Object.defineProperty" | "Reflect.set" | "JSON.stringify"
        | "Object.getOwnPropertyDescriptors" | "Atomics.notify" => 3,
        "Atomics.wait" => 4,
        "Array.of" | "Array.prototype.flat" | "Array.prototype.reverse"
        | "Array.prototype.shift" | "Array.prototype.pop"
        | "Array.prototype.toString" | "Array.prototype.keys"
        | "Array.prototype.values" | "Array.prototype.entries"
        | "Array.prototype.toReversed" | "Object.prototype.toString"
        | "flat" | "reverse" | "shift" | "pop" | "toReversed"
        | "toString" | "keys" | "values" | "entries" | "Date.toString"
        | "Date.toISOString" | "Date.toJSON" | "Date.toDateString"
        | "Date.toTimeString" | "Date.toUTCString" | "Date.toLocaleString"
        | "Date.toLocaleDateString" | "Date.toLocaleTimeString"
        | "RegExp.toString" | "Symbol.toString" | "Symbol.valueOf"
        | "Boolean.toString" | "Boolean.valueOf" | "Number.toString"
        | "Number.valueOf" | "Number.toLocaleString" | "BigInt.toString"
        | "BigInt.valueOf" | "BigInt.toLocaleString"
        | "ArrayBuffer.toString" | "SharedArrayBuffer.toString"
        | "DataView.toString" | "Map.toString" | "Set.toString"
        | "WeakMap.toString" | "WeakSet.toString" | "Promise.toString"
        | "Error.toString" | "Function.toString" | "Function.valueOf"
        | "Generator.next" | "Generator.return" | "Generator.throw"
        | "ArrayIterator.next" | "TAIterator.next" | "MapIterator.next"
        | "SetIterator.next" | "StringIterator.next" | "RegExpStringIterator.next"
        | "ObjectProto.toString" | "Object.prototype.valueOf"
        | "ObjectProto.valueOf" | "Object.prototype.toLocaleString"
        | "ObjectProto.toLocaleString" | "String.prototype.toString"
        | "String.prototype.valueOf" | "String.prototype.toUpperCase"
        | "String.prototype.toLowerCase" | "String.prototype.toLocaleUpperCase"
        | "String.prototype.toLocaleLowerCase" | "String.prototype.trim"
        | "String.prototype.trimStart" | "String.prototype.trimEnd"
        | "String.prototype.trimLeft" | "String.prototype.trimRight"
        | "String.prototype.isWellFormed" | "String.prototype.toWellFormed"
        | "String.prototype.normalize" | "String.prototype.big"
        | "String.prototype.blink" | "String.prototype.bold"
        | "String.prototype.fixed" | "String.prototype.italics"
        | "String.prototype.small" | "String.prototype.strike"
        | "String.prototype.sub" | "String.prototype.sup"
        | "RegExp.prototype.toString" | "Map" | "Set" | "WeakMap" | "WeakSet"
        | "Symbol" | "BigInt" | "Date.now" | "Math.random"
        | "Promise.resolve" | "Promise.reject" | "Promise.withResolvers"
        | "TypedArray.prototype.toReversed" => 0,
        // The `Date` constructor takes 7 arguments; typed-array constructors 3.
        "Date" => 7,
        "Int8Array" | "Uint8Array" | "Uint8ClampedArray" | "Int16Array"
        | "Uint16Array" | "Int32Array" | "Uint32Array" | "Float32Array"
        | "Float64Array" | "BigInt64Array" | "BigUint64Array" => 3,
        _ => 1,
    }
}

impl Interpreter {
    /// `Object.getOwnPropertySymbols(C)` for a builtin constructor value.
    pub(crate) fn builtin_ctor_symbols(&self, method: &str) -> Vec<Value> {
        if method=="FunctionProto"{return vec![Value::Symbol(well_known_symbol("hasInstance").unwrap())];}
        if matches!(method,"Math"|"JSON"|"Reflect"){return vec![Value::Symbol(well_known_symbol("toStringTag").unwrap())];}
        if species_own_ctor(method) {
            if let Some(id) = well_known_symbol("species") {
                return vec![Value::Symbol(id)];
            }
        }
        Vec::new()
    }

    /// `C[Symbol.species]` for a builtin constructor value (receiver Null).
    /// The accessor getter returns `this`, so the read answers the
    /// constructor itself — unless an explicit accessor was installed in
    /// the side table (`Object.defineProperty(C, Symbol.species, { get })`
    /// stores the getter under the `«get»@@species` slot). A data value
    /// stored by `C[Symbol.species] = v` is returned earlier, by the
    /// `bm_props` lookup at the top of the builtin-function read path.
    pub(crate) fn builtin_species_get(
        &mut self,
        receiver: &Value,
        method: &str,
        k: &str,
    ) -> Result<Option<Value>, String> {
        let species = symbol_key(well_known_symbol("species").unwrap_or(0));
        if k != species {
            return Ok(None);
        }
        // Constructors without an own @@species accessor (String, Number,
        // Object, Date, Error, …) read as undefined, not a bogus method.
        if method.contains('.') || !(species_own_ctor(method) || is_typed_array_name(method)) {
            return Ok(Some(Value::Undefined));
        }
        let this = if matches!(receiver, Value::Null) {
            Value::BuiltinMethod {
                receiver: Box::new(Value::Null),
                method: method.to_string(),
            }
        } else {
            receiver.clone()
        };
        if let Some(props) = self.bm_props.get(method) {
            if let Some(g) = props.get(&format!("«get»{species}")).cloned() {
                if self.is_callable(&g) {
                    return Ok(Some(self.call_scoped(g, vec![], Some(this))?));
                }
            }
        }
        Ok(Some(this))
    }

    /// `get [Symbol.species]` call: ES says "Return the this value".
    pub(crate) fn species_getter_call(
        &mut self,
        receiver: &Value,
        base: &str,
    ) -> Result<Value, String> {
        if matches!(receiver, Value::Null) {
            // No receiver (bare call): fall back to the constructor itself.
            if base == "TypedArray" {
                return Ok(Value::Object(self.typed_array_abstract()));
            }
            return Ok(Value::BuiltinMethod {
                receiver: Box::new(Value::Null),
                method: base.to_string(),
            });
        }
        Ok(receiver.clone())
    }

    /// `SpeciesConstructor(O, defaultCtor)` for a TypedArray view `o` whose
    /// concrete constructor name is `name`: read `O.constructor[@@species]`;
    /// null/undefined falls back to the sample's own constructor; a
    /// non-constructor species throws a TypeError.
    pub(crate) fn ta_species_ctor(&mut self, o: ObjectRef, name: &str) -> Result<Value, String> {
        let obj = Value::Object(o);
        let default = || Value::BuiltinMethod {
            receiver: Box::new(Value::Null),
            method: name.to_string(),
        };
        let c = self.get_prop(obj, Value::String("constructor".into()))?;
        if matches!(c, Value::Undefined) {
            return Ok(default());
        }
        if !matches!(c,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}) || self.bigint_digits(&c).is_some() {
            return Err("TypeError: TypedArray constructor must be an object".into());
        }
        let species_key = symbol_key(well_known_symbol("species").unwrap_or(0));
        let sp = self.get_prop(c, Value::String(species_key.into()))?;
        if matches!(sp, Value::Undefined | Value::Null) {
            return Ok(default());
        }
        if !self.is_ctor_value(&sp) {
            return Err("TypeError: Symbol.species is not a constructor".into());
        }
        Ok(sp)
    }

    /// `TypedArraySpeciesCreate(O, len)`: resolve the species constructor
    /// and `Construct` it with `[len]`; the result must be a TypedArray of
    /// the same content type as the sample.
    pub(crate) fn ta_species_create(
        &mut self,
        o: ObjectRef,
        name: &str,
        len: usize,
    ) -> Result<Value, String> {
        let s = self.ta_species_ctor(o, name)?;
        let result = self.construct_value(s, vec![Value::Number(len as f64)])?;
        let checked=self.check_ta_species_result(&result,name)?;
        if let Value::Object(o)=checked {
            if self.ta_length(o)<len || self.view_is_immutable(o) {return Err("TypeError: species TypedArray is too short".into());}
        }
        Ok(checked)
    }

    /// Validate a species-constructed result: a TypedArray view of the same
    /// element type as the sample view named `name`.
    pub(crate) fn check_ta_species_result(&self, result: &Value, name: &str) -> Result<Value, String> {
        if let Value::Object(r) = result {
            let rn = self.shape_name(*r).unwrap_or_default();
            let want = ElemType::from_ctor(name);
            let got = ElemType::from_ctor(&rn);
            if matches!((got,want),(Some(g),Some(w)) if g.is_bigint()==w.is_bigint()) && self.view_info(*r).is_some() && !self.view_is_oob(*r) {
                return Ok(result.clone());
            }
        }
        Err("TypeError: species constructor returned an incompatible TypedArray".into())
    }

    /// IsConstructor for the species result check.
    pub(super) fn is_ctor_value(&self, v: &Value) -> bool {
        match v {
            Value::BuiltinMethod { method, .. } => super::is_constructible_builtin(method)||super::is_error_ctor(method),
            Value::Closure { func, .. } if self.bound_functions.contains_key(func)=>self.is_constructible_value(&self.bound_functions[func].target),
            Value::Closure { func, .. } if self.method_homes.contains_key(func)=>false,
            Value::Closure { func, .. } => self
                .functions
                .get(*func)
                .map(|d| !d.is_arrow && !d.is_async && !d.is_generator)
                .unwrap_or(false),
            Value::Object(o) => matches!(self.shape_name(*o).as_deref(),Some("Class"|"TypedArray")),
            _ => false,
        }
    }
}
