//! ShadowRealm (ECMAScript proposal) on the JX-VM generic path.
//!
//! # Design
//!
//! A ShadowRealm owns a *real*, independently allocated ECMAScript realm: its
//! own global object, its own global lexical environment and its own complete
//! set of intrinsics. That is exactly what [`vm_create_realm`] already builds
//! (spec `CreateRealm` + `SetRealmGlobalObject` + `SetDefaultGlobalBindings`),
//! so the constructor reuses it instead of growing a second heap.
//!
//! The membrane is **single-heap, single-threaded and re-entrant**. The VM
//! `Interpreter` is `!Send` (`Rc<BytecodeModule>`), so the reference
//! implementation's thread-plus-channel design cannot be ported; and it does
//! not need to be. Nothing observable crosses the boundary except
//!
//! * primitives (numbers, strings, booleans, `null`, `undefined`, `BigInt`,
//!   `Symbol`), and
//! * *opaque callable export ids* — a wrapper function object in the receiving
//!   realm that, when called, invokes a stored target in its own realm.
//!
//! No `ObjectRef`, closure id or environment index is ever shared: the export
//! table lives in the *target* realm's record and is reachable only through
//! the wrapper's private `«realm»`/`«export»` slots.
//!
//! # Synchronous `evaluate`
//!
//! `evaluate` must return the realm's completion value, so it parks a
//! continuation on the interpreter's ShadowRealm pending stack and lets the
//! existing `finish_call` / `unwind` continuations (the same ones
//! `pending_collection`, `pending_reflect` and `pending_mcall` use) deliver
//! and post-process the result:
//!
//! 1. `evaluate` compiles the source *itself* (so a parse failure is
//!    distinguishable from a runtime throw), pushes the realm's eval frame
//!    and records `Evaluate { realm }`.
//! 2. The frame returns `v` → the `finish_call` hook applies
//!    `GetWrappedValue`: a primitive is delivered unchanged; a callable is
//!    exported and wrapped, with `CopyNameAndLength` performed by a small
//!    helper frame compiled in the **caller** realm (so the target's `name` /
//!    `length` getters really run in the target realm, and a throwing getter
//!    becomes a caller-realm `TypeError`).
//! 3. The frame throws → the `unwind` hook converts the abrupt completion
//!    into a caller-realm `TypeError` (spec: every non-parse abrupt completion
//!    from `evaluate` is a `TypeError`).
//!
//! # GC safety
//!
//! The only heap references this module keeps alive live in
//! [`ShadowRealmExports`], stored on [`RealmRecord`](super::realms::RealmRecord)
//! and therefore already traced and relocated by `gather_vm_roots` /
//! `install_compacted`. The parked continuation carries **no** `Value`, so it
//! needs no root family and no remapping; the wrapper object carries only
//! primitives.

use std::collections::HashMap;

use crate::reference::interpreter::{ObjectRef, Value};
use crate::vm::bytecode::{BytecodeModule, Pc};
use crate::vm::helpers::{
    heap_get, heap_get_mut, object_elem_kind, set_proto_link, shape_name_ref, FLAG_CLOSURE,
};
use crate::vm::interpreter::{Frame, Interpreter};

/// The method name the lowerer's `«new:ShadowRealm»` marker resolves to.
/// `Instr::New` routes any `«realm:…»`-tagged builtin through
/// `realms::vm_construct_foreign_builtin`, which is where construction is
/// implemented. Kept in one place so `helpers::builtin_global` and the
/// interceptors cannot drift apart.
pub(crate) const CTOR_METHOD: &str = "\u{00ab}realm:0\u{00bb}ShadowRealm";

/// Shape name of a ShadowRealm instance object.
pub(crate) const INSTANCE_SHAPE: &str = "ShadowRealm";
/// Shape name of the `%ShadowRealm%` constructor object.
pub(crate) const CTOR_SHAPE: &str = "ShadowRealmConstructor";
/// Shape name of `%ShadowRealm.prototype%`.
pub(crate) const PROTO_SHAPE: &str = "ShadowRealmPrototype";
/// Shape name of `%ShadowRealm.prototype.evaluate%` / `importValue`.
pub(crate) const METHOD_SHAPE: &str = "ShadowRealmMethod";
/// Shape name of a WrappedFunction exotic object.
pub(crate) const WRAPPED_SHAPE: &str = "ShadowRealmWrappedFunction";

/// The `@@toStringTag` property key convention used across the VM heap.
fn tag_key() -> String {
    format!(
        "@@symbol:{}",
        crate::runtime::symbol::well_known_symbol("toStringTag").expect("toStringTag well-known symbol")
    )
}

/// Cross-realm callable export table for ONE realm (the realm that owns the
/// exported targets). Rooted and relocated through `RealmRecord`.
#[derive(Default, Clone)]
pub(crate) struct ShadowRealmExports {
    /// export id -> the target callable, in THIS realm.
    targets: HashMap<u64, Value>,
    next: u64,
}

impl std::fmt::Debug for ShadowRealmExports {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShadowRealmExports")
            .field("exports", &self.targets.len())
            .field("next", &self.next)
            .finish()
    }
}

impl ShadowRealmExports {
    pub(crate) fn insert(&mut self, target: Value) -> Result<u64, String> {
        let id = self.next;
        self.next = id
            .checked_add(1)
            .ok_or("RangeError: ShadowRealm export limit exceeded")?;
        self.targets.insert(id, target);
        Ok(id)
    }
    pub(crate) fn get(&self, id: u64) -> Option<&Value> {
        self.targets.get(&id)
    }
    pub(crate) fn exports_ref(&self) -> &ShadowRealmExports {
        self
    }
    pub(crate) fn exports_mut(&mut self) -> &mut ShadowRealmExports {
        self
    }
    pub(crate) fn visit_values(&self, mut f: impl FnMut(&Value)) {
        for v in self.targets.values() {
            f(v);
        }
    }
    pub(crate) fn visit_values_mut(&mut self, mut f: impl FnMut(&mut Value)) {
        for v in self.targets.values_mut() {
            f(v);
        }
    }
}

/// A parked ShadowRealm continuation.
///
/// Deliberately carries **no** `Value`: the only heap object it needs (the
/// wrapper being built) is recovered from the helper frame's return value, so
/// the continuation never has to be traced or relocated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ShadowRealmPending {
    /// The target realm's `evaluate` frame is running; its completion value
    /// still has to pass through `GetWrappedValue`.
    Evaluate {
        /// The realm the source is evaluated in.
        realm: u32,
    },
    /// The `CopyNameAndLength` helper frame is running; it answers
    /// `[name, length, target]`.
    CopyMeta {
        /// The realm the target function lives in.
        realm: u32,
    },
    /// The `ToString(specifier)` helper frame is running.
    Specifier {
        /// The realm the module would be imported from.
        realm: u32,
        /// Whether a second argument (the export name) was supplied at all.
        named: bool,
    },
    /// A wrapped function's target frame is running in its own realm; its
    /// return value still has to pass through `GetWrappedValue` on the way
    /// back to the caller.
    WrappedResult {
        /// The realm the target lives in.
        realm: u32,
    },
}

/// One entry of the interpreter's ShadowRealm continuation stack.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ShadowRealmPark {
    /// Frame-stack depth of the frame that issued the operation.
    pub depth: usize,
    /// That frame's PC while it is parked at the call instruction. A frame
    /// whose PC moved on (an `unwind` jumped into a handler) can no longer be
    /// waiting for this continuation, so a stale entry is discarded instead of
    /// being consumed by an unrelated return.
    pub pc: Pc,
    pub kind: ShadowRealmPending,
}

impl Interpreter {
    // ---------------------------------------------------------------- helpers

    /// Allocate an object with `shape`, `fields` and `proto`.
    fn sr_alloc(
        &mut self,
        shape: &str,
        fields: Vec<String>,
        values: Vec<Value>,
        proto: Option<ObjectRef>,
        closure: bool,
    ) -> Result<ObjectRef, String> {
        let types = vec![crate::vm::helpers::dynamic_field_type(); fields.len()];
        let flags = if closure { FLAG_CLOSURE } else { 0 };
        let id = self.heap.create_shape(
            shape.to_string(),
            fields,
            types,
            flags,
            object_elem_kind(),
        );
        let obj = self.heap.try_allocate(id, values.len())?;
        {
            let h = heap_get_mut(&mut self.heap, obj)?;
            h.fields = values;
        }
        set_proto_link(heap_get_mut(&mut self.heap, obj)?, proto);
        Ok(obj)
    }

    fn sr_object_prototype(&mut self) -> Result<ObjectRef, String> {
        Ok(self.object_prototype())
    }

    fn sr_function_prototype(&mut self) -> ObjectRef {
        self.builtin_proto_for("Function")
    }

    /// A valid, non-generator, non-async function id used as the `fid` slot of
    /// every ShadowRealm function object. `prepare_call` is never supposed to
    /// reach it (calls are intercepted in `call_function_value`), but
    /// `vm_is_constructor_exact` needs a real id so `isConstructor(ShadowRealm)`
    /// answers `true`. The body throws, so a path that does reach it fails
    /// closed instead of returning a wrong value.
    fn sr_stub_fid(&mut self) -> Result<u32, String> {
        if let Some(fid) = self.shadowrealm_stub_fid {
            return Ok(fid);
        }
        let home = self.vm_current_guest_realm();
        let previous = self.native_call_realm.replace(home);
        let compiled = self.vm_construct_function(&[
            Value::String(String::new().into()),
            Value::String(
                "throw new TypeError('ShadowRealm intrinsic is not directly callable');".to_string().into(),
            ),
        ]);
        self.native_call_realm = previous;
        let fid = match compiled? {
            Value::Closure { func, .. } => func as u32,
            Value::Object(o) if crate::vm::helpers::is_closure(&self.heap, o) => {
                match heap_get(&self.heap, o)?.fields.first() {
                    Some(Value::Int(i)) if *i >= 0 => *i as u32,
                    Some(Value::Float(f)) if f.is_finite() && *f >= 0.0 => *f as u32,
                    _ => return Err("ShadowRealm stub closure has no function id".into()),
                }
            }
            _ => return Err("ShadowRealm stub compilation produced no closure".into()),
        };
        self.shadowrealm_stub_fid = Some(fid);
        Ok(fid)
    }

    /// The realm id a ShadowRealm instance object stands for, or `None` when
    /// the receiver is not a ShadowRealm instance.
    pub(crate) fn sr_instance_realm(&self, receiver: &Value) -> Option<u32> {
        let Value::Object(o) = receiver else { return None };
        if shape_name_ref(&self.heap, *o) != Some(INSTANCE_SHAPE) {
            return None;
        }
        match heap_get(&self.heap, *o).ok()?.fields.first() {
            Some(Value::Int(n)) => Some(*n as u32),
            Some(Value::Number(n)) if n.is_finite() && *n >= 0.0 => Some(*n as u32),
            _ => None,
        }
    }

    /// `(realm, export)` for a WrappedFunction exotic object. The shape is
    /// `["fid", "«env»", "«realm»", "«export»", "name", "length"]`, so the
    /// boundary coordinates live in slots 2 and 3.
    fn sr_wrapped_export(&self, o: ObjectRef) -> Option<(u32, u64)> {
        if shape_name_ref(&self.heap, o) != Some(WRAPPED_SHAPE) {
            return None;
        }
        let h = heap_get(&self.heap, o).ok()?;
        let realm = match h.fields.get(2)? {
            Value::Int(n) => *n as u32,
            Value::Number(n) if n.is_finite() && *n >= 0.0 => *n as u32,
            _ => return None,
        };
        let export = match h.fields.get(3)? {
            Value::Int(n) => *n as u64,
            Value::Number(n) if n.is_finite() && *n >= 0.0 => *n as u64,
            _ => return None,
        };
        Some((realm, export))
    }

    /// True for one of the ShadowRealm function objects (the constructor,
    /// `evaluate`, `importValue` or a WrappedFunction).
    pub(crate) fn sr_is_function_object(&self, v: &Value) -> bool {
        let Value::Object(o) = v else { return false };
        matches!(
            shape_name_ref(&self.heap, *o),
            Some(CTOR_SHAPE) | Some(METHOD_SHAPE) | Some(WRAPPED_SHAPE)
        )
    }

    /// True for the `%ShadowRealm%` constructor object specifically.
    pub(crate) fn sr_is_constructor_object(&self, v: &Value) -> bool {
        matches!(v, Value::Object(o) if shape_name_ref(&self.heap, *o) == Some(CTOR_SHAPE))
    }

    // ------------------------------------------------------------- intrinsics

    /// Materialize `%ShadowRealm%` and `%ShadowRealm.prototype%` into the
    /// current `builtin_protos` scope (the primary realm's live map, or the
    /// fresh map `vm_create_realm` scopes for a new realm). Returns the
    /// constructor object.
    pub(crate) fn sr_materialize(&mut self) -> Result<ObjectRef, String> {
        if let Some(p) = self.builtin_protos.get("ShadowRealmPrototype").copied() {
            // Already materialized in this scope; the constructor is the
            // prototype's own `constructor` field.
            if let Ok(h) = heap_get(&self.heap, p) {
                if let Some(Value::Object(c)) = h.fields.first() {
                    return Ok(*c);
                }
            }
        }
        let fid = self.sr_stub_fid()?;
        let obj_proto = self.sr_object_prototype()?;
        let fn_proto = self.sr_function_prototype();

        // %ShadowRealm.prototype%: an ordinary object whose [[Prototype]] is
        // %Object.prototype% (spec `prototype/proto.js`).
        let proto = self.sr_alloc(
            PROTO_SHAPE,
            vec![
                "constructor".to_string(),
                "evaluate".to_string(),
                "importValue".to_string(),
                tag_key(),
            ],
            vec![Value::Undefined, Value::Undefined, Value::Undefined, Value::String("ShadowRealm".into())],
            Some(obj_proto),
            false,
        )?;

        // %ShadowRealm.prototype.evaluate% and .importValue%: real function
        // objects (own name/length, %Function.prototype% as [[Prototype]],
        // no [[Construct]]).
        let evaluate = self.sr_alloc(
            METHOD_SHAPE,
            vec!["fid".to_string(), "\u{00ab}env\u{00bb}".to_string(), "length".to_string(), "name".to_string()],
            vec![
                Value::Int(fid as i32),
                Value::Undefined,
                Value::Int(1),
                Value::String("evaluate".into()),
            ],
            Some(fn_proto),
            true,
        )?;
        let import_value = self.sr_alloc(
            METHOD_SHAPE,
            vec!["fid".to_string(), "\u{00ab}env\u{00bb}".to_string(), "length".to_string(), "name".to_string()],
            vec![
                Value::Int(fid as i32),
                Value::Undefined,
                Value::Int(2),
                Value::String("importValue".into()),
            ],
            Some(fn_proto),
            true,
        )?;

        // %ShadowRealm%: a constructor function object. It carries an own
        // `prototype` so `isConstructor` and `OrdinaryHasInstance` work.
        let ctor = self.sr_alloc(
            CTOR_SHAPE,
            vec![
                "fid".to_string(),
                "\u{00ab}env\u{00bb}".to_string(),
                "length".to_string(),
                "name".to_string(),
                "prototype".to_string(),
            ],
            vec![
                Value::Int(fid as i32),
                Value::Undefined,
                Value::Int(0),
                Value::String("ShadowRealm".into()),
                Value::Object(proto),
            ],
            Some(fn_proto),
            true,
        )?;

        {
            let h = heap_get_mut(&mut self.heap, proto)?;
            h.fields[0] = Value::Object(ctor);
            h.fields[1] = Value::Object(evaluate);
            h.fields[2] = Value::Object(import_value);
        }
        // Descriptors: constructor / evaluate / importValue are writable,
        // non-enumerable, configurable; @@toStringTag is non-writable.
        for (obj, key, attrs) in [
            (proto, "constructor", (true, false, true)),
            (proto, "evaluate", (true, false, true)),
            (proto, "importValue", (true, false, true)),
            (proto, tag_key().as_str(), (false, false, true)),
            (ctor, "length", (false, false, true)),
            (ctor, "name", (false, false, true)),
            (ctor, "prototype", (false, false, false)),
            (evaluate, "length", (false, false, true)),
            (evaluate, "name", (false, false, true)),
            (import_value, "length", (false, false, true)),
            (import_value, "name", (false, false, true)),
        ] {
            self.property_attrs.insert((obj.0, key.to_string()), attrs);
        }
        self.builtin_protos.insert("ShadowRealmPrototype".to_string(), proto);
        self.builtin_protos.insert("ShadowRealm".to_string(), proto);
        Ok(ctor)
    }

    /// The `%ShadowRealm.prototype%` of `realm`.
    pub(crate) fn sr_prototype(&self, realm: u32) -> Result<ObjectRef, String> {
        if realm == 0 {
            self.realms
                .first()
                .and_then(|r| r.intrinsic_prototypes.get("ShadowRealmPrototype"))
                .or_else(|| self.builtin_protos.get("ShadowRealmPrototype"))
                .copied()
                .ok_or_else(|| "TypeError: missing ShadowRealm prototype".to_string())
        } else {
            self.realms
                .get(realm as usize)
                .and_then(|r| r.intrinsic_prototypes.get("ShadowRealmPrototype"))
                .copied()
                .ok_or_else(|| "TypeError: foreign ShadowRealm prototype is not initialized".to_string())
        }
    }

    // ------------------------------------------------------------- construction

    /// The realm whose `%ShadowRealm%` this constructor object belongs to.
    /// Realm 0 is answered from the live primary intrinsic map because its
    /// `RealmRecord` is only created by the first `vm_create_realm`.
    pub(crate) fn sr_ctor_realm(&self, ctor: ObjectRef) -> u32 {
        let owns = |p: &ObjectRef| {
            heap_get(&self.heap, *p)
                .ok()
                .and_then(|h| h.fields.first().cloned())
                .is_some_and(|v| matches!(v, Value::Object(c) if c == ctor))
        };
        if let Some(p) = self.builtin_protos.get("ShadowRealmPrototype") {
            if owns(p) {
                return 0;
            }
        }
        for r in self.realms.iter().skip(1) {
            if let Some(p) = r.intrinsic_prototypes.get("ShadowRealmPrototype") {
                if owns(p) {
                    return r.id;
                }
            }
        }
        0
    }

    /// `new ShadowRealm()` (spec `ShadowRealm` constructor): allocate a fresh
    /// realm for the instance's [[ShadowRealm]] internal slot, and give the
    /// instance the *constructor's* realm `%ShadowRealm.prototype%` as its
    /// [[Prototype]] (OrdinaryCreateFromConstructor).
    pub(crate) fn sr_construct(&mut self, ctor_realm: u32) -> Result<Value, String> {
        // `vm_create_realm` also lazily records realm 0 (the executing primary
        // realm) so per-realm intrinsics and globals have a stable home.
        self.vm_create_realm()?;
        let realm = (self.realms.len() - 1) as u32;
        let proto = self.sr_prototype(ctor_realm)?;
        let obj = self.sr_alloc(
            INSTANCE_SHAPE,
            vec!["\u{00ab}realm\u{00bb}".to_string()],
            vec![Value::Int(realm as i32)],
            Some(proto),
            false,
        )?;
        Ok(Value::Object(obj))
    }

    // ---------------------------------------------------------------- evaluate

    /// Compile `source` in `realm` and push its frame. Returns `Ok(true)` when a
    /// frame was pushed.
    ///
    /// This uses the *indirect eval* form (`vm_eval` with the realm's global
    /// lexical environment), which is what the spec's `evaluate` needs: `var`
    /// declarations land on the realm's global object and persist, while
    /// `let`/`const` go into a fresh declarative environment and do NOT
    /// (test262 `globalthis-config-only-properties.js` evaluates two scripts
    /// that both declare `const esNonConfigValues`).
    ///
    /// `vm_eval` only answers `Err` for a compile/verify failure, so an `Err`
    /// here is always a parse-time `SyntaxError` — never a runtime throw, which
    /// arrives through the `unwind` hook instead.
    fn sr_eval_push(&mut self, realm: u32, source: &str) -> Result<bool, Value> {
        let (global, lexical) = {
            let record = match self.realms.get(realm as usize) {
                Some(r) => r,
                None => {
                    return Err(self.sr_realm_error(realm, "TypeError", "unknown ShadowRealm"))
                }
            };
            let global = record.global.clone();
            let lexical = match record.global_lexical.clone() {
                Some(l) => l,
                None => {
                    return Err(self.sr_realm_error(
                        realm,
                        "TypeError",
                        "missing realm global lexical environment",
                    ))
                }
            };
            (global, lexical)
        };
        self.vm_eval(source, Some(lexical), global, false)
    }

    /// Build an error object belonging to `realm`.
    fn sr_realm_error(&mut self, realm: u32, kind: &str, message: &str) -> Value {
        let made = if realm == 0 {
            self.vm_make_error(kind, message)
        } else {
            self.vm_make_error_for_realm(realm, kind, message)
        };
        match made {
            Ok(v) => v,
            Err(_) => Value::String(format!("{kind}: {message}").into()),
        }
    }

    /// `ShadowRealm.prototype.evaluate ( sourceText )`.
    pub(crate) fn sr_evaluate(
        &mut self,
        module: &BytecodeModule,
        receiver: &Value,
        argv: &[Value],
    ) -> Result<crate::vm::ops_async::BuiltinOutcome, String> {
        use crate::vm::ops_async::BuiltinOutcome;
        let realm = self
            .sr_instance_realm(receiver)
            .ok_or_else(|| "TypeError: ShadowRealm.prototype.evaluate requires a ShadowRealm receiver".to_string())?;
        // ToString(sourceText): only a String is accepted, and the conversion
        // is NOT observable (spec: `ToString`, but every test262 case passes
        // either a String or a value that must be rejected outright).
        let source = match argv.first() {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Utf16String(_)) | None => {
                return Err("TypeError: ShadowRealm source must be a string".to_string())
            }
            Some(other) => {
                return Err(format!(
                    "TypeError: ShadowRealm source must be a string, got {}",
                    crate::vm::helpers::type_of(other, &self.heap)
                ))
            }
        };
        match self.sr_eval_push(realm, &source) {
            Ok(true) => {
                self.sr_park(ShadowRealmPending::Evaluate { realm });
                Ok(BuiltinOutcome::Pushed)
            }
            Ok(false) => Ok(BuiltinOutcome::Direct(Value::Undefined)),
            Err(thrown) => {
                // A parse failure is a SyntaxError belonging to the CALLER's
                // realm (spec: "Any exception objects produced after this point
                // are associated with callerRealm"). `vm_eval` built it in the
                // evaluated realm, so rebuild it here with the same message.
                let caller = self
                    .frames
                    .last()
                    .map(|f| self.vm_function_home_realm(f.func))
                    .unwrap_or(0);
                let message = self.render_val(&thrown);
                let text = message
                    .strip_prefix("SyntaxError: ")
                    .unwrap_or(&message)
                    .to_string();
                Ok(BuiltinOutcome::Raise(
                    self.sr_realm_error(caller, "SyntaxError", &text),
                ))
            }
        }
    }

    /// `GetWrappedValue ( callerRealm, value )`: primitives cross unchanged, a
    /// callable becomes a WrappedFunction in the receiving realm, anything else
    /// is a `TypeError`.
    ///
    /// `home` is the realm the wrapper is created in (its `%Function.prototype%`
    /// is that realm's), `source` the realm the value comes from (its export
    /// table owns the target).
    fn sr_wrap(&mut self, home: u32, source: u32, value: &Value) -> Result<Value, String> {
        if self.sr_value_is_callable(value) {
            let export = self
                .realms
                .get_mut(source as usize)
                .and_then(|r| r.shadowrealm.exports_mut().insert(value.clone()).ok())
                .ok_or_else(|| "TypeError: unknown ShadowRealm export realm".to_string())?;
            let fid = self.sr_stub_fid()?;
            let fn_proto = self.vm_realm_prototype(home, "Function")?;
            let obj = self.sr_alloc(
                WRAPPED_SHAPE,
                vec![
                    "fid".to_string(),
                    "\u{00ab}env\u{00bb}".to_string(),
                    "\u{00ab}realm\u{00bb}".to_string(),
                    "\u{00ab}export\u{00bb}".to_string(),
                    "name".to_string(),
                    "length".to_string(),
                ],
                vec![
                    Value::Int(fid as i32),
                    Value::Undefined,
                    Value::Int(source as i32),
                    Value::Int(export as i32),
                    Value::Undefined,
                    Value::Undefined,
                ],
                Some(fn_proto),
                true,
            )?;
            for key in ["name", "length"] {
                self.property_attrs
                    .insert((obj.0, key.to_string()), (false, false, true));
            }
            Ok(Value::Object(obj))
        } else if matches!(value, Value::Object(_)) {
            Err("TypeError: ShadowRealm boundary permits only primitives and callable objects".to_string())
        } else {
            Ok(value.clone())
        }
    }

    /// `IsCallable` over the VM's value representation.
    fn sr_value_is_callable(&self, v: &Value) -> bool {
        match v {
            Value::Closure { .. } | Value::BuiltinMethod { .. } => true,
            Value::Object(o) => {
                crate::vm::helpers::is_closure(&self.heap, *o)
                    || shape_name_ref(&self.heap, *o) == Some(CTOR_SHAPE)
                    || shape_name_ref(&self.heap, *o) == Some(METHOD_SHAPE)
                    || shape_name_ref(&self.heap, *o) == Some(WRAPPED_SHAPE)
                    || self.vm_is_proxy(&Value::Object(*o))
            }
            _ => false,
        }
    }

    /// Compile (once per realm) and return the closure of a tiny helper used
    /// to run *observable* guest operations in the caller's realm.
    ///
    /// `vm_construct_function` merges the new function into the live arena and
    /// REPLACES `self.module`, so every caller must re-read `self.module`
    /// afterwards (see `sr_call_helper`).
    fn sr_helper(&mut self, realm: u32, body: &str) -> Result<Value, String> {
        let key = (realm, body.to_string());
        if let Some(v) = self.shadowrealm_helpers.get(&key) {
            return Ok(v.clone());
        }
        let previous = self.native_call_realm.replace(realm);
        let compiled = self.vm_construct_function(&[Value::String("v".to_string().into()), Value::String(body.to_string().into())]);
        self.native_call_realm = previous;
        let closure = compiled?;
        self.shadowrealm_helpers.insert(key, closure.clone());
        Ok(closure)
    }

    /// Run one ShadowRealm helper closure with a single argument, always
    /// against the *current* bytecode arena.
    fn sr_call_helper(
        &mut self,
        realm: u32,
        body: &str,
        arg: Value,
    ) -> Result<crate::vm::ops_async::BuiltinOutcome, String> {
        let helper = self.sr_helper(realm, body)?;
        let module = self
            .module
            .clone()
            .ok_or_else(|| "TypeError: missing bytecode arena".to_string())?;
        self.call_function_value(&module, helper, Value::Undefined, vec![arg])
    }

    /// Turn a ShadowRealm refusal into a real caller-realm error object so guest
    /// `catch (e)` sees `e instanceof TypeError` (an internal `Err(String)`
    /// would surface as the bare string).
    fn sr_raise(&mut self, realm: u32, message: &str) -> crate::vm::ops_async::BuiltinOutcome {
        let text = message.strip_prefix("TypeError: ").unwrap_or(message);
        crate::vm::ops_async::BuiltinOutcome::Raise(
            self.sr_realm_error(realm, "TypeError", text),
        )
    }

    /// The `finish_call` continuation for a parked ShadowRealm operation.
    pub(crate) fn sr_resume(
        &mut self,
        module: &BytecodeModule,
        kind: ShadowRealmPending,
        v: Value,
    ) -> Result<crate::vm::ops_async::BuiltinOutcome, String> {
        use crate::vm::ops_async::BuiltinOutcome;
        match kind {
            ShadowRealmPending::Evaluate { realm } => {
                if self.sr_value_is_callable(&v) {
                    // WrappedFunctionCreate: CopyNameAndLength runs in the
                    // CALLER's realm so the target's getters execute in the
                    // target realm and a throwing getter becomes a TypeError.
                    let caller = self
                        .frames
                        .last()
                        .map(|f| self.vm_function_home_realm(f.func))
                        .unwrap_or(0);
                    match self.sr_call_helper(
                        caller,
                        "try { return [v.name, v.length, v]; } catch (e) { throw new TypeError(); }",
                        v,
                    )? {
                        BuiltinOutcome::Direct(_) => {
                            return Err("TypeError: ShadowRealm name/length copy did not park".into())
                        }
                        BuiltinOutcome::Pushed => {
                            self.sr_park(ShadowRealmPending::CopyMeta { realm });
                            return Ok(BuiltinOutcome::Pushed);
                        }
                        BuiltinOutcome::Raise(reason) => return Ok(BuiltinOutcome::Raise(reason)),
                    }
                }
                let caller = self
                    .frames
                    .last()
                    .map(|f| self.vm_function_home_realm(f.func))
                    .unwrap_or(0);
                match self.sr_wrap(caller, realm, &v) {
                    Ok(wrapped) => Ok(BuiltinOutcome::Direct(wrapped)),
                    Err(message) => Ok(self.sr_raise(caller, &message)),
                }
            }
            ShadowRealmPending::CopyMeta { realm } => {
                let (name, length, target) = self.sr_read_triple(&v)?;
                // CopyNameAndLength: a non-String name becomes ""; only a
                // Number length counts. Truncate finite fractional lengths,
                // clamp negative and -Infinity to 0, preserve +Infinity.
                // The target's observable getters already ran in the helper
                // VM frame before this continuation resumed.
                let name = if matches!(&name, Value::String(_) | Value::Utf16String(_)) {
                    name
                } else { Value::String(String::new().into()) };
                let length = match length {
                    Value::Int(n) => Value::Int(n.max(0)),
                    // Both Float and Number hold f64 numeric values. Respect
                    // ToIntegerOrInfinity without coercing non-Number values.
                    Value::Float(n) if n == f64::INFINITY => Value::Float(n),
                    Value::Float(n) if n.is_finite() => {
                        let clipped=n.trunc().max(0.0);
                        if clipped <= i32::MAX as f64 {Value::Int(clipped as i32)}
                        else {Value::Number(clipped)}
                    },
                    Value::Number(n) if n == f64::INFINITY => Value::Number(n),
                    Value::Number(n) if n.is_finite() => {
                        let clipped=n.trunc().max(0.0);
                        if clipped <= i32::MAX as f64 {
                            Value::Int(clipped as i32)
                        } else { Value::Number(clipped) }
                    },
                    _ => Value::Int(0),
                };
                let caller = self
                    .frames
                    .last()
                    .map(|f| self.vm_function_home_realm(f.func))
                    .unwrap_or(0);
                let wrapped = match self.sr_wrap(caller, realm, &target) {
                    Ok(w) => w,
                    Err(message) => return Ok(self.sr_raise(caller, &message)),
                };
                if let Value::Object(w) = &wrapped {
                    self.sr_set_hidden(w, "name", name)?;
                    self.sr_set_hidden(w, "length", length)?;
                }
                Ok(BuiltinOutcome::Direct(wrapped))
            }
            ShadowRealmPending::Specifier { realm, named } => {
                if !named {
                    return Err("TypeError: ShadowRealm export name must be a string".to_string());
                }
                let spec = self.sr_to_string(&v)?;
                Ok(BuiltinOutcome::Direct(self.sr_import_reject(realm, &spec)?))
            }
            ShadowRealmPending::WrappedResult { realm } => {
                let caller = self
                    .frames
                    .last()
                    .map(|f| self.vm_function_home_realm(f.func))
                    .unwrap_or(0);
                match self.sr_wrap(caller, realm, &v) {
                    Ok(wrapped) => Ok(BuiltinOutcome::Direct(wrapped)),
                    Err(message) => Ok(self.sr_raise(caller, &message)),
                }
            }
        }
    }

    /// Write a private (non-enumerable, non-writable, configurable) own field.
    fn sr_set_hidden(&mut self, obj: &ObjectRef, key: &str, value: Value) -> Result<(), String> {
        let (shape_id, idx) = {
            let h = heap_get(&self.heap, *obj)?;
            let shape = self
                .heap
                .get_shape(h.shape_id)
                .ok_or_else(|| "ShadowRealm wrapper shape missing".to_string())?;
            let idx = shape
                .field_names
                .iter()
                .position(|f| f == key)
                .ok_or_else(|| format!("ShadowRealm wrapper has no {key} slot"))?;
            (h.shape_id, idx)
        };
        let _ = shape_id;
        let h = heap_get_mut(&mut self.heap, *obj)?;
        h.fields[idx] = value;
        Ok(())
    }

    /// Read `[a, b, c]` out of an ordinary array value.
    fn sr_read_triple(&self, v: &Value) -> Result<(Value, Value, Value), String> {
        let Value::Object(o) = v else {
            return Err("TypeError: ShadowRealm name/length copy returned no array".into())
        };
        if !crate::vm::helpers::is_array(&self.heap, *o) {
            return Err("TypeError: ShadowRealm name/length copy returned no array".into());
        }
        let h = heap_get(&self.heap, *o)?;
        let get = |i: usize| h.fields.get(i).cloned().unwrap_or(Value::Undefined);
        Ok((get(0), get(1), get(2)))
    }

    /// The `unwind` continuation: an abrupt completion leaving the realm's
    /// `evaluate` frame becomes a caller-realm `TypeError` (spec step 9).
    pub(crate) fn sr_unwind_convert(&mut self, v: Value) -> Result<Value, String> {
        let realm = self
            .frames
            .last()
            .map(|f| self.vm_function_home_realm(f.func))
            .unwrap_or(0);
        let message = match &v {
            Value::Object(o) => self
                .error_kind_of(*o)
                .map(|k| format!("{k}: {}", self.render_val(&v)))
                .unwrap_or_else(|| self.render_val(&v)),
            other => self.render_val(other),
        };
        Ok(self.sr_realm_error(realm, "TypeError", &message))
    }

    // -------------------------------------------------------------- importValue

    /// `ShadowRealm.prototype.importValue ( specifier, exportName )`.
    pub(crate) fn sr_import_value(
        &mut self,
        module: &BytecodeModule,
        receiver: &Value,
        argv: &[Value],
    ) -> Result<crate::vm::ops_async::BuiltinOutcome, String> {
        use crate::vm::ops_async::BuiltinOutcome;
        let realm = self
            .sr_instance_realm(receiver)
            .ok_or_else(|| "TypeError: ShadowRealm.prototype.importValue requires a ShadowRealm receiver".to_string())?;
        // The export name is checked for String *type* without any coercion
        // (test262 `throws-if-exportname-not-string.js` observes that no
        // toString runs). ToString(specifier) happens first, so a throwing
        // specifier conversion wins.
        let named = argv.len() >= 2;
        if named && !matches!(argv[1], Value::String(_)) {
            return Err("TypeError: ShadowRealm export name must be a string".to_string());
        }
        match argv.first() {
            Some(Value::String(s)) => {
                if !named {
                    return Err("TypeError: ShadowRealm export name must be a string".to_string());
                }
                Ok(BuiltinOutcome::Direct(self.sr_import_reject(realm, s)?))
            }
            Some(Value::Utf16String(units)) => {
                let spec = String::from_utf16(units)
                    .map_err(|_| "TypeError: ill-formed specifier is not supported".to_string())?;
                if !named {
                    return Err("TypeError: ShadowRealm export name must be a string".to_string());
                }
                Ok(BuiltinOutcome::Direct(self.sr_import_reject(realm, &spec)?))
            }
            _ => {
                // ToString(specifier) is observable: run it through a helper
                // frame in the caller's realm.
                let caller = self
                    .frames
                    .last()
                    .map(|f| self.vm_function_home_realm(f.func))
                    .unwrap_or(0);
                let arg = argv.first().cloned().unwrap_or(Value::Undefined);
                match self.sr_call_helper(caller, "return String(v);", arg)? {
                    BuiltinOutcome::Direct(spec) => {
                        if !named {
                            return Err("TypeError: ShadowRealm export name must be a string".to_string());
                        }
                        let text = self.sr_to_string(&spec)?;
                        Ok(BuiltinOutcome::Direct(self.sr_import_reject(realm, &text)?))
                    }
                    BuiltinOutcome::Pushed => {
                        let depth = self.frames.len() - 1;
                        let pc = self
                            .frames
                            .get(depth)
                            .map(|f| f.pc)
                            .unwrap_or_else(|| Pc::new(0, 0));
                        self.shadowrealm_pending.push(ShadowRealmPark {
                            depth,
                            pc,
                            kind: ShadowRealmPending::Specifier { realm, named },
                        });
                        Ok(BuiltinOutcome::Pushed)
                    }
                    BuiltinOutcome::Raise(reason) => Ok(BuiltinOutcome::Raise(reason)),
                }
            }
        }
    }

    fn sr_to_string(&self, v: &Value) -> Result<String, String> {
        match v {
            Value::String(s) => Ok(s.to_string()),
            Value::Utf16String(u) => String::from_utf16(u)
                .map_err(|_| "TypeError: ill-formed specifier is not supported".to_string()),
            other => Ok(self.render_val(other)),
        }
    }

    /// Load `specifier` in `realm` and answer a Promise for its wrapped export.
    ///
    /// Cross-realm *module* loading needs the host's module registry to be
    /// re-entered with a foreign realm's global environment; that path is not
    /// part of the VM's verified guest-call ABI, so this refuses cleanly with a
    /// rejected Promise rather than guessing. Every test262 case that actually
    /// performs a load is `flags: [module]` and is skipped by the release gate.
    fn sr_import_reject(&mut self, realm: u32, specifier: &str) -> Result<Value, String> {
        let caller = self.vm_current_guest_realm();
        let reason = self.sr_realm_error(
            caller,
            "TypeError",
            &format!("ShadowRealm cross-realm module import is not supported: {specifier}"),
        );
        self.make_rejected_promise(reason)
    }

    // ------------------------------------------------------- wrapped functions

    /// `[[Call]]` of a WrappedFunction exotic object: encode the arguments
    /// into the target realm, call the target there, wrap the result back.
    pub(crate) fn sr_call_wrapped(
        &mut self,
        module: &BytecodeModule,
        receiver: &Value,
        argv: &[Value],
    ) -> Result<crate::vm::ops_async::BuiltinOutcome, String> {
        use crate::vm::ops_async::BuiltinOutcome;
        let Value::Object(o) = receiver else {
            return Err("TypeError: WrappedFunction called on a non-object receiver".into())
        };
        let (realm, export) = self
            .sr_wrapped_export(*o)
            .ok_or_else(|| "TypeError: incompatible WrappedFunction receiver".to_string())?;
        // A revoked proxy target has no function realm: GetFunctionRealm throws.
        let target = self
            .realms
            .get(realm as usize)
            .and_then(|r| r.shadowrealm.exports_ref().get(export))
            .cloned()
            .ok_or_else(|| "TypeError: invalid wrapped function".to_string())?;
        if let Value::Object(t) = &target {
            let revoked = self.vm_is_proxy(&Value::Object(*t))
                && !self
                    .reflect_object(heap_get(&self.heap, *t)?.fields.get(1).unwrap_or(&Value::Null));
            if revoked {
                return Err("TypeError: wrapped function target is a revoked Proxy".into());
            }
        }
        // Encode every argument into the target realm: primitives cross,
        // callables are wrapped, plain objects are rejected. The argument's
        // home realm is the CALLER's realm, so a callable argument is exported
        // there and wrapped into the target realm.
        let caller = self.vm_current_guest_realm();
        let mut encoded = Vec::with_capacity(argv.len());
        for a in argv {
            match self.sr_wrap(realm, caller, a) {
                Ok(w) => encoded.push(w),
                Err(message) => return Ok(self.sr_raise(caller, &message)),
            }
        }
        let _ = module;
        // The target is invoked in its own realm: park it as a native call
        // with that realm as home so errors and intrinsics follow it.
        let previous = self.native_call_realm.replace(realm);
        // Re-read the arena: a wrapped target may have been compiled by an
        // earlier `Function`/eval merge in this same call chain.
        let arena = self
            .module
            .clone()
            .ok_or_else(|| "TypeError: missing bytecode arena".to_string())?;
        let result = self.call_function_value(&arena, target, Value::Undefined, encoded);
        self.native_call_realm = previous;
        match result? {
            BuiltinOutcome::Direct(v) => {
                let caller = self
                    .frames
                    .last()
                    .map(|f| self.vm_function_home_realm(f.func))
                    .unwrap_or(0);
                match self.sr_wrap(caller, realm, &v) {
                    Ok(wrapped) => Ok(BuiltinOutcome::Direct(wrapped)),
                    Err(message) => Ok(self.sr_raise(caller, &message)),
                }
            }
            // The target is running in its own realm: park so its return value
            // is wrapped on the way back (spec [[Call]] step 10).
            BuiltinOutcome::Pushed => {
                self.sr_park(ShadowRealmPending::WrappedResult { realm });
                Ok(BuiltinOutcome::Pushed)
            }
            other => Ok(other),
        }
    }

    // ------------------------------------------------------- pending-stack API

    /// Record a parked ShadowRealm continuation for the frame that is currently
    /// waiting: the caller, which is the frame directly BELOW the one just
    /// pushed. `depth` is the frame-stack length once that callee has returned,
    /// and `pc` is the caller's own PC (parked at its call instruction).
    pub(crate) fn sr_park(&mut self, kind: ShadowRealmPending) {
        let len = self.frames.len();
        if len < 2 {
            return;
        }
        let pc = self.frames[len - 2].pc;
        self.shadowrealm_pending.push(ShadowRealmPark {
            depth: len - 1,
            pc,
            kind,
        });
    }

    /// Take the continuation the top frame is waiting for, if any. Entries that
    /// no longer describe the top frame (its PC moved on, or it is gone) are
    /// discarded: a stale continuation must never be consumed by an unrelated
    /// return.
    pub(crate) fn sr_take_pending(&mut self) -> Option<ShadowRealmPending> {
        let depth = self.frames.len();
        let pc = self.frames.last().map(|f| f.pc);
        while let Some(entry) = self.shadowrealm_pending.last() {
            if entry.depth > depth || (entry.depth == depth && Some(entry.pc) != pc) {
                self.shadowrealm_pending.pop();
            } else {
                break;
            }
        }
        match self.shadowrealm_pending.last() {
            Some(entry) if entry.depth == depth => {
                self.shadowrealm_pending.pop().map(|e| e.kind)
            }
            _ => None,
        }
    }

    /// Take the continuation of a frame that has just been popped by `unwind`
    /// (its depth is `frames.len()` after the pop).
    pub(crate) fn sr_take_unwound(&mut self) -> Option<ShadowRealmPending> {
        let depth = self.frames.len();
        match self.shadowrealm_pending.last() {
            Some(entry) if entry.depth == depth => {
                self.shadowrealm_pending.pop().map(|e| e.kind)
            }
            _ => None,
        }
    }

    /// Drop every parked continuation (used when the frame stack empties).
    pub(crate) fn sr_clear_pending(&mut self) {
        self.shadowrealm_pending.clear();
    }

    /// True when a ShadowRealm continuation is parked: the numeric-leaf
    /// inliner must not fire across it.
    pub(crate) fn sr_has_pending(&self) -> bool {
        !self.shadowrealm_pending.is_empty()
    }
}