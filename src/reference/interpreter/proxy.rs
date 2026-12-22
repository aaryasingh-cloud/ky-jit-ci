//! Proxy exotic objects (ES §10.5) — basic internal-method traps.
//!
//! Scope (deliberately small): the `get`, `set`, `has`, `deleteProperty`,
//! `apply` and `construct` traps, plus `Proxy.revocable`. The remaining
//! traps (`ownKeys`, `getOwnPropertyDescriptor`, `defineProperty`,
//! `getPrototypeOf`, `setPrototypeOf`, `isExtensible`, `preventExtensions`)
//! are out of scope and keep their current default behavior.
//!
//! Representation: a Proxy is a heap object of shape `"Proxy"` with fields
//! `[target, handler]` (allocated by the `Proxy` constructor arm in
//! `interpreter.rs`). Revocation is recorded in the `array_named` side
//! table under the key `"«revoked»"` — proxies are never arrays, so that
//! slot is unused for them.
//!
//! Every trap is invoked through the interpreter's normal call machinery
//! (`call_scoped`) with `this` bound to the handler, exactly like any other
//! JS closure. A missing trap (`undefined`) falls back to forwarding the
//! operation to the target. A revoked proxy throws a `TypeError` on every
//! trap. Only the cheap invariants are enforced; the expensive ones
//! (non-extensible target + `ownKeys`, descriptor invariants, …) are
//! intentionally skipped in this slice.

use super::{BinOp, Interpreter, ObjectRef, Value};
use crate::ir::types::ElemKind;

/// Side-table key marking a revoked proxy.
const REVOKED_KEY: &str = "«revoked»";

/// Guard against pathological proxy→proxy trap recursion (a handler that
/// is itself a proxy whose handler is the first proxy, …). The call-depth
/// limit does not cover `get_prop` recursion, so keep a local counter.
thread_local! {
    static TRAP_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Interpreter {
    /// Is `o` a Proxy exotic object?
    pub(crate) fn is_proxy_obj(&self, o: &ObjectRef) -> bool {
        self.heap
            .get_shape(self.heap.get(*o).shape_id)
            .map(|s| s.name == "Proxy")
            .unwrap_or(false)
    }

    pub(super) fn array_is_array(&self,v:&Value)->Result<bool,String>{
        let mut v=v.clone();for _ in 0..256{
            if let Value::Object(o)=v{
                if self.is_proxy_obj(&o){
                    if self.proxy_is_revoked(o){return Err(Self::revoked_err("IsArray"));}
                    v=self.proxy_parts(o).0;continue;
                }
                return Ok(self.ordinary_array(&Value::Object(o))||self.shape_name(o).as_deref()==Some("ArrayPrototype"));
            }
            return Ok(false);
        }
        Err("RangeError: proxy nesting limit".into())
    }
    /// The `(target, handler)` fields of a Proxy object.
    fn proxy_parts(&self, o: ObjectRef) -> (Value, Value) {
        let obj = self.heap.get(o);
        (
            obj.fields.first().cloned().unwrap_or(Value::Undefined),
            obj.fields.get(1).cloned().unwrap_or(Value::Undefined),
        )
    }

    /// Has this proxy been revoked (`Proxy.revocable` + `revoke()`)?
    fn proxy_is_revoked(&self, o: ObjectRef) -> bool {
        self.array_named
            .get(&o.0)
            .map(|m| matches!(m.get(REVOKED_KEY), Some(Value::Bool(true))))
            .unwrap_or(false)
    }

    /// The `TypeError` every trap on a revoked proxy throws.
    fn revoked_err(trap: &str) -> String {
        format!("TypeError: Cannot perform '{trap}' on a proxy that has been revoked")
    }

    /// `new Proxy(target, handler)` / `Proxy.revocable(target, handler)`:
    /// both arguments must be objects, and neither may be a revoked proxy.
    pub(crate) fn proxy_check_args(&mut self, target: &Value, handler: &Value) -> Result<(), String> {
        // Note: a revoked proxy as target/handler does NOT throw here —
        // ProxyCreate only requires Object-ness; the revoked check fires
        // when a trap is invoked (verified against node v22.23.5 and
        // test262 create-{target,handler}-is-revoked-proxy.js).
        for (v, what) in [(target, "target"), (handler, "handler")] {
            if !self.property_is_object(v){return Err(format!("TypeError: proxy {what} must be object"));}
            match v {
                // Functions are objects too (closures / builtin methods).
                Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. } => {}
                _ => {
                    return Err(format!(
                        "TypeError: Cannot create proxy with a non-object as {what}"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Allocate a fresh Proxy object wrapping `(target, handler)`.
    fn alloc_proxy(&mut self, target: Value, handler: Value) -> ObjectRef {
        let shape = self.heap.create_shape(
            "Proxy".into(),
            vec!["target".into(), "handler".into()],
            vec![],
            0,
            ElemKind::PackedObject,
        );
        let o = self.heap.allocate(shape, 2);
        self.heap.get_mut(o).fields[0] = target;
        self.heap.get_mut(o).fields[1] = handler;
        o
    }

    /// Is `v` a constructor (usable as a proxy target for `new`)?
    pub(super) fn is_constructible_value(&self, v: &Value) -> bool {
        match v {
            Value::Closure { .. } | Value::BuiltinMethod { .. } => self.is_ctor_value(v),
            Value::Object(o) => {
                matches!(self.shape_name(*o).as_deref(),Some("Class"|"TypedArray"))
                    || (self.is_proxy_obj(o) && self.is_constructible_value(&self.proxy_parts(*o).0))
            }
            _ => false,
        }
    }

    /// Is the proxy's target callable, making the proxy itself callable?
    pub(crate) fn is_proxy_callable(&self, o: &ObjectRef) -> bool {
        if !self.is_proxy_obj(o) {
            return false;
        }
        let (target, _) = self.proxy_parts(*o);
        match &target {
            Value::Closure { .. } | Value::BuiltinMethod { .. } => self.is_callable(&target),
            Value::Object(t) => {
                self.shape_name(*t).as_deref() == Some("Class")
                    || (self.is_proxy_obj(t) && self.is_proxy_callable(t))
            }
            _ => false,
        }
    }

    /// Normalize a property key for trap arguments: numbers become their
    /// canonical numeric string (ES §6.1.7); strings/symbols pass through.
    fn proxy_key(key: &Value) -> Value {
        match key {
            Value::Number(n) => Value::String(super::js_number_key(*n).into()),
            other => other.clone(),
        }
    }

    /// Call the handler's `trap` with `args`, `this` = handler.
    /// `Ok(None)` = the trap is `undefined` → the caller forwards to the
    /// target (the default internal-method behavior).
    fn proxy_call_trap(
        &mut self,
        proxy: ObjectRef,
        trap: &str,
        args: Vec<Value>,
    ) -> Result<Option<Value>, String> {
        if self.proxy_is_revoked(proxy) {
            return Err(Self::revoked_err(trap));
        }
        let depth = TRAP_DEPTH.with(|d| {
            let n = d.get() + 1;
            d.set(n);
            n
        });
        if depth > 64 {
            TRAP_DEPTH.with(|d| d.set(d.get() - 1));
            return Err("RangeError: proxy trap recursion limit exceeded".into());
        }
        let result = self.proxy_call_trap_inner(proxy, trap, args);
        TRAP_DEPTH.with(|d| d.set(d.get() - 1));
        result
    }

    fn proxy_call_trap_inner(
        &mut self,
        proxy: ObjectRef,
        trap: &str,
        args: Vec<Value>,
    ) -> Result<Option<Value>, String> {
        let (_, handler) = self.proxy_parts(proxy);
        if !matches!(
            handler,
            Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. }
        ) {
            // Construction validation should have caught this; refuse cleanly.
            return Err("TypeError: Cannot create proxy with a non-object as handler".into());
        }
        let trap_fn = self.get_prop(handler.clone(), Value::String(trap.into()))?;
        match trap_fn {
            // GetMethod (ES §7.3.9): both `undefined` and `null` mean
            // "no trap" → the caller forwards to the target.
            Value::Undefined | Value::Null => Ok(None),
            f if self.is_callable(&f) => {
                let r = self.call_scoped(f, args, Some(handler))?;
                Ok(Some(r))
            }
            _ => Err(format!("TypeError: proxy trap '{trap}' is not a function")),
        }
    }

    /// [[Get]] hook for `get_prop`: `p.x` / `p[k]`. `Ok(None)` = not a proxy.
    pub(crate) fn proxy_get_hook(
        &mut self,
        obj: &Value,
        key: &Value,
    ) -> Result<Option<Value>, String> {
        let Value::Object(o) = obj else { return Ok(None) };
        let recv = obj.clone();
        self.proxy_get_hook_recv(o, key, &recv)
    }

    /// [[Get]] with an explicit receiver (used when the proxy appears in
    /// the prototype chain: the receiver is the original object).
    /// `Ok(None)` = not a proxy.
    pub(crate) fn proxy_get_hook_recv(
        &mut self,
        o: &ObjectRef,
        key: &Value,
        receiver: &Value,
    ) -> Result<Option<Value>, String> {
        if !self.is_proxy_obj(o) {
            return Ok(None);
        }
        let o = *o;
        let key = Self::proxy_key(key);
        let (target, _) = self.proxy_parts(o);
        // [[Get]] passes (target, P, Receiver).
        match self.proxy_call_trap(o, "get", vec![target.clone(), key.clone(), receiver.clone()])? {
            Some(v) => {
                if let Some(d)=self.property_current(&target,&key)?{
                    if d.configurable==Some(false){
                        if d.data()&&d.writable==Some(false)&&!self.same_value(&v,d.value.as_ref().unwrap_or(&Value::Undefined)){
                            return Err("TypeError: proxy get trap violated frozen property".into());
                        }
                        if d.accessor()&&d.get==Some(Value::Undefined)&&!matches!(v,Value::Undefined){return Err("TypeError: proxy get trap violated getter invariant".into());}
                    }
                }
                Ok(Some(v))
            },
            None => Ok(Some(self.property_get_receiver(target,key,receiver.clone())?)),
        }
    }

    /// [[Set]] core: returns `(value for set_prop, trap-result boolean)`.
    /// `Ok(None)` = not a proxy.
    pub(crate) fn proxy_set_impl(
        &mut self,
        o: &ObjectRef,
        key: &Value,
        value: &Value,
    ) -> Result<Option<(Value, bool)>, String> {
        let recv = Value::Object(*o);
        self.proxy_set_hook_recv(o, key, value, &recv)
    }

    /// [[Set]] with an explicit receiver. `Ok(None)` = not a proxy.
    pub(crate) fn proxy_set_hook_recv(
        &mut self,
        o: &ObjectRef,
        key: &Value,
        value: &Value,
        receiver: &Value,
    ) -> Result<Option<(Value, bool)>, String> {
        if !self.is_proxy_obj(o) {
            return Ok(None);
        }
        let o = *o;
        let key = Self::proxy_key(key);
        let v = value.clone();
        let (target, _) = self.proxy_parts(o);
        // [[Set]] passes (target, P, V, Receiver).
        let trap_args = vec![target.clone(), key.clone(), v.clone(), receiver.clone()];
        match self.proxy_call_trap(o, "set", trap_args)? {
            Some(r) => {
                // ToBoolean(trap result); `false` in sloppy mode is ignored.
                let ok = self.to_bool(r);
                if ok{
                    if let Some(d)=self.property_current(&target,&key)?{
                        if d.configurable==Some(false){
                            if d.data()&&d.writable==Some(false)&&!self.same_value(&v,d.value.as_ref().unwrap_or(&Value::Undefined)){return Err("TypeError: proxy set violated frozen property".into());}
                            if d.accessor()&&d.set==Some(Value::Undefined){return Err("TypeError: proxy set violated setter invariant".into());}
                        }
                    }
                }
                Ok(Some((v,ok)))
            }
            None => {
                let ok=self.property_set_receiver(target,key,v.clone(),receiver.clone())?;
                Ok(Some((v,ok)))
            }
        }
    }

    /// [[Set]] hook for `set_prop`: `p.x = v`. `Ok(None)` = not a proxy.
    pub(crate) fn proxy_set_hook(
        &mut self,
        obj: &Value,
        key: &Value,
        value: &Value,
    ) -> Result<Option<Value>, String> {
        let Value::Object(o) = obj else { return Ok(None) };
        let recv = obj.clone();
        Ok(self.proxy_set_hook_recv(o, key, value, &recv)?.map(|(v, _)| v))
    }

    /// [[HasProperty]] hook for the `in` operator: `k in p`.
    /// `Ok(None)` = not a proxy.
    pub(crate) fn proxy_has_hook(
        &mut self,
        obj: &ObjectRef,
        key: &Value,
    ) -> Result<Option<bool>, String> {
        if !self.is_proxy_obj(obj) {
            return Ok(None);
        }
        let o = *obj;
        let key = Self::proxy_key(key);
        let (target, _) = self.proxy_parts(o);
        match self.proxy_call_trap(o, "has", vec![target.clone(), key.clone()])? {
            Some(r) => {
                let ok=self.to_bool(r);
                if !ok {if let Some(d)=self.property_current(&target,&key)?{
                    if d.configurable==Some(false)||!self.property_is_extensible(&target)?{return Err("TypeError: proxy has trap hid protected property".into());}
                }}
                Ok(Some(ok))
            },
            None => {
                let b = self.binop(BinOp::In, key, target)?;
                Ok(Some(matches!(b, Value::Bool(true))))
            }
        }
    }

    /// [[Delete]] hook for `delete p[k]` / `Reflect.deleteProperty`.
    /// `Ok(None)` = not a proxy.
    pub(crate) fn proxy_delete_hook(
        &mut self,
        obj: &ObjectRef,
        key: &Value,
    ) -> Result<Option<bool>, String> {
        if !self.is_proxy_obj(obj) {
            return Ok(None);
        }
        let o = *obj;
        let key = Self::proxy_key(key);
        let (target, _) = self.proxy_parts(o);
        match self.proxy_call_trap(o, "deleteProperty", vec![target.clone(), key.clone()])? {
            Some(r) => {
                let ok=self.to_bool(r);
                if ok{if let Some(d)=self.property_current(&target,&key)?{
                    if d.configurable==Some(false)||!self.property_is_extensible(&target)?{return Err("TypeError: proxy delete trap hid protected property".into());}
                }}
                Ok(Some(ok))
            },
            None => {
                // Forward the internal method, not ordinary shape deletion.
                // A target may itself be an exotic Proxy.
                if let Value::Object(inner)=&target {
                    if let Some(b)=self.proxy_delete_hook(inner,&key)? {
                        return Ok(Some(b));
                    }
                }
                let b = self.delete_own_prop(&target, &key)?;
                Ok(Some(b))
            }
        }
    }

    /// [[Call]] hook for `call_scoped_home`: `p(...)`. `Ok(None)` = not a proxy.
    pub(crate) fn proxy_apply_hook(
        &mut self,
        func: &Value,
        args: &[Value],
        this_val: Option<&Value>,
    ) -> Result<Option<Value>, String> {
        let Value::Object(o) = func else { return Ok(None) };
        if !self.is_proxy_obj(o) {
            return Ok(None);
        }
        let o = *o;
        if self.proxy_is_revoked(o) {
            return Err(Self::revoked_err("apply"));
        }
        let (target, _) = self.proxy_parts(o);
        if !self.is_callable(&target) {
            return Err("TypeError: proxy target is not callable".into());
        }
        let this_arg = this_val.cloned().unwrap_or(Value::Undefined);
        let args_arr = self.make_array(args.to_vec());
        // [[Call]] passes (target, thisArg, argsArray).
        match self.proxy_call_trap(o, "apply", vec![target.clone(), this_arg.clone(), args_arr])? {
            Some(r) => Ok(Some(r)),
            None => {
                let r = self.call_scoped(target, args.to_vec(), Some(this_arg))?;
                Ok(Some(r))
            }
        }
    }

    /// [[Construct]] hook for `new p(...)`. `Ok(None)` = not a proxy.
    pub(crate) fn proxy_construct_hook(
        &mut self,
        o: &ObjectRef,
        args: &[Value],
        new_target: &Value,
    ) -> Result<Option<Value>, String> {
        if !self.is_proxy_obj(o) {
            return Ok(None);
        }
        let o = *o;
        if self.proxy_is_revoked(o) {
            return Err(Self::revoked_err("construct"));
        }
        let (target, _) = self.proxy_parts(o);
        if !self.is_constructible_value(&target) {
            return Err("TypeError: proxy target is not a constructor".into());
        }
        let args_arr = self.make_array(args.to_vec());
        // [[Construct]] passes (target, argsArray, newTarget); newTarget is
        // the proxy itself for a plain `new p(...)`.
        match self.proxy_call_trap(o, "construct", vec![target.clone(), args_arr, new_target.clone()])? {
            Some(r) => {
                if !self.property_is_object(&r) {
                    return Err(
                        "TypeError: 'construct' on proxy: trap returned a non-object".into(),
                    );
                }
                Ok(Some(r))
            }
            None => {
                let r = self.construct_with_new_target(target, args.to_vec(),new_target.clone())?;
                Ok(Some(r))
            }
        }
    }

    /// `Proxy.revocable(target, handler)` → `{ proxy, revoke }`.
    pub(crate) fn proxy_revocable(&mut self, args: Vec<Value>) -> Result<Value, String> {
        let target = args.first().cloned().unwrap_or(Value::Undefined);
        let handler = args.get(1).cloned().unwrap_or(Value::Undefined);
        self.proxy_check_args(&target, &handler)?;
        let p = self.alloc_proxy(target, handler);
        let revoke = Value::BuiltinMethod {
            receiver: Box::new(Value::Object(p)),
            method: "Proxy.revoke".to_string(),
        };
        let shape = self.heap.create_shape(
            "Object".into(),
            vec!["proxy".into(), "revoke".into()],
            vec![],
            0,
            ElemKind::PackedObject,
        );
        let r = self.heap.allocate(shape, 2);
        self.heap.get_mut(r).fields[0] = Value::Object(p);
        self.heap.get_mut(r).fields[1] = revoke;
        let proto = self.object_prototype();
        crate::vm::helpers::set_proto_link(self.heap.get_mut(r), Some(proto));
        Ok(Value::Object(r))
    }

    /// `p.call(...)` / `p.apply(...)`: Function.prototype methods invoked
    /// with a proxy as receiver must call the proxy itself (firing the
    /// `apply` trap with the given thisArg), not the target. Handles both
    /// the `"Function.call"` form (args = thisArg, …) and the bare
    /// `"Function"` form (args = "call", thisArg, …).
    pub(crate) fn proxy_function_method(
        &mut self,
        o: &ObjectRef,
        method: &str,
        args: Vec<Value>,
    ) -> Result<Value, String> {
        let (op, this_arg, rest): (String, Value, Vec<Value>) = if method == "Function" {
            let op = match args.first() {
                Some(Value::String(s)) => s.clone(),
                _ => return Err("TypeError: Function method name must be a string".into()),
            };
            let this_arg = args.get(1).cloned().unwrap_or(Value::Undefined);
            let rest = args.get(2..).map(|a| a.to_vec()).unwrap_or_default();
            (op.to_string(), this_arg, rest)
        } else {
            let op = method
                .strip_prefix("Function.")
                .or_else(|| method.strip_prefix("FunctionProto."))
                .unwrap_or(method)
                .to_string();
            let this_arg = args.first().cloned().unwrap_or(Value::Undefined);
            let rest = args.get(1..).map(|a| a.to_vec()).unwrap_or_default();
            (op, this_arg, rest)
        };
        let proxy = Value::Object(*o);
        match op.as_str() {
            "call" => self.call_scoped(proxy, rest, Some(this_arg)),
            "apply" => {
                let arg_list = self.apply_args(rest.first())?;
                self.call_scoped(proxy, arg_list, Some(this_arg))
            }
            "bind"=>self.bind_function(proxy,this_arg,rest),
            _ => {
                let (target, _) = self.proxy_parts(*o);
                self.call_method(target, method, args)
            }
        }
    }

    /// `r.revoke()` — revoke the proxy. The receiver is either the proxy
    /// itself (bound-receiver call) or the `{proxy, revoke}` result object
    /// (method call `r.revoke()`, where `this` is `r`).
    pub(crate) fn proxy_revoke_call(&mut self, receiver: &Value) -> Result<Value, String> {
        if let Value::Object(o) = receiver {
            if self.is_proxy_obj(o) {
                self.array_named
                    .entry(o.0)
                    .or_default()
                    .insert(REVOKED_KEY.to_string(), Value::Bool(true));
                return Ok(Value::Undefined);
            }
            // `r.revoke()`: this = r; revoke r's `proxy` field.
            if let Some(shape) = self.heap.get_shape(self.heap.get(*o).shape_id) {
                if let Some(i) = shape.field_names.iter().position(|n| n == "proxy") {
                    if let Value::Object(p) = &self.heap.get(*o).fields[i] {
                        if self.is_proxy_obj(p) {
                            self.array_named
                                .entry(p.0)
                                .or_default()
                                .insert(REVOKED_KEY.to_string(), Value::Bool(true));
                        }
                    }
                }
            }
        }
        Ok(Value::Undefined)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(src: &str) -> Result<Value, String> {
        let prog = crate::frontend::parse(src).map_err(|e| format!("SyntaxError: {e}"))?;
        let mut interp = Interpreter::new();
        interp.run_program(&prog)
    }

    #[test]
    fn proxy_get_trap_and_default_forward() {
        let v = run(
            r#"
            var p = new Proxy({x: 1}, {get(t, k) { return k === "x" ? 42 : t[k]; }});
            p.x;
            "#,
        )
        .unwrap();
        assert_eq!(v, Value::Number(42.0));
        let v = run(
            r#"
            var p = new Proxy({x: 1}, {get(t, k) { return k === "x" ? 42 : t[k]; }});
            p.y;
            "#,
        )
        .unwrap();
        assert_eq!(v, Value::Undefined);
    }

    #[test]
    fn proxy_get_trap_receives_target_key_receiver() {
        let v = run(
            r#"
            var target = {attr: 1};
            var seen;
            var p = new Proxy(target, {get(t, k, r) { seen = [t === target, k, r === p]; return t[k]; }});
            p.attr;
            seen[0] && seen[1] === "attr" && seen[2] ? 1 : 0;
            "#,
        )
        .unwrap();
        assert_eq!(v, Value::Number(1.0));
    }

    #[test]
    fn proxy_set_trap() {
        let v = run(
            r#"
            var p = new Proxy({x: 1}, {set(t, k, v) { t[k] = v * 2; return true; }});
            p.x = 5;
            p.x;
            "#,
        )
        .unwrap();
        assert_eq!(v, Value::Number(10.0));
    }

    #[test]
    fn proxy_has_trap() {
        let v = run(
            r#"
            var p = new Proxy({a: 1}, {has(t, k) { return k === "a" ? false : k in t; }});
            ("a" in p) === false && ("b" in p) === false ? 1 : 0;
            "#,
        )
        .unwrap();
        assert_eq!(v, Value::Number(1.0));
    }

    #[test]
    fn proxy_delete_trap() {
        let v = run(
            r#"
            var p = new Proxy({a: 1}, {deleteProperty(t, k) { delete t[k]; return true; }});
            var d = delete p.a;
            d === true && ("a" in p) === false ? 1 : 0;
            "#,
        )
        .unwrap();
        assert_eq!(v, Value::Number(1.0));
    }

    #[test]
    fn proxy_apply_trap() {
        let v = run(
            r#"
            var f = new Proxy(function(a, b) { return a + b; }, {apply(t, th, args) { return args[0] * 10; }});
            f(3, 4);
            "#,
        )
        .unwrap();
        assert_eq!(v, Value::Number(30.0));
    }

    #[test]
    fn proxy_construct_trap() {
        let v = run(
            r#"
            var C = new Proxy(function() {}, {construct(t, args) { return {w: args[0]}; }});
            new C(9).w;
            "#,
        )
        .unwrap();
        assert_eq!(v, Value::Number(9.0));
    }

    #[test]
    fn proxy_empty_handler_forwards_to_target() {
        let v = run(
            r#"
            var p = new Proxy({x: 1}, {});
            p.x = 3;
            p.x === 3 && ("z" in p) === false && delete p.x === true ? 1 : 0;
            "#,
        )
        .unwrap();
        assert_eq!(v, Value::Number(1.0));
    }

    #[test]
    fn proxy_revocable_and_revoke() {
        let v = run(
            r#"
            var r = Proxy.revocable({x: 1}, {get(t, k) { return 99; }});
            r.proxy.x;
            "#,
        )
        .unwrap();
        assert_eq!(v, Value::Number(99.0));
        let err = run(
            r#"
            var r = Proxy.revocable({x: 1}, {get(t, k) { return 99; }});
            r.revoke();
            r.proxy.x;
            "#,
        )
        .unwrap_err();
        assert!(err.contains("TypeError"), "unexpected error: {err}");
        // revoke is idempotent and returns undefined
        let v = run(
            r#"
            var r = Proxy.revocable({}, {});
            r.revoke();
            r.revoke();
            "#,
        )
        .unwrap();
        assert_eq!(v, Value::Undefined);
    }

    #[test]
    fn proxy_ctor_validates_arguments() {
        let err = run("new Proxy(null, {});").unwrap_err();
        assert!(err.contains("TypeError"), "unexpected error: {err}");
        let err = run("new Proxy({}, 42);").unwrap_err();
        assert!(err.contains("TypeError"), "unexpected error: {err}");
        let err = run("Proxy.revocable(1, {});").unwrap_err();
        assert!(err.contains("TypeError"), "unexpected error: {err}");
    }

    #[test]
    fn proxy_typeof_callable_target_is_function() {
        let v = run(
            r#"
            var f = new Proxy(function() {}, {});
            typeof f;
            "#,
        )
        .unwrap();
        assert_eq!(v, Value::String("function".into()));
        let v = run(
            r#"
            var p = new Proxy({}, {});
            typeof p;
            "#,
        )
        .unwrap();
        assert_eq!(v, Value::String("object".into()));
    }

    #[test]
    fn proxy_trap_not_callable_throws_typeerror() {
        let err = run("var p = new Proxy({}, {get: 42}); p.x;").unwrap_err();
        assert!(err.contains("TypeError"), "unexpected error: {err}");
    }

    #[test]
    fn proxy_nested_target_is_proxy() {
        let v = run(
            r#"
            var inner = new Proxy({x: 7}, {});
            var outer = new Proxy(inner, {get(t, k) { return t[k] + 1; }});
            outer.x;
            "#,
        )
        .unwrap();
        assert_eq!(v, Value::Number(8.0));
    }
}

// The remaining proxy internal methods. Invariant checks use descriptors
// obtained after calling the trap, since traps may change the target.
impl Interpreter {
    pub(super) fn proxy_get_descriptor(&mut self,o:ObjectRef,key:&Value)->Result<Value,String>{
        let key=Self::proxy_key(key);let(target,_)=self.proxy_parts(o);
        let Some(result)=self.proxy_call_trap(o,"getOwnPropertyDescriptor",vec![target.clone(),key.clone()])?else{return self.get_own_descriptor(&target,key);};
        if !matches!(result,Value::Undefined)&&!self.property_is_object(&result){return Err("TypeError: invalid proxy property descriptor".into());}
        let old=self.property_current(&target,&key)?;
        if matches!(result,Value::Undefined){
            if let Some(d)=old{if d.configurable==Some(false)||!self.property_is_extensible(&target)?{return Err("TypeError: proxy hid protected property".into());}}
            return Ok(Value::Undefined);
        }
        let extensible=self.property_is_extensible(&target)?;
        let mut d=self.property_descriptor_from(&result)?;d.complete();
        if !self.property_compatible(extensible,&d,old.as_ref()){return Err("TypeError: incompatible proxy descriptor".into());}
        if d.configurable==Some(false){
            let Some(old)=old else{return Err("TypeError: proxy reported new non-configurable property".into());};
            if old.configurable==Some(true)||(old.data()&&old.writable==Some(true)&&d.writable==Some(false)){
                return Err("TypeError: proxy reported incompatible non-configurable property".into());
            }
        }
        Ok(self.property_descriptor_value(&d))
    }
    pub(super) fn proxy_define_descriptor(&mut self,o:ObjectRef,key:&Value,d:&super::property_ops::PropertyDesc)->Result<bool,String>{
        let key=Self::proxy_key(key);let(target,_)=self.proxy_parts(o);
        let desc=self.property_descriptor_value(d);
        let Some(result)=self.proxy_call_trap(o,"defineProperty",vec![target.clone(),key.clone(),desc])?else{return self.property_define_normalized(&target,&key,d);};
        if !self.to_bool(result){return Ok(false);}
        let old=self.property_current(&target,&key)?;
        let extensible=self.property_is_extensible(&target)?;
        if !self.property_compatible(extensible,d,old.as_ref()){return Err("TypeError: incompatible proxy property definition".into());}
        if d.configurable==Some(false)&&old.as_ref().is_none_or(|old|old.configurable==Some(true)){return Err("TypeError: proxy cannot invent non-configurable property".into());}
        if old.as_ref().is_some_and(|old|old.configurable==Some(false)&&old.data()&&old.writable==Some(true))&&d.writable==Some(false){return Err("TypeError: proxy cannot report a writable property as non-writable".into());}
        Ok(true)
    }
    pub(super) fn proxy_own_keys(&mut self,o:ObjectRef)->Result<Vec<Value>,String>{
        let(target,_)=self.proxy_parts(o);
        let Some(result)=self.proxy_call_trap(o,"ownKeys",vec![target.clone()])?else{return self.property_own_keys(&target);};
        if !self.property_is_object(&result){return Err("TypeError: ownKeys result must be object".into());}
        let len=self.array_length_of(&result)?;
        if len>super::ARRAY_ELEM_CAP{return Err("RangeError: ownKeys result too large".into());}
        let mut keys=Vec::with_capacity(len);let mut unique=std::collections::HashSet::new();
        for i in 0..len{
            let key=self.get_prop(result.clone(),Value::String(i.to_string().into()))?;
            if !matches!(key,Value::String(_)|Value::Symbol(_)){return Err("TypeError: ownKeys key must be string or symbol".into());}
            let encoded=self.key_to_string(key.clone())?;
            if !unique.insert(encoded){return Err("TypeError: duplicate proxy ownKeys entry".into());}
            keys.push(key);
        }
        let extensible=self.property_is_extensible(&target)?;
        let target_keys=self.property_own_keys(&target)?;
        for key in &target_keys{
            let encoded=self.key_to_string(key.clone())?;
            if !unique.contains(&encoded)&&(!extensible||self.property_current(&target,key)?.is_some_and(|d|d.configurable==Some(false))){return Err("TypeError: proxy ownKeys omitted protected property".into());}
        }
        if !extensible&&keys.len()!=target_keys.len(){return Err("TypeError: proxy ownKeys added keys to non-extensible object".into());}
        Ok(keys)
    }
    pub(super) fn proxy_extensible(&mut self,o:ObjectRef)->Result<bool,String>{
        let(target,_)=self.proxy_parts(o);
        let Some(result)=self.proxy_call_trap(o,"isExtensible",vec![target.clone()])?else{return self.property_is_extensible(&target);};
        let ok=self.to_bool(result);
        if ok!=self.property_is_extensible(&target)?{return Err("TypeError: inconsistent proxy isExtensible trap".into());}
        Ok(ok)
    }
    pub(super) fn proxy_prevent_extensions(&mut self,o:ObjectRef)->Result<bool,String>{
        let(target,_)=self.proxy_parts(o);
        let Some(result)=self.proxy_call_trap(o,"preventExtensions",vec![target.clone()])?else{return self.property_prevent_extensions(&target);};
        let ok=self.to_bool(result);
        if ok&&self.property_is_extensible(&target)?{return Err("TypeError: proxy target remains extensible".into());}
        Ok(ok)
    }
    pub(super) fn proxy_get_prototype(&mut self,o:ObjectRef)->Result<Value,String>{
        let(target,_)=self.proxy_parts(o);
        let Some(result)=self.proxy_call_trap(o,"getPrototypeOf",vec![target.clone()])?else{return self.property_get_prototype(&target);};
        if !matches!(result,Value::Null)&&!self.property_is_object(&result){return Err("TypeError: proxy prototype must be object or null".into());}
        if !self.property_is_extensible(&target)?{
            let actual=self.property_get_prototype(&target)?;
            if !self.same_value(&result,&actual){return Err("TypeError: proxy reported different prototype".into());}
        }
        Ok(result)
    }
    pub(super) fn proxy_set_prototype(&mut self,o:ObjectRef,proto:&Value)->Result<bool,String>{
        let(target,_)=self.proxy_parts(o);
        let Some(result)=self.proxy_call_trap(o,"setPrototypeOf",vec![target.clone(),proto.clone()])?else{return self.property_set_prototype(&target,proto);};
        let ok=self.to_bool(result);
        if ok&&!self.property_is_extensible(&target)?{
            let actual=self.property_get_prototype(&target)?;
            if !self.same_value(proto,&actual){return Err("TypeError: proxy cannot change protected prototype".into());}
        }
        Ok(ok)
    }
}
