// JX-VM suspension ops — generators, async functions, promises (Phase C8,
// spec/bytecode-semantics.md §1.9).
//
// SYNC generators use TRUE suspension (spec §25.2):
//   - `function* g() { … }` — calling `g` runs the body until the first
//     `Yield`, which materialises the Generator object (shape "Generator",
//     fields [«queue», «ret», «pos»]), appends the value to «queue», freezes
//     the frame in `Interpreter::suspended_gens` and hands the object to the
//     call site. `yield` is therefore an expression: the value passed to the
//     resuming `next(v)` is bound to the `Yield`'s destination register.
//   - `gen.next(v)` resumes the frozen body until it yields again, returns,
//     or throws; it answers `{value, done}` from the «queue»/«ret» fields.
//   - `gen.throw(e)` resumes the body with `e` raised at the parked `Yield`,
//     so a `try`/`catch` inside the generator sees it; an exception that
//     escapes the body surfaces at the `throw()` call site.
//   - `gen.return(v)` resumes the body with a RETURN completion (spec §25.2
//     GeneratorResumeAbrupt), so covering `finally` blocks run; it answers
//     `{value: v, done: true}` when the body completes, or the value a
//     `finally` re-yielded with `done: false` (`Interpreter::return_into_generator`).
//   - code after a `yield` does not run until the body is resumed, so
//     generator laziness and interleaving match the spec.
// ASYNC generators keep the EAGER model (their `next()` answers a promise,
// so there is nothing to suspend into): the body runs to completion at call
// time, each `Yield` appends to the frame's yield queue, and `pop_return`
// packs the queue + return value into an AsyncGenerator object.
//   - `async function f() { … }` — calling `f` runs the body eagerly and
//     answers a fulfilled Promise (shape "Promise", fields ["state", "value"]).
//   - `await x` — if `x` is a Promise object, unwraps its value; otherwise `x`.
//
// The function-kind markers travel as the parser's `«gen»`/`«async»` name
// prefixes on the `BytecodeFunction` name (see `is_generator_name` /
// `is_async_name`); `Interpreter::pop_return` consults them.
//
// No panics: every malformed input returns `Err`.

use crate::reference::interpreter::{ObjectRef, Value};
use crate::vm::bytecode::BytecodeModule;
use crate::vm::helpers::{heap_get, heap_get_mut, set_proto_link, PropKey};
use crate::vm::interpreter::Interpreter;
use crate::vm::compat_define_many::{DefineManyStage,DefineManyState};
use std::collections::HashMap;
use std::rc::Rc;
#[path = "temporal_round57.rs"] mod round57_temporal;
use round57_temporal::TemporalPrepareState;

/// Outcome of a builtin-method dispatch: either a direct result value, or a
/// callee frame was pushed (`Pushed`) and the caller must NOT advance its own
/// PC (the result arrives via the normal return path). `Raise` asks the
/// caller to raise a JS exception carrying a REAL error object (identity
/// preserved) through its handler table — the only way a builtin can throw
/// without the exec loop re-creating the object from a diagnostic string.
#[derive(Debug, Clone, PartialEq)]
pub enum BuiltinOutcome {
    Direct(Value),
    Pushed,
    Raise(Value),
}

/// The synchronous portion of PerformPromise{All,Race,AllSettled,Any}
/// can park on a guest property getter or method call. Each stage names
/// the value that the guest frame will deliver, not an instruction to replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CombineStage {
    Start, GetResolve, IteratorMethod, Iterator, NextMethod, Step, Done, ElementValue,
    ResolveValue, ResolveThen, NativeThen, Enqueue, GuestThenReturn,
    KeyedOwnKeys, KeyedNext, KeyedDescriptor, KeyedValue, KeyedResolved, KeyedThen, KeyedAfterThen,
    GuestCapabilitySettled, CloseGet, CloseCall, RejectSettled,
}


pub fn is_generator_name(name: &str) -> bool {
    name.contains("«gen»")
}

pub fn is_async_name(name: &str) -> bool {
    name.contains("«async»")
}

/// Heap index of a Generator/AsyncGenerator object value (the key
/// `Interpreter::suspended_gens` is stored under). `Err` for non-objects.
pub fn generator_object_id(gen: &Value) -> Result<usize, String> {
    match gen {
        Value::Object(o) => Ok(o.0),
        other => Err(format!("generator object expected: {other:?}")),
    }
}

/// Whether the top frame is an async generator body (its `next()` answers a
/// promise, so it stays on the eager model — nothing to suspend into).
pub(crate) fn top_frame_is_async_generator(
    vm: &Interpreter,
    module: &BytecodeModule,
) -> Result<bool, String> {
    let f = vm.frames.last().ok_or("empty frame stack")?;
    let func = module
        .functions
        .get(f.func as usize)
        .ok_or_else(|| format!("function index {} out of range", f.func))?;
    Ok(is_generator_name(&func.name) && is_async_name(&func.name))
}

/// Shape name of a heap object ("Generator", "Promise", …), if any.
///
/// Borrowed, allocation-free: every caller only compares the name, so the
/// old `Option<String>` (one `String` clone per call — twice per
/// `ArrayIterator.next`) is now the `shape_name` owned fallback below.
fn shape_name_ref(
    vm: &Interpreter,
    o: crate::reference::interpreter::ObjectRef,
) -> Option<&str> {
    let h = heap_get(&vm.heap, o).ok()?;
    vm.heap.get_shape(h.shape_id).map(|s| s.name.as_str())
}

/// Owned fallback for a caller that has to keep the name past the borrow.
fn shape_name(
    vm: &Interpreter,
    o: crate::reference::interpreter::ObjectRef,
) -> Option<String> {
    shape_name_ref(vm, o).map(str::to_owned)
}

/// Allocation-free shape-name test: compares the shape's name directly
/// instead of cloning it into a `String`. Used on the promise hot paths
/// (`vm_call_promise_resolver`, `vm_await`) where the old
/// `shape_name(..).as_deref() == Some(..)` cloned the name every call.
#[inline]
fn shape_name_is(vm: &Interpreter, o: crate::reference::interpreter::ObjectRef, name: &str) -> bool {
    heap_get(&vm.heap, o)
        .ok()
        .and_then(|h| vm.heap.get_shape(h.shape_id))
        .is_some_and(|s| s.name == name)
}

impl Interpreter {
    /// `Function(...params, body)` (ES §19.2.1.1): compile the synthesized
    /// source and return the resulting closure. Shared by the `Function`
    /// builtin method and `super()` in `class X extends Function`.
    pub(crate) fn vm_construct_function(&mut self, argv: &[Value]) -> Result<Value, String> {
        self.vm_construct_function_kind("function", argv)
    }

    /// `Function` / `GeneratorFunction` / `AsyncFunction` /
    /// `AsyncGeneratorFunction` constructor (ES 19.2.1.1, 25.2.1.1,
    /// 26.7.1.1, 27.7.1.1): compile the synthesized source of the given
    /// function kind and return the resulting closure. Shared by the
    /// builtin methods and `super()` in `class X extends <kind>`.
    pub(crate) fn vm_construct_function_kind(
        &mut self,
        kind: &str,
        argv: &[Value],
    ) -> Result<Value, String> {
        let n = argv.len();
        let mut src = String::from(kind);
        src.push_str(" anonymous(");
        for (i, a) in argv.iter().enumerate() {
            if i + 1 == n {
                break; // last argument is the body
            }
            if i > 0 {
                src.push(',');
            }
            src.push_str(&crate::vm::helpers::render(a));
        }
        // ES CreateDynamicFunction synthesizes `function anonymous(<params>\n) {\n<body>\n}`:
        // the newlines are part of the spec's source text, and a parameter list ending in
        // a line comment must not swallow the closing paren (test262
        // Function/prototype/toString/AsyncFunction.js).
        src.push_str("\n) {\n");
        if let Some(b) = argv.last() {
            src.push_str(&crate::vm::helpers::render(b));
        }
        src.push_str("\n}");
        let fmod = match self.eval_cache.compile_program(&src) {
            Ok(m) => m,
            Err(e) => return Err(format!("SyntaxError: {e}")),
        };
        let base = match self.module.clone() {
            Some(b) => b,
            None => return Err("Function: no module".into()),
        };
        let offset = base.functions.len();
        let merged = crate::vm::eval::merge_module(&base, &fmod, offset);
        if let Err(errs) = crate::vm::verify::verify_module(&merged) {
            return Err(format!("SyntaxError: Function verify failed: {errs:?}"));
        }
        // functions[0] of the compiled program is `anonymous`.
        let fid = offset as u32;
        let home=self.native_call_realm.unwrap_or_else(||self.vm_current_guest_realm());
        let end=u32::try_from(merged.functions.len()).map_err(|_|"Function source too large")?;
        self.vm_register_realm_functions(home,fid,end)?;
        let env = self.vm_global_for_realm(home).unwrap_or(Value::Undefined);
        // The merged module must be installed BEFORE the closure is built:
        // `vm_closure_env` reads the function's name back out of
        // `self.module` to discover the `«gen»`/`«async»` markers, and with
        // the old module still installed it sees nothing, so a synthesized
        // generator function is linked like an ordinary one — its instances
        // then have no `next` (ES 25.2.1.1).
        self.module = Some(std::rc::Rc::new(merged));
        let clo = self.vm_closure_env(fid, env)?;
        Ok(clo)
    }

    /// The shared Generator-object shape (fields ["«queue»", "«ret»", "«pos»"]),
    /// matching the reference interpreter's `make_generator_object`.
    pub fn generator_shape(&mut self) -> u32 {
        if let Some(id) = self.generator_shape_id {
            return id;
        }
        let id = self.heap.create_shape(
            "Generator".into(),
            vec!["«queue»".into(), "«ret»".into(), "«pos»".into()],
            vec![
                crate::vm::helpers::dynamic_field_type();
                3
            ],
            0,
            crate::vm::helpers::object_elem_kind(),
        );
        self.generator_shape_id = Some(id);
        id
    }

    /// The shared AsyncGenerator-object shape (fields
    /// ["«queue»", "«ret»", "«pos»"], like Generator but its next()/return()
    /// answer promises).
    pub fn async_generator_shape(&mut self) -> u32 {
        if let Some(id) = self.async_generator_shape_id {
            return id;
        }
        let id = self.heap.create_shape(
            "AsyncGenerator".into(),
            vec!["«queue»".into(), "«ret»".into(), "«pos»".into()],
            vec![
                crate::vm::helpers::dynamic_field_type();
                3
            ],
            0,
            crate::vm::helpers::object_elem_kind(),
        );
        self.async_generator_shape_id = Some(id);
        id
    }

    /// The shared Promise-object shape (fields ["state", "value"]).
    pub fn promise_shape(&mut self) -> u32 {
        if let Some(id) = self.promise_shape_id {
            return id;
        }
        let id = self.heap.create_shape(
            "Promise".into(),
            vec!["state".into(), "value".into()],
            vec![crate::vm::helpers::dynamic_field_type(); 2],
            0,
            crate::vm::helpers::object_elem_kind(),
        );
        self.promise_shape_id = Some(id);
        id
    }

    /// The shared `{value, done}` iterator-result shape (fields ["value", "done"]).
    pub fn iter_result_shape(&mut self) -> u32 {
        if let Some(id) = self.iter_result_shape_id {
            return id;
        }
        let id = self.heap.create_shape(
            "Object".into(),
            vec!["value".into(), "done".into()],
            vec![crate::vm::helpers::dynamic_field_type(); 2],
            0,
            crate::vm::helpers::object_elem_kind(),
        );
        self.iter_result_shape_id = Some(id);
        id
    }

    /// Is the current frame's function a generator body? (The lowerer only
    /// emits `Yield`/`YieldStar` inside one; the interpreter double-checks.)
    pub(crate) fn in_generator_body(&self, module: &BytecodeModule) -> Result<bool, String> {
        let f = self.frames.last().ok_or("empty frame stack")?;
        let func = module
            .functions
            .get(f.func as usize)
            .ok_or_else(|| format!("function index {} out of range", f.func))?;
        Ok(is_generator_name(&func.name))
    }

    /// `yield rd, rv`: append `rv` to the current generator frame's yield queue
    /// (eager model — the frame keeps running; `rd = undefined` is set by the
    /// caller). Err outside a generator body.
    pub(crate) fn vm_yield(&mut self, module: &BytecodeModule, value: Value) -> Result<(), String> {
        if !self.in_generator_body(module)? {
            return Err("yield outside a generator body".into());
        }
        let f = self.frames.last_mut().ok_or("empty frame stack")?;
        f.yields.push(value);
        Ok(())
    }

    /// `yield* rd, rv`: flatten `rv` onto the yield queue — array elements,
    /// string characters, or the single value otherwise (matching the
    /// reference interpreter's `YieldStar`).
    pub(crate) fn vm_yield_star(
        &mut self,
        module: &BytecodeModule,
        value: Value,
    ) -> Result<(), String> {
        if !self.in_generator_body(module)? {
            return Err("yield* outside a generator body".into());
        }
        // Only an async generator ever reaches this op. The lowerer desugars a
        // sync generator's `yield*` into the explicit iterator protocol
        // (`lower_yield_star`) so it reuses plain-`Yield` suspension, and a
        // sync frame suspends for real (`gen_yield_suspend`) instead of
        // recording into the eager `yields` queue — appending there would
        // silently drop the delegated values. Refuse rather than answer wrong.
        if !top_frame_is_async_generator(self, module)? {
            return Err(
                "yield* in a sync generator body: the lowerer desugars it into the iterator protocol"
                    .into(),
            );
        }
        let _ = value;
        Err("async yield delegation requires iterator continuation".into())
    }

    /// Settled-promise await completion. The inner Err is a guest throw,
    /// carrying the original rejection reason (not a diagnostic string).
    /// Actual suspension and pending/thenable assimilation remain separate
    /// work; this preserves the current eager scheduling model.
    pub(crate) fn vm_await(&mut self, value: Value) -> Result<Result<Value, Value>, String> {
        match &value {
            Value::Object(o) if shape_name_is(self, *o, "Promise") => {
                let fields = &heap_get(&self.heap, *o)?.fields;
                let result = fields.get(1).cloned().unwrap_or(Value::Undefined);
                if matches!(fields.first(), Some(Value::String(s)) if s == "rejected") {
                    Ok(Err(result))
                } else {
                    Ok(Ok(result))
                }
            }
            _ => Ok(Ok(value)),
        }
    }

    /// Build a Generator object from the recorded yields and return value
    /// (eager model): fields [«queue» = array of yields, «ret» = ret, «pos» = 0].
    pub(crate) fn make_generator_object(
        &mut self,
        yields: Vec<Value>,
        ret: Value,
    ) -> Result<Value, String> {
        let queue = self.make_array_value(yields);
        let shape = self.generator_shape();
        let obj = self.heap.allocate(shape, 3);
        let proto=self.builtin_proto_for("Generator");
        {
            let h = heap_get_mut(&mut self.heap, obj)?;
            set_proto_link(h,Some(proto));
            h.fields[0] = queue;
            h.fields[1] = ret;
            h.fields[2] = Value::Number(0.0);
        }
        Ok(Value::Object(obj))
    }

    /// Build an AsyncGenerator object from the recorded yields and return
    /// value (eager model): same layout as a Generator, but `next()`/`return()`
    /// wrap their iterator result in a promise.
    pub(crate) fn make_async_generator_object(
        &mut self,
        yields: Vec<Value>,
        ret: Value,
    ) -> Result<Value, String> {
        let queue = self.make_array_value(yields);
        let shape = self.async_generator_shape();
        let obj = self.heap.allocate(shape, 3);
        {
            let h = heap_get_mut(&mut self.heap, obj)?;
            h.fields[0] = queue;
            h.fields[1] = ret;
            h.fields[2] = Value::Number(0.0);
        }
        Ok(Value::Object(obj))
    }

    /// Build a rejected Promise object wrapping `v`.
    pub(crate) fn make_rejected_promise(&mut self, v: Value) -> Result<Value, String> {
        let p = self.make_promise_with_state("rejected", v)?;
        self.audit_promise_rejected(&p);
        Ok(p)
    }

    /// Allocate a native Promise (fields ["state","value"]) with the state
    /// written exactly once. `make_promise`/`vm_promise_from_state` used to
    /// allocate the "fulfilled" state and then overwrite it, wasting one
    /// `String` per promise on the hot `.then`/await capability path.
    pub(crate) fn make_promise_with_state(&mut self, state: &str, v: Value) -> Result<Value, String> {
        let shape = self.promise_shape();
        let proto = self.builtin_proto_for("Promise");
        let obj = self.heap.allocate(shape, 2);
        {
            let h = heap_get_mut(&mut self.heap, obj)?;
            h.fields[0] = Value::String(state.into());
            h.fields[1] = v;
            set_proto_link(h, Some(proto));
        }
        Ok(Value::Object(obj))
    }

    /// Build a fulfilled Promise object wrapping `v` (fields ["fulfilled", v]).
    pub(crate) fn make_promise(&mut self, v: Value) -> Result<Value, String> {
        self.make_promise_with_state("fulfilled", v)
    }

    /// Is `shape_id` a Promise shape? Fast path on the cached canonical
    /// `promise_shape_id`; otherwise fall back to the shape-name test so a
    /// shape-TRANSITIONED promise (e.g. `p.then = fn` keeps the "Promise" name
    /// but mints a new shape_id) is still recognised — exactly matching the
    /// original `shape_name(..) == "Promise"` form, but without cloning the name.
    #[inline]
    pub(crate) fn vm_is_promise_shape(&self, shape_id: u32) -> bool {
        self.promise_shape_id == Some(shape_id)
            || self.heap.get_shape(shape_id).is_some_and(|s| s.name == "Promise")
    }

    /// Snapshot the completion of a native Promise in the existing settled
    /// subset. Do not conflate a rejection reason that is itself a Promise
    /// with a normal return of a Promise.
    ///
    /// Hot path: the canonical VM Promise shape (fields ["state","value"]) is
    /// matched by the cached `promise_shape_id` — one heap read, no shape-name
    /// clone. Shape-transitioned promises fall back to the name test, so the
    /// accepted set is identical to the original name-comparing form. An
    /// out-of-range ref or a non-Promise shape is `Ok(None)`, exactly as before.
    pub(crate) fn vm_promise_completion(&self, value: &Value) -> Result<Option<(String, Value)>, String> {
        let Value::Object(o) = value else { return Ok(None); };
        let Some(h) = heap_get(&self.heap, *o).ok() else { return Ok(None); };
        if !self.vm_is_promise_shape(h.shape_id) {
            return Ok(None);
        }
        let Some(Value::String(state)) = h.fields.first() else {
            return Err("Promise state slot missing".into());
        };
        Ok(Some((state.to_string(), h.fields.get(1).cloned().unwrap_or(Value::Undefined))))
    }

    /// Borrowed state of a native Promise ("pending"/"fulfilled"/"rejected"),
    /// or `None` for a non-Promise. Reads the heap once and never allocates,
    /// so callers that only branch on the state (queue/settle) avoid cloning
    /// the state `String` and the settled value that `vm_promise_completion`
    /// returns. The borrow ends when the returned `&str` is dropped, so a
    /// following `&mut self` heap mutation is still allowed.
    #[inline]
    pub(crate) fn vm_promise_state(&self, value: &Value) -> Option<&str> {
        let Value::Object(o) = value else { return None; };
        let h = heap_get(&self.heap, *o).ok()?;
        if !self.vm_is_promise_shape(h.shape_id) {
            return None;
        }
        match h.fields.first() {
            Some(Value::String(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    fn vm_promise_from_state(&mut self, state: &str, value: Value) -> Result<Value, String> {
        let p = self.make_promise_with_state(state, value)?;
        if state=="rejected"{self.audit_promise_rejected(&p);}
        Ok(p)
    }

    /// Async return and normal reaction completion use Promise resolution,
    /// not a fulfilled promise containing a second native promise.
    /// Pending/foreign thenable scheduling is not implemented by this step.
    pub(crate) fn vm_adopt_promise_result(&mut self, value: Value) -> Result<Value, String> {
        match self.vm_promise_completion(&value)? {
            Some((state, _)) if state == "pending" => {
                let target = self.vm_promise_from_state("pending", Value::Undefined)?;
                self.vm_resolve_job_promise(target.clone(), value, None)?;
                Ok(target)
            }
            Some((state, result)) => {
                self.audit_promise_handled(&value);
                self.vm_promise_from_state(&state, result)
            },
            None => self.make_promise(value),
        }
    }

    pub(crate) fn vm_finish_promise_reaction(
        &mut self, reaction: crate::vm::interpreter::RetPromise, value: Value,
    ) -> Result<Value, String> {
        use crate::vm::interpreter::RetPromise;
        match reaction {
            RetPromise::Executor(cell) => self.vm_finish_promise_executor(cell, None),
            RetPromise::SuperPromiseExecutor { .. } => Ok(value),
            RetPromise::TryGuest { .. } => Err("Promise.try guest callback requires its continuation".into()),
            RetPromise::Try(_) => Err("Promise.try callback needs dedicated continuation".into()),
            RetPromise::StackDispose(_) | RetPromise::StackUse { .. } | RetPromise::AsyncStackUse { .. } =>
                Err("disposal callback requires dedicated continuation".into()),
            RetPromise::AsyncResume(_) => Err("async resume requires its dedicated continuation".into()),
            RetPromise::Combinator { .. } => Err("combinator requires its dedicated continuation".into()),
            RetPromise::ThenGetter { .. } => Err("then getter requires its dedicated continuation".into()),
            RetPromise::ImportOptionsGetter { .. } => Err("import options getter requires its dedicated continuation".into()),
            RetPromise::ImportAttributeGetter { .. } => Err("import attribute getter requires its dedicated continuation".into()),
            RetPromise::ImportSpecifier { .. } => Err("import specifier conversion requires its dedicated continuation".into()),
            RetPromise::AsyncFromSyncConstructor(_) => Err("async iterator constructor getter requires its dedicated continuation".into()),
            RetPromise::AwaitConstructor(_) => Err("await constructor getter requires its dedicated continuation".into()),
            RetPromise::Wrap => self.vm_adopt_promise_result(value),
            RetPromise::Adopt(original) => {
                if let Some((state, reason)) = self.vm_promise_completion(&value)? {
                    if state != "fulfilled" {
                        return self.vm_promise_from_state(&state, reason);
                    }
                }
                self.vm_adopt_promise_result(original)
            }
        }
    }

    // Create a real NewPromiseCapability for a nonintrinsic constructor.
    // Construct(C,[executor]) is performed through the canonical Reflect
    // continuation so arbitrary guest code, including proxy traps, runs on
    // the VM. The executor stores the first pair once in a GC-traced cell.
    // Non-callable Promise.prototype.finally must Invoke(receiver.then,
    // [onFinally,onFinally]). SpeciesConstructor runs first even though
    // its result is not used. All observable getter/call effects and VM
    // continuations are preserved without AST fallback.
    fn vm_promise_finally_noncallable_start(&mut self,module:&BytecodeModule,
        receiver:Value,handler:Value)->Result<BuiltinOutcome,String>{
        if !self.reflect_object(&receiver){
            return Err("TypeError: Promise.finally requires an object receiver".into());
        }
        self.reflect_suboperation(module,
            ReflectContinuation::PromiseFinallyCtor{
                receiver:receiver.clone(),handler
            },"Reflect.get",vec![receiver,Value::String("constructor".into())])
    }

    fn vm_promise_finally_noncallable_invoke(&mut self,module:&BytecodeModule,
        receiver:Value,handler:Value)->Result<BuiltinOutcome,String>{
        self.reflect_suboperation(module,
            ReflectContinuation::PromiseFinallyThen{
                receiver:receiver.clone(),handler
            },"Reflect.get",vec![receiver,Value::String("then".into())])
    }

    /// Complete SuppressedError's GetMessage -> ToString(message) -> ordered
    /// own-field creation using the actual VM guest callback machinery.
    /// A cross-constructor newTarget (if any) is read only *after* the
    /// message conversion and all constructor validations.
    fn vm_suppressed_construct_guest(&mut self,module:&BytecodeModule,
        args:Vec<Value>,new_target:Option<Value>)->Result<BuiltinOutcome,String>{
        let message=args.get(2).cloned().unwrap_or(Value::Undefined);
        if self.reflect_object(&message){
            return self.reflect_callback(module,
                ReflectContinuation::SuppressedMessage{args,new_target},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),
                    method:"TemplateToString".into()},
                Value::Undefined,vec![message]);
        }
        let instance=self.vm_construct_suppressed_error(&args)?;
        if let Some(target)=new_target{
            return self.reflect_suboperation(module,
                ReflectContinuation::InstantNewProto{instance},
                "Reflect.get",vec![target,Value::String("prototype".into())]);
        }
        Ok(BuiltinOutcome::Direct(instance))
    }

    fn vm_guest_promise_capability_start(&mut self,module:&BytecodeModule,
        constructor:Value,method:&str,args:Vec<Value>)->Result<BuiltinOutcome,String>{
        let cell=self.vm_combinator_cell("PromiseCapability",
            vec![Value::Undefined,Value::Undefined,Value::Bool(false)])?;
        let executor=Value::BuiltinMethod{
            receiver:Box::new(cell.clone()),
            method:"PromiseInternal.capability".into(),
        };
        let argv=self.vm_array_from_values(vec![executor])?;
        self.reflect_suboperation(module,
            ReflectContinuation::PromiseCapabilityConstruct{
                constructor:constructor.clone(),cell,method:method.into(),args,
            },"Reflect.construct",vec![constructor,argv])
    }

    /// Complete a custom Promise.try callback through a real guest-provided
    /// resolve or reject. Invoke exactly once with an actual Reflect VM
    /// continuation, rather than fabricating a resolved Promise.
    pub(crate) fn vm_guest_promise_try_settle(&mut self,module:&BytecodeModule,
        promise:Value,capability:Value,value:Value)->Result<BuiltinOutcome,String>{
        self.reflect_callback(module,ReflectContinuation::PromiseCapabilityDone{promise},
            capability,Value::Undefined,vec![value])
    }

    fn vm_guest_promise_capability_finish(&mut self,module:&BytecodeModule,
        _constructor:Value,cell:Value,method:String,args:Vec<Value>,
        promise:Value)->Result<BuiltinOutcome,String>{
        if !self.reflect_object(&promise){
            return Err("TypeError: promise constructor did not return an object".into());
        }
        let Value::Object(o)=cell else{
            return Err("TypeError: invalid Promise capability".into());
        };
        let slots=heap_get(&self.heap,o)?.fields.clone();
        if slots.get(2)!=Some(&Value::Bool(true))
            || !self.reflect_callable(&slots[0])
            || !self.reflect_callable(&slots[1]){
            return Err("TypeError: Promise capability resolve and reject must be callable".into());
        }
        match method.as_str(){
            "Promise.withResolvers"=>{
                let out=self.vm_new_object()?;
                for (k,v) in [
                    ("promise",promise),("resolve",slots[0].clone()),
                    ("reject",slots[1].clone())]{
                    if !self.vm_set_prop(out.clone(),Value::String(k.into()),v)?{
                        return Err("TypeError: cannot materialize Promise capability".into());
                    }
                }
                Ok(BuiltinOutcome::Direct(out))
            }
            "Promise.try"=>{
                let callback=args.first().cloned().unwrap_or(Value::Undefined);
                let call_args=args.into_iter().skip(1).collect();
                let resolve=slots[0].clone();
                let reject=slots[1].clone();
                if !self.reflect_callable(&callback){
                    let err=self.vm_make_error("TypeError","Promise.try callback is not callable")?;
                    return self.vm_guest_promise_try_settle(module,promise,reject,err);
                }
                match self.call_function_value(module,callback,Value::Undefined,call_args){
                    Ok(BuiltinOutcome::Pushed)=>{
                        let f=self.frames.last_mut().ok_or("missing Promise.try guest callback frame")?;
                        f.ret_promise=Some(crate::vm::interpreter::RetPromise::TryGuest{
                            promise,resolve,reject
                        });
                        Ok(BuiltinOutcome::Pushed)
                    },
                    Ok(BuiltinOutcome::Direct(value))=>
                        self.vm_guest_promise_try_settle(module,promise,resolve,value),
                    Ok(BuiltinOutcome::Raise(error))=>
                        self.vm_guest_promise_try_settle(module,promise,reject,error),
                    Err(e)=>{
                        if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                            let err=self.vm_make_error(kind,msg)?;
                            self.vm_guest_promise_try_settle(module,promise,reject,err)
                        }else{Err(e)}
                    }
                }
            }
            // Custom combinator capabilities use the real constructor
            // executor from NewPromiseCapability, not an intrinsic Promise
            // substituted for the user-visible result. The existing native
            // combinator settlement engine drives a private pending Promise
            // and dispatches its settlement to the supplied callbacks.
            "Promise.all"|"Promise.race"|"Promise.allSettled"|"Promise.any"
            |"Promise.allKeyed"|"Promise.allSettledKeyed"=>{
                use crate::vm::interpreter::PromiseJob;
                let kind=method.clone();
                let input=args.first().cloned().unwrap_or(Value::Undefined);
                let internal_target=self.vm_pending_promise()?;
                let reaction_target=self.vm_pending_promise()?;
                // One GC-traced bridge cell guards against duplicate resolve:
                // an empty iterable settles synchronously per ECMAScript;
                // the queued native reaction may run later but will observe
                // the already-settled flag and do nothing.
                let bridge=self.vm_combinator_cell("PromiseCapabilityBridge",
                    vec![slots[0].clone(),slots[1].clone(),Value::Bool(false)])?;
                self.vm_queue_promise_job(PromiseJob{
                    source:internal_target.clone(),
                    target:reaction_target,
                    fulfill:Value::BuiltinMethod{
                        receiver:Box::new(bridge.clone()),
                        method:"PromiseInternal.capBridgeFulfill".into()
                    },
                    reject:Value::BuiltinMethod{
                        receiver:Box::new(bridge.clone()),
                        method:"PromiseInternal.capBridgeReject".into()
                    },
                    finally:false,adopt:false,thenable:false,restore:None,
                    await_frame:None
                })?;
                self.vm_combine_builtin_target(module,&kind,_constructor,input,
                    internal_target,promise,bridge)
            }
            "Promise.resolve"|"Promise.reject"=>{
                let callback=if method=="Promise.resolve"{slots[0].clone()}else{slots[1].clone()};
                let input=args.first().cloned().unwrap_or(Value::Undefined);
                self.reflect_callback(module,
                    ReflectContinuation::PromiseCapabilityDone{promise},
                    callback,Value::Undefined,vec![input])
            }
            _=>Err("unsupported Promise capability method".into())
        }
    }

    fn vm_promise_resolver_pair(&mut self, promise: Value) -> Result<(Value, Value, Value), String> {
        // Port the reference interpreter's shared once-only resolving cell.
        // Both resolving functions retain the same heap cell through their
        // BuiltinMethod receiver, including across guest calls and GC.
        let shape = self.heap.create_shape("PromiseResolveCell".into(),
            vec!["«promise»".into(), "«resolved»".into()],
            vec![crate::vm::helpers::dynamic_field_type(); 2], 0,
            crate::vm::helpers::object_elem_kind());
        let o = self.heap.allocate(shape, 2);
        let h = heap_get_mut(&mut self.heap, o)?;
        h.fields[0] = promise;
        h.fields[1] = Value::Bool(false);
        let cell = Value::Object(o);
        let resolve = Value::BuiltinMethod { receiver: Box::new(cell.clone()), method: "PromiseInternal.resolve".into() };
        let reject = Value::BuiltinMethod { receiver: Box::new(cell.clone()), method: "PromiseInternal.reject".into() };
        Ok((cell, resolve, reject))
    }

    fn vm_call_promise_resolver(&mut self, cell: Value, rejected: bool, value: Value) -> Result<BuiltinOutcome, String> {
        let Value::Object(o) = cell else { return Err("missing Promise resolving cell".into()); };
        if !shape_name_is(self, o, "PromiseResolveCell") {
            return Err("invalid Promise resolving cell".into());
        }
        let h = heap_get_mut(&mut self.heap, o)?;
        if matches!(h.fields.get(1), Some(Value::Bool(true))) { return Ok(BuiltinOutcome::Direct(Value::Undefined)); }
        // Mark resolved before any further work, including adoption.
        h.fields[1] = Value::Bool(true);
        let promise = h.fields[0].clone();
        if rejected {
            self.vm_settle_job_promise(promise, true, value)?;
        } else if self.vm_begin_resolve(promise, value, None, Some(Value::Undefined))? {
            return Ok(BuiltinOutcome::Pushed);
        }
        Ok(BuiltinOutcome::Direct(Value::Undefined))
    }

    pub(crate) fn vm_finish_promise_executor(&mut self, cell: Value, reason: Option<Value>) -> Result<Value, String> {
        let Value::Object(o) = &cell else { return Err("missing Promise executor cell".into()); };
        let promise = heap_get(&self.heap, *o)?.fields[0].clone();
        if let Some(v) = reason { self.vm_call_promise_resolver(cell, true, v)?; }
        Ok(promise)
    }

    /// Promise.try callback's completion is resolved using the same thenable
    /// assimilation machinery as ordinary promise resolving functions.
    /// A getter may push a guest frame; in that case it delivers the original
    /// capability to the parked call site only after the getter returns.
    pub(crate) fn vm_promise_try_finish(&mut self, target: Value, result: Result<Value,Value>) -> Result<BuiltinOutcome,String> {
        use crate::vm::ops_classes::PropOutcome;
        match result {
            Err(reason) => {
                self.vm_settle_job_promise(target.clone(),true,reason)?;
                Ok(BuiltinOutcome::Direct(target))
            }
            Ok(value) => {
                // Promise.try uses PromiseResolve(C, callbackResult). A real
                // Promise created by the intrinsic constructor is returned
                // by identity, not wrapped into a second Promise. Its
                // constructor lookup is observable, so only take this path
                // once ordinary [[Get]] produced the original intrinsic.
                if self.vm_promise_completion(&value)?.is_some(){
                    if matches!(self.vm_get_prop_or_accessor(
                        value.clone(),Value::String("constructor".into()))?,
                        PropOutcome::Value(Value::BuiltinMethod{method,..}) if method=="Promise"){
                        return Ok(BuiltinOutcome::Direct(value));
                    }
                }
                if self.vm_begin_resolve(target.clone(),value,None,Some(target.clone()))? {
                    Ok(BuiltinOutcome::Pushed)
                } else {Ok(BuiltinOutcome::Direct(target))}
            }
        }
    }

    /// Construct intrinsic Promise via a derived class super(executor).
    /// Install actual Promise internal slots on the already allocated
    /// derived instance, retaining its subclass prototype and identity.
    /// Resolving cells refer to that SAME object across async VM suspension.
    pub(crate) fn vm_super_construct_promise(&mut self,module:&BytecodeModule,
        instance:Value,executor:Value)->Result<BuiltinOutcome,String>{
        use crate::vm::interpreter::RetPromise;
        let callable=self.reflect_callable(&executor)
            && !matches!(&executor,Value::Object(o)
                if crate::vm::helpers::is_class(&self.heap,*o));
        if !callable{return Err("TypeError: Promise resolver is not callable".into());}
        let Value::Object(io)=instance.clone() else{
            return Err("TypeError: Promise super receiver must be an object".into());
        };
        let shape=self.promise_shape();
        {
            let h=heap_get_mut(&mut self.heap,io)?;
            h.shape_id=shape;
            h.fields=vec![Value::String("pending".into()),Value::Undefined];
        }
        let (cell,resolve,reject)=self.vm_promise_resolver_pair(instance.clone())?;
        match self.call_function_value(module,executor,Value::Undefined,
            vec![resolve,reject]){
            Ok(BuiltinOutcome::Pushed)=>{
                let frame=self.frames.last_mut()
                    .ok_or("missing Promise super executor frame")?;
                frame.ret_promise=Some(RetPromise::SuperPromiseExecutor{cell,instance});
                frame.is_super_ctor_call=true;
                Ok(BuiltinOutcome::Pushed)
            },
            Ok(BuiltinOutcome::Direct(_))=>{
                self.vm_finish_promise_executor(cell,None)?;
                Ok(BuiltinOutcome::Direct(instance))
            },
            Ok(BuiltinOutcome::Raise(reason))=>{
                self.vm_finish_promise_executor(cell,Some(reason))?;
                Ok(BuiltinOutcome::Direct(instance))
            },
            Err(e)=>{
                if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                    let reason=self.vm_make_error(kind,msg)?;
                    self.vm_finish_promise_executor(cell,Some(reason))?;
                    Ok(BuiltinOutcome::Direct(instance))
                }else{Err(e)}
            },
        }
    }

    /// Complete the derived Promise constructor this-binding without
    /// replacing its native Promise identity or subclass prototype.
    pub(crate) fn vm_super_promise_bind(&mut self,instance:Value)->Result<(),String>{
        let caller=self.frames.last_mut().ok_or("missing derived Promise frame")?;
        caller.super_initialized=true;
        caller.this_val=instance.clone();
        caller.ctor_this=Some(instance.clone());
        let env=caller.env.clone();
        if let Some(Value::Object(eo))=env{
            if let Some(slot)=self.heap.get_shape(heap_get(&self.heap,eo)?.shape_id)
                .and_then(|s|s.field_names.iter().position(|name|name=="«this»")){
                heap_get_mut(&mut self.heap,eo)?.fields[slot]=instance;
            }
        }
        Ok(())
    }

    fn vm_construct_promise(&mut self, module: &BytecodeModule, executor: Value) -> Result<BuiltinOutcome, String> {
        use crate::vm::interpreter::RetPromise;
        let callable = matches!(&executor, Value::Closure { .. } | Value::BuiltinMethod { .. })
            || matches!(&executor, Value::Object(o) if crate::vm::helpers::is_closure(&self.heap, *o)
                || crate::vm::helpers::has_bound_function_fields(&self.heap, *o));
        if !callable { return Err("TypeError: Promise executor is not callable".into()); }
        let promise = self.vm_promise_from_state("pending", Value::Undefined)?;
        let (cell, resolve, reject) = self.vm_promise_resolver_pair(promise)?;
        match self.call_function_value(module, executor, Value::Undefined, vec![resolve, reject]) {
            Ok(BuiltinOutcome::Pushed) => {
                self.frames.last_mut().ok_or("missing Promise executor frame")?.ret_promise = Some(RetPromise::Executor(cell));
                Ok(BuiltinOutcome::Pushed)
            }
            Ok(BuiltinOutcome::Direct(_)) => Ok(BuiltinOutcome::Direct(self.vm_finish_promise_executor(cell, None)?)),
            Ok(BuiltinOutcome::Raise(v)) => Ok(BuiltinOutcome::Direct(self.vm_finish_promise_executor(cell, Some(v))?)),
            Err(e) => {
                if let Some((kind, msg)) = crate::vm::helpers::js_exception(&e) {
                    let v = self.vm_make_error(kind, msg)?;
                    Ok(BuiltinOutcome::Direct(self.vm_finish_promise_executor(cell, Some(v))?))
                } else { Err(e) }
            }
        }
    }

    pub(crate) fn vm_queue_promise_job(&mut self, job: crate::vm::interpreter::PromiseJob) -> Result<(), String> {
        if job.thenable {
            self.promise_jobs.push_back(job);
            return Ok(());
        }
        // Only the source's state is branched on here; `vm_promise_state`
        // reads it without cloning the state String or the settled value.
        let pending = match self.vm_promise_state(&job.source) {
            Some(s) => s == "pending",
            None => return Err("non-Promise job source".into()),
        };
        self.audit_promise_handled(&job.source);
        if pending {
            self.promise_waiters.push(job);
        } else {
            self.promise_jobs.push_back(job);
        }
        Ok(())
    }

    /// Settle once, then append registered reactions in registration order.
    pub(crate) fn vm_settle_job_promise(&mut self, target: Value, rejected: bool, value: Value) -> Result<(), String> {
        match self.vm_promise_state(&target) {
            None => return Err("non-Promise job target".into()),
            Some(s) if s != "pending" => return Ok(()),
            Some(_) => {}
        }
        let Value::Object(o) = target else { unreachable!() };
        let h = heap_get_mut(&mut self.heap, o)?;
        h.fields[0] = Value::String(if rejected { "rejected" } else { "fulfilled" }.into());
        h.fields[1] = value;
        if rejected {self.audit_promise_rejected(&target);}
        let mut remaining = Vec::new();
        for job in std::mem::take(&mut self.promise_waiters) {
            if job.source == target {
                self.promise_jobs.push_back(job);
            } else {
                remaining.push(job);
            }
        }
        self.promise_waiters = remaining;
        Ok(())
    }

    fn vm_resolve_job_promise(&mut self, target: Value, value: Value, restore: Option<Value>) -> Result<(), String> {
        use crate::vm::interpreter::PromiseJob;
        if target == value {
            let e = self.vm_make_error("TypeError", "Chaining cycle detected for promise")?;
            return self.vm_settle_job_promise(target, true, e);
        }
        if self.vm_promise_completion(&value)?.is_some() {
            // Promise adoption itself is queued, so even an already
            // settled source does not jump ahead of previously queued jobs.
            self.vm_queue_promise_job(PromiseJob {
                source: value, target, fulfill: Value::Undefined, reject: Value::Undefined,
                finally: false, adopt: true, thenable: false, restore, await_frame: None,
            })
        } else if let Some(original) = restore {
            let (state, result) = self.vm_promise_completion(&original)?.ok_or("finally lost original Promise")?;
            self.vm_settle_job_promise(target, state == "rejected", result)
        } else {
            self.vm_settle_job_promise(target, false, value)
        }
    }

    pub(crate) fn vm_pending_promise(&mut self) -> Result<Value, String> {
        self.vm_promise_from_state("pending", Value::Undefined)
    }

    // AsyncFromSyncIteratorContinuation resolves the element using the
    // intrinsic Promise constructor, then schedules a separate reaction
    // before the consumer's await. Constructor access is synchronous, and
    // an abrupt getter rejects the adapter's promise rather than throwing
    // directly from the for-await expression.
    fn async_from_sync_value(&mut self,module:&BytecodeModule,value:Value)->Result<BuiltinOutcome,String>{
        use crate::vm::ops_classes::PropOutcome;
        use crate::vm::interpreter::RetPromise;
        if self.vm_promise_completion(&value)?.is_some() {
            let constructor=match self.vm_get_prop_or_accessor(value.clone(),Value::String("constructor".into())){
                Ok(PropOutcome::Value(c))=>c,
                Ok(PropOutcome::Getter(f,recv))=>match self.call_function_value(module,f,recv,Vec::new()){
                    Ok(BuiltinOutcome::Direct(c))=>c,
                    Ok(BuiltinOutcome::Pushed)=>{
                        self.frames.last_mut().ok_or("missing constructor getter")?.ret_promise=Some(RetPromise::AsyncFromSyncConstructor(value));
                        return Ok(BuiltinOutcome::Pushed);
                    }
                    Ok(BuiltinOutcome::Raise(reason))=>return Ok(BuiltinOutcome::Direct(self.make_rejected_promise(reason)?)),
                    Err(e)=>return self.async_from_sync_lookup_error(e),
                },
                Err(e)=>return self.async_from_sync_lookup_error(e),
            };
            return self.async_from_sync_after_constructor(value,constructor);
        }
        self.async_from_sync_after_constructor(value,Value::Undefined)
    }

    fn async_from_sync_lookup_error(&mut self,e:String)->Result<BuiltinOutcome,String>{
        if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
            let reason=self.vm_make_error(kind,msg)?;
            Ok(BuiltinOutcome::Direct(self.make_rejected_promise(reason)?))
        }else{Err(e)}
    }

    pub(crate) fn async_from_sync_after_constructor(&mut self,value:Value,constructor:Value)->Result<BuiltinOutcome,String>{
        use crate::vm::interpreter::PromiseJob;
        let target=self.vm_pending_promise()?;
        let identity=matches!(constructor,Value::BuiltinMethod{method,..} if method=="Promise") && self.vm_promise_completion(&value)?.is_some();
        let source=if identity{value.clone()}else{self.vm_pending_promise()?};
        self.vm_queue_promise_job(PromiseJob{
            source:source.clone(),target:target.clone(),fulfill:Value::Undefined,reject:Value::Undefined,
            finally:false,adopt:true,thenable:false,restore:None,await_frame:None,
        })?;
        if !identity && self.vm_begin_resolve(source,value,None,Some(target.clone()))? {
            return Ok(BuiltinOutcome::Pushed);
        }
        Ok(BuiltinOutcome::Direct(target))
    }

    pub(crate) fn vm_await_source(&mut self, value: Value) -> Result<Option<Value>, String> {
        use crate::vm::ops_classes::PropOutcome;
        use crate::vm::interpreter::RetPromise;
        if self.vm_promise_completion(&value)?.is_some() {
            let constructor=match self.vm_get_prop_or_accessor(value.clone(),Value::String("constructor".into()))?{
                PropOutcome::Value(c)=>c,
                PropOutcome::Getter(f,recv)=>{
                    let module=self.module.clone().ok_or("await without module")?;
                    match self.call_function_value(&module,f,recv,Vec::new())? {
                        BuiltinOutcome::Direct(c)=>c,
                        BuiltinOutcome::Pushed=>{
                            self.frames.last_mut().ok_or("missing Await constructor getter")?.ret_promise=Some(RetPromise::AwaitConstructor(value));
                            return Ok(None);
                        }
                        BuiltinOutcome::Raise(reason)=>{self.unwind(&module,reason)?;return Ok(None);}
                    }
                }
            };
            return self.vm_await_after_constructor(value,constructor);
        }
        self.vm_await_after_constructor(value,Value::Undefined)
    }

    pub(crate) fn vm_await_after_constructor(&mut self,value:Value,constructor:Value)->Result<Option<Value>,String>{
        if matches!(constructor,Value::BuiltinMethod{method,..} if method=="Promise") && self.vm_promise_completion(&value)?.is_some(){
            return Ok(Some(value));
        }
        let source=self.vm_pending_promise()?;
        if self.vm_begin_resolve(source.clone(),value,None,Some(source.clone()))?{Ok(None)}else{Ok(Some(source))}
    }

    pub(crate) fn vm_resolve_async_return(&mut self, target: Value, value: Value) -> Result<(), String> {
        self.vm_begin_resolve(target, value, None, None)?;
        Ok(())
    }

    pub(crate) fn vm_promise_callable(&self, value: &Value) -> bool {
        matches!(value, Value::Closure { .. } | Value::BuiltinMethod { .. })
            || matches!(value, Value::Object(o) if crate::vm::helpers::is_closure(&self.heap, *o)
                || crate::vm::helpers::has_bound_function_fields(&self.heap, *o))
    }

    pub(crate) fn vm_reject_resolution(&mut self, target: Value, reason: Value) -> Result<(), String> {
        self.vm_settle_job_promise(target, true, reason)
    }

    // Resolution reads then exactly once, synchronously. A getter uses an
    // ordinary verified guest frame, with a continuation carrying the
    // target and the original receiver. Calling then itself is a queued job.
    fn vm_begin_resolve(&mut self, target: Value, value: Value, restore: Option<Value>, deliver: Option<Value>) -> Result<bool, String> {
        use crate::vm::ops_classes::PropOutcome;
        use crate::vm::interpreter::RetPromise;
        if target == value {
            let reason = self.vm_make_error("TypeError", "Chaining cycle detected for promise")?;
            self.vm_settle_job_promise(target, true, reason)?;
            return Ok(false);
        }
        if !matches!(&value, Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. }) {
            self.vm_finish_then_get(target, value, restore, Value::Undefined)?;
            return Ok(false);
        }
        match self.vm_get_prop_or_accessor(value.clone(), Value::String("then".into())) {
            Ok(PropOutcome::Value(then)) => self.vm_finish_then_get(target, value, restore, then)?,
            Ok(PropOutcome::Getter(f, recv)) => {
                let module = self.module.clone().ok_or("Promise resolution without module")?;
                match self.call_function_value(&module, f, recv, Vec::new()) {
                    Ok(BuiltinOutcome::Direct(then)) => self.vm_finish_then_get(target, value, restore, then)?,
                    Ok(BuiltinOutcome::Pushed) => {
                        self.frames.last_mut().ok_or("missing then getter frame")?.ret_promise =
                            Some(RetPromise::ThenGetter { target, receiver: value, restore, deliver });
                        return Ok(true);
                    }
                    Ok(BuiltinOutcome::Raise(reason)) => self.vm_settle_job_promise(target, true, reason)?,
                    Err(e) => {
                        if let Some((kind,msg)) = crate::vm::helpers::js_exception(&e) {
                            let reason = self.vm_make_error(kind,msg)?;
                            self.vm_settle_job_promise(target,true,reason)?;
                        } else { return Err(e); }
                    }
                }
            }
            Err(e) => {
                if let Some((kind,msg)) = crate::vm::helpers::js_exception(&e) {
                    let reason = self.vm_make_error(kind,msg)?;
                    self.vm_settle_job_promise(target,true,reason)?;
                } else { return Err(e); }
            }
        }
        Ok(false)
    }

    pub(crate) fn vm_finish_then_get(&mut self, target: Value, receiver: Value, restore: Option<Value>, then: Value) -> Result<(), String> {
        use crate::vm::interpreter::PromiseJob;
        if !self.vm_promise_callable(&then) {
            return if let Some(original) = restore {
                let (state,result) = self.vm_promise_completion(&original)?.ok_or("finally lost original Promise")?;
                self.vm_settle_job_promise(target,state=="rejected",result)
            } else { self.vm_settle_job_promise(target,false,receiver) };
        }
        // Fast path only for the original native then method. Custom then
        // methods (including on a native Promise) must run as guest jobs.
        if matches!(&then, Value::BuiltinMethod { method,.. } if method=="Promise.then")
            && self.vm_promise_completion(&receiver)?.is_some() {
            return self.vm_resolve_job_promise(target,receiver,restore);
        }
        let target = if let Some(original) = restore {
            let intermediate = self.vm_promise_from_state("pending",Value::Undefined)?;
            self.vm_resolve_job_promise(target,intermediate.clone(),Some(original))?;
            intermediate
        } else { target };
        self.vm_queue_promise_job(PromiseJob {
            source:receiver,target,fulfill:then,reject:Value::Undefined,
            finally:false,adopt:false,thenable:true,restore:None,await_frame:None,
        })
    }

    pub(crate) fn vm_complete_promise_job(&mut self, rejected: bool, value: Value) -> Result<(), String> {
        let job = self.active_promise_job.take().ok_or("missing active Promise job")?;
        if matches!(&job.fulfill,Value::BuiltinMethod{method,..} if matches!(method.as_str(),"AsyncDisposeInternal.getter"|"AsyncDisposeInternal.return")){
            let module=self.module.clone().ok_or("AsyncIterator.asyncDispose missing module")?;
            return self.vm_async_dispose_guest_finish(&module,job,rejected,value);
        }
        if matches!(&job.fulfill,Value::BuiltinMethod{method,..} if method=="AsyncStackInternal.guest"){
            let module=self.module.clone().ok_or("AsyncDisposableStack missing module")?;
            return self.vm_async_stack_guest_finish(&module,job,rejected,value);
        }
        if matches!(&job.fulfill,Value::BuiltinMethod{method,..} if method=="ArrayAsyncInternal.guest"){
            let module=self.module.clone().ok_or("Array.fromAsync without installed module")?;
            return self.vm_array_async_guest_complete(&module,job,rejected,value);
        }
        if let Value::BuiltinMethod{receiver,method}=&job.fulfill {
            if method=="AsyncGeneratorInternal.returnConstructor" {
                return if rejected {self.async_gen_resume_return(receiver,true,value)} else {self.async_gen_after_constructor((**receiver).clone(),job.target,value)};
            }
        }
        if job.thenable {
            if rejected { self.vm_call_promise_resolver(job.reject,true,value)?; }
            return Ok(());
        }
        if rejected {
            self.vm_settle_job_promise(job.target, true, value)
        } else {
            let restore = if job.finally { Some(job.source) } else { None };
            self.vm_begin_resolve(job.target, value, restore, None)?;
            Ok(())
        }
    }

    // Shared Promise combinator state lives on the ordinary heap so queued
    // jobs and pending sources keep the result capability and values alive.
    fn vm_combinator_cell(&mut self, name: &str, fields: Vec<Value>) -> Result<Value,String> {
        let n = fields.len();
        let shape = self.heap.create_shape(name.into(),
            (0..n).map(|i| format!("«slot{i}»")).collect(),
            vec![crate::vm::helpers::dynamic_field_type(); n], 0,
            crate::vm::helpers::object_elem_kind());
        let o = self.heap.allocate(shape, n);
        heap_get_mut(&mut self.heap,o)?.fields = fields;
        Ok(Value::Object(o))
    }

    fn vm_combinator_countdown(&mut self, cell: Value) -> Result<(),String> {
        let Value::Object(o) = cell else { return Err("missing combinator state".into()); };
        let h = heap_get_mut(&mut self.heap,o)?;
        let Value::Int(n) = h.fields[2] else { return Err("invalid combinator count".into()); };
        if n <= 0 { return Err("invalid combinator countdown".into()); }
        h.fields[2] = Value::Int(n-1);
        if n != 1 { return Ok(()); }
        let kind = h.fields[0].clone();
        let target = h.fields[1].clone();
        let values = h.fields[3].clone();
        if kind == Value::String("Promise.any".into()) {
            let error = self.vm_make_error("AggregateError","All promises were rejected")?;
            self.vm_set_prop(error.clone(),Value::String("errors".into()),values)?;
            if let Value::Object(e)=error {
                self.property_attrs.insert((e.0,"errors".into()),(true,false,true));
            }
            self.vm_settle_job_promise(target,true,error)
        } else {
            self.vm_settle_job_promise(target,false,values)
        }
    }

    fn vm_combinator_element(&mut self, element: Value, rejected: bool, value: Value) -> Result<(),String> {
        let Value::Object(e) = element else { return Err("missing combinator element".into()); };
        let h = heap_get_mut(&mut self.heap,e)?;
        if h.fields[2] == Value::Bool(true) { return Ok(()); }
        h.fields[2] = Value::Bool(true);
        let cell = h.fields[0].clone();
        let key = h.fields[1].clone();
        let Value::Object(o) = cell else { return Err("missing combinator state".into()); };
        let state = heap_get(&self.heap,o)?.fields.clone();
        let Value::String(kind) = &state[0] else { return Err("invalid combinator kind".into()); };
        let target = state[1].clone();
        if kind == "Promise.race" || ((kind == "Promise.all" || kind=="Promise.allKeyed") && rejected)
            || (kind == "Promise.any" && !rejected) {
            return self.vm_settle_job_promise(target,rejected,value);
        }
        let item = if matches!(kind.as_str(),"Promise.allSettled"|"Promise.allSettledKeyed") {
            let obj = self.vm_new_object()?;
            self.vm_set_prop(obj.clone(),Value::String("status".into()),
                Value::String(if rejected {"rejected"} else {"fulfilled"}.into()))?;
            self.vm_set_prop(obj.clone(),Value::String(if rejected {"reason"} else {"value"}.into()),value)?;
            obj
        } else { value };
        if matches!(kind.as_str(),"Promise.allKeyed"|"Promise.allSettledKeyed"){
            // Preserve the result object's enumerated key order. Values are
            // written only after their real Promise job settles; keys were
            // reserved earlier in PerformPromiseAllKeyed.
            if !self.vm_set_prop(state[3].clone(),key,item)?{
                return Err("TypeError: cannot write keyed Promise result".into());
            }
        }else{
            let Value::Int(index)=key else{return Err("invalid combinator array index".into())};
            let Value::Object(array)=state[3] else{return Err("missing combinator array".into())};
            let h=heap_get_mut(&mut self.heap,array)?;
            *h.fields.get_mut(index as usize).ok_or("invalid combinator result index")?=item;
        }
        self.vm_combinator_countdown(cell)
    }

    // All intermediate values are retained in one ordinary heap object.
    // Slots 0..3 are the settlement state shared with the element jobs;
    // slots 4..9 hold input, iterator, next method, step, input value, source.
    /// Invoke the external user-supplied Promise capability exactly once.
    /// An empty iterable does so synchronously; queued Promise jobs must not
    /// replay that side effect. The capability and state are traced via
    /// regular heap fields, never raw JS object addresses.
    fn vm_combine_bridge_callback(&mut self,module:&BytecodeModule,
        bridge:Value,rejected:bool,value:Value)->Result<BuiltinOutcome,String>{
        let Value::Object(o)=bridge else{
            return Err("TypeError: invalid Promise combinator bridge".into());
        };
        if shape_name_ref(self,o)!=Some("PromiseCapabilityBridge"){
            return Err("TypeError: malformed Promise combinator bridge".into());
        }
        let h=heap_get_mut(&mut self.heap,o)?;
        if h.fields.get(2)==Some(&Value::Bool(true)){
            return Ok(BuiltinOutcome::Direct(Value::Undefined));
        }
        h.fields[2]=Value::Bool(true);
        let callback=h.fields[if rejected{1}else{0}].clone();
        self.call_function_value(module,callback,Value::Undefined,vec![value])
    }

    fn vm_combine_builtin(&mut self,module:&BytecodeModule,
        kind:&str,constructor:Value,input:Value)->Result<BuiltinOutcome,String>{
        if !matches!(&constructor,Value::BuiltinMethod{method,..} if method=="Promise"){
            // NewPromiseCapability(C) first: the guest constructor may
            // invoke accessors, throw, or push genuine VM frames.
            return self.vm_guest_promise_capability_start(
                module,constructor,kind,vec![input]);
        }
        let target=self.vm_pending_promise()?;
        self.vm_combine_builtin_target(module,kind,constructor,input,target.clone(),target,Value::Undefined)
    }

    /// Internal native settlement and external guest capability share
    /// exactly one traced state record. The native target drives FIFO
    /// reaction jobs; the caller sees the actual capability's promise.
    fn vm_combine_builtin_target(&mut self,module:&BytecodeModule,
        kind:&str,constructor:Value,input:Value,
        target:Value,external_promise:Value,bridge:Value)->Result<BuiltinOutcome,String>{
        let keyed=matches!(kind,"Promise.allKeyed"|"Promise.allSettledKeyed");
        let values=if keyed{
            // The keyed combinators allocate a null-prototype dictionary,
            // not a normal Object or an Array. Their own keys are reserved
            // in original enumeration order before Promise jobs can settle.
            let obj=self.vm_new_object()?;
            self.vm_set_proto(obj.clone(),Value::Null)?;
            obj
        }else{self.make_array_value(Vec::new())};
        // Heap-traced state: [kind, capability, pendingCount, output, input,
        // iterator, nextMethod, currentKeyOrStep, elementValue, source,
        // constructor, resolveMethod, ownKeys, cursor]. These original
        // 14 fields are EXACTLY preserved for the optimized native Promise
        // fast path. Only guest constructor capabilities append the traced
        // externalPromise and callback bridge slots.
        let custom=!matches!(bridge,Value::Undefined);
        let mut fields=vec![
            Value::String(kind.into()),target,Value::Int(1),values,input,
            Value::Undefined,Value::Undefined,Value::Undefined,Value::Undefined,
            Value::Undefined,constructor,Value::Undefined,
            Value::Undefined,Value::Int(0),
        ];
        if custom{
            fields.push(external_promise);
            fields.push(bridge);
        }
        let cell=self.vm_combinator_cell("PromiseCombinator",fields)?;
        self.vm_combine_resume(module,cell,CombineStage::Start,Value::Undefined)
    }

    #[inline]
    fn vm_combine_visible_result(state:&[Value])->Value{
        // Native intrinsic combinators keep their original 14-slot state.
        // Only custom constructor combinators carry a guest-visible Promise.
        state.get(14).unwrap_or(&state[1]).clone()
    }

    fn vm_combine_slots(&self, cell: &Value) -> Result<Vec<Value>,String> {
        let Value::Object(o) = cell else { return Err("missing combinator state".into()); };
        Ok(heap_get(&self.heap,*o)?.fields.clone())
    }

    fn vm_combine_store(&mut self, cell: &Value, index: usize, value: Value) -> Result<(),String> {
        let Value::Object(o) = cell else { return Err("missing combinator state".into()); };
        *heap_get_mut(&mut self.heap,*o)?.fields.get_mut(index).ok_or("invalid combinator slot")? = value;
        Ok(())
    }

    fn vm_combine_get(&mut self,module:&BytecodeModule,obj:Value,key:Value) -> Result<BuiltinOutcome,String> {
        use crate::vm::ops_classes::PropOutcome;
        match self.vm_get_prop_or_accessor(obj,key)? {
            PropOutcome::Value(v)=>Ok(BuiltinOutcome::Direct(v)),
            PropOutcome::Getter(f,recv)=>self.call_function_value(module,f,recv,Vec::new()),
        }
    }

    fn vm_combine_fail(&mut self,module:&BytecodeModule,cell:Value,reason:Value)->Result<BuiltinOutcome,String>{
        let slots=self.vm_combine_slots(&cell)?;
        if let Some(Value::Object(bridge))=slots.get(15){
            let callback=heap_get(&self.heap,*bridge)?.fields[1].clone();
            return self.reflect_callback(module,ReflectContinuation::PromiseCapabilityDone{promise:Self::vm_combine_visible_result(&slots)},
                callback,Value::Undefined,vec![reason]);
        }
        self.vm_settle_job_promise(slots[1].clone(),true,reason)?;
        Ok(BuiltinOutcome::Direct(Self::vm_combine_visible_result(&slots)))
    }

    pub(crate) fn vm_combine_abrupt(&mut self,module:&BytecodeModule,cell:Value,stage:CombineStage,reason:Value)->Result<BuiltinOutcome,String>{
        use CombineStage::*;
        if matches!(stage,CloseGet|CloseCall){
            let original=self.vm_combine_slots(&cell)?[8].clone();
            return self.vm_combine_fail(module,cell,original);
        }
        if matches!(stage,ResolveValue|NativeThen|GuestThenReturn|Enqueue){
            // PerformPromise* failed after IteratorStepValue succeeded:
            // IteratorClose(throw) preserves the original abrupt value.
            let slots=self.vm_combine_slots(&cell)?;
            self.vm_combine_store(&cell,8,reason.clone())?;
            return match self.vm_combine_get(module,slots[5].clone(),Value::String("return".into())){
                Ok(BuiltinOutcome::Direct(v))=>self.vm_combine_resume(module,cell,CloseGet,v),
                Ok(BuiltinOutcome::Pushed)=>{
                    self.frames.last_mut().ok_or("missing iterator close frame")?.ret_promise=Some(crate::vm::interpreter::RetPromise::Combinator{cell,stage:CloseGet});
                    Ok(BuiltinOutcome::Pushed)
                },
                Ok(BuiltinOutcome::Raise(_))=>self.vm_combine_fail(module,cell,reason),
                Err(e) if crate::vm::helpers::js_exception(&e).is_some()=>self.vm_combine_fail(module,cell,reason),
                Err(e)=>Err(e),
            };
        }
        if stage==ResolveThen {
            let source=self.vm_combine_slots(&cell)?[9].clone();
            self.vm_settle_job_promise(source,true,reason)?;
            return self.vm_combine_resume(module,cell,Enqueue,Value::Undefined);
        }
        self.vm_combine_fail(module,cell,reason)
    }

    pub(crate) fn vm_combine_resume(&mut self,module:&BytecodeModule,cell:Value,stage:CombineStage,value:Value)->Result<BuiltinOutcome,String>{
        match self.vm_combine_drive(module,cell.clone(),stage,value) {
            Ok(outcome)=>Ok(outcome),
            Err(e)=>if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                let reason=self.vm_make_error(kind,msg)?;
                self.vm_combine_abrupt(module,cell,stage,reason)
            }else{Err(e)},
        }
    }

    fn vm_combine_drive(&mut self,module:&BytecodeModule,cell:Value,mut stage:CombineStage,mut value:Value)->Result<BuiltinOutcome,String>{
        use CombineStage::*;
        use crate::vm::interpreter::{PromiseJob,RetPromise};
        loop{
            let state=self.vm_combine_slots(&cell)?;
            let object_like=|v:&Value|matches!(v,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..});
            let (next_stage,outcome)=match stage{
                // Spec GetPromiseResolve(C) is observable, is called once,
                // and happens before GetIterator or iterating any elements.
                Start => (GetResolve,self.vm_combine_get(module,state[10].clone(),
                    Value::String("resolve".into()))),
                GetResolve=>{
                    if !self.vm_promise_callable(&value){
                        return Err("TypeError: Promise.resolve is not callable".into());
                    }
                    self.vm_combine_store(&cell,11,value)?;
                    if matches!(&state[0],Value::String(s) if matches!(s.as_str(),
                        "Promise.allKeyed"|"Promise.allSettledKeyed")){
                        if !object_like(&state[4]){
                            return Err("TypeError: keyed Promise input must be an object".into());
                        }
                        (KeyedOwnKeys,self.vm_reflect_call(module,"Reflect.ownKeys",
                            &[state[4].clone()]))
                    }else{
                        (IteratorMethod,self.vm_combine_get(module,state[4].clone(),
                            Value::Symbol(crate::vm::ops_iter::SYMBOL_ITERATOR)))
                    }
                },
                // Reflect.ownKeys validates duplicate/invalid proxy keys and
                // preserves the canonical string-then-symbol order.
                KeyedOwnKeys=>{
                    let Value::Object(keys)=&value else{
                        return Err("TypeError: keyed Promise ownKeys was not an Array".into())
                    };
                    if crate::vm::helpers::shape_name_of(&self.heap,*keys).as_deref()!=Some("Array"){
                        return Err("TypeError: keyed Promise ownKeys was not an Array".into());
                    }
                    self.vm_combine_store(&cell,12,value)?;
                    stage=KeyedNext;value=Value::Undefined;continue;
                }
                KeyedNext=>{
                    let Value::Object(keys)=&state[12] else{
                        return Err("missing Promise keyed ownKeys record".into())
                    };
                    let pos=match state[13]{Value::Int(i) if i>=0=>i as usize,_=>
                        return Err("invalid Promise keyed cursor".into())};
                    let (length,key)={
                        let h=heap_get(&self.heap,*keys)?;
                        (h.fields.len(),h.fields.get(pos).cloned())
                    };
                    if pos>=length{
                        let empty=state[2]==Value::Int(1);
                        self.vm_combinator_countdown(cell.clone())?;
                        if empty&&state.get(15).is_some_and(|bridge|!matches!(bridge,Value::Undefined)){
                            let (status,result)=self.vm_promise_completion(&state[1])?
                                .ok_or("missing native Promise combinator bridge")?;
                            (GuestCapabilitySettled,
                                self.vm_combine_bridge_callback(module,
                                    state.get(15).cloned().unwrap_or(Value::Undefined),status=="rejected",result))
                        }else{return Ok(BuiltinOutcome::Direct(Self::vm_combine_visible_result(&state)));}
                    }else{
                        let key=key.ok_or("Promise keyed own key missing")?;
                        if !matches!(key,Value::String(_)|Value::Utf16String(_)|Value::Symbol(_)){
                            return Err("TypeError: invalid Promise keyed property key".into());
                        }
                        self.vm_combine_store(&cell,7,key.clone())?;
                        (KeyedDescriptor,self.vm_reflect_call(module,"Reflect.getOwnPropertyDescriptor",
                            &[state[4].clone(),key]))
                    }
                }
                KeyedDescriptor=>{
                    if matches!(value,Value::Undefined){
                        let Value::Int(pos)=state[13] else{return Err("invalid keyed cursor".into())};
                        self.vm_combine_store(&cell,13,Value::Int(pos+1))?;
                        stage=KeyedNext;value=Value::Undefined;continue;
                    }
                    if !object_like(&value){
                        return Err("TypeError: invalid keyed property descriptor".into());
                    }
                    let enumerable=self.vm_get_prop(value,Value::String("enumerable".into()))?;
                    if !crate::vm::helpers::to_boolean(&enumerable){
                        let Value::Int(pos)=state[13] else{return Err("invalid keyed cursor".into())};
                        self.vm_combine_store(&cell,13,Value::Int(pos+1))?;
                        stage=KeyedNext;value=Value::Undefined;continue;
                    }
                    // Reserve result key BEFORE observable [[Get]] and
                    // PromiseResolve; later completions only update values.
                    if !self.vm_set_prop(state[3].clone(),state[7].clone(),Value::Undefined)?{
                        return Err("TypeError: cannot reserve keyed Promise result".into());
                    }
                    (KeyedValue,self.vm_combine_get(module,state[4].clone(),state[7].clone()))
                }
                KeyedValue=>{
                    self.vm_combine_store(&cell,8,value.clone())?;
                    (KeyedResolved,self.call_function_value(module,state[11].clone(),
                        state[10].clone(),vec![value]))
                }
                KeyedResolved=>{
                    if !object_like(&value){
                        return Err("TypeError: Promise.resolve returned non-object".into());
                    }
                    self.vm_combine_store(&cell,9,value.clone())?;
                    (KeyedThen,self.vm_combine_get(module,value,Value::String("then".into())))
                }
                KeyedThen=>{
                    // Invoke the returned then exactly once with a genuine
                    // VM-managed pair of element callbacks. A native Promise
                    // keeps the existing fast job registration; foreign then
                    // getters/methods can push a guest frame and resume at
                    // KeyedAfterThen without replaying any prior getter.
                    if !self.vm_promise_callable(&value){
                        return Err("TypeError: keyed Promise then is not callable".into());
                    }
                    let Value::Int(count)=state[2] else{return Err("invalid combinator count".into())};
                    if count>=1_000_000{return Err("RangeError: Promise keyed element limit".into())}
                    self.vm_combine_store(&cell,2,Value::Int(count+1))?;
                    let element=self.vm_combinator_cell("PromiseElement",
                        vec![cell.clone(),state[7].clone(),Value::Bool(false)])?;
                    if matches!(&value,Value::BuiltinMethod{method,..} if method=="Promise.then"){
                        self.vm_queue_promise_job(PromiseJob{
                            source:state[9].clone(),target:state[1].clone(),
                            fulfill:Value::BuiltinMethod{receiver:Box::new(element),
                                method:"PromiseInternal.combineElement".into()},
                            reject:Value::Undefined,finally:false,adopt:false,thenable:false,
                            restore:None,await_frame:None,
                        })?;
                        stage=KeyedAfterThen;value=Value::Undefined;continue;
                    }
                    let fulfilled=Value::BuiltinMethod{receiver:Box::new(element.clone()),
                        method:"PromiseInternal.combineElementFulfill".into()};
                    let rejected=if state[0]==Value::String("Promise.allSettledKeyed".into()){
                        Value::BuiltinMethod{receiver:Box::new(element),
                            method:"PromiseInternal.combineElementReject".into()}
                    }else{
                        Value::BuiltinMethod{receiver:Box::new(state[1].clone()),
                            method:"PromiseInternal.combineRejectCapability".into()}
                    };
                    (KeyedAfterThen,self.call_function_value(module,value,
                        state[9].clone(),vec![fulfilled,rejected]))
                }
                KeyedAfterThen=>{
                    // Callback settlement may have happened synchronously or
                    // may happen after this guest call returns. Keep the
                    // result/remaining-count on the traced combinator cell;
                    // release only the per-element temporary root slots.
                    for i in 7..=9{self.vm_combine_store(&cell,i,Value::Undefined)?;}
                    let Value::Int(pos)=state[13] else{return Err("invalid keyed cursor".into())};
                    self.vm_combine_store(&cell,13,Value::Int(pos+1))?;
                    stage=KeyedNext;value=Value::Undefined;continue;
                }
                IteratorMethod=>{
                    if !self.vm_promise_callable(&value){return Err("TypeError: Promise combinator input is not iterable".into());}
                    (Iterator,self.call_function_value(module,value,state[4].clone(),Vec::new()))
                }
                Iterator=>{
                    if !object_like(&value){return Err("TypeError: iterator is not an object".into());}
                    self.vm_combine_store(&cell,5,value.clone())?;
                    (NextMethod,self.vm_combine_get(module,value,Value::String("next".into())))
                }
                NextMethod=>{
                    if !self.vm_promise_callable(&value){return Err("TypeError: iterator next is not callable".into());}
                    self.vm_combine_store(&cell,6,value.clone())?;
                    (Step,self.call_function_value(module,value,state[5].clone(),Vec::new()))
                }
                Step=>{
                    if !object_like(&value){return Err("TypeError: iterator result is not an object".into());}
                    self.vm_combine_store(&cell,7,value.clone())?;
                    (Done,self.vm_combine_get(module,value,Value::String("done".into())))
                }
                Done=>{
                    if crate::vm::helpers::to_boolean(&value){
                        if state[0]==Value::String("Promise.race".into()){
                            return Ok(BuiltinOutcome::Direct(Self::vm_combine_visible_result(&state)));
                        }
                        let empty=state[2]==Value::Int(1);
                        self.vm_combinator_countdown(cell.clone())?;
                        if empty&&state.get(15).is_some_and(|bridge|!matches!(bridge,Value::Undefined)){
                            let (status,result)=self.vm_promise_completion(&state[1])?
                                .ok_or("missing native Promise combinator bridge")?;
                            (GuestCapabilitySettled,
                                self.vm_combine_bridge_callback(module,
                                    state.get(15).cloned().unwrap_or(Value::Undefined),
                                    status=="rejected",result))
                        }else{return Ok(BuiltinOutcome::Direct(Self::vm_combine_visible_result(&state)));}
                    }else{
                        (ElementValue,self.vm_combine_get(module,state[7].clone(),Value::String("value".into())))
                    }
                }
                CloseGet=>{
                    if !self.vm_promise_callable(&value){
                        return self.vm_combine_fail(module,cell,state[8].clone());
                    }
                    (CloseCall,self.call_function_value(module,value,state[5].clone(),vec![]))
                }
                CloseCall=>return self.vm_combine_fail(module,cell,state[8].clone()),
                RejectSettled|GuestCapabilitySettled=>{
                    return Ok(BuiltinOutcome::Direct(Self::vm_combine_visible_result(&state)));
                }
                ElementValue=>{
                    self.vm_combine_store(&cell,8,value.clone())?;
                    // Invoke the exact once-fetched resolve method for EVERY
                    // element. Even intrinsic Promise.resolve has observable
                    // call ordering. Its Pushed guest-frame completion is
                    // handled by the existing RetPromise::Combinator root.
                    (ResolveValue,self.call_function_value(module,state[11].clone(),
                        state[10].clone(),vec![value]))
                }
                ResolveValue=>{
                    if !object_like(&value){
                        return Err("TypeError: Promise.resolve returned non-object".into());
                    }
                    self.vm_combine_store(&cell,9,value.clone())?;
                    (NativeThen,self.vm_combine_get(module,value,Value::String("then".into())))
                }
                ResolveThen=>{
                    self.vm_finish_then_get(state[9].clone(),state[8].clone(),None,value)?;
                    stage=Enqueue;
                    value=Value::Undefined;
                    continue;
                }
                NativeThen=>{
                    if !self.vm_promise_callable(&value){
                        return Err("TypeError: Promise combinator then is not callable".into());
                    }
                    // Existing direct native-Promise job registration is the
                    // unmodified fast path. Guest then must get real
                    // resolve/reject callback arguments and the original
                    // receiver; it can throw, park, and invoke callbacks
                    // synchronously, with no replay of the iterator.
                    if matches!(&value,Value::BuiltinMethod{method,..} if method=="Promise.then"){
                        stage=Enqueue;value=Value::Undefined;continue;
                    }
                    let Value::Object(array)=state[3] else{return Err("missing combinator values".into());};
                    let index=heap_get(&self.heap,array)?.fields.len();
                    if index>=1_000_000{return Err("RangeError: Promise combinator limit exceeded".into());}
                    let race=state[0]==Value::String("Promise.race".into());
                    if !race{
                        heap_get_mut(&mut self.heap,array)?.fields.push(Value::Undefined);
                        let Value::Int(count)=state[2] else{return Err("invalid combinator count".into());};
                        self.vm_combine_store(&cell,2,Value::Int(count+1))?;
                    }
                    let element=self.vm_combinator_cell("PromiseElement",
                        vec![cell.clone(),Value::Int(index as i32),Value::Bool(false)])?;
                    let bridge=if let Some(Value::Object(o))=state.get(15){Some(heap_get(&self.heap,*o)?.fields.clone())}else{None};
                    let on_fulfilled=if matches!(&state[0],Value::String(k) if k=="Promise.race"||k=="Promise.any") && bridge.is_some(){
                        bridge.as_ref().unwrap()[0].clone()
                    }else{Value::BuiltinMethod{
                        receiver:Box::new(element.clone()),
                        method:"PromiseInternal.combineElementFulfill".into()}};
                    let on_rejected=if matches!(&state[0],Value::String(s) if s=="Promise.any"||s=="Promise.allSettled"){
                        Value::BuiltinMethod{receiver:Box::new(element),
                            method:"PromiseInternal.combineElementReject".into()}
                    }else if let Some(b)=bridge.as_ref(){b[1].clone()}
                    else{
                        Value::BuiltinMethod{receiver:Box::new(state[1].clone()),
                            method:"PromiseInternal.combineRejectCapability".into()}
                    };
                    (GuestThenReturn,self.call_function_value(module,value,
                        state[9].clone(),vec![on_fulfilled,on_rejected]))
                }
                GuestThenReturn=>{
                    for i in 7..=9 {self.vm_combine_store(&cell,i,Value::Undefined)?;}
                    (Step,self.call_function_value(module,state[6].clone(),state[5].clone(),Vec::new()))
                }
                Enqueue=>{
                    let Value::Object(array)=state[3] else{return Err("missing combinator values".into());};
                    let index=heap_get(&self.heap,array)?.fields.len();
                    if index>=1_000_000{return Err("RangeError: Promise combinator limit exceeded".into());}
                    heap_get_mut(&mut self.heap,array)?.fields.push(Value::Undefined);
                    let Value::Int(count)=state[2] else{return Err("invalid combinator count".into());};
                    self.vm_combine_store(&cell,2,Value::Int(count+1))?;
                    let element=self.vm_combinator_cell("PromiseElement",vec![cell.clone(),Value::Int(index as i32),Value::Bool(false)])?;
                    self.vm_queue_promise_job(PromiseJob{
                        source:state[9].clone(),target:state[1].clone(),
                        fulfill:Value::BuiltinMethod{receiver:Box::new(element),method:"PromiseInternal.combineElement".into()},
                        reject:Value::Undefined,finally:false,adopt:false,thenable:false,restore:None,await_frame:None,
                    })?;
                    // Once an element is queued, its job owns the required
                    // source and the shared capability; drop temporary slots.
                    for i in 7..=9 {self.vm_combine_store(&cell,i,Value::Undefined)?;}
                    (Step,self.call_function_value(module,state[6].clone(),state[5].clone(),Vec::new()))
                }
            };
            match outcome{
                Ok(BuiltinOutcome::Direct(v))=>{stage=next_stage;value=v;}
                Ok(BuiltinOutcome::Pushed)=>{
                    let frame=self.frames.last_mut().ok_or("missing combinator guest frame")?;
                    if frame.ret_promise.is_some(){return Err("combinator guest continuation collision".into());}
                    frame.ret_promise=Some(RetPromise::Combinator{cell,stage:next_stage});
                    return Ok(BuiltinOutcome::Pushed);
                }
                other=>{
                    let reason=match other{
                        Ok(BuiltinOutcome::Raise(v))=>v,
                        Err(e)=>if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){self.vm_make_error(kind,msg)?}else{return Err(e)},
                        _=>unreachable!(),
                    };
                    if next_stage==ResolveThen{
                        let source=self.vm_combine_slots(&cell)?[9].clone();
                        self.vm_settle_job_promise(source,true,reason)?;
                        stage=Enqueue;
                        value=Value::Undefined;
                    }else{return self.vm_combine_abrupt(module,cell,next_stage,reason);}
                }
            }
        }
    }

    fn async_gen_queue_return_job(&mut self,gen:Value,source:Value,method:&str)->Result<(),String>{
        use crate::vm::interpreter::PromiseJob;
        self.vm_queue_promise_job(PromiseJob{source,target:Value::Undefined,fulfill:Value::BuiltinMethod{receiver:Box::new(gen),method:method.into()},reject:Value::Undefined,finally:false,adopt:false,thenable:false,restore:None,await_frame:None})
    }

    pub(crate) fn async_gen_schedule_return(&mut self,gen:Value,value:Value)->Result<(),String>{
        use crate::vm::ops_classes::PropOutcome;
        if self.vm_promise_completion(&value)?.is_some() {
            // PromiseResolve's identity fast path is valid only if the
            // observable constructor is the intrinsic Promise constructor.
            if matches!(self.vm_get_prop_or_accessor(value.clone(),Value::String("constructor".into()))?,PropOutcome::Value(Value::BuiltinMethod{method,..}) if method=="Promise") {
                return self.async_gen_queue_return_job(gen,value,"AsyncGeneratorInternal.returnValue");
            }
        }
        let prepare=matches!(&value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..});
        // When resuming from a job checkpoint, no caller instruction is
        // parked beneath a getter. Begin foreign thenable resolution now,
        // so its getter is observed before the next queued reaction.
        if prepare && self.frames.is_empty() && self.vm_promise_completion(&value)?.is_none() {
            let target=self.vm_pending_promise()?;
            self.async_gen_queue_return_job(gen,target.clone(),"AsyncGeneratorInternal.returnValue")?;
            return self.vm_resolve_async_return(target,value);
        }
        let source=self.make_promise(value)?;
        self.async_gen_queue_return_job(gen,source,if prepare{"AsyncGeneratorInternal.prepareReturn"}else{"AsyncGeneratorInternal.returnValue"})
    }

    fn async_gen_after_constructor(&mut self,gen:Value,original:Value,constructor:Value)->Result<(),String>{
        if matches!(constructor,Value::BuiltinMethod{method,..} if method=="Promise") {
            return self.async_gen_queue_return_job(gen,original,"AsyncGeneratorInternal.returnValue");
        }
        let target=self.vm_pending_promise()?;
        self.async_gen_queue_return_job(gen,target.clone(),"AsyncGeneratorInternal.returnValue")?;
        self.vm_resolve_async_return(target,original)
    }

    pub(crate) fn vm_run_promise_job(&mut self, module: &BytecodeModule, mut job: crate::vm::interpreter::PromiseJob) -> Result<(), String> {
        if let Some(frame) = job.await_frame.take() {
            let (state, value) = self.vm_promise_completion(&job.source)?.ok_or("non-Promise await source")?;
            if state == "pending" { return Err("pending await reached runnable queue".into()); }
            return self.vm_resume_await(module, *frame, state == "rejected", value);
        }
        if job.thenable {
            let mut job = job;
            let (cell, resolve, reject) = self.vm_promise_resolver_pair(job.target.clone())?;
            let handler = job.fulfill.clone();
            let receiver = job.source.clone();
            job.reject = cell;
            self.active_promise_job = Some(job);
            return match self.call_function_value(module,handler,receiver,vec![resolve,reject]) {
                Ok(BuiltinOutcome::Direct(_)) => self.vm_complete_promise_job(false,Value::Undefined),
                Ok(BuiltinOutcome::Pushed) => Ok(()),
                Ok(BuiltinOutcome::Raise(v)) => self.vm_complete_promise_job(true,v),
                Err(e) => {
                    if let Some((kind,msg)) = crate::vm::helpers::js_exception(&e) {
                        let reason = self.vm_make_error(kind,msg)?;
                        self.vm_complete_promise_job(true,reason)
                    } else { Err(e) }
                }
            };
        }
        let (state, value) = self.vm_promise_completion(&job.source)?.ok_or("non-Promise reaction source")?;
        let rejected = state == "rejected";
        if state == "pending" {
            return Err("pending Promise reached runnable job queue".into());
        }
        if let Value::BuiltinMethod{receiver,method} = &job.fulfill {
            if matches!(method.as_str(),"AsyncStackInternal.step"|"AsyncStackInternal.await"){
                return self.vm_async_stack_run_job(module,job,rejected,value);
            }
            if matches!(method.as_str(),"AsyncDisposeInternal.start"|"AsyncDisposeInternal.await"){
                return self.vm_async_dispose_run_job(module,job,rejected,value);
            }
            if matches!(method.as_str(),"ArrayAsyncInternal.start"|"ArrayAsyncInternal.await"){
                return self.vm_array_async_job(module,job,rejected,value);
            }
            if method=="ModuleInternal.importReady"{
                return if rejected{self.vm_reject_resolution(job.target,value)}else{self.vm_resolve_async_return(job.target,(**receiver).clone())};
            }
            if method=="ModuleInternal.fulfilled"{
                if rejected{return Err("unexpected rejected module fulfillment job".into());}
                return self.module_graph_fulfilled(receiver);
            }
            if method=="AsyncGeneratorInternal.returnValue" {
                return self.async_gen_resume_return(receiver,rejected,value);
            }
            if method=="AsyncGeneratorInternal.prepareReturn" {
                use crate::vm::ops_classes::PropOutcome;
                let gen=(**receiver).clone();
                if self.vm_promise_completion(&value)?.is_some() {
                    match self.vm_get_prop_or_accessor(value.clone(),Value::String("constructor".into())) {
                        Ok(PropOutcome::Value(c))=>return self.async_gen_after_constructor(gen,value,c),
                        Ok(PropOutcome::Getter(f,recv))=>{
                            job.target=value;
                            job.fulfill=Value::BuiltinMethod{receiver:Box::new(gen),method:"AsyncGeneratorInternal.returnConstructor".into()};
                            self.active_promise_job=Some(job);
                            return match self.call_function_value(module,f,recv,Vec::new()) {
                                Ok(BuiltinOutcome::Direct(c))=>self.vm_complete_promise_job(false,c),
                                Ok(BuiltinOutcome::Pushed)=>Ok(()),
                                Ok(BuiltinOutcome::Raise(e))=>self.vm_complete_promise_job(true,e),
                                Err(e)=>if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){let reason=self.vm_make_error(kind,msg)?;self.vm_complete_promise_job(true,reason)}else{Err(e)},
                            };
                        }
                        Err(e)=>if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){let reason=self.vm_make_error(kind,msg)?;return self.async_gen_resume_return(&gen,true,reason)}else{return Err(e)},
                    }
                }
                let target=self.vm_pending_promise()?;
                self.async_gen_queue_return_job(gen,target.clone(),"AsyncGeneratorInternal.returnValue")?;
                return self.vm_resolve_async_return(target,value);
            }
            if method == "PromiseInternal.combineElement" {
                return self.vm_combinator_element((**receiver).clone(),rejected,value);
            }
        }
        if job.adopt {
            if !rejected {
                if let Some(original) = job.restore {
                    let (s, v) = self.vm_promise_completion(&original)?.ok_or("finally lost original Promise")?;
                    return self.vm_settle_job_promise(job.target, s == "rejected", v);
                }
            }
            return self.vm_settle_job_promise(job.target, rejected, value);
        }
        let handler = if rejected && !job.finally { job.reject.clone() } else { job.fulfill.clone() };
        let callable = matches!(&handler, Value::Closure { .. } | Value::BuiltinMethod { .. })
            || matches!(&handler, Value::Object(o) if crate::vm::helpers::is_closure(&self.heap, *o)
                || crate::vm::helpers::has_bound_function_fields(&self.heap, *o));
        if !callable {
            return self.vm_settle_job_promise(job.target, rejected, value);
        }
        let args = if job.finally { Vec::new() } else { vec![value] };
        self.active_promise_job = Some(job);
        match self.call_function_value(module, handler, Value::Undefined, args) {
            Ok(BuiltinOutcome::Direct(v)) => self.vm_complete_promise_job(false, v),
            Ok(BuiltinOutcome::Pushed) => Ok(()),
            Ok(BuiltinOutcome::Raise(v)) => self.vm_complete_promise_job(true, v),
            Err(e) => {
                if let Some((kind, msg)) = crate::vm::helpers::js_exception(&e) {
                    let v = self.vm_make_error(kind, msg)?;
                    self.vm_complete_promise_job(true, v)
                } else { Err(e) }
            }
        }
    }

    /// Heap array object from a value vector (the generator «queue»).
    pub(crate) fn make_array_value(&mut self, items: Vec<Value>) -> Value {
        let shape = self.array_shape();
        let n = items.len();
        let proto=self.builtin_proto_for("Array");
        let obj = self.heap.allocate(shape, n);
        if let Ok(h) = heap_get_mut(&mut self.heap, obj) {
            h.fields = items;
            set_proto_link(h,Some(proto));
        }
        Value::Object(obj)
    }

    /// Build the `{value, done}` iterator-result object.
    pub(crate) fn make_iter_result(&mut self, value: Value, done: bool) -> Result<Value, String> {
        let shape = self.iter_result_shape();
        let parent=self.object_prototype();
        let obj = self.heap.allocate(shape, 2);
        {
            let h = heap_get_mut(&mut self.heap, obj)?;
            h.fields[0] = value;
            h.fields[1] = Value::Bool(done);
            set_proto_link(h,Some(parent));
        }
        Ok(Value::Object(obj))
    }

    /// Read and advance a Generator object's answer cursor («pos» field):
    /// the next queued yield when one is pending (`done: false`); otherwise
    /// the recorded «ret» on the FIRST done answer (`done: true`); otherwise
    /// `undefined` — spec §25.2: once a generator is completed, later
    /// next()/throw()/return() calls answer {value: undefined, done: true}.
    pub(crate) fn gen_take_answer(
        &mut self,
        o: crate::reference::interpreter::ObjectRef,
    ) -> Result<(Value, bool), String> {
        let is_sync = shape_name_ref(self, o) == Some("Generator");
        let (q, ret, pos) = {
            let h = heap_get(&self.heap, o)?;
            let q = match h.fields.first() { Some(Value::Object(q)) => *q, _ => return Err("invalid generator queue".into()) };
            let pos = match h.fields.get(2) { Some(Value::Number(p)) => *p as usize, Some(Value::Int(i)) => *i as usize, _ => 0 };
            (q, h.fields.get(1).cloned().unwrap_or(Value::Undefined), pos)
        };
        let (value, done, next_pos) = {
            let queue = &mut heap_get_mut(&mut self.heap, q)?.fields;
            if pos < queue.len() {
                let value = std::mem::replace(&mut queue[pos], Value::Undefined);
                // The sync generator produces one result per resume. Once
                // consumed, reuse the queue allocation rather than retaining
                // every yield for the life of the generator. The eager async
                // path may still have multiple queued answers.
                let next = if is_sync && pos + 1 == queue.len() { queue.clear(); 0 } else { pos + 1 };
                (value, false, next)
            } else if pos == queue.len() {
                (ret, true, pos.saturating_add(1))
            } else {
                (Value::Undefined, true, pos)
            }
        };
        let h = heap_get_mut(&mut self.heap, o)?;
        h.fields[2] = Value::Number(next_pos as f64);
        if done { h.fields[1] = Value::Undefined; }
        Ok((value, done))
    }

    /// Answer for a generator body that has run to COMPLETION:
    /// `{value: «ret», done: true}`.
    ///
    /// Distinct from `gen_take_answer`, which drains the yield queue first. A
    /// completed body has no further yields to deliver, so the queue cursor is
    /// irrelevant — and answering from it would replay a yield the caller never
    /// consumed: `it.return(9)` on a generator parked at its first `yield`
    /// answered `{value: 1, done: false}` instead of `{value: 9, done: true}`,
    /// because the queue still held that yield at cursor 0.
    pub(crate) fn gen_completion_answer(
        &mut self,
        o: crate::reference::interpreter::ObjectRef,
    ) -> Result<(Value, bool), String> {
        let h = heap_get_mut(&mut self.heap, o)?;
        let value = h.fields.get(1).cloned().unwrap_or(Value::Undefined);
        if h.fields.len() > 1 {
            h.fields[1] = Value::Undefined;
        }
        Ok((value, true))
    }

    /// Answer a generator resume that did not raise: a body that re-yielded
    /// (still in `suspended_gens`) answers that yield with `done: false`; a
    /// body that ran to completion answers its recorded return value with
    /// `done: true`. Which of the two happened — not the queue cursor — decides,
    /// so a caller that resumes without having consumed the earlier yields is
    /// never handed a stale one.
    pub(crate) fn gen_resume_answer(&mut self, gen: &Value) -> Result<(Value, bool), String> {
        let Value::Object(o) = gen else {
            return Err("TypeError: invalid generator receiver".into());
        };
        let id = crate::vm::ops_async::generator_object_id(gen)?;
        if self.suspended_gens.contains_key(&id) {
            self.gen_take_answer(*o)
        } else {
            self.gen_completion_answer(*o)
        }
    }

    /// Builtin-method dispatch for `Value::BuiltinMethod` callees (the method
    /// table in `ops_objects::get_prop_object` hands out "Generator.next" /
    /// "Generator.throw" / "Generator.return" / "Promise.then" / … bound to
    /// their receiver). Semantics match the reference interpreter's eager
    /// model; anything the eager model cannot answer synchronously is a clean
    /// `Err` (sound refusal), never a guessed value.

    pub(crate) fn temporal_construct(
        &mut self,
        name: &str,
        args: &[Value],
    ) -> Result<Value, String> {
        use crate::runtime::temporal::{
            construct_native,
            NativeArg,
        };

        let count=match name{
            "Instant"=>1,"ZonedDateTime"=>3,"PlainDate"|"PlainMonthDay"|"PlainYearMonth"=>4,
            "PlainTime"=>6,"PlainDateTime"|"Duration"=>10,
            _=>return Err("TypeError: unknown Temporal constructor".into()),
        };
        let mut converted = Vec::with_capacity(count);
        for i in 0..count {
            let arg=args.get(i).unwrap_or(&Value::Undefined);
            if i==0 && matches!(name,"Instant"|"ZonedDateTime"){
                let exact=if let Some(digits)=crate::vm::helpers::bigint_digits(&self.heap,arg){
                    digits.parse::<i128>().map_err(|_|"RangeError: epoch nanoseconds out of range")?
                }else{
                    let n=match arg{
                        Value::Bool(b)=>num_bigint::BigInt::from(u8::from(*b)),
                        Value::String(s)=>crate::runtime::bigint::string_to_bigint(s).ok_or("SyntaxError: Cannot convert string to a BigInt")?,
                        Value::Utf16String(u)=>{
                            let s=String::from_utf16(u).map_err(|_|"SyntaxError: Cannot convert string to a BigInt")?;
                            crate::runtime::bigint::string_to_bigint(&s).ok_or("SyntaxError: Cannot convert string to a BigInt")?
                        }
                        _=>return Err("TypeError: epoch nanoseconds must convert to BigInt".into()),
                    };
                    use num_traits::ToPrimitive;
                    n.to_i128().ok_or("RangeError: epoch nanoseconds out of range")?
                };
                converted.push(NativeArg::Integer(exact));continue;
            }
            if name=="ZonedDateTime" && i==1 && matches!(arg,Value::Undefined){
                return Err("TypeError: Temporal time zone must be a string".into());
            }
            if matches!(arg, Value::Undefined) {
                converted.push(NativeArg::Missing);
                continue;
            }

            if matches!((name,i),("PlainDate",3)|("PlainDateTime",9)|
                ("PlainYearMonth",2)|("PlainMonthDay",2)) {
                let Value::String(calendar)=arg else {
                    return Err("TypeError: Temporal calendar must be a string".into());
                };
                temporal_rs::Calendar::try_from_utf8(calendar.as_bytes())
                    .map_err(|e|format!("RangeError: {e}"))?;
                converted.push(NativeArg::Text(calendar.to_string()));
                continue;
            }
            if name == "ZonedDateTime" && (i == 1 || i == 2) {
                match arg {
                    Value::String(s) => {
                        converted.push(NativeArg::Text(s.to_string()));
                    }
                    _ => return Err(
                        "TypeError: Temporal time zone must be a string"
                            .into()
                    ),
                }
                continue;
            }

            let number = match arg {
                Value::Int(n) => *n as f64,
                Value::Float(n) => *n as f64,
                Value::Number(n) => *n,
                Value::Bool(b) => if *b { 1.0 } else { 0.0 },
                Value::Null => 0.0,
                Value::String(s) => {
                    if s.trim().is_empty() {
                        0.0
                    } else {
                        s.trim().parse::<f64>().map_err(|_| {
                            "RangeError: invalid Temporal numeric argument"
                                .to_string()
                        })?
                    }
                }
                _ => return Err(
                    "TypeError: unsupported Temporal conversion".into()
                ),
            };

            if name=="Duration"{
                converted.push(NativeArg::Integer(crate::runtime::temporal::duration_field_integer(number)?));
                continue;
            }
            if !number.is_finite()
                || number.abs() > 9_007_199_254_740_991.0
            {
                return Err(
                    "RangeError: Temporal numeric argument out of range"
                        .into()
                );
            }

            converted.push(
                NativeArg::Integer(number.trunc() as i128)
            );
        }

        let native = construct_native(name, &converted)?;
        self.temporal_wrap_native(native)
    }


    fn temporal_bridge_value(
        &mut self,
        name: &str,
        value: Value,
        allow_bag: bool,
    ) -> Result<(crate::runtime::temporal::NativeTemporal, Vec<Value>), String> {
        use crate::runtime::temporal::{construct_native, NativeArg};

        let fields: &[&str] = match name {
            "PlainDate" => &["year", "month", "day"],
            "PlainTime" => &[
                "hour", "minute", "second", "millisecond",
                "microsecond", "nanosecond"
            ],
            "PlainDateTime" => &[
                "year", "month", "day", "hour", "minute",
                "second", "millisecond", "microsecond", "nanosecond"
            ],
            "PlainYearMonth" => &["year", "month"],
            _ => {
                return Err(format!(
                    "TypeError: unsupported Temporal operation type {name}"
                ));
            }
        };

        let object = match &value {
            Value::Object(o) => *o,
            _ => {
                return Err(
                    "TypeError: Temporal operation expects an object".into()
                );
            }
        };

        if !allow_bag {
            let shape =
                crate::vm::helpers::shape_name_of(&self.heap, object);

            if shape.as_deref() != Some(&format!("Temporal.{name}")) {
                return Err(format!(
                    "TypeError: incompatible receiver for Temporal.{name}"
                ));
            }
        }

        let mut raw = Vec::with_capacity(fields.len());
        let mut native_args = Vec::with_capacity(fields.len());

        for field_name in fields {
            let mut field = self.vm_get_prop(
                value.clone(),
                Value::String((*field_name).to_string().into()),
            )?;

            // ISO calendar property bags may specify monthCode instead
            // of month. Only ordinary M01..M12 is handled here.
            if *field_name == "month" && matches!(field, Value::Undefined) {
                let code = self.vm_get_prop(
                    value.clone(),
                    Value::String("monthCode".to_string().into()),
                )?;

                if let Value::String(s) = code {
                    if let Some(month_text) = s.strip_prefix('M') {
                        if month_text.len() == 2 {
                            if let Ok(month) = month_text.parse::<u8>() {
                                if (1..=12).contains(&month) {
                                    field = Value::Number(month as f64);
                                }
                            }
                        }
                    }
                }
            }

            let arg = match &field {
                Value::Undefined => NativeArg::Missing,
                Value::Int(n) => NativeArg::Integer(*n as i128),
                Value::Bool(b) => NativeArg::Integer(if *b { 1 } else { 0 }),
                Value::Null => NativeArg::Integer(0),
                Value::Number(n) => {
                    if !n.is_finite()
                        || n.fract() != 0.0
                        || n.abs() > 9007199254740991.0
                    {
                        return Err(
                            "RangeError: invalid Temporal integer".into()
                        );
                    }
                    NativeArg::Integer(*n as i128)
                }
                Value::Float(n) => {
                    let number = *n as f64;
                    if !number.is_finite()
                        || number.fract() != 0.0
                        || number.abs() > 9007199254740991.0
                    {
                        return Err(
                            "RangeError: invalid Temporal integer".into()
                        );
                    }
                    NativeArg::Integer(number as i128)
                }
                Value::String(s) => {
                    let number = s.trim().parse::<f64>().map_err(|_| {
                        "RangeError: invalid Temporal numeric string"
                            .to_string()
                    })?;

                    if !number.is_finite()
                        || number.fract() != 0.0
                        || number.abs() > 9007199254740991.0
                    {
                        return Err(
                            "RangeError: invalid Temporal integer".into()
                        );
                    }
                    NativeArg::Integer(number as i128)
                }
                _ => {
                    return Err(
                        "TypeError: unsupported Temporal field coercion".into()
                    );
                }
            };

            native_args.push(arg);
            raw.push(field);
        }

        let native = construct_native(name, &native_args)?;
        Ok((native, raw))
    }

    fn temporal_bridge_call(
        &mut self,
        name: &str,
        operation: &str,
        receiver: Value,
        args: &[Value],
    ) -> Result<Value, String> {
        let fields: &[&str] = match name {
            "PlainDate" => &["year", "month", "day"],
            "PlainTime" => &[
                "hour", "minute", "second", "millisecond",
                "microsecond", "nanosecond"
            ],
            "PlainDateTime" => &[
                "year", "month", "day", "hour", "minute",
                "second", "millisecond", "microsecond", "nanosecond"
            ],
            "PlainYearMonth" => &["year", "month"],
            _ => {
                return Err(format!(
                    "TypeError: unsupported Temporal operation: {name}"
                ));
            }
        };

        if operation == "from" {
            if matches!(args.get(1), Some(v) if !matches!(v, Value::Undefined)) {
                return Err(
                    "TypeError: Temporal.from options not yet supported".into()
                );
            }

            let first = args.first().cloned().ok_or_else(|| {
                "TypeError: Temporal.from requires an argument".to_string()
            })?;

            let (_, values) =
                self.temporal_bridge_value(name, first, true)?;

            return self.temporal_construct(name, &values);
        }

        let (left, right) = if operation == "compare" {
            (
                args.first().cloned().ok_or_else(|| {
                    "TypeError: Temporal.compare requires two arguments"
                        .to_string()
                })?,
                args.get(1).cloned().ok_or_else(|| {
                    "TypeError: Temporal.compare requires two arguments"
                        .to_string()
                })?,
            )
        } else {
            (
                receiver,
                args.first().cloned().ok_or_else(|| {
                    format!("TypeError: Temporal.{operation} requires an argument")
                })?,
            )
        };

        if matches!(operation, "until" | "since")
            && matches!(args.get(1), Some(v) if !matches!(v, Value::Undefined))
        {
            return Err(
                "TypeError: Temporal difference options not yet supported"
                    .into()
            );
        }

        let (a, _) =
            self.temporal_bridge_value(name, left, operation == "compare")?;
        let (b, _) = self.temporal_bridge_value(name, right, true)?;

        if matches!(operation, "compare" | "equals") {
            let mut ordering = std::cmp::Ordering::Equal;

            for field in fields {
                let left_number = a.numeric_property(field);
                let right_number = b.numeric_property(field);

                if let (Some(x), Some(y)) = (left_number, right_number) {
                    let comparison = x.cmp(&y);

                    if comparison != std::cmp::Ordering::Equal {
                        ordering = comparison;
                        break;
                    }
                }
            }

            if operation == "equals" {
                return Ok(Value::Bool(
                    ordering == std::cmp::Ordering::Equal
                ));
            }

            let number = match ordering {
                std::cmp::Ordering::Less => -1.0,
                std::cmp::Ordering::Equal => 0.0,
                std::cmp::Ordering::Greater => 1.0,
            };

            return Ok(Value::Number(number));
        }

        if !matches!(operation, "until" | "since") {
            return Err(format!(
                "TypeError: unsupported Temporal method {operation}"
            ));
        }

        let duration = a.difference(&b, operation == "since")?;

        let duration_fields = [
            "years", "months", "weeks", "days", "hours",
            "minutes", "seconds", "milliseconds",
            "microseconds", "nanoseconds"
        ];

        let mut values = Vec::with_capacity(duration_fields.len());

        for field in duration_fields {
            let number = duration.numeric_property(field).unwrap_or(0);

            if number > 9007199254740991
                || number < -9007199254740991
            {
                return Err(
                    "RangeError: Temporal duration precision limit".into()
                );
            }

            values.push(Value::Number(number as f64));
        }

        self.temporal_construct("Duration", &values)
    }


    fn temporal_option_string(&self,value:Value,label:&str)->Result<String,String>{
        match value {
            Value::String(s)=>Ok(s.to_string()),
            Value::Utf16String(s)=>String::from_utf16(&s)
                .map_err(|_|format!("RangeError: invalid {label}")),
            Value::Null=>Ok("null".into()),
            Value::Bool(b)=>Ok(if b{"true"}else{"false"}.into()),
            Value::Int(n)=>Ok(n.to_string()),
            Value::Float(n)=>Ok(crate::vm::helpers::js_number_to_string(n as f64)),
            Value::Number(n)=>Ok(crate::vm::helpers::js_number_to_string(n)),
            Value::Symbol(_)=>Err(format!("TypeError: {label} Symbol cannot be converted to string")),
            value if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some()=>
                Ok(crate::vm::helpers::bigint_digits(&self.heap,&value).unwrap().into()),
            _=>Err(format!("TypeError: {label} object ToPrimitive requires VM continuation")),
        }
    }

    fn temporal_batch_number(
        &mut self,
        object: Value,
        field: &str,
    ) -> Result<i128, String> {
        let value = self.vm_get_prop(
            object,
            Value::String(field.to_string().into()),
        )?;

        let number = match value {
            Value::Undefined => return Ok(0),
            Value::Int(n) => n as f64,
            Value::Float(n) => n as f64,
            Value::Number(n) => n,
            Value::Bool(b) => if b { 1.0 } else { 0.0 },
            Value::Null => 0.0,
            Value::String(s) => s.trim().parse::<f64>()
                .map_err(|_| "RangeError: invalid Temporal numeric field".to_string())?,
            _ => return Err("TypeError: invalid Temporal field".into()),
        };

        if !number.is_finite()
            || number.fract() != 0.0
            || number.abs() > 9007199254740991.0
        {
            return Err("RangeError: invalid Temporal integer".into());
        }

        Ok(number as i128)
    }


    fn temporal_duration_round_total(
        &mut self,
        operation: &str,
        receiver: Value,
        args: &[Value],
    ) -> Result<Value, String> {
        use crate::runtime::temporal::{
            construct_native, NativeArg, NativeTemporal
        };
        use temporal_rs::options::{Unit, RoundingOptions};

        let obj = match receiver {
            Value::Object(o) => o,
            _ => return Err(
                "TypeError: incompatible Temporal.Duration receiver".into()
            ),
        };

        if crate::vm::helpers::shape_name_of(&self.heap, obj)
            .as_deref() != Some("Temporal.Duration")
        {
            return Err(
                "TypeError: incompatible Temporal.Duration receiver".into()
            );
        }

        let receiver = Value::Object(obj);

        let fields = [
            "years","months","weeks","days","hours",
            "minutes","seconds","milliseconds","microseconds",
            "nanoseconds"
        ];

        let mut components = Vec::new();
        for field in fields {
            components.push(NativeArg::Integer(
                self.temporal_batch_number(receiver.clone(),field)?
            ));
        }

        let value = construct_native("Duration",&components)?;
        let NativeTemporal::Duration(duration) = value else {
            return Err("TypeError: invalid Duration".into());
        };

        let options = args.first().cloned().ok_or(
            "TypeError: Duration operation requires options"
        )?;

        let unit_value = match operation {
            "total" => match options {
                Value::String(ref s) => Value::String(s.clone().into()),
                Value::Object(_) => self.vm_get_prop(
                    options.clone(),Value::String("unit".into())
                )?,
                _ => return Err(
                    "TypeError: total requires a unit or options object".into()
                ),
            },
            "round" => match options {
                Value::String(ref s) => Value::String(s.clone().into()),
                Value::Object(_) => self.vm_get_prop(
                    options.clone(),
                    Value::String("smallestUnit".into())
                )?,
                _ => return Err(
                    "TypeError: round requires a unit or options object".into()
                ),
            },
            _ => return Err("TypeError: unknown Duration operation".into()),
        };

        let unit = match unit_value {
            Value::String(s) => match s.as_str() {
                "year" | "years" => Unit::Year,
                "month" | "months" => Unit::Month,
                "week" | "weeks" => Unit::Week,
                "day" | "days" => Unit::Day,
                "hour" | "hours" => Unit::Hour,
                "minute" | "minutes" => Unit::Minute,
                "second" | "seconds" => Unit::Second,
                "millisecond" | "milliseconds" => Unit::Millisecond,
                "microsecond" | "microseconds" => Unit::Microsecond,
                "nanosecond" | "nanoseconds" => Unit::Nanosecond,
                _ => return Err("RangeError: invalid Duration unit".into()),
            },
            _ => return Err("TypeError: Duration unit is required".into()),
        };

        // Relative-to calendrical rounding must not silently use
        // an incorrect fixed-day approximation.
        if let Value::Object(_) = &options {
            let relative = self.vm_get_prop(
                options.clone(),Value::String("relativeTo".into())
            )?;
            if !matches!(relative,Value::Undefined) {
                return Err(
                    "TypeError: relativeTo is not implemented yet".into()
                );
            }
        }

        if operation == "total" {
            let result = duration.total(unit,None)
                .map_err(|e| format!("RangeError: {e}"))?;

            let number = result.to_string().parse::<f64>()
                .map_err(|_| "RangeError: invalid duration total".to_string())?;

            return Ok(Value::Number(number));
        }

        let mut rounding = RoundingOptions::default();
        rounding.smallest_unit = Some(unit);


        if let Value::Object(_) = &options {
            let largest = self.vm_get_prop(
                options.clone(),
                Value::String("largestUnit".into())
            )?;

            if !matches!(largest, Value::Undefined) {
                rounding.largest_unit = Some(
                    match largest {
                        Value::String(s) => match s.as_str() {
                            "auto" => Unit::Auto,
                            "year" | "years" => Unit::Year,
                            "month" | "months" => Unit::Month,
                            "week" | "weeks" => Unit::Week,
                            "day" | "days" => Unit::Day,
                            "hour" | "hours" => Unit::Hour,
                            "minute" | "minutes" => Unit::Minute,
                            "second" | "seconds" => Unit::Second,
                            "millisecond" | "milliseconds" => Unit::Millisecond,
                            "microsecond" | "microseconds" => Unit::Microsecond,
                            "nanosecond" | "nanoseconds" => Unit::Nanosecond,
                            _ => return Err(
                                "RangeError: invalid largestUnit".into()
                            ),
                        },
                        _ => return Err(
                            "TypeError: invalid largestUnit".into()
                        ),
                    }
                );
            }

            let increment = self.vm_get_prop(
                options.clone(),
                Value::String("roundingIncrement".into())
            )?;

            if !matches!(increment, Value::Undefined) {
                let n = self.temporal_batch_number(
                    options.clone(), "roundingIncrement"
                )?;

                if n < 1 || n > u32::MAX as i128 {
                    return Err(
                        "RangeError: invalid roundingIncrement".into()
                    );
                }

                rounding.increment = Some(
                    temporal_rs::options::RoundingIncrement::try_new(
                        n as u32
                    ).map_err(|e| format!("RangeError: {e}"))?
                );
            }

            let mode = self.vm_get_prop(
                options.clone(),
                Value::String("roundingMode".into())
            )?;

            if !matches!(mode, Value::Undefined) {
                rounding.rounding_mode = Some(
                    match mode {
                        Value::String(s) => s.parse::<
                            temporal_rs::options::RoundingMode
                        >().map_err(
                            |e| format!("RangeError: {e}")
                        )?,
                        _ => return Err(
                            "TypeError: invalid roundingMode".into()
                        ),
                    }
                );
            }
        }

        let result = duration.round(rounding,None)
            .map_err(|e| format!("RangeError: {e}"))?;

        let mut out = Vec::new();
        let wrapped = NativeTemporal::Duration(result);

        for field in fields {
            let n = wrapped.numeric_property(field)
                .ok_or("TypeError: missing Duration component")?;
            if n.abs() > 9007199254740991 {
                return Err("RangeError: Duration precision limit".into());
            }
            out.push(Value::Number(n as f64));
        }

        self.temporal_construct("Duration",&out)
    }


    fn temporal_wrap_native(
        &mut self,
        native: crate::runtime::temporal::NativeTemporal,
    ) -> Result<Value,String> {
        use crate::runtime::temporal::NativeTemporal;
        // ECMAScript Duration internal slots are integral binary64 Numbers.
        // Match the reference interpreter's existing canonical normalization
        // BEFORE materializing guest fields or retaining the native sidecar.
        let native=native.into_js_duration_slots()?;
        let name = native.constructor_name();
        let mut keys = Vec::new();
        let mut values = Vec::new();
        for key in [
            "year","month","day","eraYear","hour","minute","second",
            "millisecond","microsecond","nanosecond","dayOfWeek",
            "dayOfYear","daysInMonth","daysInYear","monthsInYear",
            "epochMilliseconds","years","months","weeks","days","hours",
            "minutes","seconds","milliseconds","microseconds","nanoseconds"
        ] {
            if let Some(n) = native.numeric_property(key) {
                keys.push(key.to_string());
                values.push(Value::Number(n as f64));
            }
        }
        for key in ["calendarId","monthCode","timeZoneId","offset","era"] {
            if let Some(value) = native.text_property(key) {
                keys.push(key.to_string());
                values.push(Value::String(value.into()));
            }
        }
        // JX currently has no exact JS BigInt temporal slot. Keep the native
        // i128 epoch value losslessly for repeated operations, not as f64.
        if matches!(&native,NativeTemporal::Instant(_) | NativeTemporal::ZonedDateTime(_)) {
            let ns = match &native {
                NativeTemporal::Instant(i)=>i.as_i128(),
                NativeTemporal::ZonedDateTime(z)=>z.to_instant().as_i128(),
                _=>unreachable!(),
            };
            keys.push("epochNanoseconds".into());
            let shape=self.heap.create_shape(
                "BigInt".into(),vec!["«digits»".into()],vec![],0,
                crate::ir::types::ElemKind::PackedObject
            );
            let bigint=self.heap.allocate(shape,1);
            self.heap.get_mut(bigint).fields[0]=Value::String(ns.to_string().into());
            values.push(Value::Object(bigint));
        }
        if let Some(v)=native.boolean_property("inLeapYear") {
            keys.push("inLeapYear".into());
            values.push(Value::Bool(v));
        }
        if native.text_property("calendarId").as_deref().is_some_and(|s|s!="iso8601") {
            if let Some(encoded)=native.calendar_slot_text() {
                keys.push("__jxTemporalCalendarSlot".into());
                values.push(Value::String(encoded.into()));
            }
        }
        if let NativeTemporal::Instant(instant) = &native {
            keys.push("__jxTemporalEpochNanoseconds".into());
            values.push(Value::String(instant.as_i128().to_string().into()));
        }
        if let NativeTemporal::ZonedDateTime(z) = &native {
            keys.push("__jxTemporalEpochNanoseconds".into());
            values.push(Value::String(z.to_instant().as_i128().to_string().into()));
        }
        let shape = self.heap.create_shape(
            format!("Temporal.{name}"), keys, vec![], 0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let obj = self.heap.allocate(shape, values.len());
        self.heap.get_mut(obj).fields = values;
        let proto = self.builtin_proto_for(&format!("Temporal.{name}"));
        crate::vm::helpers::set_proto_link(self.heap.get_mut(obj),Some(proto));
        // Every Temporal instance owns immutable [[InitializedTemporal*]]
        // native slots. The register VM must preserve these for plain dates,
        // times, year/month and month/day too, not just epoch-bearing kinds.
        // NativeTemporal stores no guest refs; the moving GC rekeys this
        // sidecar for live owners (helpers::install_compacted).
        self.temporal_epoch_slots.insert(obj.0,native);
        Ok(Value::Object(obj))
    }

    fn temporal_ext_value(
        &mut self, name: &str, value: Value, allow_bag: bool,
    ) -> Result<crate::runtime::temporal::NativeTemporal,String> {
        self.temporal_ext_value_with_overflow(name,value,allow_bag,None)
    }

    fn temporal_ext_value_with_overflow(
        &mut self, name: &str, value: Value, allow_bag: bool,
        overflow:Option<temporal_rs::options::Overflow>,
    ) -> Result<crate::runtime::temporal::NativeTemporal,String> {
        use crate::runtime::temporal::{construct_native, NativeArg, NativeTemporal};
        if let Value::String(s) = &value {
            // A string can be converted as an argument, never used as the
            // receiver of a Temporal prototype method (RequireInternalSlot).
            if !allow_bag {
                return Err("TypeError: incompatible Temporal receiver".into());
            }
            return NativeTemporal::parse_external(name,s);
        }
        let object = match &value {
            Value::Object(o) => *o,
            _ => return Err("TypeError: Temporal input must be an object or string".into()),
        };
        let shape = crate::vm::helpers::shape_name_of(&self.heap,object);
        if shape.as_deref()==Some("BigInt") {
            return Err("TypeError: Temporal input must not be a BigInt primitive".into());
        }
        // A Temporal prototype object exposes getters but has no internal
        // Temporal slots. Never reinterpret it as a property bag full of
        // missing values: doing so turns invalid PlainTime arguments into
        // midnight and violates receiver branding.
        if allow_bag && shape.as_deref()==Some("Temporal.PlainTimePrototype") {
            return Err("TypeError: Temporal.PlainTime.prototype is not a time value".into());
        }
        // Native internal slots are the canonical brand, not the mutable
        // shape name. DefineOwnProperty/ordinary shape transitions on a
        // Temporal instance MUST NOT invalidate its [[InitializedTemporal*]]
        // slot. Authenticate against this object's actual native slot first;
        // never trust a spoofed field or prototype chain as the brand.
        if let Some(native)=self.temporal_epoch_slots.get(&object.0){
            if native.constructor_name()==name{return Ok(native.clone());}
        }
        if !allow_bag && shape.as_deref()!=Some(&format!("Temporal.{name}")) {
            return Err("TypeError: incompatible Temporal receiver".into());
        }
        // Converting an existing ZonedDateTime reads native slots, never
        // user-observable prototype getters, as required by ToTemporalDate.
        if allow_bag && shape.as_deref()==Some("Temporal.ZonedDateTime") &&
            matches!(name,"PlainDate"|"PlainDateTime")
        {
            let zoned=self.temporal_ext_value("ZonedDateTime",value.clone(),false)?;
            if let NativeTemporal::ZonedDateTime(z)=zoned {
                return Ok(if name=="PlainDate" {
                    NativeTemporal::PlainDate(z.to_plain_date())
                } else {
                    NativeTemporal::PlainDateTime(z.to_plain_date_time())
                });
            }
        }
        if matches!(name,"PlainDate"|"PlainDateTime"|"PlainYearMonth"|"PlainMonthDay")
            && shape.as_deref()==Some(&format!("Temporal.{name}"))
        {
            let encoded=self.vm_get_prop(value.clone(),Value::String("__jxTemporalCalendarSlot".into()))?;
            if let Value::String(serialized)=encoded {
                return NativeTemporal::parse_external(name,&serialized);
            }
        }
        // Non-ISO property bags use native calendar field interpretation.
        // ISO bags continue through the established optimized numeric bridge.
        if allow_bag && matches!(name,"PlainDate"|"PlainDateTime"|"PlainYearMonth"|"PlainMonthDay")
            && shape.as_deref()!=Some(&format!("Temporal.{name}"))
            && self.temporal_ext_has_named_field(&value,&["calendar"])
        {
            use temporal_rs::{Calendar,MonthCode};
            use temporal_rs::fields::CalendarFields;
            use temporal_rs::partial::{PartialDate,PartialDateTime,PartialYearMonth,PartialTime};
            let calendar_value=self.vm_get_prop(value.clone(),Value::String("calendar".into()))?;
            if !matches!(calendar_value,Value::Undefined) {
                let calendar_string=match calendar_value {
                    Value::String(s)=>s,
                    // ToTemporalCalendar explicitly uses internal slots for
                    // Temporal objects. Their observable calendar getter is
                    // not read; a spoofed ordinary object is rejected.
                    Value::Object(o)=>self.temporal_epoch_slots.get(&o.0)
                        .and_then(|n|n.text_property("calendarId"))
                        .ok_or("TypeError: invalid calendar object")?.into(),
                    _=>return Err("TypeError: invalid calendar".into()),
                };
                let calendar=match Calendar::try_from_utf8(calendar_string.as_bytes()) {
                    Ok(calendar)=>calendar,
                    Err(original_error)=>{
                        // Calendar strings may be valid ISO date/time or year/month
                        // strings with an optional calendar annotation.
                        let mut result=None;
                        for temporal_type in ["PlainDate","PlainDateTime","PlainYearMonth","PlainMonthDay"] {
                            if let Ok(parsed)=NativeTemporal::parse_external(temporal_type,&calendar_string) {
                                if let Some(id)=parsed.text_property("calendarId") {
                                    result=Some(Calendar::try_from_utf8(id.as_bytes())
                                        .map_err(|e|format!("RangeError: {e}"))?);
                                    break;
                                }
                            }
                        }
                        result.ok_or_else(||format!("RangeError: {original_error}"))?
                    },
                };
                if calendar.identifier()!="iso8601" {
                    let mut date=CalendarFields::new();
                    let mut time=PartialTime::new();
                    let keys:&[&str]=match name {
                        "PlainDate"=>&["day","era","eraYear","month","monthCode","year"],
                        "PlainDateTime"=>&["day","era","eraYear","hour","microsecond",
                            "millisecond","minute","month","monthCode","nanosecond","second","year"],
                        "PlainYearMonth"=>&["era","eraYear","month","monthCode","year"],
                        "PlainMonthDay"=>&["day","era","eraYear","month","monthCode","year"],
                        _=>unreachable!(),
                    };
                    for key in keys {
                        let raw=self.vm_get_prop(value.clone(),Value::String((*key).into()))?;
                        if matches!(raw,Value::Undefined) {continue;}
                        if *key=="monthCode" {
                            let Value::String(s)=raw else {
                                return Err("TypeError: invalid monthCode".into());
                            };
                            date.month_code=Some(MonthCode::try_from_utf8(s.as_bytes())
                                .map_err(|e|format!("RangeError: {e}"))?);
                            continue;
                        }
                        if *key=="era" {
                            let Value::String(s)=raw else {
                                return Err("TypeError: invalid era".into());
                            };
                            date.era=Some(s.parse().map_err(|_|"RangeError: invalid era".to_string())?);
                            continue;
                        }
                        let n=match raw {
                            Value::Int(n)=>n as f64,
                            Value::Float(n)=>n as f64,
                            Value::Number(n)=>n,
                            Value::Bool(b)=>if b {1.0}else{0.0},
                            Value::Null=>0.0,
                            Value::String(s)=>if s.trim().is_empty(){0.0}else{
                                s.trim().parse::<f64>().unwrap_or(f64::NAN)
                            },
                            _=>return Err("TypeError: invalid Temporal numeric field".into()),
                        };
                        if !n.is_finite() || n.abs()>9007199254740991.0 {
                            return Err("RangeError: invalid Temporal integer".into());
                        }
                        let n=n.trunc() as i128;
                        match *key {
                            "day"=>date.day=Some(u8::try_from(n).map_err(|_|"RangeError: day out of range".to_string())?),
                            "month"=>date.month=Some(u8::try_from(n).map_err(|_|"RangeError: month out of range".to_string())?),
                            "year"=>date.year=Some(i32::try_from(n).map_err(|_|"RangeError: year out of range".to_string())?),
                            "eraYear"=>date.era_year=Some(i32::try_from(n).map_err(|_|"RangeError: eraYear out of range".to_string())?),
                            "hour"=>time.hour=Some(u8::try_from(n).map_err(|_|"RangeError: hour out of range".to_string())?),
                            "minute"=>time.minute=Some(u8::try_from(n).map_err(|_|"RangeError: minute out of range".to_string())?),
                            "second"=>time.second=Some(u8::try_from(n).map_err(|_|"RangeError: second out of range".to_string())?),
                            "millisecond"=>time.millisecond=Some(u16::try_from(n).map_err(|_|"RangeError: millisecond out of range".to_string())?),
                            "microsecond"=>time.microsecond=Some(u16::try_from(n).map_err(|_|"RangeError: microsecond out of range".to_string())?),
                            "nanosecond"=>time.nanosecond=Some(u16::try_from(n).map_err(|_|"RangeError: nanosecond out of range".to_string())?),
                            _=>unreachable!(),
                        }
                    }
                    let bad=|e:temporal_rs::TemporalError|format!("RangeError: {e}");
                    return Ok(match name {
                        "PlainDate"=>NativeTemporal::PlainDate(temporal_rs::PlainDate::from_partial(
                            PartialDate{calendar_fields:date,calendar},overflow).map_err(bad)?),
                        "PlainDateTime"=>NativeTemporal::PlainDateTime(temporal_rs::PlainDateTime::from_partial(
                            PartialDateTime{fields:temporal_rs::fields::DateTimeFields{
                                calendar_fields:date,time},calendar},overflow).map_err(bad)?),
                        "PlainYearMonth"=>NativeTemporal::PlainYearMonth(temporal_rs::PlainYearMonth::from_partial(
                            PartialYearMonth{calendar_fields:date.into(),calendar},overflow).map_err(bad)?),
                        "PlainMonthDay"=>NativeTemporal::PlainMonthDay(temporal_rs::PlainMonthDay::from_partial(
                            PartialDate{calendar_fields:date,calendar},overflow).map_err(bad)?),
                        _=>unreachable!(),
                    });
                }
            }
        }
        if matches!(name,"PlainDate" | "PlainTime" | "PlainDateTime" | "PlainYearMonth") {
            if name=="PlainTime" && allow_bag && shape.as_deref()!=Some("Temporal.PlainTime")
                && !self.temporal_ext_has_named_field(&value,&["hour","minute","second","millisecond","microsecond","nanosecond"])
            {
                return Err("TypeError: PlainTime property bag requires a singular field".into());
            }
            let (native,_) = self.temporal_bridge_value(name,value,true)?;
            return Ok(native);
        }
        if name == "ZonedDateTime" {
            // Recover immutable Temporal slots without floating-point precision loss.
            if shape.as_deref()!=Some("Temporal.ZonedDateTime") {
                if !allow_bag {
                    return Err("TypeError: ZonedDateTime receiver required".into());
                }
                use temporal_rs::partial::PartialZonedDateTime;
                use temporal_rs::{Calendar,TimeZone,UtcOffset,MonthCode,ZonedDateTime};
                let mut partial=PartialZonedDateTime::new();
                let calendar=self.vm_get_prop(value.clone(),Value::String("calendar".into()))?;
                partial.calendar=match calendar {
                    Value::Undefined=>Calendar::ISO,
                    Value::String(s)=>{
                        let id=match temporal_rs::parsers::parse_allowed_calendar_formats(s.as_bytes()){
                            Some([])=>b"iso8601".as_slice(),Some(id)=>id,None=>s.as_bytes(),
                        };
                        Calendar::try_from_utf8(id).map_err(|e|format!("RangeError: {e}"))?
                    },
                    Value::Object(o)=>{
                        let id=self.temporal_epoch_slots.get(&o.0)
                            .and_then(|n|n.text_property("calendarId"))
                            .ok_or("TypeError: invalid calendar object")?;
                        Calendar::try_from_utf8(id.as_bytes())
                            .map_err(|e|format!("RangeError: {e}"))?
                    },
                    _=>return Err("TypeError: calendar must be a string or Temporal object".into()),
                };
                let zone=self.vm_get_prop(value.clone(),Value::String("timeZone".into()))?;
                let zone=match zone {
                    Value::String(s)=>s,
                    Value::Object(_)=>{
                        match self.vm_get_prop(zone,Value::String("timeZoneId".into()))? {
                            Value::String(s)=>s,
                            _=>return Err("TypeError: timeZone must be a string".into()),
                        }
                    },
                    _=>return Err("TypeError: timeZone must be a string".into()),
                };
                partial.timezone=Some(TimeZone::try_from_str(&zone)
                    .map_err(|e|format!("RangeError: {e}"))?);
                let to_integer=|raw:Value|->Result<i128,String>{
                    let n=match raw {
                        Value::Int(n)=>n as f64,
                        Value::Float(n)=>n as f64,
                        Value::Number(n)=>n,
                        Value::Bool(b)=>if b {1.0}else{0.0},
                        Value::Null=>0.0,
                        Value::String(s)=>if s.trim().is_empty(){0.0}else{
                            s.trim().parse::<f64>().unwrap_or(f64::NAN)
                        },
                        _=>return Err("TypeError: Temporal field cannot convert to number".into()),
                    };
                    if !n.is_finite() || n.abs()>9007199254740991.0 {
                        return Err("RangeError: Temporal field must be finite".into());
                    }
                    Ok(n.trunc() as i128)
                };
                // Match CalendarFields: ISO, Chinese and Dangi have no eras.
                // The ECMAScript PrepareCalendarFields operation must not
                // even GET era/eraYear on those calendars.
                let supports_era=matches!(partial.calendar.kind(),
                    icu_calendar::AnyCalendarKind::Buddhist
                    |icu_calendar::AnyCalendarKind::Coptic
                    |icu_calendar::AnyCalendarKind::Ethiopian
                    |icu_calendar::AnyCalendarKind::EthiopianAmeteAlem
                    |icu_calendar::AnyCalendarKind::Gregorian
                    |icu_calendar::AnyCalendarKind::Hebrew
                    |icu_calendar::AnyCalendarKind::Indian
                    |icu_calendar::AnyCalendarKind::HijriSimulatedMecca
                    |icu_calendar::AnyCalendarKind::HijriTabularTypeIIFriday
                    |icu_calendar::AnyCalendarKind::HijriTabularTypeIIThursday
                    |icu_calendar::AnyCalendarKind::HijriUmmAlQura
                    |icu_calendar::AnyCalendarKind::Japanese
                    |icu_calendar::AnyCalendarKind::Persian
                    |icu_calendar::AnyCalendarKind::Roc);
                for key in ["day","era","eraYear","hour","microsecond","millisecond","minute","month",
                    "monthCode","nanosecond","offset","second","year"] {
                    if !supports_era && matches!(key,"era"|"eraYear"){continue;}
                    let raw=self.vm_get_prop(value.clone(),Value::String(key.into()))?;
                    if matches!(raw,Value::Undefined) {continue;}
                    if key=="era" {
                        let Value::String(s)=raw else {
                            return Err("TypeError: era must be a string".into());
                        };
                        partial.fields.calendar_fields.era=Some(s.parse()
                            .map_err(|_|"RangeError: invalid era".to_string())?);
                        continue;
                    }
                    if key=="monthCode" {
                        let Value::String(s)=raw else {
                            return Err("TypeError: monthCode must be a string".into());
                        };
                        partial.fields.calendar_fields.month_code=Some(MonthCode::try_from_utf8(s.as_bytes())
                            .map_err(|e|format!("RangeError: {e}"))?);
                        continue;
                    }
                    if key=="offset" {
                        let Value::String(s)=raw else {
                            return Err("TypeError: offset must be a string".into());
                        };
                        partial.fields.offset=Some(UtcOffset::from_utf8(s.as_bytes())
                            .map_err(|e|format!("RangeError: {e}"))?);
                        continue;
                    }
                    let n=to_integer(raw)?;
                    match key {
                        "day"=>partial.fields.calendar_fields.day=Some(
                            u8::try_from(n).map_err(|_|"RangeError: day exceeds u8".to_string())?),
                        "year"=>partial.fields.calendar_fields.year=Some(
                            i32::try_from(n).map_err(|_|"RangeError: year exceeds i32".to_string())?),
                        "eraYear"=>partial.fields.calendar_fields.era_year=Some(
                            i32::try_from(n).map_err(|_|"RangeError: eraYear exceeds i32".to_string())?),
                        "month"=>partial.fields.calendar_fields.month=Some(
                            u8::try_from(n).map_err(|_|"RangeError: month exceeds u8".to_string())?),
                        "hour"=>partial.fields.time.hour=Some(
                            u8::try_from(n).map_err(|_|"RangeError: hour exceeds u8".to_string())?),
                        "minute"=>partial.fields.time.minute=Some(
                            u8::try_from(n).map_err(|_|"RangeError: minute exceeds u8".to_string())?),
                        "second"=>partial.fields.time.second=Some(
                            u8::try_from(n).map_err(|_|"RangeError: second exceeds u8".to_string())?),
                        "millisecond"=>partial.fields.time.millisecond=Some(
                            u16::try_from(n).map_err(|_|"RangeError: millisecond exceeds u16".to_string())?),
                        "microsecond"=>partial.fields.time.microsecond=Some(
                            u16::try_from(n).map_err(|_|"RangeError: microsecond exceeds u16".to_string())?),
                        "nanosecond"=>partial.fields.time.nanosecond=Some(
                            u16::try_from(n).map_err(|_|"RangeError: nanosecond exceeds u16".to_string())?),
                        _=>unreachable!(),
                    }
                }
                if (partial.fields.calendar_fields.year.is_none() &&
                    (!supports_era || partial.fields.calendar_fields.era.is_none() ||
                     partial.fields.calendar_fields.era_year.is_none())) ||
                    (partial.fields.calendar_fields.month.is_none() &&
                        partial.fields.calendar_fields.month_code.is_none()) ||
                    partial.fields.calendar_fields.day.is_none()
                {
                    return Err("TypeError: ZonedDateTime property bag requires date fields".into());
                }
                let z=ZonedDateTime::from_partial(partial,overflow,None,None)
                    .map_err(|e|format!("RangeError: {e}"))?;
                return Ok(NativeTemporal::ZonedDateTime(z));
            }
            let ns=self.vm_get_prop(value.clone(),Value::String("__jxTemporalEpochNanoseconds".into()))?;
            let zone=self.vm_get_prop(value.clone(),Value::String("timeZoneId".into()))?;
            let cal=self.vm_get_prop(value.clone(),Value::String("calendarId".into()))?;
            let n=match ns {Value::String(s)=>s.parse::<i128>().map_err(|_|"RangeError: invalid nanoseconds".to_string())?,_=>return Err("TypeError: missing ZonedDateTime epoch slot".into())};
            let zone=match zone {Value::String(s)=>s,_=>return Err("TypeError: missing timezone slot".into())};
            let cal=match cal {Value::String(s)=>s,_=>return Err("TypeError: missing calendar slot".into())};
            return construct_native(name,&[NativeArg::Integer(n),NativeArg::Text(zone.to_string()),NativeArg::Text(cal.to_string())]);
        }
        if name == "Instant" {
            let n = self.vm_get_prop(value.clone(),Value::String(
                "__jxTemporalEpochNanoseconds".into()
            ))?;
            let value = match n {
                Value::String(s) => s.parse::<i128>().map_err(|_|"RangeError: invalid Instant slot".to_string())?,
                _ => return Err("TypeError: Instant requires an exact nanosecond slot".into()),
            };
            return construct_native(name,&[NativeArg::Integer(value)]);
        }
        if name == "PlainMonthDay" {
            let month = self.vm_get_prop(value.clone(),Value::String("month".into()))?;
            let month = if matches!(month,Value::Undefined) {
                match self.vm_get_prop(value.clone(),Value::String("monthCode".into()))? {
                    Value::String(code) if code.len()==3 && code.starts_with('M') => {
                        code[1..].parse::<i128>().map_err(|_|"RangeError: invalid monthCode".to_string())?
                    },
                    _ => return Err("TypeError: month or monthCode required".into()),
                }
            } else { self.temporal_batch_number(value.clone(),"month")? };
            let day_value = self.vm_get_prop(value.clone(),Value::String("day".into()))?;
            if matches!(day_value,Value::Undefined) {
                return Err("TypeError: PlainMonthDay requires day".into());
            }
            let day = self.temporal_batch_number(value.clone(),"day")?;
            return construct_native(name,&[NativeArg::Integer(month),NativeArg::Integer(day)]);
        }
        if name == "Duration" {
            if allow_bag && shape.as_deref()!=Some("Temporal.Duration") &&
                !self.temporal_ext_has_named_field(&value,&[
                    "years","months","weeks","days","hours","minutes","seconds",
                    "milliseconds","microseconds","nanoseconds"
                ])
            {
                return Err("TypeError: Duration requires a singular property".into());
            }
            let mut args = Vec::new();
            for field in ["years","months","weeks","days","hours","minutes","seconds","milliseconds","microseconds","nanoseconds"] {
                args.push(NativeArg::Integer(self.temporal_batch_number(value.clone(),field)?));
            }
            return construct_native(name,&args);
        }
        Err("TypeError: unsupported Temporal conversion".into())
    }


    /// A BigInt primitive has an Object tag in JX; it is never an options bag.
    fn temporal_ext_invalid_option(&self, v: &Value) -> bool {
        match v {
            Value::Undefined => false,
            Value::Object(o) => crate::vm::helpers::shape_name_of(&self.heap, *o)
                .as_deref() == Some("BigInt"),
            _ => true,
        }
    }

    /// Read the object shape/prototype chain without triggering getters twice.
    /// Proxy objects defer their field checks to the normal property lookup.
    fn temporal_ext_has_named_field(&self, v: &Value, names: &[&str]) -> bool {
        let Value::Object(o) = v else { return false };
        let mut current=Some(*o);
        for _ in 0..64 {
            let Some(r)=current else {break};
            let o=self.heap.get(r);
            if let Some(shape)=self.heap.get_shape(o.shape_id) {
                if shape.name == "Proxy" {return true}
                if shape.field_names.iter().any(|f| names.iter().any(|n| {
                    f==*n || f==&format!("«get»{n}")
                })) {return true}
            }
            current=crate::vm::helpers::proto_of(o);
        }
        false
    }

    fn temporal_ext_settings(
        &mut self, option: Option<&Value>,
    ) -> Result<temporal_rs::options::DifferenceSettings,String> {
        use temporal_rs::options::{DifferenceSettings,RoundingIncrement,RoundingMode};
        use crate::runtime::temporal::external_unit;
        let mut settings = DifferenceSettings::default();
        let Some(value) = option else {return Ok(settings)};
        if matches!(value,Value::Undefined) {return Ok(settings)}
        if !matches!(value,Value::Object(_)) || matches!(value,Value::Object(o) if shape_name_ref(self,*o)==Some("BigInt")) {
            return Err("TypeError: Temporal options must be an object".into());
        }
        for (key,is_largest) in [("largestUnit",true),("smallestUnit",false)] {
            let v=self.vm_get_prop(value.clone(),Value::String(key.into()))?;
            if !matches!(v,Value::Undefined) {
                let unit=external_unit(&self.temporal_option_string(v,key)?)?;
                if is_largest {settings.largest_unit=Some(unit)}
                else {settings.smallest_unit=Some(unit)}
            }
        }
        let v=self.vm_get_prop(value.clone(),Value::String("roundingIncrement".into()))?;
        if !matches!(v,Value::Undefined) {
            let n=self.temporal_batch_number(value.clone(),"roundingIncrement")?;
            if n<1 || n>u32::MAX as i128 {return Err("RangeError: invalid rounding increment".into())}
            settings.increment=Some(RoundingIncrement::try_new(n as u32).map_err(|e|format!("RangeError: {e}"))?);
        }
        let v=self.vm_get_prop(value.clone(),Value::String("roundingMode".into()))?;
        if !matches!(v,Value::Undefined) {
            settings.rounding_mode=Some(self.temporal_option_string(v,"roundingMode")?
                .parse::<RoundingMode>().map_err(|e|format!("RangeError: {e}"))?);
        }
        Ok(settings)
    }

    fn temporal_ext_method(
        &mut self,name:&str,op:&str,receiver:Value,args:&[Value],
    ) -> Result<Value,String> {
        use crate::runtime::temporal::{NativeTemporal,construct_native,NativeArg,external_unit};
        use temporal_rs::options::{RoundingOptions,RoundingIncrement,RoundingMode};
        let first = || args.first().cloned().ok_or("TypeError: missing Temporal argument".to_string());
        // Validate ECMAScript options BEFORE calling the native library.
        // Native temporal_rs intentionally expects already-validated arguments.
        if matches!(op,"until" | "since") && args.get(1).is_some_and(|v| (!matches!(v,Value::Undefined | Value::Object(_)) || matches!(v,Value::Object(o) if shape_name_ref(self,*o)==Some("BigInt")))) {
            return Err("TypeError: Temporal difference options must be an object".into());
        }
        if name=="ZonedDateTime" && matches!(op,"add" | "subtract") &&
            args.get(1).is_some_and(|v|self.temporal_ext_invalid_option(v)) {
            return Err("TypeError: ZonedDateTime arithmetic options must be an object".into());
        }
        if name=="PlainYearMonth" && matches!(op,"add" | "subtract") {
            if args.get(1).is_some_and(|v| (!matches!(v,Value::Undefined | Value::Object(_)) || matches!(v,Value::Object(o) if shape_name_ref(self,*o)==Some("BigInt")))) {
                return Err("TypeError: arithmetic options must be an object".into());
            }
            if let Some(Value::Object(_)) = args.first() {
                let bag=args[0].clone();
                let mut valid=false;
                for field in ["years","months","weeks","days","hours","minutes","seconds","milliseconds","microseconds","nanoseconds"] {
                    let v=self.vm_get_prop(bag.clone(),Value::String(field.into()))?;
                    if !matches!(v,Value::Undefined) {valid=true;}
                }
                if !valid {return Err("TypeError: Duration property bag has no recognized properties".into());}
            }
        }
        if op=="from" {
            // ECMAScript ToTemporal*: parse string inputs before accessing
            // any options properties. Malformed ISO strings must not trigger
            // user-visible overflow getters.
            let source=first()?;
            let parsed=if matches!(source,Value::String(_)) {
                Some(self.temporal_ext_value(name,source.clone(),true)?)
            } else {None};
            let mut overflow=None;
            let option=args.get(1);
            if let Some(v)=option {
                if self.temporal_ext_invalid_option(v) &&
                    !matches!(v,Value::Closure{..}|Value::BuiltinMethod{..})
                {
                    return Err("TypeError: Temporal.from options must be an object".into());
                }
                if matches!(v,Value::Object(_)) {
                    let overflow_value=self.vm_get_prop(v.clone(),Value::String("overflow".into()))?;
                    if !matches!(overflow_value,Value::Undefined) {
                        match overflow_value {
                            Value::String(ref s) if matches!(s.as_str(),"constrain"|"reject")=>{
                                overflow=Some(s.parse::<temporal_rs::options::Overflow>()
                                    .map_err(|e|format!("RangeError: {e}"))?);
                            },
                            Value::String(_)=>return Err("RangeError: invalid overflow option".into()),
                            _=>return Err("TypeError: invalid overflow option".into()),
                        }
                    }
                }
            }
            let native=match parsed {
                Some(native)=>native,
                None=>self.temporal_ext_value_with_overflow(name,source,true,overflow)?,
            };
            return self.temporal_wrap_native(native);
        }
        if op=="compare" || op=="equals" {
            let left = if op=="compare" {first()?} else {receiver};
            let right = if op=="compare" {args.get(1).cloned().ok_or("TypeError: missing right argument")?} else {first()?};
            // A prototype method requires an internal-slot-bearing receiver;
            // static compare instead applies ToTemporal* to both arguments.
            let a=self.temporal_ext_value(name,left,op=="compare")?;
            let b=self.temporal_ext_value(name,right,true)?;
            let ordering=match (&a,&b) {
                (NativeTemporal::PlainDate(x),NativeTemporal::PlainDate(y))=>x.compare_iso(y),
                (NativeTemporal::PlainDateTime(x),NativeTemporal::PlainDateTime(y))=>x.compare_iso(y),
                (NativeTemporal::PlainTime(x),NativeTemporal::PlainTime(y))=>
                    (x.hour(),x.minute(),x.second(),x.millisecond(),x.microsecond(),x.nanosecond()).cmp(&
                     (y.hour(),y.minute(),y.second(),y.millisecond(),y.microsecond(),y.nanosecond())),
                (NativeTemporal::PlainYearMonth(x),NativeTemporal::PlainYearMonth(y))=>
                    x.compare_iso(y),
                (NativeTemporal::PlainMonthDay(x),NativeTemporal::PlainMonthDay(y))=>
                    (x.reference_year(),x.month_code().as_str(),x.day())
                        .cmp(&(y.reference_year(),y.month_code().as_str(),y.day())),
                (NativeTemporal::Duration(x),NativeTemporal::Duration(y))=>{
                    use temporal_rs::options::RelativeTo;
                    let mut relative=None;
                    if let Some(opt)=args.get(2) {
                        if self.temporal_ext_invalid_option(opt) {
                            return Err("TypeError: invalid Duration.compare options".into());
                        }
                        if matches!(opt,Value::Object(_)) {
                            let value=self.vm_get_prop(opt.clone(),Value::String("relativeTo".into()))?;
                            if !matches!(value,Value::Undefined) {
                                let target=match &value {
                                    Value::String(s)=>if s.contains('[') {"ZonedDateTime"}else{"PlainDate"},
                                    Value::Object(o)=>if shape_name_ref(self,*o)==Some("Temporal.ZonedDateTime") {"ZonedDateTime"}else{"PlainDate"},
                                    _=>return Err("TypeError: invalid relativeTo".into()),
                                };
                                relative=Some(match self.temporal_ext_value(target,value,true)? {
                                    NativeTemporal::PlainDate(d)=>RelativeTo::PlainDate(d),
                                    NativeTemporal::ZonedDateTime(d)=>RelativeTo::ZonedDateTime(d),
                                    _=>return Err("TypeError: invalid relativeTo date".into()),
                                });
                            }
                        }
                    }
                    x.compare(y,relative).map_err(|e|format!("RangeError: {e}"))?
                },
                (NativeTemporal::Instant(x),NativeTemporal::Instant(y))=>x.as_i128().cmp(&y.as_i128()),
                (NativeTemporal::ZonedDateTime(x),NativeTemporal::ZonedDateTime(y))=>x.compare_instant(y),
                _=>return Err("TypeError: incompatible Temporal comparison".into()),
            };
            if op=="equals" {
                // Temporal equals is about internal calendar identity in
                // addition to the ISO date fields; static compare differs.
                if let (NativeTemporal::PlainYearMonth(x),NativeTemporal::PlainYearMonth(y))=(&a,&b) {
                    return Ok(Value::Bool(x.calendar_id()==y.calendar_id()
                        && x.compare_iso(y)==std::cmp::Ordering::Equal));
                }
                if let (NativeTemporal::PlainMonthDay(x),NativeTemporal::PlainMonthDay(y))=(&a,&b) {
                    return Ok(Value::Bool(x.calendar_id()==y.calendar_id()
                        && x.reference_year()==y.reference_year()
                        && x.month_code()==y.month_code() && x.day()==y.day()));
                }
                if let (NativeTemporal::ZonedDateTime(x),NativeTemporal::ZonedDateTime(y))=(&a,&b) {
                    return Ok(Value::Bool(x.equals(y).map_err(|e|format!("RangeError: {e}"))?));
                }
                return Ok(Value::Bool(ordering==std::cmp::Ordering::Equal))
            }
            return Ok(Value::Number(match ordering {std::cmp::Ordering::Less=>-1.0,std::cmp::Ordering::Equal=>0.0,std::cmp::Ordering::Greater=>1.0}));
        }
        if name=="Duration" && (op=="round" || op=="total") {
            use temporal_rs::options::{RelativeTo, Unit};
            let NativeTemporal::Duration(d)=self.temporal_ext_value("Duration",receiver.clone(),false)? else {
                return Err("TypeError: Duration receiver required".into());
            };
            let options=first()?;
            if matches!(&options,Value::Object(o) if shape_name_ref(self,*o)==Some("BigInt")) {
                return Err("TypeError: Duration options cannot be BigInt".into());
            }
            let mut rounding=RoundingOptions::default();
            let mut total_unit:Option<Unit>=None;
            let mut relative_value=Value::Undefined;
            match &options {
                Value::String(s)=>{
                    let unit=external_unit(s)?;
                    if op=="round" { rounding.smallest_unit=Some(unit); }
                    else {total_unit=Some(unit);}
                },
                Value::Object(_)=>{
                    if op=="round" {
                        let largest=self.vm_get_prop(options.clone(),Value::String("largestUnit".into()))?;
                        if !matches!(largest,Value::Undefined) {
                            rounding.largest_unit=Some(match largest {
                                Value::String(s)=>external_unit(&s)?,
                                _=>return Err("TypeError: invalid largestUnit".into()),
                            });
                        }
                        let increment=self.vm_get_prop(options.clone(),Value::String("roundingIncrement".into()))?;
                        if !matches!(increment,Value::Undefined) {
                            let n=self.temporal_batch_number(options.clone(),"roundingIncrement")?;
                            if n < 1 || n > u32::MAX as i128 {return Err("RangeError: invalid roundingIncrement".into());}
                            rounding.increment=Some(RoundingIncrement::try_new(n as u32).map_err(|e|format!("RangeError: {e}"))?);
                        }
                        let mode=self.vm_get_prop(options.clone(),Value::String("roundingMode".into()))?;
                        if !matches!(mode,Value::Undefined) {
                            rounding.rounding_mode=Some(match mode {
                                Value::String(s)=>s.parse::<RoundingMode>().map_err(|e|format!("RangeError: {e}"))?,
                                _=>return Err("TypeError: invalid roundingMode".into()),
                            });
                        }
                        let smallest=self.vm_get_prop(options.clone(),Value::String("smallestUnit".into()))?;
                        if !matches!(smallest,Value::Undefined) {
                            rounding.smallest_unit=Some(match smallest {
                                Value::String(s)=>external_unit(&s)?,
                                _=>return Err("TypeError: invalid smallestUnit".into()),
                            });
                        }
                    }
                    relative_value=self.vm_get_prop(options.clone(),Value::String("relativeTo".into()))?;
                    if op=="total" {
                        let v=self.vm_get_prop(options.clone(),Value::String("unit".into()))?;
                        total_unit=Some(match v {
                            Value::String(s)=>external_unit(&s)?,
                            Value::Undefined=>return Err("RangeError: Duration total requires unit".into()),
                            _=>return Err("TypeError: invalid total unit".into()),
                        });
                    }
                },
                _=>return Err("TypeError: Duration options must be an object or unit string".into()),
            }
            let relative_to=if matches!(relative_value,Value::Undefined) {
                None
            }else{
                let name=match &relative_value {
                    Value::String(s)=>if s.contains('[') {"ZonedDateTime"} else {"PlainDate"},
                    Value::Object(o)=>if shape_name_ref(self,*o)==Some("Temporal.ZonedDateTime") {"ZonedDateTime"}else{"PlainDate"},
                    _=>return Err("TypeError: invalid relativeTo".into()),
                };
                // Calendar in a relativeTo property bag is an identifier,
                // not an arbitrary JS primitive or object. Validate before
                // passing the bag to the native Temporal date bridge.
                if let Value::Object(o)=&relative_value {
                    let shape_name=shape_name_ref(self,*o);
                    if !matches!(shape_name,Some("Temporal.PlainDate" | "Temporal.ZonedDateTime")) {
                        let calendar=self.vm_get_prop(relative_value.clone(),Value::String("calendar".into()))?;
                        if !matches!(calendar,Value::Undefined | Value::String(_)) {
                            return Err("TypeError: relativeTo calendar must be a string".into());
                        }
                    }
                }
                let native=self.temporal_ext_value(name,relative_value,true)?;
                Some(match native {
                    NativeTemporal::PlainDate(d)=>RelativeTo::PlainDate(d),
                    NativeTemporal::ZonedDateTime(d)=>RelativeTo::ZonedDateTime(d),
                    _=>return Err("TypeError: relativeTo must be a date".into()),
                })
            };
            if op=="round" {
                return self.temporal_wrap_native(NativeTemporal::Duration(d.round(rounding,relative_to)
                    .map_err(|e|format!("RangeError: {e}"))?));
            }
            return Ok(Value::Number(d.total(total_unit.ok_or("RangeError: total unit required")?,relative_to)
                    .map_err(|e|format!("RangeError: {e}"))?.as_inner()));
        }
        let native=self.temporal_ext_value(name,receiver.clone(),false)?;
        if op=="withCalendar" && matches!(name,"PlainDate"|"PlainDateTime") {
            // ToTemporalCalendar accepts both calendar strings (including
            // ISO date/calendar annotations) and Temporal objects with real
            // calendar slots. Never read a spoofed `calendarId` property.
            let arg=first()?;
            let text=match arg {
                Value::String(s)=>s,
                Value::Object(o)=>self.temporal_epoch_slots.get(&o.0)
                    .and_then(|n|n.text_property("calendarId"))
                    .ok_or("TypeError: invalid Temporal calendar object")?.into(),
                _=>return Err("TypeError: calendar must be a string or Temporal object".into()),
            };
            let id=match temporal_rs::parsers::parse_allowed_calendar_formats(text.as_bytes()) {
                Some([])=>b"iso8601".as_slice(),
                Some(id)=>id,
                None=>text.as_bytes(),
            };
            if id.eq_ignore_ascii_case(b"islamic") {
                return Err("RangeError: unsupported Temporal calendar".into());
            }
            let cal=temporal_rs::Calendar::try_from_utf8(id)
                .map_err(|e|format!("RangeError: {e}"))?;
            return self.temporal_wrap_native(match native {
                NativeTemporal::PlainDate(d)=>NativeTemporal::PlainDate(d.with_calendar(cal)),
                NativeTemporal::PlainDateTime(d)=>NativeTemporal::PlainDateTime(d.with_calendar(cal)),
                _=>return Err("TypeError: incompatible withCalendar receiver".into()),
            });
        }
        if op=="toZonedDateTime" {
            use temporal_rs::options::Disambiguation;
            let arg=first()?;
            let (zone,time)=if name=="PlainDate" {
                match &arg {
                    Value::String(s)=>(s.clone(),None),
                    Value::Object(_)=>{
                        let tz=self.vm_get_prop(arg.clone(),Value::String("timeZone".into()))?;
                        let Value::String(tz)=tz else {return Err("TypeError: timeZone must be a string".into())};
                        let t=self.vm_get_prop(arg.clone(),Value::String("plainTime".into()))?;
                        (tz,if matches!(t,Value::Undefined) {None}else{Some(t)})
                    },
                    _=>return Err("TypeError: toZonedDateTime requires time zone".into()),
                }
            }else{
                let Value::String(tz)=arg else {return Err("TypeError: timeZone must be a string".into())};
                (tz,None)
            };
            let timezone=temporal_rs::TimeZone::try_from_str(&zone).map_err(|e|format!("RangeError: {e}"))?;
            let zoned=match native {
                NativeTemporal::PlainDate(d)=>{
                    let plain_time=match time {
                        None=>None,
                        Some(value)=>match self.temporal_ext_value("PlainTime",value,true)? {
                            NativeTemporal::PlainTime(t)=>Some(t),
                            _=>return Err("TypeError: invalid PlainTime".into()),
                        },
                    };
                    d.to_zoned_date_time(timezone,plain_time)
                      .map_err(|e|format!("RangeError: {e}"))?
                },
                NativeTemporal::PlainDateTime(d)=>{
                    let mut disambiguation=Disambiguation::Compatible;
                    if let Some(options)=args.get(1) {
                        if self.temporal_ext_invalid_option(options) {
                            return Err("TypeError: toZonedDateTime options must be an object".into());
                        }
                        if matches!(options,Value::Object(_)) {
                            let opt=self.vm_get_prop(options.clone(),Value::String("disambiguation".into()))?;
                            if !matches!(opt,Value::Undefined) {
                                disambiguation=match opt {
                                    Value::String(s)=>s.parse::<Disambiguation>().map_err(|e|format!("RangeError: {e}"))?,
                                    _=>return Err("TypeError: disambiguation must be a string".into()),
                                };
                            }
                        }
                    }
                    d.to_zoned_date_time(timezone,disambiguation)
                      .map_err(|e|format!("RangeError: {e}"))?
                },
                _=>return Err("TypeError: invalid toZonedDateTime receiver".into()),
            };
            return self.temporal_wrap_native(NativeTemporal::ZonedDateTime(zoned));
        }
        if let NativeTemporal::ZonedDateTime(z)=&native {
            match op {
                "getTimeZoneTransition" => {
                    use temporal_rs::provider::TransitionDirection;
                    let options=first()?;
                    let value=match options {
                        Value::String(s)=>Value::String(s),
                        Value::Utf16String(u)=>Value::Utf16String(u),
                        value if self.reflect_object(&value)=>{
                            // The native path obtains exactly one own/inherited
                            // direction property. Effectful getters/proxies must
                            // later resume through a genuine VM continuation.
                            self.vm_get_prop(value,Value::String("direction".into()))?
                        },
                        _=>return Err("TypeError: getTimeZoneTransition expects string or options object".into()),
                    };
                    let direction=match value {
                        Value::String(s)=>s.parse::<TransitionDirection>()
                            .map_err(|_|"RangeError: invalid time zone transition direction".to_string())?,
                        Value::Utf16String(u)=>String::from_utf16(&u)
                            .map_err(|_|"RangeError: invalid transition direction")?
                            .parse::<TransitionDirection>()
                            .map_err(|_|"RangeError: invalid time zone transition direction".to_string())?,
                        Value::Symbol(_)=>return Err("TypeError: cannot convert Symbol direction to string".into()),
                        Value::Object(_)|Value::BuiltinMethod{..}|Value::Closure{..}=>
                            return Err("TypeError: transition direction ToPrimitive requires VM continuation".into()),
                        _=>return Err("RangeError: invalid time zone transition direction".into()),
                    };
                    let result=z.get_time_zone_transition(direction)
                        .map_err(|e|format!("RangeError: {e}"))?;
                    return match result {
                        Some(zoned)=>self.temporal_wrap_native(NativeTemporal::ZonedDateTime(zoned)),
                        None=>Ok(Value::Null),
                    };
                },
                "toInstant" => return self.temporal_wrap_native(NativeTemporal::Instant(z.to_instant())),
                "toPlainDate" => return self.temporal_wrap_native(NativeTemporal::PlainDate(z.to_plain_date())),
                "toPlainTime" => return self.temporal_wrap_native(NativeTemporal::PlainTime(z.to_plain_time())),
                "toPlainDateTime" => return self.temporal_wrap_native(NativeTemporal::PlainDateTime(z.to_plain_date_time())),
                "startOfDay" => return self.temporal_wrap_native(NativeTemporal::ZonedDateTime(
                    z.start_of_day().map_err(|e|format!("RangeError: {e}"))?)),
                "withTimeZone" => {
                    let arg=first()?;
                    let Value::String(zone)=arg else {return Err("TypeError: time zone must be a string".into())};
                    let tz=temporal_rs::TimeZone::try_from_str(&zone).map_err(|e|format!("RangeError: {e}"))?;
                    return self.temporal_wrap_native(NativeTemporal::ZonedDateTime(
                        z.with_timezone(tz).map_err(|e|format!("RangeError: {e}"))?));
                },
                "withCalendar" => {
                    let arg=first()?;
                    // Calendar values include ISO date/time strings, calendar
                    // annotations, and real Temporal instances. Temporal
                    // instances use internal calendar slots; their ordinary
                    // mutable `calendar` properties are never observed.
                    let text=match arg {
                        Value::String(s)=>s,
                        Value::Object(o)=>self.temporal_epoch_slots.get(&o.0)
                            .and_then(|n|n.text_property("calendarId"))
                            .ok_or("TypeError: invalid Temporal calendar object")?.into(),
                        _=>return Err("TypeError: calendar must be string or Temporal object".into()),
                    };
                    let id=match temporal_rs::parsers::parse_allowed_calendar_formats(text.as_bytes()){
                        Some([])=>b"iso8601".as_slice(),
                        Some(id)=>id,
                        None=>text.as_bytes(),
                    };
                    if id.eq_ignore_ascii_case(b"islamic") {
                        return Err("RangeError: unsupported Temporal calendar".into());
                    }
                    let c=temporal_rs::Calendar::try_from_utf8(id)
                        .map_err(|e|format!("RangeError: {e}"))?;
                    return self.temporal_wrap_native(NativeTemporal::ZonedDateTime(z.with_calendar(c)));
                },
                "withPlainTime" => {
                    let t=match args.first() {
                        None|Some(Value::Undefined)=>None,
                        Some(v)=>match self.temporal_ext_value("PlainTime",v.clone(),true)? {
                            NativeTemporal::PlainTime(t)=>Some(t), _=>None
                        },
                    };
                    return self.temporal_wrap_native(NativeTemporal::ZonedDateTime(
                        z.with_plain_time(t).map_err(|e|format!("RangeError: {e}"))?));
                },
                _=>{},
            }
        }
        if op=="until" || op=="since" {
            let other=self.temporal_ext_value(name,first()?,true)?;
            let settings=self.temporal_ext_settings(args.get(1))?;
            return self.temporal_wrap_native(native.difference_with_settings(&other,op=="since",settings)?);
        }
        // Non-ISO calendar values must format their internal ISO date
        // and calendar annotation, not their calendar-local year/month.
        if matches!(op,"toString"|"toJSON") &&
            matches!(name,"PlainDate"|"PlainYearMonth"|"PlainMonthDay"|"PlainDateTime")
            && (native.text_property("calendarId").as_deref().is_some_and(|c|c!="iso8601")
                || (op=="toString" && matches!(name,"PlainDate"|"PlainYearMonth"|"PlainMonthDay")
                    && args.first().is_some_and(|v|!matches!(v,Value::Undefined))))
        {
            use temporal_rs::options::{DisplayCalendar,ToStringRoundingOptions};
            let mut calendar=DisplayCalendar::Auto;
            if op=="toString" {
                if let Some(arg)=args.first() {
                    if self.temporal_ext_invalid_option(arg) {
                        return Err("TypeError: Temporal toString options must be an object".into());
                    }
                    if matches!(arg,Value::Object(_)) {
                        let display=self.vm_get_prop(arg.clone(),Value::String("calendarName".into()))?;
                        if !matches!(display,Value::Undefined) {
                            calendar=self.temporal_option_string(display,"calendarName")?
                                .parse::<DisplayCalendar>()
                                .map_err(|e|format!("RangeError: {e}"))?;
                        }
                    }
                }
            }
            let out=match &native {
                NativeTemporal::PlainDate(d)=>d.to_ixdtf_string(calendar),
                NativeTemporal::PlainYearMonth(d)=>d.to_ixdtf_string(calendar),
                NativeTemporal::PlainMonthDay(d)=>d.to_ixdtf_string(calendar),
                NativeTemporal::PlainDateTime(d)=>d.to_ixdtf_string(
                    ToStringRoundingOptions::default(),calendar)
                    .map_err(|e|format!("RangeError: {e}"))?,
                _=>unreachable!(),
            };
            return Ok(Value::String(out.into()));
        }
        if op=="toString" && matches!(name,"PlainTime" | "PlainDateTime" | "Duration") {
            use temporal_rs::options::{ToStringRoundingOptions,DisplayCalendar};
            use temporal_rs::parsers::Precision;
            let mut display_calendar=DisplayCalendar::Auto;
            let mut options=ToStringRoundingOptions::default();
            if let Some(arg)=args.first() {
                if self.temporal_ext_invalid_option(arg) {
                    return Err("TypeError: toString options must be an object".into());
                }
                if matches!(arg,Value::Object(_)) {
                    if name=="PlainDateTime" {
                        let v=self.vm_get_prop(arg.clone(),Value::String("calendarName".into()))?;
                        if !matches!(v,Value::Undefined) {
                            display_calendar=self.temporal_option_string(v,"calendarName")?
                                .parse::<DisplayCalendar>()
                                .map_err(|e|format!("RangeError: {e}"))?;
                        }
                    }
                    let frac=self.vm_get_prop(arg.clone(),Value::String("fractionalSecondDigits".into()))?;
                    options.precision=match frac {
                        Value::Undefined=>Precision::Auto,
                        Value::String(ref s) if s=="auto"=>Precision::Auto,
                        Value::Int(n) if (0..=9).contains(&n)=>Precision::Digit(n as u8),
                        Value::Number(n) if n.is_finite() && (0.0..10.0).contains(&n)=>Precision::Digit(n.floor() as u8),
                        Value::Float(n) if n.is_finite() && (0.0..10.0).contains(&(n as f64))=>Precision::Digit(n.floor() as u8),
                        Value::Symbol(_)=>return Err("TypeError: Symbol fractionalSecondDigits cannot convert to string".into()),
                        v if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some()=>return Err("RangeError: invalid fractionalSecondDigits".into()),
                        Value::Null|Value::Bool(_)=>return Err("RangeError: invalid fractionalSecondDigits".into()),
                        _=>return Err("RangeError: invalid fractionalSecondDigits".into()),
                    };
                    let mode=self.vm_get_prop(arg.clone(),Value::String("roundingMode".into()))?;
                    if !matches!(mode,Value::Undefined) {
                        options.rounding_mode=Some(self.temporal_option_string(mode,"roundingMode")?
                            .parse::<RoundingMode>().map_err(|e|format!("RangeError: {e}"))?);
                    }
                    let unit=self.vm_get_prop(arg.clone(),Value::String("smallestUnit".into()))?;
                    if !matches!(unit,Value::Undefined) {
                        options.smallest_unit=Some(external_unit(
                            &self.temporal_option_string(unit,"smallestUnit")?)?);
                    }
                }
            }
            return Ok(Value::String(match &native {
                NativeTemporal::PlainTime(t)=>t.to_ixdtf_string(options).map_err(|e|format!("RangeError: {e}"))?.into(),
                NativeTemporal::PlainDateTime(t)=>t.to_ixdtf_string(options,display_calendar).map_err(|e|format!("RangeError: {e}"))?.into(),
                NativeTemporal::Duration(d)=>d.as_temporal_string(options).map_err(|e|format!("RangeError: {e}"))?.into(),
                _=>return Err("TypeError: invalid temporal formatting receiver".into()),
            }));
        }
        if op=="toString" || op=="toJSON" {
            if let NativeTemporal::ZonedDateTime(z)=&native {
                let mut offset=temporal_rs::options::DisplayOffset::Auto;
                let mut time_zone=temporal_rs::options::DisplayTimeZone::Auto;
                let mut calendar=temporal_rs::options::DisplayCalendar::Auto;
                let mut options=temporal_rs::options::ToStringRoundingOptions::default();
                if op=="toString" {
                    if let Some(arg)=args.first() {
                        if self.temporal_ext_invalid_option(arg) {
                            return Err("TypeError: toString options must be an object".into());
                        }
                        if let Value::Object(_)=arg {
                            let c=self.vm_get_prop(arg.clone(),Value::String("calendarName".into()))?;
                            if !matches!(c,Value::Undefined) {
                                calendar=self.temporal_option_string(c,"calendarName")?.parse().map_err(|e|format!("RangeError: {e}"))?;
                            }
                            // ECMA-262 ToSecondsStringPrecision: observable
                            // fractionalSecondDigits read precedes offset,
                            // roundingMode, smallestUnit and timeZoneName.
                            // An explicit precision determines the rounding
                            // increment used by the temporal_rs formatter.
                            let frac=self.vm_get_prop(arg.clone(),Value::String("fractionalSecondDigits".into()))?;
                            options.precision=match frac {
                                Value::Undefined=>temporal_rs::parsers::Precision::Auto,
                                Value::String(ref s) if s=="auto"=>temporal_rs::parsers::Precision::Auto,
                                Value::Int(n) if (0..=9).contains(&n)=>temporal_rs::parsers::Precision::Digit(n as u8),
                                Value::Number(n) if n.is_finite() && (0.0..10.0).contains(&n)=>
                                    temporal_rs::parsers::Precision::Digit(n.floor() as u8),
                                Value::Float(n) if n.is_finite() && (0.0..10.0).contains(&(n as f64))=>
                                    temporal_rs::parsers::Precision::Digit(n.floor() as u8),
                                Value::Symbol(_)=>return Err("TypeError: fractionalSecondDigits Symbol cannot be converted to string".into()),
                                _=>return Err("RangeError: invalid fractionalSecondDigits".into()),
                            };
                            let off=self.vm_get_prop(arg.clone(),Value::String("offset".into()))?;
                            if !matches!(off,Value::Undefined) {
                                offset=self.temporal_option_string(off,"offset")?.parse().map_err(|e|format!("RangeError: {e}"))?;
                            }
                            let mode=self.vm_get_prop(arg.clone(),Value::String("roundingMode".into()))?;
                            if !matches!(mode,Value::Undefined) {
                                options.rounding_mode=Some(self.temporal_option_string(mode,"roundingMode")?.parse().map_err(|e|format!("RangeError: {e}"))?);
                            }
                            let unit=self.vm_get_prop(arg.clone(),Value::String("smallestUnit".into()))?;
                            if !matches!(unit,Value::Undefined) {
                                options.smallest_unit=Some(external_unit(&self.temporal_option_string(unit,"smallestUnit")?)?);
                            }
                            let tz=self.vm_get_prop(arg.clone(),Value::String("timeZoneName".into()))?;
                            if !matches!(tz,Value::Undefined) {
                                time_zone=self.temporal_option_string(tz,"timeZoneName")?.parse().map_err(|e|format!("RangeError: {e}"))?;
                            }
                        }
                    }
                }
                return Ok(Value::String(z.to_ixdtf_string(offset,time_zone,calendar,options)
                    .map_err(|e|format!("RangeError: {e}"))?.into()));
            }
            if let NativeTemporal::Instant(instant)=native {
                let mut options=temporal_rs::options::ToStringRoundingOptions::default();
                if op=="toString" {
                    if let Some(arg)=args.first() {
                        match arg {
                            Value::Undefined=>{},
                            Value::Object(_)=>{
                                let v=self.vm_get_prop(arg.clone(),Value::String("smallestUnit".into()))?;
                                if !matches!(v,Value::Undefined) {
                                    options.smallest_unit=Some(match v {Value::String(s)=>external_unit(&s)?,_=>return Err("TypeError: invalid smallestUnit".into())});
                                }
                                let v=self.vm_get_prop(arg.clone(),Value::String("roundingMode".into()))?;
                                if !matches!(v,Value::Undefined) {
                                    options.rounding_mode=Some(match v {Value::String(s)=>s.parse::<RoundingMode>().map_err(|e|format!("RangeError: {e}"))?,_=>return Err("TypeError: invalid roundingMode".into())});
                                }
                            },
                            _=>return Err("TypeError: toString options must be an object".into()),
                        }
                    }
                }
                return Ok(Value::String(instant.to_ixdtf_string(None,options).map_err(|e|format!("RangeError: {e}"))?.into()));
            }
        }
        if op=="abs" || op=="negated" {
            if let NativeTemporal::Duration(d)=native {
                return self.temporal_wrap_native(NativeTemporal::Duration(if op=="abs"{d.abs()}else{d.negated()}));
            }
            return Err("TypeError: Duration receiver required".into());
        }
        if op=="round" {
            let option=first()?;
            let mut rounding=RoundingOptions::default();
            let unit=match &option {
                Value::String(s)=>external_unit(s)?,
                Value::Object(_)=>match self.vm_get_prop(option.clone(),Value::String("smallestUnit".into()))? {
                    Value::String(s)=>external_unit(&s)?,
                    _=>return Err("TypeError: smallestUnit required".into()),
                },
                _=>return Err("TypeError: round options required".into()),
            };
            rounding.smallest_unit=Some(unit);
            if matches!(option,Value::Object(_)) {
                let increment=self.vm_get_prop(option.clone(),Value::String("roundingIncrement".into()))?;
                if !matches!(increment,Value::Undefined) {
                    let n=self.temporal_batch_number(option.clone(),"roundingIncrement")?;
                    if n<1 || n>u32::MAX as i128 {return Err("RangeError: invalid increment".into())}
                    rounding.increment=Some(RoundingIncrement::try_new(n as u32).map_err(|e|format!("RangeError: {e}"))?);
                }
                let mode=self.vm_get_prop(option.clone(),Value::String("roundingMode".into()))?;
                if !matches!(mode,Value::Undefined) {
                    rounding.rounding_mode=Some(match mode {Value::String(s)=>s.parse::<RoundingMode>().map_err(|e|format!("RangeError: {e}"))?,_=>return Err("TypeError: invalid roundingMode".into())});
                }
            }
            let result=match native {
                NativeTemporal::PlainTime(t)=>NativeTemporal::PlainTime(t.round(rounding).map_err(|e|format!("RangeError: {e}"))?),
                NativeTemporal::PlainDateTime(t)=>NativeTemporal::PlainDateTime(t.round(rounding).map_err(|e|format!("RangeError: {e}"))?),
                NativeTemporal::Instant(t)=>NativeTemporal::Instant(t.round(rounding).map_err(|e|format!("RangeError: {e}"))?),
                NativeTemporal::ZonedDateTime(t)=>NativeTemporal::ZonedDateTime(t.round(rounding).map_err(|e|format!("RangeError: {e}"))?),
                _=>return Err("TypeError: Temporal round receiver unsupported".into()),
            };
            return self.temporal_wrap_native(result);
        }
        if op=="add" || op=="subtract" {
            let duration=self.temporal_ext_value("Duration",first()?,true)?;
            let NativeTemporal::Duration(d)=duration else {return Err("TypeError: Duration required".into())};
            let mut overflow=None;
            // Temporal.PlainTime.prototype.add/subtract have no options parameter.
            // In contrast to date arithmetic, their second argument is completely
            // ignored, including poisoned getters and non-object primitive values.
            if !matches!(&native,NativeTemporal::PlainTime(_)) {
            if let Some(opt)=args.get(1) {
                if self.temporal_ext_invalid_option(opt) {
                    return Err("TypeError: Temporal arithmetic options must be an object".into());
                }
                if matches!(opt,Value::Object(_)) {
                    let v=self.vm_get_prop(opt.clone(),Value::String("overflow".into()))?;
                    if !matches!(v,Value::Undefined) {
                        let Value::String(s)=v else {
                            return Err("TypeError: overflow must be a string".into());
                        };
                        overflow=Some(s.parse::<temporal_rs::options::Overflow>()
                            .map_err(|e|format!("RangeError: {e}"))?);
                    }
                }
            }
            }
            return self.temporal_wrap_native(native.native_add_sub_with_overflow(&d,op=="subtract",overflow)?);
        }
        if op=="toPlainDate" {
            if matches!(name,"PlainMonthDay" | "PlainYearMonth") {
                let arg=first()?;
                if !matches!(&arg,Value::Object(_)) || self.temporal_ext_invalid_option(&arg) {
                    return Err("TypeError: toPlainDate requires an object".into());
                }
            }
            let result=match native {
                NativeTemporal::PlainDateTime(t)=>t.to_plain_date(),
                NativeTemporal::PlainYearMonth(t)=>{
                    let value=first()?;
                    if !self.vm_has_prop(value.clone(),Value::String("day".into()))? {
                        return Err("TypeError: toPlainDate requires day".into());
                    }
                    let day=self.temporal_batch_number(value,"day")?;
                    t.to_plain_date(Some(temporal_rs::fields::CalendarFields::new().with_day(u8::try_from(day).map_err(|_|"RangeError: day out of range")?))).map_err(|e|format!("RangeError: {e}"))?
                },
                NativeTemporal::PlainMonthDay(t)=>{
                    let value=first()?;
                    if !self.vm_has_prop(value.clone(),Value::String("year".into()))? {
                        return Err("TypeError: toPlainDate requires year".into());
                    }
                    let year=self.temporal_batch_number(value,"year")?;
                    t.to_plain_date(Some(temporal_rs::fields::CalendarFields::new().with_year(i32::try_from(year).map_err(|_|"RangeError: year out of range")?))).map_err(|e|format!("RangeError: {e}"))?
                },
                _=>return Err("TypeError: invalid toPlainDate receiver".into()),
            };
            return self.temporal_wrap_native(NativeTemporal::PlainDate(result));
        }
        if op=="toPlainTime" {
            if let NativeTemporal::PlainDateTime(t)=native {
                return self.temporal_wrap_native(NativeTemporal::PlainTime(t.to_plain_time()));
            }
        }
        if op=="toPlainMonthDay" {
            if let NativeTemporal::PlainDate(t)=native {
                return self.temporal_wrap_native(NativeTemporal::PlainMonthDay(t.to_plain_month_day().map_err(|e|format!("RangeError: {e}"))?));
            }
        }
        if op=="toPlainYearMonth" {
            if let NativeTemporal::PlainDate(t)=native {
                return self.temporal_wrap_native(NativeTemporal::PlainYearMonth(t.to_plain_year_month().map_err(|e|format!("RangeError: {e}"))?));
            }
        }
        if op=="toPlainDateTime" {
            if let NativeTemporal::PlainDate(t)=native {
                let time=match args.first() {
                    None | Some(Value::Undefined)=>None,
                    Some(v)=>match self.temporal_ext_value("PlainTime",v.clone(),true)? {NativeTemporal::PlainTime(t)=>Some(t),_=>None}
                };
                return self.temporal_wrap_native(NativeTemporal::PlainDateTime(t.to_plain_date_time(time).map_err(|e|format!("RangeError: {e}"))?));
            }
        }
        if op=="withPlainTime" || op=="withPlainDate" {
            if let NativeTemporal::PlainDateTime(t)=native {
                let date=if op=="withPlainDate" {match self.temporal_ext_value("PlainDate",first()?,true)? {NativeTemporal::PlainDate(d)=>d,_=>unreachable!()}} else {t.to_plain_date()};
                let time=if op=="withPlainTime" {match args.first() {None|Some(Value::Undefined)=>temporal_rs::PlainTime::default(),Some(v)=>match self.temporal_ext_value("PlainTime",v.clone(),true)? {NativeTemporal::PlainTime(t)=>t,_=>unreachable!()}}} else {t.to_plain_time()};
                return self.temporal_wrap_native(NativeTemporal::PlainDateTime(temporal_rs::PlainDateTime::from_date_and_time(date,time).map_err(|e|format!("RangeError: {e}"))?));
            }
        }
        if op=="with" && name=="ZonedDateTime" {
            let NativeTemporal::ZonedDateTime(z)=native else {
                return Err("TypeError: ZonedDateTime receiver required".into());
            };
            let bag=first()?;
            if !matches!(bag,Value::Object(_)) || self.temporal_ext_invalid_option(&bag) {
                return Err("TypeError: ZonedDateTime.with requires object fields".into());
            }
            if matches!(&bag,Value::Object(o) if shape_name_ref(self,*o)
                .is_some_and(|s|s.starts_with("Temporal."))) {
                return Err("TypeError: ZonedDateTime.with rejects Temporal objects".into());
            }
            for forbidden in ["calendar","timeZone"] {
                let v=self.vm_get_prop(bag.clone(),Value::String(forbidden.into()))?;
                if !matches!(v,Value::Undefined) {
                    return Err("TypeError: forbidden ZonedDateTime.with field".into());
                }
            }
            use temporal_rs::fields::{CalendarFields,ZonedDateTimeFields};
            use temporal_rs::partial::PartialTime;
            use temporal_rs::MonthCode;
            use temporal_rs::options::{Disambiguation,OffsetDisambiguation,Overflow};
                let mut date=CalendarFields::new();
                    let mut time=PartialTime::new();
                let mut offset_value=None;
                let mut provided=false;
                    let keys:&[&str]=match name {
                    "ZonedDateTime"=>&["day","era","eraYear","hour","microsecond",
                            "millisecond","minute","month","monthCode","nanosecond","offset","second","year"],
                        "PlainDate"=>&["day","era","eraYear","month","monthCode","year"],
                        "PlainDateTime"=>&["day","era","eraYear","hour","microsecond",
                            "millisecond","minute","month","monthCode","nanosecond","second","year"],
                        "PlainYearMonth"=>&["era","eraYear","month","monthCode","year"],
                        "PlainMonthDay"=>&["day","era","eraYear","month","monthCode","year"],
                        _=>unreachable!(),
                    };
                    for key in keys {
                        let raw=self.vm_get_prop(bag.clone(),Value::String((*key).into()))?;
                        if matches!(raw,Value::Undefined) {continue;}
                        provided=true;
                        if *key=="offset" {
                            let Value::String(s)=raw else{return Err("TypeError: offset must be string".into())};
                            offset_value=Some(temporal_rs::UtcOffset::from_utf8(s.as_bytes())
                                .map_err(|e|format!("RangeError: {e}"))?);
                            continue;
                        }
                        if *key=="monthCode" {
                            let Value::String(s)=raw else {
                                return Err("TypeError: invalid monthCode".into());
                            };
                            date.month_code=Some(MonthCode::try_from_utf8(s.as_bytes())
                                .map_err(|e|format!("RangeError: {e}"))?);
                            continue;
                        }
                        if *key=="era" {
                            let Value::String(s)=raw else {
                                return Err("TypeError: invalid era".into());
                            };
                            date.era=Some(s.parse().map_err(|_|"RangeError: invalid era".to_string())?);
                            continue;
                        }
                        let n=match raw {
                            Value::Int(n)=>n as f64,
                            Value::Float(n)=>n as f64,
                            Value::Number(n)=>n,
                            Value::Bool(b)=>if b {1.0}else{0.0},
                            Value::Null=>0.0,
                            Value::String(s)=>if s.trim().is_empty(){0.0}else{
                                s.trim().parse::<f64>().unwrap_or(f64::NAN)
                            },
                            _=>return Err("TypeError: invalid Temporal numeric field".into()),
                        };
                        if !n.is_finite() || n.abs()>9007199254740991.0 {
                            return Err("RangeError: invalid Temporal integer".into());
                        }
                        let n=n.trunc() as i128;
                        match *key {
                            "day"=>date.day=Some(u8::try_from(n).map_err(|_|"RangeError: day out of range".to_string())?),
                            "month"=>date.month=Some(u8::try_from(n).map_err(|_|"RangeError: month out of range".to_string())?),
                            "year"=>date.year=Some(i32::try_from(n).map_err(|_|"RangeError: year out of range".to_string())?),
                            "eraYear"=>date.era_year=Some(i32::try_from(n).map_err(|_|"RangeError: eraYear out of range".to_string())?),
                            "hour"=>time.hour=Some(u8::try_from(n).map_err(|_|"RangeError: hour out of range".to_string())?),
                            "minute"=>time.minute=Some(u8::try_from(n).map_err(|_|"RangeError: minute out of range".to_string())?),
                            "second"=>time.second=Some(u8::try_from(n).map_err(|_|"RangeError: second out of range".to_string())?),
                            "millisecond"=>time.millisecond=Some(u16::try_from(n).map_err(|_|"RangeError: millisecond out of range".to_string())?),
                            "microsecond"=>time.microsecond=Some(u16::try_from(n).map_err(|_|"RangeError: microsecond out of range".to_string())?),
                            "nanosecond"=>time.nanosecond=Some(u16::try_from(n).map_err(|_|"RangeError: nanosecond out of range".to_string())?),
                            _=>unreachable!(),
                        }
                    }
                if !provided {return Err("TypeError: ZonedDateTime.with requires at least one field".into());}
            let mut disambiguation=None;
            let mut offset_option=None;
            let mut overflow=None;
            if let Some(opt)=args.get(1) {
                if self.temporal_ext_invalid_option(opt) {
                    return Err("TypeError: options must be an object".into());
                }
                if matches!(opt,Value::Object(_)) {
                    for (key,index) in [("disambiguation",0),("offset",1),("overflow",2)] {
                        let raw=self.vm_get_prop(opt.clone(),Value::String(key.into()))?;
                        if matches!(raw,Value::Undefined) {continue;}
                        let Value::String(txt)=raw else {
                            return Err(format!("TypeError: {key} must be a string"));
                        };
                        match index {
                            0=>disambiguation=Some(txt.parse::<Disambiguation>().map_err(|e|format!("RangeError: {e}"))?),
                            1=>offset_option=Some(txt.parse::<OffsetDisambiguation>().map_err(|e|format!("RangeError: {e}"))?),
                            2=>overflow=Some(txt.parse::<Overflow>().map_err(|e|format!("RangeError: {e}"))?),
                            _=>unreachable!(),
                        }
                    }
                }
            }
            let zoned=z.with(ZonedDateTimeFields{
                calendar_fields:date,time,offset:offset_value
            },disambiguation,offset_option,overflow)
                .map_err(|e|format!("RangeError: {e}"))?;
            return self.temporal_wrap_native(NativeTemporal::ZonedDateTime(zoned));
        }
        if op=="with" {
            if args.get(1).is_some_and(|v|self.temporal_ext_invalid_option(v)) {
                return Err("TypeError: Temporal.with options must be an object".into());
            }
            let bag=first()?;
            if !matches!(bag,Value::Object(_)) || self.temporal_ext_invalid_option(&bag) {
                return Err("TypeError: with requires object fields".into());
            }
            for forbidden in ["calendar","timeZone"] {
                let v=self.vm_get_prop(bag.clone(),Value::String(forbidden.into()))?;
                if !matches!(v,Value::Undefined) {
                    return Err(format!("TypeError: forbidden Temporal field {forbidden}"));
                }
            }
            if matches!(name,"PlainDate"|"PlainDateTime"|"PlainYearMonth"|"PlainMonthDay")
                && native.text_property("calendarId").as_deref().is_some_and(|c|c!="iso8601")
            {
                use temporal_rs::MonthCode;
                use temporal_rs::fields::{CalendarFields,DateTimeFields};
                use temporal_rs::partial::PartialTime;
                    let mut date=CalendarFields::new();
                    let mut time=PartialTime::new();
                    let keys:&[&str]=match name {
                        "PlainDate"=>&["day","era","eraYear","month","monthCode","year"],
                        "PlainDateTime"=>&["day","era","eraYear","hour","microsecond",
                            "millisecond","minute","month","monthCode","nanosecond","second","year"],
                        "PlainYearMonth"=>&["era","eraYear","month","monthCode","year"],
                        "PlainMonthDay"=>&["day","era","eraYear","month","monthCode","year"],
                        _=>unreachable!(),
                    };
                    for key in keys {
                        let raw=self.vm_get_prop(bag.clone(),Value::String((*key).into()))?;
                        if matches!(raw,Value::Undefined) {continue;}
                        if *key=="monthCode" {
                            let Value::String(s)=raw else {
                                return Err("TypeError: invalid monthCode".into());
                            };
                            date.month_code=Some(MonthCode::try_from_utf8(s.as_bytes())
                                .map_err(|e|format!("RangeError: {e}"))?);
                            continue;
                        }
                        if *key=="era" {
                            let Value::String(s)=raw else {
                                return Err("TypeError: invalid era".into());
                            };
                            date.era=Some(s.parse().map_err(|_|"RangeError: invalid era".to_string())?);
                            continue;
                        }
                        let n=match raw {
                            Value::Int(n)=>n as f64,
                            Value::Float(n)=>n as f64,
                            Value::Number(n)=>n,
                            Value::Bool(b)=>if b {1.0}else{0.0},
                            Value::Null=>0.0,
                            Value::String(s)=>if s.trim().is_empty(){0.0}else{
                                s.trim().parse::<f64>().unwrap_or(f64::NAN)
                            },
                            _=>return Err("TypeError: invalid Temporal numeric field".into()),
                        };
                        if !n.is_finite() || n.abs()>9007199254740991.0 {
                            return Err("RangeError: invalid Temporal integer".into());
                        }
                        let n=n.trunc() as i128;
                        match *key {
                            "day"=>date.day=Some(u8::try_from(n).map_err(|_|"RangeError: day out of range".to_string())?),
                            "month"=>date.month=Some(u8::try_from(n).map_err(|_|"RangeError: month out of range".to_string())?),
                            "year"=>date.year=Some(i32::try_from(n).map_err(|_|"RangeError: year out of range".to_string())?),
                            "eraYear"=>date.era_year=Some(i32::try_from(n).map_err(|_|"RangeError: eraYear out of range".to_string())?),
                            "hour"=>time.hour=Some(u8::try_from(n).map_err(|_|"RangeError: hour out of range".to_string())?),
                            "minute"=>time.minute=Some(u8::try_from(n).map_err(|_|"RangeError: minute out of range".to_string())?),
                            "second"=>time.second=Some(u8::try_from(n).map_err(|_|"RangeError: second out of range".to_string())?),
                            "millisecond"=>time.millisecond=Some(u16::try_from(n).map_err(|_|"RangeError: millisecond out of range".to_string())?),
                            "microsecond"=>time.microsecond=Some(u16::try_from(n).map_err(|_|"RangeError: microsecond out of range".to_string())?),
                            "nanosecond"=>time.nanosecond=Some(u16::try_from(n).map_err(|_|"RangeError: nanosecond out of range".to_string())?),
                            _=>unreachable!(),
                        }
                    }
                let mut overflow=None;
                if let Some(opt)=args.get(1) {
                    if self.temporal_ext_invalid_option(opt) {
                        return Err("TypeError: Temporal.with options must be an object".into());
                    }
                    if matches!(opt,Value::Object(_)) {
                        let v=self.vm_get_prop(opt.clone(),Value::String("overflow".into()))?;
                        if !matches!(v,Value::Undefined) {
                            let Value::String(s)=v else {
                                return Err("TypeError: overflow must be a string".into());
                            };
                            overflow=Some(s.parse::<temporal_rs::options::Overflow>()
                                .map_err(|e|format!("RangeError: {e}"))?);
                        }
                    }
                }
                let bad=|e:temporal_rs::TemporalError|format!("RangeError: {e}");
                return self.temporal_wrap_native(match native {
                    NativeTemporal::PlainDate(d)=>NativeTemporal::PlainDate(d.with(date,overflow).map_err(bad)?),
                    NativeTemporal::PlainDateTime(d)=>NativeTemporal::PlainDateTime(d.with(
                        DateTimeFields{calendar_fields:date,time},overflow).map_err(bad)?),
                    NativeTemporal::PlainYearMonth(d)=>NativeTemporal::PlainYearMonth(d.with(date.into(),overflow).map_err(bad)?),
                    NativeTemporal::PlainMonthDay(d)=>NativeTemporal::PlainMonthDay(d.with(date,overflow).map_err(bad)?),
                    _=>return Err("TypeError: unsupported Temporal.with receiver".into()),
                });
            }
            let fields:&[&str]=match name {
                "PlainDate"=>&["year","month","day"],
                "PlainTime"=>&["hour","minute","second","millisecond","microsecond","nanosecond"],
                "PlainDateTime"=>&["year","month","day","hour","minute","second","millisecond","microsecond","nanosecond"],
                "PlainYearMonth"=>&["year","month"],
                "PlainMonthDay"=>&["month","day"],
                _=>return Err("TypeError: invalid with receiver".into()),
            };
            let mut parts=Vec::new();
            let mut provided=false;
            for key in fields {
                let v=self.vm_get_prop(bag.clone(),Value::String((*key).to_string().into()))?;
                let n=if matches!(v,Value::Undefined) {
                    if *key=="month" && name=="PlainMonthDay" {
                        match &native {NativeTemporal::PlainMonthDay(d)=>d.month_code().as_str()[1..].parse::<i128>().map_err(|_|"RangeError: month code")?,_=>0}
                    } else {native.numeric_property(key).unwrap_or(0)}
                } else {
                    provided=true;
                    self.temporal_batch_number(bag.clone(),key)?
                };
                parts.push(NativeArg::Integer(n));
            }
            if !provided {return Err("TypeError: with requires at least one field".into())}
            return self.temporal_wrap_native(construct_native(name,&parts)?);
        }
        if name=="Instant" && op=="toZonedDateTimeISO"{
            use crate::runtime::temporal::{instant_to_zoned_iso,temporal_time_zone_identifier};
            let NativeTemporal::Instant(instant)=native else{
                return Err("TypeError: Instant receiver required".into());
            };
            let zone=match first()?{
                Value::String(s)=>temporal_time_zone_identifier(&s)?,
                Value::Utf16String(units)=>{
                    let s=String::from_utf16(&units).map_err(|_|"RangeError: invalid time zone string")?;
                    temporal_time_zone_identifier(&s)?
                },
                value @ Value::Object(o) if shape_name_ref(self,o)==Some("Temporal.ZonedDateTime")=>{
                    let NativeTemporal::ZonedDateTime(z)=self.temporal_ext_value("ZonedDateTime",value,false)? else{
                        return Err("TypeError: timeZone requires a ZonedDateTime or string".into());
                    };
                    z.time_zone().clone()
                },
                _=>return Err("TypeError: timeZone must be a string or ZonedDateTime".into()),
            };
            return self.temporal_wrap_native(instant_to_zoned_iso(instant,zone)?);
        }
        Err("TypeError: unsupported extended Temporal method".into())
    }

    fn temporal_batch_method(
        &mut self,
        method: &str,
        receiver: Value,
        args: &[Value],
    ) -> Result<Value, String> {
        use crate::runtime::temporal::{
            construct_native, NativeArg, NativeTemporal
        };

        let tail = method.strip_prefix("Temporal.")
            .ok_or("TypeError: invalid Temporal method")?;

        let (name, operation) = tail.rsplit_once('.')
            .ok_or("TypeError: invalid Temporal operation")?;

        let obj = match receiver {
            Value::Object(o) => o,
            _ => return Err("TypeError: incompatible Temporal receiver".into()),
        };

        let receiver = Value::Object(obj);
        let shape = crate::vm::helpers::shape_name_of(&self.heap, obj);

        if shape.as_deref() != Some(&format!("Temporal.{name}")) {
            return Err("TypeError: incompatible Temporal receiver".into());
        }

        if operation == "valueOf" {
            return Err(
                "TypeError: Cannot convert Temporal object to a primitive value".into()
            );
        }

        let fields: &[&str] = match name {
            "PlainDate" => &["year","month","day"],
            "PlainTime" => &[
                "hour","minute","second","millisecond",
                "microsecond","nanosecond"
            ],
            "PlainDateTime" => &[
                "year","month","day","hour","minute",
                "second","millisecond","microsecond","nanosecond"
            ],
            "PlainYearMonth" => &["year","month"],
            "PlainMonthDay" => &["day"],
            "Duration" => &[
                "years","months","weeks","days","hours","minutes",
                "seconds","milliseconds","microseconds","nanoseconds"
            ],
            _ => return Err("TypeError: unsupported Temporal type".into()),
        };

        if matches!(operation, "toString" | "toJSON") {
            if operation == "toString" {
                if let Some(options) = args.first() {
                    match options {
                        Value::Undefined => {},
                        Value::Object(_) => {
                            let unit = self.vm_get_prop(
                                options.clone(),
                                Value::String("smallestUnit".into()),
                            )?;

                            match unit {
                                Value::Undefined => {},
                                Value::String(ref s)
                                    if matches!(
                                        s.as_str(),
                                        "years" | "months" | "weeks"
                                            | "days" | "hours" | "minutes"
                                            | "seconds" | "milliseconds"
                                            | "microseconds" | "nanoseconds"
                                    ) => {},
                                Value::String(ref s)
                                    if matches!(
                                        s.as_str(),
                                        "year" | "month" | "week"
                                            | "day" | "hour" | "minute"
                                            | "second" | "millisecond"
                                            | "microsecond" | "nanosecond"
                                    ) => {},
                                _ => return Err(
                                    "RangeError: invalid Temporal smallestUnit"
                                        .into()
                                ),
                            }
                        },
                        _ => return Err(
                            "TypeError: Temporal options must be an object"
                                .into()
                        ),
                    }
                }
            }

            let mut values = Vec::new();

            for field in fields {
                values.push(
                    self.temporal_batch_number(receiver.clone(), field)?
                );
            }

            let year = |n: i128| -> String {
                if (0..=9999).contains(&n) {
                    format!("{n:04}")
                } else if n < 0 {
                    format!("-{:06}", -n)
                } else {
                    format!("+{n:06}")
                }
            };

            let time = |v: &[i128]| -> String {
                let mut text = format!("{:02}:{:02}:{:02}", v[0],v[1],v[2]);
                let subsecond = v[3]*1000000 + v[4]*1000 + v[5];

                if subsecond != 0 {
                    text.push('.');
                    text.push_str(
                        format!("{subsecond:09}")
                            .trim_end_matches('0')
                    );
                }

                text
            };

            let output = match name {
                "PlainDate" => format!(
                    "{}-{:02}-{:02}",
                    year(values[0]), values[1], values[2]
                ),
                "PlainTime" => time(&values),
                "PlainDateTime" => format!(
                    "{}-{:02}-{:02}T{}",
                    year(values[0]), values[1], values[2],
                    time(&values[3..])
                ),
                "PlainYearMonth" => format!(
                    "{}-{:02}", year(values[0]), values[1]
                ),
                "PlainMonthDay" => {
                    let code = self.vm_get_prop(
                        receiver.clone(),
                        Value::String("monthCode".into()),
                    )?;

                    let month = match code {
                        Value::String(s)
                            if s.len() == 3 && s.starts_with('M') =>
                        {
                            s[1..].parse::<u8>().map_err(|_| {
                                "RangeError: invalid monthCode".to_string()
                            })?
                        }
                        _ => return Err(
                            "TypeError: monthCode unavailable".into()
                        ),
                    };

                    if !(1..=12).contains(&month) {
                        return Err("RangeError: invalid monthCode".into());
                    }

                    format!("{month:02}-{:02}", values[0])
                },
                "Duration" => {
                    let negative = values.iter().any(|n| *n < 0);

                    let v: Vec<i128> =
                        values.iter().map(|n| n.abs()).collect();

                    let mut text = if negative {
                        "-P".to_string()
                    } else {
                        "P".to_string()
                    };

                    for (i, suffix) in [
                        (0,"Y"),(1,"M"),(2,"W"),(3,"D")
                    ] {
                        if v[i] != 0 {
                            text.push_str(&format!("{}{suffix}",v[i]));
                        }
                    }

                    let subsecond =
                        v[7]*1000000 + v[8]*1000 + v[9];

                    if v[4..].iter().any(|n| *n != 0) {
                        text.push('T');

                        if v[4] != 0 {
                            text.push_str(&format!("{}H",v[4]));
                        }
                        if v[5] != 0 {
                            text.push_str(&format!("{}M",v[5]));
                        }
                        if v[6] != 0 || subsecond != 0 {
                            text.push_str(&format!("{}",v[6]));

                            if subsecond != 0 {
                                text.push('.');
                                text.push_str(
                                    format!("{subsecond:09}")
                                        .trim_end_matches('0')
                                );
                            }
                            text.push('S');
                        }
                    }

                    if text == "P" || text == "-P" {
                        text.push_str("T0S");
                    }

                    text
                },
                _ => unreachable!(),
            };

            return Ok(Value::String(output.into()));
        }

        if !matches!(operation, "add" | "subtract") {
            return Err("TypeError: unsupported Temporal operation".into());
        }

        if !matches!(
            name, "PlainDate" | "PlainTime" | "PlainDateTime" | "Duration"
        ) {
            return Err("TypeError: unsupported Temporal arithmetic".into());
        }

        if args.get(1).is_some_and(
            |v| !matches!(v, Value::Undefined)
        ) {
            return Err(
                "TypeError: Temporal arithmetic options unsupported".into()
            );
        }

        let operand = args.first().cloned()
            .ok_or("TypeError: duration argument required")?;

        if !matches!(operand, Value::Object(_)) {
            return Err("TypeError: duration property bag required".into());
        }

        let duration_fields = [
            "years","months","weeks","days","hours","minutes",
            "seconds","milliseconds","microseconds","nanoseconds"
        ];

        let mut has_duration_field = false;

        for field in duration_fields {
            let value = self.vm_get_prop(
                operand.clone(),
                Value::String(field.to_string().into()),
            )?;

            if !matches!(value, Value::Undefined) {
                has_duration_field = true;
                break;
            }
        }

        if !has_duration_field {
            return Err(
                "TypeError: duration must contain a recognized property"
                    .into()
            );
        }

        let mut duration_args = Vec::new();

        for field in duration_fields {
            let mut number =
                self.temporal_batch_number(operand.clone(),field)?;

            if operation == "subtract" {
                number = -number;
            }

            duration_args.push(NativeArg::Integer(number));
        }

        let duration = construct_native("Duration",&duration_args)?;

        let NativeTemporal::Duration(duration) = duration else {
            return Err("TypeError: invalid duration".into());
        };

        let base = if name == "Duration" {
            let mut components = Vec::new();

            for field in duration_fields {
                components.push(NativeArg::Integer(
                    self.temporal_batch_number(
                        receiver.clone(),field
                    )?
                ));
            }

            construct_native("Duration",&components)?
        } else {
            self.temporal_bridge_value(
                name, receiver.clone(), false
            )?.0
        };

        let result = base.add_duration(&duration)?;

        let output_fields: &[&str] =
            if name == "Duration" {
                &duration_fields
            } else {
                fields
            };

        let mut constructor_args = Vec::new();

        for field in output_fields {
            let number = result.numeric_property(field)
                .ok_or("TypeError: Temporal native property missing")?;

            if number.abs() > 9007199254740991 {
                return Err("RangeError: Temporal precision limit".into());
            }

            constructor_args.push(Value::Number(number as f64));
        }

        self.temporal_construct(name,&constructor_args)
    }

    /// ES GetTemplateObject: tag receives the same frozen cooked array at
    /// each evaluation of one source template, with its frozen raw array as
    /// an own non-enumerable, non-writable, non-configurable property.
    /// Cooked/raw arrays are compiler literals, never user-callable inputs.
    /// The cache retains its objects through the existing VM's GC hooks.
    pub(crate) fn vm_template_get_object(&mut self, args:Vec<Value>)->Result<Value,String>{
        use crate::runtime::object::PropertyDesc;
        let [Value::String(site), cooked@Value::Object(c), raw@Value::Object(r)]=args.as_slice()
            else{return Err("InternalError: invalid template site argument layout".into());};
        if let Some(existing)=self.template_registry.get(site.as_str()){
            return Ok(existing.clone());
        }
        if !crate::vm::helpers::is_array(&self.heap,*c)
            || !crate::vm::helpers::is_array(&self.heap,*r){
            return Err("InternalError: template site requires array literals".into());
        }
        self.heap.set_array_named_property(*c,"raw".into(),PropertyDesc{
            value:Some(raw.clone()),
            writable:Some(false),enumerable:Some(false),configurable:Some(false),
            ..Default::default()
        });
        self.vm_object_integrity(raw.clone(),"freeze")?;
        self.vm_object_integrity(cooked.clone(),"freeze")?;
        self.template_registry.insert(site.to_string(),cooked.clone());
        Ok(cooked.clone())
    }

    // Atomics arguments are evaluated before invocation by the bytecode
    // caller. ValidateTypedArray happens before observable ToIndex, then the
    // other ToNumber/ToBigInt conversions occur in signature order. An object
    // requires a real guest ToPrimitive continuation, with all operands rooted.
    // Primitive operands stay on the existing fast numerical path.
    fn vm_atomics_start(&mut self,module:&BytecodeModule,
        op:&str,argv:Vec<Value>,length_before:Option<usize>)->Result<BuiltinOutcome,String>{
        // Fixed-size promoted slices avoid a Vec allocation on the ordinary
        // all-primitive Atomics hot path. This pure fast path keeps the
        // original validation and arithmetic implementation untouched.
        let position:&[usize]=if op=="isLockFree"{&[0]}
            else if op=="pause"{&[]}
            else if matches!(op,"wait"|"waitAsync"|"compareExchange"){&[1,2,3]}
            else if op=="load"{&[1]}
            else{&[1,2]};
        let needs_length=!matches!(op,"pause"|"isLockFree");
        if !position.iter().any(|&i|argv.get(i).is_some_and(|v|self.reflect_object(v))){
            // No observable coercion runs on this path, so the live length is
            // the length ValidateAtomicAccess would have captured.
            let length_before=match length_before{
                Some(l)=>l,
                None=>if needs_length{self.atomics_length_before(&argv)?}else{0},
            };
            return self.vm_atomics_builtin(op,&argv,length_before);
        }
        if needs_length {
            self.vm_atomics_validate_view(op,&argv)?;
        }
        // ES ValidateAtomicAccess step 1: TypedArrayLength is read BEFORE the
        // observable ToIndex/ToNumber/ToBigInt coercions of the index and
        // value operands. A getter that grows, shrinks or detaches the
        // backing buffer must not change the bounds decision (test262
        // Atomics/{wait,notify,waitAsync}/retrieve-length-before-index-coercion*).
        // The captured length is threaded through the coercion continuation so
        // the resumed call still decides against the ORIGINAL length.
        let length_before=match length_before{
            Some(l)=>l,
            None=>if needs_length{self.atomics_length_before(&argv)?}else{0},
        };
        for (seq,&i) in position.iter().enumerate(){
            // An out-of-bounds index fails before any later operand getter.
            // Similarly, a valid index cannot be dereferenced after a
            // detached/invalidated backing store, which the validation above
            // already rejects.
            if seq>0 && i>1 && op!="isLockFree"{
                let index=self.vm_buffer_index(argv.get(1))?;
                if index>=length_before{
                    return Err("RangeError: atomic index out of bounds".into());
                }
            }
            if argv.get(i).is_some_and(|v|self.reflect_object(v)){
                let mut rooted=vec![Value::String(op.into()),argv[i].clone(),Value::Int(i as i32)];
                rooted.extend(argv);
                // Trailing element: the pre-coercion TypedArrayLength, carried
                // across the guest getter so the resumed operation decides
                // against it instead of re-reading a mutated length.
                rooted.push(Value::Number(length_before as f64));
                return self.reflect_key_lookup(module,"AtomicsArg".into(),rooted,0);
            }
        }
        self.vm_atomics_builtin(op,&argv,length_before)
    }

    /// TypedArrayLength of an Atomics view argument, captured before any
    /// observable coercion (ES ValidateAtomicAccess step 1).
    fn atomics_length_before(&self,argv:&[Value])->Result<usize,String>{
        let Value::Object(view)=argv.first().ok_or("missing Atomics view")? else {
            return Err("TypeError: Atomics requires integer TypedArray".into());
        };
        Ok(self.ta_length(*view))
    }

    pub(crate) fn call_builtin(
        &mut self,
        module: &BytecodeModule,
        method: &str,
        receiver: Value,
        argv: Vec<Value>,
    ) -> Result<BuiltinOutcome, String> {
        // Shared observable ToNumber for numeric builtins. Primitive-only
        // invocations retain the existing direct path.
        let numeric_count=match method{
            "isNaN"|"isFinite"=>Some(1),
            "String.fromCharCode"|"String.fromCodePoint"|"Math.min"|"Math.max"|"Math.hypot"=>Some(argv.len()),
            "Math.atan2"|"Math.pow"|"Math.imul"=>Some(2),
            m if m.starts_with("Math.")&&m!="Math.random"&&m!="Math.sumPrecise"=>Some(1),
            _=>None,
        };
        if let Some(count)=numeric_count{
            if argv.iter().take(count).any(|v|self.reflect_object(v)||crate::vm::helpers::bigint_digits(&self.heap,v).is_some()){
                return self.numeric_builtin_next(module,method.into(),receiver,argv,0,count);
            }
        }
        if let Some(name)=method.strip_prefix("$262.agent."){
            return self.vm_agent_method(name,argv);
        }
        if let Some(op)=method.strip_prefix("Atomics.") {
            return self.vm_atomics_start(module,op,argv,None);
        }
        if let Some(action)=method.strip_prefix("RegExpLegacy.") {
            // Exact-this check, not instanceof: even a RegExp subclass must
            // reject when it inherits an Annex-B static getter or setter.
            if !matches!(&receiver,Value::BuiltinMethod{method,..} if method=="RegExp"){
                return Err("TypeError: legacy RegExp static requires intrinsic RegExp receiver".into());
            }
            let (operation,name)=action.split_once(' ').ok_or("invalid RegExp legacy method")?;
            if operation=="set" && matches!(name,"input"|"$_"){
                let value=argv.first().cloned().unwrap_or(Value::Undefined);
                if matches!(value,Value::Symbol(_)){
                    return Err("TypeError: Cannot convert Symbol to String".into());
                }
                if matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){
                    return Err("TypeError: RegExp.input needs observable String coercion".into());
                }
                self.legacy_regexp_state.input=match value {
                    Value::String(s)=>s.encode_utf16().collect(),
                    Value::Utf16String(u)=>u.to_vec(),
                    other=>self.render_val(&other).encode_utf16().collect(),
                };
                return Ok(BuiltinOutcome::Direct(Value::Undefined));
            }
            if operation!="get" {return Err("TypeError: invalid RegExp legacy accessor".into());}
            let state=&self.legacy_regexp_state;
            let units=if matches!(name,"input"|"$_") {
                state.input.clone()
            } else if let Some((text,start,end,groups))=&state.last {
                match name {
                    "lastMatch"|"$&" => text[*start..*end].to_vec(),
                    "leftContext"|"$`"=>text[..*start].to_vec(),
                    "rightContext"|"$'"=>text[*end..].to_vec(),
                    "lastParen"|"$+"=>groups.iter().skip(1).rev()
                        .find_map(|x|x.map(|(a,b)|text[a..b].to_vec())).unwrap_or_default(),
                    _=>name.strip_prefix('$').and_then(|digits|digits.parse::<usize>().ok())
                        .filter(|&i|(1..=9).contains(&i))
                        .and_then(|i|groups.get(i).copied().flatten())
                        .map(|(a,b)|text[a..b].to_vec()).unwrap_or_default(),
                }
            } else {Vec::new()};
            return Ok(BuiltinOutcome::Direct(Value::from_utf16_units(units)));
        }
        if method=="$262.IsHTMLDDA"{
            // Test262 host contract: no argument or empty string returns null.
            let null_result=match argv.first(){
                None=>true,
                Some(Value::String(s))=>s.is_empty(),
                Some(Value::Utf16String(u))=>u.is_empty(),
                _=>false,
            };
            return Ok(BuiltinOutcome::Direct(if null_result{Value::Null}else{Value::Undefined}));
        }
        if method=="$262.createRealm"{
            return Ok(BuiltinOutcome::Direct(self.vm_create_realm()?));
        }
        if let Some((home,base))=crate::vm::realms::split_realm_builtin(method){
            return self.vm_invoke_realm_builtin(module,home,base,receiver,argv);
        }
        if method=="Error.isError" {
            let value=argv.first().cloned().unwrap_or(Value::Undefined);
            let branded=matches!(&value,Value::Object(o) if
                crate::vm::helpers::shape_name_of(&self.heap,*o)
                    .as_deref().is_some_and(crate::vm::helpers::is_error_ctor)
                && !self.vm_is_proxy(&value));
            return Ok(BuiltinOutcome::Direct(Value::Bool(branded)));
        }
        if matches!(method,"Intl.ListFormat.format"|"Intl.ListFormat.formatToParts"){
            if let Some(source)=argv.first(){
                if self.reflect_object(source) {
                    let is_plain_array=matches!(source,Value::Object(o)
                        if crate::vm::helpers::is_array(&self.heap,*o));
                    if !is_plain_array {
                        return self.intl_list_guest_start(module,method,receiver,source.clone());
                    }
                }
            }
        }
        if method.starts_with("Intl.") {
            // Re-entrant argument coercion for synchronous native Intl
            // methods whose ECMA-402 conversion observes a guest
            // @@toPrimitive/valueOf/toString on the argument. Only the
            // single-argument, number-hint methods are handled here;
            // multi-argument and constructor-option coercions fall through
            // to the direct path, which cleanly refuses guest callbacks.
            if matches!(method,
                "Intl.NumberFormat.boundFormat"
                | "Intl.NumberFormat.formatToParts"
                | "Intl.PluralRules.select"
                | "Intl.RelativeTimeFormat.format"
                | "Intl.RelativeTimeFormat.formatToParts"
                | "Intl.Segments.containing"
                | "Intl.Segmenter.segment"
                | "Intl.supportedValuesOf")
            {
                if let Some(arg) = argv.first() {
                    if crate::vm::coerce::needs_coercion(&self.heap, arg) {
                        return crate::vm::coerce::coerce_intl_start(
                            self, module, method.to_string(), receiver.clone(), arg.clone(),
                            argv.iter().skip(1).cloned().collect(),
                            if matches!(method,"Intl.Segmenter.segment"|"Intl.supportedValuesOf"){
                                crate::runtime::coercion::PrimitiveHint::String
                            }else{crate::runtime::coercion::PrimitiveHint::Number});
                    }
                }
            }
            return Ok(BuiltinOutcome::Direct(self.intl_builtin(method,receiver, &argv)?));
        }
        if let Some(m)=method.strip_prefix("StringHTML."){
            return self.start_string_html(module,receiver,m,argv);
        }
        if method=="String.matchAll"{
            return self.vm_string_matchall_start(module,receiver,
                argv.first().cloned().unwrap_or(Value::Undefined));
        }
        if method=="RegExpStringIterator.next"{
            return self.vm_regexp_matchall_next_start(module,receiver);
        }
        if method=="RegExp.[Symbol.matchAll]"{
            return self.vm_regexp_matchall_start(module,receiver,
                argv.first().cloned().unwrap_or(Value::Undefined));
        }
        if method=="RegExp.[Symbol.replace]"{
            return self.vm_regexp_replace_start(module,receiver,
                argv.first().cloned().unwrap_or(Value::Undefined),
                argv.get(1).cloned().unwrap_or(Value::Undefined));
        }
        if matches!(method,"String.replace"|"String.replaceAll"){
            return self.vm_string_replace_start(module,receiver,argv,method=="String.replaceAll");
        }
        if method=="String.split"{
            return self.vm_string_split_start(module,receiver,argv);
        }
        if method=="RegExp.[Symbol.split]"{
            return self.vm_regexp_split_input_start(module,receiver,
                argv.first().cloned().unwrap_or(Value::Undefined),
                argv.get(1).cloned().unwrap_or(Value::Undefined));
        }
        if matches!(method,"String.match"|"String.search"){
            return self.vm_string_symbol_start(module,method,receiver,argv);
        }
        if matches!(method,"RegExp.[Symbol.match]"|"RegExp.[Symbol.search]"){
            let search=method.ends_with("search]");
            return self.vm_regexp_symbol_input_start(module,receiver,argv.first().cloned().unwrap_or(Value::Undefined),search);
        }
        if method=="RegExp.toString"{
            // Generic over objects; source is read and converted before flags.
            if !self.reflect_object(&receiver){
                return Err("TypeError: RegExp.prototype.toString requires an object".into());
            }
            return self.reflect_suboperation(module,
                ReflectContinuation::RegExpToString{receiver:receiver.clone(),source:None,phase:0},
                "Reflect.get",vec![receiver,Value::String("source".into())]);
        }
        if method=="RegExp.compile"{
            return self.vm_regexp_compile_start(module,receiver,argv);
        }
        if matches!(method,"RegExp.exec"|"RegExp.test"){
            let test=method=="RegExp.test";
            if !self.reflect_object(&receiver){return Err("TypeError: RegExp receiver must be an object".into());}
            if !test&&!matches!(&receiver,Value::Object(o) if self.regexp_slots.contains_key(&o.0)){
                return Err("TypeError: incompatible RegExp receiver".into());
            }
            let input=argv.first().cloned().unwrap_or(Value::Undefined);
            return self.regexp_input_start(module,receiver,input,test);
        }
        if method == "ThrowTypeError" {
            return Ok(BuiltinOutcome::Raise(self.vm_make_error("TypeError", "restricted arguments callee")?));
        }
        if let Some((typ,key))=method.strip_prefix("TemporalGetter.")
            .and_then(|s|s.split_once('.'))
        {
            use crate::runtime::temporal::NativeTemporal;
            let native=self.temporal_ext_value(typ,receiver,false)?;
            if key=="epochNanoseconds" {
                let ns=match native {
                    NativeTemporal::Instant(i)=>i.as_i128(),
                    NativeTemporal::ZonedDateTime(z)=>z.to_instant().as_i128(),
                    _=>return Err("TypeError: invalid epochNanoseconds getter".into()),
                };
                let shape=self.heap.create_shape(
                    "BigInt".into(),vec!["«digits»".into()],vec![],0,
                    crate::ir::types::ElemKind::PackedObject,
                );
                let bigint=self.heap.allocate(shape,1);
                self.heap.get_mut(bigint).fields[0]=Value::String(ns.to_string().into());
                return Ok(BuiltinOutcome::Direct(Value::Object(bigint)));
            }
            if key=="inLeapYear" {
                return Ok(BuiltinOutcome::Direct(Value::Bool(match native {
                    NativeTemporal::PlainDate(d)=>d.in_leap_year(),
                    NativeTemporal::PlainDateTime(d)=>d.in_leap_year(),
                    NativeTemporal::PlainYearMonth(d)=>d.in_leap_year(),
                    NativeTemporal::ZonedDateTime(d)=>d.in_leap_year(),
                    _=>return Err("TypeError: unsupported inLeapYear getter".into()),
                })));
            }
            if let Some(value)=native.boolean_property(key) {
                return Ok(BuiltinOutcome::Direct(Value::Bool(value)));
            }
            if let Some(n)=native.numeric_property(key) {
                return Ok(BuiltinOutcome::Direct(Value::Number(n as f64)));
            }
            if let Some(v)=native.text_property(key) {
                return Ok(BuiltinOutcome::Direct(Value::String(v.into())));
            }
            // Optional calendar fields are absent by design, not errors.
            // ISO 8601 has no era or eraYear, and non-ISO calendars can
            // legitimately lack week-based year numbering.
            if matches!(key,"era"|"eraYear"|"weekOfYear"|"yearOfWeek") {
                return Ok(BuiltinOutcome::Direct(Value::Undefined));
            }
            if key=="hoursInDay" {
                if let NativeTemporal::ZonedDateTime(z)=native {
                    return Ok(BuiltinOutcome::Direct(Value::Number(
                        z.hours_in_day().map_err(|e|format!("RangeError: {e}"))?
                    )));
                }
            }
            return Err(format!("TypeError: unavailable Temporal getter {typ}.{key}"));
        }

        if method=="«R57StringPrimitive»"{
            let v=argv.first().cloned().unwrap_or(Value::Undefined);
            if self.reflect_object(&v){return self.reflect_key_lookup(module,"R57StringPrimitive".into(),vec![Value::Undefined,v],0);}
            return Ok(BuiltinOutcome::Direct(v));
        }
        if method=="«InstantPrimitive»" || method=="«InstantRoundNumber»"{
            let value=argv.first().cloned().unwrap_or(Value::Undefined);
            let marker=if method=="«InstantPrimitive»"{"InstantPrimitive"}else{"TemporalEpoch:RoundNumber"};
            if self.reflect_object(&value){
                return self.reflect_key_lookup(module,marker.into(),vec![Value::Undefined,value],0);
            }
            return Ok(BuiltinOutcome::Direct(value));
        }
        // Everything below in this section is reachable only for
        // `Temporal.*` methods. The resumable starts take ownership of the
        // receiver and argument vector, so they must not be called (or
        // cloned for) ordinary builtin calls: each of them already returns
        // `None` for a method that does not start with `Temporal.`, so this
        // guard is exactly equivalent and removes seven clone pairs from
        // every non-Temporal builtin invocation.
        if method.starts_with("Temporal.") {
        // Agent 4's verified, resumable Instant and Duration algorithms.
        if let Some(result)=self.temporal_misc_option_start(module,method,receiver.clone(),argv.clone())?{
            return Ok(result);
        }
        if let Some(result)=self.temporal_difference_option_start(module,method,receiver.clone(),argv.clone())?{
            return Ok(result);
        }
        if let Some(result)=self.temporal_round_increment_start(module,method,receiver.clone(),argv.clone())?{
            return Ok(result);
        }
        if let Some(result)=self.temporal_enum_option_start(module,method,receiver.clone(),argv.clone())?{
            return Ok(result);
        }
        if matches!(method,"Temporal.Duration.toString"|"Temporal.Duration.toJSON") &&
            (method.ends_with("toJSON") || argv.first().is_none_or(|v|matches!(v,Value::Undefined))){
            let crate::runtime::temporal::NativeTemporal::Duration(d)=self.temporal_ext_value("Duration",receiver,false)? else{return Err("TypeError: invalid Duration receiver".into());};
            return Ok(BuiltinOutcome::Direct(Value::String(d.as_temporal_string(Default::default()).map_err(|e|e.to_string())?.into())));
        }
        if method=="Temporal.Duration.with" {
            let crate::runtime::temporal::NativeTemporal::Duration(base)=
                self.temporal_ext_value("Duration",receiver,false)? else {
                    return Err("TypeError: incompatible Duration receiver".into());
                };
            let source=argv.first().cloned().unwrap_or(Value::Undefined);
            return self.duration_read_start(module,DurationAction::With{base},source);
        }
        if matches!(method,"Temporal.Instant.add"|"Temporal.Instant.subtract"|"Temporal.Duration.from"|"Temporal.Duration.add"|"Temporal.Duration.subtract"){
            use crate::runtime::temporal::NativeTemporal;
            let action=match method{
                "Temporal.Duration.from"=>DurationAction::From,
                "Temporal.Instant.add"|"Temporal.Instant.subtract"=>DurationAction::Arithmetic{left:NativeTemporal::Instant(self.instant_native_receiver(receiver)?),subtract:method.ends_with("subtract")},
                _=>DurationAction::Arithmetic{left:self.temporal_ext_value("Duration",receiver,false)?,subtract:method.ends_with("subtract")},
            };
            return self.duration_read_start(module,action,argv.first().cloned().unwrap_or(Value::Undefined));
        }
        if let Some(op)=method.strip_prefix("Temporal.Instant."){
            if matches!(op,"from"|"compare"|"equals"|"until"|"since"){
                let (left,operand,remaining)=if matches!(op,"equals"|"until"|"since"){
                    (Some(self.instant_native_receiver(receiver)?),argv.first().cloned().unwrap_or(Value::Undefined),None)
                }else if op=="compare"{
                    (None,argv.first().cloned().unwrap_or(Value::Undefined),Some(argv.get(1).cloned().unwrap_or(Value::Undefined)))
                }else{(None,argv.first().cloned().unwrap_or(Value::Undefined),None)};
                return self.instant_convert_next(module,InstantConvertState{op:op.into(),left,remaining,options:argv.get(1).cloned().unwrap_or(Value::Undefined)},operand);
            }
            if op=="round"{
                let instant=self.instant_native_receiver(receiver)?;
                let source=argv.first().cloned().unwrap_or(Value::Undefined);
                let mut prepared=crate::runtime::temporal::InstantRound::default();
                if let Value::String(s)=&source{
                    prepared.text(2,s)?;
                    return Ok(BuiltinOutcome::Direct(self.temporal_wrap_native(crate::runtime::temporal::NativeTemporal::Instant(prepared.finish(instant)?))?));
                }
                if !self.reflect_object(&source){return Err("TypeError: round options required".into());}
                return self.instant_round_next(module,InstantRoundState{instant,source,prepared,field:0});
            }
        }
        if method=="Temporal.Instant.toLocaleString"{
            let ns=self.instant_native_receiver(receiver)?.as_i128();
            let locales=argv.first().cloned().unwrap_or(Value::Undefined);
            let options=argv.get(1).cloned().unwrap_or(Value::Undefined);
            return self.instant_locale_start(module,ns,locales,options);
        }
        // ECMA-402 Temporal locale-string methods are prototype calls.
        // Do not let the generic Temporal builtin fallback mistake them
        // for constructors. Reuse native Intl adapters for locale options
        // resolution and target-type formatting.
        if let Some(kind)=method.strip_prefix("Temporal.")
            .and_then(|v|v.strip_suffix(".toLocaleString")){
            if matches!(kind,
                "PlainDate"|"PlainDateTime"|"PlainTime"|
                "PlainYearMonth"|"PlainMonthDay"|"ZonedDateTime"){
                return Ok(BuiltinOutcome::Direct(
                    self.temporal_locale_format(kind,receiver,&argv)?
                ));
            }
            if kind=="Duration"{
                // Validate the canonical Temporal internal slot before any
                // observable locale/options access (reference contract).
                self.temporal_ext_value("Duration",receiver.clone(),false)?;
                let formatter=self.intl_duration_construct(&argv)?;
                return Ok(BuiltinOutcome::Direct(self.intl_duration_method(
                    "Intl.DurationFormat.format",formatter,&[receiver])?));
            }
        }
        if method=="Temporal.Instant.toString"{
            let native=self.temporal_ext_value("Instant",receiver,false)?;
            let crate::runtime::temporal::NativeTemporal::Instant(instant)=native else{return Err("TypeError: Instant receiver required".into());};
            let source=argv.first().cloned().unwrap_or(Value::Undefined);
            let prepared=crate::runtime::temporal::InstantFormat::default();
            if matches!(source,Value::Undefined){return Ok(BuiltinOutcome::Direct(Value::String(prepared.finish(instant)?.into())));}
            if !self.reflect_object(&source){return Err("TypeError: Temporal options must be an object".into());}
            return self.instant_format_next(module,InstantFormatState{instant,source,prepared,field:0});
        }
        if method=="Temporal.Instant.fromEpochNanoseconds" {
            return self.temporal_construct_guest(module,"Instant",argv);
        }
        if method=="Temporal.Instant.fromEpochMilliseconds" {
            let value=argv.first().cloned().unwrap_or(Value::Undefined);
            if self.reflect_object(&value){
                return self.reflect_key_lookup(module,"TemporalEpoch:Milliseconds".into(),vec![Value::Undefined,value],0);
            }
            return self.temporal_epoch_milliseconds(value);
        }
        if let Some(op)=method.strip_prefix("Temporal.Now."){
            use crate::runtime::temporal_now::{evaluate_value,NowResult};
            let value=match evaluate_value(op,argv.first())?{
                NowResult::Zone(s)=>Value::String(s.into()),
                NowResult::Temporal(native)=>self.temporal_wrap_native(native)?,
            };
            return Ok(BuiltinOutcome::Direct(value));
        }
        if let Some(out)=self.temporal_leap_wrapped_time_start(module,method,receiver.clone(),argv.clone())?{
            return Ok(out);
        }
        if let Some(out)=self.temporal_start_plain_date_number(module,method,receiver.clone(),argv.clone())?{
            return Ok(out);
        }
        if let Some(out)=self.temporal_start_relative_to_number(module,method,receiver.clone(),argv.clone())?{
            return Ok(out);
        }
        if let Some((t,op))=method.strip_prefix("Temporal.").and_then(|s|s.rsplit_once('.')){
            if matches!(t,"PlainDate"|"PlainDateTime"|"PlainTime"|"PlainYearMonth"|"PlainMonthDay"|"ZonedDateTime") && matches!(op,"from"|"with"){
                return self.r57_temporal_start(module,t,op,receiver,argv);
            }
        }
        if let Some((t, op)) = method.strip_prefix("Temporal.").and_then(|s|s.rsplit_once('.')) {
            // The old direct native path cannot call guest numeric field
            // valueOf(). Convert only property bags containing nested numeric
            // object values through already-resumable from() operations;
            // ordinary fast paths and their timing are unchanged.
            let standard_operand=matches!(t,"PlainDate"|"PlainDateTime"|"PlainTime"|
                "PlainYearMonth"|"PlainMonthDay"|"ZonedDateTime") &&
                matches!(op,"compare"|"equals"|"until"|"since"|"add"|"subtract");
            let plain_time_operand=matches!((t,op),
                ("PlainDate","toPlainDateTime")|
                ("PlainDateTime","withPlainTime")|
                ("ZonedDateTime","withPlainTime"));
            if standard_operand || plain_time_operand {
                let names=if matches!(op,"add"|"subtract") {
                    &["years","months","weeks","days","hours","minutes","seconds","milliseconds","microseconds","nanoseconds"][..]
                }else{
                    &["year","month","day","eraYear","hour","minute","second","millisecond","microsecond","nanosecond"][..]
                };
                let positions=if op=="compare"{2}else{1};
                if argv.iter().take(positions).any(|v|
                    self.temporal_has_numeric_object_field(v,names)
                    || (!matches!(op,"add"|"subtract") &&
                        self.temporal_has_leap_second_bag(v)))
                    || (t=="PlainMonthDay" && op=="equals" && argv.first()
                        .is_some_and(|v|self.temporal_needs_monthday_year_conversion(v))){
                    return self.temporal_normalize_next(module,method.to_owned(),receiver,argv,0);
                }
            }
            let extended = (
                op=="from" && (matches!(argv.first(),Some(Value::String(_))) || matches!(t,"Duration" | "Instant" | "PlainMonthDay") || (argv.get(1).is_some() && matches!(t,"PlainDate"|"PlainTime"|"PlainDateTime"|"PlainYearMonth")) || (matches!(t,"PlainDate"|"PlainDateTime"|"PlainYearMonth"|"PlainMonthDay") && argv.first().is_some_and(|v|self.temporal_ext_has_named_field(v,&["calendar","__jxTemporalCalendarSlot"]))))
            ) || (op=="compare" && (matches!(t,"Duration" | "Instant")
                || argv.first().is_some_and(|v|matches!(v,Value::String(_)))
                || argv.get(1).is_some_and(|v|matches!(v,Value::String(_)))
                // Calendar bags require the native calendar parser, including
                // ASCII case folding and malformed Unicode-ID rejection.
                // The legacy numeric comparison ignores calendar completely.
                || argv.iter().take(2).any(|v|
                    self.temporal_ext_has_named_field(v,&["calendar"]))))
                || (op=="equals" && (matches!(t,"PlainMonthDay" | "Instant")
                    || argv.first().is_some_and(|v|matches!(v,Value::String(_)))
                    || argv.first().is_some_and(|v|
                        self.temporal_ext_has_named_field(v,&["calendar"]))))
                || (matches!(op,"until" | "since") && (t=="Instant"
                    || argv.first().is_some_and(|v|matches!(v,Value::String(_)))
                    || argv.first().is_some_and(|v|self.temporal_ext_has_named_field(v,&["calendar"]))
                    || argv.get(1).is_some_and(|v|matches!(v,Value::Object(_)))))
                // Native temporal_rs arithmetic handles ISO duration strings
                // and actual calendar-aware addition without the legacy
                // batch-path coercion restrictions.
                || (matches!(op,"add"|"subtract") && matches!(t,"PlainDate"|"PlainTime"|"PlainDateTime"))
                // ISO PlainYearMonth/PlainMonthDay must expose their hidden
                // reference day/year when calendarName is "always" or
                // "critical". The legacy short string formatter silently
                // ignored this option and broke all Test262 helper checks.
                || (op=="toString" && matches!(t,"PlainDate"|"PlainYearMonth"|"PlainMonthDay")
                    && argv.first().is_some_and(|v|!matches!(v,Value::Undefined)))
                || (matches!(op,"toString"|"toJSON"|"until"|"since") &&
                    matches!(t,"PlainDate"|"PlainDateTime"|"PlainYearMonth"|"PlainMonthDay") &&
                    self.temporal_ext_has_named_field(&receiver,&["__jxTemporalCalendarSlot"]))
                || (op=="toString" && matches!(t,"PlainTime" | "PlainDateTime" | "Duration") && argv.first().is_some_and(|v|matches!(v,Value::Object(_))))
                || (op=="withCalendar" && matches!(t,"PlainDate"|"PlainDateTime"))
                || crate::runtime::temporal::extension_method(t,op);
            if extended {
                // Preserve legacy TypeError for unsupported primitive arithmetic options.
                if t=="PlainYearMonth" && matches!(op,"add" | "subtract")
                    && argv.get(1).is_some_and(|v|!matches!(v,Value::Undefined | Value::Object(_))) {
                    return Ok(BuiltinOutcome::Direct(self.temporal_batch_method(method,receiver,&argv)?));
                }
                return Ok(BuiltinOutcome::Direct(self.temporal_ext_method(t,op,receiver,&argv)?));
            }
        }
        }

        if method.starts_with("DisposableStackProto.") {
            return self.vm_disposable_builtin(module,method,receiver,argv);
        }
        if method.starts_with("AsyncDisposableStackProto.") {
            return self.vm_async_stack_builtin(module,method,receiver,argv);
        }
        match method {
            "new:Promise" => self.vm_construct_promise(module, argv.first().cloned().unwrap_or(Value::Undefined)),
            "new:WeakRef" => Ok(BuiltinOutcome::Direct(self.vm_construct_weak_ref(
                argv.first().cloned().unwrap_or(Value::Undefined))?)),
            "WeakRef" => Err("TypeError: WeakRef constructor requires new".into()),
            "WeakRefProto.deref" => Ok(BuiltinOutcome::Direct(self.vm_weak_ref_deref(receiver)?)),
            "new:FinalizationRegistry" => Ok(BuiltinOutcome::Direct(
                self.vm_construct_finalization(argv.first().cloned().unwrap_or(Value::Undefined))?)),
            "FinalizationRegistry" => Err("TypeError: FinalizationRegistry constructor requires new".into()),
            "FinalizationRegistryProto.register" => self.vm_finalization_register(receiver,&argv),
            "FinalizationRegistryProto.unregister" => self.vm_finalization_unregister(receiver,&argv),
            "Promise" => Err("TypeError: Promise constructor requires new".into()),
            "AsyncDisposableStack" => Err("TypeError: AsyncDisposableStack constructor requires new".into()),
            "TypedArray" => Err("TypeError: TypedArray is an abstract constructor".into()),
            "PromiseInternal.resolve" | "PromiseInternal.reject" => {
                let value = argv.first().cloned().unwrap_or(Value::Undefined);
                self.vm_call_promise_resolver(receiver, method == "PromiseInternal.reject", value)
            }
            "PromiseInternal.capBridgeFulfill" | "PromiseInternal.capBridgeReject" => {
                let value=argv.first().cloned().unwrap_or(Value::Undefined);
                self.vm_combine_bridge_callback(module,receiver,
                    method=="PromiseInternal.capBridgeReject",value)
            }
            "PromiseInternal.capability" => {
                let Value::Object(o)=receiver else{
                    return Err("TypeError: invalid Promise capability executor".into());
                };
                if shape_name_ref(self,o)!=Some("PromiseCapability"){
                    return Err("TypeError: invalid Promise capability executor".into());
                }
                let h=heap_get_mut(&mut self.heap,o)?;
                // ECMAScript NewPromiseCapability's executor guard checks the
                // actual resolve/reject slots, *not* how many times the
                // closure was called. Repeated calls are permitted while
                // both are undefined. A second call after either slot has
                // been filled must throw before changing either slot.
                // Slot 2 records that the executor was invoked at least once
                // so a constructor which never invokes it still fails.
                if h.fields[0]!=Value::Undefined || h.fields[1]!=Value::Undefined {
                    return Err("TypeError: Promise capability executor called more than once".into());
                }
                h.fields[2]=Value::Bool(true);
                h.fields[0]=argv.first().cloned().unwrap_or(Value::Undefined);
                h.fields[1]=argv.get(1).cloned().unwrap_or(Value::Undefined);
                Ok(BuiltinOutcome::Direct(Value::Undefined))
            }
            "PromiseInternal.combineElementFulfill" | "PromiseInternal.combineElementReject" => {
                let v=argv.first().cloned().unwrap_or(Value::Undefined);
                let cell=if let Value::Object(o)=&receiver{heap_get(&self.heap,*o)?.fields[0].clone()}else{return Err("invalid element".into());};
                self.vm_combinator_element(receiver,
                    method=="PromiseInternal.combineElementReject",v)?;
                let state=self.vm_combine_slots(&cell)?;
                if let Some(bridge)=state.get(15){
                    if let Some((status,result))=self.vm_promise_completion(&state[1])?{
                        if status!="pending"{
                            return self.vm_combine_bridge_callback(module,bridge.clone(),status=="rejected",result);
                        }
                    }
                }
                Ok(BuiltinOutcome::Direct(Value::Undefined))
            }
            "PromiseInternal.combineRejectCapability" => {
                let reason=argv.first().cloned().unwrap_or(Value::Undefined);
                self.vm_settle_job_promise(receiver,true,reason)?;
                Ok(BuiltinOutcome::Direct(Value::Undefined))
            }
            // `new X(…)` for a builtin constructor X, routed here by the
            // lowerer's `«new:X»` marker (see ops_classes::vm_construct_builtin).
            m if m.starts_with("new:") => {
                let inner = &m[4..];
                if let Some(kind)=inner.strip_prefix("Temporal.") {
                    return self.temporal_construct_guest(module,kind,argv);
                }
                if inner == "Function" {
                    // `new Function(…)` ≡ `Function(…)` (same closure).
                    return self.call_builtin(module, "Function", receiver, argv);
                }
                if crate::vm::helpers::is_typed_array_name(inner){
                    return self.start_typed_array_ctor(module,inner,argv);
                }
                if matches!(inner,"ArrayBuffer"|"SharedArrayBuffer"){
                    return self.start_buffer_ctor(module,inner,argv);
                }
                if inner=="DataView"{return self.dataview_ctor_start(module,argv,None);}
                if inner=="Date"{return self.start_date_construct(module,argv);}
                if inner=="Number"{
                    if let Some(v)=argv.first().filter(|v|self.reflect_object(v)){
                        return self.reflect_key_lookup(module,"R57Numeric:new:Number".into(),vec![Value::Undefined,v.clone()],0);
                    }
                    let BuiltinOutcome::Direct(n)=self.call_builtin(module,"Number",Value::Undefined,argv)? else{return Err("InternalError: primitive Number conversion suspended".into());};
                    return Ok(BuiltinOutcome::Direct(self.vm_wrap_primitive(n)?));
                }
                if inner=="String"{
                    if let Some(argument)=argv.first(){
                        if matches!(argument,Value::Symbol(_)){
                            return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                                "TypeError","new String cannot wrap Symbol via ToString")?));
                        }
                        if self.reflect_object(argument){
                            return self.reflect_callback(module,
                                ReflectContinuation::StringConstruct,
                                Value::BuiltinMethod{receiver:Box::new(Value::Null),
                                    method:"TemplateToString".into()},
                                Value::Undefined,vec![argument.clone()]);
                        }
                    }
                }
                if matches!(inner,"Map"|"Set"|"WeakMap"|"WeakSet"){
                    return self.vm_collection_ctor_start(module,inner,argv);
                }
                if inner=="SuppressedError"{
                    return self.vm_suppressed_construct_guest(module,argv,None);
                }
                if crate::vm::helpers::is_error_ctor(inner){
                    return self.error_ctor_start(module,inner,argv,None);
                }
                return Ok(BuiltinOutcome::Direct(
                    self.vm_construct_builtin(inner, &argv)?,
                ));
            }
            // --- Global function objects (ES §19.2) ---
            "isNaN" => {
                let v = argv.first().cloned().unwrap_or(Value::Undefined);
                let n = crate::vm::helpers::as_f64(&v)?;
                Ok(BuiltinOutcome::Direct(Value::Bool(n.is_nan())))
            }
            "isFinite" => {
                let v = argv.first().cloned().unwrap_or(Value::Undefined);
                let n = crate::vm::helpers::as_f64(&v)?;
                Ok(BuiltinOutcome::Direct(Value::Bool(n.is_finite())))
            }
            "parseInt" | "parseFloat" => {
                let input=argv.first().cloned().unwrap_or(Value::Undefined);
                if self.reflect_object(&input){
                    return self.reflect_callback(module,ReflectContinuation::ParseNumericString{method:method.into(),args:argv},
                        Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},Value::Undefined,vec![input]);
                }
                if method=="parseInt"&&argv.get(1).is_some_and(|v|self.reflect_object(v)){
                    let BuiltinOutcome::Direct(text)=self.vm_finish_string_value(input)? else{unreachable!()};
                    return self.parse_numeric_string_done(module,method.into(),argv,text);
                }
                match self.vm_parse_numeric_prefix(method,&argv){
                    Ok(v)=>Ok(BuiltinOutcome::Direct(v)),
                    Err(e)=>if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                        Ok(BuiltinOutcome::Raise(self.vm_make_error(kind,msg)?))
                    }else{Err(e)},
                }
            }
            "encodeURI" | "encodeURIComponent" | "decodeURI" | "decodeURIComponent" | "escape" | "unescape" => {
                let input=argv.first().cloned().unwrap_or(Value::Undefined);
                // ES §19.2 / B.2.1: the argument is ToString'd FIRST, and that
                // conversion is observable (`@@toPrimitive` / `toString` /
                // `valueOf`). A primitive is converted inline; an object parks
                // the conversion as a guest call and resumes into the string
                // algorithm, so no effect is replayed.
                if self.reflect_object(&input){
                    return self.reflect_callback(
                        module,
                        ReflectContinuation::UriStringText{method:method.to_string()},
                        Value::BuiltinMethod {
                            receiver: Box::new(Value::Null),
                            method: "TemplateToString".into(),
                        },
                        Value::Undefined, vec![input],
                    );
                }
                match self.vm_uri_string_builtin(method,input) {
                    Ok(v)=>Ok(BuiltinOutcome::Direct(v)),
                    Err(e) if e.starts_with("URIError: ")=>Ok(BuiltinOutcome::Raise(self.vm_make_error("URIError",&e[10..])?)),
                    Err(e) if e.starts_with("TypeError: ")=>Ok(BuiltinOutcome::Raise(self.vm_make_error("TypeError",&e[11..])?)),
                    Err(e)=>Err(e),
                }
            }
            method if method.starts_with("RE.get ")=>
                self.start_regexp_getter(module,receiver,&method[7..]),
            "RegExp.exec"=>Ok(BuiltinOutcome::Direct(
                self.vm_regexp_exec(receiver,argv.first().cloned().unwrap_or(Value::Undefined))?
            )),
            "RegExp.test"=>Ok(BuiltinOutcome::Direct(
                self.vm_regexp_test(receiver,argv.first().cloned().unwrap_or(Value::Undefined))?
            )),
            "RegExp.escape" => {
                match argv.first().and_then(Value::string_units) {
                    Some(u)=>Ok(BuiltinOutcome::Direct(Value::String(crate::runtime::regexp_protocol::regexp_escape(&u).into()))),
                    None=>Ok(BuiltinOutcome::Raise(self.vm_make_error("TypeError","RegExp.escape requires a string argument")?)),
                }
            }

            method if method.starts_with("Temporal.")
                && (
                    method.ends_with(".toString")
                    || method.ends_with(".toJSON")
                    || method.ends_with(".valueOf")
                    || method.ends_with(".add")
                    || method.ends_with(".subtract")
                    || method == "Temporal.Duration.round"
                    || method == "Temporal.Duration.total"
                ) =>
            {
                if method == "Temporal.Duration.round"
                    || method == "Temporal.Duration.total"
                {
                    Ok(BuiltinOutcome::Direct(
                        self.temporal_duration_round_total(
                            method.rsplit('.').next().unwrap(),
                            receiver,&argv
                        )?
                    ))
                } else {
                    Ok(BuiltinOutcome::Direct(
                        self.temporal_batch_method(
                            method,receiver,&argv
                        )?
                    ))
                }
            }

            method if method.starts_with("Temporal.") => {
                if let Some(tail) = method.strip_prefix("Temporal.") {
                    if let Some((name, operation)) = tail.rsplit_once('.') {
                        if matches!(
                            operation,
                            "from" | "compare" | "until" | "since" | "equals"
                        ) {
                            return Ok(BuiltinOutcome::Direct(
                                self.temporal_bridge_call(
                                    name, operation, receiver, &argv
                                )?
                            ));
                        }
                    }
                }

                Err(format!("TypeError: {method} requires new"))
            }

            "Iterator" | "new:Iterator" => Ok(BuiltinOutcome::Raise(self.vm_make_error("TypeError","Iterator is an abstract constructor")?)),
            "IteratorProto.identity" | "AsyncIteratorProto.identity" => Ok(BuiltinOutcome::Direct(receiver)),
            "Map.get [Symbol.species]"|"Set.get [Symbol.species]"|
            "Array.get [Symbol.species]"|"ArrayBuffer.get [Symbol.species]"|
            "RegExp.get [Symbol.species]"|"TypedArray.get [Symbol.species]"|
            "Promise.get [Symbol.species]" =>
                Ok(BuiltinOutcome::Direct(receiver)),
            "IteratorProto.get constructor" => Ok(BuiltinOutcome::Direct(Value::BuiltinMethod{
                receiver:Box::new(Value::Null),method:"Iterator".into()
            })),
            "IteratorProto.get [Symbol.toStringTag]" =>
                Ok(BuiltinOutcome::Direct(Value::String("Iterator".into()))),
            "IteratorProto.set constructor"|"IteratorProto.set [Symbol.toStringTag]" =>{
                if !self.reflect_object(&receiver){
                    return Err("TypeError: Iterator intrinsic setter called on non-object".into());
                }
                let home=Value::Object(self.builtin_proto_for("Iterator"));
                if receiver==home{
                    return Err("TypeError: Iterator intrinsic prototype property is read only".into());
                }
                let key=if method.ends_with("constructor"){
                    Value::String("constructor".into())
                }else{
                    Value::Symbol(crate::runtime::symbol::well_known_symbol("toStringTag").unwrap())
                };
                self.vm_set_prop(receiver,key,argv.first().cloned().unwrap_or(Value::Undefined))?;
                Ok(BuiltinOutcome::Direct(Value::Undefined))
            },
            "AsyncIteratorProto.[Symbol.asyncDispose]" => self.vm_async_dispose_start(receiver),
            "Iterator.from" => self.vm_iterator_from(module,argv.first().cloned().unwrap_or(Value::Undefined)),
            "Iterator.concat" => self.vm_iterator_concat_start(module,argv),
            "Iterator.zip" | "Iterator.zipKeyed" => self.vm_zip_start(module,argv,method=="Iterator.zipKeyed"),
            "Map.groupBy" => self.vm_map_group_by_start(module,argv),
            "Object.groupBy" => self.vm_object_group_by_start(module,argv),
            "Object.fromEntries" => self.vm_object_from_entries_start(module,argv),
            "Array.fromAsync" => self.vm_array_from_async_start(module,argv),
            m if m.starts_with("IteratorProto.") => self.vm_iterator_proto_call(module,receiver,&m["IteratorProto.".len()..],argv),
            m if m.starts_with("IteratorHelper.") => self.vm_iterator_helper_call(module,receiver,&m["IteratorHelper.".len()..]),
            m if m.starts_with("IteratorWrapper.") => self.vm_iterator_wrapper_call(module,receiver,&m["IteratorWrapper.".len()..]),
            "ArrayIterator.next" => {
                // A %TypedArray% iterator is an ARRAY iterator (its
                // [[Prototype]] is %ArrayIteratorPrototype%, see
                // `make_ta_iterator_array_proto`), so `next` resolves here
                // instead of on a TypedArray-specific prototype. The
                // detached/resize-aware TAIterator stepping keeps driving it.
                let o = match &receiver {
                    Value::Object(o) if matches!(shape_name_ref(self,*o),
                        Some("ArrayIterator")|Some("TAIterator")) => *o,
                    _=>return Err("TypeError: ArrayIterator.next requires Array Iterator internal slots".into()),
                };
                if shape_name_ref(self,o)==Some("TAIterator"){
                    return Ok(BuiltinOutcome::Direct(self.vm_ta_iterator_next(o)?));
                }
                Ok(BuiltinOutcome::Direct(self.vm_array_iterator_next(o)?))
            }
            "MapIterator.next" | "SetIterator.next" => {
                let brand=method.strip_suffix(".next").expect("iterator method");
                match receiver{
                    // ONE pass over the iterator record answers the brand test
                    // and performs the step (see `vm_collection_iterator_next`):
                    // no per-step `field_names` scan, no «kind» String clone,
                    // and a loop-private record recycles its result object.
                    Value::Object(o) => match self.vm_collection_iterator_next(o,brand) {
                        Some(step)=>Ok(BuiltinOutcome::Direct(step?)),
                        None=>Ok(BuiltinOutcome::Raise(self.vm_make_error("TypeError","incompatible collection iterator receiver")?)),
                    },
                    _=>Ok(BuiltinOutcome::Raise(self.vm_make_error("TypeError","incompatible collection iterator receiver")?)),
                }
            }
            m if ["MapProto.","SetProto.","WeakMapProto.","WeakSetProto."].iter().any(|p|m.starts_with(p)) => {
                let (prefix,meth)=m.split_once('.').expect("collection method prefix");
                let kind=prefix.strip_suffix("Proto").expect("collection prefix");
                if !matches!(&receiver,Value::Object(o) if self.collection_kind(*o)==Some(kind)){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error("TypeError","incompatible collection receiver")?));
                }
                if meth=="forEach" && matches!(kind,"Map"|"Set"){
                    let callback=argv.first().cloned().unwrap_or(Value::Undefined);
                    let callable=self.vm_promise_callable(&callback)
                        && !matches!(&callback,Value::BuiltinMethod{method,..} if crate::vm::ops_objects::builtin_fn_name(method).is_none());
                    if !callable{return Ok(BuiltinOutcome::Raise(self.vm_make_error("TypeError","collection callback not callable")?));}
                    return self.resume_collection_callback(module,crate::vm::ops_classes::CollectionCallback::ForEach{
                        receiver,callback,this_arg:argv.get(1).cloned().unwrap_or(Value::Undefined),cursor:0,
                    },Value::Undefined);
                }
                if meth=="getOrInsertComputed" && matches!(kind,"Map"|"WeakMap"){
                    let key=argv.first().cloned().unwrap_or(Value::Undefined);
                    let callback=argv.get(1).cloned().unwrap_or(Value::Undefined);
                    if kind=="WeakMap" && !self.can_be_held_weakly(&key){
                        return Ok(BuiltinOutcome::Raise(self.vm_make_error("TypeError","invalid weak map key")?));
                    }
                    if !self.vm_promise_callable(&callback) ||
                        matches!(&callback,Value::BuiltinMethod{method,..} if crate::vm::ops_objects::builtin_fn_name(method).is_none()){
                        return Ok(BuiltinOutcome::Raise(self.vm_make_error("TypeError","collection callback not callable")?));
                    }
                    return self.vm_collection_computed_insert(module,receiver,key,callback);
                }
                if kind=="Set"&&matches!(meth,
                    "union"|"intersection"|"difference"|"symmetricDifference"|
                    "isSubsetOf"|"isSupersetOf"|"isDisjointFrom"){
                    return self.vm_set_algebra_start(module,receiver,meth,
                        argv.first().cloned().unwrap_or(Value::Undefined));
                }
                let result=if meth=="get size" && matches!(kind,"Map"|"Set"){
                    self.collection_size_getter(m,&receiver)
                }else if matches!(kind,"Map"|"WeakMap"){self.vm_map_method(receiver,meth,&argv)}
                    else{self.vm_set_method(receiver,meth,&argv)};
                match result{
                    Ok(v)=>Ok(BuiltinOutcome::Direct(v)),
                    Err(e)=>if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                        Ok(BuiltinOutcome::Raise(self.vm_make_error(kind,msg)?))
                    }else{Err(e)},
                }
            }
            "TAIterator.next" => {
                let o = match &receiver {
                    Value::Object(o) => *o,
                    other => return Err(format!("TypeError: TAIterator.next on non-object: {other:?}")),
                };
                Ok(BuiltinOutcome::Direct(self.vm_ta_iterator_next(o)?))
            }
            "ArrayBuffer.isView"=>{
                // ES ArrayBuffer.isView: inspect internal [[ViewedArrayBuffer]]
                // branding; no ToObject, getters, user calls or proxy trap.
                // Proxy-wrapped views are not themselves TypedArray/DataView.
                let result=matches!(argv.first(),Some(Value::Object(o)) if
                    !self.vm_is_proxy(&Value::Object(*o)) &&
                    self.heap.get_shape(self.heap.get(*o).shape_id).is_some_and(|sh|
                        (sh.name=="DataView" && self.heap.get(*o).fields.len()>=3)
                        || crate::vm::helpers::is_typed_array_name(&sh.name)));
                Ok(BuiltinOutcome::Direct(Value::Bool(result)))
            }
            "ArrayBuffer.transfer"|"ArrayBuffer.transferToFixedLength"|"ArrayBuffer.transferToImmutable"|"ArrayBuffer.resize"|"SharedArrayBuffer.grow"=>self.start_buffer_method(module,receiver,method,argv),
            "ArrayBuffer.slice" => self.start_buffer_slice(module,receiver,argv),
            "SharedArrayBuffer.slice" => self.start_shared_buffer_slice(module,receiver,argv),
            "ArrayBuffer.sliceToImmutable" => self.start_buffer_immutable(module,receiver,argv),
            m if m.starts_with("DataView.") => self.start_dataview_method(module,receiver,&m["DataView.".len()..],argv),
            "$262.detachArrayBuffer" => Ok(BuiltinOutcome::Direct(self.vm_host_detach_buffer(argv.first().cloned().unwrap_or(Value::Undefined))?)),
            "TA.map"|"TA.filter"|"TA.forEach"|"TA.some"|"TA.every"|"TA.find"|"TA.findIndex"|"TA.findLast"|"TA.findLastIndex"|"TA.reduce"|"TA.reduceRight"=>{
                use crate::vm::ops_arrays::ArrayPredicate as P;
                let mode=match method{
                    "TA.some"=>P::Some,"TA.every"=>P::Every,"TA.find"=>P::Find,"TA.findIndex"=>P::FindIndex,
                    "TA.findLast"=>P::FindLast,"TA.findLastIndex"=>P::FindLastIndex,"TA.reduce"=>P::Reduce,
                    "TA.reduceRight"=>P::ReduceRight,"TA.map"=>P::Map,"TA.filter"=>P::Filter,_=>P::ForEach};
                self.start_typed_callback(module,receiver,mode,argv)
            }
            "Uint8Array.fromBase64"|"Uint8Array.fromHex"|"Uint8Proto.toBase64"|"Uint8Proto.toHex"|"Uint8Proto.setFromBase64"|"Uint8Proto.setFromHex"=>
                self.start_uint8_encoding(module,receiver,method.rsplit('.').next().ok_or("invalid encoding method")?,argv),
            "TA.join"=>self.start_typed_join(module,receiver,argv),
            "TA.toLocaleString"=>self.vm_typed_locale_start(module,receiver,argv),
            "TA.from"|"TA.of"=>self.start_typed_static(module,receiver,&method[3..],argv),
            "TA.sort"|"TA.toSorted"=>self.start_typed_sort(module,receiver,&method[3..],argv),
            "TA.set"=>self.start_typed_set(module,receiver,argv),
            "TA.reverse"|"TA.fill"|"TA.copyWithin"|"TA.at"|"TA.slice"|"TA.subarray"|"TA.includes"|"TA.indexOf"|"TA.lastIndexOf"|"TA.with"|"TA.toReversed"=>self.start_typed_mutation(module,receiver,&method[3..],argv),
            "TA.values" | "TA.keys" | "TA.entries" => {
                // ES §23.2.3.30/31/32: CreateArrayIterator(O, kind) — the
                // iterator's [[Prototype]] is %ArrayIteratorPrototype%.
                Ok(BuiltinOutcome::Direct(
                    self.make_ta_iterator_array_proto(receiver,&method[3..])?))
            }
            // `Object.prototype.toString` — "[object Tag]" from the ES brand table
            // (TypedArray names, Array, Promise, …), else "[object Object]".
            // The VM's internal shape name is NOT the brand: a plain object
            // whose shape transitioned (`Object+valueOf`) is still "Object".
            "ObjectProto.toString" => {
                // ES Object.prototype.toString: IsArray runs BEFORE reading
                // @@toStringTag. This matters for nested and revoked Proxies,
                // and for revocation *during* the observable Get trap.
                // BigInt primitive values use heap-backed digit storage,
                // but they are still primitives for Object.prototype.toString.
                // Its fallback brand is Object; the public BigInt brand comes
                // from an OBSERVABLE inherited @@toStringTag lookup.
                let bigint_primitive =
                    crate::vm::helpers::bigint_digits(&self.heap,&receiver).is_some();
                let tag = match &receiver {
                    Value::Object(_) if bigint_primitive => "Object".to_string(),
                    Value::Object(o) if self.vm_is_proxy(&receiver) => {
                        if self.splice_is_array(&receiver)? {
                            "Array".to_string()
                        } else if self.reflect_callable(&receiver) {
                            "Function".to_string()
                        } else {
                            "Object".to_string()
                        }
                    }
                    Value::Object(o) if self.vm_is_function_prototype(*o) => "Function".to_string(),
                    Value::Object(o) if self.reflect_callable(&receiver) => "Function".to_string(),
                    Value::Object(o) => crate::vm::helpers::shape_name_of(&self.heap,*o)
                        .map(|sn| match sn.as_str(){
                            "StringObj"=>"String".to_string(),
                            "NumberObj"|"NumberPrototype"=>"Number".to_string(),
                            "BooleanObj"=>"Boolean".to_string(),
                            "BigIntObj"=>"Object".to_string(),
                            // Collection and symbol display names are
                            // inherited @@toStringTag properties.  Their
                            // intrinsic fallback is Object if a user deletes
                            // the tag or changes it to a non-string.
                            "SymbolObj" | "Map" | "Set" | "WeakMap" | "WeakSet" | "Promise"
                            | "Generator" | "AsyncGenerator" =>
                                // Generator's displayed brand is an inherited
                                // @@toStringTag. A non-string own getter must
                                // fall back to Object, not the heap shape.
                                "Object".to_string(),
                            _=>crate::vm::helpers::builtin_tag(&sn),
                        })
                        .unwrap_or_else(||"Object".to_string()),
                    Value::String(_)|Value::Utf16String(_) => "String".to_string(),
                    Value::Int(_) | Value::Float(_) | Value::Number(_) => "Number".to_string(),
                    Value::Bool(_) => "Boolean".to_string(),
                    // Symbol is tagged by Symbol.prototype@@toStringTag;
                    // removing that inherited property falls back to Object.
                    Value::Symbol(_) => "Object".to_string(),
                    Value::Null => "Null".to_string(),
                    Value::Undefined => "Undefined".to_string(),
                    Value::Closure { .. } | Value::BuiltinMethod { .. } => "Function".to_string(),
                    Value::TdzSentinel => "Undefined".to_string(),
                };
                if matches!(receiver,Value::Null|Value::Undefined){
                    // Null and undefined uniquely return before @@toStringTag.
                    // BigInt primitives continue to the observable Get below.
                    return Ok(BuiltinOutcome::Direct(
                        Value::String(format!("[object {tag}]").into())
                    ));
                }
                // Even primitives are boxed for Get(O, @@toStringTag); their
                // shared wrapper prototype may have a user-defined string
                // tag or a getter. Forward the raw primitive as the receiver
                // so callback strict-this semantics are observable.
                let source=match &receiver {
                    Value::Object(_) if bigint_primitive =>
                        Value::Object(self.builtin_proto_for("BigInt")),
                    Value::String(_)|Value::Utf16String(_)=>
                        Value::Object(self.builtin_proto_for("String")),
                    Value::Int(_)|Value::Float(_)|Value::Number(_)=>
                        Value::Object(self.builtin_proto_for("Number")),
                    Value::Bool(_)=>Value::Object(self.builtin_proto_for("Boolean")),
                    Value::Symbol(_)=>Value::Object(self.builtin_proto_for("Symbol")),
                    _=>receiver.clone(),
                };
                let key=Value::Symbol(
                    crate::runtime::symbol::well_known_symbol("toStringTag")
                        .ok_or("missing toStringTag symbol")?
                );
                self.reflect_suboperation(
                    module,ReflectContinuation::ToStringTag{fallback:tag},
                    "Reflect.get",vec![source,key,receiver],
                )
            }
            // Object.prototype.toLocaleString delegates to the receiver's
            // observable toString property, using the original receiver as
            // `this`. Reflect.get preserves proxy traps, inherited getters
            // and suspension without speculative re-evaluation.
            "ObjectProto.__proto__get" => {
                if matches!(receiver,Value::Null|Value::Undefined){
                    return Err("TypeError: __proto__ getter receiver nullish".into());
                }
                let obj=if self.reflect_object(&receiver){receiver}
                    else{self.vm_wrap_primitive(receiver)?};
                self.vm_reflect_call(module,"Reflect.getPrototypeOf",&[obj])
            }
            "ObjectProto.__proto__set" => {
                if matches!(receiver,Value::Null|Value::Undefined){
                    return Err("TypeError: __proto__ setter receiver nullish".into());
                }
                let proto=argv.first().cloned().unwrap_or(Value::Undefined);
                if !matches!(proto,Value::Null) && !self.reflect_object(&proto){
                    return Ok(BuiltinOutcome::Direct(Value::Undefined));
                }
                if !self.reflect_object(&receiver){
                    return Ok(BuiltinOutcome::Direct(Value::Undefined));
                }
                self.reflect_suboperation(
                    module,ReflectContinuation::LegacyProtoSetter,
                    "Reflect.setPrototypeOf",vec![receiver,proto],
                )
            }
            "ObjectProto.__defineGetter__" | "ObjectProto.__defineSetter__" => {
                if matches!(receiver,Value::Null|Value::Undefined){
                    return Err("TypeError: legacy accessor receiver is nullish".into());
                }
                let accessor=argv.get(1).cloned().unwrap_or(Value::Undefined);
                if !self.reflect_callable(&accessor){
                    return Err("TypeError: legacy accessor must be callable".into());
                }
                let obj=if self.reflect_object(&receiver){
                    receiver
                }else{
                    self.vm_wrap_primitive(receiver)?
                };
                let desc=self.vm_new_object()?;
                let field=if method.ends_with("Getter__"){"get"}else{"set"};
                self.vm_set_prop(desc.clone(),Value::String(field.into()),accessor)?;
                self.vm_set_prop(desc.clone(),Value::String("enumerable".into()),Value::Bool(true))?;
                self.vm_set_prop(desc.clone(),Value::String("configurable".into()),Value::Bool(true))?;
                let key=argv.first().cloned().unwrap_or(Value::Undefined);
                self.reflect_suboperation(
                    module,ReflectContinuation::LegacyDefine,
                    "Reflect.defineProperty",vec![obj,key,desc],
                )
            }
            "ObjectProto.__lookupGetter__" | "ObjectProto.__lookupSetter__" => {
                if matches!(receiver,Value::Null|Value::Undefined){
                    return Err("TypeError: legacy accessor receiver is nullish".into());
                }
                let obj=if self.reflect_object(&receiver){
                    receiver
                }else{
                    self.vm_wrap_primitive(receiver)?
                };
                let key=argv.first().cloned().unwrap_or(Value::Undefined);
                let getter=method.ends_with("Getter__");
                let state=LegacyLookupState{target:obj.clone(),key:key.clone(),getter,depth:0};
                self.reflect_suboperation(
                    module,ReflectContinuation::LegacyLookupDescriptor(state),
                    "Reflect.getOwnPropertyDescriptor",vec![obj,key],
                )
            }
            "Array.toLocaleString" => self.vm_array_locale_start(module,receiver,argv),
            "ObjectProto.toLocaleString" => {
                if matches!(receiver, Value::Null | Value::Undefined) {
                    return Err("TypeError: Cannot convert null or undefined to object".into());
                }
                let key = Value::String("toString".into());
                if self.reflect_object(&receiver) {
                    return self.reflect_suboperation(
                        module, ReflectContinuation::ToLocaleStringCall { receiver: receiver.clone() },
                        "Reflect.get", vec![receiver, key],
                    );
                }
                // ToObject(primitive) inherits the appropriate primitive
                // wrapper prototype. Read that REAL prototype, not the old
                // virtual `primitive.toString` shortcut: guest overrides and
                // accessors must remain observable with primitive `this`.
                let primitive_proto=match &receiver {
                    Value::String(_) | Value::Utf16String(_) => "String",
                    Value::Bool(_) => "Boolean",
                    Value::Int(_) | Value::Float(_) | Value::Number(_) => "Number",
                    Value::Symbol(_) => "Symbol",
                    _ => return Err("TypeError: invalid toLocaleString receiver".into()),
                };
                let source=Value::Object(self.builtin_proto_for(primitive_proto));
                self.reflect_suboperation(
                    module, ReflectContinuation::ToLocaleStringCall { receiver: receiver.clone() },
                    "Reflect.get", vec![source, key, receiver],
                )
            }
            // OrdinaryHasInstance exposed as Function.prototype[@@hasInstance].
            // This intrinsic must return false for non-callable receivers; it
            // differs from the instanceof operator, which would throw on a
            // non-callable RHS. For a bound function the target supplies
            // OrdinaryHasInstance's actual prototype chain.
            m if m.starts_with("AB.get ")||m.starts_with("SAB.get ")||m.starts_with("DV.get ") => {
                let Value::Object(o)=receiver else {
                    return Err("TypeError: incompatible buffer getter receiver".into());
                };
                if let Some(name)=m.strip_prefix("DV.get "){
                    if crate::vm::helpers::shape_name_of(&self.heap,o).as_deref()!=Some("DataView"){
                        return Err("TypeError: incompatible DataView getter receiver".into());
                    }
                    let key=crate::vm::helpers::PropKey::Name(name.into());
                    let value=self.vm_buffer_property(o,&key)?
                        .ok_or("TypeError: invalid DataView internal slot")?;
                    return Ok(BuiltinOutcome::Direct(value));
                }
                let shared=m.starts_with("SAB.get ");
                let name=m.strip_prefix(if shared{"SAB.get "}else{"AB.get "})
                    .ok_or("internal: invalid buffer getter dispatch")?;
                let b=self.buffers.get(o.0).ok_or("TypeError: invalid buffer internal slot")?;
                if b.shared.is_some()!=shared {
                    return Err("TypeError: incompatible ArrayBuffer getter receiver".into());
                }
                let value=match name{
                    "byteLength"=>Value::Number(self.buffers.byte_len(o.0) as f64),
                    "maxByteLength"=>Value::Number(
                        if b.detached{0}else{b.max_byte_length
                            .unwrap_or_else(||self.buffers.byte_len(o.0))} as f64),
                    "resizable" if !shared=>Value::Bool(b.max_byte_length.is_some()),
                    "growable" if shared=>Value::Bool(b.max_byte_length.is_some()),
                    "detached" if !shared=>Value::Bool(b.detached),
                    "immutable" if !shared=>Value::Bool(b.immutable),
                    _=>return Err("TypeError: unknown buffer getter".into()),
                };
                Ok(BuiltinOutcome::Direct(value))
            }
            m if m.starts_with("TA.get ") => {
                let name=&m["TA.get ".len()..];
                // The @@toStringTag getter is deliberately soft-branded:
                // nonobjects and ordinary objects answer undefined.
                if name=="[Symbol.toStringTag]"{
                    let label=match &receiver {
                        Value::Object(o)=>crate::vm::helpers::shape_name_of(&self.heap,*o)
                            .filter(|s|crate::vm::helpers::is_typed_array_name(s)),
                        _=>None,
                    };
                    return Ok(BuiltinOutcome::Direct(label.map_or(Value::Undefined,|s| Value::String(s.into()))));
                }
                let Value::Object(o)=receiver else{
                    return Err("TypeError: incompatible TypedArray getter receiver".into());
                };
                let sn=crate::vm::helpers::shape_name_of(&self.heap,o)
                    .filter(|s|crate::vm::helpers::is_typed_array_name(s))
                    .ok_or("TypeError: incompatible TypedArray getter receiver")?;
                let result=match name{
                    "buffer"=>Value::Object(self.ta_view(o)
                        .ok_or("TypeError: missing TypedArray internal buffer")?.0),
                    "length"=>Value::Int(self.ta_length(o) as i32),
                    "byteLength"=>Value::Number((self.ta_length(o)
                        *crate::vm::helpers::typed_array_bpe(&sn)) as f64),
                    "byteOffset"=>{
                        let (b,off,len)=self.ta_view(o)
                            .ok_or("TypeError: missing TypedArray internal buffer")?;
                        let offset=if self.buffers.view_length(
                            b.0,off,len.unwrap_or(0),
                            crate::vm::helpers::typed_array_bpe(&sn),len.is_none()
                        ).is_some(){off}else{0};
                        Value::Number(offset as f64)
                    }
                    _=>return Err("TypeError: unknown TypedArray getter".into()),
                };
                Ok(BuiltinOutcome::Direct(result))
            }
            "FunctionProto.hasInstance" => {
                let left=argv.first().cloned().unwrap_or(Value::Undefined);
                if !self.reflect_callable(&receiver) &&
                   !matches!(&receiver,Value::Object(o) if self.vm_is_function_prototype(*o)){
                    return Ok(BuiltinOutcome::Direct(Value::Bool(false)));
                }
                let mut rhs=receiver;
                for _ in 0..64 {
                    let Value::Object(o)=&rhs else {break};
                    if !crate::vm::helpers::has_bound_function_fields(&self.heap,*o){break;}
                    let target=crate::vm::helpers::heap_get(&self.heap,*o)?
                        .fields.first().cloned().ok_or("missing bound target")?;
                    rhs=target;
                }
                if !self.reflect_callable(&rhs) &&
                   !matches!(&rhs,Value::Object(o) if self.vm_is_function_prototype(*o)){
                    return Ok(BuiltinOutcome::Direct(Value::Bool(false)));
                }
                // A Proxy left-hand object requires observable [[GetPrototypeOf]]
                // dispatch; the ordinary walk is not allowed to bypass traps.
                if self.vm_is_proxy(&left) {
                    return Err("VM continuation required for @@hasInstance Proxy prototype".into());
                }
                Ok(BuiltinOutcome::Direct(Value::Bool(self.vm_instance_of(left,rhs)?)))
            }
            // `Function.prototype.call(thisArg, ...args)` — dispatch the
            // receiver function with the given this/args. The receiver may be
            // a builtin method value, a closure, or a bound function.
            "FunctionProto.call" => {
                let this_arg = argv.first().cloned().unwrap_or(Value::Undefined);
                let rest = argv.get(1..).unwrap_or(&[]).to_vec();
                self.call_function_value(module, receiver, this_arg, rest)
            }
            "FunctionProto.apply" => {
                if !self.reflect_callable(&receiver) {
                    return Err("TypeError: Function.prototype.apply target is not callable".into());
                }
                let this_arg = argv.first().cloned().unwrap_or(Value::Undefined);
                let list = argv.get(1).cloned().unwrap_or(Value::Undefined);
                if matches!(list, Value::Null | Value::Undefined) {
                    return self.call_function_value(module, receiver, this_arg, Vec::new());
                }
                if !self.reflect_object(&list) {
                    return Err("TypeError: Function.prototype.apply arguments list must be an object".into());
                }
                // Reuse the rooted, suspension-aware CreateListFromArrayLike
                // path already used by Reflect.apply. No spread/iterator
                // semantics: length and each index are read once in order.
                self.reflect_args_start(module, ReflectArgs {
                    target: receiver, receiver: this_arg, source: list,
                    construct: false, own_keys: false, length: 0, values: Vec::new(),
                })
            }
            // `Function.prototype.bind(thisArg, ...boundArgs)` → a
            // BoundFunction object: fields [«target», «this», «args»].
            // Calls to it dispatch through the target with the bound
            // this/args (see `Interpreter::unwrap_bound`).
            "FunctionProto.bind" => {
                let callable = matches!(&receiver, Value::BuiltinMethod { .. } | Value::Closure { .. })
                    || matches!(&receiver, Value::Object(o) if crate::vm::helpers::is_closure(&self.heap, *o))
                    || matches!(&receiver, Value::Object(o) if crate::vm::helpers::has_bound_function_fields(&self.heap, *o))
                    // A class object is callable-as-constructor, so
                    // `class C {}; C.bind(...)` is legal (test262
                    // `class/subclass/binding.js`).
                    || matches!(&receiver, Value::Object(o) if self.vm_is_callable_object(*o));
                if !callable {
                    return Err(format!(
                        "TypeError: Function.prototype.bind target is not callable: {receiver:?}"
                    ));
                }
                let bound_this = argv.first().cloned().unwrap_or(Value::Undefined);
                let bound_args =
                    self.vm_array_from_values(argv.get(1..).unwrap_or(&[]).to_vec())?;
                let shape = self.heap.create_shape(
                    "BoundFunction".into(),
                    vec!["«target»".into(), "«this»".into(), "«args»".into()],
                    vec![crate::vm::helpers::dynamic_field_type(); 3],
                    0,
                    crate::vm::helpers::object_elem_kind(),
                );
                let obj = self.heap.allocate(shape, 3);
                {
                    let h = crate::vm::helpers::heap_get_mut(&mut self.heap, obj)?;
                    h.fields[0] = receiver.clone();
                    h.fields[1] = bound_this;
                    h.fields[2] = bound_args;
                }
                // BoundFunctionCreate preserves the target's prototype. In
                // particular, ordinary bound functions inherit call/apply/bind
                // after name and length cause shape transitions.
                let parent = match &receiver {
                    Value::Object(target) => crate::vm::helpers::proto_of(heap_get(&self.heap, *target)?),
                    _ => Some(self.builtin_proto_for("Function")),
                };
                crate::vm::helpers::set_proto_link(heap_get_mut(&mut self.heap, obj)?, parent);
                // Set the bound function's name: "bound " + target function's name
                let target_name = match &receiver {
                    Value::Object(o) => {
                        self.vm_get_prop(Value::Object(*o), Value::String("name".into()))?
                    }
                    Value::Closure { .. } => {
                        // For direct closure values, we don't have a name property easily accessible
                        Value::String("".into())
                    }
                    Value::BuiltinMethod { .. } => {
                        Value::String("".into())
                    }
                    _ => Value::String("".into()),
                };
                let bound_name = match target_name {
                    Value::String(s) if !s.is_empty() => Value::String(format!("bound {}", s).into()),
                    _ => Value::String("bound ".into()),
                };
                self.set_prop_object(obj, &PropKey::Name("name".to_string()), bound_name)?;
                // Bound functions: `name`/`length` are non-writable,
                // non-enumerable, configurable (spec FunctionInitialize).
                self.property_attrs.insert((obj.0, "name".to_string()), (false, false, true));
                // SetFunctionLength: target's *own* `length` is consulted.
                // An inherited `length` on a function with the own property
                // deleted must be ignored. Conversion uses ToIntegerOrInfinity
                // only if the own value is already a Number; strings, boxed
                // numbers, symbols, etc. default to zero without coercion.
                // Keep IEEE-754 doubles to preserve up to 2^53-1, fractions,
                // +Infinity and -0; saturating a `usize` and narrowing to i32
                // discarded 2^31 and larger lengths, even on 64-bit targets.
                let own_length=self.vm_has_own_prop(receiver.clone(),Value::String("length".into()))?;
                let target_len=if own_length {
                    match self.vm_get_prop(receiver.clone(),Value::String("length".into()))? {
                        Value::Int(i)=>i as f64,
                        Value::Float(f)|Value::Number(f)=>f,
                        _=>0.0,
                    }
                } else {0.0};
                let bound_args_len=argv.len().saturating_sub(1) as f64;
                let bound_length=if target_len.is_nan()||target_len<=0.0 {0.0}
                    else if target_len.is_infinite(){f64::INFINITY}
                    else {(target_len.trunc()-bound_args_len).max(0.0)};
                let bound_value=if bound_length<=i32::MAX as f64 {
                    Value::Int(bound_length as i32)
                }else{Value::Number(bound_length)};
                self.set_prop_object(obj,&PropKey::Name("length".to_string()),bound_value)?;
                self.property_attrs
                    .insert((obj.0, "length".to_string()), (false, false, true));
                Ok(BuiltinOutcome::Direct(Value::Object(obj)))
            }
            // Function.prototype.toString is deliberately non-generic:
            // primitives and ordinary objects lack [[Call]]. The unique
            // callable %Function.prototype% itself has a heap object shape
            // rather than FLAG_CLOSURE, so recognize it via the existing
            // callable-object test as well as the VM callable fast path.
            "FunctionProto.toString" => {
                // A Proxy is callable only when its *target* is callable.
                // vm_is_callable_object intentionally treats any Proxy as a
                // potential function for other reflective probes, so using
                // it here incorrectly accepts new Proxy({},{}). The only
                // callable non-closure intrinsic not recognized by the
                // strict callable predicate is %Function.prototype% itself.
                if !self.reflect_callable(&receiver) && !matches!(&receiver,
                    Value::Object(o) if self.vm_is_function_prototype(*o)) {
                    return Err("TypeError: Function.prototype.toString requires callable this".into());
                }
                Ok(BuiltinOutcome::Direct(Value::String("function () { [native code] }".to_string().into())))
            }
            // Object.hasOwn(ToObject(O), ToPropertyKey(P)). For objects, the
            // suspended Reflect machinery preserves Proxy [[GetOwnProperty]],
            // computed-property coercion, and callback continuations. Primitive
            // targets use the ordinary string-exotic/boxed descriptor path.
            "Object.hasOwn" => {
                let object = argv.first().cloned().unwrap_or(Value::Undefined);
                if matches!(object, Value::Null | Value::Undefined) {
                    return Err("TypeError: Cannot convert null or undefined to object".into());
                }
                let key = argv.get(1).cloned().unwrap_or(Value::Undefined);
                if self.reflect_object(&object) {
                    return self.reflect_suboperation(
                        module,
                        ReflectContinuation::ProxyOwnCheck { enumerable: false },
                        "Reflect.getOwnPropertyDescriptor",
                        vec![object, key],
                    );
                }
                Ok(BuiltinOutcome::Direct(Value::Bool(self.vm_has_own_prop(object, key)?)))
            }
            // `Object.prototype.hasOwnProperty(key)` — own-property check.
            "ObjectProto.hasOwnProperty" => {
                let key = argv.first().cloned().unwrap_or(Value::Undefined);
                if self.vm_is_proxy(&receiver) || self.reflect_object(&key) {
                    let obj=if self.reflect_object(&receiver){receiver}
                        else{self.vm_wrap_primitive(receiver)?};
                    return self.reflect_suboperation(
                        module,ReflectContinuation::ProxyOwnCheck{enumerable:false},
                        "Reflect.getOwnPropertyDescriptor",vec![obj,key],
                    );
                }

                Ok(BuiltinOutcome::Direct(Value::Bool(
                    self.vm_has_own_prop(receiver, key)?,
                )))
            }
            // `Object.prototype.propertyIsEnumerable(key)` — own + enumerable.
            "ObjectProto.propertyIsEnumerable" => {
                let key = argv.first().cloned().unwrap_or(Value::Undefined);
                if self.vm_is_proxy(&receiver) || self.reflect_object(&key) {
                    let obj=if self.reflect_object(&receiver){receiver}
                        else{self.vm_wrap_primitive(receiver)?};
                    return self.reflect_suboperation(
                        module,ReflectContinuation::ProxyOwnCheck{enumerable:true},
                        "Reflect.getOwnPropertyDescriptor",vec![obj,key],
                    );
                }

                let own = self.vm_has_own_prop(receiver.clone(), key.clone())?;
                let en = own && self.vm_prop_is_enumerable(receiver, key)?;
                Ok(BuiltinOutcome::Direct(Value::Bool(en)))
            }
            // `Object.prototype.isPrototypeOf(v)` — walk v's proto chain.
            // Observe user/proxy GetPrototypeOf traps at each hop. All
            // references are rooted across suspension and collection.
            "ObjectProto.isPrototypeOf" => {
                let value=argv.first().cloned().unwrap_or(Value::Undefined);
                if !self.reflect_object(&value){
                    return Ok(BuiltinOutcome::Direct(Value::Bool(false)));
                }
                if matches!(receiver,Value::Null|Value::Undefined){
                    return Err("TypeError: isPrototypeOf receiver nullish".into());
                }
                let candidate=if self.reflect_object(&receiver){receiver}
                    else{self.vm_wrap_primitive(receiver)?};
                self.reflect_suboperation(
                    module,ReflectContinuation::ProtoWalk{candidate,depth:0},
                    "Reflect.getPrototypeOf",vec![value],
                )
            }
            "ObjectProto.valueOf" => {
                if matches!(receiver,Value::Null|Value::Undefined){
                    return Err("TypeError: Object.prototype.valueOf receiver nullish".into());
                }
                let obj=if self.reflect_object(&receiver){receiver}
                    else{self.vm_wrap_primitive(receiver)?};
                Ok(BuiltinOutcome::Direct(obj))
            },
            // `Array.prototype.join(sep)` — elements rendered, null/undefined
            // → "", joined with sep (default ",").
            "Array.join" => {
                // Preserve the existing dense primitive-only fast path;
                // other receivers require observable Get/ToString callbacks.
                let fast=match &receiver{
                    Value::Object(o)=>{
                        let plain=crate::vm::helpers::heap_get(&self.heap,*o)?;
                        crate::vm::helpers::is_array(&self.heap,*o)
                        &&self.heap.array_length_override(*o).is_none()
                        &&!crate::runtime::object::has_indexed_descriptors(plain)
                        &&plain.fields.iter().all(|v|matches!(
                            v,Value::String(_)|Value::Int(_)|Value::Number(_)|Value::Float(_)
                            |Value::Bool(_)|Value::Undefined|Value::Null
                        ))
                        &&argv.first().map_or(true,|v|matches!(v,
                            Value::String(_)|Value::Int(_)|Value::Number(_)|Value::Float(_)
                            |Value::Bool(_)|Value::Undefined|Value::Null))
                    },
                    _=>false,
                };
                if !fast{return self.start_array_join(module,receiver,argv);}
                let sep = match argv.first() {
                    Some(Value::Undefined) | None => ",".to_string(),
                    Some(s) => crate::vm::helpers::render(s),
                };
                // The original fast-path proof above already establishes an
                // ordinary own-data Array, with a primitive separator that
                // cannot invoke guest code. Avoid creating one Rust String
                // per indexed element followed by a second join allocation.
                // The helper preserves the original direct path's support
                // for large outputs and declines any surprising receiver
                // state; the canonical continuation
                // handles those without skipping observable callbacks.
                let len=match &receiver {
                    Value::Object(o)=>crate::vm::helpers::heap_get(&self.heap,*o)?.fields.len(),
                    _=>return self.start_array_join(module,receiver,argv),
                };
                let sep_units:Vec<u16>=sep.encode_utf16().collect();
                if let Some(result)=self.vm_join_packed_primitive(
                    &receiver,len,&sep_units
                ){
                    Ok(BuiltinOutcome::Direct(result?))
                }else{
                    self.start_array_join(module,receiver,argv)
                }
            }
            // Both Array and TypedArray share the generic toString builtin.
            "Array.toString" => self.start_array_to_string(module,receiver),
            // `Number.prototype.toString()` — for primitive numbers.
            // Number.prototype.toString(radix): preserve the optimized
            // decimal fast path, but honor ToIntegerOrInfinity and bases 2-36.
            // ECMA-402 Number/BigInt.prototype.toLocaleString invokes the
            // home realm's intrinsic %Intl.NumberFormat%, not a user-replaced
            // Intl.NumberFormat property. The ICU4X formatter stays inside
            // the canonical register VM and uses its normal option reads.
            "Number.toLocaleString"|"BigInt.toLocaleString" => {
                let primitive=if method=="Number.toLocaleString" {
                    let value=self.vm_primitive_wrapper_value(&receiver);
                    if !matches!(value,Value::Int(_)|Value::Float(_)|Value::Number(_)){
                        return Err("TypeError: Number.prototype.toLocaleString incompatible receiver".into());
                    }
                    value
                }else{
                    let unboxed=self.vm_primitive_wrapper_value(&receiver);
                    if crate::vm::helpers::bigint_digits(&self.heap,&unboxed).is_none(){
                        return Err("TypeError: BigInt.prototype.toLocaleString incompatible receiver".into());
                    }
                    unboxed
                };
                let nf=self.intl_number_construct(&argv)?;
                Ok(BuiltinOutcome::Direct(self.intl_number_method(
                    "Intl.NumberFormat.boundFormat",nf,&[primitive])?))
            }
            "BigInt.valueOf" => {
                let unboxed=self.vm_primitive_wrapper_value(&receiver);
                if crate::vm::helpers::bigint_digits(&self.heap,&unboxed).is_none(){
                    return Err("TypeError: BigInt.prototype.valueOf incompatible receiver".into());
                }
                Ok(BuiltinOutcome::Direct(unboxed))
            }
            "BigInt.toString" => {
                let unboxed=self.vm_primitive_wrapper_value(&receiver);
                let digits=crate::vm::helpers::bigint_digits(&self.heap,&unboxed)
                    .ok_or("TypeError: BigInt.prototype.toString incompatible receiver")?;
                let radix=match argv.first(){
                    None|Some(Value::Undefined)=>10,
                    Some(v)=>{
                        let n=crate::vm::helpers::to_number(v)?;
                        if n.is_nan(){0}else{n.trunc() as i32}
                    }
                };
                if !(2..=36).contains(&radix){
                    return Err("RangeError: invalid BigInt radix".into());
                }
                let n=num_bigint::BigInt::parse_bytes(digits.as_bytes(),10)
                    .ok_or("invalid internal BigInt digits")?;
                Ok(BuiltinOutcome::Direct(Value::String(n.to_str_radix(radix as u32).into())))
            }
            "Number.toFixed" | "Number.toPrecision" | "Number.toExponential" => {
                let n = match self.vm_primitive_wrapper_value(&receiver) {
                    Value::Int(i) => i as f64,
                    Value::Float(f) | Value::Number(f) => f,
                    _ => return Err(format!("TypeError: incompatible Number receiver for {method}")),
                };
                let arg=argv.first().unwrap_or(&Value::Undefined);
                let arg_missing=matches!(arg, Value::Undefined);
                if crate::vm::helpers::bigint_digits(&self.heap,arg).is_some(){
                    return Err("TypeError: Cannot convert BigInt to number".into());
                }
                // Receiver branding is checked before coercing the argument.
                // A guest object's valueOf/toString must be invoked via the
                // register VM continuation protocol, never via a Rust-side
                // approximation that could duplicate or drop its effects.
                if !arg_missing && self.reflect_object(arg) {
                    return self.reflect_key_lookup(
                        module,format!("NumberFormatToNumber:{method}"),
                        vec![receiver.clone(),arg.clone()],0);
                }
                let argument=if arg_missing { 0.0 }
                    else { crate::vm::helpers::to_number(arg)? };
                let integral=if argument.is_nan(){0.0}else{argument.trunc()};
                let text=match method {
                    "Number.toFixed" => {
                        if !(0.0..=100.0).contains(&integral){
                            return Err("RangeError: invalid fraction digits".into());
                        }
                        if !n.is_finite() || n.abs()>=1e21 {
                            crate::vm::helpers::js_number_to_string(n)
                        } else {
                            let mut buffer=ryu_js::Buffer::new();
                            buffer.format_to_fixed(n,integral as u8).to_owned()
                        }
                    }
                    "Number.toPrecision" => {
                        if arg_missing {
                            crate::vm::helpers::js_number_to_string(n)
                        } else {
                            if !n.is_finite() {crate::vm::helpers::js_number_to_string(n)}
                            else {
                                if !(1.0..=100.0).contains(&integral){
                                    return Err("RangeError: invalid precision".into());
                                }
                                crate::runtime::number::precision_string(n,integral as usize)
                            }
                        }
                    }
                    _ => {
                        if !n.is_finite(){crate::vm::helpers::js_number_to_string(n)}
                        else {
                            if !arg_missing && !(0.0..=100.0).contains(&integral){
                                return Err("RangeError: invalid fraction digits".into());
                            }
                            crate::runtime::number::exponential_string(
                                n,if arg_missing{None}else{Some(integral as usize)})
                        }
                    }
                };
                Ok(BuiltinOutcome::Direct(Value::String(text.into())))
            }
            "Number.toString" => {
                let n = match self.vm_primitive_wrapper_value(&receiver) {
                    Value::Int(i) => i as f64,
                    Value::Float(f) | Value::Number(f) => f,
                    _ => return Err("TypeError: incompatible Number.toString receiver".into()),
                };
                if let Some(v)=argv.first().filter(|v|self.reflect_object(v)){
                    return self.reflect_key_lookup(module,"NumberFormatToNumber:Number.toString".into(),vec![receiver,v.clone()],0);
                }
                if argv.first().is_some_and(|v|crate::vm::helpers::bigint_digits(&self.heap,v).is_some()){
                    return Err("TypeError: Cannot convert BigInt to number".into());
                }
                let radix = match argv.first() {
                    None | Some(Value::Undefined) => 10.0,
                    Some(v) => {
                        let n = crate::vm::helpers::to_number(v)?;
                        if n.is_nan() { 0.0 } else { n.trunc() }
                    }
                };
                if !(2.0..=36.0).contains(&radix) {
                    return Err("RangeError: invalid number radix".into());
                }
                let rendered = if radix == 10.0 || !n.is_finite() || n == 0.0 {
                    crate::vm::helpers::js_number_to_string(n)
                } else {
                    let r = radix as u32;
                    let neg = n.is_sign_negative();
                    let abs = n.abs();
                    let mut digits = Vec::new();
                    let mut whole = abs.trunc() as u128;
                    while whole > 0 {
                        digits.push(char::from_digit((whole % r as u128) as u32, r).unwrap());
                        whole /= r as u128;
                    }
                    if digits.is_empty() { digits.push('0'); }
                    let mut result = String::new();
                    if neg { result.push('-'); }
                    result.extend(digits.iter().rev());
                    let mut fraction = abs.fract();
                    if fraction != 0.0 {
                        result.push('.');
                        for _ in 0..40 {
                            fraction *= r as f64;
                            let digit = fraction.trunc().min((r - 1) as f64) as u32;
                            result.push(char::from_digit(digit, r).unwrap());
                            fraction -= digit as f64;
                            if fraction <= 0.0 { break; }
                        }
                    }
                    result
                };
                Ok(BuiltinOutcome::Direct(Value::String(rendered.into())))
            }
            // `Boolean.prototype.toString()` — for primitive booleans.
            "Boolean.toString" => {
                match self.vm_primitive_wrapper_value(&receiver) {
                    Value::Bool(b) => Ok(BuiltinOutcome::Direct(Value::String(b.to_string().into()))),
                    _ => Err("TypeError: incompatible Boolean.toString receiver".into()),
                }
            }
            "Symbol.toString" => {
                let Value::Symbol(id)=self.vm_primitive_wrapper_value(&receiver) else{
                    return Err("TypeError: incompatible Symbol.toString receiver".into());
                };
                Ok(BuiltinOutcome::Direct(Value::from_utf16_units(self.symbol_registry.descriptive_string(id))))
            }
            "Symbol.get description" => {
                let Value::Symbol(id)=self.vm_primitive_wrapper_value(&receiver) else {
                    return Err("TypeError: Symbol.prototype.description requires a Symbol receiver".into());
                };
                Ok(BuiltinOutcome::Direct(self.symbol_registry.description(id)
                    .map(Value::from_utf16_units).unwrap_or(Value::Undefined)))
            }
            "Symbol.valueOf" | "Symbol.toPrimitive" => {
                let v=self.vm_primitive_wrapper_value(&receiver);
                if !matches!(v,Value::Symbol(_)){return Err("TypeError: Symbol method requires a Symbol receiver".into());}
                Ok(BuiltinOutcome::Direct(v))
            }
            "Number.valueOf" | "Boolean.valueOf" => {
                let v=self.vm_primitive_wrapper_value(&receiver);
                let valid=if method=="Number.valueOf"{matches!(v,Value::Int(_)|Value::Number(_)|Value::Float(_))}
                    else{matches!(v,Value::Bool(_))};
                if !valid{return Err(format!("TypeError: incompatible receiver for {method}"));}
                Ok(BuiltinOutcome::Direct(v))
            }
            // TypedArray constructors called without `new` → TypeError (as node).
            m if crate::vm::helpers::is_typed_array_name(m) => {
                Err(format!("TypeError: {m} constructor requires new"))
            }
            "StringIterator.next" => {
                let o = match &receiver {
                    Value::Object(o) if shape_name_ref(self,*o)==Some("StringIterator") => *o,
                    _=>return Err("TypeError: StringIterator.next requires String Iterator internal slots".into()),
                };
                Ok(BuiltinOutcome::Direct(self.vm_string_iterator_next(o)?))
            }
            "«super-get»" => self.vm_reflect_call(module,"Reflect.get",&argv),
            "«super-set»" => {
                let strict=matches!(argv.get(4),Some(Value::Bool(true)));
                self.vm_proxy_opcode(module,"Reflect.set",argv.into_iter().take(4).collect(),strict)
            }
            "ModuleInternal.import" => self.module_dispatch_import(module,receiver,argv),
            "«with-allows-binding»" => {
                let obj=argv.first().cloned().unwrap_or(Value::Undefined);
                let name=argv.get(1).cloned().unwrap_or(Value::Undefined);
                Ok(BuiltinOutcome::Direct(Value::Bool(self.with_allows_binding(&obj,&name)?)))
            }
            "«async-from-sync-value»" => self.async_from_sync_value(module,argv.first().cloned().unwrap_or(Value::Undefined)),
            "«await-using-bind»"=>{
                let resource=argv.first().cloned().unwrap_or(Value::Undefined);
                if matches!(resource,Value::Null|Value::Undefined){return Ok(BuiltinOutcome::Direct(Value::Null));}
                if !self.reflect_object(&resource){return Err("TypeError: await using resource must be an object".into());}
                self.await_using_lookup(module,resource,false)
            },
            "«await-using-fallback»"|"«await-using-invoke»"=>{
                let Some(Value::Object(o))=argv.first() else{return Err("InternalError: invalid await using record".into());};
                let fields=heap_get(&self.heap,*o)?.fields.clone();
                if fields.len()!=3{return Err("InternalError: malformed await using record".into());}
                if method=="«await-using-fallback»"{return Ok(BuiltinOutcome::Direct(fields[2].clone()));}
                self.call_function_value(module,fields[0].clone(),fields[1].clone(),vec![])
            },
            "«await-using-merge»"=>{
                let old=argv.first().cloned().unwrap_or(Value::Undefined);
                let new=argv.get(1).cloned().unwrap_or(Value::Undefined);
                Ok(BuiltinOutcome::Direct(if matches!(old,Value::Undefined){new}else{self.make_suppressed_error(new,old)?}))
            },
            "«require-iterator-object»" => {
                let value=argv.first().cloned().unwrap_or(Value::Undefined);
                self.check_close_result(value,false)?;
                Ok(BuiltinOutcome::Direct(Value::Undefined))
            }
            "AsyncGenerator.next" | "AsyncGenerator.throw" | "AsyncGenerator.return" => {
                if !matches!(&receiver,Value::Object(o) if shape_name_ref(self,*o)==Some("AsyncGenerator")) {
                    let error=self.vm_make_error("TypeError","incompatible async generator receiver")?;
                    return Ok(BuiltinOutcome::Direct(self.make_rejected_promise(error)?));
                }
                let kind=method.strip_prefix("AsyncGenerator.").unwrap();
                Ok(BuiltinOutcome::Direct(self.async_gen_request(receiver,kind,argv.first().cloned().unwrap_or(Value::Undefined))?))
            }
            "Generator.next" => {
                let o = match &receiver {
                    Value::Object(o) => *o,
                    other => return Err(format!("TypeError: Generator.next on non-object: {other:?}")),
                };
                let brand = shape_name(self, o);
                if !matches!(brand.as_deref(), Some("Generator" | "AsyncGenerator")) { return Err("TypeError: incompatible generator receiver".into()); }
                if brand.as_deref()==Some("AsyncGenerator") {
                    return Ok(BuiltinOutcome::Direct(self.async_gen_request(receiver,"next",argv.first().cloned().unwrap_or(Value::Undefined))?));
                }
                let arg=argv.first().cloned().unwrap_or(Value::Undefined);
                if let Some(esc)=self.resume_generator(&receiver,arg)? {return Ok(BuiltinOutcome::Raise(esc));}
                let (value,done)=self.gen_take_answer(o)?;
                Ok(BuiltinOutcome::Direct(self.make_iter_result(value,done)?))
            }
            "Generator.throw" => {
                let e = argv.first().cloned().unwrap_or(Value::Undefined);
                if let Value::Object(o) = &receiver {
                    if shape_name_ref(self, *o) == Some("AsyncGenerator") {
                        return Ok(BuiltinOutcome::Direct(self.async_gen_request(receiver,"throw",e)?));
                    }
                }
                // True suspension (spec §25.2 `GeneratorResumeAbrupt`): raise
                // `e` at the parked `Yield`, so a `try`/`catch` inside the
                // generator sees it. An exception that escapes the body
                // surfaces here, at the `throw()` call site, carrying the
                // ORIGINAL object (a re-created error would lose identity).
                let id = crate::vm::ops_async::generator_object_id(&receiver).ok();
                if let Some(id) = id {
                    if self.generator_is_running(id) { return Err("TypeError: Generator is already running".into()); }
                    if shape_name_ref(self, crate::reference::interpreter::ObjectRef(id)) != Some("Generator") { return Err("TypeError: incompatible generator receiver".into()); }
                } else { return Err("TypeError: incompatible generator receiver".into()); }
                let suspended = id
                    .map(|i| self.suspended_gens.contains_key(&i))
                    .unwrap_or(false);
                if !suspended {
                    // No live suspended body: the generator is completed, so
                    // the throw propagates (spec §25.2 GeneratorResumeAbrupt
                    // on a completed generator).
                    if matches!(receiver, Value::Object(_)) {
                        return Ok(BuiltinOutcome::Raise(e));
                    }
                }
                match self.throw_into_generator(&receiver, e.clone())? {
                    Some(esc) => return Ok(BuiltinOutcome::Raise(esc)),
                    None => {}
                }
                // The body absorbed the throw and yielded again, or ran to
                // completion: answer whichever happened (the queue cursor alone
                // cannot tell them apart — see `gen_resume_answer`).
                let (value, done) = self.gen_resume_answer(&receiver)?;
                return Ok(BuiltinOutcome::Direct(self.make_iter_result(value, done)?));
            }
            "Generator.return" => {
                let v = argv.first().cloned().unwrap_or(Value::Undefined);
                let is_async_gen = match &receiver {
                    Value::Object(o) => shape_name_ref(self, *o) == Some("AsyncGenerator"),
                    _ => false,
                };
                if is_async_gen {
                    return Ok(BuiltinOutcome::Direct(self.async_gen_request(receiver,"return",v)?));
                }
                let id = crate::vm::ops_async::generator_object_id(&receiver).ok();
                if let Some(id) = id {
                    if self.generator_is_running(id) { return Err("TypeError: Generator is already running".into()); }
                    if shape_name_ref(self, crate::reference::interpreter::ObjectRef(id)) != Some("Generator") { return Err("TypeError: incompatible generator receiver".into()); }
                } else { return Err("TypeError: incompatible generator receiver".into()); }
                let suspended = id
                    .map(|i| self.suspended_gens.contains_key(&i))
                    .unwrap_or(false);
                if suspended {
                    // Spec §25.2 GeneratorResumeAbrupt with a return
                    // completion: resume the suspended body with `return v`
                    // so covering finally blocks run. A suspendedStart body
                    // completes immediately without running. If the body
                    // re-yields (a finally that yields), it re-parks and is
                    // back in `suspended_gens` — answer that yield with
                    // done: false; otherwise the body completed and the answer
                    // is the completion it actually recorded with done: true
                    // (a finally block can replace the requested `v`). If it
                    // throws, the exception surfaces at this call site.
                    match self.return_into_generator(&receiver, v.clone())? {
                        Some(esc) => return Ok(BuiltinOutcome::Raise(esc)),
                        None => {}
                    }
                    let (value, done) = self.gen_resume_answer(&receiver)?;
                    return Ok(BuiltinOutcome::Direct(self.make_iter_result(value, done)?));
                }
                // No live suspended body (completed): spec answers
                // {value: v, done: true} without running anything.
                Ok(BuiltinOutcome::Direct(self.make_iter_result(v, true)?))
            }
            // Promise static methods: Promise.reject, Promise.resolve, Promise.all, etc.
            "Promise.try" => {
                // NewPromiseCapability(C) precedes Call(callback). Supporting
                // the intrinsic constructor here is sound; custom capability
                // constructors need a dedicated Construct continuation.
                if !matches!(&receiver,Value::BuiltinMethod{method,..} if method=="Promise") {
                    return self.vm_guest_promise_capability_start(
                        module,receiver,"Promise.try",argv);
                }
                let target=self.vm_pending_promise()?;
                let callback=argv.first().cloned().unwrap_or(Value::Undefined);
                if !self.vm_promise_callable(&callback){
                    let err=self.vm_make_error("TypeError","Promise.try callback is not callable")?;
                    return self.vm_promise_try_finish(target,Err(err));
                }
                match self.call_function_value(module,callback,Value::Undefined,argv.into_iter().skip(1).collect()){
                    Ok(BuiltinOutcome::Pushed)=>{
                        self.frames.last_mut().ok_or("missing Promise.try callback frame")?.ret_promise=Some(crate::vm::interpreter::RetPromise::Try(target));
                        Ok(BuiltinOutcome::Pushed)
                    }
                    Ok(BuiltinOutcome::Direct(value))=>self.vm_promise_try_finish(target,Ok(value)),
                    Ok(BuiltinOutcome::Raise(reason))=>self.vm_promise_try_finish(target,Err(reason)),
                    Err(e)=>{
                        if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
                            let err=self.vm_make_error(kind,msg)?;
                            self.vm_promise_try_finish(target,Err(err))
                        } else {Err(e)}
                    }
                }
            }
            "Promise.withResolvers" => {
                // Native capability path shares the same once-only
                // resolving cell as new Promise. Generic user constructors
                // require the NewPromiseCapability callback continuation.
                if !matches!(&receiver,Value::BuiltinMethod{method,..} if method=="Promise"){
                    return self.vm_guest_promise_capability_start(
                        module,receiver,"Promise.withResolvers",argv);
                }
                let promise=self.vm_pending_promise()?;
                let (_,resolve,reject)=self.vm_promise_resolver_pair(promise.clone())?;
                let obj=self.vm_new_object()?;
                for (k,v) in [("promise",promise),("resolve",resolve),("reject",reject)]{
                    if !self.vm_set_prop(obj.clone(),Value::String(k.into()),v)?{
                        return Err("cannot initialize Promise capability result".into());
                    }
                }
                Ok(BuiltinOutcome::Direct(obj))
            }
            "Promise.reject" => {
                if !matches!(&receiver,Value::BuiltinMethod{method,..} if method=="Promise"){
                    return self.vm_guest_promise_capability_start(
                        module,receiver,"Promise.reject",argv);
                }
                let reason = argv.first().cloned().unwrap_or(Value::Undefined);
                Ok(BuiltinOutcome::Direct(self.make_rejected_promise(reason)?))
            }
            "Promise.resolve" => {
                if !matches!(&receiver,Value::BuiltinMethod{method,..} if method=="Promise"){
                    return self.vm_guest_promise_capability_start(
                        module,receiver,"Promise.resolve",argv);
                }
                let value = argv.first().cloned().unwrap_or(Value::Undefined);
                // If value is a Promise, return it as-is (simplified).
                if let Value::Object(o) = &value {
                    if crate::vm::helpers::shape_name_of(&self.heap, *o).as_deref() == Some("Promise") {
                        return Ok(BuiltinOutcome::Direct(value));
                    }
                }
                let target = self.vm_promise_from_state("pending",Value::Undefined)?;
                if self.vm_begin_resolve(target.clone(),value,None,Some(target.clone()))? {
                    Ok(BuiltinOutcome::Pushed)
                } else {
                    Ok(BuiltinOutcome::Direct(target))
                }
            }
            "Promise.all" | "Promise.race" | "Promise.allSettled" | "Promise.any"
            | "Promise.allKeyed" | "Promise.allSettledKeyed" => {
                self.vm_combine_builtin(module,method,receiver,argv.first().cloned().unwrap_or(Value::Undefined))
            }
            "Promise.catch" => {
                if matches!(receiver,Value::Undefined|Value::Null){
                    return Err("TypeError: Cannot convert null/undefined to object".into());
                }
                // GetV receiver.then; primitive receivers are boxed ONLY for
                // the property lookup, while Call uses the original this
                // value, retaining normal strict/sloppy this conversion.
                let lookup=if self.reflect_object(&receiver){receiver.clone()}
                    else{self.vm_wrap_primitive(receiver.clone())?};
                self.reflect_suboperation(module,
                    ReflectContinuation::PromiseCatchLookup{
                        receiver,handler:argv.first().cloned().unwrap_or(Value::Undefined)
                    },"Reflect.get",vec![lookup,Value::String("then".into())])
            }
            "Promise.then" | "Promise.finally" => {
                if method=="Promise.finally"{
                    let on_finally=argv.first().cloned().unwrap_or(Value::Undefined);
                    if !self.reflect_callable(&on_finally){
                        return self.vm_promise_finally_noncallable_start(
                            module,receiver,on_finally);
                    }
                }
                use crate::vm::interpreter::PromiseJob;
                if self.vm_promise_completion(&receiver)?.is_none() {
                    return Err(format!("TypeError: {method} requires a Promise receiver"));
                }
                let target = self.vm_promise_from_state("pending", Value::Undefined)?;
                let first = argv.first().cloned().unwrap_or(Value::Undefined);
                let second = argv.get(1).cloned().unwrap_or(Value::Undefined);
                let (fulfill, reject) = if method == "Promise.catch" {
                    (Value::Undefined, first)
                } else { (first, second) };
                self.vm_queue_promise_job(PromiseJob {
                    source: receiver, target: target.clone(), fulfill, reject,
                    finally: method == "Promise.finally", adopt: false, thenable: false, restore: None, await_frame: None,
                })?;
                Ok(BuiltinOutcome::Direct(target))
            }
            // --- Host print: render arguments to stdout (test262 $DONE
            // reports "Test262:AsyncTestFailure:…" through it) ---
            "print" => {
                let text = argv
                    .iter()
                    .map(|a| self.render_val(a))
                    .collect::<Vec<_>>()
                    .join(" ");
                self.printed=true;
                println!("{text}");
                Ok(BuiltinOutcome::Direct(Value::Undefined))
            }
            // --- Object.defineProperty (accessor + data descriptors) ---
            "Proxy.revocable"=>{
                Ok(BuiltinOutcome::Direct(self.vm_make_revocable(argv.first().cloned().unwrap_or(Value::Undefined),argv.get(1).cloned().unwrap_or(Value::Undefined))?))
            }
            "Proxy"=>Err("TypeError: Proxy constructor requires new".into()),
            "Reflect.get"|"Reflect.set"|"Reflect.has"|"Reflect.deleteProperty"|
            "Reflect.defineProperty"|"Reflect.getOwnPropertyDescriptor"|"Reflect.getPrototypeOf"|
            "Reflect.setPrototypeOf"|"Reflect.isExtensible"|"Reflect.preventExtensions"|"Reflect.ownKeys"|
            "Reflect.apply"|"Reflect.construct"=>{
                self.vm_reflect_call(module,method,&argv)
            }
            "Object.defineProperty" => {
                let (obj, key, desc) = match (argv.first(), argv.get(1), argv.get(2)) {
                    (Some(o), Some(k), Some(d)) => (o.clone(), k.clone(), d.clone()),
                    _ => return Err("TypeError: Object.defineProperty requires 3 arguments".into()),
                };
                if !self.reflect_object(&obj){return Err("TypeError: Object.defineProperty target must be object".into());}
                // Intl constructors and bound formatter functions are
                // callable ECMAScript objects backed by canonical native
                // descriptor storage. Route native DefineOwnProperty through
                // the same Reflect continuation as ordinary/Temporal objects;
                // a direct ObjectRef-only path would incorrectly reject them.
                // Native function values with canonical sidecar descriptors
                // must accept DefineOwnProperty like ordinary objects. Route
                // through Reflect's existing validated descriptor continuation;
                // generic VM-only native functions retain their prior behavior.
                let shared=matches!(&obj,Value::BuiltinMethod{method,..}
                    if method=="$262.IsHTMLDDA" || method=="Promise" || method.starts_with("Promise.")
                        || matches!(method.as_str(),"PromiseInternal.capability"|
                            "PromiseInternal.resolve"|"PromiseInternal.reject"|
                            "WeakRef"|"WeakRefProto.deref"|
                            "FinalizationRegistry"|"FinalizationRegistryProto.register"|
                            "FinalizationRegistryProto.unregister")
                        || (method.starts_with("Atomics.") &&
                            crate::vm::ops_objects::builtin_fn_length(method).is_some())
                        || matches!(method.as_str(),"DisposableStack"|"AsyncDisposableStack"|"SuppressedError")
                        || method.starts_with("DisposableStackProto.")
                        || method.starts_with("AsyncDisposableStackProto.")
                        || crate::vm::intl_support::intl_function_metadata(method).is_some())
                    // Array/ArrayBuffer constructors have a canonical native
                    // property owner, including per-realm @@species. A native
                    // function IS an object for DefineOwnProperty, even
                    // though JX models its call slot as a BuiltinMethod.
                    ||matches!((&obj,&key),(Value::BuiltinMethod{method,..},Value::Symbol(s))
                        if Some(*s)==crate::runtime::symbol::well_known_symbol("species") &&
                        (matches!(method.as_str(),"Array"|"ArrayBuffer") ||
                            crate::vm::realms::split_realm_builtin(method)
                                .is_some_and(|(_,base)|matches!(base,"Array"|"ArrayBuffer"|"Object"))))
                    ||matches!((&obj,&key),(Value::BuiltinMethod{method,..},Value::String(k))
                    if Self::temporal_static_key(method,k))
                    ||matches!((&obj,&key),(Value::BuiltinMethod{method,..},Value::String(k)) if method=="Object" && Self::object_static_key(k))
                    // The Symbol description accessor has a real, configurable
                    // [[Get]] descriptor. The old shortcut installs and changes
                    // `«get»` slots independently, so an accessor -> data
                    // transition leaves a stale getter behind. The normalized
                    // Reflect continuation already supports both kinds and
                    // must also handle redefinitions after deleting the
                    // property (when the shape name has changed).
                    ||matches!((&obj,&key),(Value::Object(o),Value::String(k))
                        if k=="description" && self.builtin_protos.get("Symbol")==Some(o))
                    ||self.vm_is_proxy(&obj)||matches!(&obj,Value::Object(o) if
                    heap_get(&self.heap,*o).ok().and_then(|h|self.heap.get_shape(h.shape_id)).is_some_and(|sh|
                        sh.name=="FunctionPrototype"||
                        // Intrinsic @@toStringTag properties are real mutable
                        // data slots. The legacy Object.defineProperty path
                        // only handles simple writable fields and discards
                        // configurable/nonwritable descriptor semantics.
                        // Reuse the full normalized Reflect continuation for
                        // these well-known tagged prototype slots.
                        (matches!(sh.name.as_str(),"BigIntPrototype"|"SymbolPrototype"|
                            "PromisePrototype"|"ArrayIteratorPrototype"|
                            "StringIteratorPrototype"|"TAIteratorPrototype"|
                            "GeneratorPrototype"|"GeneratorFunctionPrototype"|
                            "AsyncGeneratorPrototype"|"AsyncGeneratorFunctionPrototype"|
                            "AsyncFunctionPrototype") &&
                            matches!(&key,Value::Symbol(id)
                                if Some(*id)==crate::runtime::symbol::well_known_symbol("toStringTag")))
                        ||(!self.builtin_protos.values().any(|p|p==o) && (
                        matches!(sh.name.as_str(),"Array"|"ModuleNamespace")||crate::vm::helpers::is_typed_array_name(&sh.name)||
                        (sh.flags==crate::vm::helpers::FLAG_CLOSURE &&
                            !matches!(&key,Value::String(k) if k=="fid"||k=="env"))||
                        (sh.flags==0 && (sh.name=="Object"||sh.name=="StringObj"||sh.name=="PropertyDescriptor"||Self::integrity_native_brand(&sh.name)||
                            sh.name.starts_with("shape+")||sh.name.starts_with("shape-")))))));
                if shared{
                    return self.reflect_suboperation(module,ReflectContinuation::ObjectProxyResult(obj.clone()),"Reflect.defineProperty",vec![obj,key,desc]);
                }
                let key_v = crate::vm::helpers::to_prop_key(key)?;
                if !matches!(desc, Value::Object(_)) {
                    return Err("TypeError: Object.defineProperty: descriptor must be an object".into());
                }
                if !matches!(obj, Value::Object(_)) {
                    return Err(format!("TypeError: Object.defineProperty on non-object: {obj:?}"));
                }
                if let Some(result)=self.vm_try_ordinary_define_property(&obj,&key_v,&desc)? {
                    return Ok(BuiltinOutcome::Direct(result));
                }
                if let Value::Object(o)=&obj {
                    if !crate::runtime::object::is_extensible(heap_get(&self.heap,*o)?) {
                        return Err("TypeError: descriptor continuation required on non-extensible object".into());
                    }
                }
                let get = self.vm_get_prop(desc.clone(), Value::String("get".into()))?;
                let set = self.vm_get_prop(desc.clone(), Value::String("set".into()))?;
                let get_callable = matches!(get, Value::Closure { .. })
                    || matches!(&get, Value::Object(o) if crate::vm::helpers::is_closure(&self.heap, *o));
                let set_callable = matches!(set, Value::Closure { .. })
                    || matches!(&set, Value::Object(o) if crate::vm::helpers::is_closure(&self.heap, *o));
                if !matches!(get, Value::Undefined) || !matches!(set, Value::Undefined) {
                    // Accessor descriptor: install «get»/«set» slots.
                    let pk = crate::vm::helpers::prop_key(&key_v)?;
                    // The slot name is the property's canonical string key:
                    // `PropKey::Index(1)` is the property "1" (ES §6.1.7), so
                    // `Object.defineProperty(o, 1, {get})` must install
                    // `«get»1` — not the Rust debug form `Index(1)`, which
                    // would create an unrelated property and leave `o[1]`
                    // undefined (test262 dstr/obj-rest-order.js).
                    let base = crate::vm::helpers::prop_key_name(&pk);
                    // ES ValidateAndApplyPropertyDescriptor step 6: converting
                    // an existing own DATA property into an accessor REMOVES
                    // the [[Value]]/[[Writable]] fields. Without this the old
                    // data field survives and the plain-name read (which is
                    // checked before the accessor slot) keeps returning the
                    // stale value — node: `var o={x:1};
                    // Object.defineProperty(o,'x',{get(){return 42}}); o.x`
                    // is 42, not 1.
                    if let Value::Object(o) = &obj {
                        self.del_shape_field(*o, &base);
                        self.del_shape_field(*o, &format!("«m»{base}"));
                    }
                    if get_callable {
                        let gk = crate::vm::helpers::PropKey::Name(format!("«get»{base}"));
                        if let Value::Object(o) = &obj {
                            self.set_prop_object(*o, &gk, get)?;
                        }
                    }
                    if set_callable {
                        let sk = crate::vm::helpers::PropKey::Name(format!("«set»{base}"));
                        if let Value::Object(o) = &obj {
                            self.set_prop_object(*o, &sk, set)?;
                        }
                    }
                    // Accessor descriptors default to
                    // {enumerable: false, configurable: false} (spec
                    // ToPropertyDescriptor): record them so descriptors and
                    // key enumeration agree.
                    if let crate::vm::helpers::PropKey::Name(n) = pk {
                        if let Value::Object(o) = &obj {
                            let enumerable = match self.vm_get_prop(desc.clone(), Value::String("enumerable".into()))? {
                                Value::Bool(b) => b,
                                _ => false,
                            };
                            let configurable = match self.vm_get_prop(desc.clone(), Value::String("configurable".into()))? {
                                Value::Bool(b) => b,
                                _ => false,
                            };
                            self.property_attrs
                                .insert((o.0, n), (false, enumerable, configurable));
                        }
                    }
                } else {
                    // Data descriptor: define/overwrite the value.
                    let val = self.vm_get_prop(desc.clone(), Value::String("value".into()))?;
                    self.vm_set_prop(obj.clone(), key_v.clone(), val)?;
                    // Record property attributes (writable, enumerable, configurable)
                    if let Value::Object(o) = &obj {
                        let writable = match self.vm_get_prop(desc.clone(), Value::String("writable".into()))? {
                            Value::Bool(b) => b,
                            _ => true,
                        };
                        let enumerable = match self.vm_get_prop(desc.clone(), Value::String("enumerable".into()))? {
                            Value::Bool(b) => b,
                            _ => false,
                        };
                        let configurable = match self.vm_get_prop(desc.clone(), Value::String("configurable".into()))? {
                            Value::Bool(b) => b,
                            _ => false,
                        };
                        let pk = crate::vm::helpers::prop_key(&key_v)?;
                        if let crate::vm::helpers::PropKey::Name(n) = pk {
                            self.property_attrs.insert((o.0, n), (writable, enumerable, configurable));
                        }
                    }
                }
                Ok(BuiltinOutcome::Direct(obj))
            }
            // --- Object.getOwnPropertyDescriptor ---
            "Object.defineProperties" => {
                let target = argv.first().cloned().unwrap_or(Value::Undefined);
                if !self.reflect_object(&target) {
                    return Err("TypeError: Object.defineProperties target must be object".into());
                }
                let props = argv.get(1).cloned().unwrap_or(Value::Undefined);
                match self.vm_define_properties_ordinary(target.clone(),props.clone()) {
                    Ok(v)=>Ok(BuiltinOutcome::Direct(v)),
                    Err(e) if Self::vm_define_many_can_resume(&e)=>
                        self.vm_define_properties_resumable(module,target,props),
                    Err(e)=>Err(e),
                }
            }
            "Object.getOwnPropertyDescriptors" => {
                let source=argv.first().cloned().unwrap_or(Value::Undefined);
                if matches!(source,Value::Null|Value::Undefined){
                    return Err("TypeError: Cannot convert null or undefined to object".into());
                }
                let result=self.vm_new_object()?;
                if !self.reflect_object(&source){
                    // Primitive wrappers expose indexed string-exotic own
                    // descriptors; other primitives have no own keys.
                    if matches!(source,Value::String(_)|Value::Utf16String(_)){
                        let names=Self::primitive_string_names(&source,false)
                            .ok_or("missing primitive string keys")?;
                        for name in names{
                            let key=Value::String(name.into());
                            let desc=self.vm_object_get_own_property_descriptor(source.clone(),key.clone())?;
                            if !matches!(desc,Value::Undefined){
                                self.vm_own_descriptors_install(&result,&key,desc)?;
                            }
                        }
                    }
                    return Ok(BuiltinOutcome::Direct(result));
                }
                self.reflect_suboperation(
                    module,ReflectContinuation::OwnDescriptorsKeys{
                        source:source.clone(),result
                    },"Reflect.ownKeys",vec![source],
                )
            }
            "Object.getOwnPropertyDescriptor" => {
                let (obj, key) = match (argv.first(), argv.get(1)) {
                    (Some(o), Some(k)) => (o.clone(), k.clone()),
                    _ => return Err("TypeError: Object.getOwnPropertyDescriptor requires 2 arguments".into()),
                };
                // Reflect's rooted ToPropertyKey continuation handles array,
                // proxy and guest-object keys without calling JS from the
                // synchronous descriptor helper.
                if self.vm_is_proxy(&obj) || (self.reflect_object(&obj) && self.reflect_object(&key)) {
                    return self.vm_reflect_call(module,"Reflect.getOwnPropertyDescriptor",&[obj,key]);
                }
                let key_v = crate::vm::helpers::to_prop_key(key)?;
                // Per ES ToObject, every callable function is an object;
                // never reject Number, String, Symbol or another native
                // constructor merely because it is not in a narrow allowlist.
                if matches!(obj, Value::Null | Value::Undefined) {
                    return Err("TypeError: Cannot convert null or undefined to object".into());
                }
                let desc = self.vm_object_get_own_property_descriptor(obj, key_v)?;
                Ok(BuiltinOutcome::Direct(desc))
            }
            // --- Array.isArray ---
            "Array.isArray" => {
                let mut value=argv.first().cloned().unwrap_or(Value::Undefined);
                for _ in 0..256{
                    if !self.vm_is_proxy(&value){
                        let yes=matches!(value,Value::Object(o) if crate::vm::helpers::obj_flags(&self.heap,o).is_ok_and(|f|f&crate::vm::helpers::FLAG_ARRAY!=0));
                        return Ok(BuiltinOutcome::Direct(Value::Bool(yes)));
                    }
                    let Value::Object(o)=value else{unreachable!()};
                    let h=heap_get(&self.heap,o)?;
                    let handler=h.fields.get(1).cloned().unwrap_or(Value::Null);
                    if !self.reflect_object(&handler){return Err("TypeError: revoked proxy".into());}
                    value=h.fields.first().cloned().unwrap_or(Value::Null);
                }
                Err("RangeError: proxy nesting limit".into())
            }
            // --- Array.prototype methods (sound VM implementations only) ---
            "Array" => Ok(BuiltinOutcome::Direct(self.vm_construct_builtin("Array",&argv)?)),
            "Array.sort" => self.start_array_sort(module,receiver,argv),
            "Array.indexOf"|"Array.lastIndexOf"|"Array.includes"=>
                self.start_array_search(module,method,receiver,argv),
            "Array.at"=>{
                // Original optimized direct path for dense ordinary Arrays
                // and primitive index; observable generic effects must park.
                let primitive=|v:&Value|matches!(v,
                    Value::Int(_)|Value::Float(_)|Value::Number(_)
                    |Value::Bool(_)|Value::Null|Value::Undefined
                    |Value::String(_)|Value::Utf16String(_));
                let fast=if let Value::Object(o)=&receiver{
                    if let Ok(h)=crate::vm::helpers::heap_get(&self.heap,*o){
                        crate::vm::helpers::is_array(&self.heap,*o)
                        &&self.heap.array_length_override(*o).is_none()
                        &&!crate::runtime::object::has_indexed_descriptors(h)
                        &&h.fields.iter().all(|v|!matches!(v,Value::TdzSentinel))
                        &&self.heap.array_named(*o).is_none()
                        &&self.heap.get_shape(h.shape_id)
                            .is_some_and(|shape|shape.field_names.is_empty())
                    }else{false}
                }else{false};
                if (fast||matches!(&receiver,Value::String(_)|Value::Utf16String(_)))
                    &&argv.first().is_none_or(primitive){
                    Ok(BuiltinOutcome::Direct(
                        self.vm_array_search(method,receiver,&argv)?))
                }else{
                    self.vm_array_copy_guest_start(module,method,receiver,argv)
                }
            },
            "Array.from" => self.start_array_from(module,receiver,argv),
            "Array.of" => {
                // Ordinary Array.of retains the efficient dense array path.
                // A guest-provided constructor, however, must observe exactly
                // one Construct(C,[len]), followed by CreateDataPropertyOrThrow
                // in item order and a final Set(A,"length",len,true).
                if !self.vm_is_constructor_exact(&receiver){
                    return Ok(BuiltinOutcome::Direct(self.vm_array_from_values(argv)?));
                }
                let len=argv.len();
                if len>u32::MAX as usize{return Err("RangeError: Array.of result too large".into());}
                let ctor_args=self.vm_array_from_values(vec![Value::Number(len as f64)])?;
                self.reflect_suboperation(module,
                    ReflectContinuation::ArrayOf{
                        items:argv,result:Value::Undefined,index:0,phase:0,
                    },"Reflect.construct",vec![receiver,ctor_args])
            },
            "Array.forEach" | "Array.some" | "Array.every" | "Array.find" | "Array.findIndex" | "Array.findLast" | "Array.findLastIndex" | "Array.reduce" | "Array.reduceRight" | "Array.map" | "Array.filter" | "Array.flatMap" => {
                use crate::vm::ops_arrays::ArrayPredicate as P;
                let mode=match method{"Array.some"=>P::Some,"Array.every"=>P::Every,"Array.find"=>P::Find,
                    "Array.findIndex"=>P::FindIndex,"Array.findLast"=>P::FindLast,"Array.findLastIndex"=>P::FindLastIndex,"Array.reduce"=>P::Reduce,"Array.reduceRight"=>P::ReduceRight,"Array.map"=>P::Map,"Array.filter"=>P::Filter,"Array.flatMap"=>P::FlatMap,_=>P::ForEach};
                self.start_array_foreach(module,receiver,argv.first().cloned().unwrap_or(Value::Undefined),
                    argv.get(1).cloned().unwrap_or(Value::Undefined),mode,argv.get(1).cloned())
            },
            "Array.flat"=>{
                // ToObject(this) precedes observable depth ToIntegerOrInfinity.
                if matches!(receiver,Value::Null|Value::Undefined){
                    return Err("TypeError: Array.flat requires object-coercible receiver".into());
                }
                let depth=argv.first().cloned().unwrap_or(Value::Undefined);
                if self.reflect_object(&depth){
                    self.reflect_callback(module,
                        ReflectContinuation::ArrayFlatDepth{receiver},
                        Value::BuiltinMethod{
                            receiver:Box::new(Value::Null),
                            method:"«InstantRoundNumber»".into(),
                        },Value::Undefined,vec![depth])
                }else{
                    Ok(BuiltinOutcome::Direct(self.vm_array_flat(receiver,&argv)?))
                }
            },
            "Array.concat" => self.start_array_concat(module,receiver,argv),
            "Array.splice" => match self.vm_array_splice_dense(receiver.clone(),argv.clone()){
                Ok(v)=>Ok(BuiltinOutcome::Direct(v)),
                Err(e) if e.starts_with("Array.splice ") &&
                    (e.contains("requires continuation")||e.contains("path required"))=>
                    self.splice_start(module,receiver,argv),
                Err(e)=>Err(e),
            },
            "Array.push"|"Array.pop"|"Array.shift"|"Array.unshift" => {
                if matches!(&receiver,Value::Object(o)
                    if crate::vm::helpers::is_array(&self.heap,*o)){
                    let result=match method{
                        "Array.push"=>self.vm_array_push_multi(receiver,argv)?,
                        "Array.pop"=>self.vm_array_pop(receiver)?,
                        "Array.shift"=>self.vm_array_shift(receiver)?,
                        _=>self.vm_array_unshift(receiver,argv)?,
                    };
                    return Ok(BuiltinOutcome::Direct(result));
                }
                self.vm_array_mutation_length_start(module,method,receiver,argv)
            },
            "Array.copyWithin" => {
                // Keep the current dense, primitive-only fast path unchanged.
                // All effectful coercion, indexed accessors and generic
                // array-like receivers take the rooted VM continuation.
                let simple=|v:&Value|matches!(v,
                    Value::Int(_)|Value::Number(_)|Value::Float(_)|Value::Bool(_)
                    |Value::Null|Value::Undefined|Value::String(_)|Value::Utf16String(_));
                let fast=if let Value::Object(o)=&receiver{
                    if let Ok(h)=crate::vm::helpers::heap_get(&self.heap,*o){
                        crate::vm::helpers::is_array(&self.heap,*o)
                        &&self.heap.array_length_override(*o).is_none()
                        &&!crate::runtime::object::has_indexed_descriptors(h)
                        &&h.fields.iter().all(|v|!matches!(v,Value::TdzSentinel))
                        &&self.heap.array_named(*o).is_none()
                        &&self.heap.get_shape(h.shape_id).is_some_and(|s|s.field_names.is_empty())
                        &&argv.iter().all(simple)
                        &&!matches!(argv.get(2),Some(Value::Undefined))
                    }else{false}
                }else{false};
                if fast {
                    Ok(BuiltinOutcome::Direct(self.vm_array_mutating_method(method,receiver,&argv)?))
                }else{
                    self.start_array_copywithin(module,receiver,argv)
                }
            }
            "Array.reverse" => Ok(BuiltinOutcome::Direct(
                self.vm_array_mutating_method(method,receiver,&argv)?)),
            "Array.fill" => {
                // The dense shortcut is only proven for integer indices.
                // Explicit undefined/end, null, booleans, numeric strings,
                // NaN and fractional values need ToIntegerOrInfinity semantics;
                // the older direct path could silently skip their writes.
                // Preserve the hot fill(value) and integer-index shortcuts.
                let simple=argv.iter().skip(1).take(2)
                    .all(|v| matches!(v, Value::Int(_)));
                let dense=if let Value::Object(o)=&receiver{
                    if let Ok(h)=crate::vm::helpers::heap_get(&self.heap,*o){
                        crate::vm::helpers::is_array(&self.heap,*o)
                        &&self.heap.array_length_override(*o).is_none()
                        &&!crate::runtime::object::has_indexed_descriptors(h)
                        &&h.fields.iter().all(|v|!matches!(v,Value::TdzSentinel))
                        &&self.heap.array_named(*o).is_none()
                        &&self.heap.get_shape(h.shape_id).is_some_and(
                            |shape|shape.field_names.is_empty())
                    }else{false}
                }else{false};
                if dense&&simple{
                    Ok(BuiltinOutcome::Direct(
                        self.vm_array_mutating_method(method,receiver,&argv)?))
                }else{
                    self.vm_array_fill_guest_start(module,receiver,argv)
                }
            }
            "Array.toSorted" => {
                // Retain the original dense primitive-only sorting fast path.
                // User comparators, indexed getters and length coercion
                // enter the VM's shared stable-sort continuation.
                let fast=if let Value::Object(o)=&receiver{
                    if let Ok(h)=crate::vm::helpers::heap_get(&self.heap,*o){
                        crate::vm::helpers::is_array(&self.heap,*o)
                        &&self.heap.array_length_override(*o).is_none()
                        &&!crate::runtime::object::has_indexed_descriptors(h)
                        &&h.fields.iter().all(|v|matches!(v,
                            Value::String(_)|Value::Utf16String(_)|Value::Int(_)
                            |Value::Float(_)|Value::Number(_)|Value::Bool(_)
                            |Value::Undefined|Value::Null))
                        &&self.heap.array_named(*o).is_none()
                        &&self.heap.get_shape(h.shape_id).is_some_and(|s|s.field_names.is_empty())
                        &&argv.first().is_none_or(|v|matches!(v,Value::Undefined))
                    }else{false}
                }else{false};
                if fast{
                    Ok(BuiltinOutcome::Direct(self.vm_array_copying_method(method,receiver,&argv)?))
                }else{
                    self.start_array_to_sorted(module,receiver,argv)
                }
            }
            "Array.toReversed" | "Array.toSpliced" | "Array.with" => {
                // Preserve the dense primitive-only fast path. Getters, holes,
                // Proxies and observable ToPrimitive use the guest continuation.
                let primitive=|v:&Value|matches!(v,
                    Value::Int(_)|Value::Float(_)|Value::Number(_)|Value::Bool(_)
                    |Value::Null|Value::Undefined|Value::String(_)|Value::Utf16String(_));
                let numeric_count=if method=="Array.toSpliced"{2}
                    else if method=="Array.with"{1}else{0};
                let simple=argv.iter().take(numeric_count).all(primitive);
                let dense=if let Value::Object(o)=&receiver{
                    if let Ok(h)=crate::vm::helpers::heap_get(&self.heap,*o){
                        crate::vm::helpers::is_array(&self.heap,*o)
                        &&self.heap.array_length_override(*o).is_none()
                        &&!crate::runtime::object::has_indexed_descriptors(h)
                        &&h.fields.iter().all(|v|!matches!(v,Value::TdzSentinel))
                        &&self.heap.array_named(*o).is_none()
                        &&self.heap.get_shape(h.shape_id)
                            .is_some_and(|shape|shape.field_names.is_empty())
                    }else{false}
                }else{false};
                if dense&&simple{
                    Ok(BuiltinOutcome::Direct(
                        self.vm_array_copying_method(method,receiver,&argv)?))
                }else{
                    self.vm_array_copy_guest_start(module,method,receiver,argv)
                }
            }
            "Array.slice" => {
                // The existing fast path is valid only for dense own elements
                // and non-effectful indices/constructor. Everything else
                // enters the real generic VM continuation.
                let simple=|v:&Value|matches!(v,
                    Value::Int(_)|Value::Number(_)|Value::Float(_)|Value::Bool(_)
                    |Value::Null|Value::Undefined|Value::String(_)|Value::Utf16String(_));
                let fast=if let Value::Object(o)=&receiver{
                    if let Ok(h)=crate::vm::helpers::heap_get(&self.heap,*o){
                        crate::vm::helpers::is_array(&self.heap,*o)
                        &&self.heap.array_length_override(*o).is_none()
                        &&!crate::runtime::object::has_indexed_descriptors(h)
                        &&self.heap.indexed_accessors(*o).is_none()
                        &&h.fields.iter().all(|v|!matches!(v,Value::TdzSentinel))
                        &&self.heap.array_named(*o).is_none()
                        &&self.heap.get_shape(h.shape_id).is_some_and(|s|s.field_names.is_empty())
                        &&self.property_attrs.keys().all(|(id,_)|*id!=o.0)
                        &&argv.iter().all(simple)
                    }else{false}
                }else{false};
                if fast{
                    let start=argv.first().cloned().unwrap_or(Value::Int(0));
                    let end=argv.get(1).cloned().unwrap_or(Value::Undefined);
                    Ok(BuiltinOutcome::Direct(self.vm_array_slice(receiver,start,end)?))
                }else{
                    self.start_array_slice(module,receiver,argv)
                }
            }
            // `String.prototype.localeCompare` uses native ICU4X but must
            // sequence two observable guest ToString operations first.
            "String.localeCompare"=>{
                if matches!(receiver,Value::Null|Value::Undefined){
                    return Err("TypeError: String.localeCompare requires object-coercible receiver".into());
                }
                self.reflect_callback(module,
                    ReflectContinuation::StringLocaleCompare{
                        left:Value::Undefined,args:argv,phase:0},
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},
                    Value::Undefined,vec![receiver])
            },
            // Any other String.prototype method: ES §22.1.3 requires
            // RequireObjectCoercible(this) then ToString(this) BEFORE the
            // method body runs, and that conversion is observable. A String
            // wrapper object (`new String("x")`) therefore has to be coerced
            // through a guest `toString`/`valueOf`/`@@toPrimitive` call, which
            // cannot run synchronously inside the method body — park it and
            // re-enter the dispatch with the coerced text.
            //
            // `split`/`replace`/`replaceAll` are excluded on purpose: their
            // separator's `@@split`/`@@replace` lookup receives the UNCOERCED
            // receiver, so coercing first would reorder observable effects.
            // `localeCompare` sequences its own two ToStrings and is handled
            // above. `toString`/`valueOf` return the wrapper's
            // [[PrimitiveValue]] WITHOUT a guest call, so coercing them would
            // re-enter this very method and never terminate.
            m if m.starts_with("String.")
                && !matches!(m,"String.split"|"String.replace"|"String.replaceAll"
                    |"String.localeCompare"|"String.toString"|"String.valueOf")
                && self.reflect_object(&receiver) => {
                if matches!(receiver,Value::Null|Value::Undefined){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","String method receiver cannot be nullish")?));
                }
                self.reflect_callback(module,
                    ReflectContinuation::PortedStringReceiver{method:m.to_string(),args:argv},
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},
                    Value::Undefined,vec![receiver])
            }
            // --- String.prototype methods on primitive receivers ---
            "String.concat" | "String.includes" | "String.startsWith" |
            "String.endsWith" | "String.repeat" | "String.split" |
            "String.replace" | "String.replaceAll" | "String.normalize" | "String.toLowerCase" |
            "String.toUpperCase" | "String.toLocaleLowerCase" |
            "String.toLocaleUpperCase" => {
                if self.reflect_object(&receiver){
                    return self.reflect_callback(module,
                        ReflectContinuation::PortedStringReceiver{method:method.into(),args:argv},
                        Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},
                        Value::Undefined,vec![receiver]);
                }
                self.vm_ported_string_search(module,method,receiver,argv)
            }
            "String.charAt" => {
                let idx = argv.first().cloned().unwrap_or(Value::Int(0));
                if self.reflect_object(&idx){
                    return self.reflect_key_lookup(module,
                        "StringIndexFirst:String.charAt".into(),
                        vec![receiver,idx],0);
                }
                Ok(BuiltinOutcome::Direct(self.vm_string_char_at(receiver,idx)?))
            }
            "String.charCodeAt" => {
                let idx = argv.first().cloned().unwrap_or(Value::Int(0));
                if self.reflect_object(&idx){
                    return self.reflect_key_lookup(module,
                        "StringIndexFirst:String.charCodeAt".into(),
                        vec![receiver,idx],0);
                }
                Ok(BuiltinOutcome::Direct(self.vm_string_char_code_at(receiver,idx)?))
            }
            "String.codePointAt" => {
                let idx=argv.first().cloned().unwrap_or(Value::Undefined);
                if self.reflect_object(&idx){
                    return self.reflect_key_lookup(module,
                        "StringIndexFirst:String.codePointAt".into(),
                        vec![receiver,idx],0);
                }
                Ok(BuiltinOutcome::Direct(self.vm_string_code_point_at(receiver,idx)?))
            },
            "String.at" => {
                let idx=argv.first().cloned().unwrap_or(Value::Undefined);
                if self.reflect_object(&idx){
                    return self.reflect_key_lookup(module,
                        "StringIndexFirst:String.at".into(),
                        vec![receiver,idx],0);
                }
                Ok(BuiltinOutcome::Direct(self.vm_string_at(receiver,idx)?))
            },
            "String.trim"|"String.trimStart"|"String.trimEnd"=>{
                let leading=method!="String.trimEnd";
                let trailing=method!="String.trimStart";
                // Object receivers require observable ToString (including
                // @@toPrimitive, getters, proxies, and abrupt completion).
                // Reuse the already verified string-hint guest-call ABI.
                if self.reflect_object(&receiver){
                    return self.reflect_callback(module,
                        ReflectContinuation::StringTrim{leading,trailing},
                        Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},
                        Value::Undefined,vec![receiver]);
                }
                Ok(BuiltinOutcome::Direct(self.vm_string_trim(receiver,leading,trailing)?))
            },
            "String.padStart"|"String.padEnd" => self.string_pad_start(module,receiver,argv,method=="String.padStart"),
            "String.isWellFormed"|"String.toWellFormed" => {
                if matches!(receiver,Value::Null|Value::Undefined){
                    return Err("TypeError: String well-formed receiver is nullish".into());
                }
                let primitive=self.vm_primitive_wrapper_value(&receiver);
                if let Some(digits)=crate::vm::helpers::bigint_digits(&self.heap,&primitive){
                    let text=digits.to_string(); // release immutable heap borrow
                    return Ok(BuiltinOutcome::Direct(self.vm_string_well_formed(
                        Value::String(text.into()),method=="String.toWellFormed")?));
                }
                if self.reflect_object(&primitive){
                    return self.reflect_key_lookup(module,
                        format!("StringWellFormedToString:{method}"),
                        vec![Value::Undefined,primitive],0);
                }
                Ok(BuiltinOutcome::Direct(self.vm_string_well_formed(
                    primitive,method=="String.toWellFormed")?))
            },
            "String.indexOf"|"String.lastIndexOf" => {
                // Both arguments are coerced observably (searchString via
                // ToString, position via ToInteger), so the resumable effect
                // path owns them; primitives never park.
                self.vm_ported_string_search(module,method,receiver,argv)
            }
            "String.slice" => {
                let start = argv.first().cloned().unwrap_or(Value::Int(0));
                let end = match argv.get(1) {
                    Some(v) => v.clone(),
                    None => match &receiver {
                        Value::String(s) => Value::Int(s.encode_utf16().count() as i32),
                        _ => Value::Undefined,
                    },
                };
                if self.reflect_object(&start){
                    return self.reflect_key_lookup(module,
                        "StringIndexFirst:String.slice".into(),
                        vec![receiver,start,end],0);
                }
                if self.reflect_object(&end){
                    // Validate start's primitive ToNumber before invoking
                    // any observable end.valueOf/@@toPrimitive hooks.
                    crate::runtime::coercion::primitive_to_number(&start)
                        .ok_or("TypeError: cannot convert slice start to number")??;
                    return self.reflect_key_lookup(module,
                        "StringIndexSecond:String.slice".into(),
                        vec![receiver,end,start],0);
                }
                Ok(BuiltinOutcome::Direct(self.vm_string_slice(receiver,start,end)?))
            }
            "String.substring" => {
                let start = argv.first().cloned().unwrap_or(Value::Int(0));
                let end = argv.get(1).cloned().unwrap_or(Value::Undefined);
                if self.reflect_object(&start){
                    return self.reflect_key_lookup(module,
                        "StringIndexFirst:String.substring".into(),
                        vec![receiver,start,end],0);
                }
                if self.reflect_object(&end){
                    crate::runtime::coercion::primitive_to_number(&start)
                        .ok_or("TypeError: cannot convert substring start to number")??;
                    return self.reflect_key_lookup(module,
                        "StringIndexSecond:String.substring".into(),
                        vec![receiver,end,start],0);
                }
                Ok(BuiltinOutcome::Direct(self.vm_string_substring(receiver,start,end)?))
            }
            "String.split" => {
                let sep = argv.first().cloned().unwrap_or(Value::Undefined);
                let limit = argv.get(1).cloned().unwrap_or(Value::Undefined);
                Ok(BuiltinOutcome::Direct(self.vm_string_split(receiver, sep, limit)?))
            }
            "String.substr" => {
                let start=argv.first().cloned().unwrap_or(Value::Undefined);
                let length=argv.get(1).cloned().unwrap_or(Value::Undefined);
                // RequireObjectCoercible(this) precedes all argument coercion.
                if matches!(receiver,Value::Null|Value::Undefined){
                    return Err("TypeError: String.prototype.substr called on nullish receiver".into());
                }
                if self.reflect_object(&receiver){
                    return self.reflect_callback(module,
                        ReflectContinuation::StringSubstr{start,length},
                        Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},
                        Value::Undefined,vec![receiver]);
                }
                self.vm_string_substr_start(module,receiver,start,length)
            }
            "String.toString"|"String.valueOf" => {
                let v=self.vm_primitive_wrapper_value(&receiver);
                if !matches!(v,Value::String(_)|Value::Utf16String(_)){
                    return Err("TypeError: incompatible String prototype receiver".into());
                }
                Ok(BuiltinOutcome::Direct(v))
            },
            // --- Error.prototype.toString: "Name: message" (or just "Name") ---
            "ErrorProto.get stack" => {
                if !self.reflect_object(&receiver){return Err("TypeError: Error.prototype.stack getter requires object".into());}
                let Value::Object(o)=receiver else{
                    return Err("TypeError: Error.prototype.stack getter requires object".into());
                };
                let brand=crate::vm::helpers::shape_name_of(&self.heap,o)
                    .filter(|s|crate::vm::helpers::is_error_ctor(s));
                if self.vm_is_proxy(&Value::Object(o)) || brand.is_none() {
                    return Ok(BuiltinOutcome::Direct(Value::Undefined));
                }
                let kind=brand.unwrap();
                let text=self.error_to_string(o,&kind)?;
                Ok(BuiltinOutcome::Direct(Value::String(text.into())))
            }
            "ErrorProto.set stack" => {
                if !self.reflect_object(&receiver){return Err("TypeError: stack setter requires object".into());}
                let value=argv.first().cloned().unwrap_or(Value::Undefined);
                if !matches!(value,Value::String(_)|Value::Utf16String(_)){return Err("TypeError: stack setter requires string".into());}
                if receiver==Value::Object(self.builtin_proto_for("Error")){return Err("TypeError: cannot assign Error.prototype.stack".into());}
                self.reflect_suboperation(module,ReflectContinuation::ErrorStackDescriptor{receiver:receiver.clone(),value},
                    "Reflect.getOwnPropertyDescriptor",vec![receiver,Value::String("stack".into())])
            }
            "Error.toString" => {
                if !self.reflect_object(&receiver){return Err("TypeError: Error.prototype.toString requires object".into());}
                self.reflect_suboperation(module,ReflectContinuation::ErrorString{receiver:receiver.clone(),name:Value::Undefined,phase:0},
                    "Reflect.get",vec![receiver,Value::String("name".into())])
            }
            // --- Compiler-owned GetTemplateObject ---
            "TemplateGetObject" => Ok(BuiltinOutcome::Direct(self.vm_template_get_object(argv)?)),
            // RegExp is both a constructor and an ordinary callable.
            // Called without new, RegExp(re) preserves the original
            // RegExp object when flags are undefined and its intrinsic
            // constructor is in effect. Otherwise RegExpCreate is used.
            "RegExp" => {
                if let Some(Value::Object(o))=argv.first(){
                    // Callable RegExp can return a non-RegExp object whose
                    // @@match is truthy and whose constructor is RegExp.
                    // Only direct data reads are admitted here; getters and
                    // Proxy traps require a future suspended continuation.
                    if !self.regexp_slots.contains_key(&o.0)
                        && !self.vm_is_proxy(&Value::Object(*o))
                        && argv.get(1).is_none_or(|v|matches!(v,Value::Undefined)){
                        let input=Value::Object(*o);
                        let key=Value::Symbol(crate::runtime::symbol::well_known_symbol("match")
                            .ok_or("TypeError: missing Symbol.match")?);
                        if let crate::vm::ops_classes::PropOutcome::Value(m)=
                            self.vm_get_prop_or_accessor(input.clone(),key)?{
                            if !matches!(m,Value::Undefined)
                                &&crate::vm::helpers::to_boolean_heap(&self.heap,&m){
                                match self.vm_get_prop_or_accessor(input.clone(),Value::String("constructor".into()))?{
                                    crate::vm::ops_classes::PropOutcome::Value(Value::BuiltinMethod{method,..}) if method=="RegExp"=>
                                        return Ok(BuiltinOutcome::Direct(input)),
                                    crate::vm::ops_classes::PropOutcome::Getter(..)=>
                                        return Err("TypeError: RegExp-like constructor getter requires VM continuation".into()),
                                    _=>{},
                                }
                            }
                        }
                    }
                    if self.regexp_slots.contains_key(&o.0)
                        && argv.get(1).is_none_or(|v|matches!(v,Value::Undefined)){
                        let pattern=Value::Object(*o);
                        let ctor=match self.vm_get_prop_or_accessor(
                            pattern.clone(),Value::String("constructor".into()))?{
                            crate::vm::ops_classes::PropOutcome::Value(v)=>v,
                            crate::vm::ops_classes::PropOutcome::Getter(..)=>
                                return Err("VM continuation required for RegExp constructor getter".into())
                        };
                        if matches!(ctor,Value::BuiltinMethod{method,..} if method=="RegExp"){
                            return Ok(BuiltinOutcome::Direct(pattern));
                        }
                    }
                }
                Ok(BuiltinOutcome::Direct(self.vm_construct_builtin("RegExp",&argv)?))
            },
            // --- Global conversion functions ---
            "String"|"TemplateToString" => {
                if argv.is_empty() && method=="String"{
                    return Ok(BuiltinOutcome::Direct(Value::String(String::new().into())));
                }
                let v=argv.first().cloned().unwrap_or(Value::Undefined);
                if self.reflect_object(&v){
                    return self.reflect_key_lookup(module,"ToStringValue".into(),vec![Value::Undefined,v],0);
                }
                if matches!(v,Value::Symbol(_)) && method=="String" {
                    return Ok(BuiltinOutcome::Direct(Value::from_utf16_units(self.symbol_registry.descriptive_string(match v{Value::Symbol(id)=>id,_=>unreachable!()}))));
                }
                self.vm_finish_string_value(v)
            }
            "BigInt.asIntN"|"BigInt.asUintN"=>{
                let bits_arg=argv.first().cloned().unwrap_or(Value::Undefined);
                let bigint_arg=argv.get(1).cloned().unwrap_or(Value::Undefined);
                if self.reflect_object(&bits_arg){
                    return self.reflect_key_lookup(module,format!("R57Numeric:bits:{method}"),vec![Value::Undefined,bits_arg,bigint_arg],0);
                }
                if crate::vm::helpers::bigint_digits(&self.heap,&bits_arg).is_some(){return Err("TypeError: Cannot convert BigInt to number".into());}
                let raw=crate::vm::helpers::as_f64(&bits_arg)?;
                let bits=if raw.is_nan(){0.0}else{raw.trunc()};
                if !(0.0..=9007199254740991.0).contains(&bits){return Err("RangeError: invalid bits".into());}
                if self.reflect_object(&bigint_arg){
                    return self.reflect_key_lookup(module,format!("R57Numeric:bigint:{method}"),vec![Value::Number(bits),bigint_arg],0);
                }
                let v=&bigint_arg;
                let n=match v{
                    Value::Bool(b)=>num_bigint::BigInt::from(u8::from(*b)),
                    Value::String(s)=>crate::runtime::bigint::string_to_bigint(s)
                        .ok_or("SyntaxError: invalid BigInt literal")?,
                    Value::Utf16String(u)=>{
                        let s=String::from_utf16(u).map_err(|_|"SyntaxError: invalid BigInt literal")?;
                        crate::runtime::bigint::string_to_bigint(&s).ok_or("SyntaxError: invalid BigInt literal")?
                    },
                    _=>crate::vm::helpers::bigint_value(&self.heap,v)
                        .ok_or("TypeError: Cannot convert value to BigInt")?,
                };
                let n=crate::runtime::bigint::wrap_width(n,bits as u64,method=="BigInt.asIntN")?;
                Ok(BuiltinOutcome::Direct(self.vm_make_bigint(n.to_string())))
            }
            "BigInt" => {
                let value=argv.first().cloned().unwrap_or(Value::Undefined);
                if self.reflect_object(&value){
                    return self.reflect_key_lookup(module,"R57Numeric:BigInt".into(),vec![Value::Undefined,value],0);
                }
                let digits = match value {
                    Value::String(s) => crate::runtime::bigint::string_to_bigint(&s)
                        .ok_or_else(||"SyntaxError: invalid BigInt literal".to_string())?.to_string(),
                    Value::Utf16String(s) => {
                        let s=String::from_utf16(&s).map_err(|_|"SyntaxError: invalid BigInt literal".to_string())?;
                        crate::runtime::bigint::string_to_bigint(&s)
                            .ok_or_else(||"SyntaxError: invalid BigInt literal".to_string())?.to_string()
                    },
                    Value::Int(n) => n.to_string(),
                    Value::Float(n) | Value::Number(n) => {
                        crate::runtime::bigint::number_to_bigint(n)
                            .ok_or_else(||"RangeError: invalid BigInt number conversion".to_string())?.to_string()
                    },
                    Value::Bool(b) => if b {"1"}else{"0"}.to_string(),
                    Value::Object(o) if shape_name_ref(self,o)==Some("BigInt") => {
                        match heap_get(&self.heap,o)?.fields.first() {
                            Some(Value::String(s)) => s.clone(),
                            _=>return Err("TypeError: invalid BigInt object".into())
                        }.to_string()
                    },
                    _=>return Err("TypeError: Cannot convert value to BigInt".into()),
                };
                Ok(BuiltinOutcome::Direct(self.vm_make_bigint(digits)))
            }
            "Number.isNaN"|"Number.isFinite"|"Number.isInteger"|"Number.isSafeInteger"=>{
                let n=match argv.first(){
                    Some(Value::Int(i))=>Some(*i as f64),
                    Some(Value::Float(n)|Value::Number(n))=>Some(*n),
                    _=>None
                };
                let answer=n.is_some_and(|n|match method{
                    "Number.isNaN"=>n.is_nan(),
                    "Number.isFinite"=>n.is_finite(),
                    "Number.isInteger"=>n.is_finite()&&n.fract()==0.0,
                    _=>n.is_finite()&&n.fract()==0.0&&n.abs()<=9007199254740991.0,
                });
                Ok(BuiltinOutcome::Direct(Value::Bool(answer)))
            }
            // ES String.raw(template, ...substitutions). Observe property reads
            // in order and refuse guest accessor/ToPrimitive callbacks until
            // their continuation is installed; never fabricate results.
            "String.raw" => {
                use crate::vm::ops_classes::PropOutcome;
                let template=argv.first().cloned().unwrap_or(Value::Undefined);
                if matches!(template,Value::Undefined|Value::Null){
                    return Err("TypeError: String.raw requires a non-null template".into());
                }
                let get_data=|vm:&mut Self,from:Value,key:Value|->Result<Value,String>{
                    match vm.vm_get_prop_or_accessor(from,key)?{
                        PropOutcome::Value(v)=>Ok(v),
                        PropOutcome::Getter(..)=>Err(
                            "VM continuation required for String.raw property getter".into()),
                    }
                };
                let raw=get_data(self,template,Value::String("raw".into()))?;
                if matches!(raw,Value::Undefined|Value::Null){
                    return Err("TypeError: String.raw requires raw object".into());
                }
                let len_v=get_data(self,raw.clone(),Value::String("length".into()))?;
                if self.reflect_object(&len_v) {
                    return Err("VM continuation required for String.raw length ToPrimitive".into());
                }
                let length=crate::vm::helpers::as_f64(&len_v)?;
                let length=if length.is_nan()||length<=0.0{0usize}
                    else{length.trunc().min(9_007_199_254_740_991.0) as usize};
                if length==0{
                    return Ok(BuiltinOutcome::Direct(Value::String(String::new().into())));
                }
                // This protects against accidental giant host-side allocations.
                if length>1_000_000{
                    return Err("RangeError: String.raw exceeds allocation budget".into());
                }
                let mut result=Vec::<u16>::new();
                for i in 0..length{
                    let segment=get_data(self,raw.clone(),Value::String(i.to_string().into()))?;
                    if self.reflect_object(&segment){
                        return Err("VM continuation required for String.raw segment ToPrimitive".into());
                    }
                    let BuiltinOutcome::Direct(text)=self.vm_finish_string_value(segment)? else{
                        return Err("InternalError: String.raw segment suspended".into());
                    };
                    result.extend(text.string_units().ok_or("InternalError: String.raw segment string")?);
                    if i+1<length{
                        if let Some(subst)=argv.get(i+1){
                            if self.reflect_object(subst){
                                return Err("VM continuation required for String.raw substitution ToPrimitive".into());
                            }
                            let BuiltinOutcome::Direct(text)=self.vm_finish_string_value(subst.clone())? else{
                                return Err("InternalError: String.raw substitution suspended".into());
                            };
                            result.extend(text.string_units().ok_or("InternalError: String.raw substitution string")?);
                        }
                    }
                }
                Ok(BuiltinOutcome::Direct(Value::from_utf16_units(result)))
            }
            "String.fromCharCode"|"String.fromCodePoint"=>{
                let mut units=Vec::with_capacity(argv.len());
                for v in &argv{
                    if method=="String.fromCharCode"{
                        units.push(crate::vm::helpers::to_uint32(v)? as u16);
                    }else{
                        let n=crate::vm::helpers::as_f64(v)?;
                        if !n.is_finite()||n.fract()!=0.0||!(0.0..=1114111.0).contains(&n){
                            return Err("RangeError: invalid code point".into());
                        }
                        let n=n as u32;
                        if n<=0xffff{units.push(n as u16);}else{
                            let n=n-0x10000;
                            units.push((0xd800+(n>>10)) as u16);
                            units.push((0xdc00+(n&1023)) as u16);
                        }
                    }
                }
                Ok(BuiltinOutcome::Direct(match String::from_utf16(&units){
                    Ok(s)=>Value::String(s.into()),Err(_)=>Value::Utf16String(units.into())
                }))
            }
            "Number" => {
                use num_traits::ToPrimitive;
                if let Some(v)=argv.first().filter(|v|self.reflect_object(v)){
                    return self.reflect_key_lookup(module,"R57Numeric:Number".into(),vec![Value::Undefined,v.clone()],0);
                }
                let n=match argv.first(){
                    None=>0.0,
                    Some(v)=>if let Some(n)=crate::vm::helpers::bigint_value(&self.heap,v){
                        n.to_f64().ok_or("RangeError: cannot convert BigInt to Number")?
                    }else{crate::vm::helpers::as_f64(v)?}
                };
                Ok(BuiltinOutcome::Direct(Value::Float(n)))
            }
            "Boolean" => {
                let v = argv.first().cloned().unwrap_or(Value::Undefined);
                Ok(BuiltinOutcome::Direct(Value::Bool(crate::vm::helpers::to_boolean_heap(&self.heap,&v))))
            }
            // --- Symbol() and Object() constructors / statics ---
            "Symbol.for" => {
                let units=self.vm_symbol_key_units(argv.first().unwrap_or(&Value::Undefined))?;
                let id=self.symbol_registry.get_or_create(units,&mut self.next_symbol_id)?;
                Ok(BuiltinOutcome::Direct(Value::Symbol(id)))
            }
            "Symbol.keyFor" => {
                match argv.first(){
                    Some(Value::Symbol(id))=>Ok(BuiltinOutcome::Direct(
                        self.symbol_registry.key_for(*id).map(|u|Value::from_utf16_units(u.to_vec())).unwrap_or(Value::Undefined))),
                    _=>Ok(BuiltinOutcome::Raise(self.vm_make_error("TypeError","Symbol.keyFor requires a symbol")?)),
                }
            }
            "Symbol" => {
                let desc=match argv.first(){
                    None|Some(Value::Undefined)=>None,
                    Some(v)=>Some(self.vm_symbol_key_units(v)?),
                };
                let id=self.symbol_registry.create_local(desc,&mut self.next_symbol_id)?;
                Ok(BuiltinOutcome::Direct(Value::Symbol(id)))
            }
            "Object" => Ok(BuiltinOutcome::Direct(self.vm_construct_builtin("Object",&argv)?)),
            "Object.keys" => {
                let o = argv.first().cloned().unwrap_or(Value::Undefined);
                if self.vm_is_proxy(&o){return self.reflect_suboperation(module,ReflectContinuation::ProxyEnumStart(o.clone()),"Reflect.ownKeys",vec![o]);}

                // `vm_object_keys` allocates its result array without the
                // %Array.prototype% link every other array creator installs,
                // so the result answers `Array.isArray`/`length` but has no
                // `forEach`/`map`/`join`. Per spec the result IS an Array:
                // repair the [[Prototype]] here (only this dispatch's fresh
                // result flows through, so a guest-nulled array prototype is
                // never touched).
                let result=self.vm_object_keys(o)?;
                if let Value::Object(a)=&result {
                    if crate::vm::helpers::is_array(&self.heap,*a)
                        && crate::vm::helpers::proto_of(heap_get(&self.heap,*a)?).is_none(){
                        let proto=self.builtin_proto_for("Array");
                        set_proto_link(heap_get_mut(&mut self.heap,*a)?,Some(proto));
                    }
                }
                Ok(BuiltinOutcome::Direct(result))
            }
            "Object.getPrototypeOf" => {
                let o = argv.first().cloned().unwrap_or(Value::Undefined);
                if self.vm_is_proxy(&o){return self.vm_reflect_call(module,"Reflect.getPrototypeOf",&[o]);}

                Ok(BuiltinOutcome::Direct(self.vm_object_get_prototype_of(o)?))
            }
            "Object.create" => {
                let proto = argv.first().cloned().unwrap_or(Value::Undefined);
                let props = argv.get(1).cloned();
                let obj = match &proto {
                    Value::Null => self.vm_new_object()?,
                    Value::Object(_) => self.vm_new_object()?,
                    other => {
                        return Err(format!(
                            "TypeError: Object.create: prototype must be an object or null, got {other:?}"
                        ))
                    }
                };
                if let Value::Object(o) = &obj {
                    let p = match &proto {
                        Value::Null => None,
                        Value::Object(p) => Some(*p),
                        _ => None,
                    };
                    set_proto_link(heap_get_mut(&mut self.heap, *o)?, p);
                }
                if let Some(pv) = props {
                    if !matches!(pv, Value::Undefined) {
                        // The ordinary path is optimized. A callback-requiring
                        // descriptor continues from fully rooted Reflect state
                        // without repeating effects or executing AST code.
                        match self.vm_define_properties_ordinary(obj.clone(),pv.clone()) {
                            Ok(_)=>{},
                            Err(e) if Self::vm_define_many_can_resume(&e)=>
                                return self.vm_define_properties_resumable(module,obj,pv),
                            Err(e)=>return Err(e),
                        }
                    }
                }
                Ok(BuiltinOutcome::Direct(obj))
            }
            "Object.getOwnPropertySymbols" => {
                let o=argv.first().cloned().unwrap_or(Value::Undefined);
                if matches!(o,Value::Null|Value::Undefined){return Err("TypeError: cannot convert null or undefined to object".into());}
                if !self.reflect_object(&o){return Ok(BuiltinOutcome::Direct(self.vm_array_from_values(vec![])?));}
                self.reflect_suboperation(module,ReflectContinuation::ProxySymbols,"Reflect.ownKeys",vec![o])
            }
            "Object.getOwnPropertyNames" => {
                let o = argv.first().cloned().unwrap_or(Value::Undefined);
                if self.vm_is_proxy(&o){return self.reflect_suboperation(module,ReflectContinuation::ProxyNames,"Reflect.ownKeys",vec![o]);}

                Ok(BuiltinOutcome::Direct(self.vm_object_get_own_property_names(o)?))
            }
            "Object.setPrototypeOf" => {
                let o=argv.first().cloned().unwrap_or(Value::Undefined);
                let p=argv.get(1).cloned().unwrap_or(Value::Undefined);
                if self.vm_is_proxy(&o){
                    return self.reflect_suboperation(module,ReflectContinuation::ObjectProxyResult(o.clone()),"Reflect.setPrototypeOf",vec![o,p]);
                }
                // RequiresObjectCoercible(o), then the prototype must be an
                // Object or null. A builtin function IS an Object, so a
                // `Value::BuiltinMethod` prototype is legal; `vm_set_proto`
                // records it on the class object's «super» slot.
                if matches!(o,Value::Null|Value::Undefined)
                    || !matches!(p,Value::Null|Value::Object(_)|Value::BuiltinMethod{..})
                {
                    return Err("TypeError: invalid Object.setPrototypeOf arguments".into());
                }
                if let Value::Object(r)=&o {
                    if Some(r)==self.builtin_protos.get("ObjectPrototype") && p!=Value::Null {
                        return Err("TypeError: immutable prototype".into());
                    }
                    self.vm_set_proto(o.clone(),p)?;
                }
                Ok(BuiltinOutcome::Direct(o))
            }
            "Object.freeze" | "Object.seal" | "Object.preventExtensions" |
            "Object.isExtensible" | "Object.isSealed" | "Object.isFrozen" => {
                let o=argv.first().cloned().unwrap_or(Value::Undefined);
                if self.vm_is_proxy(&o){
                    match method{
                        "Object.isExtensible"=>return self.vm_reflect_call(module,"Reflect.isExtensible",&[o]),
                        "Object.preventExtensions"=>return self.reflect_suboperation(module,ReflectContinuation::ObjectProxyResult(o.clone()),"Reflect.preventExtensions",vec![o]),
                        _=>return self.proxy_integrity_start(module,o,method),
                    }
                }
                Ok(BuiltinOutcome::Direct(self.vm_object_integrity(o,method.strip_prefix("Object.").unwrap())?))
            }
            "Object.is" => {
                let (a, b) = (argv.first().cloned(), argv.get(1).cloned());
                Ok(BuiltinOutcome::Direct(Value::Bool(
                    crate::vm::helpers::same_value_heap(
                        &self.heap,
                        &a.unwrap_or(Value::Undefined),
                        &b.unwrap_or(Value::Undefined),
                    ),
                )))
            }
            "Object.assign" => {
                let target=argv.first().cloned().unwrap_or(Value::Undefined);
                if matches!(target,Value::Null|Value::Undefined){
                    return Err("TypeError: Object.assign target is null or undefined".into());
                }
                let target=if self.reflect_object(&target){target}else{
                    self.vm_wrap_primitive(target)?
                };
                self.object_assign_next_source(module,ObjectAssignState{
                    target,sources:argv.iter().skip(1).cloned().collect(),
                    source_index:0,keys:Vec::new(),key_index:0,
                })
            }
            "Object.values" | "Object.entries" => {
                let target=argv.first().cloned().unwrap_or(Value::Undefined);
                if matches!(target,Value::Undefined|Value::Null){
                    return Err("TypeError: Object.values/entries nullish receiver".into());
                }
                let mut state=ObjectEnumState{
                    target:target.clone(),keys:vec![],index:0,values:vec![],
                    entries:method=="Object.entries",
                };
                if !self.reflect_object(&target) {
                    if matches!(target,Value::String(_)|Value::Utf16String(_)){
                        let names=Self::primitive_string_names(&target,false)
                            .ok_or("missing string exotic own keys")?;
                        state.keys=names.into_iter().map(|s| Value::String(s.into())).collect();
                    }
                    self.vm_object_enum_next(module,state)
                } else {
                    self.reflect_suboperation(
                        module,ReflectContinuation::ObjectEnum{
                            state,stage:ObjectEnumStage::Keys,
                        },"Reflect.ownKeys",vec![target],
                    )
                }
            }
            // --- Math statics (f64, matching node for the common cases) ---
            "Math.sumPrecise"=>self.vm_iterable_collect_start(module,argv.first().cloned().unwrap_or(Value::Undefined),"sumPrecise",Value::Undefined),
            m if m.starts_with("Math.") => {
                let f = &m[5..];
                let r = if f=="random" {
                    // Preserve existing VM random policy.
                    let x = (self.next_symbol_id.wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407)) >> 11;
                    self.next_symbol_id = self.next_symbol_id.wrapping_add(1);
                    (x as f64) / ((1u64 << 53) as f64)
                } else if matches!(f,"min"|"max"|"hypot") {
                    let nums=argv.iter().map(crate::vm::helpers::to_number).collect::<Result<Vec<_>,_>>()?;
                    crate::runtime::math::variadic(f,&nums)
                } else {
                    let x=crate::vm::helpers::to_number(argv.first().unwrap_or(&Value::Undefined))?;
                    let y=if matches!(f,"atan2"|"pow"|"imul") {
                        crate::vm::helpers::to_number(argv.get(1).unwrap_or(&Value::Undefined))?
                    } else {0.};
                    crate::runtime::math::scalar(f,x,y)?
                };
                Ok(BuiltinOutcome::Direct(crate::vm::helpers::num_value(r)))
            }
            // --- JSON statics ---
            // RawJSON has an engine-only internal brand, a null prototype,
            // a frozen enumerable own 'rawJSON' data property, and retains the
            // validated JSON *source* rather than reparsing into f64.
            "JSON.isRawJSON" => {
                let branded=matches!(argv.first(),Some(Value::Object(o)) if
                    crate::vm::helpers::shape_name_of(&self.heap,*o).as_deref()==Some("RawJSON")
                    && !self.vm_is_proxy(&Value::Object(*o)));
                Ok(BuiltinOutcome::Direct(Value::Bool(branded)))
            }
            "JSON.rawJSON" => {
                let v=argv.first().cloned().unwrap_or(Value::Undefined);
                if matches!(v,Value::Symbol(_)){
                    return Err("TypeError: cannot convert Symbol to JSON text".into());
                }
                // JSON.rawJSON must perform the observable ToString operation.
                // Use the VM's existing resumable ToPrimitive lookup for object
                // arguments (including getters, @@toPrimitive, arrays and
                // overridden toString). Never invoke guest code reentrantly
                // or convert an object with host Rust formatting.
                if self.reflect_object(&v) {
                    return self.reflect_key_lookup(module,"JSONRawText".into(),
                        vec![Value::Undefined,v],0);
                }
                let BuiltinOutcome::Direct(text)=self.vm_finish_string_value(v)? else{
                    return Err("InternalError: rawJSON text conversion suspended".into());
                };
                let text=match text{
                    Value::String(s)=>s,
                    Value::Utf16String(u)=>String::from_utf16(&u)
                        .map_err(|_|"SyntaxError: invalid JSON raw text")?.into(),
                    _=>return Err("InternalError: rawJSON ToString did not produce text".into())
                };
                self.vm_allocate_raw_json(text.to_string())
            }
            "JSON.stringify" => {
                let v = argv.first().cloned().unwrap_or(Value::Undefined);
                // A callable top-level value (or a nested one reached through
                // the sentinel) has no JSON representation: the result is the
                // VALUE undefined, not the string "undefined" (ES §24.5.2).
                // The sentinel is unambiguous — a real string is always
                // emitted quoted.
                self.vm_json_stringify_start(
                    module,v,
                    argv.get(1).cloned().unwrap_or(Value::Undefined),
                    argv.get(2).cloned().unwrap_or(Value::Undefined),
                )
            }
            "JSON.parse" => {
                let input = argv.first().cloned().unwrap_or(Value::Undefined);
                let reviver = argv.get(1).cloned().unwrap_or(Value::Undefined);
                if let Value::String(s) = &input {
                    return self.vm_json_parse_text(module,s.to_string(),reviver);
                }
                // ES JSON.parse first performs observable ToString on its input.
                // The existing callback-capable String conversion preserves
                // @@toPrimitive, valueOf/toString ordering and abrupt effects.
                self.reflect_callback(
                    module, ReflectContinuation::JsonParseText{reviver},
                    Value::BuiltinMethod {
                        receiver: Box::new(Value::Null),
                        method: "TemplateToString".into(),
                    },
                    Value::Undefined, vec![input],
                )
            }
            // Date as a function ignores all arguments and returns a current
            // date string. Construction is handled by the existing new path.
            "Date"=>Ok(BuiltinOutcome::Direct(Value::String(
                crate::runtime::date::date_to_string(self.vm_date_now()).into()
            ))),
            // --- Date statics (ES §21.4.3/§21.4.4) ---
            // `Date.now()`: the current time in ms since the epoch. The
            // engine is deterministic, so the clock is a fixed reference
            // instant advanced by a monotonic counter: every call returns a
            // strictly later value (tests only check `> 0` / ordering), and
            // repeated runs of the same program observe the same sequence.
            "Date.now" => {
                let now = self.vm_date_now();
                Ok(BuiltinOutcome::Direct(crate::vm::helpers::num_value(now)))
            }
            // `Date.parse(v)`: the ISO-8601 subset implemented by
            // `date_parse_iso` (NaN on anything else), matching `new Date(s)`.
            "Date.parse" => self.start_date_parse(module,argv.first().cloned().unwrap_or(Value::Undefined)),
            // the UTC time value of the given components.
            "Date.UTC" => self.start_date_utc(module,argv),
            // --- Date.prototype methods (ES §21.4.4) ---
            "DateProto.toTemporalInstant"=>{
                // Reuse canonical Temporal.Instant construction. Date values
                // are TimeClip-normalized integral milliseconds, and the
                // nanosecond conversion is exact in i128 throughout ±8.64e15.
                let t=self.vm_date_method(receiver,"getTime",&[])?;
                let n=crate::runtime::coercion::primitive_to_number(&t)
                    .ok_or("TypeError: invalid Date internal slot")??;
                if !n.is_finite(){return Err("RangeError: invalid time value".into());}
                let nanoseconds=(n as i128)*1_000_000;
                let bigint=self.vm_make_bigint(nanoseconds.to_string());
                Ok(BuiltinOutcome::Direct(self.temporal_construct("Instant",&[bigint])?))
            }
            "DateProto.[Symbol.toPrimitive]"=>self.start_date_primitive(module,receiver,argv),
            m if m.starts_with("DateProto.") => {
                let meth = &m["DateProto.".len()..];
                if meth.starts_with("set"){
                    self.start_date_setter(module,receiver,meth,argv)
                }else if meth=="toJSON"{
                    self.start_date_json(module,receiver)
                }else{
                    let v=self.vm_date_method(receiver,meth,&argv)?;
                    Ok(BuiltinOutcome::Direct(v))
                }
            }
            // --- iterator protocol helpers ---
            "ArrayProto.values" | "ArrayProto.keys" | "ArrayProto.entries" => {
                if matches!(receiver,Value::Null|Value::Undefined){
                    return Err("TypeError: Array iterator method called on null/undefined".into());
                }
                let kind=method.strip_prefix("ArrayProto.").unwrap();
                Ok(BuiltinOutcome::Direct(
                    self.make_array_iterator_kind(receiver,kind)
                ))
            }
            "IteratorSelf" => Ok(BuiltinOutcome::Direct(receiver)),
            "StringProto.values" => {
                // %String.prototype%[@@iterator] works on every coercible
                // receiver: ToString is observable for objects, not for
                // primitive strings/numbers/booleans. Never invoke guest
                // callbacks synchronously from an internal builtin.
                if matches!(receiver,Value::Null|Value::Undefined){
                    return Err("TypeError: String iterator receiver is nullish".into());
                }
                let primitive=self.vm_primitive_wrapper_value(&receiver);
                if self.reflect_object(&primitive){
                    return self.reflect_key_lookup(module,
                        "StringIteratorToString".into(),
                        vec![Value::Undefined,primitive],0);
                }
                let BuiltinOutcome::Direct(text)=self.vm_finish_string_value(primitive)? else{
                    return Err("InternalError: StringIterator conversion suspended".into());
                };
                Ok(BuiltinOutcome::Direct(self.make_string_iterator_value(text)))
            },
            // --- indirect eval: global scope (frame env None → global env) ---
            "eval" => {
                let v = argv.first().cloned().unwrap_or(Value::Undefined);
                if !matches!(v, Value::String(_)) {
                    // eval(non-string) returns the argument unchanged.
                    return Ok(BuiltinOutcome::Direct(v));
                }
                let src = match &v {
                    Value::String(s) => s.clone(),
                    _ => return Ok(BuiltinOutcome::Direct(v)),
                };
                // Indirect eval: global scope (frame env None → global env) and
                // always sloppy (ES PerformEval — `strictEval` is false), so
                // `strict` is false here regardless of the caller.
                let home=self.vm_current_guest_realm();
                let this_val = self.vm_global_for_realm(home).unwrap_or(Value::Undefined);
                match self.vm_eval(&src, None, this_val, false) {
                    Ok(true) => Ok(BuiltinOutcome::Pushed),
                    Ok(false) => Ok(BuiltinOutcome::Direct(Value::Undefined)),
                    Err(thrown) => {
                        // Propagate the eval'd code's abrupt completion as a
                        // JS exception through the handler table.
                        self.unwind(module, thrown)?;
                        Ok(BuiltinOutcome::Pushed)
                    }
                }
            }
            // Dynamic function-kind constructors are ordinary callable
            // constructors as well as `new` targets. Reuse the shared
            // VM compiler and realm-aware closure installation; it must
            // install the merged module BEFORE constructing the closure.
            "GeneratorFunction"|"AsyncFunction"|"AsyncGeneratorFunction"=>{
                let kind=crate::vm::ops_classes::function_kind_prefix(method)
                    .ok_or("invalid dynamic function kind")?;
                Ok(BuiltinOutcome::Direct(self.vm_construct_function_kind(kind,&argv)?))
            }
            // Canonical CreateDynamicFunction path shared with `new Function`
            // and class `extends Function` super-construction. Importantly,
            // vm_construct_function_kind installs the newly merged function
            // arena BEFORE vm_closure_env reads function-name/arity metadata:
            // the duplicated inline path did it after allocation, creating
            // every dynamic Function with an incorrect own `length: 0`.
            "Function" => Ok(BuiltinOutcome::Direct(
                self.vm_construct_function_kind("function", &argv)?
            )),
            // --- Error constructors (callable with or without `new`) ---
            m if crate::vm::helpers::is_error_ctor(m) =>
                if m=="SuppressedError"{self.vm_suppressed_construct_guest(module,argv,None)}else{self.error_ctor_start(module,m,argv,None)},
            // %ThrowTypeError%: the restricted-function-properties poison
            // pill. Every call — including the getter/setter the VM installs
            // for a strict function's `caller`/`callee` — is a TypeError.
            "ThrowTypeError" => Err("TypeError: 'caller', 'callee', and 'arguments' properties may not be accessed on strict mode functions or the arguments objects for calls to them".into()),
            other => {
                let _ = module;
                Err(format!("TypeError: unknown builtin method: {other}"))
            }
        }
    }
}

/// State of CreateListFromArrayLike for Reflect.apply/construct.
#[derive(Debug,Clone)]
pub(crate) struct ReflectArgs {
    target:Value,
    receiver:Value,
    source:Value,
    construct:bool,
    own_keys:bool,
    length:usize,
    values:Vec<Value>,
}
impl ReflectArgs {
    fn visit_values(&self,mut f:impl FnMut(&Value)){
        for v in [&self.target,&self.receiver,&self.source]{f(v);}
        for v in &self.values{f(v);}
    }
    fn visit_values_mut(&mut self,mut f:impl FnMut(&mut Value)){
        for v in [&mut self.target,&mut self.receiver,&mut self.source]{f(v);}
        for v in &mut self.values{f(v);}
    }
}
/// Prototype/integrity proxy dispatch uses the existing guest continuation
/// stack. Post-trap checks observe the target's current internal methods.
#[derive(Debug,Clone,Copy)]
pub(crate) enum ProxyMetaOp { GetPrototype, SetPrototype, IsExtensible, PreventExtensions }
impl ProxyMetaOp {
    fn trap(self)->&'static str {
        match self {
            Self::GetPrototype=>"getPrototypeOf",Self::SetPrototype=>"setPrototypeOf",
            Self::IsExtensible=>"isExtensible",Self::PreventExtensions=>"preventExtensions",
        }
    }
    fn method(self)->&'static str{
        match self{
            Self::GetPrototype=>"Reflect.getPrototypeOf",Self::SetPrototype=>"Reflect.setPrototypeOf",
            Self::IsExtensible=>"Reflect.isExtensible",Self::PreventExtensions=>"Reflect.preventExtensions",
        }
    }
    fn from_method(method:&str)->Option<Self>{
        Some(match method {
            "Reflect.getPrototypeOf"=>Self::GetPrototype,"Reflect.setPrototypeOf"=>Self::SetPrototype,
            "Reflect.isExtensible"=>Self::IsExtensible,"Reflect.preventExtensions"=>Self::PreventExtensions,
            _=>return None,
        })
    }
}
/// Rooted, exactly-once ToString/ToNumber/IsRegExp progression for
/// String prototype methods with observable guest arguments.
#[derive(Debug,Clone)]
pub(crate) struct PortedStringEffectState {
    method:String,
    receiver:Value,
    args:Vec<Value>,
    index:usize,
}
impl PortedStringEffectState{
    fn visit_values(&self,mut f:impl FnMut(&Value)){
        f(&self.receiver);
        for a in &self.args{f(a);}
    }
    fn visit_values_mut(&mut self,mut f:impl FnMut(&mut Value)){
        f(&mut self.receiver);
        for a in &mut self.args{f(a);}
    }
}
#[derive(Debug,Clone,Copy)]
pub(crate) enum PortedStringEffectPhase{
    IsRegExp,SearchText,PositionNumber,RepeatNumber,NormalizeForm,ConcatArgument,
}
#[derive(Debug,Clone)]
pub(crate) struct ProxyMetaState {
    op:ProxyMetaOp, target:Value, handler:Value, proto:Value, result:Value,
}
impl ProxyMetaState{
    fn args(&self)->Vec<Value>{
        let mut args=vec![self.target.clone()];
        if matches!(self.op,ProxyMetaOp::SetPrototype){args.push(self.proto.clone());}
        args
    }
}
#[derive(Debug,Clone,Copy)]
pub(crate) enum ProxyMetaStage { TrapLookup, TrapResult, TargetExtensible, TargetPrototype, Forward }
/// Ordinary property proxy traps retain the original receiver and key.
#[derive(Debug,Clone)]
pub(crate) struct ProxyPropertyState {
    method:String, args:Vec<Value>, handler:Value, result:Value,
}
#[derive(Debug,Clone,Copy)]
pub(crate) enum ProxyPropertyStage { Lookup, Result, Descriptor, Extensible, Forward }
#[derive(Debug,Clone)]
pub(crate) struct ProxyDescriptorState{
    target:Value, handler:Value, key:Value, proposed:Value, result:Value, old:Value, get:bool, extensible:bool,
}
impl ProxyDescriptorState {
    fn visit_values(&self,mut f:impl FnMut(&Value)){for v in [&self.target,&self.handler,&self.key,&self.proposed,&self.result,&self.old]{f(v);}}
    fn visit_values_mut(&mut self,mut f:impl FnMut(&mut Value)){for v in [&mut self.target,&mut self.handler,&mut self.key,&mut self.proposed,&mut self.result,&mut self.old]{f(v);}}
}
#[derive(Debug,Clone,Copy)]
pub(crate) enum ProxyDescriptorStage { Lookup, Result, Old, Extensible, Forward }
#[derive(Debug,Clone,PartialEq,Eq,Hash)]
enum ProxyKeyIdentity{String(Vec<u16>),Symbol(u64)}
impl ProxyKeyIdentity{
    fn of(v:&Value)->Result<Self,String>{
        match v{
            Value::String(s)=>Ok(Self::String(s.encode_utf16().collect())),
            Value::Utf16String(s)=>Ok(Self::String(s.to_vec())),
            Value::Symbol(s)=>Ok(Self::Symbol(*s)),
            _=>Err("TypeError: ownKeys element must be string or symbol".into()),
        }
    }
}
#[derive(Debug,Clone)]
pub(crate) struct ProxyKeysState{
    target:Value, handler:Value, keys:Vec<Value>, target_keys:Vec<Value>, index:usize, extensible:bool,
    unique:std::collections::HashSet<ProxyKeyIdentity>, missing_protected:bool,
}
impl ProxyKeysState{
    fn visit_values(&self,mut f:impl FnMut(&Value)){f(&self.target);f(&self.handler);for v in self.keys.iter().chain(self.target_keys.iter()){f(v);}}
    fn visit_values_mut(&mut self,mut f:impl FnMut(&mut Value)){f(&mut self.target);f(&mut self.handler);for v in self.keys.iter_mut().chain(self.target_keys.iter_mut()){f(v);}}
}
#[derive(Debug,Clone,Copy)]
pub(crate) enum ProxyKeysStage { Lookup, TrapResult, Extensible, TargetKeys, TargetDescriptor, Forward }
#[derive(Debug,Clone)]
pub(crate) struct ProxyEnumState { target:Value, keys:Vec<Value>, result:Vec<Value>, index:usize }
#[derive(Debug,Clone)]
pub(crate) struct ProxyCallState{
    target:Value,handler:Value,receiver:Value,args:Vec<Value>,
}
impl ProxyCallState{
    fn visit_values(&self,mut f:impl FnMut(&Value)){for v in [&self.target,&self.handler,&self.receiver]{f(v);}for v in &self.args{f(v);}}
    fn visit_values_mut(&mut self,mut f:impl FnMut(&mut Value)){for v in [&mut self.target,&mut self.handler,&mut self.receiver]{f(v);}for v in &mut self.args{f(v);}}
}
#[derive(Debug,Clone)]
pub(crate) struct ProxyIntegrityState {
    target:Value, keys:Vec<Value>, index:usize, frozen:bool, test:bool,
}
#[derive(Debug,Clone,Copy)]
pub(crate) enum ProxyIntegrityStage { Extensible, Prevented, Keys, Descriptor, Defined }
/// Parked ordinary Reflect operation. Values remain visible to the VM
/// collector; callback completion never replays a previous getter.
#[derive(Debug,Clone)]
pub(crate) struct InstantFormatState{
    instant:temporal_rs::Instant,source:Value,
    prepared:crate::runtime::temporal::InstantFormat,field:usize,
}
#[derive(Debug,Clone)]
pub(crate) struct InstantConvertState{
    op:String,left:Option<temporal_rs::Instant>,remaining:Option<Value>,options:Value,
}
#[derive(Debug,Clone)]
pub(crate) struct InstantRoundState{
    instant:temporal_rs::Instant,source:Value,
    prepared:crate::runtime::temporal::InstantRound,field:usize,
}
#[derive(Debug,Clone)]
pub(crate) struct InstantDifferenceState{
    left:temporal_rs::Instant,right:temporal_rs::Instant,since:bool,source:Value,
    prepared:crate::runtime::temporal::PreparedDifference,field:usize,
}
#[derive(Debug,Clone)]
pub(crate) enum DurationAction{
    From,Arithmetic{left:crate::runtime::temporal::NativeTemporal,subtract:bool},
    With{base:temporal_rs::Duration},
}
#[derive(Debug,Clone)]
pub(crate) struct DurationReadState{
    action:DurationAction,source:Value,field:usize,provided:bool,fields:[i128;10],
}
#[derive(Debug,Clone)]
pub(crate) struct InstantLocaleList{
    ns:i128,source:Value,options:Value,index:u64,length:u64,selected:Option<String>,
}
#[derive(Debug,Clone)]
pub(crate) struct InstantLocaleOptions{
    ns:i128,locale:String,source:Value,field:usize,
    prepared:crate::runtime::intl_datetime::DateTimeOptions,
}
/// Parked ordered Number-hint ToPrimitive operands and next effect phase.
/// Values remain visible to moving GC while guest callbacks are suspended.
#[derive(Debug,Clone)]
pub(crate) struct RelationalState {
    left:Value,right:Value,op:crate::vm::helpers::CmpOp,side:u8,stage:u8,
}

/// Generic Array.prototype.splice state. No host interpreter fallback.
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub(crate) enum SpliceStage {
    Length, Start, Delete, NumericLookup(u8), NumericCall(u8),
    Constructor, Species, Constructed, RemovedHas, RemovedGet, RemovedDefine,
    RemovedLength, MoveHas, MoveGet, MoveSet, MoveDelete,
    TailDelete, InsertSet, FinalLength,
}
/// The native RegExp protocol guest machine uses no unrooted JS heap
/// references. The subject, RegExp, prior lastIndex and exec result stay in
/// the pending Reflect frame across nested property traps and callback frames.
#[derive(Debug,Clone)]
pub(crate) struct RegExpSymbolState {
    receiver:Value,
    input:Value,
    search:bool,
    global:bool,
    unicode:bool,
    previous:Value,
    result:Value,
    matches:Vec<Vec<u16>>,
}
#[derive(Debug,Clone,Copy)]
pub(crate) enum RegExpSymbolPhase {
    Flags,FlagsString,Reset,ExecMethod,ExecResult,MatchElement,MatchString,
    MatchIndex,MatchIndexCoerced,MatchAdvance,
    SearchPrev,SearchReset,SearchAfter,SearchRestore,SearchIndex
}

/// Guest RegExpExec continuation for ordinary (non-global) replacement
/// results. All object values that survive a guest call are exposed to
/// both GC root visitor variants.
#[derive(Debug,Clone)]
pub(crate) struct RegExpReplaceGuestState {
    rx:Value,input:Value,replacement:Value,result:Value,
    matched:Vec<u16>,captures:Vec<Option<Vec<u16>>>,
    capture_count:usize,capture_index:usize,position:usize,
    global:bool,unicode:bool,results:Vec<Value>,processed:usize,
    output:Vec<u16>,cursor:usize,
    named_groups:Value,named_index:usize,named_output:Vec<u16>,
}
#[derive(Debug,Clone,Copy)]
pub(crate) enum RegExpReplaceGuestPhase {
    Flags,FlagsString,GlobalReset,ExecLookup,ExecResult,
    GlobalMatched,GlobalMatchedString,GlobalLastIndex,
    GlobalLastIndexNumber,GlobalAdvanceSet,
    Length,LengthNumber,Matched,MatchedString,
    Index,IndexNumber,Capture,CaptureString,Groups,
    CallbackResult,CallbackText,NamedCapture,NamedCaptureText,
}

/// Resumable RegExp.prototype[@@split] ES algorithm. Constructor/species,
/// RegExpExec, lastIndex access and result captures may all run guest code.
#[derive(Debug,Clone)]
pub(crate) struct RegExpSplitState {
    rx:Value,input:Value,limit:Value,ctor:Value,splitter:Value,result:Value,
    flags:Vec<u16>,unicode:bool,limit_num:usize,size:usize,p:usize,q:usize,
    capture_count:usize,capture_index:usize,output:Vec<Value>,
}
#[derive(Debug,Clone,Copy)]
pub(crate) enum RegExpSplitPhase {
    Constructor,Species,Flags,FlagsText,Constructed,Limit,LimitNumber,
    SetIndex,ExecMethod,ExecResult,LastIndex,LastIndexNumber,
    CaptureLength,CaptureLengthNumber,CaptureValue,
}


/// RegExp @@matchAll initialization and lazy RegExp String Iterator .next().
/// JS fields are rooted in both canonical GC visitor modes.
#[derive(Debug,Clone)]
pub(crate) struct RegExpMatchAllState {
    rx:Value,input:Value,ctor:Value,matcher:Value,pattern:Value,
    flags:Vec<u16>,last_index:u64,global:bool,unicode:bool,
}
#[derive(Debug,Clone,Copy)]
pub(crate) enum RegExpMatchAllPhase {
    Constructor,Species,Flags,FlagsText,IsRegExp,PatternText,Constructed,
    LastIndex,LastIndexNumber,WriteIndex,
}
#[derive(Debug,Clone)]
pub(crate) struct RegExpMatchAllNextState {
    iterator:Value,matcher:Value,input:Value,result:Value,unicode:bool,
}
#[derive(Debug,Clone,Copy)]
pub(crate) enum RegExpMatchAllNextPhase {
    ExecMethod,ExecResult,MatchElement,MatchString,
    LastIndex,LastIndexNumber,WriteIndex,
}
#[derive(Debug,Clone)]
pub(crate) struct StringMatchAllState {
    receiver:Value,search:Value,regex:bool,rx:Value,
}
#[derive(Debug,Clone,Copy)]
pub(crate) enum StringMatchAllPhase {
    IsRegExp,Flags,FlagsText,GetMethod,ReceiverText,
    PatternText,RegExpInvoke,
}

/// String.prototype.replace/replaceAll with an actual JavaScript callback.
/// Positions and UTF-16 output live in the continuation; all persistent
/// JS values are exposed to the moving-GC visitor in both modes.
#[derive(Debug,Clone)]
pub(crate) struct StringLiteralReplacerState {
    source:Value,needle:Value,callback:Value,
    positions:Vec<usize>,next:usize,cursor:usize,output:Vec<u16>,
}
#[derive(Debug,Clone,Copy)]
pub(crate) enum StringLiteralReplacerPhase {
    CallbackResult,CoercedResult,
}

/// Array.prototype.fill is observable even for generic receivers.
/// Capture all operands for moving-GC-safe continuations.
#[derive(Debug,Clone)]
pub(crate) struct ArrayFillGuestState{
    target:Value,value:Value,start:Value,end:Value,
    length:usize,index:usize,final_index:usize,
}
#[derive(Debug,Clone,Copy)]
pub(crate) enum ArrayFillGuestPhase{
    Length,LengthCoerced,StartCoerced,EndCoerced,Set,
}

/// ES2023 generic non-mutating Array methods: all indexed Gets,
/// length getters and numeric argument conversions are VM continuations.
#[derive(Clone,Debug)]
pub(crate) struct ArrayCopyGuestState {
    method:String,target:Value,args:Vec<Value>,
    length:usize,start:usize,delete:usize,
    replace_index:Option<usize>,result_len:usize,index:usize,
    output:Vec<Value>,
}
#[derive(Clone,Copy,Debug)]
pub(crate) enum ArrayCopyGuestPhase {
    Length,LengthCoerced,FirstCoerced,SecondCoerced,Element,
}

/// Array.prototype.toLocaleString: each indexed Get, each element's
/// toLocaleString Get/Call, and each result's ToString are observable
/// guest operations. Retain the original target and current element
/// across callbacks and moving-GC relocation.
#[derive(Debug,Clone)]
pub(crate) struct ArrayLocaleState {
    target:Value,
    element:Value,
    locale_args:Vec<Value>,
    length:usize,
    index:usize,
    output:Vec<u16>,
}
#[derive(Debug,Clone,Copy)]
pub(crate) enum ArrayLocalePhase {
    Length, Element, Method, Called, Coerced,
}

/// Root the uncoerced String.replace/replaceAll operands while guest
/// @@match, flags, @@replace, or ToString operations suspend the VM.
#[derive(Debug,Clone)]
pub(crate) struct StringReplaceState {
    receiver:Value, search:Value, replacement:Value, all:bool,
}
#[derive(Debug,Clone,Copy)]
pub(crate) enum StringReplacePhase {
    IsRegExp,Flags,FlagsText,GetMethod,
    ReceiverText,SearchText,ReplacementText,
}
#[derive(Debug,Clone)]
pub(crate) struct SpliceState {
    target:Value, args:Vec<Value>, result:Value, source:Value, constructor:Value,
    stage:SpliceStage, numeric_target:u8, len:usize, start:usize,
    delete:usize, insert:usize, total:usize, cursor:usize, from:usize, to:usize,
}
impl SpliceState{
    fn visit_values(&self,mut f:impl FnMut(&Value)){
        for v in [&self.target,&self.result,&self.source,&self.constructor]{f(v);}
        for v in &self.args{f(v);}
    }
    fn visit_values_mut(&mut self,mut f:impl FnMut(&mut Value)){
        for v in [&mut self.target,&mut self.result,&mut self.source,&mut self.constructor]{f(v);}
        for v in &mut self.args{f(v);}
    }
}
/// Resumable bounds resolution for `ArrayBuffer.prototype.sliceToImmutable`.
/// Both raw arguments and the source buffer remain GC roots while an
/// observable ToPrimitive getter/call suspends strict VM execution.
#[derive(Debug,Clone)]
pub(crate) struct BufferImmutableState {
    pub(crate) receiver:Value,
    pub(crate) args:Vec<Value>,
    pub(crate) snapshot_len:usize,
    pub(crate) first:usize,
}
impl BufferImmutableState {
    fn visit_values(&self,mut f:impl FnMut(&Value)){
        f(&self.receiver);for v in &self.args{f(v);}
    }
    fn visit_values_mut(&mut self,mut f:impl FnMut(&mut Value)){
        f(&mut self.receiver);for v in &mut self.args{f(v);}
    }
}
/// `ArrayBuffer.prototype.slice` species resolution (ES 25.1.4.3 steps 13-14).
/// Constructor and @@species are ordinary observable property lookups,
/// and the state is traced across any suspended guest callback.
#[derive(Debug,Clone)]
pub(crate) struct BufferSliceState {
    pub(crate) receiver:Value,
    pub(crate) proto:Option<crate::runtime::value::ObjectRef>,
    pub(crate) first:usize,
    pub(crate) new_len:usize,
    pub(crate) shared:bool,
    pub(crate) phase:u8,
}
impl BufferSliceState{
    fn visit_values(&self,mut f:impl FnMut(&Value)){f(&self.receiver);}
    fn visit_values_mut(&mut self,mut f:impl FnMut(&mut Value)){f(&mut self.receiver);}
}
/// Annex-B legacy accessor lookup: one own descriptor or prototype read
/// at a time, with a stable ToPropertyKey and moving-GC-visible receiver.
#[derive(Debug,Clone)]
pub(crate) struct LegacyLookupState {
    target:Value,
    key:Value,
    getter:bool,
    depth:u16,
}

/// Object.values/entries enumerable-own-key snapshot. Keys and already
/// fetched values are explicitly rooted throughout observable callbacks.
#[derive(Debug,Clone)]
pub(crate) struct ObjectEnumState {
    target:Value,
    keys:Vec<Value>,
    index:usize,
    values:Vec<Value>,
    entries:bool,
}
#[derive(Debug,Clone,Copy)]
pub(crate) enum ObjectEnumStage { Keys, Descriptor, Get }

/// The unquoted sentinel `JSON.stringify` uses for the VALUE `undefined`: an
/// object property is omitted and an array element becomes `null`. A real
/// string value is always emitted quoted by `json_quote`, so the sentinel is
/// unambiguous.
pub(crate) const JSON_UNDEFINED: &str = "undefined";

/// `JSON.stringify` nesting cap. Circular structures are rejected exactly (by
/// identity, below); this is the backstop for pathologically deep input, and
/// it bounds the continuation stack a deeply nested value would otherwise
/// build (each level parks one Reflect continuation per key).
pub(crate) const JSON_MAX_DEPTH: usize = 512;

/// One container being serialized. `parts` holds the completed fragments in
/// order, so a getter or replacer call that runs mid-object cannot reorder
/// them, and every key stays GC-rooted while a guest callback is in flight.
#[derive(Debug,Clone)]
pub(crate) struct JsonFrame {
    obj: Value,
    /// The property key this container was reached by (empty for the root).
    key: Value,
    keys: Vec<Value>,
    index: usize,
    parts: Vec<String>,
    is_array: bool,
}
impl JsonFrame {
    fn visit_values(&self, mut f: impl FnMut(&Value)) {
        f(&self.obj);
        f(&self.key);
        for v in &self.keys { f(v); }
    }
    fn visit_values_mut(&mut self, mut f: impl FnMut(&mut Value)) {
        f(&mut self.obj);
        f(&mut self.key);
        for v in self.keys.iter_mut() { f(v); }
    }
}

/// `JSON.stringify` progress (ES §24.5.2). Every observable step — `toJSON`,
/// the replacer function, an accessor read, a Proxy `get` trap — is parked as
/// a Reflect continuation, so no guest effect is replayed and every in-flight
/// value stays rooted across a moving collection.
#[derive(Debug,Clone)]
pub(crate) struct JsonStringifyState {
    stack: Vec<JsonFrame>,
    replacer_fn: Option<Value>,
    replacer_list: Option<Vec<Value>>,
    /// The synthetic root holder (`{ "": value }`) the spec passes as the
    /// replacer's `this` for the top-level call.
    holder: Value,
    /// The indentation unit derived from `space`.
    gap: String,
    /// The finished text once the stack drains.
    result: Option<String>,
    /// Keep a primitive BigInt rooted while GetV("toJSON") on its prototype
    /// invokes a guest accessor. This is never an unpinned object ref.
    pending_bigint: Option<Value>,
    /// Replacer array (including Proxy-to-array) is evaluated before `space`.
    /// These hold all guest values while Get/ToString suspends in the VM.
    property_list_replacer: Option<Value>,
    property_list_space: Option<Value>,
    property_list_len: Option<usize>,
    property_list_index: usize,
}
impl JsonStringifyState {
    fn visit_values(&self, mut f: impl FnMut(&Value)) {
        if let Some(v) = &self.replacer_fn { f(v); }
        if let Some(l) = &self.replacer_list { for v in l { f(v); } }
        f(&self.holder);
        if let Some(v)=&self.pending_bigint{f(v);}
        if let Some(v)=&self.property_list_replacer{f(v);}
        if let Some(v)=&self.property_list_space{f(v);}
        for fr in &self.stack { fr.visit_values(&mut f); }
    }
    fn visit_values_mut(&mut self, mut f: impl FnMut(&mut Value)) {
        if let Some(v) = &mut self.replacer_fn { f(v); }
        if let Some(l) = &mut self.replacer_list { for v in l.iter_mut() { f(v); } }
        f(&mut self.holder);
        if let Some(v)=&mut self.pending_bigint{f(v);}
        if let Some(v)=&mut self.property_list_replacer{f(v);}
        if let Some(v)=&mut self.property_list_space{f(v);}
        for fr in self.stack.iter_mut() { fr.visit_values_mut(&mut f); }
    }
}

/// One in-flight `InternalizeJSONProperty(holder, name)` step of the
/// `JSON.parse` reviver walk (ES §24.5.1). The walk is an explicit stack
/// machine rather than Rust recursion: every guest-observable step — the
/// property read, the key enumeration, the define/delete of a revived child
/// and the reviver call itself — parks the whole walk on the calling frame's
/// `pending_reflect` list, so a moving GC rebinds every held value and an
/// abrupt completion from guest code propagates without unwinding Rust.
#[derive(Debug,Clone)]
struct JsonReviveFrame {
    /// The container the spec reads from, and the `this` the reviver is
    /// called with: the synthetic `{ "": unfiltered }` root holder, or a
    /// revived container.
    holder: Value,
    /// The property name being internalized (always a String; `""` at the
    /// root).
    key: Value,
    /// `? Get(holder, key)`; `Undefined` until that read answers.
    val: Value,
    /// Child-key snapshot: `EnumerableOwnProperties(val, "key")`, or the
    /// index names `0..length-1` of an array.
    keys: Vec<Value>,
    /// Next child index to process.
    index: usize,
    /// What this frame does next.
    stage: JsonReviveStage,
}

#[derive(Debug,Clone)]
enum JsonReviveStage {
    /// Step 1: `val = ? Get(holder, key)` is in flight.
    GetVal,
    /// The read answered: classify `val` — a container enumerates its
    /// children, anything else goes straight to the reviver.
    Classify,
    /// `val` is an array: `len = ? ToLength(? Get(val, "length"))`.
    ArrayLength,
    /// The raw `length` read answered; ToLength may still run guest code.
    ArrayLengthCoerce { length: Value },
    /// `val` is a non-array object: `keys = ? EnumerableOwnProperties(val,
    /// "key")`.
    ObjectKeys,
    /// A Proxy's ownKeys list answered; filter it to enumerable String keys.
    ObjectKeysFilter { index: usize, out: Vec<Value> },
    /// Walking `keys[index..]`; a child frame may be stacked above.
    Walk,
    /// A child's reviver answered with `status`: define it, or delete the
    /// child key when it is `undefined`.
    StoreChild { child_key: Value, status: Value },
    /// All children done: `? Call(reviver, holder, «key, val, context»)`.
    CallReviver,
}

/// Which parked step of the `JSON.parse` reviver walk just answered.
#[derive(Debug,Clone)]
enum JsonRevivePhase {
    /// `Get(holder, key)` answered.
    Got,
    /// `Get(val, "length")` answered.
    Length,
    /// ToLength coercion of the length answered.
    LengthNumber,
    /// `Reflect.ownKeys(val)` answered.
    OwnKeys,
    /// `Reflect.getOwnPropertyDescriptor(val, key)` answered while filtering.
    KeyDescriptor,
    /// The child define/delete answered.
    Stored,
    /// The reviver call answered.
    Revived,
}

/// The parked `JSON.parse` reviver walk.
#[derive(Debug,Clone)]
struct JsonReviveState {
    reviver: Value,
    /// `(holder object id, key)` → (the primitive the parser put there, its
    /// exact source text). Only primitives are recorded, so no entry can
    /// hold a heap reference and the GC never has to trace this table. The
    /// source is reported only while the slot still holds the originally
    /// parsed value (SameValue), which is what makes a value the reviver
    /// itself injected report `undefined`.
    records: Rc<HashMap<(usize, String), (Value, String)>>,
    stack: Vec<JsonReviveFrame>,
}

impl JsonReviveState {
    fn visit_values(&self, mut f: impl FnMut(&Value)) {
        f(&self.reviver);
        for fr in &self.stack {
            f(&fr.holder);
            f(&fr.key);
            f(&fr.val);
            for v in &fr.keys { f(v); }
            match &fr.stage {
                JsonReviveStage::ArrayLengthCoerce { length } => f(length),
                JsonReviveStage::StoreChild { child_key, status } => { f(child_key); f(status); }
                JsonReviveStage::ObjectKeysFilter { out, .. } => { for v in out { f(v); } }
                _ => {}
            }
        }
    }
    fn visit_values_mut(&mut self, mut f: impl FnMut(&mut Value)) {
        f(&mut self.reviver);
        for fr in self.stack.iter_mut() {
            f(&mut fr.holder);
            f(&mut fr.key);
            f(&mut fr.val);
            for v in fr.keys.iter_mut() { f(v); }
            match &mut fr.stage {
                JsonReviveStage::ArrayLengthCoerce { length } => f(length),
                JsonReviveStage::StoreChild { child_key, status } => { f(child_key); f(status); }
                JsonReviveStage::ObjectKeysFilter { out, .. } => { for v in out.iter_mut() { f(v); } }
                _ => {}
            }
        }
    }
}

/// Which parked step of `JSON.stringify` just answered.
#[derive(Debug,Clone)]
pub(crate) enum JsonStringifyPhase {
    /// A `toJSON` call returned: apply the replacer, then emit.
    ToJson { key: Value },
    /// A replacer-function call returned: emit its result.
    Replacer { key: Value },
    /// A property read returned: serialize the value it produced.
    Got { key: Value },
    /// ToPrimitive completed for a boxed Number or String found during
    /// SerializeJSONProperty, before the primitive is JSON encoded.
    Unbox { key: Value, number: bool },
    /// Observable ToPrimitive for the boxed number/string `space` argument.
    /// Root value lives in the state holder until this conversion completes.
    Space { number: bool },
    /// BigInt's GetV("toJSON") may invoke an inherited accessor. After
    /// resolving the getter, call the resulting function on the BigInt.
    BigIntToJsonLookup { key: Value },
    /// Get(replacer, "length") and its observable ToLength conversion.
    PropertyListLength,
    PropertyListLengthNumber,
    /// Get(replacer, ToString(index)) and boxed item ToString conversion.
    PropertyListItem,
    PropertyListItemString,
    /// Get(value,"length") for a Proxy-to-array or exotic array whose
    /// length can invoke guest code; the frame already roots the array.
    ValueArrayLength,
    ValueArrayLengthNumber,
}

/// One unit of work for the `JSON.stringify` driver loop. The walk used to
/// tail-call its next step, and a step that completed without running guest
/// code resumed its continuation synchronously — so serializing an N-element
/// container built N nested Rust resumes and overflowed the stack. Naming the
/// steps lets `vm_json_drive` run all of them on one flat stack, parking only
/// where guest code (a `toJSON`/replacer call, an accessor, a Proxy trap, a
/// boxed `ToPrimitive`, an observable `length`) really has to run.
#[derive(Debug,Clone)]
pub(crate) enum JsonWork {
    /// SerializeJSONProperty step 1: the `toJSON` lookup for an Object/BigInt.
    Serialize(Value,Value),
    /// SerializeJSONProperty step 2: the replacer function, when present.
    Replacer(Value,Value),
    /// SerializeJSONProperty steps 3-10: emit a primitive, or push a
    /// container frame and start reading its keys.
    Emit(Value,Value),
    /// LengthOfArrayLike answered for the array frame on top of the stack.
    ArrayLength(Value),
    /// Read the next key of the top container, or close exhausted frames.
    NextKey,
}

/// What a parked guest step of an iterative JSON walk does: an internal
/// `Reflect` method, or a call. Both park a continuation and, when they
/// complete without pushing a guest frame, hand the continuation back with
/// its answer instead of resuming it recursively.
enum JsonStepAction<'a> {
    Reflect{method:&'a str,args:Vec<Value>},
    Call{f:Value,recv:Value,argv:Vec<Value>},
}

/// The answer of one parked guest step. `Answered` carries the continuation
/// back so the walk keeps its state and keeps looping; `Parked` means the
/// continuation is pushed and the walk must yield `Pushed` (the answer
/// arrives later through `resume_reflect`); `Raise` carries a real error
/// object that must travel as `BuiltinOutcome::Raise`.
enum JsonParked {
    Answered{value:Value,cont:ReflectContinuation},
    Parked,
    Raise(Value),
}

/// Recover the walk's state from a continuation `json_parked` handed back. The
/// continuation is always the one that walk just pushed.
fn json_stringify_state(cont:ReflectContinuation)->Result<JsonStringifyState,String>{
    match cont{
        ReflectContinuation::JsonStringify{state,..}=>Ok(state),
        _=>Err("InternalError: JSON stringify lost its continuation".into()),
    }
}

/// The builtin-method marker the VM dispatches an observable ToNumber to.
fn json_number_marker()->Value{
    Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Number".into()}
}

/// The builtin-method marker the VM dispatches an observable ToString to.
fn json_to_string_marker()->Value{
    Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()}
}

/// Recover the walk's state from a continuation `json_parked` handed back.
/// The continuation is always the one that walk just pushed.
fn json_revive_state(cont:ReflectContinuation)->Result<JsonReviveState,String>{
    match cont{
        ReflectContinuation::JsonRevive{state,..}=>Ok(state),
        _=>Err("InternalError: JSON reviver lost its continuation".into()),
    }
}

/// Apply a `Get(holder,name)` answer to the reviver frame on top of `stack`.
fn json_revive_got(stack:&mut Vec<JsonReviveFrame>,v:Value)->Result<(),String>{
    let top=stack.last_mut()
        .ok_or("InternalError: JSON reviver frame underflow")?;
    top.val=v;
    top.stage=JsonReviveStage::Classify;
    Ok(())
}

/// Apply a reviver-call answer: the child's status goes to the parent frame,
/// or it is the walk's own result at the root. `None` means keep walking.
fn json_revive_revived(state:&mut JsonReviveState,v:Value)->Result<Option<Value>,String>{
    let frame=state.stack.pop()
        .ok_or("InternalError: JSON reviver frame underflow")?;
    if let Some(parent)=state.stack.last_mut(){
        parent.stage=JsonReviveStage::StoreChild{
            child_key:frame.key,status:v,
        };
        Ok(None)
    }else{
        Ok(Some(v))
    }
}

/// The first 10 UTF-16 code units of a gap string (ES §24.5.2 step 5).
fn json_gap_units(units:&[u16])->String{
    String::from_utf16_lossy(&units[..units.len().min(10)])
}

/// Object.assign snapshot/descriptor/get/set progress. All values remain
/// reachable while getter, setter, or proxy callbacks are running.
#[derive(Debug,Clone)]
pub(crate) struct ObjectAssignState {
    target:Value,
    sources:Vec<Value>,
    source_index:usize,
    keys:Vec<Value>,
    key_index:usize,
}
#[derive(Debug,Clone,Copy)]
pub(crate) enum ObjectAssignStage { Keys,Descriptor,Get,Set }

/// Own descriptor enumeration suspended across observable proxy traps.
/// The result and every collected key are rooted during guest callbacks.
#[derive(Debug,Clone)]
pub(crate) struct OwnDescriptorsState {
    source:Value,result:Value,keys:Vec<Value>,index:usize,
}
/// Resumable ECMA-402 StringListFromIterable. Unlike eager native helpers,
/// this carries guest iterator methods and all collected values through VM
/// suspension and relocating-GC rekeying without repeating effects.
#[derive(Clone,Debug)]
pub(crate) struct IntlListGuestState {
    method:String,
    receiver:Value,
    source:Value,
    iterator:Value,
    next:Value,
    result:Value,
    elements:Vec<Value>,
}
impl IntlListGuestState {
    fn visit_values(&self,f:&mut impl FnMut(&Value)){
        for v in [&self.receiver,&self.source,&self.iterator,&self.next,&self.result]{f(v);}
        for v in &self.elements{f(v);}
    }
    fn visit_values_mut(&mut self,f:&mut impl FnMut(&mut Value)){
        for v in [&mut self.receiver,&mut self.source,&mut self.iterator,&mut self.next,&mut self.result]{f(v);}
        for v in &mut self.elements{f(v);}
    }
}

#[derive(Debug,Clone)]
pub(crate) enum ReflectContinuation {
    Relational{state:RelationalState,getter:bool},
    /// A parked ToPrimitive step of an arithmetic / comparison opcode
    /// (`coerce.rs`): the lookup or the method call is in flight and the
    /// opcode's own `dst` plus both operands are retained as GC roots.
    Coerce(crate::vm::coerce::CoerceState),
    /// A parked ToPrimitive property LOOKUP (`coerce.rs`): the receiver's
    /// chain meets a Proxy, so the `get` trap is in flight. Its result is the
    /// METHOD the chain found (or `undefined`), never a ToPrimitive result —
    /// resuming into `Coerce` would accept the raw trap value as the coerced
    /// operand (`"" + proxy` answered `"undefined"`).
    CoerceGet(crate::vm::coerce::CoerceState),
    DefineMany{state:DefineManyState,stage:DefineManyStage},
    Splice(SpliceState),
    /// Array.of(C,...items): user constructor, observable own-property
    /// definitions, and final length Set all suspend through the register VM.
    ArrayOf{items:Vec<Value>,result:Value,index:usize,phase:u8},
    /// `ArrayBuffer.prototype.slice` species lookup and construction.
    BufferSlice(BufferSliceState),
    BufferImmutable{state:BufferImmutableState,phase:u8},
    TemporalPrepare{state:TemporalPrepareState,converted:bool},
    InstantFormat{state:InstantFormatState,text:bool},
    InstantRound{state:InstantRoundState,converted:bool},
    InstantConvert(InstantConvertState),
    InstantDifference{state:InstantDifferenceState,converted:bool},
    DurationRead{state:DurationReadState,converted:bool},
    InstantLocaleList{state:InstantLocaleList,phase:u8},
    InstantLocaleOptions{state:InstantLocaleOptions,converted:bool},
    IntlListGuest{state:IntlListGuestState,phase:u8},
    InstantSuper{instance:Value},
    InstantNewTarget{instance:Value,new_target:Value},
    InstantNewProto{instance:Value},
    /// Custom `new.target` for an Intl constructor. The observable
    /// `Get(newTarget, "prototype")` is performed BEFORE any construction or
    /// option validation (ES `OrdinaryCreateFromConstructor`), so a throwing
    /// or poisoned prototype getter propagates its abrupt completion without
    /// first running the constructor's option coercion.
    IntlConstructProto{method:String,argv:Vec<Value>,fallback_realm:u32},
    /// Observe GetPrototypeFromConstructor before object-source initialization.
    TypedCtorProto{target:Value,args:Vec<Value>,fallback_realm:u32,fallback_method:String},
    TypedCtorResult{proto:Value,fallback_realm:u32,fallback_method:String},
    NumericBuiltin{method:String,receiver:Value,args:Vec<Value>,index:usize,count:usize},
    AwaitUsingLookup{resource:Value,fallback:bool},
    CollectIterable{source:Value,target:Value,op:String,phase:u8},
    ErrorCtorProto{name:String,args:Vec<Value>,new_target:Value},
    ErrorCtorMessage{instance:Value,args:Vec<Value>,aggregate:bool},
    ErrorCtorHasCause{instance:Value,args:Vec<Value>,aggregate:bool},
    ErrorCtorCause{instance:Value,args:Vec<Value>,aggregate:bool},
    ErrorString{receiver:Value,name:Value,phase:u8},
    ErrorStackDescriptor{receiver:Value,value:Value},
    ErrorStackSetDone,
    ParseNumericString{method:String,args:Vec<Value>},
    ParseNumericRadix{args:Vec<Value>},
    DataViewOffset{buffer:Value,length:Value,nt:Option<Value>},
    DataViewLength{buffer:Value,off:usize,remaining:usize,nt:Option<Value>},
    DataViewProto{args:Vec<Value>,nt:Value},
    BufferCtorLength{method:String,options:Value,nt:Value},
    BufferCtorOptions{method:String,n:usize,nt:Value},
    BufferCtorMax{method:String,n:usize,nt:Value},
    BufferCtorProto{method:String,n:usize,max:Option<usize>,new_target:Value},
    /// Buffer-view ToIndex conversion, with original buffer and all args rooted.
    TypedBufferIndex{method:String,args:Vec<Value>,index:usize},
    RegExpReplaceGuest{state:RegExpReplaceGuestState,phase:RegExpReplaceGuestPhase},
    RegExpReplaceInput{rx:Value,replacement:Value},
    RegExpReplaceText{rx:Value,input:Value},
    StringLiteralReplacer{state:StringLiteralReplacerState,phase:StringLiteralReplacerPhase},
    StringReplace{state:StringReplaceState,phase:StringReplacePhase},
    /// Rooted @@split lookup before observable String(this) conversion.
    StringSplitLookup{receiver:Value,separator:Value,args:Vec<Value>},
    /// `escape`/`unescape`/`encodeURI`/… : the argument's observable ToString
    /// is in flight; its result feeds the string algorithm.
    UriStringText{method:String},
    StringSplitReceiver{separator:Value,args:Vec<Value>},
    StringSplitLimit{receiver:Value,separator:Value,args:Vec<Value>},
    StringSplitSearch{receiver:Value,args:Vec<Value>},
    RegExpMatchAllInput{receiver:Value},
    RegExpMatchAll{state:RegExpMatchAllState,phase:RegExpMatchAllPhase},
    RegExpMatchAllNext{state:RegExpMatchAllNextState,phase:RegExpMatchAllNextPhase},
    StringMatchAll{state:StringMatchAllState,phase:StringMatchAllPhase},
    RegExpSplit{state:RegExpSplitState,phase:RegExpSplitPhase},
    RegExpSplitInput{receiver:Value,limit:Value},
    /// String @@match/@@search lookup; source and pattern survive any guest Get trap.
    StringSymbolLookup{method:String,receiver:Value,search:Value},
    StringSymbolPattern{method:String,receiver:Value},
    StringSymbolInvokeLookup{method:String,receiver:Value,rx:Value},
    StringSymbolDone,
    /// RegExp @@match/@@search ToString(string) parks the actual receiver.
    RegExpSymbolInput{receiver:Value,search:bool},
    RegExpSymbol{state:RegExpSymbolState,phase:RegExpSymbolPhase},
    RegExpInput{receiver:Value,test:bool},
    RegExpToString{receiver:Value,source:Option<Vec<u16>>,phase:u8},
    /// Annex B RegExp.prototype.compile ToString(P) then ToString(F), each
    /// through the ordinary guest continuation. `phase=0` expects P;
    /// `phase=1` expects F. All unconverted values are GC-rooted.
    RegExpCompile{receiver:Value,pattern:Value,flags:Value,phase:u8},
    RegExpExecLookup{receiver:Value,input:Value},
    RegExpCustomResult,
    RegExpIndex{receiver:Value,input:Value,test:bool,converted:bool},
    RegExpWrite{input:Vec<u16>,matched:Option<crate::runtime::regexp::Match>,indices:bool,test:bool},
    SetDone,
    StringTrim{leading:bool,trailing:bool},
    /// Retain guest arguments and already converted left string across two
    /// observable ToString calls; the native ICU collator runs only after
    /// conversions finish, avoiding AST fallbacks and duplicate effects.
    StringLocaleCompare{left:Value,args:Vec<Value>,phase:u8},
    /// Pending numeric ToPrimitive of a Temporal constructor argument.
    /// All args are retained as GC roots across a potentially guest-defined
    /// @@toPrimitive or valueOf callback.
    TemporalCtorNumeric{kind:String,args:Vec<Value>,index:usize},
    /// Stage-preserving conversion of an object-valued numeric field inside
    /// a plain Temporal property bag. The existing Temporal.from/Duration.from
    /// continuation reads and coerces every field once in ECMA-262 order.
    TemporalNormalize{method:String,receiver:Value,args:Vec<Value>,index:usize},
    /// Primitive-convert one own numeric toPlainDate field exactly once,
    /// rebuilding a bag with that field after the guest callback returns.
    TemporalPlainDateNumber{method:String,receiver:Value,args:Vec<Value>,key:String},
    /// Normalize a nested relativeTo property bag via the VM-native
    /// Temporal.PlainDateTime.from continuation, without skipping guest effects.
    TemporalRelativeTo{method:String,receiver:Value,args:Vec<Value>,option_index:usize},
    /// Completing ToString for a simple own-data Temporal option. The
    /// original options object is never mutated by the conversion.
    TemporalEnumOption{method:String,receiver:Value,args:Vec<Value>,option_index:usize,key:String},
    /// A ToNumber roundingIncrement callback is suspended and resumed only
    /// once; the numeric value is truncated before the native range check.
    TemporalRoundIncrement{method:String,receiver:Value,args:Vec<Value>,option_index:usize},
    /// Converts a nested plainTime bag with `second: 60` through the
    /// actual Temporal.PlainTime.from VM continuation.
    TemporalLeapWrappedTime{method:String,receiver:Value,args:Vec<Value>},
    /// Proxy/getter option bags are read in the observable ECMA-262 order.
    /// Primitive conversions suspend through the normal VM guest continuation.
    TemporalDifferenceOptions{method:String,receiver:Value,args:Vec<Value>,
        converted:Vec<Value>,index:usize,stage:u8},
    TemporalMiscOptions{method:String,receiver:Value,args:Vec<Value>,
        converted:Vec<Value>,index:usize,stage:u8},
    /// Annex B String.substr source ToString may run arbitrary guest code;
    /// both argument roots are retained until it returns or throws.
    StringSubstr{start:Value,length:Value},
    StringPad{text:Value,length:Value,fill:Value,max:usize,start:bool,phase:u8},
    /// Rooted guest String(this) coercion until the original builtin resumes.
    PortedStringReceiver{method:String,args:Vec<Value>},
    PortedStringEffect{state:PortedStringEffectState,phase:PortedStringEffectPhase},
    StringConstruct,
    /// `JSON.parse`'s observable ToString(text) is in flight; the optional
    /// reviver argument is retained (and traced) until the text answers.
    JsonParseText{reviver:Value},
    /// Pending SuppressedError ToString(message), including any held
    /// original args and observable newTarget. Fully traced across GC.
    SuppressedMessage{args:Vec<Value>,new_target:Option<Value>},
    /// Rooted, once-only guest ToPrimitive for a non-RegExp search operand.
    PortedStringSearch{method:String,receiver:Value,args:Vec<Value>},
    /// Complete RegExp replacement coercion before the currently unsupported
    /// native @@replace call. Propagates genuine abrupt completions.
    PortedStringRegExpReplaceCoerced,
    ProxyIntegrity{state:ProxyIntegrityState,stage:ProxyIntegrityStage},
    // VM-owned Iterator.from proxy read and OrdinaryHasInstance chain.
    // State carries original proxy identity and cached next across guest
    // Reflect.get / Reflect.getPrototypeOf suspension and moving GC.
    IteratorFromProxy{source:Value,iter:Value,next:Value,phase:u8},
    // A proxied Iterator helper receiver or result object requires an
    // observable [[Get]]. The rooted suspended work-state survives traps,
    // user callbacks, and relocating GC, without re-executing prior steps.
    IteratorProxyStart(crate::vm::ops_iterator_helpers::IteratorWorkState),
    IteratorProxyWork(crate::vm::ops_iterator_helpers::IteratorWorkState),
    IteratorWrapperReturn{iter:Value},
    ProxyCallLookup(ProxyCallState),
    ProxyConstructLookup(ProxyCallState),
    ProxyConstructDone,
    ConstructPrototype{target:Value,nt:Value,args:Vec<Value>},
    ProxyCallDone,
    LegacyDefine,
    LegacyProtoSetter,
    ProtoWalk{candidate:Value,depth:u16},
    LegacyLookupDescriptor(LegacyLookupState),
    LegacyLookupPrototype(LegacyLookupState),
    ObjectEnum{state:ObjectEnumState,stage:ObjectEnumStage},
    ObjectAssign{state:ObjectAssignState,stage:ObjectAssignStage},
    /// `JSON.stringify`: a `toJSON` call, a replacer call, or a property read
    /// is in flight. The container stack and every pending key stay rooted.
    JsonStringify{state:JsonStringifyState,phase:JsonStringifyPhase},
    /// `JSON.parse` with a callable reviver: one InternalizeJSONProperty step
    /// (property read, key enumeration, child define/delete, or the reviver
    /// call itself) is in flight. The whole walk — every frame's holder, key,
    /// value and pending child result — stays rooted until it answers.
    JsonRevive{state:JsonReviveState,phase:JsonRevivePhase},
    OwnDescriptorsKeys{source:Value,result:Value},
    OwnDescriptorsItem(OwnDescriptorsState),
    ProxyOwnCheck{enumerable:bool},
    ProxyKeys{state:ProxyKeysState,stage:ProxyKeysStage},
    ProxyNames,
    ProxySymbols,
    ProxyEnumStart(Value),
    ProxyEnumDescriptor(ProxyEnumState),
    /// ImportCall-completion states layered on the existing Proxy callbacks.
    ImportAttrsKeys{owner:crate::vm::modules::ModuleId,spec:String,attrs:Value},
    ImportAttrsValue{owner:crate::vm::modules::ModuleId,spec:String,attrs:Value,keys:Vec<String>,index:usize},
    ProxyDescriptor{state:ProxyDescriptorState,stage:ProxyDescriptorStage},
    ProxyReceiverSet{receiver:Value,key:Value,value:Value},
    /// ToPrimitive(number hint) of a TypedArray numeric-index RHS may call
    /// user code and resize its buffer. Root all operands across suspension;
    /// resume the same integer-indexed Set with the converted primitive.
    TypedArrayNumericSet{target:Value,key:Value,receiver:Value},
    ProxyProperty{state:ProxyPropertyState,stage:ProxyPropertyStage},
    ProxyStrictWrite{strict:bool},
    ProxyMeta { state:ProxyMetaState, stage:ProxyMetaStage },
    ObjectProxyResult(Value),
    ToStringTag { fallback:String },
    ToLocaleStringCall { receiver:Value },
    /// Await [[Get]]("length") then ToPrimitive(Number) for generic
    /// Array pop/push/shift/unshift; all guest-visible effects happen once.
    ArrayMutationLength{method:String,target:Value,args:Vec<Value>,converted:bool},
    ArrayCopyGuest{state:ArrayCopyGuestState,phase:ArrayCopyGuestPhase},
    /// Observable Array.flat(depth) numeric conversion before flattening.
    ArrayFlatDepth{receiver:Value},
    ArrayFillGuest{state:ArrayFillGuestState,phase:ArrayFillGuestPhase},
    ArrayLocale{state:ArrayLocaleState,phase:ArrayLocalePhase},
    // Native Promise.prototype.catch invokes an arbitrary receiver.then,
    // including observable getters and proxy traps, then returns exactly
    // the result of that invocation. Both arguments must survive GC.
    PromiseCatchLookup { receiver:Value, handler:Value },
    PromiseCatchDone,
    // Non-callable onFinally uses SpeciesConstructor and generic Invoke,
    // including observable constructor, @@species, then getters and proxy traps.
    PromiseFinallyCtor {receiver:Value,handler:Value},
    PromiseFinallySpecies {receiver:Value,handler:Value},
    PromiseFinallyThen {receiver:Value,handler:Value},
    PromiseFinallyDone,
    // NewPromiseCapability(C): canonical guest Construct and exactly-once
    // capability-executor state live in a traced VM heap object. The
    // construction result and any pending resolve/reject call are resumed
    // only after the actual guest function returns.
    PromiseCapabilityConstruct{constructor:Value,cell:Value,method:String,args:Vec<Value>},
    PromiseCapabilityDone{promise:Value},
    ArrayLengthNumber { target:Value, desc:crate::runtime::object::PropertyDesc, first:Option<u32>, stage:u8, getter:bool },
    ArgsLength(ReflectArgs),
    ArgsNumber { state:ReflectArgs, object:Value, stage:u8, getter:bool },
    ArgsElement(ReflectArgs),
    Key { method:String, args:Vec<Value>, stage:u8, getter:bool },
    DescriptorHas { target:Value, key:Value, source:Value, field:usize, desc:crate::runtime::object::PropertyDesc, proxy_result:Option<ProxyDescriptorState> },
    Descriptor { target:Value, key:Value, source:Value, field:usize, desc:crate::runtime::object::PropertyDesc, proxy_result:Option<ProxyDescriptorState> },
}
impl ReflectContinuation {
    pub(crate) fn visit_values(&self,mut f:impl FnMut(&Value)){
        match self {
            Self::Relational{state,..}=>{f(&state.left);f(&state.right);},
            Self::Coerce(state)=>state.visit_values(&mut f),
            Self::CoerceGet(state)=>state.visit_values(&mut f),
            Self::DefineMany{state,..}=>state.visit_values(&mut f),
            Self::ProxyIntegrity{state,..}=>{f(&state.target);for v in &state.keys{f(v);}},
            Self::IteratorFromProxy{source,iter,next,..}=>{
                for v in [source,iter,next]{f(v);}
            }
            Self::IteratorWrapperReturn{iter}=>f(iter),
            Self::IteratorProxyStart(state)|Self::IteratorProxyWork(state)=>
                state.visit_values(&mut f),
            Self::ProxyCallLookup(state)|Self::ProxyConstructLookup(state)=>state.visit_values(&mut f),
            Self::ProxyConstructDone=>{},
            Self::ConstructPrototype{target,nt,args}=>{f(target);f(nt);for v in args{f(v);}},
            Self::ProtoWalk{candidate,..}=>f(candidate),
            Self::LegacyDefine|Self::LegacyProtoSetter=>{},
            Self::LegacyLookupDescriptor(st)|Self::LegacyLookupPrototype(st)=>{
                f(&st.target);f(&st.key);
            },
            Self::ObjectEnum{state,..}=>{
                f(&state.target);for v in &state.keys{f(v);}
                for v in &state.values{f(v);}
            },
            Self::ObjectAssign{state,..}=>{
                f(&state.target);for v in &state.sources{f(v);}for v in &state.keys{f(v);}
            },
            Self::JsonStringify{state,..}=>state.visit_values(&mut f),
            Self::JsonRevive{state,..}=>state.visit_values(&mut f),
            Self::OwnDescriptorsKeys{source,result}=>{f(source);f(result);},
            Self::OwnDescriptorsItem(state)=>{
                f(&state.source);f(&state.result);for key in &state.keys{f(key);}
            },
            Self::ProxyOwnCheck{..}|Self::ProxyCallDone=>{},
            Self::ProxyKeys{state,..}=>state.visit_values(&mut f),
            Self::ProxyNames|Self::ProxySymbols=>{},
            Self::ProxyEnumStart(v)=>f(v),
            Self::ProxyEnumDescriptor(state)=>{f(&state.target);for v in &state.keys{f(v);}for v in &state.result{f(v);}},
            Self::ImportAttrsKeys{attrs,..}|Self::ImportAttrsValue{attrs,..}=>f(attrs),
            Self::ProxyDescriptor{state,..}=>state.visit_values(&mut f),
            Self::ProxyReceiverSet{receiver,key,value}=>{for v in [receiver,key,value]{f(v);}},
            Self::TypedArrayNumericSet{target,key,receiver}=>{
                for v in [target,key,receiver]{f(v);}
            },
            Self::ProxyProperty{state,..}=>{for v in &state.args{f(v);} f(&state.handler); f(&state.result);},
            Self::ProxyStrictWrite{..}=>{},
            Self::ProxyMeta{state,..}=>{for v in [&state.target,&state.handler,&state.proto,&state.result]{f(v);}},
            Self::ObjectProxyResult(v)=>f(v),
            Self::ToLocaleStringCall{receiver}=>f(receiver),
            Self::ArrayMutationLength{target,args,..}=>{
                f(target);for value in args{f(value);}
            },            Self::ArrayCopyGuest{state,..}=>{
                f(&state.target);for v in &state.args{f(v);}
                for v in &state.output{f(v);}
            },            Self::ArrayFlatDepth{receiver}=>f(receiver),
            Self::ArrayFillGuest{state,..}=>{
                for v in [&state.target,&state.value,&state.start,&state.end]{f(v);}
            },
            Self::ArrayLocale{state,..}=>{
                f(&state.target);f(&state.element);
                for value in &state.locale_args{f(value);}
            },
            Self::TemporalPrepare{state,..}=>state.visit_values(&mut f),
            Self::PromiseCatchLookup{receiver,handler}=>{f(receiver);f(handler);},
            Self::PromiseCatchDone=>{},
            Self::PromiseFinallyCtor{receiver,handler}
            |Self::PromiseFinallySpecies{receiver,handler}
            |Self::PromiseFinallyThen{receiver,handler}=>{
                f(receiver);f(handler);
            },
            Self::PromiseFinallyDone=>{},
            Self::PromiseCapabilityConstruct{constructor,cell,args,..}=>{
                f(constructor);f(cell);for v in args{f(v);}
            },
            Self::PromiseCapabilityDone{promise}=>f(promise),
            Self::InstantFormat{state,..}=>f(&state.source),
            Self::InstantRound{state,..}=>f(&state.source),
            Self::InstantConvert(state)=>{if let Some(v)=&state.remaining{f(v);}f(&state.options);},
            Self::InstantDifference{state,..}=>f(&state.source),
            Self::DurationRead{state,..}=>f(&state.source),
            Self::InstantLocaleList{state,..}=>{f(&state.source);f(&state.options);},
            Self::InstantLocaleOptions{state,..}=>f(&state.source),
            Self::IntlListGuest{state,..}=>state.visit_values(&mut f),
            Self::InstantSuper{instance}|Self::InstantNewProto{instance}=>f(instance),
            Self::IntlConstructProto{argv,fallback_realm:_,..}=>{for a in argv{f(a);}},
            Self::TypedCtorProto{target,args,fallback_realm:_,fallback_method:_}=>{f(target);for a in args{f(a);}},
            Self::TypedCtorResult{proto,fallback_realm:_,fallback_method:_}=>{f(proto);},
            Self::NumericBuiltin{receiver,args,..}=>{f(receiver);for a in args{f(a);}},
            Self::AwaitUsingLookup{resource,..}=>f(resource),
            Self::CollectIterable{source,target,..}=>{f(source);f(target);},
            Self::ErrorCtorProto{args,new_target,..}=>{for a in args{f(a);}f(new_target);},
            Self::ErrorCtorMessage{instance,args,..}|Self::ErrorCtorHasCause{instance,args,..}|Self::ErrorCtorCause{instance,args,..}=>{f(instance);for a in args{f(a);}},
            Self::ErrorString{receiver,name,..}=>{f(receiver);f(name);},
            Self::ErrorStackDescriptor{receiver,value}=>{f(receiver);f(value);},
            Self::ErrorStackSetDone=>{},
            Self::ParseNumericString{args,..}|Self::ParseNumericRadix{args}=>for a in args{f(a);},
            Self::DataViewProto{args,nt}=>{for a in args{f(a);}f(nt);},
            Self::DataViewOffset{buffer,length,nt}=>{f(buffer);f(length);if let Some(n)=nt{f(n);}},
            Self::DataViewLength{buffer,nt,..}=>{f(buffer);if let Some(n)=nt{f(n);}},
            Self::BufferCtorLength{options,nt,..}=>{f(options);f(nt);},
            Self::BufferCtorOptions{nt,..}|Self::BufferCtorMax{nt,..}=>f(nt),
            Self::BufferCtorProto{new_target,..}=>f(new_target),
            Self::TypedBufferIndex{args,..}=>for a in args{f(a);},
            Self::InstantNewTarget{instance,new_target}=>{f(instance);f(new_target);},
            Self::Splice(state)=>state.visit_values(&mut f),
            Self::ArrayOf{items,result,..}=>{f(result);for v in items{f(v);}},
            Self::RegExpReplaceGuest{state,..}=>{
                for v in [&state.rx,&state.input,&state.replacement,&state.result,&state.named_groups]{f(v);}
                for v in &state.results{f(v);}
            },
            Self::RegExpReplaceInput{rx,replacement}=>{f(rx);f(replacement);},
            Self::RegExpReplaceText{rx,input}=>{f(rx);f(input);},
            Self::StringLiteralReplacer{state,..}=>{
                for value in [&state.source,&state.needle,&state.callback]{f(value);}
            },
            Self::StringReplace{state,..}=>{
                for value in [&state.receiver,&state.search,&state.replacement]{f(value);}
            },
            Self::StringSplitLookup{receiver,separator,args}=>{
                f(receiver);f(separator);for v in args{f(v);}
            },
            Self::UriStringText{..}=>{},
            Self::StringSplitReceiver{separator,args}=>{
                f(separator);for v in args{f(v);}
            },
            Self::StringSplitLimit{receiver,separator,args}=>{
                f(receiver);f(separator);for v in args{f(v);}
            },
            Self::StringSplitSearch{receiver,args}=>{
                f(receiver);for v in args{f(v);}
            },
            Self::RegExpMatchAllInput{receiver}=>f(receiver),
            Self::RegExpMatchAll{state,..}=>{
                for v in [&state.rx,&state.input,&state.ctor,&state.matcher,&state.pattern]{f(v);}
            },
            Self::RegExpMatchAllNext{state,..}=>{
                for v in [&state.iterator,&state.matcher,&state.input,&state.result]{f(v);}
            },
            Self::StringMatchAll{state,..}=>{
                for v in [&state.receiver,&state.search,&state.rx]{f(v);}
            },
            Self::RegExpSplit{state,..}=>{
                for v in [&state.rx,&state.input,&state.limit,&state.ctor,
                          &state.splitter,&state.result]{f(v);}
                for v in &state.output{f(v);}
            },
            Self::RegExpSplitInput{receiver,limit}=>{f(receiver);f(limit);},
            Self::StringSymbolLookup{receiver,search,..}=>{f(receiver);f(search);},
            Self::StringSymbolPattern{receiver,..}=>f(receiver),
            Self::StringSymbolInvokeLookup{receiver,rx,..}=>{f(receiver);f(rx);},
            Self::StringSymbolDone=>{},
            Self::RegExpSymbolInput{receiver,..}=>f(receiver),
            Self::RegExpSymbol{state,..}=>{
                for value in [&state.receiver,&state.input,&state.previous,&state.result]{f(value);}
            },
            Self::RegExpInput{receiver,..}|Self::RegExpToString{receiver,..}=>f(receiver),
            Self::RegExpCompile{receiver,pattern,flags,..}=>{
                f(receiver);f(pattern);f(flags);
            },
            Self::RegExpExecLookup{receiver,input}|Self::RegExpIndex{receiver,input,..}=>{f(receiver);f(input);},
            Self::RegExpCustomResult|Self::RegExpWrite{..}|Self::PortedStringRegExpReplaceCoerced|Self::StringConstruct=>{},
            Self::JsonParseText{reviver}=>f(reviver),
            Self::StringSubstr{start,length}=>{f(start);f(length);},
            Self::SuppressedMessage{args,new_target}=>{
                for value in args{f(value);}
                if let Some(nt)=new_target{f(nt);}
            },
            Self::StringPad{text,length,fill,..}=>{f(text);f(length);f(fill);},
            Self::PortedStringReceiver{args,..}=>{for value in args{f(value);}},
            Self::PortedStringEffect{state,..}=>state.visit_values(&mut f),
            Self::PortedStringSearch{receiver,args,..}=>{
                f(receiver);for value in args{f(value);}
            },
            Self::StringLocaleCompare{left,args,..}=>{
                f(left);for value in args {f(value);}
            },
            Self::TemporalCtorNumeric{args,..}=>{for value in args{f(value);}},
            Self::TemporalNormalize{receiver,args,..}|Self::TemporalPlainDateNumber{receiver,args,..}|
            Self::TemporalRelativeTo{receiver,args,..}=>{
                f(receiver);for value in args{f(value);}
            },
            Self::TemporalEnumOption{receiver,args,..}|
            Self::TemporalRoundIncrement{receiver,args,..}|
            Self::TemporalLeapWrappedTime{receiver,args,..}=>{
                f(receiver);for value in args{f(value);}
            },
            Self::TemporalDifferenceOptions{receiver,args,converted,..}|
            Self::TemporalMiscOptions{receiver,args,converted,..}=>{
                f(receiver);for value in args{f(value);}
                for value in converted{f(value);}
            },
            Self::SetDone|Self::StringTrim{..}|Self::ToStringTag{..}=>{},
            Self::BufferSlice(state)=>state.visit_values(&mut f),
            Self::BufferImmutable{state,..}=>state.visit_values(&mut f),
            Self::ArrayLengthNumber{target,desc,..}=>{
                f(target);
                for v in [&desc.value,&desc.get,&desc.set].into_iter().flatten(){f(v);}
            }
            Self::ArgsLength(state)|Self::ArgsElement(state)=>state.visit_values(&mut f),
            Self::ArgsNumber{state,object,..}=>{state.visit_values(&mut f);f(object);},
            Self::Key{args,..}=>{for v in args{f(v);}},
            Self::Descriptor{target,key,source,desc,proxy_result,..}|Self::DescriptorHas{target,key,source,desc,proxy_result,..}=>{
                if let Some(state)=proxy_result{state.visit_values(&mut f);}
                for v in [target,key,source]{f(v);}
                for v in [&desc.value,&desc.get,&desc.set].into_iter().flatten(){f(v);}
            }
        }
    }
    pub(crate) fn visit_values_mut(&mut self,mut f:impl FnMut(&mut Value)){
        match self {
            Self::Relational{state,..}=>{f(&mut state.left);f(&mut state.right);},
            Self::Coerce(state)=>state.visit_values_mut(&mut f),
            Self::CoerceGet(state)=>state.visit_values_mut(&mut f),
            Self::DefineMany{state,..}=>state.visit_values_mut(&mut f),
            Self::ProxyIntegrity{state,..}=>{f(&mut state.target);for v in &mut state.keys{f(v);}},
            Self::IteratorFromProxy{source,iter,next,..}=>{
                for v in [source,iter,next]{f(v);}
            }
            Self::IteratorWrapperReturn{iter}=>f(iter),
            Self::IteratorProxyStart(state)|Self::IteratorProxyWork(state)=>
                state.visit_values_mut(&mut f),
            Self::ProxyCallLookup(state)|Self::ProxyConstructLookup(state)=>state.visit_values_mut(&mut f),
            Self::ProxyConstructDone=>{},
            Self::ConstructPrototype{target,nt,args}=>{f(target);f(nt);for v in args{f(v);}},
            Self::ProtoWalk{candidate,..}=>f(candidate),
            Self::LegacyDefine|Self::LegacyProtoSetter=>{},
            Self::LegacyLookupDescriptor(st)|Self::LegacyLookupPrototype(st)=>{
                f(&mut st.target);f(&mut st.key);
            },
            Self::ObjectEnum{state,..}=>{
                f(&mut state.target);for v in &mut state.keys{f(v);}
                for v in &mut state.values{f(v);}
            },
            Self::ObjectAssign{state,..}=>{
                f(&mut state.target);for v in &mut state.sources{f(v);}
                for v in &mut state.keys{f(v);}
            },
            Self::JsonStringify{state,..}=>state.visit_values_mut(&mut f),
            Self::JsonRevive{state,..}=>state.visit_values_mut(&mut f),
            Self::OwnDescriptorsKeys{source,result}=>{f(source);f(result);},
            Self::OwnDescriptorsItem(state)=>{
                f(&mut state.source);f(&mut state.result);for key in &mut state.keys{f(key);}
            },
            Self::ProxyOwnCheck{..}|Self::ProxyCallDone=>{},
            Self::ProxyKeys{state,..}=>state.visit_values_mut(&mut f),
            Self::ProxyNames|Self::ProxySymbols=>{},
            Self::ProxyEnumStart(v)=>f(v),
            Self::ProxyEnumDescriptor(state)=>{f(&mut state.target);for v in &mut state.keys{f(v);}for v in &mut state.result{f(v);}},
            Self::ImportAttrsKeys{attrs,..}|Self::ImportAttrsValue{attrs,..}=>f(attrs),
            Self::ProxyDescriptor{state,..}=>state.visit_values_mut(&mut f),
            Self::ProxyReceiverSet{receiver,key,value}=>{for v in [receiver,key,value]{f(v);}},
            Self::TypedArrayNumericSet{target,key,receiver}=>{
                for v in [target,key,receiver]{f(v);}
            },
            Self::ProxyProperty{state,..}=>{for v in &mut state.args{f(v);} f(&mut state.handler); f(&mut state.result);},
            Self::ProxyStrictWrite{..}=>{},
            Self::ProxyMeta{state,..}=>{for v in [&mut state.target,&mut state.handler,&mut state.proto,&mut state.result]{f(v);}},
            Self::ObjectProxyResult(v)=>f(v),
            Self::ToLocaleStringCall{receiver}=>f(receiver),
            Self::ArrayMutationLength{target,args,..}=>{
                f(target);for value in args{f(value);}
            },            Self::ArrayCopyGuest{state,..}=>{
                f(&mut state.target);for v in &mut state.args{f(v);}
                for v in &mut state.output{f(v);}
            },            Self::ArrayFlatDepth{receiver}=>f(receiver),
            Self::ArrayFillGuest{state,..}=>{
                for v in [&mut state.target,&mut state.value,&mut state.start,
                    &mut state.end]{f(v);}
            },
            Self::ArrayLocale{state,..}=>{
                f(&mut state.target);f(&mut state.element);
                for value in &mut state.locale_args{f(value);}
            },
            Self::TemporalPrepare{state,..}=>state.visit_values_mut(&mut f),
            Self::PromiseCatchLookup{receiver,handler}=>{f(receiver);f(handler);},
            Self::PromiseCatchDone=>{},
            Self::PromiseFinallyCtor{receiver,handler}
            |Self::PromiseFinallySpecies{receiver,handler}
            |Self::PromiseFinallyThen{receiver,handler}=>{
                f(receiver);f(handler);
            },
            Self::PromiseFinallyDone=>{},
            Self::PromiseCapabilityConstruct{constructor,cell,args,..}=>{
                f(constructor);f(cell);for v in args{f(v);}
            },
            Self::PromiseCapabilityDone{promise}=>f(promise),
            Self::InstantFormat{state,..}=>f(&mut state.source),
            Self::InstantRound{state,..}=>f(&mut state.source),
            Self::InstantConvert(state)=>{if let Some(v)=&mut state.remaining{f(v);}f(&mut state.options);},
            Self::InstantDifference{state,..}=>f(&mut state.source),
            Self::DurationRead{state,..}=>f(&mut state.source),
            Self::InstantLocaleList{state,..}=>{f(&mut state.source);f(&mut state.options);},
            Self::InstantLocaleOptions{state,..}=>f(&mut state.source),
            Self::IntlListGuest{state,..}=>state.visit_values_mut(&mut f),
            Self::InstantSuper{instance}|Self::InstantNewProto{instance}=>f(instance),
            Self::IntlConstructProto{argv,fallback_realm:_,..}=>{for a in argv.iter_mut(){f(a);}},
            Self::TypedCtorProto{target,args,fallback_realm:_,fallback_method:_}=>{f(target);for a in args{f(a);}},
            Self::TypedCtorResult{proto,fallback_realm:_,fallback_method:_}=>{f(proto);},
            Self::NumericBuiltin{receiver,args,..}=>{f(receiver);for a in args{f(a);}},
            Self::AwaitUsingLookup{resource,..}=>f(resource),
            Self::CollectIterable{source,target,..}=>{f(source);f(target);},
            Self::ErrorCtorProto{args,new_target,..}=>{for a in args{f(a);}f(new_target);},
            Self::ErrorCtorMessage{instance,args,..}|Self::ErrorCtorHasCause{instance,args,..}|Self::ErrorCtorCause{instance,args,..}=>{f(instance);for a in args{f(a);}},
            Self::ErrorString{receiver,name,..}=>{f(receiver);f(name);},
            Self::ErrorStackDescriptor{receiver,value}=>{f(receiver);f(value);},
            Self::ErrorStackSetDone=>{},
            Self::ParseNumericString{args,..}|Self::ParseNumericRadix{args}=>for a in args{f(a);},
            Self::DataViewProto{args,nt}=>{for a in args{f(a);}f(nt);},
            Self::DataViewOffset{buffer,length,nt}=>{f(buffer);f(length);if let Some(n)=nt{f(n);}},
            Self::DataViewLength{buffer,nt,..}=>{f(buffer);if let Some(n)=nt{f(n);}},
            Self::BufferCtorLength{options,nt,..}=>{f(options);f(nt);},
            Self::BufferCtorOptions{nt,..}|Self::BufferCtorMax{nt,..}=>f(nt),
            Self::BufferCtorProto{new_target,..}=>f(new_target),
            Self::TypedBufferIndex{args,..}=>for a in args{f(a);},
            Self::InstantNewTarget{instance,new_target}=>{f(instance);f(new_target);},
            Self::Splice(state)=>state.visit_values_mut(&mut f),
            Self::ArrayOf{items,result,..}=>{f(result);for v in items{f(v);}},
            Self::RegExpReplaceGuest{state,..}=>{
                for v in [&mut state.rx,&mut state.input,&mut state.replacement,&mut state.result,&mut state.named_groups]{f(v);}
                for v in &mut state.results{f(v);}
            },
            Self::RegExpReplaceInput{rx,replacement}=>{f(rx);f(replacement);},
            Self::RegExpReplaceText{rx,input}=>{f(rx);f(input);},
            Self::StringLiteralReplacer{state,..}=>{
                for value in [&mut state.source,&mut state.needle,&mut state.callback]{f(value);}
            },
            Self::StringReplace{state,..}=>{
                for value in [&mut state.receiver,&mut state.search,&mut state.replacement]{f(value);}
            },
            Self::StringSplitLookup{receiver,separator,args}=>{
                f(receiver);f(separator);for v in args{f(v);}
            },
            Self::UriStringText{..}=>{},
            Self::StringSplitReceiver{separator,args}=>{
                f(separator);for v in args{f(v);}
            },
            Self::StringSplitLimit{receiver,separator,args}=>{
                f(receiver);f(separator);for v in args{f(v);}
            },
            Self::StringSplitSearch{receiver,args}=>{
                f(receiver);for v in args{f(v);}
            },
            Self::RegExpMatchAllInput{receiver}=>f(receiver),
            Self::RegExpMatchAll{state,..}=>{
                for v in [&mut state.rx,&mut state.input,&mut state.ctor,&mut state.matcher,&mut state.pattern]{f(v);}
            },
            Self::RegExpMatchAllNext{state,..}=>{
                for v in [&mut state.iterator,&mut state.matcher,&mut state.input,&mut state.result]{f(v);}
            },
            Self::StringMatchAll{state,..}=>{
                for v in [&mut state.receiver,&mut state.search,&mut state.rx]{f(v);}
            },
            Self::RegExpSplit{state,..}=>{
                for v in [&mut state.rx,&mut state.input,&mut state.limit,&mut state.ctor,
                          &mut state.splitter,&mut state.result]{f(v);}
                for v in &mut state.output{f(v);}
            },
            Self::RegExpSplitInput{receiver,limit}=>{f(receiver);f(limit);},
            Self::StringSymbolLookup{receiver,search,..}=>{f(receiver);f(search);},
            Self::StringSymbolPattern{receiver,..}=>f(receiver),
            Self::StringSymbolInvokeLookup{receiver,rx,..}=>{f(receiver);f(rx);},
            Self::StringSymbolDone=>{},
            Self::RegExpSymbolInput{receiver,..}=>f(receiver),
            Self::RegExpSymbol{state,..}=>{
                for value in [&mut state.receiver,&mut state.input,&mut state.previous,&mut state.result]{f(value);}
            },
            Self::RegExpInput{receiver,..}|Self::RegExpToString{receiver,..}=>f(receiver),
            Self::RegExpCompile{receiver,pattern,flags,..}=>{
                f(receiver);f(pattern);f(flags);
            },
            Self::RegExpExecLookup{receiver,input}|Self::RegExpIndex{receiver,input,..}=>{f(receiver);f(input);},
            Self::RegExpCustomResult|Self::RegExpWrite{..}|Self::PortedStringRegExpReplaceCoerced|Self::StringConstruct=>{},
            Self::JsonParseText{reviver}=>f(reviver),
            Self::StringSubstr{start,length}=>{f(start);f(length);},
            Self::SuppressedMessage{args,new_target}=>{
                for value in args{f(value);}
                if let Some(nt)=new_target{f(nt);}
            },
            Self::StringPad{text,length,fill,..}=>{f(text);f(length);f(fill);},
            Self::PortedStringReceiver{args,..}=>{for value in args{f(value);}},
            Self::PortedStringEffect{state,..}=>state.visit_values_mut(&mut f),
            Self::PortedStringSearch{receiver,args,..}=>{
                f(receiver);for value in args{f(value);}
            },
            Self::StringLocaleCompare{left,args,..}=>{
                f(left);for value in args {f(value);}
            },
            Self::TemporalCtorNumeric{args,..}=>{for value in args{f(value);}},
            Self::TemporalNormalize{receiver,args,..}|Self::TemporalPlainDateNumber{receiver,args,..}|
            Self::TemporalRelativeTo{receiver,args,..}=>{
                f(receiver);for value in args{f(value);}
            },
            Self::TemporalEnumOption{receiver,args,..}|
            Self::TemporalRoundIncrement{receiver,args,..}|
            Self::TemporalLeapWrappedTime{receiver,args,..}=>{
                f(receiver);for value in args{f(value);}
            },
            Self::TemporalDifferenceOptions{receiver,args,converted,..}|
            Self::TemporalMiscOptions{receiver,args,converted,..}=>{
                f(receiver);for value in args{f(value);}
                for value in converted{f(value);}
            },
            Self::SetDone|Self::StringTrim{..}|Self::ToStringTag{..}=>{},
            Self::BufferSlice(state)=>state.visit_values_mut(&mut f),
            Self::BufferImmutable{state,..}=>state.visit_values_mut(&mut f),
            Self::ArrayLengthNumber{target,desc,..}=>{
                f(target);
                for v in [&mut desc.value,&mut desc.get,&mut desc.set].into_iter().flatten(){f(v);}
            }
            Self::ArgsLength(state)|Self::ArgsElement(state)=>state.visit_values_mut(&mut f),
            Self::ArgsNumber{state,object,..}=>{state.visit_values_mut(&mut f);f(object);},
            Self::Key{args,..}=>{for v in args{f(v);}},
            Self::Descriptor{target,key,source,desc,proxy_result,..}|Self::DescriptorHas{target,key,source,desc,proxy_result,..}=>{
                if let Some(state)=proxy_result{state.visit_values_mut(&mut f);}
                for v in [target,key,source]{f(v);}
                for v in [&mut desc.value,&mut desc.get,&mut desc.set].into_iter().flatten(){f(v);}
            }
        }
    }
}
impl Interpreter {
    // Dispatch only observable array-length conversions through the existing
    // continuation; primitive and ordinary indexed stores stay on fast paths.
    /// Annex B compile is in-place and dynamically observable. A RegExp
    /// pattern uses its private [[OriginalSource]]/[[OriginalFlags]] and
    /// cannot consult user getters; an ordinary object invokes ToString
    /// exactly once via the verified guest ABI.
    fn vm_regexp_compile_start(
        &mut self,module:&BytecodeModule,receiver:Value,args:Vec<Value>
    )->Result<BuiltinOutcome,String>{
        let Value::Object(o)=&receiver else{
            return Err("TypeError: RegExp.compile requires RegExp receiver".into());
        };
        if !self.regexp_slots.contains_key(&o.0)
            || crate::vm::helpers::shape_name_of(&self.heap,*o).as_deref()!=Some("RegExp")
            || self.vm_is_proxy(&receiver)
        {
            return Err("TypeError: incompatible RegExp.compile receiver".into());
        }
        let proto=crate::vm::helpers::proto_of(crate::vm::helpers::heap_get(&self.heap,*o)?);
        if proto.and_then(|p|crate::vm::helpers::shape_name_of(&self.heap,p)).as_deref()!=Some("RegExpPrototype"){
            return Err("TypeError: RegExp.compile receiver is a subclass".into());
        }
        // RegExpInitialize step 1: an absent OR explicitly undefined
        // pattern means the empty source. ToString(undefined) by itself
        // would instead produce "undefined", so normalize before invoking
        // any guest-facing coercion continuation.
        let pattern=match args.first().cloned(){
            None|Some(Value::Undefined)=>Value::String(String::new().into()),
            Some(v)=>v,
        };
        let flags=args.get(1).cloned().unwrap_or(Value::Undefined);
        if matches!(&pattern,Value::Object(p) if self.regexp_slots.contains_key(&p.0)){
            // In this case an explicit flags argument is rejected BEFORE
            // any coerced getter; the native slot path handles both facts.
            return Ok(BuiltinOutcome::Direct(self.vm_regexp_compile_in_place(receiver,&args)?));
        }
        self.reflect_callback(module,ReflectContinuation::RegExpCompile{
            receiver,pattern:Value::Undefined,flags,phase:0},
            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},
            Value::Undefined,vec![pattern])
    }

    fn vm_regexp_compile_accept(
        &mut self,module:&BytecodeModule,receiver:Value,pattern:Value,flags:Value,
        phase:u8,value:Value
    )->Result<BuiltinOutcome,String>{
        if !matches!(value,Value::String(_)|Value::Utf16String(_)){
            return Err("InternalError: RegExp.compile ToString did not yield string".into());
        }
        if phase==0 {
            if matches!(flags,Value::Undefined){
                return Ok(BuiltinOutcome::Direct(self.vm_regexp_compile_in_place(receiver,&[value])?));
            }
            return self.reflect_callback(module,ReflectContinuation::RegExpCompile{
                receiver,pattern:value,flags:Value::Undefined,phase:1},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},
                Value::Undefined,vec![flags]);
        }
        if phase!=1{return Err("InternalError: invalid RegExp.compile conversion phase".into());}
        Ok(BuiltinOutcome::Direct(self.vm_regexp_compile_in_place(receiver,&[pattern,value])?))
    }

    // Canonical RegExp operations suspend only at observable guest calls.
    // Compiled programs are cached on canonical heap owners and relocated by GC.
    fn regexp_to_string_accept(
        &mut self,module:&BytecodeModule,receiver:Value,source:Option<Vec<u16>>,
        phase:u8,v:Value,
    )->Result<BuiltinOutcome,String>{
        let to_units=|v:Value|->Result<Vec<u16>,String>{
            match v{
                Value::String(s)=>Ok(s.encode_utf16().collect()),
                Value::Utf16String(units)=>Ok(units.to_vec()),
                _=>Err("InternalError: RegExp ToString conversion must return string".into()),
            }
        };
        match phase{
            0|2=>self.reflect_callback(module,
                ReflectContinuation::RegExpToString{receiver,source,phase:phase+1},
                Value::BuiltinMethod{
                    receiver:Box::new(Value::Null),
                    method:"TemplateToString".into()
                },Value::Undefined,vec![v]),
            1=>{
                let source=to_units(v)?;
                self.reflect_suboperation(module,
                    ReflectContinuation::RegExpToString{
                        receiver:receiver.clone(),source:Some(source),phase:2
                    },"Reflect.get",vec![receiver,Value::String("flags".into())])
            }
            3=>{
                let src=source.ok_or("InternalError: RegExp source continuation missing")?;
                let flags=to_units(v)?;
                Ok(BuiltinOutcome::Direct(Value::from_utf16_units(
                    crate::runtime::regexp_protocol::regexp_to_string_units(&src,&flags))))
            }
            _=>Err("InternalError: RegExp toString continuation phase".into())
        }
    }

    fn regexp_to_string_primitive(&self,value:Value)->Result<Value,String>{
        match value{
            Value::String(_)|Value::Utf16String(_)=>Ok(value),
            Value::Symbol(_)=>Err("TypeError: Cannot convert Symbol to string".into()),
            Value::Object(o) if crate::vm::helpers::bigint_digits(&self.heap,&Value::Object(o)).is_some()=>{
                Ok(Value::String(crate::vm::helpers::bigint_digits(&self.heap,&Value::Object(o)).unwrap().to_owned().into()))
            },
            Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}=>Err("TypeError: RegExp ToString requires ToPrimitive completion".into()),
            primitive=>Ok(Value::String(crate::vm::helpers::render(&primitive).into())),
        }
    }





    fn vm_regexp_replace_guest_start(
        &mut self,module:&BytecodeModule,rx:Value,input:Value,replacement:Value
    )->Result<BuiltinOutcome,String>{
        let state=RegExpReplaceGuestState{
            rx:rx.clone(),input,replacement,result:Value::Undefined,
            matched:Vec::new(),captures:Vec::new(),
            capture_count:0,capture_index:0,position:0,
            global:false,unicode:false,results:Vec::new(),processed:0,
            output:Vec::new(),cursor:0,
            named_groups:Value::Undefined,named_index:0,named_output:Vec::new(),
        };
        self.reflect_suboperation(module,ReflectContinuation::RegExpReplaceGuest{
            state,phase:RegExpReplaceGuestPhase::Flags
        },"Reflect.get",vec![rx,Value::String("flags".into())])
    }

    fn vm_regexp_replace_guest_get(
        &mut self,module:&BytecodeModule,state:RegExpReplaceGuestState,
        phase:RegExpReplaceGuestPhase,key:&str
    )->Result<BuiltinOutcome,String>{
        let target=if matches!(phase,RegExpReplaceGuestPhase::ExecLookup){
            state.rx.clone()
        }else{state.result.clone()};
        self.reflect_suboperation(module,ReflectContinuation::RegExpReplaceGuest{
            state,phase},"Reflect.get",
            vec![target,Value::String(key.to_string().into())])
    }

    fn vm_regexp_replace_guest_string(
        &mut self,module:&BytecodeModule,state:RegExpReplaceGuestState,
        phase:RegExpReplaceGuestPhase,v:Value
    )->Result<BuiltinOutcome,String>{
        self.reflect_callback(module,ReflectContinuation::RegExpReplaceGuest{state,phase},
            Value::BuiltinMethod{
                receiver:Box::new(Value::Null),method:"TemplateToString".into()
            },Value::Undefined,vec![v])
    }

    fn vm_regexp_replace_guest_number(
        &mut self,module:&BytecodeModule,state:RegExpReplaceGuestState,
        phase:RegExpReplaceGuestPhase,v:Value
    )->Result<BuiltinOutcome,String>{
        if self.reflect_object(&v){
            return self.reflect_callback(module,
                ReflectContinuation::RegExpReplaceGuest{state,phase},
                Value::BuiltinMethod{
                    receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()
                },Value::Undefined,vec![v]);
        }
        self.vm_regexp_replace_guest_accept(module,state,phase,v)
    }

    fn vm_regexp_replace_guest_next_capture(
        &mut self,module:&BytecodeModule,state:RegExpReplaceGuestState
    )->Result<BuiltinOutcome,String>{
        if state.capture_index < state.capture_count {
            let key=(state.capture_index+1).to_string();
            return self.vm_regexp_replace_guest_get(
                module,state,RegExpReplaceGuestPhase::Capture,&key);
        }
        self.vm_regexp_replace_guest_get(
            module,state,RegExpReplaceGuestPhase::Groups,"groups")
    }


    /// Results must remain rooted and complete before invoking the callback.
    fn vm_regexp_replace_guest_process_next(
        &mut self,module:&BytecodeModule,mut state:RegExpReplaceGuestState
    )->Result<BuiltinOutcome,String>{
        if state.processed>=state.results.len(){
            let source=state.input.string_units().ok_or(
                "InternalError: missing RegExp replacement input")?;
            if state.cursor>source.len(){
                return Err("InternalError: RegExp replacement cursor out of bounds".into());
            }
            let size=state.output.len().saturating_add(source.len()-state.cursor);
            if size>(1<<26){
                return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                    "RangeError","RegExp replacement result too long")?));
            }
            state.output.extend_from_slice(&source[state.cursor..]);
            return Ok(BuiltinOutcome::Direct(Value::from_utf16_units(state.output)));
        }
        state.result=state.results[state.processed].clone();
        state.matched.clear();
        state.captures.clear();
        state.capture_count=0;
        state.capture_index=0;
        state.position=0;
        self.vm_regexp_replace_guest_get(
            module,state,RegExpReplaceGuestPhase::Length,"length")
    }
    fn vm_regexp_replace_guest_append(
        &mut self,module:&BytecodeModule,mut state:RegExpReplaceGuestState,
        replacement:Vec<u16>
    )->Result<BuiltinOutcome,String>{
        let source=state.input.string_units().ok_or(
            "InternalError: missing guest RegExp replacement input")?;
        if state.position>=state.cursor{
            let size=state.output.len().saturating_add(
                state.position-state.cursor).saturating_add(replacement.len());
            if size>(1<<26){
                return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                    "RangeError","RegExp replacement output too long")?));
            }
            state.output.extend_from_slice(&source[state.cursor..state.position]);
            state.output.extend_from_slice(&replacement);
            state.cursor=state.position.saturating_add(state.matched.len())
                .min(source.len());
        }
        state.processed+=1;
        self.vm_regexp_replace_guest_process_next(module,state)
    }
    fn vm_regexp_replace_guest_set_index(
        &mut self,module:&BytecodeModule,state:RegExpReplaceGuestState,
        phase:RegExpReplaceGuestPhase,index:u64
    )->Result<BuiltinOutcome,String>{
        let rx=state.rx.clone();
        self.reflect_suboperation(module,ReflectContinuation::RegExpReplaceGuest{
            state,phase
        },"Reflect.set",vec![rx,Value::String("lastIndex".into()),
                            Value::Number(index as f64)])
    }


    /// Stateful GetSubstitution scanner. When a named group token appears
    /// it suspends on observable Reflect.get(groups,key), preserving the
    /// output constructed so far. Escaped dollars and numbered captures
    /// are consumed without re-parsing or re-invoking a getter.
    fn vm_regexp_replace_guest_named_step(
        &mut self,module:&BytecodeModule,mut state:RegExpReplaceGuestState
    )->Result<BuiltinOutcome,String>{
        use RegExpReplaceGuestPhase as P;
        let source=state.input.string_units().ok_or(
            "InternalError: missing RegExp named source")?;
        let pattern=state.replacement.string_units().ok_or(
            "InternalError: missing RegExp named template")?;
        let end=state.position.saturating_add(state.matched.len()).min(source.len());
        while state.named_index<pattern.len(){
            let i=state.named_index;
            if pattern[i]!=36 || i+1>=pattern.len(){
                state.named_output.push(pattern[i]);
                state.named_index+=1;
                continue;
            }
            match pattern[i+1]{
                36=>{state.named_output.push(36);state.named_index+=2;}
                38=>{state.named_output.extend_from_slice(&state.matched);state.named_index+=2;}
                96=>{
                    state.named_output.extend_from_slice(&source[..state.position]);
                    state.named_index+=2;
                }
                39=>{state.named_output.extend_from_slice(&source[end..]);state.named_index+=2;}
                60=>{
                    if let Some(close)=((i+2)..pattern.len()).find(|&j|pattern[j]==62){
                        let name=Value::from_utf16_units(pattern[i+2..close].to_vec());
                        let target=state.named_groups.clone();
                        state.named_index=close+1;
                        return self.reflect_suboperation(module,
                            ReflectContinuation::RegExpReplaceGuest{
                                state,phase:P::NamedCapture
                            },"Reflect.get",vec![target,name]);
                    }
                    state.named_output.push(36);state.named_index+=1;
                }
                d @ 48..=57=>{
                    let a=(d-48)as usize;
                    let b=pattern.get(i+2)
                        .filter(|d|(48..=57).contains(*d))
                        .map(|d|(*d-48)as usize);
                    let n2=b.map(|v|a*10+v);
                    if let Some(n)=n2.filter(|n|*n>0&&*n<=state.captures.len()){
                        if let Some(cap)=&state.captures[n-1]{
                            state.named_output.extend_from_slice(cap);
                        }
                        state.named_index+=3;
                    }else if a>0&&a<=state.captures.len(){
                        if let Some(cap)=&state.captures[a-1]{
                            state.named_output.extend_from_slice(cap);
                        }
                        state.named_index+=2;
                    }else{state.named_output.push(36);state.named_index+=1;}
                }
                _=>{state.named_output.push(36);state.named_index+=1;}
            }
            if state.named_output.len()>(1<<26){
                return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                    "RangeError","named RegExp substitution too long")?));
            }
        }
        let output=std::mem::take(&mut state.named_output);
        self.vm_regexp_replace_guest_append(module,state,output)
    }

    fn vm_regexp_replace_guest_accept(
        &mut self,module:&BytecodeModule,mut state:RegExpReplaceGuestState,
        phase:RegExpReplaceGuestPhase,v:Value
    )->Result<BuiltinOutcome,String>{
        use RegExpReplaceGuestPhase as P;
        match phase{
            P::Flags=>self.vm_regexp_replace_guest_string(module,state,P::FlagsString,v),
            P::FlagsString=>{
                let flags=v.string_units().ok_or(
                    "InternalError: guest RegExp flags conversion")?;
                state.global=flags.contains(&('g' as u16));
                state.unicode=flags.contains(&('u' as u16))
                    ||flags.contains(&('v' as u16));
                if state.global{
                    return self.vm_regexp_replace_guest_set_index(
                        module,state,P::GlobalReset,0);
                }
                self.vm_regexp_replace_guest_get(module,state,P::ExecLookup,"exec")
            }
            P::GlobalReset|P::GlobalAdvanceSet=>{
                if v!=Value::Bool(true){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","cannot write RegExp lastIndex")?));
                }
                self.vm_regexp_replace_guest_get(module,state,P::ExecLookup,"exec")
            }
            P::ExecLookup=>{
                let chosen=if self.reflect_callable(&v){
                    v
                }else if matches!(&state.rx,Value::Object(o) if
                    self.regexp_slots.contains_key(&o.0)){
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),
                        method:"RegExp.exec".into()}
                }else{
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","RegExp has no callable exec or native internal matcher")?));
                };
                let rx=state.rx.clone();
                let input=state.input.clone();
                self.reflect_callback(module,ReflectContinuation::RegExpReplaceGuest{
                    state,phase:P::ExecResult
                },chosen,rx,vec![input])
            }
            P::ExecResult=>{
                if matches!(v,Value::Null){
                    return self.vm_regexp_replace_guest_process_next(module,state);
                }
                if !self.reflect_object(&v){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","RegExp exec result must be object or null")?));
                }
                state.result=v.clone();
                state.results.push(v);
                if state.results.len()>100_000{
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "RangeError","excessive guest RegExp match results")?));
                }
                if state.global{
                    return self.vm_regexp_replace_guest_get(
                        module,state,P::GlobalMatched,"0");
                }
                self.vm_regexp_replace_guest_process_next(module,state)
            }
            P::GlobalMatched=>self.vm_regexp_replace_guest_string(
                module,state,P::GlobalMatchedString,v),
            P::GlobalMatchedString=>{
                let matched=v.string_units().ok_or(
                    "InternalError: RegExp global match not String")?;
                if !matched.is_empty(){
                    return self.vm_regexp_replace_guest_get(
                        module,state,P::ExecLookup,"exec");
                }
                let rx=state.rx.clone();
                self.reflect_suboperation(module,ReflectContinuation::RegExpReplaceGuest{
                    state,phase:P::GlobalLastIndex
                },"Reflect.get",vec![rx,Value::String("lastIndex".into())])
            }
            P::GlobalLastIndex=>self.vm_regexp_replace_guest_number(
                module,state,P::GlobalLastIndexNumber,v),
            P::GlobalLastIndexNumber=>{
                if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","Cannot convert BigInt to number")?));
                }
                let n=crate::runtime::coercion::primitive_to_number(&v)
                    .ok_or("VM continuation required for RegExp lastIndex ToNumber")??;
                let index=if n.is_nan()||n<=0.0{0}else{
                    n.trunc().min(9_007_199_254_740_991.0) as u64
                };
                let text=state.input.string_units().ok_or(
                    "InternalError: missing RegExp global input")?;
                let next=crate::runtime::regexp_protocol::advance_string_index(
                    &text,index,state.unicode)?;
                self.vm_regexp_replace_guest_set_index(
                    module,state,P::GlobalAdvanceSet,next)
            }
            P::Length=>self.vm_regexp_replace_guest_number(module,state,P::LengthNumber,v),
            P::LengthNumber=>{
                if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","Cannot convert BigInt to number")?));
                }
                let num=crate::runtime::coercion::primitive_to_number(&v)
                    .ok_or("VM continuation required for RegExp result length ToNumber")??;
                state.capture_count=if num.is_nan()||num<1.0{0}else{
                    (num.floor() as usize).saturating_sub(1).min(100_000)
                };
                self.vm_regexp_replace_guest_get(module,state,P::Matched,"0")
            }
            P::Matched=>self.vm_regexp_replace_guest_string(module,state,P::MatchedString,v),
            P::MatchedString=>{
                state.matched=v.string_units().ok_or(
                    "InternalError: RegExp guest matched string")?;
                self.vm_regexp_replace_guest_get(module,state,P::Index,"index")
            }
            P::Index=>self.vm_regexp_replace_guest_number(module,state,P::IndexNumber,v),
            P::IndexNumber=>{
                if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","Cannot convert BigInt to number")?));
                }
                let n=crate::runtime::coercion::primitive_to_number(&v)
                    .ok_or("VM continuation required for RegExp match index ToNumber")??;
                let len=state.input.string_units().ok_or(
                    "InternalError: RegExp input UTF16 missing")?.len();
                state.position=if n.is_nan()||n<=0.0{0}else{
                    n.trunc().min(len as f64) as usize
                };
                self.vm_regexp_replace_guest_next_capture(module,state)
            }
            P::Capture=>{
                if matches!(v,Value::Undefined){
                    state.captures.push(None);
                    state.capture_index+=1;
                    return self.vm_regexp_replace_guest_next_capture(module,state);
                }
                self.vm_regexp_replace_guest_string(module,state,P::CaptureString,v)
            }
            P::CaptureString=>{
                state.captures.push(Some(v.string_units().ok_or(
                    "InternalError: RegExp capture not string")?));
                state.capture_index+=1;
                self.vm_regexp_replace_guest_next_capture(module,state)
            }
            P::Groups=>{
                if self.reflect_callable(&state.replacement){
                    // Callback gets (match,...captures,position,source[,groups]).
                    // Pass groups unchanged (including null/primitive).
                    let mut args=Vec::with_capacity(state.captures.len()+4);
                    args.push(Value::from_utf16_units(state.matched.clone()));
                    for capture in &state.captures{
                        args.push(capture.as_ref()
                            .map(|v|Value::from_utf16_units(v.clone()))
                            .unwrap_or(Value::Undefined));
                    }
                    args.push(Value::Number(state.position as f64));
                    args.push(state.input.clone());
                    if !matches!(v,Value::Undefined){args.push(v);}
                    let callback=state.replacement.clone();
                    return self.reflect_callback(module,
                        ReflectContinuation::RegExpReplaceGuest{
                            state,phase:P::CallbackResult
                        },callback,Value::Undefined,args);
                }
                // Template path performs ToObject(groups), even without
                // named capture substitution.
                if matches!(v,Value::Null){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","Cannot convert null to object")?));
                }
                let source=state.input.string_units().ok_or(
                    "InternalError: RegExp guest input not string")?;
                let template=state.replacement.string_units().ok_or(
                    "InternalError: RegExp guest replacement not string")?;
                if !matches!(v,Value::Undefined) &&
                    template.windows(2).any(|pair|pair==[36,60]){
                    state.named_groups=if self.reflect_object(&v){
                        v
                    }else{
                        self.vm_wrap_primitive(v)?
                    };
                    state.named_index=0;
                    state.named_output.clear();
                    return self.vm_regexp_replace_guest_named_step(module,state);
                }
                let expanded=Self::vm_regexp_replace_substitution(
                    &template,&state.matched,&source,state.position,
                    &state.captures,&[])?;
                self.vm_regexp_replace_guest_append(module,state,expanded)
            }
            P::NamedCapture=>{
                if matches!(v,Value::Undefined){
                    return self.vm_regexp_replace_guest_named_step(module,state);
                }
                self.vm_regexp_replace_guest_string(module,state,P::NamedCaptureText,v)
            }
            P::NamedCaptureText=>{
                let text=v.string_units().ok_or(
                    "InternalError: RegExp named capture ToString did not return String")?;
                state.named_output.extend_from_slice(&text);
                self.vm_regexp_replace_guest_named_step(module,state)
            }
            P::CallbackResult=>self.vm_regexp_replace_guest_string(
                module,state,P::CallbackText,v),
            P::CallbackText=>{
                let units=v.string_units().ok_or(
                    "InternalError: RegExp functional replacement result not String")?;
                self.vm_regexp_replace_guest_append(module,state,units)
            }
        }
    }

    /// The native simple RegExp replacement kernel is used only for a real
    /// compiled internal RegExp with the intrinsic exec and a string template.
    /// Its callbacks/accessors are deliberately NOT optimized through this
    /// path; they require a separate guest-visible RegExpExec continuation.
    fn vm_regexp_replace_start(
        &mut self,module:&BytecodeModule,rx:Value,input:Value,replacement:Value
    )->Result<BuiltinOutcome,String>{
        if !self.reflect_object(&rx){
            return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                "TypeError","RegExp.prototype[Symbol.replace] requires object receiver")?));
        }
        self.reflect_callback(module,ReflectContinuation::RegExpReplaceInput{
            rx,replacement},Value::BuiltinMethod{
                receiver:Box::new(Value::Null),method:"TemplateToString".into()
            },Value::Undefined,vec![input])
    }
    fn vm_regexp_replace_prepare_text(
        &mut self,module:&BytecodeModule,rx:Value,input:Value,replacement:Value
    )->Result<BuiltinOutcome,String>{
        if self.reflect_callable(&replacement){
            return self.vm_regexp_replace_guest_start(module,rx,input,replacement);
        }
        self.reflect_callback(module,ReflectContinuation::RegExpReplaceText{
            rx,input},Value::BuiltinMethod{
                receiver:Box::new(Value::Null),method:"TemplateToString".into()
            },Value::Undefined,vec![replacement])
    }

    fn vm_regexp_replace_substitution(
        template:&[u16], matched:&[u16], source:&[u16],
        position:usize, captures:&[Option<Vec<u16>>],
        names:&[(String,Option<(usize,usize)>)]
    )->Result<Vec<u16>,String>{
        let mut out=Vec::with_capacity(template.len());
        let after=position.saturating_add(matched.len()).min(source.len());
        let mut i=0;
        while i<template.len(){
            if template[i]!=36||i+1>=template.len(){
                out.push(template[i]);i+=1;continue;
            }
            match template[i+1]{
                36=>{out.push(36);i+=2;}
                38=>{out.extend_from_slice(matched);i+=2;}
                96=>{out.extend_from_slice(&source[..position.min(source.len())]);i+=2;}
                39=>{out.extend_from_slice(&source[after..]);i+=2;}
                60 if !names.is_empty()=>{
                    if let Some(end)=((i+2)..template.len()).find(|&j|template[j]==62){
                        let name=&template[i+2..end];
                        let found=names.iter().find(|(key,_)|
                            key.encode_utf16().eq(name.iter().copied()));
                        if let Some((_,span))=found{
                            if let Some((a,b))=span{
                                out.extend_from_slice(&source[*a..*b]);
                            }
                        }
                        i=end+1;
                    }else{out.push(36);i+=1;}
                }
                d @ 48..=57=>{
                    let a=(d-48)as usize;
                    let b=template.get(i+2).filter(|d|(48..=57).contains(*d))
                        .map(|d|(*d-48)as usize);
                    let n2=b.map(|v|a*10+v);
                    if let Some(n)=n2.filter(|n|*n>0&&*n<=captures.len()){
                        if let Some(cap)=&captures[n-1]{out.extend_from_slice(cap);}
                        i+=3;
                    }else if a>0&&a<=captures.len(){
                        if let Some(cap)=&captures[a-1]{out.extend_from_slice(cap);}
                        i+=2;
                    }else{out.push(36);i+=1;}
                }
                _=>{out.push(36);i+=1;}
            }
            if out.len()>(1<<26){return Err("RangeError: replacement output too long".into());}
        }
        Ok(out)
    }

    fn vm_regexp_replace_native(
        &mut self,receiver:Value,input:Value,replacement:Value
    )->Result<Value,String>{
        use crate::vm::ops_classes::{PropOutcome,SetOutcome};
        let Value::Object(o)=receiver.clone() else{
            return Err("TypeError: RegExp replacement receiver must be an object".into());
        };
        if !self.regexp_slots.contains_key(&o.0) || self.vm_is_proxy(&receiver){
            return Err("VM continuation required for non-native RegExp replacement".into());
        }
        if !matches!(replacement,Value::String(_)|Value::Utf16String(_)){
            return Err("InternalError: RegExp replacement template not string".into());
        }
        // Protect observable RegExpExec dispatch: custom exec is a guest
        // function (and might mutate lastIndex, props, or throw).
        let exec=match self.vm_get_prop_or_accessor(receiver.clone(),
            Value::String("exec".into()))?{
            PropOutcome::Value(f)=>f,
            PropOutcome::Getter(..)=>
                return Err("VM continuation required for RegExp exec getter".into())
        };
        if !matches!(exec,Value::BuiltinMethod{method,..} if
            crate::vm::realms::split_realm_builtin(&method)
                .map(|(_,s)|s).unwrap_or(&method)=="RegExp.exec"){
            return Err("VM continuation required for guest RegExp exec".into());
        }
        let flags=match self.vm_get_prop_or_accessor(receiver.clone(),
            Value::String("flags".into()))?{
            PropOutcome::Value(v)=>v,
            PropOutcome::Getter(Value::BuiltinMethod{method,..},_) if
                method=="RE.get flags"=>self.vm_regexp_getter(receiver.clone(),"flags")?,
            PropOutcome::Getter(..)=>
                return Err("VM continuation required for custom RegExp flags getter".into())
        };
        let flags=flags.string_units().ok_or(
            "VM continuation required for RegExp flags ToString")?;
        let global=flags.contains(&('g' as u16));
        let unicode=global&&(flags.contains(&('u' as u16))||flags.contains(&('v' as u16)));
        let text=input.string_units().ok_or("InternalError: regexp input not string")?;
        let template=replacement.string_units().ok_or("InternalError: template not string")?;
        let regex=self.regexp_slots.get(&o.0).cloned()
            .ok_or("InternalError: missing compiled regexp")?;
        let heap_flags=self.heap.get(o).fields.get(1).cloned().unwrap_or(Value::Undefined);
        let internal_flags=heap_flags.string_units().unwrap_or_default();
        let internal_global=internal_flags.contains(&('g' as u16));
        let sticky=internal_flags.contains(&('y' as u16));
        if global!=internal_global{
            return Err("VM continuation required for RegExp observed/internal global mismatch".into());
        }
        let set_index=|vm:&mut Self,pos:usize|->Result<(),String>{
            match vm.vm_set_prop_or_accessor(receiver.clone(),
                Value::String("lastIndex".into()),Value::Number(pos as f64))?{
                SetOutcome::Done(true)=>Ok(()),
                SetOutcome::Done(false)=>Err("TypeError: RegExp lastIndex not writable".into()),
                SetOutcome::Setter(..)=>Err("VM continuation required for RegExp lastIndex setter".into()),
            }
        };
        let mut start=0usize;
        if global{
            set_index(self,0)?;
        }else if sticky{
            let idx=match self.vm_get_prop_or_accessor(receiver.clone(),
                Value::String("lastIndex".into()))?{
                PropOutcome::Value(v)=>v,
                PropOutcome::Getter(..)=>return Err(
                    "VM continuation required for RegExp lastIndex getter".into())
            };
            let n=crate::runtime::coercion::primitive_to_number(&idx)
                .ok_or("VM continuation required for RegExp lastIndex ToNumber")??;
            start=if n.is_nan()||n<=0.0{0}else{
                n.trunc().min(9_007_199_254_740_991.0) as usize
            };
        }
        let mut matches=Vec::new();
        loop{
            let m=if start>text.len(){None}else{
                regex.find_utf16(&text,start,sticky)?
            };
            let Some(m)=m else{
                if global||sticky{set_index(self,0)?;}
                break;
            };
            if global||sticky{set_index(self,m.end)?;}
            let next=m.end;
            if global && m.start==m.end{
                start=if unicode&&next+1<text.len()
                    && (0xd800..=0xdbff).contains(&text[next])
                    && (0xdc00..=0xdfff).contains(&text[next+1]){next+2}else{next+1};
                set_index(self,start)?;
            }else{start=next;}
            matches.push(m);
            if matches.len()>100_000{return Err(
                "RangeError: excessive RegExp replacement matches".into());
            }
            if !global{break;}
        }
        if matches.is_empty(){return Ok(input);}
        let mut out=Vec::<u16>::new();
        let mut cursor=0usize;
        for m in &matches{
            let position=m.start.min(text.len());
            let end=m.end.min(text.len());
            let matched=&text[position..end];
            let captures=m.groups.iter().skip(1)
                .map(|g|g.map(|(a,b)|text[a..b].to_vec()))
                .collect::<Vec<_>>();
            let names=crate::runtime::regexp_results::named_ranges(m);
            let expanded=Self::vm_regexp_replace_substitution(
                &template,matched,&text,position,&captures,&names)?;
            if position>=cursor{
                let count=out.len().saturating_add(position-cursor).saturating_add(expanded.len());
                if count>(1<<26){return Err("RangeError: replacement too long".into());}
                out.extend_from_slice(&text[cursor..position]);
                out.extend_from_slice(&expanded);
                cursor=end;
            }
        }
        out.extend_from_slice(&text[cursor..]);
        if out.len()>(1<<26){return Err("RangeError: replacement too long".into());}
        Ok(Value::from_utf16_units(out))
    }


    fn vm_array_fill_guest_start(
        &mut self,module:&BytecodeModule,receiver:Value,args:Vec<Value>
    )->Result<BuiltinOutcome,String>{
        if matches!(receiver,Value::Null|Value::Undefined){
            return Err("TypeError: Array.fill on nullish receiver".into());
        }
        let target=if self.reflect_object(&receiver){receiver}
            else{self.vm_wrap_primitive(receiver)?};
        let state=ArrayFillGuestState{
            target:target.clone(),
            value:args.first().cloned().unwrap_or(Value::Undefined),
            start:args.get(1).cloned().unwrap_or(Value::Undefined),
            end:args.get(2).cloned().unwrap_or(Value::Undefined),
            length:0,index:0,final_index:0,
        };
        self.reflect_suboperation(module,
            ReflectContinuation::ArrayFillGuest{
                state,phase:ArrayFillGuestPhase::Length
            },"Reflect.get",vec![target,Value::String("length".into())])
    }
    fn vm_array_fill_guest_numeric(
        &mut self,module:&BytecodeModule,state:ArrayFillGuestState,
        phase:ArrayFillGuestPhase,v:Value
    )->Result<BuiltinOutcome,String>{
        if self.reflect_object(&v){
            return self.reflect_callback(module,
                ReflectContinuation::ArrayFillGuest{state,phase},
                Value::BuiltinMethod{
                    receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()
                },Value::Undefined,vec![v]);
        }
        self.vm_array_fill_guest_resume(module,state,phase,v)
    }
    fn vm_array_fill_guest_next(
        &mut self,module:&BytecodeModule,state:ArrayFillGuestState
    )->Result<BuiltinOutcome,String>{
        if state.index>=state.final_index{
            return Ok(BuiltinOutcome::Direct(state.target));
        }
        // ES 23.1.3.11 step 7 is a plain Set loop. When neither the receiver
        // nor any object on its prototype chain can observe an individual
        // Set, write the whole [index, final_index) range into the dense
        // backing store in one pass instead of parking a Reflect.set
        // continuation per element (which cost ~10 us/element and made
        // `array.length = 10000; array.fill(7, 0)` take ~95 ms).
        if self.vm_array_fill_bulk(&state)?{
            return Ok(BuiltinOutcome::Direct(state.target));
        }
        let target=state.target.clone();
        let key=Value::String(state.index.to_string().into());
        let value=state.value.clone();
        self.reflect_suboperation(module,ReflectContinuation::ArrayFillGuest{
            state,phase:ArrayFillGuestPhase::Set
        },"Reflect.set",vec![target,key,value])
    }

    /// ES 23.1.3.11 `Array.prototype.fill` bulk store.
    ///
    /// Every observable step of the algorithm has already run by the time
    /// this is called: LengthOfArrayLike (the `length` getter),
    /// ToIntegerOrInfinity of `start` and of `end`. What remains is step 7's
    /// Set loop, and one `Set(O, ToString(k), value, true)` is
    /// non-observable exactly when
    ///   * `O` is an ordinary Array whose own indexed properties are all
    ///     writable data properties — not a Proxy, no indexed descriptor,
    ///     no accessor sidecar, no sparse named descriptor, extensible, and
    ///     `length` resolving to the backing length rather than a field; and
    ///   * no object on `O`'s prototype chain owns any indexed property, so
    ///     OrdinarySet cannot reach an inherited setter nor fail on a
    ///     non-writable inherited data property.
    /// Under those conditions the Set is exactly `fields[k] = value` plus
    /// the length bookkeeping `vm_set_elem_index` performs, so the bulk
    /// write below is element-for-element the spec loop. Returns Ok(false) —
    /// never a wrong answer — whenever any condition fails, and the caller
    /// keeps the per-element resumable path.
    // Reuse the same fail-closed bulk proof for the already-coerced
    // dense integer-index shortcut. No second length/argument read.
    // An unsuccessful guard has not performed a guest write.
    pub(crate) fn vm_array_fill_coerced_bulk(
        &mut self, target:&Value, value:&Value, length:usize, index:usize, final_index:usize
    )->Result<bool,String>{
        if index>=final_index{return Ok(true);}
        if final_index>length || final_index-index>(1<<22){return Ok(false);}
        let state=ArrayFillGuestState{
            target:target.clone(),value:value.clone(),start:Value::Undefined,end:Value::Undefined,
            length,index,final_index,
        };
        self.vm_array_fill_bulk(&state)
    }

    fn vm_array_fill_bulk(&mut self,state:&ArrayFillGuestState)->Result<bool,String>{
        let Value::Object(o)=state.target else{return Ok(false)};
        // ---- receiver eligibility (read-only; no guest code can run) ----
        {
            let h=crate::vm::helpers::heap_get(&self.heap,o)?;
            if h.flags&crate::runtime::object::PROXY_INSTANCE!=0{return Ok(false);}
            if crate::runtime::object::has_indexed_descriptors(h){return Ok(false);}
            if !crate::runtime::object::is_extensible(h){return Ok(false);}
            let shape=self.heap.get_shape(h.shape_id).ok_or("missing Array shape")?;
            // `length` must be the backing length, not a shadowing field,
            // and the shape must carry no named slots at all.
            if shape.name!="Array"||!shape.field_names.is_empty()
                ||shape.flags!=crate::vm::helpers::FLAG_ARRAY{return Ok(false);}
        }
        if !crate::vm::helpers::is_array(&self.heap,o){return Ok(false);}
        if self.heap.indexed_accessors(o).is_some(){return Ok(false);}
        if self.heap.array_named(o).is_some(){return Ok(false);}
        if !self.array_length_writable(o){return Ok(false);}
        // The length observed through the (possibly coercing) getter must
        // still be the live array length; a getter may have resized it.
        if self.heap.array_length(o)!=state.length{return Ok(false);}
        // ---- prototype chain must own no indexed property ----
        let mut next=crate::vm::helpers::proto_of(crate::vm::helpers::heap_get(&self.heap,o)?);
        for _ in 0..256{
            let Some(p)=next else{break};
            if self.vm_is_proxy(&Value::Object(p)){return Ok(false);}
            // Exotic index-bearing prototypes would make the own-key scan
            // below linear in an unrelated length; decline instead.
            if crate::vm::helpers::heap_get(&self.heap,p)?.flags
                &crate::runtime::object::PROXY_INSTANCE!=0{return Ok(false);}
            let exotic={
                let hp=crate::vm::helpers::heap_get(&self.heap,p)?;
                let sp=self.heap.get_shape(hp.shape_id).ok_or("missing prototype shape")?;
                crate::vm::helpers::is_typed_array_name(&sp.name)
                    ||self.string_exotic_primitive(p).is_some()
            };
            if exotic{return Ok(false);}
            // `own_string_names(p, false)` is the engine's complete own
            // string-key enumeration (Object.getOwnPropertyNames), so a
            // chain link with no canonical index in it cannot intercept.
            for k in self.own_string_names(p,false)?{
                if crate::vm::helpers::canonical_array_index(&k).is_some(){
                    return Ok(false);
                }
            }
            next=crate::vm::helpers::proto_of(crate::vm::helpers::heap_get(&self.heap,p)?);
        }
        if next.is_some(){return Ok(false);}
        // ---- bulk write: fields[index..final_index] = value ----
        let start=state.index;
        let end=state.final_index;
        let value=state.value.clone();
        let h=crate::vm::helpers::heap_get_mut(&mut self.heap,o)?;
        let dense=h.fields.len();
        if end>dense{
            h.fields.try_reserve(end-dense)
                .map_err(|_|"RangeError: array allocation failed".to_string())?;
            h.fields.resize(end,Value::TdzSentinel);
        }
        // Holes are not own properties, so overwriting one is a plain
        // create; every slot in [start, end) receives the value exactly as
        // the spec's Set loop would store it.
        for slot in &mut h.fields[start..end]{*slot=value.clone();}
        // Keep the logical length in sync: equal to the dense prefix, the
        // override retires (this is what turns a sparse fill dense).
        self.heap.set_array_logical_length(o,self.heap.array_length(o));
        Ok(true)
    }
    fn vm_array_fill_guest_resume(
        &mut self,module:&BytecodeModule,mut state:ArrayFillGuestState,
        phase:ArrayFillGuestPhase,v:Value
    )->Result<BuiltinOutcome,String>{
        use ArrayFillGuestPhase as P;
        match phase{
            P::Length=>self.vm_array_fill_guest_numeric(
                module,state,P::LengthCoerced,v),
            P::LengthCoerced=>{
                let n=self.vm_array_copy_guest_number(&v)?;
                state.length=if n.is_nan()||n<=0.0{0}
                    else{n.trunc().min(9_007_199_254_740_991.0) as usize};
                let start=state.start.clone();
                self.vm_array_fill_guest_numeric(module,state,P::StartCoerced,start)
            }
            P::StartCoerced=>{
                let raw=self.vm_array_copy_guest_number(&v)?;
                state.index=Self::vm_array_copy_guest_relative(state.length,raw);
                if matches!(state.end,Value::Undefined){
                    state.final_index=state.length;
                    if state.final_index-state.index>(1<<22){
                        return Err("RangeError: Array.fill write iteration limit".into());
                    }
                    return self.vm_array_fill_guest_next(module,state);
                }
                let end=state.end.clone();
                self.vm_array_fill_guest_numeric(module,state,P::EndCoerced,end)
            }
            P::EndCoerced=>{
                let raw=self.vm_array_copy_guest_number(&v)?;
                state.final_index=Self::vm_array_copy_guest_relative(state.length,raw);
                if state.final_index.saturating_sub(state.index)>(1<<22){
                    return Err("RangeError: Array.fill write iteration limit".into());
                }
                self.vm_array_fill_guest_next(module,state)
            }
            P::Set=>{
                if !matches!(v,Value::Bool(true)){
                    return Err("TypeError: Cannot assign Array.fill element".into());
                }
                state.index+=1;
                self.vm_array_fill_guest_next(module,state)
            }
        }
    }

    /// The generic copying-array algorithms preserve the source length and
    /// numerically coerced arguments once, using the common rooted guest VM
    /// callback/Reflect.get continuations.
    fn vm_array_copy_guest_start(
        &mut self,module:&BytecodeModule,method:&str,receiver:Value,args:Vec<Value>
    )->Result<BuiltinOutcome,String>{
        if matches!(receiver,Value::Null|Value::Undefined){
            return Err("TypeError: nullish Array copying receiver".into());
        }
        let target=if self.reflect_object(&receiver){receiver}
            else{self.vm_wrap_primitive(receiver)?};
        let state=ArrayCopyGuestState{
            method:method.into(),target:target.clone(),args,
            length:0,start:0,delete:0,replace_index:None,
            result_len:0,index:0,output:Vec::new(),
        };
        self.reflect_suboperation(module,ReflectContinuation::ArrayCopyGuest{
            state,phase:ArrayCopyGuestPhase::Length
        },"Reflect.get",vec![target,Value::String("length".into())])
    }
    fn vm_array_copy_guest_numeric(
        &mut self,module:&BytecodeModule,state:ArrayCopyGuestState,
        phase:ArrayCopyGuestPhase,v:Value
    )->Result<BuiltinOutcome,String>{
        if self.reflect_object(&v){
            return self.reflect_callback(module,
                ReflectContinuation::ArrayCopyGuest{state,phase},
                Value::BuiltinMethod{
                    receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()
                },Value::Undefined,vec![v]);
        }
        self.vm_array_copy_guest_resume(module,state,phase,v)
    }
    fn vm_array_copy_guest_number(&self,v:&Value)->Result<f64,String>{
        if crate::vm::helpers::bigint_digits(&self.heap,v).is_some(){
            return Err("TypeError: Cannot convert BigInt to number".into());
        }
        crate::runtime::coercion::primitive_to_number(v)
            .ok_or("TypeError: invalid numeric Array copy argument")?
    }
    fn vm_array_copy_guest_relative(length:usize,raw:f64)->usize{
        if raw.is_nan(){return 0;}
        if raw<0.0{(length as f64+raw.trunc()).max(0.0) as usize}
        else{raw.trunc().min(length as f64) as usize}
    }
    fn vm_array_copy_guest_next(
        &mut self,module:&BytecodeModule,mut state:ArrayCopyGuestState
    )->Result<BuiltinOutcome,String>{
        loop{
            if state.index>=state.result_len{
                return Ok(BuiltinOutcome::Direct(
                    self.vm_array_from_values(std::mem::take(&mut state.output))?));
            }
            let i=state.index;
            let source=match state.method.as_str(){
                "Array.toReversed"=>state.length-1-i,
                "Array.with"=>{
                    if state.replace_index==Some(i){
                        state.output.push(state.args.get(1).cloned()
                            .unwrap_or(Value::Undefined));
                        state.index+=1;continue;
                    }
                    i
                }
                "Array.toSpliced"=>{
                    let insert=state.args.len().saturating_sub(2);
                    if i>=state.start&&i<state.start+insert{
                        state.output.push(state.args[2+i-state.start].clone());
                        state.index+=1;continue;
                    }
                    if i<state.start{i}else{i-insert+state.delete}
                }
                _=>return Err("InternalError: unknown Array copying method".into())
            };
            let target=state.target.clone();
            return self.reflect_suboperation(module,
                ReflectContinuation::ArrayCopyGuest{
                    state,phase:ArrayCopyGuestPhase::Element
                },"Reflect.get",vec![target,Value::String(source.to_string().into())]);
        }
    }
    fn vm_array_copy_guest_resume(
        &mut self,module:&BytecodeModule,mut state:ArrayCopyGuestState,
        phase:ArrayCopyGuestPhase,v:Value
    )->Result<BuiltinOutcome,String>{
        use ArrayCopyGuestPhase as P;
        match phase{
            P::Length=>self.vm_array_copy_guest_numeric(
                module,state,P::LengthCoerced,v),
            P::LengthCoerced=>{
                let n=self.vm_array_copy_guest_number(&v)?;
                state.length=if n.is_nan()||n<=0.0{0}
                    else{n.trunc().min(9_007_199_254_740_991.0) as usize};
                if state.method!="Array.at" && state.length>(1<<22){
                    return Err("RangeError: Array copying allocation safety limit".into());
                }
                if state.method=="Array.toReversed"{
                    state.result_len=state.length;
                    return self.vm_array_copy_guest_next(module,state);
                }
                let index=state.args.first().cloned().unwrap_or(Value::Undefined);
                self.vm_array_copy_guest_numeric(module,state,P::FirstCoerced,index)
            }
            P::FirstCoerced=>{
                let first=self.vm_array_copy_guest_number(&v)?;
                if state.method=="Array.at"{
                    let n=if first.is_nan(){0.0}else{first.trunc()};
                    let index=if n<0.0{state.length as f64+n}else{n};
                    if !index.is_finite()||index<0.0||index>=state.length as f64{
                        return Ok(BuiltinOutcome::Direct(Value::Undefined));
                    }
                    let target=state.target.clone();
                    return self.reflect_suboperation(module,
                        ReflectContinuation::ArrayCopyGuest{
                            state,phase:P::Element,
                        },"Reflect.get",vec![
                            target,Value::String((index as usize).to_string().into())]);
                }
                if state.method=="Array.with"{
                    let n=if first.is_nan(){0.0}else{first.trunc()};
                    let index=if n<0.0{state.length as f64+n}else{n};
                    if !index.is_finite()||index<0.0||index>=state.length as f64{
                        return Err("RangeError: Array.with index out of bounds".into());
                    }
                    state.replace_index=Some(index as usize);
                    state.result_len=state.length;
                    return self.vm_array_copy_guest_next(module,state);
                }
                state.start=Self::vm_array_copy_guest_relative(state.length,first);
                if state.args.len()<2{
                    // toSpliced() copies unchanged, but toSpliced(start)
                    // deletes every element after start. Do not confuse
                    // an omitted deleteCount with explicit undefined.
                    state.delete=if state.args.is_empty(){
                        0
                    }else{state.length-state.start};
                    state.result_len=state.length-state.delete;
                    return self.vm_array_copy_guest_next(module,state);
                }
                let count=state.args[1].clone();
                self.vm_array_copy_guest_numeric(module,state,P::SecondCoerced,count)
            }
            P::SecondCoerced=>{
                let n=self.vm_array_copy_guest_number(&v)?;
                let remain=state.length-state.start;
                state.delete=if n.is_nan()||n<=0.0{0}
                    else{n.trunc().min(remain as f64) as usize};
                let insert=state.args.len().saturating_sub(2);
                state.result_len=(state.length-state.delete)
                    .checked_add(insert).ok_or(
                        "RangeError: Array copying length overflow")?;
                if state.result_len>(1<<22){
                    return Err("RangeError: Array copying allocation safety limit".into());
                }
                self.vm_array_copy_guest_next(module,state)
            }
            P::Element=>{
                if state.method=="Array.at"{
                    return Ok(BuiltinOutcome::Direct(v));
                }
                state.output.push(v);
                state.index+=1;
                self.vm_array_copy_guest_next(module,state)
            }
        }
    }

    /// Entry for generic four mutators: [[Get]](length) and ToPrimitive
    /// are guest-observable; each parks on the VM stack and roots the
    /// original receiver+args. Dense-array fast paths never touch this.
    fn vm_array_mutation_length_start(
        &mut self,module:&BytecodeModule,method:&str,receiver:Value,
        args:Vec<Value>
    )->Result<BuiltinOutcome,String>{
        if matches!(receiver,Value::Null|Value::Undefined){
            return Err("TypeError: Cannot convert nullish Array receiver".into());
        }
        let target=if self.reflect_object(&receiver){receiver}
            else{self.vm_wrap_primitive(receiver)?};
        if self.vm_is_proxy(&target){
            return Err("VM continuation required for array mutation proxy".into());
        }
        self.reflect_suboperation(module,
            ReflectContinuation::ArrayMutationLength{
                method:method.into(),target:target.clone(),args,converted:false,
            },
            "Reflect.get",vec![target,Value::String("length".into())])
    }

    /// Spec Array.prototype.toLocaleString: snapshot LengthOfArrayLike
    /// once, then perform exactly one indexed [[Get]] per slot, invoke
    /// each non-nullish element's toLocaleString with zero arguments,
    /// and convert its return value to a string. Guest getters/calls
    /// go through canonical rooted VM continuations.
    fn vm_array_locale_start(&mut self,module:&BytecodeModule,receiver:Value,argv:Vec<Value>)
        ->Result<BuiltinOutcome,String>{
        if matches!(receiver,Value::Null|Value::Undefined){
            return Err("TypeError: Array.prototype.toLocaleString receiver nullish".into());
        }
        let target=if self.reflect_object(&receiver){receiver}
            else{self.vm_wrap_primitive(receiver)?};
        let state=ArrayLocaleState{
            target:target.clone(),element:Value::Undefined,
            // ECMA-402 Array.prototype.toLocaleString passes precisely
            // locales and options (undefined when omitted) to each element.
            // They must remain traced across guest getter/call suspension.
            locale_args:vec![argv.first().cloned().unwrap_or(Value::Undefined),
                argv.get(1).cloned().unwrap_or(Value::Undefined)],
            length:0,index:0,output:Vec::new(),
        };
        self.reflect_suboperation(module,
            ReflectContinuation::ArrayLocale{state,phase:ArrayLocalePhase::Length},
            "Reflect.get",vec![target,Value::String("length".into())])
    }

    // %TypedArray%.prototype.toLocaleString uses Array's observable element
    // Get / Invoke / ToString pipeline, but must validate TypedArray slots
    // and snapshot its internal length (rather than doing Get(O, "length")).
    // This shared continuation roots the receiver and each callback result,
    // and correctly observes user-defined Number/BigInt.toLocaleString and
    // resizable-buffer changes between indexed reads.
    fn vm_typed_locale_start(&mut self,module:&BytecodeModule,receiver:Value,argv:Vec<Value>)
        ->Result<BuiltinOutcome,String>{
        let Value::Object(o)=receiver else{
            return Err("TypeError: TypedArray.prototype.toLocaleString requires a TypedArray".into());
        };
        if crate::vm::helpers::shape_name_of(&self.heap,o)
            .and_then(|name|crate::runtime::buffer::ElemType::from_ctor(&name))
            .is_none(){
            return Err("TypeError: incompatible TypedArray toLocaleString receiver".into());
        }
        let (buffer,offset,fixed_len)=self.ta_view(o)
            .ok_or("TypeError: invalid TypedArray view")?;
        let ty=crate::vm::helpers::shape_name_of(&self.heap,o)
            .and_then(|name|crate::runtime::buffer::ElemType::from_ctor(&name))
            .ok_or("TypeError: invalid TypedArray kind")?;
        let length=self.buffers.view_length(buffer.0,offset,
            fixed_len.unwrap_or(0),ty.bpe(),fixed_len.is_none())
            .ok_or("TypeError: detached or out-of-bounds TypedArray")?;
        let state=ArrayLocaleState{
            target:Value::Object(o),element:Value::Undefined,
            locale_args:vec![argv.first().cloned().unwrap_or(Value::Undefined),
                argv.get(1).cloned().unwrap_or(Value::Undefined)],
            length,index:0,output:Vec::new(),
        };
        self.vm_array_locale_next(module,state)
    }

    fn vm_array_locale_next(&mut self,module:&BytecodeModule,mut state:ArrayLocaleState)
        ->Result<BuiltinOutcome,String>{
        if state.index>=state.length{
            return Ok(BuiltinOutcome::Direct(Value::from_utf16_units(state.output)));
        }
        if state.index>0{state.output.push(',' as u16);}
        let target=state.target.clone();
        let key=Value::String(state.index.to_string().into());
        self.reflect_suboperation(module,
            ReflectContinuation::ArrayLocale{state,phase:ArrayLocalePhase::Element},
            "Reflect.get",vec![target,key])
    }

    fn vm_array_locale_resume(&mut self,module:&BytecodeModule,
        mut state:ArrayLocaleState,phase:ArrayLocalePhase,value:Value)
        ->Result<BuiltinOutcome,String>{
        match phase{
            ArrayLocalePhase::Length=>{
                if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
                    return Err("TypeError: Cannot convert a BigInt to a number".into());
                }
                let n=crate::runtime::coercion::primitive_to_number(&value)
                    .ok_or("TypeError: Array.toLocaleString length requires observable ToNumber")??;
                state.length=if !n.is_finite(){
                    if n.is_sign_positive()&&!n.is_nan(){9007199254740991usize}else{0}
                }else if n<=0.0{0}
                else{n.floor().min(9007199254740991.0) as usize};
                // Refuse unbounded work without using the AST executor.
                if state.length>1_000_000{
                    return Err("RangeError: Array.toLocaleString length budget exceeded".into());
                }
                self.vm_array_locale_next(module,state)
            }
            ArrayLocalePhase::Element=>{
                state.element=value.clone();
                if matches!(value,Value::Null|Value::Undefined){
                    state.index+=1;
                    return self.vm_array_locale_next(module,state);
                }
                let target=if self.reflect_object(&value){value.clone()}
                    else{self.vm_wrap_primitive(value.clone())?};
                self.reflect_suboperation(module,
                    ReflectContinuation::ArrayLocale{state,phase:ArrayLocalePhase::Method},
                    "Reflect.get",
                    vec![target,Value::String("toLocaleString".into()),value])
            }
            ArrayLocalePhase::Method=>{
                if !self.reflect_callable(&value){
                    return Err("TypeError: array element toLocaleString is not callable".into());
                }
                let receiver=state.element.clone();
                let locale_args=state.locale_args.clone();
                self.reflect_callback(module,
                    ReflectContinuation::ArrayLocale{state,phase:ArrayLocalePhase::Called},
                    value,receiver,locale_args)
            }
            ArrayLocalePhase::Called=>
                self.reflect_callback(module,
                    ReflectContinuation::ArrayLocale{state,phase:ArrayLocalePhase::Coerced},
                    Value::BuiltinMethod{
                        receiver:Box::new(Value::Null),method:"TemplateToString".into()
                    },Value::Undefined,vec![value]),
            ArrayLocalePhase::Coerced=>{
                let units=value.string_units().ok_or(
                    "InternalError: element toLocaleString result did not convert to string")?;
                if state.output.len().saturating_add(units.len())>(1<<26){
                    return Err("RangeError: Array.toLocaleString result too long".into());
                }
                state.output.extend_from_slice(&units);
                state.index+=1;
                self.vm_array_locale_next(module,state)
            }
        }
    }

    /// Functional String.prototype.replace and replaceAll use UTF-16 code-unit
    /// positions, and invoke the guest callback once per match. No-match
    /// replacement returns the original source without invoking the callback.
    fn vm_string_literal_replace_start(
        &mut self,module:&BytecodeModule,source:Value,needle:Value,
        callback:Value,all:bool
    )->Result<BuiltinOutcome,String>{
        let text=source.string_units().ok_or(
            "InternalError: functional replace source is not String")?;
        let search=needle.string_units().ok_or(
            "InternalError: functional replace search is not String")?;
        let mut positions=Vec::new();
        if search.is_empty(){
            if all{
                if text.len()>1_000_000{
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "RangeError","too many empty String replaceAll matches")?));
                }
                positions.extend(0..=text.len());
            }else{positions.push(0);}
        }else{
            let mut cursor=0usize;
            while let Some(at)=crate::runtime::string::search(
                &text,&search,cursor,false){
                positions.push(at);
                if !all{break;}
                if positions.len()>1_000_000{
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "RangeError","excessive String replaceAll matches")?));
                }
                cursor=at+search.len();
            }
        }
        if positions.is_empty(){
            return Ok(BuiltinOutcome::Direct(source));
        }
        self.vm_string_literal_replace_step(module,StringLiteralReplacerState{
            source,needle,callback,positions,next:0,cursor:0,output:Vec::new()
        })
    }

    fn vm_string_literal_replace_step(
        &mut self,module:&BytecodeModule,state:StringLiteralReplacerState
    )->Result<BuiltinOutcome,String>{
        if state.next>=state.positions.len(){
            let text=state.source.string_units().ok_or(
                "InternalError: lost String literal source")?;
            let mut out=state.output;
            out.extend_from_slice(&text[state.cursor..]);
            if out.len()>(1<<26){
                return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                    "RangeError","replaced String exceeds maximum length")?));
            }
            return Ok(BuiltinOutcome::Direct(Value::from_utf16_units(out)));
        }
        let position=state.positions[state.next];
        let callback=state.callback.clone();
        let needle=state.needle.clone();
        let source=state.source.clone();
        // The callback's this is undefined. Sloppy guest functions may
        // substitute the global object as specified by OrdinaryCallBindThis.
        self.reflect_callback(module,ReflectContinuation::StringLiteralReplacer{
            state,phase:StringLiteralReplacerPhase::CallbackResult
        },callback,Value::Undefined,
        vec![needle,Value::Number(position as f64),source])
    }
    fn vm_string_literal_replace_accept(
        &mut self,module:&BytecodeModule,mut state:StringLiteralReplacerState,
        phase:StringLiteralReplacerPhase,v:Value
    )->Result<BuiltinOutcome,String>{
        match phase{
            StringLiteralReplacerPhase::CallbackResult=>
                self.reflect_callback(module,ReflectContinuation::StringLiteralReplacer{
                    state,phase:StringLiteralReplacerPhase::CoercedResult
                },Value::BuiltinMethod{
                    receiver:Box::new(Value::Null),method:"TemplateToString".into()
                },Value::Undefined,vec![v]),
            StringLiteralReplacerPhase::CoercedResult=>{
                let value=v.string_units().ok_or(
                    "InternalError: functional replacer ToString did not return String")?;
                let text=state.source.string_units().ok_or(
                    "InternalError: lost String replacement source")?;
                let needle=state.needle.string_units().ok_or(
                    "InternalError: lost String replacement needle")?;
                let position=state.positions[state.next];
                if position<state.cursor||position>text.len(){
                    return Err("InternalError: out-of-order literal replacement position".into());
                }
                let size=state.output.len()
                    .saturating_add(position-state.cursor).saturating_add(value.len());
                if size>(1<<26){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "RangeError","String replacement too long")?));
                }
                state.output.extend_from_slice(&text[state.cursor..position]);
                state.output.extend_from_slice(&value);
                state.cursor=position+needle.len();
                state.next+=1;
                self.vm_string_literal_replace_step(module,state)
            }
        }
    }

    /// ES GetMethod(search, @@replace) runs before ToString(receiver).
    /// For replaceAll, IsRegExp/flags global guard runs even when @@replace
    /// is overridden. Every guest call resumes at a rooted VM PC.
    fn vm_string_replace_start(
        &mut self,module:&BytecodeModule,receiver:Value,args:Vec<Value>,all:bool
    )->Result<BuiltinOutcome,String>{
        if matches!(receiver,Value::Null|Value::Undefined){
            return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                "TypeError","String replacement called on nullish receiver")?));
        }
        let search=args.first().cloned().unwrap_or(Value::Undefined);
        let replacement=args.get(1).cloned().unwrap_or(Value::Undefined);
        let state=StringReplaceState{receiver,search:search.clone(),replacement,all};
        if !self.reflect_object(&search){
            return self.vm_string_replace_fallback(module,state);
        }
        if all{
            self.reflect_suboperation(module,ReflectContinuation::StringReplace{
                state,phase:StringReplacePhase::IsRegExp},
                "Reflect.get",vec![search,Value::Symbol(
                    crate::runtime::symbol::well_known_symbol("match").unwrap())])
        }else{
            self.vm_string_replace_getmethod(module,state)
        }
    }
    fn vm_string_replace_getmethod(
        &mut self,module:&BytecodeModule,state:StringReplaceState
    )->Result<BuiltinOutcome,String>{
        let search=state.search.clone();
        self.reflect_suboperation(module,ReflectContinuation::StringReplace{
            state,phase:StringReplacePhase::GetMethod},
            "Reflect.get",vec![search,Value::Symbol(
                crate::runtime::symbol::well_known_symbol("replace").unwrap())])
    }
    fn vm_string_replace_fallback(
        &mut self,module:&BytecodeModule,state:StringReplaceState
    )->Result<BuiltinOutcome,String>{
        let receiver=state.receiver.clone();
        self.reflect_callback(module,ReflectContinuation::StringReplace{
            state,phase:StringReplacePhase::ReceiverText},
            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},
            Value::Undefined,vec![receiver])
    }
    fn vm_string_replace_accept(
        &mut self,module:&BytecodeModule,mut state:StringReplaceState,
        phase:StringReplacePhase,value:Value
    )->Result<BuiltinOutcome,String>{
        use StringReplacePhase as P;
        match phase{
            P::IsRegExp=>{
                let yes=if matches!(value,Value::Undefined){
                    matches!(&state.search,Value::Object(o) if self.regexp_slots.contains_key(&o.0))
                }else{crate::vm::helpers::to_boolean_heap(&self.heap,&value)};
                if !yes{return self.vm_string_replace_getmethod(module,state);}
                let search=state.search.clone();
                self.reflect_suboperation(module,ReflectContinuation::StringReplace{
                    state,phase:P::Flags},"Reflect.get",
                    vec![search,Value::String("flags".into())])
            },
            P::Flags=>{
                if matches!(value,Value::Undefined|Value::Null){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","replaceAll RegExp flags cannot be nullish")?));
                }
                self.reflect_callback(module,ReflectContinuation::StringReplace{
                    state,phase:P::FlagsText},
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},
                    Value::Undefined,vec![value])
            },
            P::FlagsText=>{
                let flags=value.string_units().ok_or(
                    "InternalError: RegExp replaceAll flag conversion")?;
                if !flags.contains(&('g' as u16)){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","String.prototype.replaceAll requires global RegExp")?));
                }
                self.vm_string_replace_getmethod(module,state)
            },
            P::GetMethod=>{
                if !matches!(value,Value::Undefined|Value::Null){
                    if !self.reflect_callable(&value){
                        return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                            "TypeError","Symbol.replace is not callable")?));
                    }
                    let recv=state.search.clone();
                    return self.reflect_callback(module,ReflectContinuation::StringSymbolDone,
                        value,recv,vec![state.receiver,state.replacement]);
                }
                self.vm_string_replace_fallback(module,state)
            },
            P::ReceiverText=>{
                state.receiver=value;
                // ES String.prototype.replace/replaceAll § fallback always
                // performs ? ToString(searchValue), including primitives.
                // The previous object-only branch left null, undefined,
                // number, boolean and Symbol unconverted. Functional
                // replacers then received a non-string 'needle', causing an
                // InternalError or silently violating callback arguments.
                // Use the same rooted, guest-call-aware TemplateToString
                // continuation for both primitive and object inputs.
                let search=state.search.clone();
                self.reflect_callback(module,ReflectContinuation::StringReplace{
                    state,phase:P::SearchText},
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},
                    Value::Undefined,vec![search])
            },
            P::SearchText=>{
                state.search=value;
                if self.reflect_callable(&state.replacement){
                    return self.vm_string_literal_replace_start(
                        module,state.receiver,state.search,state.replacement,state.all);
                }
                let replacement=state.replacement.clone();
                self.reflect_callback(module,ReflectContinuation::StringReplace{
                    state,phase:P::ReplacementText},
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},
                    Value::Undefined,vec![replacement])
            },
            P::ReplacementText=>{
                let method=if state.all{"String.replaceAll"}else{"String.replace"};
                Ok(BuiltinOutcome::Direct(self.vm_ported_string_method(method,
                    state.receiver,&[state.search,value])?))
            }
        }
    }

    /// String.prototype.split has a different ToString order than the other
    /// string methods: the separator's @@split getter/callback receives
    /// the uncoerced receiver, before ToString(this) or limit conversion.
    fn vm_string_split_start(
        &mut self,module:&BytecodeModule,receiver:Value,args:Vec<Value>
    )->Result<BuiltinOutcome,String>{
        if matches!(receiver,Value::Null|Value::Undefined){
            return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                "TypeError","String.prototype.split called on nullish receiver")?));
        }
        let separator=args.first().cloned().unwrap_or(Value::Undefined);
        // ES String.prototype.split step 2 only invokes GetMethod when
        // separator is an Object. Never look up Symbol.split on primitive
        // Boolean/Number/String prototypes: getters there are unobservable.
        if !self.reflect_object(&separator) ||
           crate::vm::helpers::bigint_digits(&self.heap,&separator).is_some(){
            return self.vm_string_split_after_receiver(module,receiver,separator,args);
        }
        let obj=separator.clone();
        let key=Value::Symbol(crate::runtime::symbol::well_known_symbol("split")
            .expect("well-known Symbol.split"));
        self.reflect_suboperation(module,ReflectContinuation::StringSplitLookup{
            receiver,separator,args},"Reflect.get",vec![obj,key])
    }
    fn vm_string_split_resolve(
        &mut self,module:&BytecodeModule,receiver:Value,separator:Value,
        args:Vec<Value>,fn_value:Value
    )->Result<BuiltinOutcome,String>{
        if !matches!(fn_value,Value::Undefined|Value::Null){
            if !self.reflect_callable(&fn_value){
                return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                    "TypeError","Symbol.split is not callable")?));
            }
            let limit=args.get(1).cloned().unwrap_or(Value::Undefined);
            return self.reflect_callback(module,ReflectContinuation::StringSymbolDone,
                fn_value,separator,vec![receiver,limit]);
        }
        self.vm_string_split_after_receiver(module,receiver,separator,args)
    }
    /// Step 3 ToString(this) precedes ToUint32(limit); the separator's
    /// ToString only runs after limit conversion, even if limit becomes 0.
    fn vm_string_split_after_receiver(
        &mut self,module:&BytecodeModule,receiver:Value,separator:Value,args:Vec<Value>
    )->Result<BuiltinOutcome,String>{
        if receiver.string_units().is_none(){
            return self.reflect_callback(module,ReflectContinuation::StringSplitReceiver{
                separator,args},Value::BuiltinMethod{receiver:Box::new(Value::Null),
                method:"TemplateToString".into()},Value::Undefined,vec![receiver]);
        }
        if let Some(lim)=args.get(1).filter(|v|!matches!(v,Value::Undefined)){
            if self.reflect_object(lim) &&
                crate::vm::helpers::bigint_digits(&self.heap,lim).is_none(){
                return self.reflect_callback(module,
                    ReflectContinuation::StringSplitLimit{
                        receiver,separator,args:args.clone()},
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),
                        method:"«InstantRoundNumber»".into()},
                    Value::Undefined,vec![lim.clone()]);
            }
            let converted=lim.clone();
            return self.vm_string_split_after_limit(module,receiver,separator,args,converted);
        }
        self.vm_string_split_after_limit(
            module,receiver,separator,args,Value::Undefined)
    }
    fn vm_string_split_after_limit(
        &mut self,module:&BytecodeModule,receiver:Value,separator:Value,
        mut args:Vec<Value>,value:Value
    )->Result<BuiltinOutcome,String>{
        // An absent/undefined *argument* defaults to 2^32-1, but
        // a guest valueOf returning undefined is ToNumber(undefined)=NaN,
        // hence ToUint32 => 0. Preserve that observable distinction.
        if args.get(1).is_some_and(|arg|!matches!(arg,Value::Undefined)){
            if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
                return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                    "TypeError","Cannot convert BigInt to number")?));
            }
            let n=if matches!(value,Value::Undefined){
                // A guest valueOf returning undefined is converted to NaN.
                f64::NAN
            }else{
                crate::runtime::coercion::primitive_to_number(&value)
                    .ok_or("InternalError: split limit primitive ToNumber unavailable")??
            };
            let limit=crate::runtime::number::to_int32(n) as u32;
            if args.len()<2{args.resize(2,Value::Undefined);}
            args[1]=Value::Number(limit as f64);
        }
        if self.reflect_object(&separator) &&
           crate::vm::helpers::bigint_digits(&self.heap,&separator).is_none(){
            return self.reflect_callback(module,ReflectContinuation::StringSplitSearch{
                receiver,args},Value::BuiltinMethod{receiver:Box::new(Value::Null),
                method:"TemplateToString".into()},Value::Undefined,vec![separator]);
        }
        Ok(BuiltinOutcome::Direct(
            self.vm_ported_string_method("String.split",receiver,&args)?))
    }

    fn vm_regexp_split_input_start(
        &mut self,module:&BytecodeModule,receiver:Value,input:Value,limit:Value
    )->Result<BuiltinOutcome,String>{
        if !self.reflect_object(&receiver){
            return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                "TypeError","RegExp.prototype[Symbol.split] called on non-object")?));
        }
        self.reflect_callback(module,ReflectContinuation::RegExpSplitInput{
            receiver,limit},Value::BuiltinMethod{receiver:Box::new(Value::Null),
                method:"TemplateToString".into()},Value::Undefined,vec![input])
    }




    fn vm_string_matchall_start(
        &mut self,module:&BytecodeModule,receiver:Value,search:Value
    )->Result<BuiltinOutcome,String>{
        if matches!(receiver,Value::Null|Value::Undefined){
            return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                "TypeError","String.matchAll requires coercible receiver")?));
        }
        let state=StringMatchAllState{
            receiver,search:search.clone(),regex:false,rx:Value::Undefined
        };
        if self.reflect_object(&search) &&
            crate::vm::helpers::bigint_digits(&self.heap,&search).is_none(){
            return self.reflect_suboperation(module,
                ReflectContinuation::StringMatchAll{
                    state,phase:StringMatchAllPhase::IsRegExp
                },"Reflect.get",vec![search,Value::Symbol(
                    crate::runtime::symbol::well_known_symbol("match").unwrap())]);
        }
        self.vm_string_matchall_get_method(module,state)
    }
    fn vm_string_matchall_get_method(
        &mut self,module:&BytecodeModule,state:StringMatchAllState
    )->Result<BuiltinOutcome,String>{
        let search=state.search.clone();
        if matches!(search,Value::Null|Value::Undefined){
            return self.vm_string_matchall_create(module,state);
        }
        if !self.reflect_object(&search) ||
            crate::vm::helpers::bigint_digits(&self.heap,&search).is_some(){
            // String.matchAll must NOT perform GetMethod on primitive
            // search values. In particular, a Symbol.matchAll getter
            // installed on String/Number/BigInt.prototype is not read.
            return self.vm_string_matchall_create(module,state);
        }
        let target=search.clone();
        self.reflect_suboperation(module,
            ReflectContinuation::StringMatchAll{
                state,phase:StringMatchAllPhase::GetMethod
            },"Reflect.get",vec![target,Value::Symbol(
                crate::runtime::symbol::well_known_symbol("matchAll").unwrap())])
    }
    fn vm_string_matchall_create(
        &mut self,module:&BytecodeModule,state:StringMatchAllState
    )->Result<BuiltinOutcome,String>{
        let receiver=state.receiver.clone();
        self.reflect_callback(module,ReflectContinuation::StringMatchAll{
            state,phase:StringMatchAllPhase::ReceiverText},
            Value::BuiltinMethod{receiver:Box::new(Value::Null),
                method:"TemplateToString".into()},Value::Undefined,vec![receiver])
    }
    fn vm_string_matchall_invoke(
        &mut self,module:&BytecodeModule,mut state:StringMatchAllState,
        source:Value,pattern:Value
    )->Result<BuiltinOutcome,String>{
        let pattern=if let Some(digits)=
            crate::vm::helpers::bigint_digits(&self.heap,&pattern){
            Value::String(digits.to_owned().into())
        }else{pattern};
        let rx=self.vm_construct_builtin("RegExp",&[
            pattern,Value::String("g".into())])?;
        state.receiver=source;
        state.rx=rx.clone();
        self.reflect_suboperation(module,
            ReflectContinuation::StringMatchAll{
                state,phase:StringMatchAllPhase::RegExpInvoke
            },"Reflect.get",vec![rx,Value::Symbol(
                crate::runtime::symbol::well_known_symbol("matchAll").unwrap())])
    }
    fn vm_string_matchall_accept(
        &mut self,module:&BytecodeModule,mut state:StringMatchAllState,
        phase:StringMatchAllPhase,v:Value
    )->Result<BuiltinOutcome,String>{
        use StringMatchAllPhase as P;
        match phase{
            P::IsRegExp=>{
                state.regex=if matches!(v,Value::Undefined){
                    matches!(&state.search,Value::Object(o) if self.regexp_slots.contains_key(&o.0))
                }else{crate::vm::helpers::to_boolean_heap(&self.heap,&v)};
                if state.regex{
                    let search=state.search.clone();
                    return self.reflect_suboperation(module,
                        ReflectContinuation::StringMatchAll{
                            state,phase:P::Flags
                        },"Reflect.get",vec![search,Value::String("flags".into())]);
                }
                self.vm_string_matchall_get_method(module,state)
            }
            P::Flags=>self.reflect_callback(module,
                ReflectContinuation::StringMatchAll{state,phase:P::FlagsText},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),
                    method:"TemplateToString".into()},Value::Undefined,vec![v]),
            P::FlagsText=>{
                let units=v.string_units().ok_or("InternalError: matchAll flags not String")?;
                if !units.contains(&(b'g' as u16)){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","String.matchAll requires global RegExp")?));
                }
                self.vm_string_matchall_get_method(module,state)
            },
            P::GetMethod=>{
                if !matches!(v,Value::Undefined|Value::Null){
                    if !self.reflect_callable(&v){
                        return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                            "TypeError","Symbol.matchAll method not callable")?));
                    }
                    let search=state.search.clone();
                    return self.reflect_callback(module,
                        ReflectContinuation::StringSymbolDone,v,search,
                        vec![state.receiver]);
                }
                self.vm_string_matchall_create(module,state)
            },
            P::ReceiverText=>{
                state.receiver=v;
                if self.reflect_object(&state.search) &&
                    crate::vm::helpers::bigint_digits(&self.heap,&state.search).is_none() &&
                    !matches!(&state.search,Value::Object(o)
                        if self.regexp_slots.contains_key(&o.0)){
                    // An object regexp pattern with no @@matchAll is coerced
                    // using the guest ToString algorithm before RegExpCreate.
                    let pattern=state.search.clone();
                    return self.reflect_callback(module,
                        ReflectContinuation::StringMatchAll{
                            state,phase:P::PatternText
                        },Value::BuiltinMethod{receiver:Box::new(Value::Null),
                            method:"TemplateToString".into()},Value::Undefined,vec![pattern]);
                }
                let pattern=state.search.clone();
                let source=state.receiver.clone();
                self.vm_string_matchall_invoke(module,state,source,pattern)
            },
            P::PatternText=>{
                let source=state.receiver.clone();
                self.vm_string_matchall_invoke(module,state,source,v)
            },
            P::RegExpInvoke=>{
                if !self.reflect_callable(&v){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","RegExp Symbol.matchAll missing")?));
                }
                let rx=state.rx.clone();let source=state.receiver.clone();
                self.reflect_callback(module,
                    ReflectContinuation::StringSymbolDone,v,rx,vec![source])
            }
        }
    }

    fn vm_regexp_matchall_start(
        &mut self,module:&BytecodeModule,rx:Value,input:Value
    )->Result<BuiltinOutcome,String>{
        if !self.reflect_object(&rx){
            return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                "TypeError","RegExp[Symbol.matchAll] requires object receiver")?));
        }
        self.reflect_callback(module,ReflectContinuation::RegExpMatchAllInput{
            receiver:rx},Value::BuiltinMethod{
                receiver:Box::new(Value::Null),method:"TemplateToString".into()
            },Value::Undefined,vec![input])
    }

    fn vm_regexp_matchall_after_input(
        &mut self,module:&BytecodeModule,rx:Value,input:Value
    )->Result<BuiltinOutcome,String>{
        let state=RegExpMatchAllState{
            rx:rx.clone(),input,ctor:Value::Undefined,matcher:Value::Undefined,
            pattern:Value::Undefined,flags:Vec::new(),last_index:0,global:false,unicode:false,
        };
        self.vm_regexp_matchall_get(module,state,
            RegExpMatchAllPhase::Constructor,rx,Value::String("constructor".into()))
    }
    fn vm_regexp_matchall_get(
        &mut self,module:&BytecodeModule,state:RegExpMatchAllState,
        phase:RegExpMatchAllPhase,target:Value,key:Value
    )->Result<BuiltinOutcome,String>{
        self.reflect_suboperation(module,ReflectContinuation::RegExpMatchAll{state,phase},
            "Reflect.get",vec![target,key])
    }
    fn vm_regexp_matchall_number(
        &mut self,module:&BytecodeModule,state:RegExpMatchAllState,
        phase:RegExpMatchAllPhase,v:Value
    )->Result<BuiltinOutcome,String>{
        if self.reflect_object(&v){
            return self.reflect_callback(module,
                ReflectContinuation::RegExpMatchAll{state,phase},
                Value::BuiltinMethod{
                    receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()
                },Value::Undefined,vec![v]);
        }
        self.vm_regexp_matchall_accept(module,state,phase,v)
    }

    fn vm_regexp_matchall_construct(
        &mut self,module:&BytecodeModule,state:RegExpMatchAllState
    )->Result<BuiltinOutcome,String>{
        let pattern=if matches!(state.pattern,Value::Undefined){
            state.rx.clone()
        }else{state.pattern.clone()};
        let args=self.vm_array_from_values(vec![
            pattern,Value::from_utf16_units(state.flags.clone())])?;
        let ctor=state.ctor.clone();
        self.reflect_suboperation(module,ReflectContinuation::RegExpMatchAll{
            state,phase:RegExpMatchAllPhase::Constructed},
            "Reflect.construct",vec![ctor,args])
    }
    fn vm_regexp_matchall_create_iterator(
        &mut self,state:RegExpMatchAllState
    )->Result<BuiltinOutcome,String>{
        let proto=self.builtin_proto_for("RegExpStringIterator");
        let keys=vec!["«reiter»matcher".into(),"«reiter»input".into(),
            "«reiter»global".into(),"«reiter»unicode".into(),"«reiter»done".into()];
        let shape=self.heap.create_shape("RegExpStringIterator".into(),keys,vec![],
            0,crate::ir::types::ElemKind::PackedObject);
        let o=self.heap.allocate(shape,5);
        let h=self.heap.get_mut(o);
        h.fields=vec![state.matcher,state.input,Value::Bool(state.global),
            Value::Bool(state.unicode),Value::Bool(false)];
        crate::vm::helpers::set_proto_link(h,Some(proto));
        Ok(BuiltinOutcome::Direct(Value::Object(o)))
    }
    fn vm_regexp_matchall_accept(
        &mut self,module:&BytecodeModule,mut state:RegExpMatchAllState,
        phase:RegExpMatchAllPhase,v:Value
    )->Result<BuiltinOutcome,String>{
        use RegExpMatchAllPhase as P;
        match phase{
            P::Constructor=>{
                if matches!(v,Value::Undefined){
                    state.ctor=Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"RegExp".into()};
                }else{
                    if !self.reflect_object(&v){
                        return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                            "TypeError","matchAll constructor must be object")?));
                    }
                    return self.vm_regexp_matchall_get(module,state,P::Species,v,
                        Value::Symbol(crate::runtime::symbol::well_known_symbol("species").unwrap()));
                }
                let rx=state.rx.clone();
                self.vm_regexp_matchall_get(module,state,P::Flags,rx,Value::String("flags".into()))
            },
            P::Species=>{
                let ctor=if matches!(v,Value::Undefined|Value::Null){
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"RegExp".into()}
                }else{v};
                if !crate::vm::ops_classes::is_constructor_value(&self.heap,&ctor){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","matchAll species must be constructor")?));
                }
                state.ctor=ctor;
                let rx=state.rx.clone();
                self.vm_regexp_matchall_get(module,state,P::Flags,rx,Value::String("flags".into()))
            },
            P::Flags=>self.reflect_callback(module,
                ReflectContinuation::RegExpMatchAll{state,phase:P::FlagsText},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),
                    method:"TemplateToString".into()},Value::Undefined,vec![v]),
            P::FlagsText=>{
                let flags=v.string_units().ok_or("InternalError: flags ToString missing")?;
                state.global=flags.contains(&(b'g' as u16));
                state.unicode=flags.contains(&(b'u' as u16)) ||
                    flags.contains(&(b'v' as u16));
                state.flags=flags;
                if matches!(&state.rx,Value::Object(o)
                    if !self.regexp_slots.contains_key(&o.0))
                    && matches!(&state.ctor,Value::BuiltinMethod{method,..}
                        if method=="RegExp"){
                    // Constructing %RegExp% with a generic object performs
                    // observable IsRegExp once, *after* reading flags.
                    let rx=state.rx.clone();
                    return self.vm_regexp_matchall_get(module,state,P::IsRegExp,
                        rx,Value::Symbol(crate::runtime::symbol::well_known_symbol("match").unwrap()));
                }
                self.vm_regexp_matchall_construct(module,state)
            },
            P::IsRegExp=>{
                // Even with a false @@match, the native RegExp constructor
                // must coerce the original object to a pattern string.
                // True for a non-slot object also needs RegExpCreate
                // property reads; the generic path uses ToString.
                let rx=state.rx.clone();
                self.reflect_callback(module,ReflectContinuation::RegExpMatchAll{
                    state,phase:P::PatternText},
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),
                        method:"TemplateToString".into()},Value::Undefined,vec![rx])
            },
            P::PatternText=>{
                state.pattern=v;
                self.vm_regexp_matchall_construct(module,state)
            },
            P::Constructed=>{
                if !self.reflect_object(&v){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","matchAll constructor returned non-object")?));
                }
                state.matcher=v;
                let rx=state.rx.clone();
                self.vm_regexp_matchall_get(module,state,P::LastIndex,
                    rx,Value::String("lastIndex".into()))
            },
            P::LastIndex=>self.vm_regexp_matchall_number(module,state,P::LastIndexNumber,v),
            P::LastIndexNumber=>{
                if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","matchAll lastIndex BigInt")?));
                }
                let n=crate::runtime::coercion::primitive_to_number(&v)
                    .ok_or("InternalError: matchAll lastIndex not numeric primitive")??;
                state.last_index=if n.is_nan()||n<=0.0{0}else{
                    n.floor().min(9_007_199_254_740_991.0) as u64
                };
                let matcher=state.matcher.clone();
                let idx=state.last_index as f64;
                self.reflect_suboperation(module,
                    ReflectContinuation::RegExpMatchAll{state,phase:P::WriteIndex},
                    "Reflect.set",vec![matcher,Value::String("lastIndex".into()),
                        Value::Number(idx)])
            },
            P::WriteIndex=>{
                if v!=Value::Bool(true){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","matchAll lastIndex write rejected")?));
                }
                self.vm_regexp_matchall_create_iterator(state)
            }
        }
    }

    fn vm_regexp_matchall_next_start(
        &mut self,module:&BytecodeModule,receiver:Value
    )->Result<BuiltinOutcome,String>{
        let Value::Object(o)=receiver.clone() else{
            return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                "TypeError","incompatible RegExp String Iterator receiver")?));
        };
        if crate::vm::helpers::shape_name_of(&self.heap,o).as_deref()!=Some("RegExpStringIterator"){
            return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                "TypeError","incompatible RegExp String Iterator receiver")?));
        }
        let fields=self.heap.get(o).fields.clone();
        if fields.len()<5{
            return Err("InternalError: corrupt RegExp String Iterator".into());
        }
        if fields[4]==Value::Bool(true){
            return Ok(BuiltinOutcome::Direct(self.make_iter_result(Value::Undefined,true)?));
        }
        let matcher=fields[0].clone();
        let state=RegExpMatchAllNextState{
            iterator:receiver,matcher:matcher.clone(),input:fields[1].clone(),
            result:Value::Undefined,unicode:fields[3]==Value::Bool(true),
        };
        self.reflect_suboperation(module,ReflectContinuation::RegExpMatchAllNext{
            state,phase:RegExpMatchAllNextPhase::ExecMethod
        },"Reflect.get",vec![matcher,Value::String("exec".into())])
    }
    fn vm_regexp_matchall_next_return(
        &mut self,state:RegExpMatchAllNextState
    )->Result<BuiltinOutcome,String>{
        Ok(BuiltinOutcome::Direct(self.make_iter_result(state.result,false)?))
    }
    fn vm_regexp_matchall_next_number(
        &mut self,module:&BytecodeModule,state:RegExpMatchAllNextState,
        phase:RegExpMatchAllNextPhase,v:Value
    )->Result<BuiltinOutcome,String>{
        if self.reflect_object(&v){
            return self.reflect_callback(module,
                ReflectContinuation::RegExpMatchAllNext{state,phase},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),
                    method:"«InstantRoundNumber»".into()},Value::Undefined,vec![v]);
        }
        self.vm_regexp_matchall_next_accept(module,state,phase,v)
    }
    fn vm_regexp_matchall_next_accept(
        &mut self,module:&BytecodeModule,mut state:RegExpMatchAllNextState,
        phase:RegExpMatchAllNextPhase,v:Value
    )->Result<BuiltinOutcome,String>{
        use RegExpMatchAllNextPhase as P;
        match phase{
            P::ExecMethod=>{
                let f=if self.reflect_callable(&v){v}else{
                    if !matches!(&state.matcher,Value::Object(o)
                        if self.regexp_slots.contains_key(&o.0)){
                        return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                            "TypeError","RegExp String Iterator exec not callable")?));
                    }
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),
                        method:"RegExp.exec".into()}
                };
                let matcher=state.matcher.clone();let input=state.input.clone();
                self.reflect_callback(module,ReflectContinuation::RegExpMatchAllNext{
                    state,phase:P::ExecResult},f,matcher,vec![input])
            },
            P::ExecResult=>{
                if matches!(v,Value::Null){
                    if let Value::Object(o)=state.iterator{
                        self.heap.get_mut(o).fields[4]=Value::Bool(true);
                    }
                    return Ok(BuiltinOutcome::Direct(
                        self.make_iter_result(Value::Undefined,true)?));
                }
                if !self.reflect_object(&v){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","RegExp String Iterator exec returned non-object")?));
                }
                state.result=v;
                let o=match state.iterator{
                    Value::Object(o)=>o,_=>return Err("InternalError: iterator lost".into())
                };
                if self.heap.get(o).fields.get(2)==Some(&Value::Bool(false)){
                    self.heap.get_mut(o).fields[4]=Value::Bool(true);
                    return self.vm_regexp_matchall_next_return(state);
                }
                let result=state.result.clone();
                self.reflect_suboperation(module,
                    ReflectContinuation::RegExpMatchAllNext{state,phase:P::MatchElement},
                    "Reflect.get",vec![result,Value::String("0".into())])
            },
            P::MatchElement=>self.reflect_callback(module,
                ReflectContinuation::RegExpMatchAllNext{state,phase:P::MatchString},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),
                    method:"TemplateToString".into()},Value::Undefined,vec![v]),
            P::MatchString=>{
                if !v.string_units().ok_or("InternalError: missing regexp match text")?.is_empty(){
                    return self.vm_regexp_matchall_next_return(state);
                }
                let matcher=state.matcher.clone();
                self.reflect_suboperation(module,
                    ReflectContinuation::RegExpMatchAllNext{state,phase:P::LastIndex},
                    "Reflect.get",vec![matcher,Value::String("lastIndex".into())])
            },
            P::LastIndex=>self.vm_regexp_matchall_next_number(module,state,P::LastIndexNumber,v),
            P::LastIndexNumber=>{
                if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","RegExp next lastIndex BigInt")?));
                }
                let n=crate::runtime::coercion::primitive_to_number(&v)
                    .ok_or("InternalError: iterator lastIndex not numeric")??;
                let i=if n.is_nan()||n<=0.0{0}else{
                    n.floor().min(9_007_199_254_740_991.0) as u64
                };
                let text=state.input.string_units().ok_or(
                    "InternalError: missing RegExp iterator input")?;
                let next=crate::runtime::regexp_protocol::advance_string_index(
                    &text,i,state.unicode)?;
                let matcher=state.matcher.clone();
                self.reflect_suboperation(module,ReflectContinuation::RegExpMatchAllNext{
                    state,phase:P::WriteIndex},"Reflect.set",
                    vec![matcher,Value::String("lastIndex".into()),
                         Value::Number(next as f64)])
            },
            P::WriteIndex=>{
                if v!=Value::Bool(true){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","RegExp iterator lastIndex write rejected")?));
                }
                self.vm_regexp_matchall_next_return(state)
            }
        }
    }

    /// ES RegExp.prototype[@@split] guest-visible algorithm. Reads of the
    /// species constructor, flags, lastIndex, exec result length and captures
    /// all run under canonical VM continuations; never the AST interpreter.
    fn vm_regexp_split_guest_start(
        &mut self,module:&BytecodeModule,rx:Value,input:Value,limit:Value
    )->Result<BuiltinOutcome,String>{
        let units=input.string_units().ok_or("RegExp @@split missing coerced String")?;
        let size=units.len();
        let state=RegExpSplitState{
            rx:rx.clone(),input,limit,ctor:Value::Undefined,
            splitter:Value::Undefined,result:Value::Undefined,
            flags:Vec::new(),unicode:false,limit_num:u32::MAX as usize,
            size,p:0,q:0,capture_count:0,capture_index:0,output:Vec::new()
        };
        self.vm_regexp_split_get(module,state,RegExpSplitPhase::Constructor,
            rx,Value::String("constructor".into()))
    }
    fn vm_regexp_split_get(
        &mut self,module:&BytecodeModule,state:RegExpSplitState,
        phase:RegExpSplitPhase,target:Value,key:Value
    )->Result<BuiltinOutcome,String>{
        self.reflect_suboperation(module,ReflectContinuation::RegExpSplit{
            state,phase},"Reflect.get",vec![target,key])
    }
    fn vm_regexp_split_set(
        &mut self,module:&BytecodeModule,state:RegExpSplitState
    )->Result<BuiltinOutcome,String>{
        let splitter=state.splitter.clone();
        let position=state.q;
        self.reflect_suboperation(module,ReflectContinuation::RegExpSplit{
            state,phase:RegExpSplitPhase::SetIndex},"Reflect.set",
            vec![splitter,Value::String("lastIndex".into()),
                 Value::Number(position as f64)])
    }
    fn vm_regexp_split_number(
        &mut self,module:&BytecodeModule,state:RegExpSplitState,
        phase:RegExpSplitPhase,v:Value
    )->Result<BuiltinOutcome,String>{
        if self.reflect_object(&v){
            return self.reflect_callback(module,
                ReflectContinuation::RegExpSplit{state,phase},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),
                    method:"«InstantRoundNumber»".into()},
                Value::Undefined,vec![v]);
        }
        self.vm_regexp_split_accept(module,state,phase,v)
    }
    fn vm_regexp_split_string(
        &mut self,module:&BytecodeModule,state:RegExpSplitState,
        phase:RegExpSplitPhase,v:Value
    )->Result<BuiltinOutcome,String>{
        self.reflect_callback(module,ReflectContinuation::RegExpSplit{state,phase},
            Value::BuiltinMethod{receiver:Box::new(Value::Null),
                method:"TemplateToString".into()},
            Value::Undefined,vec![v])
    }
    fn vm_regexp_split_finish(
        &mut self,values:Vec<Value>
    )->Result<BuiltinOutcome,String>{
        Ok(BuiltinOutcome::Direct(self.vm_array_from_values(values)?))
    }
    fn vm_regexp_split_next(
        &mut self,module:&BytecodeModule,mut state:RegExpSplitState
    )->Result<BuiltinOutcome,String>{
        if state.q>=state.size{
            let units=state.input.string_units().ok_or(
                "RegExp @@split missing subject")?;
            if state.output.len()>100_000{
                return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                    "RangeError","RegExp @@split result size limit")?));
            }
            state.output.push(Value::from_utf16_units(
                units[state.p..state.size].to_vec()));
            return self.vm_regexp_split_finish(state.output);
        }
        self.vm_regexp_split_set(module,state)
    }
    fn vm_regexp_split_advance(
        &mut self,module:&BytecodeModule,mut state:RegExpSplitState
    )->Result<BuiltinOutcome,String>{
        let units=state.input.string_units().ok_or(
            "RegExp @@split lost input")?;
        state.q=crate::runtime::regexp_protocol::advance_string_index(
            &units,state.q as u64,state.unicode)? as usize;
        self.vm_regexp_split_next(module,state)
    }
    fn vm_regexp_split_exec(
        &mut self,module:&BytecodeModule,state:RegExpSplitState
    )->Result<BuiltinOutcome,String>{
        let splitter=state.splitter.clone();
        self.vm_regexp_split_get(module,state,RegExpSplitPhase::ExecMethod,
            splitter,Value::String("exec".into()))
    }
    fn vm_regexp_split_accept(
        &mut self,module:&BytecodeModule,mut state:RegExpSplitState,
        phase:RegExpSplitPhase,v:Value
    )->Result<BuiltinOutcome,String>{
        use RegExpSplitPhase as P;
        match phase{
            P::Constructor=>{
                if matches!(v,Value::Undefined){
                    state.ctor=Value::BuiltinMethod{
                        receiver:Box::new(Value::Null),method:"RegExp".into()};
                    let rx=state.rx.clone();
                    return self.vm_regexp_split_get(module,state,P::Flags,
                        rx,Value::String("flags".into()));
                }
                if !self.reflect_object(&v){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","RegExp split constructor is not an object")?));
                }
                self.vm_regexp_split_get(module,state,P::Species,v,
                    Value::Symbol(crate::runtime::symbol::well_known_symbol(
                        "species").ok_or("missing Symbol.species")?))
            },
            P::Species=>{
                let candidate=if matches!(v,Value::Undefined|Value::Null){
                    Value::BuiltinMethod{
                        receiver:Box::new(Value::Null),method:"RegExp".into()}
                }else{v};
                if !crate::vm::ops_classes::is_constructor_value(
                    &self.heap,&candidate){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","RegExp split @@species is not constructor")?));
                }
                state.ctor=candidate;
                let rx=state.rx.clone();
                self.vm_regexp_split_get(module,state,P::Flags,rx,
                    Value::String("flags".into()))
            },
            P::Flags=>self.vm_regexp_split_string(module,state,P::FlagsText,v),
            P::FlagsText=>{
                let mut units=v.string_units().ok_or(
                    "InternalError: RegExp @@split flags ToString")?;
                state.unicode=units.contains(&(b'u' as u16))||
                    units.contains(&(b'v' as u16));
                if !units.contains(&(b'y' as u16)){units.push(b'y' as u16);}
                state.flags=units.clone();
                let args=self.vm_array_from_values(
                    vec![state.rx.clone(),Value::from_utf16_units(units)])?;
                let ctor=state.ctor.clone();
                self.reflect_suboperation(module,ReflectContinuation::RegExpSplit{
                    state,phase:P::Constructed},"Reflect.construct",vec![ctor,args])
            },
            P::Constructed=>{
                if !self.reflect_object(&v){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","RegExp species constructed non-object")?));
                }
                state.splitter=v;
                if matches!(state.limit,Value::Undefined){
                    state.limit_num=u32::MAX as usize;
                    if state.size==0{return self.vm_regexp_split_exec(module,state);}
                    return self.vm_regexp_split_next(module,state);
                }
                let lim=state.limit.clone();
                self.vm_regexp_split_number(module,state,P::LimitNumber,lim)
            },
            P::Limit|P::LimitNumber=>{
                if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","Cannot convert BigInt to number")?));
                }
                let n=crate::runtime::coercion::primitive_to_number(&v)
                    .ok_or("InternalError: RegExp split limit not numeric primitive")??;
                state.limit_num=crate::runtime::number::to_int32(n) as u32 as usize;
                if state.limit_num==0{return self.vm_regexp_split_finish(Vec::new());}
                if state.size==0{return self.vm_regexp_split_exec(module,state);}
                self.vm_regexp_split_next(module,state)
            },
            P::SetIndex=>{
                if v!=Value::Bool(true){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","cannot set RegExp splitter lastIndex")?));
                }
                self.vm_regexp_split_exec(module,state)
            },
            P::ExecMethod=>{
                let method=if self.reflect_callable(&v){v}
                else if matches!(&state.splitter,Value::Object(o) if
                    self.regexp_slots.contains_key(&o.0)){
                    Value::BuiltinMethod{
                        receiver:Box::new(Value::Null),method:"RegExp.exec".into()}
                }else{
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","RegExp splitter exec is not callable")?));
                };
                let recv=state.splitter.clone();
                let input=state.input.clone();
                self.reflect_callback(module,ReflectContinuation::RegExpSplit{
                    state,phase:P::ExecResult},method,recv,vec![input])
            },
            P::ExecResult=>{
                if matches!(v,Value::Null){
                    if state.size==0{
                        let input=state.input;
                        return self.vm_regexp_split_finish(vec![input]);
                    }
                    return self.vm_regexp_split_advance(module,state);
                }
                if !self.reflect_object(&v){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","RegExpExec returned non-object")?));
                }
                if state.size==0{return self.vm_regexp_split_finish(Vec::new());}
                state.result=v;
                let splitter=state.splitter.clone();
                self.vm_regexp_split_get(module,state,P::LastIndex,splitter,
                    Value::String("lastIndex".into()))
            },
            P::LastIndex=>self.vm_regexp_split_number(module,state,P::LastIndexNumber,v),
            P::LastIndexNumber=>{
                if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","Cannot convert BigInt to number")?));
                }
                let n=crate::runtime::coercion::primitive_to_number(&v)
                    .ok_or("InternalError: RegExp lastIndex not primitive")??;
                let e=if n.is_nan()||n<=0.0{0}
                    else{n.trunc().min(state.size as f64) as usize};
                if e==state.p{return self.vm_regexp_split_advance(module,state);}
                let units=state.input.string_units().ok_or(
                    "InternalError: RegExp split lost input")?;
                if state.output.len()>=100_000{
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "RangeError","RegExp split result safety cap")?));
                }
                state.output.push(Value::from_utf16_units(units[state.p..state.q].to_vec()));
                if state.output.len()>=state.limit_num{
                    return self.vm_regexp_split_finish(state.output);
                }
                state.p=e;
                let result=state.result.clone();
                self.vm_regexp_split_get(module,state,P::CaptureLength,
                    result,Value::String("length".into()))
            },
            P::CaptureLength=>self.vm_regexp_split_number(
                module,state,P::CaptureLengthNumber,v),
            P::CaptureLengthNumber=>{
                if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","Cannot convert BigInt to number")?));
                }
                let n=crate::runtime::coercion::primitive_to_number(&v)
                    .ok_or("InternalError: capture length primitive")??;
                state.capture_count=if n.is_nan()||n<=1.0{0}else{
                    n.trunc().min(100_001.0) as usize-1
                };
                state.capture_index=0;
                if state.capture_count==0{
                    state.q=state.p;
                    return self.vm_regexp_split_next(module,state);
                }
                let result=state.result.clone();
                self.vm_regexp_split_get(module,state,P::CaptureValue,
                    result,Value::String("1".into()))
            },
            P::CaptureValue=>{
                if state.output.len()>=100_000{
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "RangeError","RegExp split capture cap")?));
                }
                state.output.push(v);
                if state.output.len()>=state.limit_num{
                    return self.vm_regexp_split_finish(state.output);
                }
                state.capture_index+=1;
                if state.capture_index>=state.capture_count{
                    state.q=state.p;
                    return self.vm_regexp_split_next(module,state);
                }
                let key=(state.capture_index+1).to_string();
                let result=state.result.clone();
                self.vm_regexp_split_get(module,state,P::CaptureValue,
                    result,Value::String(key.into()))
            }
        }
    }

    /// Native sticky-splitter algorithm from the reference interpreter.
    /// This fast path is deliberately limited to ordinary RegExp slots and
    /// the intrinsic species constructor; guest species and exec callbacks
    /// must use a dedicated continuation, not this native loop. Every match
    /// uses UTF-16 code units and includes all captured subexpressions.
    fn vm_regexp_split_native(
        &mut self,receiver:Value,input:Value,limit:Value
    )->Result<Value,String>{
        use crate::vm::ops_classes::{PropOutcome,SetOutcome};
        let Value::Object(o)=receiver.clone() else{
            return Err("TypeError: RegExp split receiver is not object".into());
        };
        if !self.regexp_slots.contains_key(&o.0){
            return Err("VM continuation required for custom RegExp splitter receiver".into());
        }
        let get_plain=|vm:&mut Self,obj:Value,key:Value|->Result<Value,String>{
            match vm.vm_get_prop_or_accessor(obj,key)?{
                PropOutcome::Value(v)=>Ok(v),
                PropOutcome::Getter(..)=>Err("VM continuation required for RegExp split getter".into())
            }
        };
        // SpeciesConstructor lookup happens before flags and limit.
        let ctor=get_plain(self,receiver.clone(),Value::String("constructor".into()))?;
        if !matches!(ctor,Value::Undefined){
            if !self.reflect_object(&ctor){
                return Err("TypeError: RegExp constructor property is not an object".into());
            }
            let species=Value::Symbol(crate::runtime::symbol::well_known_symbol("species")
                .expect("known @@species"));
            let species=get_plain(self,ctor.clone(),species)?;
            if !matches!(species,Value::Undefined|Value::Null)
                && !matches!(species,Value::BuiltinMethod{method,..} if method=="RegExp"){
                return Err("VM continuation required for custom RegExp species constructor".into());
            }
        }
        let flags=match self.vm_get_prop_or_accessor(
            receiver.clone(),Value::String("flags".into())
        )?{
            PropOutcome::Value(v)=>v,
            PropOutcome::Getter(Value::BuiltinMethod{method,..},_)
                if method=="RE.get flags"=>self.vm_regexp_getter(receiver.clone(),"flags")?,
            PropOutcome::Getter(..)=>
                return Err("VM continuation required for RegExp flags getter".into())
        };
        let flags=flags.string_units().ok_or(
            "VM continuation required for RegExp flags ToString")?;
        let unicode=flags.contains(&('u' as u16))||flags.contains(&('v' as u16));
        let mut sticky=flags;
        if !sticky.contains(&('y' as u16)){sticky.push('y' as u16);}
        let sticky=Value::from_utf16_units(sticky);
        let splitter=self.vm_construct_builtin("RegExp",&[receiver.clone(),sticky])?;
        if self.reflect_object(&limit){
            return Err("VM continuation required for RegExp split limit ToNumber".into());
        }
        if crate::vm::helpers::bigint_digits(&self.heap,&limit).is_some(){
            return Err("TypeError: Cannot convert BigInt to number".into());
        }
        let lim=if matches!(limit,Value::Undefined){u32::MAX as usize}
            else{
                let n=crate::runtime::coercion::primitive_to_number(&limit)
                    .ok_or("VM continuation required for RegExp split limit ToNumber")??;
                crate::runtime::number::to_int32(n) as u32 as usize
            };
        let units=input.string_units().ok_or(
            "InternalError: RegExp split converted input missing")?;
        let size=units.len();
        let mut out:Vec<Value>=Vec::new();
        if lim==0{return self.vm_array_from_values(out);}
        if size==0{
            if !matches!(self.vm_regexp_exec(splitter,input.clone())?,Value::Null){
                return self.vm_array_from_values(out);
            }
            return self.vm_array_from_values(vec![input]);
        }
        let advance=|i:usize|->usize{
            if unicode && i+1<size
                && (0xd800..=0xdbff).contains(&units[i])
                && (0xdc00..=0xdfff).contains(&units[i+1]){i+2}else{i+1}
        };
        let mut p=0usize;
        let mut q=0usize;
        while q<size{
            match self.vm_set_prop_or_accessor(splitter.clone(),
                Value::String("lastIndex".into()),Value::Number(q as f64))?{
                SetOutcome::Done(true)=>{},
                SetOutcome::Done(false)=>return Err(
                    "TypeError: cannot set RegExp split lastIndex".into()),
                SetOutcome::Setter(..)=>return Err(
                    "VM continuation required for RegExp split lastIndex setter".into())
            }
            let z=self.vm_regexp_exec(splitter.clone(),input.clone())?;
            if matches!(z,Value::Null){q=advance(q);continue;}
            let last=get_plain(self,splitter.clone(),Value::String("lastIndex".into()))?;
            let n=crate::runtime::coercion::primitive_to_number(&last)
                .ok_or("VM continuation required for RegExp splitter lastIndex ToNumber")??;
            let e=if n.is_nan()||n<=0.0{0}else{
                n.trunc().min(size as f64) as usize
            };
            if e==p{q=advance(q);continue;}
            if out.len()>=100_000{return Err("RangeError: RegExp split output limit".into());}
            out.push(Value::from_utf16_units(units[p..q].to_vec()));
            if out.len()>=lim{return self.vm_array_from_values(out);}
            p=e;
            let result_length=get_plain(self,z.clone(),Value::String("length".into()))?;
            let count=crate::runtime::coercion::primitive_to_number(&result_length)
                .ok_or("VM continuation required for RegExp captures length ToNumber")??;
            let count=if count.is_nan()||count<=1.0{0}else{
                count.trunc().min(100_001.0) as usize-1
            };
            for i in 1..=count{
                if out.len()>=100_000{return Err("RangeError: RegExp split output limit".into());}
                out.push(get_plain(self,z.clone(),Value::String(i.to_string().into()))?);
                if out.len()>=lim{return self.vm_array_from_values(out);}
            }
            q=p;
        }
        if out.len()>=100_000{return Err("RangeError: RegExp split output limit".into());}
        out.push(Value::from_utf16_units(units[p..size].to_vec()));
        self.vm_array_from_values(out)
    }

    /// String.prototype.match/search are generic; GetMethod(@@match/search)
    /// precedes any String(this) coercion. This matters for getters and
    /// custom methods that return arbitrary JavaScript values.
    fn vm_string_symbol_start(
        &mut self,module:&BytecodeModule,method:&str,receiver:Value,argv:Vec<Value>
    )->Result<BuiltinOutcome,String>{
        if matches!(receiver,Value::Null|Value::Undefined){
            return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                "TypeError","String.prototype match/search called on nullish receiver")?));
        }
        let search=argv.first().cloned().unwrap_or(Value::Undefined);
        // § String.prototype.match/search: GetMethod on @@match/@@search
        // is observable ONLY when the pattern is an Object. Primitive
        // patterns bypass their prototype getter entirely.
        if !self.reflect_object(&search)
            || crate::vm::helpers::bigint_digits(&self.heap,&search).is_some(){
            return self.vm_string_symbol_resolve(
                module,method,receiver,search,Value::Undefined);
        }
        let wrapped=search.clone();
        let symbol_name=if method=="String.match"{"match"}else{"search"};
        let key=Value::Symbol(crate::runtime::symbol::well_known_symbol(symbol_name)
            .expect("well known String symbol"));
        self.reflect_suboperation(module,ReflectContinuation::StringSymbolLookup{
            method:method.into(),receiver,search
        },"Reflect.get",vec![wrapped,key])
    }

    fn vm_string_symbol_resolve(
        &mut self,module:&BytecodeModule,method:&str,receiver:Value,
        search:Value,fn_value:Value
    )->Result<BuiltinOutcome,String>{
        if !matches!(fn_value,Value::Undefined|Value::Null){
            if !self.reflect_callable(&fn_value){
                return Err("TypeError: @@match/@@search is not callable".into());
            }
            return self.reflect_callback(module,ReflectContinuation::StringSymbolDone,
                fn_value,search,vec![receiver]);
        }
        // RegExpCreate(pattern, undefined), then Invoke(rx, @@match/search).
        // Heap-backed BigInts are ECMAScript primitives; skip custom
        // prototype @@match/@@search getters and convert decimal digits.
        if let Some(digits)=crate::vm::helpers::bigint_digits(&self.heap,&search){
            let pattern=Value::String(digits.to_owned().into());
            let rx=self.vm_construct_builtin("RegExp",&[pattern])?;
            return self.vm_string_symbol_invoke_start(module,method,receiver,rx);
        }
        // Guest overrides of the new rx's intrinsic method are observable.
        if self.reflect_object(&search){
            let Value::Object(o)=&search else{
                return self.vm_string_symbol_to_pattern(module,method,receiver,search);
            };
            if self.regexp_slots.contains_key(&o.0){
                let rx=self.vm_construct_builtin("RegExp",&[search])?;
                return self.vm_string_symbol_invoke_start(module,method,receiver,rx);
            }
            return self.vm_string_symbol_to_pattern(module,method,receiver,search);
        }
        if matches!(search,Value::Symbol(_)){
            return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                "TypeError","Cannot convert Symbol to String")?));
        }
        let rx=self.vm_construct_builtin("RegExp",&[search])?;
        self.vm_string_symbol_invoke_start(module,method,receiver,rx)
    }
    fn vm_string_symbol_to_pattern(
        &mut self,module:&BytecodeModule,method:&str,receiver:Value,pattern:Value
    )->Result<BuiltinOutcome,String>{
        self.reflect_callback(module,ReflectContinuation::StringSymbolPattern{
            method:method.into(),receiver},Value::BuiltinMethod{
                receiver:Box::new(Value::Null),method:"TemplateToString".into()},
            Value::Undefined,vec![pattern])
    }
    fn vm_string_symbol_pattern(
        &mut self,module:&BytecodeModule,method:&str,receiver:Value,pattern:Value
    )->Result<BuiltinOutcome,String>{
        let rx=self.vm_construct_builtin("RegExp",&[pattern])?;
        self.vm_string_symbol_invoke_start(module,method,receiver,rx)
    }
    fn vm_string_symbol_invoke_start(
        &mut self,module:&BytecodeModule,method:&str,receiver:Value,rx:Value
    )->Result<BuiltinOutcome,String>{
        let symbol=if method=="String.match"{"match"}else{"search"};
        let key=Value::Symbol(crate::runtime::symbol::well_known_symbol(symbol)
            .ok_or("missing @@match/search")?);
        self.reflect_suboperation(module,ReflectContinuation::StringSymbolInvokeLookup{
            method:method.into(),receiver,rx:rx.clone()},
            "Reflect.get",vec![rx,key])
    }
    fn vm_string_symbol_invoke(
        &mut self,module:&BytecodeModule,method:&str,receiver:Value,rx:Value,
        fn_value:Value
    )->Result<BuiltinOutcome,String>{
        if !self.reflect_callable(&fn_value){
            return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                "TypeError",if method=="String.match"{
                    "RegExp[Symbol.match] is not callable"
                }else{"RegExp[Symbol.search] is not callable"})?));
        }
        self.reflect_callback(module,ReflectContinuation::StringSymbolDone,
            fn_value,rx,vec![receiver])
    }

    /// The native RegExp symbol methods share the same rooted guest
    /// ToString conversion as RegExp.prototype.exec/test. No AST fallback.
    fn vm_regexp_symbol_input_start(
        &mut self,module:&BytecodeModule,receiver:Value,input:Value,search:bool
    )->Result<BuiltinOutcome,String>{
        if !self.reflect_object(&receiver){
            return Err("TypeError: RegExp symbol method requires object receiver".into());
        }
        self.reflect_callback(module,ReflectContinuation::RegExpSymbolInput{receiver,search},
            Value::BuiltinMethod{receiver:Box::new(Value::Null),
                method:"TemplateToString".into()},
            Value::Undefined,vec![input])
    }


    /// Full observable RegExp @@match/@@search protocol implemented on top
    /// of the VM's rooted Reflect Get/Set and guest-call machinery. Unlike
    /// the old short native loop this observes accessor exec, custom exec
    /// return objects, indexed getters, setter failures, and lastIndex
    /// restoration. No reference-interpreter execution is involved.
    fn vm_regexp_symbol_async_start(
        &mut self,module:&BytecodeModule,receiver:Value,input:Value,search:bool
    )->Result<BuiltinOutcome,String>{
        use RegExpSymbolPhase as P;
        let state=RegExpSymbolState{receiver:receiver.clone(),input,search,
            global:false,unicode:false,previous:Value::Undefined,
            result:Value::Undefined,matches:Vec::new()};
        if search{
            self.reflect_suboperation(module,ReflectContinuation::RegExpSymbol{
                state,phase:P::SearchPrev},
                "Reflect.get",vec![receiver,Value::String("lastIndex".into())])
        }else{
            self.reflect_suboperation(module,ReflectContinuation::RegExpSymbol{
                state,phase:P::Flags},
                "Reflect.get",vec![receiver,Value::String("flags".into())])
        }
    }
    fn vm_regexp_symbol_exec_step(
        &mut self,module:&BytecodeModule,state:RegExpSymbolState
    )->Result<BuiltinOutcome,String>{
        let receiver=state.receiver.clone();
        self.reflect_suboperation(module,ReflectContinuation::RegExpSymbol{
            state,phase:RegExpSymbolPhase::ExecMethod},
            "Reflect.get",vec![receiver,Value::String("exec".into())])
    }
    fn vm_regexp_symbol_require_set(
        &mut self,v:Value
    )->Result<Option<BuiltinOutcome>,String>{
        if v==Value::Bool(true){return Ok(None);}
        Ok(Some(BuiltinOutcome::Raise(
            self.vm_make_error("TypeError","cannot write RegExp lastIndex")?)))
    }
    fn vm_regexp_symbol_search_result(
        &mut self,module:&BytecodeModule,state:RegExpSymbolState
    )->Result<BuiltinOutcome,String>{
        if matches!(state.result,Value::Null){
            return Ok(BuiltinOutcome::Direct(Value::Int(-1)));
        }
        let result=state.result.clone();
        self.reflect_suboperation(module,ReflectContinuation::RegExpSymbol{
            state,phase:RegExpSymbolPhase::SearchIndex},
            "Reflect.get",vec![result,Value::String("index".into())])
    }
    fn vm_regexp_symbol_accept(
        &mut self,module:&BytecodeModule,mut state:RegExpSymbolState,
        phase:RegExpSymbolPhase,v:Value
    )->Result<BuiltinOutcome,String>{
        use RegExpSymbolPhase as P;
        match phase{
            P::Flags=>{
                self.reflect_callback(module,ReflectContinuation::RegExpSymbol{
                    state,phase:P::FlagsString},
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),
                        method:"TemplateToString".into()},Value::Undefined,vec![v])
            }
            P::FlagsString=>{
                let flags=v.string_units().ok_or(
                    "InternalError: RegExp @@match flags conversion did not return String")?;
                state.global=flags.contains(&('g' as u16));
                state.unicode=flags.contains(&('u' as u16))||flags.contains(&('v' as u16));
                if !state.global{return self.vm_regexp_symbol_exec_step(module,state);}
                let rx=state.receiver.clone();
                self.reflect_suboperation(module,ReflectContinuation::RegExpSymbol{
                    state,phase:P::Reset},
                    "Reflect.set",vec![rx,Value::String("lastIndex".into()),Value::Number(0.0)])
            }
            P::Reset|P::SearchReset=>{
                if let Some(failure)=self.vm_regexp_symbol_require_set(v)?{
                    return Ok(failure);
                }
                self.vm_regexp_symbol_exec_step(module,state)
            }
            P::ExecMethod=>{
                let input=state.input.clone();
                let rx=state.receiver.clone();
                let chosen=if self.reflect_callable(&v){
                    v
                }else if matches!(&rx,Value::Object(o) if self.regexp_slots.contains_key(&o.0)){
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"RegExp.exec".into()}
                }else{
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","RegExp has no callable exec or internal matcher")?));
                };
                self.reflect_callback(module,ReflectContinuation::RegExpSymbol{
                    state,phase:P::ExecResult},chosen,rx,vec![input])
            }
            P::ExecResult=>{
                if !matches!(v,Value::Null) && !self.reflect_object(&v){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","RegExp exec returned non-object result")?));
                }
                if state.search{
                    state.result=v;
                    let rx=state.receiver.clone();
                    return self.reflect_suboperation(module,ReflectContinuation::RegExpSymbol{
                        state,phase:P::SearchAfter},
                        "Reflect.get",vec![rx,Value::String("lastIndex".into())]);
                }
                if !state.global{return Ok(BuiltinOutcome::Direct(v));}
                if matches!(v,Value::Null){
                    if state.matches.is_empty(){return Ok(BuiltinOutcome::Direct(Value::Null));}
                    let values=state.matches.into_iter().map(Value::from_utf16_units).collect();
                    return Ok(BuiltinOutcome::Direct(self.vm_array_from_values(values)?));
                }
                state.result=v;
                let result=state.result.clone();
                self.reflect_suboperation(module,ReflectContinuation::RegExpSymbol{
                    state,phase:P::MatchElement},
                    "Reflect.get",vec![result,Value::String("0".into())])
            }
            P::MatchElement=>{
                self.reflect_callback(module,ReflectContinuation::RegExpSymbol{
                    state,phase:P::MatchString},
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),
                        method:"TemplateToString".into()},Value::Undefined,vec![v])
            }
            P::MatchString=>{
                let matched=v.string_units().ok_or(
                    "InternalError: RegExp global match conversion did not return String")?;
                if matched.is_empty(){
                    let rx=state.receiver.clone();
                    return self.reflect_suboperation(module,ReflectContinuation::RegExpSymbol{
                        state,phase:P::MatchIndex},
                        "Reflect.get",vec![rx,Value::String("lastIndex".into())]);
                }
                state.matches.push(matched);
                if state.matches.len()>100_000{
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "RangeError","excessive RegExp global matches")?));
                }
                self.vm_regexp_symbol_exec_step(module,state)
            }
            P::MatchIndex=>{
                if self.reflect_object(&v){
                    return self.reflect_callback(module,ReflectContinuation::RegExpSymbol{
                        state,phase:P::MatchIndexCoerced},
                        Value::BuiltinMethod{receiver:Box::new(Value::Null),
                            method:"«InstantRoundNumber»".into()},Value::Undefined,vec![v]);
                }
                self.vm_regexp_symbol_accept(module,state,P::MatchIndexCoerced,v)
            }
            P::MatchIndexCoerced=>{
                if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","Cannot convert BigInt to number")?));
                }
                let n=crate::runtime::coercion::primitive_to_number(&v)
                    .ok_or("TypeError: lastIndex must be primitive")??;
                let idx=if n.is_nan()||n<=0.0{0}else{
                    n.trunc().min(9_007_199_254_740_991.0) as u64
                };
                let input=state.input.string_units().ok_or(
                    "InternalError: lost RegExp global match input")?;
                let next=crate::runtime::regexp_protocol::advance_string_index(
                    &input,idx,state.unicode)?;
                let rx=state.receiver.clone();
                self.reflect_suboperation(module,ReflectContinuation::RegExpSymbol{
                    state,phase:P::MatchAdvance},
                    "Reflect.set",vec![rx,Value::String("lastIndex".into()),Value::Number(next as f64)])
            }
            P::MatchAdvance=>{
                if let Some(failure)=self.vm_regexp_symbol_require_set(v)?{
                    return Ok(failure);
                }
                state.matches.push(Vec::new());
                if state.matches.len()>100_000{
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "RangeError","excessive RegExp global matches")?));
                }
                self.vm_regexp_symbol_exec_step(module,state)
            }
            P::SearchPrev=>{
                state.previous=v;
                let zero=Value::Number(0.0);
                if crate::vm::helpers::same_value_heap(
                    &self.heap,&state.previous,&zero){
                    return self.vm_regexp_symbol_exec_step(module,state);
                }
                let rx=state.receiver.clone();
                self.reflect_suboperation(module,ReflectContinuation::RegExpSymbol{
                    state,phase:P::SearchReset},
                    "Reflect.set",vec![rx,Value::String("lastIndex".into()),zero])
            }
            P::SearchAfter=>{
                if crate::vm::helpers::same_value_heap(&self.heap,&state.previous,&v){
                    return self.vm_regexp_symbol_search_result(module,state);
                }
                let rx=state.receiver.clone();
                let previous=state.previous.clone();
                self.reflect_suboperation(module,ReflectContinuation::RegExpSymbol{
                    state,phase:P::SearchRestore},
                    "Reflect.set",vec![rx,Value::String("lastIndex".into()),previous])
            }
            P::SearchRestore=>{
                if let Some(failure)=self.vm_regexp_symbol_require_set(v)?{
                    return Ok(failure);
                }
                self.vm_regexp_symbol_search_result(module,state)
            }
            P::SearchIndex=>Ok(BuiltinOutcome::Direct(v))
        }
    }

    fn regexp_input_start(&mut self,module:&BytecodeModule,receiver:Value,input:Value,test:bool)->Result<BuiltinOutcome,String>{
        if self.reflect_object(&input){
            return self.reflect_key_lookup(module,"RegExpToString".into(),vec![receiver,input,Value::Bool(test)],0);
        }
        let v=self.regexp_to_string_primitive(input)?;
        self.resume_reflect(module,ReflectContinuation::RegExpInput{receiver,test},v)
    }
    fn regexp_builtin_start(&mut self,module:&BytecodeModule,receiver:Value,input:Value,test:bool)->Result<BuiltinOutcome,String>{
        if !matches!(&receiver,Value::Object(o) if self.regexp_slots.contains_key(&o.0)){
            return Err("TypeError: incompatible RegExp receiver".into());
        }
        self.reflect_suboperation(module,ReflectContinuation::RegExpIndex{receiver:receiver.clone(),input,test,converted:false},
            "Reflect.get",vec![receiver,Value::String("lastIndex".into())])
    }
    fn regexp_index_ready(&mut self,module:&BytecodeModule,receiver:Value,input:Value,test:bool,converted:bool,v:Value)->Result<BuiltinOutcome,String>{
        if !converted&&self.reflect_object(&v){
            return self.reflect_key_lookup(module,"RegExpToNumber".into(),vec![receiver,v,Value::Bool(test),input],0);
        }
        if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){return Err("TypeError: BigInt lastIndex".into());}
        let number=crate::runtime::coercion::primitive_to_number(&v).ok_or("TypeError: invalid lastIndex")??;
        let index=if number.is_nan()||number<=0.0{0}else{number.floor().min(9007199254740991.0) as u64};
        let Value::Object(o)=receiver else{return Err("TypeError: incompatible RegExp receiver".into());};
        let rx=self.regexp_slots.get(&o.0).cloned().ok_or("TypeError: incompatible RegExp receiver")?;
        let units=match input{
            Value::String(s)=>s.encode_utf16().collect(),Value::Utf16String(u)=>u,
            _=>return Err("InternalError: RegExp input string conversion".into()),
        };
        let plan=crate::runtime::regexp_protocol::plan_utf16_exec(&rx,&units,index,true,&mut Default::default())?;
        let indices=rx.flags.has_indices;
        if let Some(next)=plan.last_index_write{
            return self.reflect_suboperation(module,
                ReflectContinuation::RegExpWrite{input:units.to_vec(),matched:plan.matched,indices,test},
                "Reflect.set",vec![Value::Object(o),Value::String("lastIndex".into()),Value::Number(next as f64)]);
        }
        self.regexp_finish_match(units.to_vec(),plan.matched,indices,test)
    }
    fn regexp_finish_match(&mut self,input:Vec<u16>,matched:Option<crate::runtime::regexp::Match>,indices:bool,test:bool)->Result<BuiltinOutcome,String>{
        // The resumable RegExp protocol is the actual path for .exec/.test.
        // Record only successful matches, after observable lastIndex writes,
        // before producing the result; failed matches leave prior captures.
        if let Some(ref m)=matched{
            self.legacy_regexp_state.input=input.clone();
            self.legacy_regexp_state.last=Some((input.clone(),m.start,m.end,m.groups.clone()));
        }
        if test{return Ok(BuiltinOutcome::Direct(Value::Bool(matched.is_some())));}
        Ok(BuiltinOutcome::Direct(match matched{
            Some(m)=>regexp_vm_materialize::materialize(self,&input,&m,indices)?,
            None=>Value::Null,
        }))
    }

    // Tested Agent 4 reference algorithms exposed through the VM's existing
    // resumable Reflect continuations and shared canonical Temporal semantics.
    fn intl_locale_text(v:Value)->Result<String,String>{
        match v{Value::String(s)=>Ok(s.to_string()),Value::Utf16String(u)=>String::from_utf16(&u).map_err(|_|"RangeError: invalid Unicode locale identifier".into()),_=>Err("InternalError: expected locale string".into())}
    }
    fn instant_locale_start(&mut self,module:&BytecodeModule,ns:i128,locales:Value,options:Value)->Result<BuiltinOutcome,String>{
        if matches!(locales,Value::String(_)|Value::Utf16String(_)){
            let tag=crate::runtime::intl::canonical(&Self::intl_locale_text(locales)?)?;
            let locale=if crate::runtime::intl::supported_locale(&tag){tag}else{"en-US".into()};
            return self.instant_locale_options_start(module,ns,locale,options);
        }
        if matches!(locales,Value::Null){return Err("TypeError: null locale list".into());}
        if !self.reflect_object(&locales){return self.instant_locale_options_start(module,ns,"en-US".into(),options);}
        let state=InstantLocaleList{ns,source:locales.clone(),options,index:0,length:0,selected:None};
        self.reflect_suboperation(module,ReflectContinuation::InstantLocaleList{state,phase:0},"Reflect.get",vec![locales,Value::String("length".into())])
    }
    fn instant_locale_list_next(&mut self,module:&BytecodeModule,state:InstantLocaleList)->Result<BuiltinOutcome,String>{
        if state.index>=state.length{return self.instant_locale_options_start(module,state.ns,state.selected.unwrap_or_else(||"en-US".into()),state.options);}
        if state.index>1_000_000{return Err("RangeError: locale list too large".into());}
        let source=state.source.clone();let key=Value::String(state.index.to_string().into());
        self.reflect_suboperation(module,ReflectContinuation::InstantLocaleList{state,phase:2},"Reflect.has",vec![source,key])
    }
    fn instant_locale_list_accept(&mut self,module:&BytecodeModule,mut state:InstantLocaleList,phase:u8,v:Value)->Result<BuiltinOutcome,String>{
        match phase{
            0 if self.reflect_object(&v)=>self.reflect_callback(module,ReflectContinuation::InstantLocaleList{state,phase:1},Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()},Value::Undefined,vec![v]),
            0|1=>{
                if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){return Err("TypeError: BigInt locale length".into());}
                let n=crate::runtime::coercion::primitive_to_number(&v).ok_or("TypeError: locale length")??;
                state.length=if n.is_nan()||n<=0.0{0}else{n.floor().min(9007199254740991.0) as u64};
                self.instant_locale_list_next(module,state)
            },
            2=>{
                if v==Value::Bool(false){state.index+=1;return self.instant_locale_list_next(module,state);}
                let source=state.source.clone();let key=Value::String(state.index.to_string().into());
                self.reflect_suboperation(module,ReflectContinuation::InstantLocaleList{state,phase:3},"Reflect.get",vec![source,key])
            },
            3=>{
                if !self.reflect_object(&v)&&!matches!(v,Value::String(_)|Value::Utf16String(_)){return Err("TypeError: locale tag must be string or object".into());}
                self.reflect_callback(module,ReflectContinuation::InstantLocaleList{state,phase:4},Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},Value::Undefined,vec![v])
            },
            4=>{
                let tag=crate::runtime::intl::canonical(&Self::intl_locale_text(v)?)?;
                if state.selected.is_none()&&crate::runtime::intl::supported_locale(&tag){state.selected=Some(tag);}
                state.index+=1;self.instant_locale_list_next(module,state)
            },
            _=>Err("InternalError: invalid locale continuation".into()),
        }
    }
    fn instant_locale_options_start(&mut self,module:&BytecodeModule,ns:i128,locale:String,source:Value)->Result<BuiltinOutcome,String>{
        if matches!(source,Value::Null){return Err("TypeError: null DateTimeFormat options".into());}
        let source=if matches!(source,Value::Undefined)||self.reflect_object(&source){source}else{self.vm_wrap_primitive(source)?};
        let field=if matches!(source,Value::Undefined){crate::runtime::intl_datetime::DateTimeOptions::KEYS.len()}else{0};
        self.instant_locale_options_next(module,InstantLocaleOptions{ns,locale,source,field,prepared:Default::default()})
    }
    fn instant_locale_options_next(&mut self,module:&BytecodeModule,state:InstantLocaleOptions)->Result<BuiltinOutcome,String>{
        let Some(key)=crate::runtime::intl_datetime::DateTimeOptions::KEYS.get(state.field)else{
            let slots=state.prepared.finish(&state.locale,"all","any")?;
            return Ok(BuiltinOutcome::Direct(Value::String(crate::runtime::intl_datetime::format_instant(state.ns,&slots)?.into())));
        };
        let source=state.source.clone();
        self.reflect_suboperation(module,ReflectContinuation::InstantLocaleOptions{state,converted:false},"Reflect.get",vec![source,Value::String((*key).into())])
    }
    fn instant_locale_options_accept(&mut self,module:&BytecodeModule,mut state:InstantLocaleOptions,converted:bool,v:Value)->Result<BuiltinOutcome,String>{
        let key=crate::runtime::intl_datetime::DateTimeOptions::KEYS[state.field];
        if converted||!matches!(v,Value::Undefined){
            if key=="hour12"{state.prepared.boolean(crate::vm::helpers::to_boolean(&v));}
            else if key=="fractionalSecondDigits"{
                if !converted&&self.reflect_object(&v){return self.reflect_callback(module,ReflectContinuation::InstantLocaleOptions{state,converted:true},Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()},Value::Undefined,vec![v]);}
                if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){return Err("TypeError: BigInt fractionalSecondDigits".into());}
                let n=crate::runtime::coercion::primitive_to_number(&v).ok_or("TypeError: fractionalSecondDigits")??;
                state.prepared.fraction(n)?;
            }else if converted{state.prepared.text(key,Self::intl_locale_text(v)?)?;}
            else{return self.reflect_callback(module,ReflectContinuation::InstantLocaleOptions{state,converted:true},Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},Value::Undefined,vec![v]);}
        }
        state.field+=1;self.instant_locale_options_next(module,state)
    }
    // StringPad is an explicit, rooted three-phase operation. A completed
    // receiver/length/fill coercion is never rerun after a guest callback.
    fn string_pad_start(&mut self,module:&BytecodeModule,receiver:Value,argv:Vec<Value>,start:bool)
        -> Result<BuiltinOutcome,String>
    {
        if matches!(receiver,Value::Null|Value::Undefined){
            return Err("TypeError: nullish string receiver".into());
        }
        let length=argv.first().cloned().unwrap_or(Value::Undefined);
        let fill=argv.get(1).cloned().unwrap_or(Value::Undefined);
        if self.reflect_object(&receiver){
            return self.reflect_callback(module,ReflectContinuation::StringPad{
                text:Value::Undefined,length,fill,max:0,start,phase:0,
            },Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},
              Value::Undefined,vec![receiver]);
        }
        let BuiltinOutcome::Direct(text)=self.vm_finish_string_value(receiver)? else{
            return Err("InternalError: primitive StringPad conversion suspended".into());
        };
        self.string_pad_length(module,text,length,fill,start)
    }
    /// Shared search operand path for string split/replace families. The VM
    /// executes observable guest string coercion through TemplateToString,
    /// parking all operands as moving-GC roots. RegExp symbol methods still
    /// require a separate guest-call/split/replace continuation.
    fn vm_ported_string_effect_start(
        &mut self,module:&BytecodeModule,method:&str,receiver:Value,
        args:Vec<Value>
    )->Result<BuiltinOutcome,String>{
        if matches!(receiver,Value::Null|Value::Undefined){
            return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                "TypeError","String method receiver cannot be nullish")?));
        }
        let state=PortedStringEffectState{
            method:method.into(),receiver,args,index:0,
        };
        match method{
            "String.includes"|"String.startsWith"|"String.endsWith"=>
                self.vm_ported_string_match(module,state),
            // `indexOf`/`lastIndexOf` ToString their search argument but do
            // NOT reject a RegExp one (only `includes`/`startsWith`/
            // `endsWith` throw for a RegExp searchString), so they skip the
            // `IsRegExp` probe and go straight to the text coercion.
            "String.indexOf"|"String.lastIndexOf"=>
                self.vm_ported_string_search_text(module,state),
            "String.concat"=>self.vm_ported_string_concat_next(module,state),
            "String.repeat"=>{
                let first=state.args.first().cloned().unwrap_or(Value::Undefined);
                self.vm_ported_string_coerce(module,state,
                    PortedStringEffectPhase::RepeatNumber,first,false)
            }
            "String.normalize"=>{
                let first=state.args.first().cloned().unwrap_or(Value::Undefined);
                if matches!(first,Value::Undefined){
                    return self.vm_ported_string_effect_finish(state);
                }
                self.vm_ported_string_coerce(module,state,
                    PortedStringEffectPhase::NormalizeForm,first,true)
            }
            _=>self.vm_ported_string_effect_finish(state),
        }
    }
    fn vm_ported_string_effect_finish(
        &mut self,state:PortedStringEffectState
    )->Result<BuiltinOutcome,String>{
        // `indexOf`/`lastIndexOf` are not ported string methods: they run the
        // dedicated search helper once both arguments are coerced.
        if matches!(state.method.as_str(),"String.indexOf"|"String.lastIndexOf"){
            let search=state.args.first().cloned().unwrap_or(Value::Undefined);
            let from=state.args.get(1).cloned().unwrap_or(Value::Undefined);
            return Ok(BuiltinOutcome::Direct(self.vm_string_search(
                state.receiver,search,from,state.method=="String.lastIndexOf")?));
        }
        Ok(BuiltinOutcome::Direct(self.vm_ported_string_method(
            &state.method,state.receiver,&state.args)?))
    }
    fn vm_ported_string_coerce(
        &mut self,module:&BytecodeModule,state:PortedStringEffectState,
        phase:PortedStringEffectPhase,value:Value,to_string:bool
    )->Result<BuiltinOutcome,String>{
        if self.reflect_object(&value){
            return self.reflect_callback(module,
                ReflectContinuation::PortedStringEffect{state,phase},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),
                    method:(if to_string{"TemplateToString"}else{"«InstantRoundNumber»"}).into()},
                Value::Undefined,vec![value]);
        }
        if to_string{
            let BuiltinOutcome::Direct(text)=self.vm_finish_string_value(value)? else {
                return Err("InternalError: String primitive ToString did not complete".into());
            };
            return self.vm_ported_string_effect_accept(module,state,phase,text);
        }
        self.vm_ported_string_effect_accept(module,state,phase,value)
    }
    fn vm_ported_string_match(
        &mut self,module:&BytecodeModule,state:PortedStringEffectState
    )->Result<BuiltinOutcome,String>{
        let search=state.args.first().cloned().unwrap_or(Value::Undefined);
        if self.reflect_object(&search){
            let key=Value::Symbol(crate::runtime::symbol::well_known_symbol("match")
                .expect("well-known @@match"));
            return self.reflect_suboperation(module,
                ReflectContinuation::PortedStringEffect{
                    state,phase:PortedStringEffectPhase::IsRegExp},
                "Reflect.get",vec![search,key]);
        }
        self.vm_ported_string_search_text(module,state)
    }
    fn vm_ported_string_search_text(
        &mut self,module:&BytecodeModule,state:PortedStringEffectState
    )->Result<BuiltinOutcome,String>{
        let search=state.args.first().cloned().unwrap_or(Value::Undefined);
        self.vm_ported_string_coerce(module,state,
            PortedStringEffectPhase::SearchText,search,true)
    }
    fn vm_ported_string_position(
        &mut self,module:&BytecodeModule,state:PortedStringEffectState
    )->Result<BuiltinOutcome,String>{
        let pos=state.args.get(1).cloned().unwrap_or(Value::Undefined);
        self.vm_ported_string_coerce(module,state,
            PortedStringEffectPhase::PositionNumber,pos,false)
    }
    fn vm_ported_string_concat_next(
        &mut self,module:&BytecodeModule,state:PortedStringEffectState
    )->Result<BuiltinOutcome,String>{
        if state.index>=state.args.len(){
            return self.vm_ported_string_effect_finish(state);
        }
        let val=state.args[state.index].clone();
        self.vm_ported_string_coerce(module,state,
            PortedStringEffectPhase::ConcatArgument,val,true)
    }
    fn vm_ported_string_effect_accept(
        &mut self,module:&BytecodeModule,mut state:PortedStringEffectState,
        phase:PortedStringEffectPhase,v:Value
    )->Result<BuiltinOutcome,String>{
        use PortedStringEffectPhase as P;
        match phase{
            P::IsRegExp=>{
                let search=state.args.first().cloned().unwrap_or(Value::Undefined);
                let regexp=if matches!(v,Value::Undefined){
                    matches!(search,Value::Object(o)
                        if self.regexp_slots.contains_key(&o.0))
                }else{crate::vm::helpers::to_boolean_heap(&self.heap,&v)};
                if regexp{
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","RegExp argument prohibited for String search")?));
                }
                self.vm_ported_string_search_text(module,state)
            }
            P::SearchText=>{
                if state.args.is_empty(){state.args.push(v);}
                else{state.args[0]=v;}
                self.vm_ported_string_position(module,state)
            }
            P::PositionNumber=>{
                if state.args.len()<2{state.args.resize(2,Value::Undefined);}
                state.args[1]=v;
                self.vm_ported_string_effect_finish(state)
            }
            P::RepeatNumber|P::NormalizeForm=>{
                if state.args.is_empty(){state.args.push(v);}
                else{state.args[0]=v;}
                self.vm_ported_string_effect_finish(state)
            }
            P::ConcatArgument=>{
                let i=state.index;
                state.args[i]=v;
                state.index+=1;
                self.vm_ported_string_concat_next(module,state)
            }
        }
    }

    fn vm_ported_string_search(
        &mut self,module:&BytecodeModule,method:&str,receiver:Value,args:Vec<Value>
    )->Result<BuiltinOutcome,String>{
        if matches!(method,
            "String.includes"|"String.startsWith"|"String.endsWith"|
            "String.repeat"|"String.normalize"|"String.concat"|
            "String.indexOf"|"String.lastIndexOf"){
            return self.vm_ported_string_effect_start(module,method,receiver,args);
        }
        if matches!(method,"String.split"|"String.replace"|"String.replaceAll"){
            if let Some(search)=args.first().filter(|v|self.reflect_object(v)){
                if self.vm_is_proxy(search){
                    return Err("VM continuation required for String search proxy".into());
                }
                let name=if method=="String.split" {"split"} else {"replace"};
                let symbol=crate::runtime::symbol::well_known_symbol(name)
                    .expect("well known RegExp String protocol symbol");
                match self.vm_get_prop_or_accessor(
                    search.clone(),Value::Symbol(symbol)
                )?{
                    crate::vm::ops_classes::PropOutcome::Getter(..)=>
                        return Err("VM continuation required for String search symbol getter".into()),
                    crate::vm::ops_classes::PropOutcome::Value(Value::Undefined|Value::Null)=>{},
                    crate::vm::ops_classes::PropOutcome::Value(method)=>{
                        if !self.reflect_callable(&method){
                            return Err("TypeError: String search symbol method is not callable".into());
                        }
                        return Err("VM continuation required for String search symbol delegation".into());
                    }
                }
                if matches!(search,Value::Object(o) if self.regexp_slots.contains_key(&o.0)){
                    if method=="String.replace"{
                        if let Some(replacement)=args.get(1).filter(|v|{
                            self.reflect_object(v)&&!self.reflect_callable(v)
                        }){
                            // RegExpBuiltinExec has not yet been called. The
                            // non-functional replaceValue is converted first
                            // by the built-in @@replace algorithm.
                            let replacement=replacement.clone();
                            return self.reflect_callback(module,
                                ReflectContinuation::PortedStringRegExpReplaceCoerced,
                                Value::BuiltinMethod{
                                    receiver:Box::new(Value::Null),
                                    method:"TemplateToString".into()
                                },
                                Value::Undefined,vec![replacement]);
                        }
                    }
                    return Err("VM continuation required for RegExp symbol delegation".into());
                }
                let search=search.clone();
                return self.reflect_callback(module,
                    ReflectContinuation::PortedStringSearch{
                        method:method.into(),receiver,args
                    },
                    Value::BuiltinMethod{
                        receiver:Box::new(Value::Null),method:"TemplateToString".into()
                    },
                    Value::Undefined,vec![search]);
            }
        }
        Ok(BuiltinOutcome::Direct(self.vm_ported_string_method(method,receiver,&args)?))
    }

    fn string_pad_length(&mut self,module:&BytecodeModule,text:Value,length:Value,fill:Value,start:bool)
        -> Result<BuiltinOutcome,String>
    {
        if self.reflect_object(&length){
            return self.reflect_callback(module,ReflectContinuation::StringPad{
                text,length:Value::Undefined,fill,max:0,start,phase:1,
            },Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()},
              Value::Undefined,vec![length]);
        }
        self.string_pad_fill(module,text,length,fill,start)
    }
    fn string_pad_fill(&mut self,module:&BytecodeModule,text:Value,length:Value,fill:Value,start:bool)
        -> Result<BuiltinOutcome,String>
    {
        // ToLength is ToIntegerOrInfinity clamped to 2**53-1.  Detect
        // BigInt before parsing the numeric primitive; ToNumber(BigInt) throws.
        if crate::vm::helpers::bigint_digits(&self.heap,&length).is_some(){
            return Err("TypeError: Cannot convert BigInt to number".into());
        }
        let n=match &length{
            Value::Utf16String(units)=>String::from_utf16(units).ok()
                .map(|s|crate::runtime::number::string_to_number(&s))
                .unwrap_or(f64::NAN),
            _=>crate::runtime::coercion::primitive_to_number(&length)
                .ok_or("TypeError: StringPad ToLength needs primitive")??,
        };
        let max=if n.is_nan()||n<=0.0 {0} else {n.trunc().min(9_007_199_254_740_991.0) as usize};
        let source_len=text.string_units().ok_or("InternalError: StringPad source")?.len();
        // Per spec: do NOT coerce fillString at all if no padding needed.
        if max<=source_len{return Ok(BuiltinOutcome::Direct(text));}
        if matches!(fill,Value::Undefined){
            return self.string_pad_done(text,max,Value::String(" ".into()),start);
        }
        if self.reflect_object(&fill){
            return self.reflect_callback(module,ReflectContinuation::StringPad{
                text,length:Value::Undefined,fill:Value::Undefined,max,start,phase:2,
            },Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},
              Value::Undefined,vec![fill]);
        }
        let BuiltinOutcome::Direct(fill)=self.vm_finish_string_value(fill)? else{
            return Err("InternalError: StringPad fill conversion suspended".into());
        };
        self.string_pad_done(text,max,fill,start)
    }
    fn string_pad_done(&mut self,text:Value,max:usize,fill:Value,start:bool)
        -> Result<BuiltinOutcome,String>
    {
        Ok(BuiltinOutcome::Direct(self.vm_string_pad_units(text,max,fill,start)?))
    }
    fn vm_finish_string_value(&self,v:Value)->Result<BuiltinOutcome,String>{
        if matches!(v,Value::Symbol(_)){
            return Err("TypeError: Cannot convert a Symbol value to a string".into());
        }
        if matches!(v,Value::String(_)|Value::Utf16String(_)){
            return Ok(BuiltinOutcome::Direct(v));
        }
        Ok(BuiltinOutcome::Direct(Value::String(self.render_val(&v).into())))
    }
    fn duration_read_start(&mut self,module:&BytecodeModule,action:DurationAction,source:Value)->Result<BuiltinOutcome,String>{
        use crate::runtime::temporal::NativeTemporal;
        // Duration.prototype.with requires a property bag, never an ISO text
        // input. It must observe even getters on a Duration instance argument.
        if let DurationAction::With{base}=&action {
            if !self.reflect_object(&source){
                return Err("TypeError: Duration.with requires an object property bag".into());
            }
            let fields=[
                base.years() as i128,base.months() as i128,base.weeks() as i128,
                base.days() as i128,base.hours() as i128,base.minutes() as i128,
                base.seconds() as i128,base.milliseconds() as i128,
                base.microseconds(),base.nanoseconds()
            ];
            return self.duration_read_next(module,DurationReadState{
                action,source,field:0,provided:false,fields,
            });
        }
        if let Value::Object(o)=&source{
            if let Some(NativeTemporal::Duration(d))=self.temporal_epoch_slots.get(&o.0){return self.duration_read_done(action,d.clone());}
        }
        if matches!(source,Value::String(_)|Value::Utf16String(_)){
            let text=match source{Value::String(s)=>s,Value::Utf16String(u)=>String::from_utf16(&u).map_err(|_|"RangeError: invalid duration string")?.into(),_=>unreachable!()};
            let NativeTemporal::Duration(d)=NativeTemporal::parse_external("Duration",&text)?.into_js_duration_slots()? else{return Err("InternalError: invalid duration native".into());};
            return self.duration_read_done(action,d);
        }
        if !self.reflect_object(&source){return Err("TypeError: Duration requires object or string".into());}
        self.duration_read_next(module,DurationReadState{action,source,field:0,provided:false,fields:[0;10]})
    }
    fn duration_read_done(&mut self,action:DurationAction,d:temporal_rs::Duration)->Result<BuiltinOutcome,String>{
        use crate::runtime::temporal::NativeTemporal;
        let native=match action{
            DurationAction::From|DurationAction::With{..}=>NativeTemporal::Duration(d),
            DurationAction::Arithmetic{left,subtract}=>left.native_add_sub(&d,subtract)?,
        };
        Ok(BuiltinOutcome::Direct(self.temporal_wrap_native(native)?))
    }
    fn duration_read_next(&mut self,module:&BytecodeModule,state:DurationReadState)->Result<BuiltinOutcome,String>{
        use crate::vm::ops_classes::PropOutcome;
        use crate::runtime::temporal::{NativeArg,NativeTemporal};
        let Some((key,_))=crate::runtime::temporal::DURATION_FIELD_ORDER.get(state.field) else{
            if !state.provided{return Err("TypeError: Duration requires at least one duration field".into());}
            let args=state.fields.map(NativeArg::Integer);
            let NativeTemporal::Duration(d)=crate::runtime::temporal::construct_native("Duration",&args)? else{return Err("InternalError: invalid duration native".into());};
            return self.duration_read_done(state.action,d);
        };
        let source=state.source.clone();let key=Value::String((*key).into());
        if self.vm_is_proxy(&source){return self.reflect_suboperation(module,ReflectContinuation::DurationRead{state,converted:false},"Reflect.get",vec![source,key]);}
        match self.vm_get_prop_or_accessor(source,key)?{
            PropOutcome::Value(v)=>self.duration_read_accept(module,state,v,false),
            PropOutcome::Getter(f,recv)=>self.reflect_callback(module,ReflectContinuation::DurationRead{state,converted:false},f,recv,vec![]),
        }
    }
    fn duration_read_accept(&mut self,module:&BytecodeModule,mut state:DurationReadState,v:Value,converted:bool)->Result<BuiltinOutcome,String>{
        if converted || !matches!(v,Value::Undefined){
            state.provided=true;
            if !converted && self.reflect_object(&v){
                return self.reflect_callback(module,ReflectContinuation::DurationRead{state,converted:true},Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()},Value::Undefined,vec![v]);
            }
            if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){return Err("TypeError: Cannot convert BigInt to number".into());}
            let n=crate::runtime::coercion::primitive_to_number(&v).ok_or("TypeError: Duration field requires primitive")??;
            let (_,index)=crate::runtime::temporal::DURATION_FIELD_ORDER[state.field];
            state.fields[index]=crate::runtime::temporal::duration_field_integer(n)?;
        }
        state.field+=1;self.duration_read_next(module,state)
    }
    fn instant_native_receiver(&mut self,v:Value)->Result<temporal_rs::Instant,String>{
        let crate::runtime::temporal::NativeTemporal::Instant(i)=self.temporal_ext_value("Instant",v,false)? else{return Err("TypeError: Instant receiver required".into());};Ok(i)
    }
    fn instant_convert_next(&mut self,module:&BytecodeModule,state:InstantConvertState,v:Value)->Result<BuiltinOutcome,String>{
        use crate::runtime::temporal::NativeTemporal;
        if let Value::Object(o)=&v{
            let instant=match self.temporal_epoch_slots.get(&o.0){
                Some(NativeTemporal::Instant(i))=>Some(i.clone()),
                Some(NativeTemporal::ZonedDateTime(z))=>Some(z.to_instant()),
                _=>None,
            };
            if let Some(i)=instant{return self.instant_convert_done(module,state,i);}
        }
        if self.reflect_object(&v){
            return self.reflect_callback(module,ReflectContinuation::InstantConvert(state),
                Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"«InstantPrimitive»".into()},Value::Undefined,vec![v]);
        }
        self.instant_convert_text(module,state,v)
    }
    fn instant_convert_text(&mut self,module:&BytecodeModule,state:InstantConvertState,v:Value)->Result<BuiltinOutcome,String>{
        use crate::runtime::temporal::NativeTemporal;
        let text=match v{
            Value::String(s)=>s,
            Value::Utf16String(u)=>String::from_utf16(&u).map_err(|_|"RangeError: invalid Instant string")?.into(),
            _=>return Err("TypeError: Instant requires a string".into()),
        };
        let NativeTemporal::Instant(i)=NativeTemporal::parse_external("Instant",&text)? else{return Err("InternalError: invalid Instant native".into());};
        self.instant_convert_done(module,state,i)
    }
    fn instant_convert_done(&mut self,module:&BytecodeModule,mut state:InstantConvertState,i:temporal_rs::Instant)->Result<BuiltinOutcome,String>{
        if let Some(v)=state.remaining.take(){state.left=Some(i);return self.instant_convert_next(module,state,v);}
        if matches!(state.op.as_str(),"until"|"since"){
            let left=state.left.ok_or("missing Instant difference receiver")?;
            let prepared=crate::runtime::temporal::PreparedDifference::default();
            if !matches!(state.options,Value::Undefined) && !self.reflect_object(&state.options){return Err("TypeError: Temporal options must be an object".into());}
            let field=if matches!(state.options,Value::Undefined){4}else{0};
            return self.instant_difference_next(module,InstantDifferenceState{left,right:i,since:state.op=="since",source:state.options,prepared,field});
        }
        let out=match state.op.as_str(){
            "from"=>self.temporal_wrap_native(crate::runtime::temporal::NativeTemporal::Instant(i))?,
            "compare"=>Value::Int(match state.left.ok_or("missing compare operand")?.as_i128().cmp(&i.as_i128()){
                std::cmp::Ordering::Less=>-1,std::cmp::Ordering::Equal=>0,std::cmp::Ordering::Greater=>1}),
            "equals"=>Value::Bool(state.left.ok_or("missing equals receiver")?.as_i128()==i.as_i128()),
            _=>return Err("InternalError: invalid Instant conversion".into()),
        };Ok(BuiltinOutcome::Direct(out))
    }
    fn instant_difference_next(&mut self,module:&BytecodeModule,state:InstantDifferenceState)->Result<BuiltinOutcome,String>{
        use crate::vm::ops_classes::PropOutcome;
        use crate::runtime::temporal::NativeTemporal;
        let Some(key)=crate::runtime::temporal::PreparedDifference::KEYS.get(state.field) else{
            let value=NativeTemporal::Instant(state.left).difference_with_settings(&NativeTemporal::Instant(state.right),state.since,state.prepared.finish())?;
            return Ok(BuiltinOutcome::Direct(self.temporal_wrap_native(value)?));
        };
        let source=state.source.clone();let key=Value::String((*key).into());
        if self.vm_is_proxy(&source){
            return self.reflect_suboperation(module,ReflectContinuation::InstantDifference{state,converted:false},"Reflect.get",vec![source,key]);
        }
        match self.vm_get_prop_or_accessor(source,key)?{
            PropOutcome::Value(v)=>self.instant_difference_accept(module,state,v,false),
            PropOutcome::Getter(f,recv)=>self.reflect_callback(module,ReflectContinuation::InstantDifference{state,converted:false},f,recv,vec![]),
        }
    }
    fn instant_difference_accept(&mut self,module:&BytecodeModule,mut state:InstantDifferenceState,v:Value,converted:bool)->Result<BuiltinOutcome,String>{
        if converted || !matches!(v,Value::Undefined){
            if state.field==1{
                if !converted && self.reflect_object(&v){
                    return self.reflect_callback(module,ReflectContinuation::InstantDifference{state,converted:true},Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()},Value::Undefined,vec![v]);
                }
                if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){return Err("TypeError: Cannot convert BigInt to number".into());}
                let n=crate::runtime::coercion::primitive_to_number(&v).ok_or("TypeError: numeric option requires primitive")??;
                state.prepared.increment(n)?;
            }else if converted{
                let text=match v{Value::String(s)=>s,Value::Utf16String(u)=>String::from_utf16(&u).map_err(|_|"RangeError: invalid difference option")?.into(),_=>return Err("InternalError: expected string option".into())};
                state.prepared.text(state.field,&text)?;
            }else{
                return self.reflect_callback(module,ReflectContinuation::InstantDifference{state,converted:true},Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},Value::Undefined,vec![v]);
            }
        }
        state.field+=1;self.instant_difference_next(module,state)
    }
    fn instant_round_next(&mut self,module:&BytecodeModule,state:InstantRoundState)->Result<BuiltinOutcome,String>{
        use crate::vm::ops_classes::PropOutcome;
        let Some(key)=crate::runtime::temporal::InstantRound::KEYS.get(state.field) else{
            return Ok(BuiltinOutcome::Direct(self.temporal_wrap_native(crate::runtime::temporal::NativeTemporal::Instant(state.prepared.finish(state.instant)?))?));
        };
        let source=state.source.clone();let key=Value::String((*key).into());
        if self.vm_is_proxy(&source){
            return self.reflect_suboperation(module,ReflectContinuation::InstantRound{state,converted:false},"Reflect.get",vec![source,key]);
        }
        match self.vm_get_prop_or_accessor(source,key)?{
            PropOutcome::Value(v)=>self.instant_round_accept(module,state,v,false),
            PropOutcome::Getter(f,recv)=>self.reflect_callback(module,ReflectContinuation::InstantRound{state,converted:false},f,recv,vec![]),
        }
    }
    fn instant_round_accept(&mut self,module:&BytecodeModule,mut state:InstantRoundState,v:Value,converted:bool)->Result<BuiltinOutcome,String>{
        if converted || !matches!(v,Value::Undefined){
            if state.field==0{
                if !converted && self.reflect_object(&v){
                    return self.reflect_callback(module,ReflectContinuation::InstantRound{state,converted:true},Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()},Value::Undefined,vec![v]);
                }
                if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){return Err("TypeError: Cannot convert BigInt to number".into());}
                let n=crate::runtime::coercion::primitive_to_number(&v).ok_or("TypeError: numeric option requires primitive")??;
                state.prepared.increment(n)?;
            }else if converted{
                let text=match v{Value::String(s)=>s,Value::Utf16String(u)=>String::from_utf16(&u).map_err(|_|"RangeError: invalid rounding option")?.into(),_=>return Err("InternalError: expected string option".into())};
                state.prepared.text(state.field,&text)?;
            }else{
                return self.reflect_callback(module,ReflectContinuation::InstantRound{state,converted:true},Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},Value::Undefined,vec![v]);
            }
        }
        state.field+=1;self.instant_round_next(module,state)
    }
    fn instant_format_next(&mut self,module:&BytecodeModule,state:InstantFormatState)->Result<BuiltinOutcome,String>{
        use crate::vm::ops_classes::PropOutcome;
        let Some(key)=crate::runtime::temporal::InstantFormat::KEYS.get(state.field) else{
            return Ok(BuiltinOutcome::Direct(Value::String(state.prepared.finish(state.instant)?.into())));
        };
        let source=state.source.clone();let key=Value::String((*key).into());
        if self.vm_is_proxy(&source){
            return self.reflect_suboperation(module,ReflectContinuation::InstantFormat{state,text:false},"Reflect.get",vec![source,key]);
        }
        match self.vm_get_prop_or_accessor(source,key)?{
            PropOutcome::Value(v)=>self.instant_format_accept(module,state,v,false),
            PropOutcome::Getter(f,recv)=>self.reflect_callback(module,ReflectContinuation::InstantFormat{state,text:false},f,recv,vec![]),
        }
    }
    fn instant_format_accept(&mut self,module:&BytecodeModule,mut state:InstantFormatState,v:Value,text:bool)->Result<BuiltinOutcome,String>{
        if text{
            let s=match v{Value::String(s)=>s,Value::Utf16String(u)=>String::from_utf16(&u).map_err(|_|"RangeError: invalid Temporal option")?.into(),_=>return Err("InternalError: expected string option".into())};
            state.prepared.text(state.field,&s)?;
        }else if !matches!(v,Value::Undefined){
            if state.field==3{
                let tz=match &v{
                    Value::String(s)=>temporal_rs::TimeZone::try_from_str(s).map_err(|e|format!("RangeError: {e}"))?,
                    Value::Utf16String(u)=>{let s=String::from_utf16(u).map_err(|_|"RangeError: invalid time zone string")?;temporal_rs::TimeZone::try_from_str(&s).map_err(|e|format!("RangeError: {e}"))?},
                    Value::Object(o) if shape_name_ref(self,*o)==Some("Temporal.ZonedDateTime")=>{
                        let crate::runtime::temporal::NativeTemporal::ZonedDateTime(z)=self.temporal_ext_value("ZonedDateTime",v,false)? else{return Err("TypeError: invalid ZonedDateTime".into());};z.time_zone().clone()
                    },
                    _=>return Err("TypeError: timeZone must be a string or ZonedDateTime".into()),
                };state.prepared.zone(tz);
            }else if state.field==0 && crate::runtime::coercion::numeric(&v).is_some(){
                state.prepared.fraction(crate::runtime::coercion::numeric(&v).unwrap())?;
            }else{
                return self.reflect_callback(module,ReflectContinuation::InstantFormat{state,text:true},
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},Value::Undefined,vec![v]);
            }
        }
        state.field+=1;self.instant_format_next(module,state)
    }
    fn temporal_epoch_milliseconds(&mut self,v:Value)->Result<BuiltinOutcome,String>{
        if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){
            return Err("TypeError: Cannot convert BigInt to number".into());
        }
        let n=crate::runtime::coercion::primitive_to_number(&v)
            .ok_or("TypeError: epoch milliseconds requires primitive conversion")??;
        if !n.is_finite() || n.fract()!=0.0 || n.abs()>8_640_000_000_000_000.0{
            return Err("RangeError: epoch milliseconds must be an in-range integer".into());
        }
        let instant=temporal_rs::Instant::from_epoch_milliseconds(n as i64).map_err(|e|format!("RangeError: {e}"))?;
        Ok(BuiltinOutcome::Direct(self.temporal_wrap_native(crate::runtime::temporal::NativeTemporal::Instant(instant))?))
    }
    pub(crate) fn instant_super_construct(&mut self,module:&BytecodeModule,instance:Value,argv:Vec<Value>)->Result<BuiltinOutcome,String>{
        self.reflect_callback(module,ReflectContinuation::InstantSuper{instance},
            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"Temporal.Instant.fromEpochNanoseconds".into()},Value::Undefined,argv)
    }
    fn instant_super_done(&mut self,instance:Value,v:Value)->Result<BuiltinOutcome,String>{
        let (Value::Object(dst),Value::Object(src))=(&instance,&v)else{return Err("InternalError: invalid Instant super result".into());};
        let native=self.temporal_epoch_slots.remove(&src.0).ok_or("missing Instant slot")?;
        let (shape,fields)={let h=heap_get(&self.heap,*src)?;(h.shape_id,h.fields.clone())};
        let h=heap_get_mut(&mut self.heap,*dst)?;h.shape_id=shape;h.fields=fields;
        self.temporal_epoch_slots.insert(dst.0,native);
        self.frames.last_mut().ok_or("missing derived frame")?.super_initialized=true;
        Ok(BuiltinOutcome::Direct(instance))
    }
    /// Observable own/proxy Temporal option operations outside the difference
    /// methods. The method-specific key plan fixes the precise order required
    /// by ECMA-262 before semantic validation and native execution.
    fn temporal_misc_option_spec(method:&str)->Option<(usize,&'static [&'static str])>{
        let (kind,op)=method.strip_prefix("Temporal.")?.rsplit_once('.')?;
        if !matches!(kind,"PlainDate"|"PlainTime"|"PlainDateTime"|
            "PlainYearMonth"|"PlainMonthDay"|"ZonedDateTime"|"Duration"){
            return None;
        }
        match (kind,op){
            ("Duration","compare")=>Some((2,&["relativeTo"])),
            ("Duration","total")=>Some((0,&["relativeTo","unit"])),
            ("Duration","round")=>Some((0,&["largestUnit","relativeTo",
                "roundingIncrement","roundingMode","smallestUnit"])),
            ("PlainDateTime","toZonedDateTime")=>Some((1,&["disambiguation"])),
            (_,"add"|"subtract")=>Some((1,&["overflow"])),
            ("PlainTime"|"PlainDateTime"|"ZonedDateTime","round")=>
                Some((0,&["roundingIncrement","roundingMode","smallestUnit"])),
            ("PlainDateTime","toString")=>Some((0,&["calendarName",
                "fractionalSecondDigits","roundingMode","smallestUnit"])),
            ("ZonedDateTime","toString")=>Some((0,&["calendarName",
                "fractionalSecondDigits","offset","roundingMode",
                "smallestUnit","timeZoneName"])),
            ("PlainTime"|"Duration","toString")=>Some((0,&[
                "fractionalSecondDigits","roundingMode","smallestUnit"])),
            _=>None,
        }
    }
    fn temporal_misc_option_start(&mut self,module:&BytecodeModule,
        method:&str,receiver:Value,args:Vec<Value>)->Result<Option<BuiltinOutcome>,String>{
        let Some((index,_))=Self::temporal_misc_option_spec(method)else{return Ok(None)};
        let Some(source)=args.get(index)else{return Ok(None)};
        if !self.reflect_object(source) ||
            crate::vm::helpers::bigint_digits(&self.heap,source).is_some(){return Ok(None);}
        // This path is only invoked when a guest proxy trap is needed.
        // Ordinary own-data fast paths and their performance stay unchanged.
        if !self.vm_is_proxy(source){return Ok(None);}
        Ok(Some(self.temporal_misc_option_read(module,method.into(),receiver,args,
            Vec::new(),0)?))
    }
    fn temporal_misc_option_read(&mut self,module:&BytecodeModule,
        method:String,receiver:Value,mut args:Vec<Value>,converted:Vec<Value>,
        index:usize)->Result<BuiltinOutcome,String>{
        let (option_index,keys)=Self::temporal_misc_option_spec(&method)
            .ok_or("InternalError: unsupported miscellaneous Temporal options")?;
        if index>=keys.len(){
            let get=|name:&str|->Value{
                keys.iter().position(|k|*k==name)
                    .and_then(|i|converted.get(i)).cloned().unwrap_or(Value::Undefined)
            };
            let (kind,op)=method.strip_prefix("Temporal.")
                .and_then(|s|s.rsplit_once('.'))
                .ok_or("InternalError: bad Temporal method")?;
            // All options were read/cast before any of these algorithmic
            // validations. They may reject rather than return a wrong value.
            if op=="round"{
                let unit=get("smallestUnit");
                let increment=get("roundingIncrement");
                if kind=="Duration"{
                    let largest=get("largestUnit");
                    if matches!(unit,Value::Undefined)&&matches!(largest,Value::Undefined){
                        return Err("RangeError: Duration.round needs a unit".into());
                    }
                    let rank=|v:&Value|match v{
                        Value::String(s)=>match s.as_str(){
                            "year"|"years"=>Some(0),"month"|"months"=>Some(1),
                            "week"|"weeks"=>Some(2),"day"|"days"=>Some(3),
                            "hour"|"hours"=>Some(4),"minute"|"minutes"=>Some(5),
                            "second"|"seconds"=>Some(6),"millisecond"|"milliseconds"=>Some(7),
                            "microsecond"|"microseconds"=>Some(8),
                            "nanosecond"|"nanoseconds"=>Some(9),_=>None},_=>None,
                    };
                    if let (Some(l),Some(s))=(rank(&largest),rank(&unit)){
                        if l>s{return Err("RangeError: smallestUnit larger than largestUnit".into());}
                    }
                }else{
                    let max=match &unit{
                        Value::String(s) if s=="hour"=>24.0,
                        Value::String(s) if s=="minute"||s=="second"=>60.0,
                        Value::String(s) if s=="millisecond"||s=="microsecond"||s=="nanosecond"=>1000.0,
                        Value::String(s) if s=="day" && kind!="PlainTime"=>1.0,
                        Value::String(_)=>return Err("RangeError: invalid smallestUnit".into()),
                        _=>1.0,
                    };
                    if let Value::Number(n)=increment{
                        if n<1.0 || n>max || max%n!=0.0{
                            return Err("RangeError: roundingIncrement invalid for unit".into());
                        }
                    }
                }
            }
            if op=="toString"{
                let unit=get("smallestUnit");
                if matches!(&unit,Value::String(s) if matches!(s.as_str(),
                    "year"|"month"|"week"|"day")){
                    return Err("RangeError: Temporal.toString smallestUnit must be a time unit".into());
                }
            }
            let normalized=self.vm_new_object()?;
            for (key,value) in keys.iter().zip(converted){
                if !matches!(value,Value::Undefined){
                    self.vm_set_prop(normalized.clone(),Value::String((*key).into()),value)?;
                }
            }
            args[option_index]=normalized;
            return self.call_builtin(module,&method,receiver,args);
        }
        let source=args[option_index].clone();
        let key=Value::String(keys[index].into());
        let state=ReflectContinuation::TemporalMiscOptions{
            method:method.clone(),receiver:receiver.clone(),args:args.clone(),
            converted:converted.clone(),index,stage:0};
        let outcome=match self.vm_get_until_proxy(source.clone(),&key,source.clone())?{
            Ok(outcome)=>outcome,
            Err(_)=>return self.reflect_suboperation(module,state,"Reflect.get",vec![source,key]),
        };
        match outcome{
            crate::vm::ops_classes::PropOutcome::Value(v)=>
                self.temporal_misc_option_accept(module,method,receiver,args,converted,index,0,v),
            crate::vm::ops_classes::PropOutcome::Getter(f,recv)=>
                self.reflect_callback(module,state,f,recv,vec![]),
        }
    }
    fn temporal_misc_option_accept(&mut self,module:&BytecodeModule,
        method:String,receiver:Value,args:Vec<Value>,mut converted:Vec<Value>,
        index:usize,stage:u8,value:Value)->Result<BuiltinOutcome,String>{
        let (_,keys)=Self::temporal_misc_option_spec(&method)
            .ok_or("InternalError: unsupported miscellaneous Temporal options")?;
        let key=keys[index];
        let no_cast=matches!(key,"relativeTo"|"plainTime"|"timeZone");
        if stage==0 && !matches!(value,Value::Undefined) && !no_cast{
            let marker=if key=="roundingIncrement"{"«InstantRoundNumber»"}
                else{"TemplateToString"};
            return self.reflect_callback(module,
                ReflectContinuation::TemporalMiscOptions{
                    method,receiver,args,converted,index,stage:if key=="roundingIncrement"{2}else{1}},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),method:marker.into()},
                Value::Undefined,vec![value]);
        }
        let normalized=if matches!(value,Value::Undefined)||no_cast{value}
        else if key=="roundingIncrement"{
            if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
                return Err("TypeError: Cannot convert BigInt to roundingIncrement".into());
            }
            let n=crate::runtime::coercion::primitive_to_number(&value)
                .ok_or("TypeError: roundingIncrement requires number")??;
            if !n.is_finite(){return Err("RangeError: invalid roundingIncrement".into());}
            Value::Number(n.trunc())
        }else{
            match value{
                Value::String(s)=>Value::String(s),
                Value::Utf16String(s)=>Value::Utf16String(s),
                v=>Value::String(self.temporal_option_string(v,key)?.into()),
            }
        };
        converted.push(normalized);
        self.temporal_misc_option_read(module,method,receiver,args,converted,index+1)
    }

    /// Observability-first Temporal difference option preparation.
    /// A Proxy's Get traps and any returned user-defined @@toPrimitive / 
    /// valueOf / toString calls are executed once via existing VM callbacks.
    /// Only after all four properties have been read and cast do we check
    /// cross-field constraints. Unobserved ordinary-data fast paths bypass
    /// this slow path unchanged.
    fn temporal_difference_option_start(&mut self,module:&BytecodeModule,
        method:&str,receiver:Value,args:Vec<Value>)->Result<Option<BuiltinOutcome>,String>{
        let Some((kind,op))=method.strip_prefix("Temporal.")
            .and_then(|s|s.rsplit_once('.'))else{return Ok(None)};
        if !matches!(kind,"PlainDate"|"PlainTime"|"PlainDateTime"|
            "PlainYearMonth"|"ZonedDateTime") ||
            !matches!(op,"until"|"since"){
            return Ok(None);
        }
        // ToTemporal{Date,Time,DateTime,...}(other) happens before
        // GetDifferenceSettings(options). A Proxy property bag can invoke
        // arbitrary get/valueOf/toString callbacks in the required canonical
        // field order; sending it straight to native until/since skips those
        // effects. Reuse the VM-native `Temporal.<kind>.from` continuation to
        // prepare the other operand first, keeping the original receiver and
        // options rooted in the already-existing TemporalNormalize state.
        // The resumed operation receives a real Temporal value, so this
        // branch does not fire again and neither the options nor the Proxy
        // properties are observed twice. Ordinary native and data fast paths
        // are unchanged.
        if let Some(other)=args.first().cloned() {
            if self.vm_is_proxy(&other) {
                return Ok(Some(self.reflect_callback(module,
                    ReflectContinuation::TemporalNormalize{
                        method:method.into(),receiver,args,index:0},
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),
                        method:format!("Temporal.{kind}.from")},
                    Value::Undefined,vec![other])?));
            }
        }
        let Some(source)=args.get(1) else{return Ok(None)};
        if !self.reflect_object(source) ||
            crate::vm::helpers::bigint_digits(&self.heap,source).is_some(){
            return Ok(None);
        }
        // Proxy option bags always need resumable [[Get]]. Ordinary bags
        // with only primitive data continue through the frozen fast path.
        if !self.vm_is_proxy(source) &&
            !self.temporal_ext_has_named_field(source,&[
                "«get»largestUnit","«get»roundingIncrement",
                "«get»roundingMode","«get»smallestUnit"]){
            return Ok(None);
        }
        Ok(Some(self.temporal_difference_option_read(module,
            method.into(),receiver,args,Vec::with_capacity(4),0)?))
    }
    fn temporal_difference_option_read(&mut self,module:&BytecodeModule,
        method:String,receiver:Value,mut args:Vec<Value>,converted:Vec<Value>,
        index:usize)->Result<BuiltinOutcome,String>{
        const KEYS:[&str;4]=["largestUnit","roundingIncrement","roundingMode","smallestUnit"];
        if index==4{
            let (kind,_)=method.strip_prefix("Temporal.")
                .and_then(|s|s.rsplit_once('.'))
                .ok_or("InternalError: bad Temporal difference builtin")?;
            let string_unit=|n:usize|->Option<&str>{
                match &converted[n]{Value::String(s)=>Some(s),_=>None}
            };
            // Validate only after the entire observable option conversion
            // sequence, including conversions on rejected combinations.
            // DifferenceSettings uses the same singular/plural Unit grammar
            // as temporal_rs::options::Unit::from_utf8. The pre-validation
            // rank check must NOT reject valid plural spellings or `auto`
            // for largestUnit; guest option coercions already happened in
            // observable order and must not be repeated on the native path.
            let order=|s:&str|match s{
                "year"|"years"=>Some(0),"month"|"months"=>Some(1),
                "week"|"weeks"=>Some(2),"day"|"days"=>Some(3),
                "hour"|"hours"=>Some(4),"minute"|"minutes"=>Some(5),
                "second"|"seconds"=>Some(6),
                "millisecond"|"milliseconds"=>Some(7),
                "microsecond"|"microseconds"=>Some(8),
                "nanosecond"|"nanoseconds"=>Some(9),_=>None,
            };
            let largest=string_unit(0).filter(|u|*u!="auto").and_then(order);
            let smallest=string_unit(3).and_then(order);
            if string_unit(0).is_some_and(|u|u!="auto"&&order(u).is_none()) ||
                string_unit(3).is_some_and(|u|order(u).is_none()){
                return Err("RangeError: unsupported Temporal difference unit".into());
            }
            if kind=="PlainTime" &&
                (largest.is_some_and(|i|i<4) || smallest.is_some_and(|i|i<4)){
                return Err("RangeError: PlainTime difference units cannot exceed hours".into());
            }
            if kind=="PlainYearMonth" &&
                (largest.is_some_and(|i|i>1) || smallest.is_some_and(|i|i>1)){
                return Err("RangeError: PlainYearMonth difference units limited to month/year".into());
            }
            if kind=="PlainDate" &&
                (largest.is_some_and(|i|i>3) || smallest.is_some_and(|i|i>3)){
                return Err("RangeError: PlainDate difference units limited to dates".into());
            }
            if let (Some(l),Some(s))=(largest,smallest){
                if l>s{return Err("RangeError: Temporal smallestUnit larger than largestUnit".into());}
            }
            let normalized=self.vm_new_object()?;
            for (key,value) in KEYS.into_iter().zip(converted){
                if !matches!(value,Value::Undefined){
                    self.vm_set_prop(normalized.clone(),Value::String(key.into()),value)?;
                }
            }
            args[1]=normalized;
            return self.call_builtin(module,&method,receiver,args);
        }
        let source=args[1].clone();
        let key=Value::String(KEYS[index].into());
        let state=ReflectContinuation::TemporalDifferenceOptions{
            method:method.clone(),receiver:receiver.clone(),args:args.clone(),
            converted:converted.clone(),index,stage:0};
        let outcome=match self.vm_get_until_proxy(source.clone(),&key,source.clone())?{
            Ok(outcome)=>outcome,
            Err(_)=>return self.reflect_suboperation(module,state,"Reflect.get",vec![source,key]),
        };
        match outcome{
            crate::vm::ops_classes::PropOutcome::Value(v)=>
                self.temporal_difference_option_accept(module,method,receiver,args,converted,index,0,v),
            crate::vm::ops_classes::PropOutcome::Getter(f,recv)=>
                self.reflect_callback(module,state,f,recv,vec![]),
        }
    }
    fn temporal_difference_option_accept(&mut self,module:&BytecodeModule,
        method:String,receiver:Value,args:Vec<Value>,mut converted:Vec<Value>,
        index:usize,stage:u8,value:Value)->Result<BuiltinOutcome,String>{
        if stage==0 && !matches!(value,Value::Undefined){
            let marker=if index==1{"«InstantRoundNumber»"}else{"TemplateToString"};
            return self.reflect_callback(module,
                ReflectContinuation::TemporalDifferenceOptions{
                    method,receiver,args,converted,index,stage:if index==1{2}else{1}},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),method:marker.into()},
                Value::Undefined,vec![value]);
        }
        let normalized=if matches!(value,Value::Undefined){Value::Undefined}
        else if index==1{
            if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
                return Err("TypeError: cannot convert BigInt to roundingIncrement".into());
            }
            let n=crate::runtime::coercion::primitive_to_number(&value)
                .ok_or("TypeError: roundingIncrement requires number")??;
            if !n.is_finite(){return Err("RangeError: invalid roundingIncrement".into());}
            Value::Number(n.trunc())
        }else{
            match value{
                Value::String(s)=>Value::String(s),
                Value::Utf16String(s)=>Value::Utf16String(s),
                v=>Value::String(self.temporal_option_string(v,"Temporal difference option")?.into()),
            }
        };
        converted.push(normalized);
        self.temporal_difference_option_read(module,method,receiver,args,converted,index+1)
    }

    /// Constructor number conversion follows argument order. A guest
    /// conversion suspends the current frame and resumes at the next index;
    /// nonfinite numbers abort before any later getter/call runs.
    fn temporal_ctor_numeric_next(&mut self,module:&BytecodeModule,kind:&str,
        mut args:Vec<Value>,mut index:usize)->Result<BuiltinOutcome,String>{
        let numeric_limit=match kind{
            "PlainDate"=>3,
            // The optional calendar at index 2 is not a numeric argument;
            // the reference year/day at index 3 IS numeric and observable.
            "PlainMonthDay"|"PlainYearMonth"=>4,
            "PlainTime"=>6,"PlainDateTime"=>9,"Duration"=>10,
            _=>return Ok(BuiltinOutcome::Direct(self.temporal_construct(kind,&args)?)),
        };
        while index<numeric_limit {
            if index==2 && matches!(kind,"PlainMonthDay"|"PlainYearMonth") {
                // The constructor validates calendar before evaluating the
                // optional reference year/day at index 3. An invalid
                // calendar must abort WITHOUT invoking the reference field's
                // observable valueOf(), even when that field is an object.
                if let Some(arg)=args.get(index){
                    if !matches!(arg,Value::Undefined){
                        let Value::String(calendar)=arg else {
                            return Err("TypeError: Temporal calendar must be a string".into());
                        };
                        temporal_rs::Calendar::try_from_utf8(calendar.as_bytes())
                            .map_err(|e|format!("RangeError: {e}"))?;
                    }
                }
                index+=1;continue;
            }
            if let Some(value)=args.get(index).cloned() {
                if !matches!(value,Value::Undefined){
                    if self.reflect_object(&value) &&
                        crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                        return self.reflect_callback(module,
                            ReflectContinuation::TemporalCtorNumeric{kind:kind.into(),args,index},
                            Value::BuiltinMethod{receiver:Box::new(Value::Null),
                                method:"«InstantRoundNumber»".into()},
                            Value::Undefined,vec![value]);
                    }
                    if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
                        return Err("TypeError: Cannot convert a BigInt value to a number".into());
                    }
                    let num=crate::runtime::coercion::primitive_to_number(&value)
                        .ok_or("TypeError: Temporal constructor numeric conversion requires primitive")??;
                    if !num.is_finite() || num.abs()>9_007_199_254_740_991.0 ||
                        (kind=="Duration" && num.fract()!=0.0){
                        return Err("RangeError: Temporal constructor number must be finite and integral".into());
                    }
                    args[index]=Value::Number(if kind=="Duration"{num}else{num.trunc()});
                }
            }
            index+=1;
        }
        Ok(BuiltinOutcome::Direct(self.temporal_construct(kind,&args)?))
    }

    /// Check only own ordinary DATA fields without invoking user code;
    /// accessor/proxy semantics remain delegated to existing VM paths.
    fn temporal_has_leap_second_bag(&self,source:&Value)->bool{
        match self.temporal_direct_data_field(source,"second"){
            Some(Value::Int(60))=>true,
            Some(Value::Number(n))=>n==60.0,
            Some(Value::Float(n))=>n==60.0,
            Some(Value::String(s))=>s=="60",
            _=>false,
        }
    }
    fn temporal_leap_wrapped_time_start(&mut self,module:&BytecodeModule,
        method:&str,receiver:Value,args:Vec<Value>)->Result<Option<BuiltinOutcome>,String>{
        if method!="Temporal.PlainDate.toZonedDateTime"{
            return Ok(None);
        }
        let Some(opts)=args.first() else{return Ok(None)};
        let Value::Object(o)=opts else{return Ok(None)};
        if self.vm_is_proxy(opts)||self.temporal_epoch_slots.contains_key(&o.0){
            return Ok(None);
        }
        let Some(time)=self.temporal_direct_data_field(opts,"plainTime")else{
            return Ok(None);
        };
        if !self.temporal_has_leap_second_bag(&time){return Ok(None);}
        let (ordinary,proto)={
            let h=self.heap.get(*o);
            let ordinary=self.heap.get_shape(h.shape_id)
                .is_some_and(|shape|(shape.name=="Object" || shape.name.starts_with("shape+")) && shape.field_names.len()<=16);
            (ordinary,crate::vm::helpers::proto_of(h))
        };
        let standard=self.object_prototype();
        if !ordinary || proto!=Some(standard){return Ok(None);}
        Ok(Some(self.reflect_callback(module,
            ReflectContinuation::TemporalLeapWrappedTime{
                method:method.into(),receiver,args},
            Value::BuiltinMethod{receiver:Box::new(Value::Null),
                method:"Temporal.PlainTime.from".into()},
            Value::Undefined,vec![time])?))
    }
    fn temporal_has_numeric_object_field(&self,source:&Value,names:&[&str])->bool{
        let Value::Object(o)=source else{return false};
        if self.vm_is_proxy(source)||self.temporal_epoch_slots.contains_key(&o.0){return false};
        let obj=self.heap.get(*o);
        let Some(shape)=self.heap.get_shape(obj.shape_id) else{return false};
        shape.field_names.iter().enumerate().any(|(i,key)|
            names.contains(&key.as_str()) && obj.fields.get(i).is_some_and(|v|
                self.reflect_object(v) &&
                    crate::vm::helpers::bigint_digits(&self.heap,v).is_none()))
    }

    fn temporal_direct_data_field(&self,source:&Value,key:&str)->Option<Value>{
        let Value::Object(o)=source else{return None};
        if self.vm_is_proxy(source)||self.temporal_epoch_slots.contains_key(&o.0){return None};
        let h=self.heap.get(*o);
        let shape=self.heap.get_shape(h.shape_id)?;
        let index=shape.field_names.iter().position(|k|k==key)?;
        h.fields.get(index).cloned()
    }
    fn temporal_needs_numeric_bag_conversion(&self,source:&Value,names:&[&str])->bool{
        let Value::Object(o)=source else{return false};
        if self.vm_is_proxy(source)||self.temporal_epoch_slots.contains_key(&o.0){return false};
        let h=self.heap.get(*o);
        let Some(shape)=self.heap.get_shape(h.shape_id) else{return false};
        shape.field_names.iter().enumerate().any(|(i,key)|names.contains(&key.as_str()) &&
            h.fields.get(i).is_some_and(|v|match v{
                Value::Number(n)=>!n.is_finite(),
                Value::Float(n)=>!n.is_finite(),
                Value::Object(_)=>self.reflect_object(v) &&
                    crate::vm::helpers::bigint_digits(&self.heap,v).is_none(),
                _=>false,
            }))
    }
    fn temporal_start_relative_to_number(&mut self,module:&BytecodeModule,
        method:&str,receiver:Value,args:Vec<Value>)->Result<Option<BuiltinOutcome>,String>{
        let (kind,op)=match method.strip_prefix("Temporal.")
            .and_then(|s|s.rsplit_once('.')){Some(v)=>v,None=>return Ok(None)};
        if kind!="Duration" || !matches!(op,"compare"|"round"|"total"){
            return Ok(None);
        }
        let opt_index=if op=="compare"{2}else{0};
        let Some(options)=args.get(opt_index) else{return Ok(None)};
        let Some(relative)=self.temporal_direct_data_field(options,"relativeTo") else{return Ok(None)};
        if self.temporal_direct_data_field(&relative,"timeZone").is_some(){return Ok(None);}
        let keys=&["year","month","day","eraYear","hour","minute","second","millisecond","microsecond","nanosecond"];
        if !self.temporal_needs_numeric_bag_conversion(&relative,keys){return Ok(None);}
        let valid=if op=="round"{
            matches!(self.temporal_direct_data_field(options,"smallestUnit"),Some(Value::String(_)))
        }else if op=="total"{
            matches!(self.temporal_direct_data_field(options,"unit"),Some(Value::String(_)))
        }else{true};
        if !valid{return Ok(None);}
        let f=Value::BuiltinMethod{receiver:Box::new(Value::Null),
            method:"Temporal.PlainDateTime.from".into()};
        Ok(Some(self.reflect_callback(module,
            ReflectContinuation::TemporalRelativeTo{method:method.into(),receiver,args,option_index:opt_index},
            f,Value::Undefined,vec![relative])?))
    }
    /// The Temporal rounding increment is ToNumber followed by truncation,
    /// *not* an integer-only coercion. Keep the existing native validation,
    /// but accept fractions and guest ToPrimitive effects in the VM first.
    fn temporal_round_increment_start(&mut self,module:&BytecodeModule,
        method:&str,receiver:Value,args:Vec<Value>)->Result<Option<BuiltinOutcome>,String>{
        let Some((kind,op))=method.strip_prefix("Temporal.")
            .and_then(|s|s.rsplit_once('.'))else{return Ok(None)};
        if !matches!(kind,"PlainDate"|"PlainTime"|"PlainDateTime"|
            "PlainYearMonth"|"PlainMonthDay"|"ZonedDateTime"|"Duration") ||
            !matches!(op,"round"|"until"|"since"){
            return Ok(None);
        }
        let option_index=if matches!(op,"round"){0}else{1};
        let Some(option)=args.get(option_index) else{return Ok(None)};
        let Some(value)=self.temporal_direct_data_field(option,"roundingIncrement") else{
            return Ok(None);
        };
        let needs=match &value{
            Value::Number(n)=>n.is_finite()&&n.fract()!=0.0,
            Value::Float(n)=>n.is_finite()&&n.fract()!=0.0,
            Value::String(s)=>{
                let n=crate::runtime::number::string_to_number(s);
                n.is_finite()&&n.fract()!=0.0
            },
            v=>self.reflect_object(v)&&
                crate::vm::helpers::bigint_digits(&self.heap,v).is_none(),
        };
        if !needs{return Ok(None);}
        let Value::Object(o)=option else{return Ok(None)};
        if self.vm_is_proxy(option)||self.temporal_epoch_slots.contains_key(&o.0){
            return Ok(None);
        }
        let (shape_name,own_names,proto)={
            let obj=self.heap.get(*o);
            let Some(shape)=self.heap.get_shape(obj.shape_id)else{return Ok(None)};
            (shape.name.clone(),shape.field_names.clone(),
                crate::vm::helpers::proto_of(obj))
        };
        if !(shape_name=="Object" || shape_name.starts_with("shape+")) || own_names.len()>32 ||
            own_names.iter().any(|n|n.starts_with('«')||n=="__proto__"){
            return Ok(None);
        }
        let standard_proto=self.object_prototype();
        if proto!=Some(standard_proto){return Ok(None);}
        // Normalizing a snapshot could otherwise consume a getter late or
        // twice. Only admit own data fields, without getter/proxy execution.
        for key in ["roundingIncrement","largestUnit","roundingMode",
            "smallestUnit","relativeTo"]{
            let got=self.vm_get_prop_or_accessor(option.clone(),Value::String(key.into()))?;
            match got {
                crate::vm::ops_classes::PropOutcome::Getter(..)=>return Ok(None),
                crate::vm::ops_classes::PropOutcome::Value(v) if !own_names.iter().any(|n|n==key)
                    && !matches!(v,Value::Undefined)=>return Ok(None),
                _=>{},
            }
        }
        if self.reflect_object(&value){
            return Ok(Some(self.reflect_callback(module,
                ReflectContinuation::TemporalRoundIncrement{method:method.into(),receiver,args,option_index},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),
                    method:"«InstantRoundNumber»".into()},Value::Undefined,vec![value])?));
        }
        Ok(Some(self.temporal_round_increment_accept(
            module,method.into(),receiver,args,option_index,value)?))
    }
    fn temporal_round_increment_accept(&mut self,module:&BytecodeModule,
        method:String,receiver:Value,mut args:Vec<Value>,option_index:usize,
        value:Value)->Result<BuiltinOutcome,String>{
        if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
            return Err("TypeError: cannot convert BigInt to roundingIncrement".into());
        }
        let n=crate::runtime::coercion::primitive_to_number(&value)
            .ok_or("TypeError: roundingIncrement requires numeric primitive")??;
        if !n.is_finite(){
            return Err("RangeError: invalid roundingIncrement".into());
        }
        let Value::Object(o)=args[option_index].clone()else{
            return Err("InternalError: missing rounding options".into());
        };
        let fields={
            let obj=self.heap.get(o);
            let shape=self.heap.get_shape(obj.shape_id)
                .ok_or("InternalError: missing option shape")?;
            shape.field_names.iter().cloned().zip(obj.fields.clone())
                .collect::<Vec<_>>()
        };
        let next=self.vm_new_object()?;
        for (key,old) in fields{
            self.vm_set_prop(next.clone(),Value::String(key.clone().into()),
                if key=="roundingIncrement"{Value::Number(n.trunc())}else{old})?;
        }
        args[option_index]=next;
        self.call_builtin(module,&method,receiver,args)
    }

    /// Method-specific own-data enum option bridge. For ordinary data-only
    /// options, the ECMAScript ToString conversion is observable when the
    /// property's value is a user-defined object. Run it through the normal
    /// VM callback protocol, not an AST/reference interpreter. The generic
    /// fast path remains unmodified for fully primitive string options.
    fn temporal_enum_option_start(&mut self,module:&BytecodeModule,
        method:&str,receiver:Value,args:Vec<Value>)->Result<Option<BuiltinOutcome>,String>{
        let Some((kind,op))=method.strip_prefix("Temporal.")
            .and_then(|s|s.rsplit_once('.')) else{return Ok(None)};
        if !matches!(kind,"PlainDate"|"PlainTime"|"PlainDateTime"|
            "PlainYearMonth"|"PlainMonthDay"|"ZonedDateTime"|"Duration"){
            return Ok(None);
        }
        let (option_index,keys): (usize,&[&str])=match op{
            "toString"=>(0,&["calendarName","roundingMode","smallestUnit","offset","timeZoneName"]),
            "round"=>(0,&["largestUnit","roundingMode","smallestUnit"]),
            "total"=>(0,&["unit"]),
            "until"|"since"=>(1,&["largestUnit","roundingMode","smallestUnit"]),
            "add"|"subtract"=>(1,&["overflow"]),
            "from"=>(1,&["overflow"]),
            _=>return Ok(None),
        };
        let Some(Value::Object(o))=args.get(option_index) else{return Ok(None)};
        let opts=Value::Object(*o);
        if self.vm_is_proxy(&opts)||self.temporal_epoch_slots.contains_key(&o.0){
            return Ok(None);
        }
        // Fast rejection: ordinary Temporal calls whose enum options are
        // already strings never perform extra property traversal or allocation.
        if !keys.iter().any(|key|self.temporal_direct_data_field(&opts,key)
            .is_some_and(|v|!matches!(v,Value::Undefined|Value::String(_)|
                Value::Utf16String(_)|Value::Symbol(_)))){
            return Ok(None);
        }
        // Restrict rewriting to ordinary data bags with ordinary prototypes:
        // a getter, Proxy or inherited option needs its own callback-safe
        // Get continuation rather than cloning a snapshot.
        let (shape_name,own_names,proto)={
            let obj=self.heap.get(*o);
            let Some(shape)=self.heap.get_shape(obj.shape_id) else{return Ok(None)};
            (shape.name.clone(),shape.field_names.clone(),
                crate::vm::helpers::proto_of(obj))
        };
        if !(shape_name=="Object" || shape_name.starts_with("shape+")) || own_names.len()>32 ||
            own_names.iter().any(|k|k.starts_with('«')||k=="__proto__"){
            return Ok(None);
        }
        let standard_proto=self.object_prototype();
        if proto!=Some(standard_proto){return Ok(None);}
        // Validate data-only own fields and absence of inherited option
        // getters before performing any conversion.
        for key in keys {
            let got=self.vm_get_prop_or_accessor(opts.clone(),Value::String((*key).into()))?;
            match got{
                crate::vm::ops_classes::PropOutcome::Getter(..)=>return Ok(None),
                crate::vm::ops_classes::PropOutcome::Value(v)=>{
                    if !own_names.iter().any(|own|own==key) &&
                        !matches!(v,Value::Undefined){return Ok(None);}
                }
            }
        }
        for key in keys{
            let Some(value)=self.temporal_direct_data_field(&opts,key) else{continue};
            let needs=match &value{
                Value::Undefined|Value::String(_)|Value::Utf16String(_)|Value::Symbol(_)=>false,
                // BigInt is a primitive under ECMAScript ToString even
                // though the VM represents it with a rooted heap object.
                // For option strings ToString(1n) is "1" (then invalid unit
                // or mode => RangeError), not numeric ToNumber's TypeError.
                v if crate::vm::helpers::bigint_digits(&self.heap,v).is_some()=>true,
                _=>true,
            };
            if !needs{continue;}
            if self.reflect_object(&value) &&
                crate::vm::helpers::bigint_digits(&self.heap,&value).is_none(){
                return Ok(Some(self.reflect_callback(module,
                    ReflectContinuation::TemporalEnumOption{
                        method:method.into(),receiver,args,option_index,key:(*key).into()},
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),
                        method:"TemplateToString".into()},Value::Undefined,vec![value])?));
            }
            let text=self.temporal_option_string(value,key)?;
            return Ok(Some(self.temporal_enum_option_accept(
                module,method.into(),receiver,args,option_index,(*key).into(),
                Value::String(text.into()))?));
        }
        Ok(None)
    }
    fn temporal_enum_option_accept(&mut self,module:&BytecodeModule,
        method:String,receiver:Value,mut args:Vec<Value>,option_index:usize,
        key:String,text:Value)->Result<BuiltinOutcome,String>{
        if !matches!(text,Value::String(_)|Value::Utf16String(_)){
            return Err("TypeError: Temporal enum option requires string primitive".into());
        }
        let Value::Object(o)=args[option_index].clone() else{
            return Err("InternalError: invalid Temporal option bag".into());
        };
        let fields={
            let obj=self.heap.get(o);
            let shape=self.heap.get_shape(obj.shape_id)
                .ok_or("InternalError: missing Temporal option shape")?;
            shape.field_names.iter().cloned().zip(obj.fields.clone())
                .collect::<Vec<_>>()
        };
        let next=self.vm_new_object()?;
        for (name,old) in fields {
            self.vm_set_prop(next.clone(),Value::String(name.clone().into()),
                if name==key{text.clone()}else{old})?;
        }
        args[option_index]=next;
        self.call_builtin(module,&method,receiver,args)
    }

    fn temporal_start_plain_date_number(&mut self,module:&BytecodeModule,
        method:&str,receiver:Value,args:Vec<Value>)->Result<Option<BuiltinOutcome>,String>{
        let Some(arg)=args.first() else{return Ok(None)};
        let key=match method{
            "Temporal.PlainYearMonth.toPlainDate"=>"day",
            "Temporal.PlainMonthDay.toPlainDate"=>{
                if self.temporal_direct_data_field(arg,"year").is_some(){"year"}
                else {"eraYear"}
            },
            _=>return Ok(None),
        };
        let Some(value)=self.temporal_direct_data_field(arg,key) else{return Ok(None)};
        if key=="eraYear" && matches!(&value,Value::Number(n) if !n.is_finite()){
            return Err("RangeError: Temporal eraYear must be finite".into());
        }
        if key=="eraYear" && matches!(&value,Value::Float(n) if !n.is_finite()){
            return Err("RangeError: Temporal eraYear must be finite".into());
        }
        if !self.reflect_object(&value) || crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
            return Ok(None);
        }
        Ok(Some(self.reflect_callback(module,
            ReflectContinuation::TemporalPlainDateNumber{method:method.into(),receiver,args,key:key.into()},
            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()},
            Value::Undefined,vec![value])?))
    }

    fn temporal_needs_monthday_year_conversion(&self,source:&Value)->bool{
        let Value::Object(o)=source else{return false};
        if self.vm_is_proxy(source)||self.temporal_epoch_slots.contains_key(&o.0){return false};
        let obj=self.heap.get(*o);
        let Some(shape)=self.heap.get_shape(obj.shape_id) else{return false};
        shape.field_names.iter().position(|key|key=="year")
            .and_then(|i|obj.fields.get(i)).is_some_and(|v|match v{
                Value::Number(n)=>!n.is_finite(),
                Value::Float(n)=>!n.is_finite(),
                Value::Object(_)=>self.reflect_object(v) &&
                    crate::vm::helpers::bigint_digits(&self.heap,v).is_none(),
                _=>false,
            })
    }

    fn temporal_normalize_next(&mut self,module:&BytecodeModule,method:String,
        receiver:Value,args:Vec<Value>,mut index:usize)->Result<BuiltinOutcome,String>{
        let (kind,op)=method.strip_prefix("Temporal.").and_then(|s|s.rsplit_once('.'))
            .ok_or("InternalError: bad Temporal normalization method")?;
        let positions=if op=="compare"{2}else{1};
        let keys=if matches!(op,"add"|"subtract"){
            &["years","months","weeks","days","hours","minutes","seconds","milliseconds","microseconds","nanoseconds"][..]
        }else{
            &["year","month","day","eraYear","hour","minute","second","millisecond","microsecond","nanosecond"][..]
        };
        while index<positions && index<args.len(){
            if self.temporal_has_numeric_object_field(&args[index],keys)
                || (!matches!(op,"add"|"subtract") &&
                    self.temporal_has_leap_second_bag(&args[index]))
                || (kind=="PlainMonthDay" && op=="equals" &&
                    self.temporal_needs_monthday_year_conversion(&args[index])){
                let source=args[index].clone();
                let target=if matches!(op,"add"|"subtract"){
                    "Duration".to_string()
                }else if matches!(op,"toPlainDateTime"|"withPlainTime"){
                    "PlainTime".to_string()
                }else{kind.to_owned()};
                return self.reflect_callback(module,
                    ReflectContinuation::TemporalNormalize{method,receiver,args,index},
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),
                        method:format!("Temporal.{target}.from")},
                    Value::Undefined,vec![source]);
            }
            index+=1;
        }
        self.call_builtin(module,&method,receiver,args)
    }

    pub(crate) fn temporal_construct_guest(&mut self,module:&BytecodeModule,name:&str,argv:Vec<Value>)->Result<BuiltinOutcome,String>{
        if matches!(name,"PlainDate"|"PlainMonthDay"|"PlainYearMonth"|"PlainTime"|"PlainDateTime"|"Duration"){
            return self.temporal_ctor_numeric_next(module,name,argv,0);
        }
        if matches!(name,"Instant"|"ZonedDateTime") && argv.first().is_some_and(|v|self.reflect_object(v)){
            let mut args=Vec::with_capacity(argv.len()+1);
            args.push(Value::Undefined);args.extend(argv);
            return self.reflect_key_lookup(module,format!("TemporalEpoch:{name}"),args,0);
        }
        Ok(BuiltinOutcome::Direct(self.temporal_construct(name,&argv)?))
    }
    /// Generic Array.prototype.splice: every guest Get/Has/Set/Delete,
    /// constructor, species, and coercion is an existing VM continuation.
    fn splice_start(&mut self,module:&BytecodeModule,receiver:Value,args:Vec<Value>)->Result<BuiltinOutcome,String>{
        let target=match receiver{
            Value::Null|Value::Undefined=>return Err("TypeError: Array.splice receiver is nullish".into()),
            v if self.reflect_object(&v)=>v,
            v=>self.vm_wrap_primitive(v)?,
        };
        let state=SpliceState{target:target.clone(),args,result:Value::Undefined,
            source:Value::Undefined,constructor:Value::Undefined,stage:SpliceStage::Length,
            numeric_target:0,len:0,start:0,delete:0,insert:0,total:0,cursor:0,from:0,to:0};
        self.splice_op(module,state,SpliceStage::Length,"Reflect.get",
            vec![target,Value::String("length".into())])
    }
    fn splice_op(&mut self,module:&BytecodeModule,mut state:SpliceState,stage:SpliceStage,
            method:&str,args:Vec<Value>)->Result<BuiltinOutcome,String>{
        state.stage=stage;
        self.reflect_suboperation(module,ReflectContinuation::Splice(state),method,args)
    }
    fn splice_index(i:usize)->Value{Value::String(i.to_string().into())}
    fn splice_is_array(&self,v:&Value)->Result<bool,String>{
        let mut current=v.clone();
        for _ in 0..256{
            let Value::Object(o)=current else{return Ok(false);};
            if !self.vm_is_proxy(&Value::Object(o)){
                return Ok(crate::vm::helpers::is_array(&self.heap,o));
            }
            let h=heap_get(&self.heap,o)?;
            if !self.reflect_object(h.fields.get(1).unwrap_or(&Value::Null)){
                return Err("TypeError: revoked proxy in ArraySpeciesCreate".into());
            }
            current=h.fields.first().cloned().unwrap_or(Value::Null);
        }
        Err("RangeError: proxy depth in ArraySpeciesCreate".into())
    }
    fn splice_number_begin(&mut self,module:&BytecodeModule,mut state:SpliceState,
            target:u8,v:Value)->Result<BuiltinOutcome,String>{
        state.numeric_target=target;
        if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){
            return Err("TypeError: Cannot convert BigInt to Number".into());
        }
        if self.reflect_object(&v){
            state.source=v;
            return self.splice_number_lookup(module,state,0);
        }
        self.splice_number_done(module,state,v)
    }
    fn splice_number_lookup(&mut self,module:&BytecodeModule,state:SpliceState,
            step:u8)->Result<BuiltinOutcome,String>{
        if step>=3{return Err("TypeError: Cannot convert object to primitive value".into());}
        let key=match step{
            0=>Value::Symbol(crate::runtime::symbol::well_known_symbol("toPrimitive").ok_or("missing @@toPrimitive")?),
            1=>Value::String("valueOf".into()),
            _=>Value::String("toString".into()),
        };
        let obj=state.source.clone();
        self.splice_op(module,state,SpliceStage::NumericLookup(step),"Reflect.get",vec![obj,key])
    }
    fn splice_number_method(&mut self,module:&BytecodeModule,state:SpliceState,
            step:u8,method:Value)->Result<BuiltinOutcome,String>{
        if !self.reflect_callable(&method){
            if step==0&&!matches!(method,Value::Null|Value::Undefined){
                return Err("TypeError: @@toPrimitive is not callable".into());
            }
            return self.splice_number_lookup(module,state,step+1);
        }
        let obj=state.source.clone();
        let args=if step==0{vec![Value::String("number".into())]}else{vec![]};
        let mut state=state;
        state.stage=SpliceStage::NumericCall(step);
        self.reflect_callback(module,ReflectContinuation::Splice(state),method,obj,args)
    }
    fn splice_number_done(&mut self,module:&BytecodeModule,state:SpliceState,v:Value)->Result<BuiltinOutcome,String>{
        if self.reflect_object(&v){return Err("TypeError: Cannot convert object to primitive value".into());}
        if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){
            return Err("TypeError: Cannot convert BigInt to Number".into());
        }
        let n=crate::runtime::coercion::primitive_to_number(&v)
            .ok_or("TypeError: splice numeric conversion requires a primitive")??;
        self.splice_numeric_value(module,state,n)
    }
    fn splice_numeric_value(&mut self,module:&BytecodeModule,mut state:SpliceState,n:f64)->Result<BuiltinOutcome,String>{
        match state.numeric_target{
            0=>{
                state.len=if n.is_nan()||n<=0.0{0}else{n.trunc().min(9_007_199_254_740_991.0) as usize};
                if state.args.is_empty(){state.start=0;state.delete=0;self.splice_species_begin(module,state)}
                else{let arg=state.args[0].clone();self.splice_number_begin(module,state,1,arg)}
            }
            1=>{
                let relative=if n.is_nan(){0.0}else{n.trunc()};
                state.start=if relative<0.0{
                    (state.len as f64+relative).max(0.0) as usize
                }else{relative.min(state.len as f64) as usize};
                if state.args.len()<=1{
                    state.delete=state.len.saturating_sub(state.start);
                    self.splice_species_begin(module,state)
                }else{let arg=state.args[1].clone();self.splice_number_begin(module,state,2,arg)}
            }
            2=>{
                state.delete=crate::runtime::collections::splice_delete_count(
                    state.len,state.start,state.args.len(),n);
                self.splice_species_begin(module,state)
            }
            _=>Err("InternalError: invalid splice numeric stage".into()),
        }
    }
    fn splice_species_begin(&mut self,module:&BytecodeModule,mut state:SpliceState)->Result<BuiltinOutcome,String>{
        state.insert=state.args.len().saturating_sub(2);
        state.total=state.len.checked_sub(state.delete).and_then(|x|x.checked_add(state.insert))
            .filter(|n|*n<=9_007_199_254_740_991)
            .ok_or("TypeError: Array.splice length exceeds maximum safe integer")?;
        // Host-wide memory safety cap remains a clean refusal, not a silent
        // sparse-array miscompilation. The generic algorithm stays resumable.
        let moves=if state.delete==state.insert{0}else{state.len.saturating_sub(state.start+state.delete)};
        let tail=state.delete.saturating_sub(state.insert);
        if state.delete.saturating_add(moves).saturating_add(tail).saturating_add(state.insert)>4_194_304{
            return Err("RangeError: Array.splice generic allocation safety limit".into());
        }
        if !self.splice_is_array(&state.target)?{return self.splice_result_default(module,state);}
        let target=state.target.clone();
        self.splice_op(module,state,SpliceStage::Constructor,"Reflect.get",
            vec![target,Value::String("constructor".into())])
    }
    fn splice_result_default(&mut self,module:&BytecodeModule,mut state:SpliceState)->Result<BuiltinOutcome,String>{
        state.result=self.vm_new_array_holes(state.delete as i64)?;
        self.splice_removed_next(module,state)
    }
    fn splice_result_custom(&mut self,module:&BytecodeModule,state:SpliceState,ctor:Value)->Result<BuiltinOutcome,String>{
        if !crate::vm::ops_classes::is_constructible_value(&self.heap,&ctor){
            return Err("TypeError: Array.splice species is not a constructor".into());
        }
        let args=self.vm_array_from_values(vec![Value::Number(state.delete as f64)])?;
        self.splice_op(module,state,SpliceStage::Constructed,"Reflect.construct",vec![ctor,args])
    }
    fn splice_removed_next(&mut self,module:&BytecodeModule,state:SpliceState)->Result<BuiltinOutcome,String>{
        if state.cursor>=state.delete{
            let result=state.result.clone();
            let delete=Value::Number(state.delete as f64);
            return self.splice_op(module,state,SpliceStage::RemovedLength,"Reflect.set",
                vec![result,Value::String("length".into()),delete]);
        }
        let target=state.target.clone();
        let key=Self::splice_index(state.start+state.cursor);
        self.splice_op(module,state,SpliceStage::RemovedHas,"Reflect.has",vec![target,key])
    }
    fn splice_move_next(&mut self,module:&BytecodeModule,mut state:SpliceState)->Result<BuiltinOutcome,String>{
        let moves=state.len.saturating_sub(state.start+state.delete);
        if state.cursor>=moves||state.delete==state.insert{
            state.cursor=0;
            return if state.insert<state.delete{self.splice_tail_next(module,state)}
                else{self.splice_insert_next(module,state)};
        }
        let (from,to)=crate::runtime::collections::splice_move_pair(
            state.len,state.start,state.delete,state.insert,state.cursor)
            .ok_or("InternalError: splice move planner")?;
        state.from=from;state.to=to;
        let target=state.target.clone();
        self.splice_op(module,state,SpliceStage::MoveHas,"Reflect.has",
            vec![target,Self::splice_index(from)])
    }
    fn splice_tail_next(&mut self,module:&BytecodeModule,state:SpliceState)->Result<BuiltinOutcome,String>{
        let count=state.len.saturating_sub(state.total);
        if state.cursor>=count{
            let mut state=state;state.cursor=0;
            return self.splice_insert_next(module,state);
        }
        let target=state.target.clone();
        let key=Self::splice_index(state.len-1-state.cursor);
        self.splice_op(module,state,SpliceStage::TailDelete,"Reflect.deleteProperty",vec![target,key])
    }
    fn splice_insert_next(&mut self,module:&BytecodeModule,state:SpliceState)->Result<BuiltinOutcome,String>{
        if state.cursor>=state.insert{
            let target=state.target.clone();
            let total=Value::Number(state.total as f64);
            return self.splice_op(module,state,SpliceStage::FinalLength,"Reflect.set",
                vec![target,Value::String("length".into()),total]);
        }
        let target=state.target.clone();
        let key=Self::splice_index(state.start+state.cursor);
        let value=state.args[state.cursor+2].clone();
        self.splice_op(module,state,SpliceStage::InsertSet,"Reflect.set",vec![target,key,value])
    }
    fn splice_success(v:&Value)->Result<(),String>{
        if *v!=Value::Bool(true){Err("TypeError: Array.splice guest property mutation rejected".into())}
        else{Ok(())}
    }
    fn splice_resume(&mut self,module:&BytecodeModule,mut state:SpliceState,v:Value)->Result<BuiltinOutcome,String>{
        match state.stage{
            SpliceStage::Length=>self.splice_number_begin(module,state,0,v),
            SpliceStage::Start=>self.splice_number_begin(module,state,1,v),
            SpliceStage::Delete=>self.splice_number_begin(module,state,2,v),
            SpliceStage::NumericLookup(step)=>self.splice_number_method(module,state,step,v),
            SpliceStage::NumericCall(step)=>{
                if self.reflect_object(&v){
                    if step==0{return Err("TypeError: @@toPrimitive returned an object".into());}
                    self.splice_number_lookup(module,state,step+1)
                }else{self.splice_number_done(module,state,v)}
            }
            SpliceStage::Constructor=>{
                if matches!(v,Value::Undefined){return self.splice_result_default(module,state);}
                if !self.reflect_object(&v){return Err("TypeError: Array.splice constructor is not an object".into());}
                state.constructor=v.clone();
                let species=Value::Symbol(crate::runtime::symbol::well_known_symbol("species")
                    .ok_or("missing @@species")?);
                self.splice_op(module,state,SpliceStage::Species,"Reflect.get",vec![v,species])
            }
            SpliceStage::Species=>{
                if matches!(v,Value::Null|Value::Undefined){self.splice_result_default(module,state)}
                else{self.splice_result_custom(module,state,v)}
            }
            SpliceStage::Constructed=>{
                if !self.reflect_object(&v){return Err("TypeError: Array.splice species constructor returned non-object".into());}
                state.result=v;
                self.splice_removed_next(module,state)
            }
            SpliceStage::RemovedHas=>{
                if v==Value::Bool(true){
                    let target=state.target.clone();
                    let key=Self::splice_index(state.start+state.cursor);
                    self.splice_op(module,state,SpliceStage::RemovedGet,"Reflect.get",vec![target,key])
                }else{state.cursor+=1;self.splice_removed_next(module,state)}
            }
            SpliceStage::RemovedGet=>{
                use crate::runtime::object::PropertyDesc;
                let descriptor=PropertyDesc{value:Some(v),writable:Some(true),enumerable:Some(true),
                    configurable:Some(true),..Default::default()};
                let desc=self.normalized_descriptor_object(&descriptor)?;
                let result=state.result.clone();
                let key=Self::splice_index(state.cursor);
                self.splice_op(module,state,SpliceStage::RemovedDefine,"Reflect.defineProperty",
                    vec![result,key,desc])
            }
            SpliceStage::RemovedDefine=>{
                Self::splice_success(&v)?;
                state.cursor+=1;self.splice_removed_next(module,state)
            }
            SpliceStage::RemovedLength=>{
                Self::splice_success(&v)?;
                state.cursor=0;
                self.splice_move_next(module,state)
            }
            SpliceStage::MoveHas=>{
                let target=state.target.clone();
                if v==Value::Bool(true){
                    let key=Self::splice_index(state.from);
                    self.splice_op(module,state,SpliceStage::MoveGet,"Reflect.get",vec![target,key])
                }else{
                    let key=Self::splice_index(state.to);
                    self.splice_op(module,state,SpliceStage::MoveDelete,"Reflect.deleteProperty",vec![target,key])
                }
            }
            SpliceStage::MoveGet=>{
                let target=state.target.clone();let key=Self::splice_index(state.to);
                self.splice_op(module,state,SpliceStage::MoveSet,"Reflect.set",vec![target,key,v])
            }
            SpliceStage::MoveSet|SpliceStage::MoveDelete=>{
                Self::splice_success(&v)?;
                state.cursor+=1;self.splice_move_next(module,state)
            }
            SpliceStage::TailDelete=>{
                Self::splice_success(&v)?;
                state.cursor+=1;self.splice_tail_next(module,state)
            }
            SpliceStage::InsertSet=>{
                Self::splice_success(&v)?;
                state.cursor+=1;self.splice_insert_next(module,state)
            }
            SpliceStage::FinalLength=>{
                Self::splice_success(&v)?;
                Ok(BuiltinOutcome::Direct(state.result))
            }
        }
    }
    pub(crate) fn vm_needs_array_length_conversion(&self,target:&Value,key:&Value,value:&Value)->bool{
        if !matches!(value,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}){return false;}
        let Value::Object(o)=target else{return false;};
        // IntegerIndexedElementSet converts the value (ToNumber/ToBigInt --
        // which may run arbitrary guest code, including a RAB resize) BEFORE
        // the index bounds check, and it performs that conversion even when
        // the write is ultimately out of bounds. An object value written to a
        // TypedArray element therefore needs the observable `Reflect.set`
        // continuation, not the synchronous element writer (which would have
        // to refuse: "element requires observable coercion").
        if crate::vm::helpers::shape_name_of(&self.heap,*o)
            .is_some_and(|sn|crate::vm::helpers::is_typed_array_name(&sn)){
            // The key arrives either as a PropKey::Index (a literal or
            // integer-valued computed index) or as the canonical string form
            // of an array index; both are element keys, everything else is an
            // ordinary named write.
            let element_key=match crate::vm::helpers::prop_key(key){
                Ok(crate::vm::helpers::PropKey::Index(i))=>i>=0,
                Ok(crate::vm::helpers::PropKey::Name(n))=>{
                    crate::runtime::property_key::canonical_numeric_index(&n).is_some()
                }
                _=>false,
            };
            return element_key && self.reflect_object(value);
        }
        if !crate::vm::helpers::is_array(&self.heap,*o){return false;}
        matches!(crate::vm::helpers::prop_key(key),Ok(crate::vm::helpers::PropKey::Name(n)) if n=="length") && self.reflect_object(value)
    }
    fn vm_array_of_resume(&mut self,module:&BytecodeModule,
        items:Vec<Value>,mut result:Value,mut index:usize,phase:u8,value:Value)
        ->Result<BuiltinOutcome,String>{
        if phase==0{
            if !self.reflect_object(&value){
                return Err("TypeError: Array.of constructor returned a non-object".into());
            }
            result=value;
        }else if phase==1{
            if value!=Value::Bool(true){
                return Err("TypeError: Array.of cannot define element".into());
            }
            index+=1;
        }else if phase==2{
            if value!=Value::Bool(true){
                return Err("TypeError: Array.of cannot set length".into());
            }
            return Ok(BuiltinOutcome::Direct(result));
        }else{return Err("InternalError: invalid Array.of continuation stage".into());}
        if index==items.len(){
            let len=Value::Number(items.len() as f64);
            return self.reflect_suboperation(module,
                ReflectContinuation::ArrayOf{items,result:result.clone(),index,phase:2},
                "Reflect.set",vec![result,Value::String("length".into()),len]);
        }
        let desc=self.vm_new_object()?;
        for (k,v) in [
            ("value",items[index].clone()),
            ("writable",Value::Bool(true)),
            ("enumerable",Value::Bool(true)),
            ("configurable",Value::Bool(true)),
        ]{
            self.vm_set_prop(desc.clone(),Value::String(k.into()),v)?;
        }
        self.reflect_suboperation(module,
            ReflectContinuation::ArrayOf{items,result:result.clone(),index,phase:1},
            "Reflect.defineProperty",vec![result,Value::String(index.to_string().into()),desc])
    }

    pub(crate) fn reflect_object(&self,v:&Value)->bool{
        matches!(v,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})&&crate::vm::helpers::bigint_digits(&self.heap,v).is_none()
    }
    pub(crate) fn reflect_callable(&self,v:&Value)->bool{
        matches!(v,Value::Closure{..}) ||
        matches!(v,Value::Object(o) if crate::vm::helpers::is_closure(&self.heap,*o)||crate::vm::helpers::has_bound_function_fields(&self.heap,*o)||crate::vm::helpers::is_class(&self.heap,*o)||crate::vm::helpers::is_proxy_revoker(&self.heap,*o)||crate::vm::helpers::is_proxy_callable(&self.heap,*o)) ||
        matches!(v,Value::BuiltinMethod{method,..} if crate::vm::ops_objects::builtin_fn_name(method).is_some())
    }
    pub(crate) fn reflect_callback(&mut self,module:&BytecodeModule,state:ReflectContinuation,f:Value,recv:Value,argv:Vec<Value>)->Result<BuiltinOutcome,String>{
        let caller=self.frames.len().checked_sub(1).ok_or("missing Reflect caller")?;
        if self.frames[caller].pending_reflect.len()>=128{return Err("RangeError: internal method nesting limit".into());}
        self.frames[caller].pending_reflect.push(state);
        match self.call_function_value(module,f,recv,argv){
            Ok(BuiltinOutcome::Pushed)=>Ok(BuiltinOutcome::Pushed),
            Ok(BuiltinOutcome::Direct(v))=>{
                let state=self.frames.get_mut(caller).and_then(|fr|fr.pending_reflect.pop()).ok_or("missing Reflect callback state")?;
                self.resume_reflect(module,state,v)
            }
            other=>{
                if let Some(fr)=self.frames.get_mut(caller){fr.pending_reflect.pop();}
                other
            }
        }
    }
    /// StringListFromIterable for guest iterator objects and generators.
    /// Never calls guest next/@@iterator synchronously inside a native
    /// frame: every effect is a rooted Reflect.get or VM call continuation.
    fn intl_list_guest_start(&mut self,module:&BytecodeModule,method:&str,
        receiver:Value,source:Value)->Result<BuiltinOutcome,String>{
        if !matches!(&receiver,Value::Object(o)
            if self.intl_shape_name(*o).as_deref()==Some("Intl.ListFormat")){
            return Err("TypeError: ListFormat method called on incompatible receiver".into());
        }
        let state=IntlListGuestState{
            method:method.into(),receiver,source:source.clone(),
            iterator:Value::Undefined,next:Value::Undefined,
            result:Value::Undefined,elements:Vec::new(),
        };
        let iter=crate::runtime::symbol::well_known_symbol("iterator")
            .ok_or("InternalError: missing Symbol.iterator")?;
        self.reflect_suboperation(module,ReflectContinuation::IntlListGuest{state,phase:0},
            "Reflect.get",vec![source,Value::Symbol(iter)])
    }
    fn intl_list_guest_resume(&mut self,module:&BytecodeModule,
        mut state:IntlListGuestState,phase:u8,value:Value)
        ->Result<BuiltinOutcome,String>{
        let next=|self_:&mut Self,state:IntlListGuestState|{
            self_.reflect_callback(module,
                ReflectContinuation::IntlListGuest{state:state.clone(),phase:3},
                state.next.clone(),state.iterator.clone(),vec![])
        };
        match phase{
            0=>{
                if !self.reflect_callable(&value){
                    return Err("TypeError: ListFormat input has no callable @@iterator".into());
                }
                self.reflect_callback(module,ReflectContinuation::IntlListGuest{state:state.clone(),phase:1},
                    value,state.source,vec![])
            },
            1=>{
                if !self.reflect_object(&value){
                    return Err("TypeError: iterator method did not return an object".into());
                }
                state.iterator=value.clone();
                self.reflect_suboperation(module,ReflectContinuation::IntlListGuest{state,phase:2},
                    "Reflect.get",vec![value,Value::String("next".into())])
            },
            2=>{
                if !self.reflect_callable(&value){
                    return Err("TypeError: iterator next is not callable".into());
                }
                state.next=value;next(self,state)
            },
            3=>{
                if !self.reflect_object(&value){
                    return Err("TypeError: iterator result is not an object".into());
                }
                state.result=value.clone();
                self.reflect_suboperation(module,ReflectContinuation::IntlListGuest{state,phase:4},
                    "Reflect.get",vec![value,Value::String("done".into())])
            },
            4=>{
                if crate::vm::helpers::to_boolean_heap(&self.heap,&value){
                    let array=self.make_array_value(state.elements);
                    return Ok(BuiltinOutcome::Direct(self.intl_list_method(
                        &state.method,state.receiver,&[array])?));
                }
                let result=state.result.clone();
                self.reflect_suboperation(module,ReflectContinuation::IntlListGuest{state,phase:5},
                    "Reflect.get",vec![result,Value::String("value".into())])
            },
            5=>{
                if !matches!(value,Value::String(_)|Value::Utf16String(_)){
                    return Err("TypeError: ListFormat iterable element must be String".into());
                }
                if state.elements.len()>=crate::vm::intl_support::ARRAY_ELEM_CAP{
                    return Err("RangeError: ListFormat iterable size limit".into());
                }
                state.elements.push(value);
                next(self,state)
            },
            _=>Err("InternalError: invalid ListFormat iterator continuation".into()),
        }
    }

    pub(crate) fn vm_is_proxy(&self,v:&Value)->bool{
        matches!(v,Value::Object(o) if heap_get(&self.heap,*o).ok().is_some_and(|h|h.flags&crate::runtime::object::PROXY_INSTANCE!=0))
    }
    pub(crate) fn reflect_suboperation(&mut self,module:&BytecodeModule,state:ReflectContinuation,method:&str,args:Vec<Value>)->Result<BuiltinOutcome,String>{
        let caller=self.frames.len().checked_sub(1).ok_or("missing Reflect caller")?;
        if self.frames[caller].pending_reflect.len()>=128{return Err("RangeError: internal method nesting limit".into());}
        self.frames[caller].pending_reflect.push(state);
        match self.vm_reflect_call(module,method,&args){
            Ok(BuiltinOutcome::Pushed)=>Ok(BuiltinOutcome::Pushed),
            Ok(BuiltinOutcome::Direct(v))=>{
                let state=self.frames.get_mut(caller).and_then(|fr|fr.pending_reflect.pop()).ok_or("missing internal method state")?;
                self.resume_reflect(module,state,v)
            }
            other=>{
                if let Some(fr)=self.frames.get_mut(caller){fr.pending_reflect.pop();}
                other
            }
        }
    }
    pub(crate) fn vm_call_proxy(&mut self,module:&BytecodeModule,o:crate::runtime::value::ObjectRef,receiver:Value,args:Vec<Value>)->Result<BuiltinOutcome,String>{
        let h=heap_get(&self.heap,o)?;
        if !crate::runtime::object::is_proxy_callable(h){return Err("TypeError: proxy is not callable".into());}
        let target=h.fields.first().cloned().unwrap_or(Value::Null);
        let handler=h.fields.get(1).cloned().unwrap_or(Value::Null);
        if !self.reflect_object(&handler){return Err("TypeError: revoked proxy".into());}
        let state=ProxyCallState{target,handler:handler.clone(),receiver,args};
        self.reflect_suboperation(module,ReflectContinuation::ProxyCallLookup(state),"Reflect.get",vec![handler,Value::String("apply".into())])
    }
    fn proxy_call_lookup(&mut self,module:&BytecodeModule,state:ProxyCallState,v:Value)->Result<BuiltinOutcome,String>{
        if matches!(v,Value::Null|Value::Undefined){return self.reflect_callback(module,ReflectContinuation::ProxyCallDone,state.target,state.receiver,state.args);}
        if !self.reflect_callable(&v){return Err("TypeError: proxy apply trap is not callable".into());}
        let args=self.vm_array_from_values(state.args)?;
        self.reflect_callback(module,ReflectContinuation::ProxyCallDone,v,state.handler,vec![state.target,state.receiver,args])
    }
    fn vm_proxy_construct(&mut self,module:&BytecodeModule,proxy:Value,nt:Value,args:Vec<Value>)->Result<BuiltinOutcome,String>{
        let Value::Object(o)=proxy else{return Err("invalid proxy".into());};
        let h=heap_get(&self.heap,o)?;
        if !crate::runtime::object::is_proxy_constructible(h){return Err("TypeError: proxy is not a constructor".into());}
        let target=h.fields.first().cloned().unwrap_or(Value::Null);
        let handler=h.fields.get(1).cloned().unwrap_or(Value::Null);
        if !self.reflect_object(&handler){return Err("TypeError: revoked proxy".into());}
        let state=ProxyCallState{target,handler:handler.clone(),receiver:nt,args};
        self.reflect_suboperation(module,ReflectContinuation::ProxyConstructLookup(state),"Reflect.get",vec![handler,Value::String("construct".into())])
    }
    fn proxy_construct_lookup(&mut self,module:&BytecodeModule,state:ProxyCallState,v:Value)->Result<BuiltinOutcome,String>{
        if matches!(v,Value::Null|Value::Undefined){
            // Bound recursive forwarding before re-entering the internal method.
            let caller=self.frames.len().checked_sub(1).ok_or("missing constructor caller")?;
            if self.frames[caller].pending_reflect.len()>=128{return Err("RangeError: constructor nesting limit".into());}
            self.frames[caller].pending_reflect.push(ReflectContinuation::ProxyCallDone);
            let outcome=self.vm_construct_value(module,state.target,state.receiver,state.args);
            match outcome{
                Ok(BuiltinOutcome::Pushed)=>return Ok(BuiltinOutcome::Pushed),
                other=>{self.frames[caller].pending_reflect.pop();return other;}
            }
        }
        if !self.reflect_callable(&v){return Err("TypeError: construct trap is not callable".into());}
        let args=self.vm_array_from_values(state.args)?;
        self.reflect_callback(module,ReflectContinuation::ProxyConstructDone,v,state.handler,vec![state.target,args,state.receiver])
    }
    fn construct_with_prototype(&mut self,module:&BytecodeModule,target:Value,nt:Value,args:Vec<Value>,proto:Value)->Result<BuiltinOutcome,String>{
        // A class target keeps its «ctor» frame relationship (so `super()`
        // inside the body still resolves the home class) and only swaps the
        // instance's prototype and the `new.target` binding.
        if matches!(&target,Value::Object(o) if crate::vm::helpers::is_class(&self.heap,*o)){
            self.prepare_class_call_nt(module,target,args,nt,proto)?;
            return Ok(BuiltinOutcome::Pushed);
        }
        let instance=self.vm_new_object()?;
        if matches!(proto,Value::Object(_))&&self.reflect_object(&proto){self.vm_set_proto(instance.clone(),proto)?;}
        self.prepare_call(module,target,instance.clone(),Some(instance),args)?;
        self.frames.last_mut().ok_or("missing constructor frame")?.new_target_override=Some(nt);
        Ok(BuiltinOutcome::Pushed)
    }
    fn proxy_integrity_start(&mut self,module:&BytecodeModule,target:Value,op:&str)->Result<BuiltinOutcome,String>{
        let test=matches!(op,"Object.isSealed"|"Object.isFrozen");
        let frozen=matches!(op,"Object.isFrozen"|"Object.freeze");
        let state=ProxyIntegrityState{target:target.clone(),keys:vec![],index:0,frozen,test};
        let (method,stage)=if test{("Reflect.isExtensible",ProxyIntegrityStage::Extensible)}
            else{("Reflect.preventExtensions",ProxyIntegrityStage::Prevented)};
        self.reflect_suboperation(module,ReflectContinuation::ProxyIntegrity{state,stage},method,vec![target])
    }
    fn proxy_integrity_next(&mut self,module:&BytecodeModule,state:ProxyIntegrityState)->Result<BuiltinOutcome,String>{
        if state.index>=state.keys.len(){
            return Ok(BuiltinOutcome::Direct(if state.test{Value::Bool(true)}else{state.target}));
        }
        if state.test||state.frozen{
            let args=vec![state.target.clone(),state.keys[state.index].clone()];
            self.reflect_suboperation(module,ReflectContinuation::ProxyIntegrity{state,stage:ProxyIntegrityStage::Descriptor},"Reflect.getOwnPropertyDescriptor",args)
        }else{
            self.proxy_integrity_define(module,state,false)
        }
    }
    fn proxy_integrity_define(&mut self,module:&BytecodeModule,state:ProxyIntegrityState,data:bool)->Result<BuiltinOutcome,String>{
        let d=crate::runtime::object::PropertyDesc{configurable:Some(false),writable:if data{Some(false)}else{None},..Default::default()};
        let descriptor=self.normalized_descriptor_object(&d)?;
        let args=vec![state.target.clone(),state.keys[state.index].clone(),descriptor];
        self.reflect_suboperation(module,ReflectContinuation::ProxyIntegrity{state,stage:ProxyIntegrityStage::Defined},"Reflect.defineProperty",args)
    }
    fn proxy_integrity_resume(&mut self,module:&BytecodeModule,mut state:ProxyIntegrityState,stage:ProxyIntegrityStage,v:Value)->Result<BuiltinOutcome,String>{
        use ProxyIntegrityStage::*;
        match stage{
            Extensible|Prevented=>{
                if matches!(stage,Extensible)&&v==Value::Bool(true){return Ok(BuiltinOutcome::Direct(Value::Bool(false)));}
                if matches!(stage,Prevented)&&v!=Value::Bool(true){return Err("TypeError: proxy rejected integrity operation".into());}
                let target=state.target.clone();
                self.reflect_suboperation(module,ReflectContinuation::ProxyIntegrity{state,stage:Keys},"Reflect.ownKeys",vec![target])
            }
            Keys=>{
                state.keys=self.proxy_key_list(v)?;
                self.proxy_integrity_next(module,state)
            }
            Descriptor=>{
                let Some(d)=self.read_normalized_descriptor(v)?else{
                    state.index+=1;return self.proxy_integrity_next(module,state);
                };
                if state.test{
                    if d.configurable==Some(true)||(state.frozen&&d.data()&&d.writable==Some(true)){
                        return Ok(BuiltinOutcome::Direct(Value::Bool(false)));
                    }
                    state.index+=1;self.proxy_integrity_next(module,state)
                }else{
                    self.proxy_integrity_define(module,state,d.data())
                }
            }
            Defined=>{
                if v!=Value::Bool(true){return Err("TypeError: proxy rejected integrity descriptor".into());}
                state.index+=1;self.proxy_integrity_next(module,state)
            }
        }
    }
    fn vm_proxy_own_keys(&mut self,module:&BytecodeModule,proxy:Value)->Result<BuiltinOutcome,String>{
        let Value::Object(o)=proxy else{return Err("invalid proxy".into());};
        let h=heap_get(&self.heap,o)?;
        let target=h.fields.first().cloned().unwrap_or(Value::Undefined);
        let handler=h.fields.get(1).cloned().unwrap_or(Value::Undefined);
        if !self.reflect_object(&handler){return Err("TypeError: revoked proxy".into());}
        let state=ProxyKeysState{target,handler:handler.clone(),keys:vec![],target_keys:vec![],index:0,extensible:false,unique:Default::default(),missing_protected:false};
        self.reflect_suboperation(module,ReflectContinuation::ProxyKeys{state,stage:ProxyKeysStage::Lookup},"Reflect.get",vec![handler,Value::String("ownKeys".into())])
    }
    fn proxy_key_list(&self,v:Value)->Result<Vec<Value>,String>{
        let Value::Object(o)=v else{return Err("invalid internal ownKeys list".into());};
        Ok(heap_get(&self.heap,o)?.fields.clone())
    }
    fn proxy_keys_validate_start(&mut self,module:&BytecodeModule,target:Value,keys:Vec<Value>)->Result<BuiltinOutcome,String>{
        // CreateListFromArrayLike has completed. Duplicate checks precede
        // every target internal-method query.
        let mut unique=std::collections::HashSet::with_capacity(keys.len());
        for key in &keys{
            if !unique.insert(ProxyKeyIdentity::of(key)?){return Err("TypeError: duplicate proxy ownKeys entry".into());}
        }
        let state=ProxyKeysState{target:target.clone(),handler:Value::Undefined,keys,target_keys:vec![],index:0,extensible:false,unique,missing_protected:false};
        self.reflect_suboperation(module,ReflectContinuation::ProxyKeys{state,stage:ProxyKeysStage::Extensible},"Reflect.isExtensible",vec![target])
    }
    fn proxy_keys_check_descriptor(&mut self,state:&mut ProxyKeysState,d:Value)->Result<(),String>{
        let protected=self.read_normalized_descriptor(d)?.is_some_and(|d|d.configurable==Some(false));
        if protected&&!state.unique.contains(&ProxyKeyIdentity::of(&state.target_keys[state.index])?){state.missing_protected=true;}
        Ok(())
    }
    fn proxy_keys_check_next(&mut self,module:&BytecodeModule,mut state:ProxyKeysState)->Result<BuiltinOutcome,String>{
        while state.index<state.target_keys.len(){
            let key=state.target_keys[state.index].clone();
            if self.vm_is_proxy(&state.target){
                let target=state.target.clone();
                return self.reflect_suboperation(module,ReflectContinuation::ProxyKeys{state,stage:ProxyKeysStage::TargetDescriptor},"Reflect.getOwnPropertyDescriptor",vec![target,key]);
            }
            let d=self.vm_object_get_own_property_descriptor(state.target.clone(),key)?;
            self.proxy_keys_check_descriptor(&mut state,d)?;state.index+=1;
        }
        if state.missing_protected{return Err("TypeError: proxy ownKeys omitted non-configurable property".into());}
        if !state.extensible{
            if state.keys.len()!=state.target_keys.len(){return Err("TypeError: proxy ownKeys must match non-extensible target".into());}
            for key in &state.target_keys{
                if !state.unique.contains(&ProxyKeyIdentity::of(key)?){return Err("TypeError: proxy ownKeys must match non-extensible target".into());}
            }
        }
        Ok(BuiltinOutcome::Direct(self.vm_array_from_values(state.keys)?))
    }
    fn proxy_keys_resume(&mut self,module:&BytecodeModule,mut state:ProxyKeysState,stage:ProxyKeysStage,v:Value)->Result<BuiltinOutcome,String>{
        use ProxyKeysStage::*;
        match stage{
            Lookup=>{
                if matches!(v,Value::Undefined|Value::Null){
                    let target=state.target.clone();
                    return self.reflect_suboperation(module,ReflectContinuation::ProxyKeys{state,stage:Forward},"Reflect.ownKeys",vec![target]);
                }
                if !self.reflect_callable(&v){return Err("TypeError: ownKeys trap is not callable".into());}
                let target=state.target.clone();let handler=state.handler.clone();
                self.reflect_callback(module,ReflectContinuation::ProxyKeys{state,stage:TrapResult},v,handler,vec![target])
            }
            TrapResult=>{
                if !self.reflect_object(&v){return Err("TypeError: ownKeys trap result must be an object".into());}
                self.reflect_args_start(module,ReflectArgs{target:state.target,receiver:Value::Undefined,source:v,construct:false,own_keys:true,length:0,values:vec![]})
            }
            Extensible=>{
                state.extensible=v==Value::Bool(true);let target=state.target.clone();
                self.reflect_suboperation(module,ReflectContinuation::ProxyKeys{state,stage:TargetKeys},"Reflect.ownKeys",vec![target])
            }
            TargetKeys=>{
                state.target_keys=self.proxy_key_list(v)?;
                self.proxy_keys_check_next(module,state)
            }
            TargetDescriptor=>{
                self.proxy_keys_check_descriptor(&mut state,v)?;state.index+=1;
                self.proxy_keys_check_next(module,state)
            }
            Forward=>Ok(BuiltinOutcome::Direct(v)),
        }
    }
    fn proxy_enum_next(&mut self,module:&BytecodeModule,mut state:ProxyEnumState)->Result<BuiltinOutcome,String>{
        while state.index<state.keys.len(){
            let key=state.keys[state.index].clone();
            if !matches!(key,Value::String(_)|Value::Utf16String(_)){state.index+=1;continue;}
            let target=state.target.clone();
            return self.reflect_suboperation(module,ReflectContinuation::ProxyEnumDescriptor(state),"Reflect.getOwnPropertyDescriptor",vec![target,key]);
        }
        Ok(BuiltinOutcome::Direct(self.vm_array_from_values(state.result)?))
    }
    // Materialize only present fields, as FromPropertyDescriptor requires.
    fn normalized_descriptor_object(&mut self,d:&crate::runtime::object::PropertyDesc)->Result<Value,String>{
        let obj=self.vm_new_object()?;
        let Value::Object(o)=obj else{unreachable!()};
        for (name,v) in [
            ("value",d.value.clone()),("writable",d.writable.map(Value::Bool)),
            ("get",d.get.clone()),("set",d.set.clone()),
            ("enumerable",d.enumerable.map(Value::Bool)),("configurable",d.configurable.map(Value::Bool)),
        ]{
            if let Some(v)=v{self.shape_transition_add(o,name,v)?;}
        }
        Ok(Value::Object(o))
    }
    // Only called for freshly materialized internal descriptor records.
    fn read_normalized_descriptor(&mut self,obj:Value)->Result<Option<crate::runtime::object::PropertyDesc>,String>{
        use crate::runtime::object::PropertyDesc;
        if matches!(obj,Value::Undefined){return Ok(None);}
        let mut d=PropertyDesc::default();
        for name in ["value","writable","get","set","enumerable","configurable"]{
            let k=Value::String(name.into());
            if !self.vm_has_own_prop(obj.clone(),k.clone())?{continue;}
            let v=self.vm_get_prop(obj.clone(),k)?;
            match name{
                "value"=>d.value=Some(v),"get"=>d.get=Some(v),"set"=>d.set=Some(v),
                "writable"=>d.writable=Some(v==Value::Bool(true)),
                "enumerable"=>d.enumerable=Some(v==Value::Bool(true)),
                "configurable"=>d.configurable=Some(v==Value::Bool(true)),
                _=>unreachable!(),
            }
        }
        Ok(Some(d))
    }
    fn normalized_define_dispatch(&mut self,module:&BytecodeModule,target:Value,key:Value,desc:crate::runtime::object::PropertyDesc)->Result<BuiltinOutcome,String>{
        if self.vm_is_proxy(&target){
            let proposed=self.normalized_descriptor_object(&desc)?;
            return self.proxy_descriptor_start(module,target,key,proposed,false);
        }
        let name=crate::vm::helpers::prop_key_name(&crate::vm::helpers::prop_key(&key)?);
        let o=match target{
            Value::Object(o)=>o,
            Value::BuiltinMethod{method,..} if method=="Object" && Self::object_static_key(&name)=>self.object_static_properties()?,
            value @ Value::BuiltinMethod{..}=>self.native_static_storage(&value,&crate::vm::helpers::prop_key(&key)?)?
                .ok_or("TypeError: intrinsic descriptor target unsupported")?,
            _=>return Err("TypeError: exotic descriptor target".into()),
        };
        if name=="length" && crate::vm::helpers::is_array(&self.heap,o) &&
            desc.value.as_ref().is_some_and(|v|self.reflect_object(v)){
            return self.array_length_number_lookup(module,Value::Object(o),desc,None,0);
        }
        match self.vm_apply_normalized_descriptor(o,&name,&desc)?{
            Some(b)=>Ok(BuiltinOutcome::Direct(Value::Bool(b))),
            None=>Err("TypeError: exotic descriptor target requires dispatch".into()),
        }
    }
    // ArraySetLength observes ToUint32 and ToNumber separately. Park
    // descriptor and receiver through both conversions; never replay getters.
    fn array_length_number_lookup(&mut self,module:&BytecodeModule,target:Value,desc:crate::runtime::object::PropertyDesc,first:Option<u32>,stage:u8)->Result<BuiltinOutcome,String>{
        use crate::vm::ops_classes::PropOutcome;
        if stage>2{return Err("TypeError: Cannot convert object to primitive value".into());}
        let obj=desc.value.clone().ok_or("missing array length value")?;
        let key=match stage{
            0=>Value::Symbol(crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap()),
            1=>Value::String("valueOf".into()),
            _=>Value::String("toString".into()),
        };
        match self.vm_get_until_proxy(obj.clone(),&key,obj.clone())?{
            Ok(PropOutcome::Value(v))=>self.array_length_number_method(module,target,desc,first,stage,v),
            Ok(PropOutcome::Getter(f,recv))=>self.reflect_callback(module,ReflectContinuation::ArrayLengthNumber{target,desc,first,stage,getter:true},f,recv,vec![]),
            Err(_)=>self.reflect_suboperation(module,ReflectContinuation::ArrayLengthNumber{target,desc,first,stage,getter:true},"Reflect.get",vec![obj,key]),
        }
    }
    fn array_length_number_method(&mut self,module:&BytecodeModule,target:Value,desc:crate::runtime::object::PropertyDesc,first:Option<u32>,stage:u8,f:Value)->Result<BuiltinOutcome,String>{
        if !self.reflect_callable(&f){
            if stage==0 && !matches!(f,Value::Null|Value::Undefined){return Err("TypeError: @@toPrimitive is not callable".into());}
            return self.array_length_number_lookup(module,target,desc,first,stage+1);
        }
        let recv=desc.value.clone().ok_or("missing array length value")?;
        let args=if stage==0{vec![Value::String("number".into())]}else{vec![]};
        self.reflect_callback(module,ReflectContinuation::ArrayLengthNumber{target,desc,first,stage,getter:false},f,recv,args)
    }
    fn array_length_number_result(&mut self,module:&BytecodeModule,target:Value,mut desc:crate::runtime::object::PropertyDesc,first:Option<u32>,stage:u8,v:Value)->Result<BuiltinOutcome,String>{
        if self.reflect_object(&v){
            if stage==0{return Err("TypeError: @@toPrimitive returned an object".into());}
            return self.array_length_number_lookup(module,target,desc,first,stage+1);
        }
        let n=crate::runtime::coercion::primitive_to_number(&v).ok_or("TypeError: cannot convert value to number")??;
        if let Some(len)=first{
            if n!=len as f64{return Err("RangeError: invalid array length".into());}
            desc.value=Some(crate::vm::helpers::int_or_float(len as i64));
            self.normalized_define_dispatch(module,target,Value::String("length".into()),desc)
        }else{
            let len=if n.is_finite(){n.trunc().rem_euclid(4294967296.0) as u32}else{0};
            self.array_length_number_lookup(module,target,desc,Some(len),0)
        }
    }
    fn proxy_descriptor_start(&mut self,module:&BytecodeModule,proxy:Value,key:Value,proposed:Value,get:bool)->Result<BuiltinOutcome,String>{
        let Value::Object(o)=proxy else{return Err("invalid proxy".into());};
        let h=heap_get(&self.heap,o)?;
        let target=h.fields.first().cloned().unwrap_or(Value::Undefined);
        let handler=h.fields.get(1).cloned().unwrap_or(Value::Undefined);
        if !self.reflect_object(&handler){return Err("TypeError: revoked proxy".into());}
        let key=match crate::runtime::property_key::primitive_key(key)?{
            Value::Int(i)=>Value::String(i.to_string().into()),
            Value::String(ref s) if s.starts_with("@@symbol:")=>s.strip_prefix("@@symbol:").and_then(|n|n.parse().ok()).map(Value::Symbol).unwrap_or_else(||Value::String(s.clone().into())),
            k=>k,
        };
        let state=ProxyDescriptorState{target,handler:handler.clone(),key,proposed,result:Value::Undefined,old:Value::Undefined,get,extensible:false};
        let trap=if get{"getOwnPropertyDescriptor"}else{"defineProperty"};
        self.reflect_suboperation(module,ReflectContinuation::ProxyDescriptor{state,stage:ProxyDescriptorStage::Lookup},"Reflect.get",vec![handler,Value::String(trap.into())])
    }
    fn proxy_descriptor_resume(&mut self,module:&BytecodeModule,mut state:ProxyDescriptorState,stage:ProxyDescriptorStage,v:Value)->Result<BuiltinOutcome,String>{
        use ProxyDescriptorStage::*;
        let direct=|v|Ok(BuiltinOutcome::Direct(v));
        match stage{
            Lookup=>{
                if matches!(v,Value::Null|Value::Undefined){
                    if state.get{
                        let args=vec![state.target.clone(),state.key.clone()];
                        return self.reflect_suboperation(module,ReflectContinuation::ProxyDescriptor{state,stage:Forward},"Reflect.getOwnPropertyDescriptor",args);
                    }
                    let d=self.read_normalized_descriptor(state.proposed)?.ok_or("missing normalized descriptor")?;
                    return self.normalized_define_dispatch(module,state.target,state.key,d);
                }
                if !self.reflect_callable(&v){return Err("TypeError: proxy trap is not callable".into());}
                let mut args=vec![state.target.clone(),state.key.clone()];
                // The trap may mutate its descriptor argument. Retain a
                // separate record for the original internal descriptor.
                if !state.get{
                    let d=self.read_normalized_descriptor(state.proposed.clone())?.ok_or("missing normalized descriptor")?;
                    args.push(self.normalized_descriptor_object(&d)?);
                }
                let handler=state.handler.clone();
                self.reflect_callback(module,ReflectContinuation::ProxyDescriptor{state,stage:Result},v,handler,args)
            }
            Result=>{
                if state.get{
                    if !matches!(v,Value::Undefined)&&!self.reflect_object(&v){return Err("TypeError: invalid proxy descriptor result".into());}
                    state.result=v;
                }else{
                    if !crate::vm::helpers::to_boolean_heap(&self.heap,&v){return direct(Value::Bool(false));}
                    state.result=Value::Bool(true);
                }
                let args=vec![state.target.clone(),state.key.clone()];
                self.reflect_suboperation(module,ReflectContinuation::ProxyDescriptor{state,stage:Old},"Reflect.getOwnPropertyDescriptor",args)
            }
            Old=>{
                state.old=v;
                if state.get && matches!(state.result,Value::Undefined){
                    let old=self.read_normalized_descriptor(state.old.clone())?;
                    if old.is_none(){return direct(Value::Undefined);}
                    if old.is_some_and(|d|d.configurable==Some(false)){return Err("TypeError: proxy hid protected property".into());}
                }
                let args=vec![state.target.clone()];
                self.reflect_suboperation(module,ReflectContinuation::ProxyDescriptor{state,stage:Extensible},"Reflect.isExtensible",args)
            }
            Extensible=>{
                state.extensible=v==Value::Bool(true);
                if state.get{
                    if matches!(state.result,Value::Undefined){
                        if !state.extensible{return Err("TypeError: proxy hid protected property".into());}
                        return direct(Value::Undefined);
                    }
                    return self.reflect_descriptor_next(module,state.target.clone(),state.key.clone(),state.result.clone(),0,Default::default(),Some(state));
                }
                let d=self.read_normalized_descriptor(state.proposed.clone())?.ok_or("missing normalized descriptor")?;
                self.proxy_descriptor_validate(state,d)
            }
            Forward=>direct(v),
        }
    }
    fn proxy_descriptor_validate(&mut self,state:ProxyDescriptorState,mut d:crate::runtime::object::PropertyDesc)->Result<BuiltinOutcome,String>{
        if state.get{d.complete();}
        let old=self.read_normalized_descriptor(state.old)?;
        let compatible=crate::runtime::object::property_compatible(state.extensible,&d,old.as_ref(),|a,b|crate::vm::helpers::same_value_heap(&self.heap,a,b));
        if !compatible{return Err("TypeError: incompatible proxy descriptor".into());}
        if d.configurable==Some(false)&&old.as_ref().is_none_or(|p|p.configurable==Some(true)){
            return Err("TypeError: proxy cannot invent non-configurable property".into());
        }
        if old.as_ref().is_some_and(|p|p.configurable==Some(false)&&p.data()&&p.writable==Some(true))&&
            d.writable==Some(false)&&(state.get||d.configurable!=Some(true)){
            return Err("TypeError: proxy cannot report writable property as non-writable".into());
        }
        let v=if state.get{self.normalized_descriptor_object(&d)?}else{Value::Bool(true)};
        Ok(BuiltinOutcome::Direct(v))
    }
    fn proxy_property_start(&mut self,module:&BytecodeModule,method:&str,args:&[Value])->Result<BuiltinOutcome,String>{
        let Value::Object(o)=args[0] else{return Err("invalid proxy target".into());};
        let h=heap_get(&self.heap,o)?;
        let target=h.fields.first().cloned().unwrap_or(Value::Undefined);
        let handler=h.fields.get(1).cloned().unwrap_or(Value::Undefined);
        if !self.reflect_object(&handler){return Err("TypeError: revoked proxy".into());}
        let k=crate::runtime::property_key::primitive_key(args.get(1).cloned().unwrap_or(Value::Undefined))?;
        // Bytecode ToPropKey still uses a sentinel for symbols. Keep actual
        // Symbol values in guest trap arguments, not the storage encoding.
        let key=match k{
            Value::Int(i)=>Value::String(i.to_string().into()),
            Value::String(ref text) if text.starts_with("@@symbol:")=>{
                text.strip_prefix("@@symbol:").and_then(|n|n.parse().ok()).map(Value::Symbol).unwrap_or(k)
            }
            other=>other
        };
        let mut normalized=vec![target,key];
        match method{
            "Reflect.get"=>normalized.push(args.get(2).cloned().unwrap_or_else(||args[0].clone())),
            "Reflect.set"=>{
                normalized.push(args.get(2).cloned().unwrap_or(Value::Undefined));
                normalized.push(args.get(3).cloned().unwrap_or_else(||args[0].clone()));
            }
            _=>{}
        }
        let state=ProxyPropertyState{method:method.into(),args:normalized,handler:handler.clone(),result:Value::Undefined};
        let trap=Value::String(method.strip_prefix("Reflect.").unwrap().into());
        self.reflect_suboperation(module,ReflectContinuation::ProxyProperty{state,stage:ProxyPropertyStage::Lookup},"Reflect.get",vec![handler,trap])
    }
    fn proxy_property_resume(&mut self,module:&BytecodeModule,mut state:ProxyPropertyState,stage:ProxyPropertyStage,v:Value)->Result<BuiltinOutcome,String>{
        use ProxyPropertyStage::*;
        let direct=|v|Ok(BuiltinOutcome::Direct(v));
        match stage{
            Lookup=>{
                if matches!(v,Value::Undefined|Value::Null){
                    // Forward [[Get]], [[Set]], [[HasProperty]], [[Delete]];
                    // a forwarded setter with a proxy receiver still needs
                    // that receiver's [[DefineOwnProperty]].
                    let method=state.method.clone();let args=state.args.clone();
                    return self.reflect_suboperation(module,ReflectContinuation::ProxyProperty{state,stage:Forward},&method,args);
                }
                if !self.reflect_callable(&v){return Err("TypeError: proxy trap is not callable".into());}
                let recv=state.handler.clone();let args=state.args.clone();
                self.reflect_callback(module,ReflectContinuation::ProxyProperty{state,stage:Result},v,recv,args)
            }
            Result=>{
                let get=state.method=="Reflect.get";
                let ok=crate::vm::helpers::to_boolean_heap(&self.heap,&v);
                state.result=if get{v}else{Value::Bool(ok)};
                if (state.method=="Reflect.set"||state.method=="Reflect.deleteProperty")&&!ok ||
                    state.method=="Reflect.has"&&ok{return direct(state.result);}
                let args=state.args[..2].to_vec();
                self.reflect_suboperation(module,ReflectContinuation::ProxyProperty{state,stage:Descriptor},"Reflect.getOwnPropertyDescriptor",args)
            }
            Descriptor=>{
                let get=state.method=="Reflect.get";
                let d=v;
                if matches!(d,Value::Undefined){return direct(state.result);}
                let configurable=self.vm_get_prop(d.clone(),Value::String("configurable".into()))?==Value::Bool(true);
                if matches!(state.method.as_str(),"Reflect.has"|"Reflect.deleteProperty"){
                    if !configurable{return Err("TypeError: proxy hid non-configurable property".into());}
                    let target=state.args[0].clone();
                    return self.reflect_suboperation(module,ReflectContinuation::ProxyProperty{state,stage:Extensible},"Reflect.isExtensible",vec![target]);
                }
                if !configurable{
                    let accessor=self.vm_has_own_prop(d.clone(),Value::String("get".into()))?;
                    if accessor{
                        let k=if get{"get"}else{"set"};
                        if matches!(self.vm_get_prop(d,Value::String(k.into()))?,Value::Undefined)
                            && (!get||!matches!(state.result,Value::Undefined)){
                            return Err("TypeError: proxy violated accessor invariant".into());
                        }
                    }else if self.vm_get_prop(d.clone(),Value::String("writable".into()))?==Value::Bool(false){
                        let old=self.vm_get_prop(d,Value::String("value".into()))?;
                        let proposed=if get{&state.result}else{&state.args[2]};
                        if !crate::vm::helpers::same_value_heap(&self.heap,&old,proposed){return Err("TypeError: proxy violated frozen data property invariant".into());}
                    }
                }
                direct(state.result)
            }
            Forward=>direct(v),
            Extensible=>{
                if v!=Value::Bool(true){return Err("TypeError: proxy hid property on non-extensible target".into());}
                direct(state.result)
            }
        }
    }
    pub(crate) fn vm_proxy_opcode(&mut self,module:&BytecodeModule,method:&str,args:Vec<Value>,strict_write:bool)->Result<BuiltinOutcome,String>{
        if matches!(method,"Reflect.set"|"Reflect.deleteProperty"){
            self.reflect_suboperation(module,ReflectContinuation::ProxyStrictWrite{strict:strict_write},method,args)
        }else{self.vm_reflect_call(module,method,&args)}
    }
    fn proxy_meta_start(&mut self,module:&BytecodeModule,op:ProxyMetaOp,proxy:Value,proto:Value)->Result<BuiltinOutcome,String>{
        if matches!(op,ProxyMetaOp::SetPrototype)&& !matches!(proto,Value::Null)&&!self.reflect_object(&proto){
            return Err("TypeError: invalid prototype".into());
        }
        let Value::Object(o)=proxy else{return Err("invalid proxy dispatch".into());};
        let h=heap_get(&self.heap,o)?;
        let target=h.fields.first().cloned().unwrap_or(Value::Undefined);
        let handler=h.fields.get(1).cloned().unwrap_or(Value::Undefined);
        if !self.reflect_object(&handler){return Err("TypeError: proxy has been revoked".into());}
        let state=ProxyMetaState{op,target,handler:handler.clone(),proto,result:Value::Undefined};
        self.reflect_suboperation(module,ReflectContinuation::ProxyMeta{state,stage:ProxyMetaStage::TrapLookup},"Reflect.get",vec![handler,Value::String(op.trap().into())])
    }
    fn proxy_meta_method(&mut self,module:&BytecodeModule,state:ProxyMetaState,trap:Value)->Result<BuiltinOutcome,String>{
        if matches!(trap,Value::Undefined|Value::Null){
            let args=state.args();let method=state.op.method();
            return self.reflect_suboperation(module,ReflectContinuation::ProxyMeta{state,stage:ProxyMetaStage::Forward},method,args);
        }
        if !self.reflect_callable(&trap){return Err("TypeError: proxy trap is not callable".into());}
        let args=state.args();let handler=state.handler.clone();
        self.reflect_callback(module,ReflectContinuation::ProxyMeta{state,stage:ProxyMetaStage::TrapResult},trap,handler,args)
    }
    fn resume_proxy_meta(&mut self,module:&BytecodeModule,mut state:ProxyMetaState,stage:ProxyMetaStage,v:Value)->Result<BuiltinOutcome,String>{
        use ProxyMetaOp::*;
        use ProxyMetaStage::*;
        match stage{
            Forward=>Ok(BuiltinOutcome::Direct(v)),
            TrapLookup=>self.proxy_meta_method(module,state,v),
            TrapResult=>{
                if matches!(state.op,GetPrototype){
                    if !matches!(v,Value::Null)&&!self.reflect_object(&v){return Err("TypeError: proxy prototype must be object or null".into());}
                    state.result=v;
                }else{
                    let ok=crate::vm::helpers::to_boolean_heap(&self.heap,&v);
                    if !ok&&matches!(state.op,SetPrototype|PreventExtensions){return Ok(BuiltinOutcome::Direct(Value::Bool(false)));}
                    state.result=Value::Bool(ok);
                }
                let args=vec![state.target.clone()];
                self.reflect_suboperation(module,ReflectContinuation::ProxyMeta{state,stage:TargetExtensible},"Reflect.isExtensible",args)
            }
            TargetExtensible=>{
                let extensible=matches!(v,Value::Bool(true));
                match state.op {
                    IsExtensible=>{
                        if state.result!=Value::Bool(extensible){return Err("TypeError: inconsistent proxy isExtensible trap".into());}
                        Ok(BuiltinOutcome::Direct(state.result))
                    }
                    PreventExtensions=>{
                        if extensible{return Err("TypeError: proxy target remains extensible".into());}
                        Ok(BuiltinOutcome::Direct(state.result))
                    }
                    GetPrototype|SetPrototype=>{
                        if extensible{return Ok(BuiltinOutcome::Direct(state.result));}
                        let args=vec![state.target.clone()];
                        self.reflect_suboperation(module,ReflectContinuation::ProxyMeta{state,stage:TargetPrototype},"Reflect.getPrototypeOf",args)
                    }
                }
            }
            TargetPrototype=>{
                let expected=if matches!(state.op,GetPrototype){&state.result}else{&state.proto};
                if !crate::vm::helpers::same_value_heap(&self.heap,expected,&v){
                    return Err("TypeError: inconsistent proxy prototype trap".into());
                }
                Ok(BuiltinOutcome::Direct(state.result))
            }
        }
    }
    /// A ToPrimitive callback for an arithmetic / comparison opcode returned
    /// (`coerce.rs`). Continues the chain, or finishes the op once both
    /// operands are primitives.
    pub(crate) fn coerce_accept(&mut self,module:&BytecodeModule,
        state:crate::vm::coerce::CoerceState,v:Value)->Result<BuiltinOutcome,String>{
        crate::vm::coerce::coerce_accept(self,module,state,v)
    }

    /// A parked ToPrimitive property LOOKUP returned (`coerce.rs`): the
    /// Proxy `get` trap's answer is the METHOD the chain found, so the chain
    /// continues with it rather than accepting it as the coerced operand.
    pub(crate) fn coerce_get_accept(&mut self,module:&BytecodeModule,
        state:crate::vm::coerce::CoerceState,v:Value)->Result<BuiltinOutcome,String>{
        crate::vm::coerce::coerce_get_accept(self,module,state,v)
    }

    /// ES Abstract Relational Comparison: run ToPrimitive(Number) on the
    /// left, then right. Each [[Get]] and Call is an existing rooted VM
    /// Reflect continuation; completed effects are never replayed.
    pub(crate) fn vm_relational_start(&mut self,module:&BytecodeModule,
        op:crate::vm::helpers::CmpOp,left:Value,right:Value)->Result<BuiltinOutcome,String>{
        self.vm_relational_next(module,RelationalState{left,right,op,side:0,stage:0})
    }
    fn vm_relational_next(&mut self,module:&BytecodeModule,mut state:RelationalState)->Result<BuiltinOutcome,String>{
        while state.side<2{
            let operand=if state.side==0{&state.left}else{&state.right};
            if self.reflect_object(operand){return self.vm_relational_lookup(module,state);}
            state.side+=1;state.stage=0;
        }
        Ok(BuiltinOutcome::Direct(Value::Bool(
            self.vm_compare_primitive_values(state.op,&state.left,&state.right)?)))
    }
    fn vm_relational_lookup(&mut self,module:&BytecodeModule,state:RelationalState)->Result<BuiltinOutcome,String>{
        use crate::vm::ops_classes::PropOutcome;
        let step=crate::runtime::coercion::primitive_lookup(
            crate::runtime::coercion::PrimitiveHint::Number,state.stage
        ).ok_or("TypeError: Cannot convert object to primitive value")?;
        let key=crate::runtime::coercion::primitive_lookup_key(step);
        let receiver=if state.side==0{state.left.clone()}else{state.right.clone()};
        let result=match self.vm_get_until_proxy(receiver.clone(),&key,receiver.clone())?{
            Ok(v)=>v,
            Err(_)=>return self.reflect_suboperation(module,
                ReflectContinuation::Relational{state,getter:true},
                "Reflect.get",vec![receiver,key]),
        };
        match result{
            PropOutcome::Value(v)=>self.vm_relational_method(module,state,v),
            PropOutcome::Getter(f,recv)=>self.reflect_callback(module,
                ReflectContinuation::Relational{state,getter:true},f,recv,vec![]),
        }
    }
    fn vm_relational_method(&mut self,module:&BytecodeModule,mut state:RelationalState,method:Value)->Result<BuiltinOutcome,String>{
        if !self.reflect_callable(&method){
            if state.stage==0&&!matches!(method,Value::Undefined|Value::Null){
                return Err("TypeError: @@toPrimitive is not callable".into());
            }
            state.stage+=1;
            return self.vm_relational_lookup(module,state);
        }
        let receiver=if state.side==0{state.left.clone()}else{state.right.clone()};
        let argv=if state.stage==0{
            vec![Value::String(crate::runtime::coercion::primitive_hint_name(
                crate::runtime::coercion::PrimitiveHint::Number).into())]
        }else{vec![]};
        self.reflect_callback(module,ReflectContinuation::Relational{state,getter:false},
            method,receiver,argv)
    }
    fn vm_relational_return(&mut self,module:&BytecodeModule,mut state:RelationalState,value:Value)->Result<BuiltinOutcome,String>{
        if self.reflect_object(&value){
            if state.stage==0{return Err("TypeError: @@toPrimitive returned an object".into());}
            state.stage+=1;
            return self.vm_relational_lookup(module,state);
        }
        if state.side==0{state.left=value;}else{state.right=value;}
        state.side+=1;state.stage=0;
        self.vm_relational_next(module,state)
    }

    /// ES ToIntegerOrInfinity(start) is applied before ToIntegerOrInfinity
    /// (length); either input may call user @@toPrimitive/valueOf/toString.
    /// This routes exactly those observable calls through existing
    /// Reflect.Key continuations, rooting both pending values across GC.
    fn vm_string_substr_start(&mut self,module:&BytecodeModule,
        source:Value,start:Value,length:Value)->Result<BuiltinOutcome,String>{
        if self.reflect_object(&start){
            return self.reflect_key_lookup(module,"StringSubstrToNumberStart".into(),
                vec![source,start,length],0);
        }
        // ToIntegerOrInfinity(start) precedes *any* ToPrimitive(length).
        // A Symbol start must throw immediately, without executing a
        // length.valueOf getter/callback (Test262 start-to-int-err).
        // Primitive numeric coercion is pure; the original Value is retained
        // for the actual code-unit slice after both conversions succeed.
        if crate::vm::helpers::bigint_digits(&self.heap,&start).is_some(){
            return Err("TypeError: Cannot convert a BigInt value to a number".into());
        }
        match crate::runtime::coercion::primitive_to_number(&start){
            Some(result)=>{result?;},
            None=>return Err("TypeError: String.substr start needs ToPrimitive continuation".into()),
        }
        if self.reflect_object(&length){
            return self.reflect_key_lookup(module,"StringSubstrToNumberLength".into(),
                vec![source,length,start],0);
        }
        Ok(BuiltinOutcome::Direct(self.vm_string_substr(source,start,length)?))
    }

    pub(crate) fn reflect_key_lookup(&mut self,module:&BytecodeModule,method:String,args:Vec<Value>,stage:u8)->Result<BuiltinOutcome,String>{
        use crate::vm::ops_classes::PropOutcome;
        if stage>2{return Err("TypeError: Cannot convert object to primitive value".into());}
        let obj=args[1].clone();
        let hint=if matches!(method.as_str(),"RegExpToNumber"|"AtomicsIndex"|"AtomicsArg")||method.starts_with("TemporalEpoch:")||method.starts_with("NumberFormatToNumber:")||method.starts_with("R57Numeric:")||method.starts_with("StringSubstrToNumber")||method.starts_with("StringIndex"){
            crate::runtime::coercion::PrimitiveHint::Number
        }else{crate::runtime::coercion::PrimitiveHint::String};
        let step=crate::runtime::coercion::primitive_lookup(hint,stage)
            .ok_or("TypeError: Cannot convert object to primitive value")?;
        let k=crate::runtime::coercion::primitive_lookup_key(step);
        let outcome=match self.vm_get_until_proxy(obj.clone(),&k,obj.clone())?{
            Ok(outcome)=>outcome,
            Err(_)=>return self.reflect_suboperation(module,ReflectContinuation::Key{method,args,stage,getter:true},"Reflect.get",vec![obj,k]),
        };
        match outcome{
            PropOutcome::Value(v)=>self.reflect_key_method(module,method,args,stage,v),
            PropOutcome::Getter(f,recv)=>self.reflect_callback(module,ReflectContinuation::Key{method,args,stage,getter:true},f,recv,vec![]),
        }
    }
    fn reflect_key_method(&mut self,module:&BytecodeModule,method:String,args:Vec<Value>,stage:u8,f:Value)->Result<BuiltinOutcome,String>{
        if !self.reflect_callable(&f){
            if stage==0 && !matches!(f,Value::Null|Value::Undefined){return Err("TypeError: @@toPrimitive is not callable".into());}
            return self.reflect_key_lookup(module,method,args,stage+1);
        }
        let recv=args[1].clone();
        let hint=if matches!(method.as_str(),"RegExpToNumber"|"AtomicsIndex"|"AtomicsArg")||method.starts_with("TemporalEpoch:")||method.starts_with("NumberFormatToNumber:")||method.starts_with("R57Numeric:")||method.starts_with("StringSubstrToNumber")||method.starts_with("StringIndex"){
            crate::runtime::coercion::PrimitiveHint::Number
        }else{crate::runtime::coercion::PrimitiveHint::String};
        let argv=if stage==0{
            vec![Value::String(crate::runtime::coercion::primitive_hint_name(hint).into())]
        }else{vec![]};
        self.reflect_callback(module,ReflectContinuation::Key{method,args,stage,getter:false},f,recv,argv)
    }
    fn reflect_descriptor_next(&mut self,module:&BytecodeModule,target:Value,key:Value,source:Value,mut field:usize,desc:crate::runtime::object::PropertyDesc,proxy_result:Option<ProxyDescriptorState>)->Result<BuiltinOutcome,String>{
        use crate::vm::ops_classes::PropOutcome;
        let names=["enumerable","configurable","value","writable","get","set"];
        while field<names.len(){
            let k=Value::String(names[field].into());
            match self.vm_has_prop_until_proxy(source.clone(),&k)?{
                Ok(false)=>{field+=1;continue;}
                Ok(true)=>{},
                Err(_)=>{
                    let args=vec![source.clone(),k];
                    return self.reflect_suboperation(module,ReflectContinuation::DescriptorHas{target,key,source,field,desc,proxy_result},"Reflect.has",args);
                }
            }
            let outcome=match self.vm_get_until_proxy(source.clone(),&k,source.clone())?{
                Ok(outcome)=>outcome,
                Err(_)=>{
                    let args=vec![source.clone(),k];
                    return self.reflect_suboperation(module,ReflectContinuation::Descriptor{target,key,source,field,desc,proxy_result},"Reflect.get",args);
                }
            };
            let state=ReflectContinuation::Descriptor{target,key,source,field,desc,proxy_result};
            return match outcome{
                PropOutcome::Value(v)=>self.resume_reflect(module,state,v),
                PropOutcome::Getter(f,recv)=>self.reflect_callback(module,state,f,recv,vec![]),
            };
        }
        if desc.data()&&desc.accessor(){return Err("TypeError: invalid property descriptor".into());}
        if let Some(state)=proxy_result{return self.proxy_descriptor_validate(state,desc);}
        self.normalized_define_dispatch(module,target,key,desc)
    }
    fn reflect_args_start(&mut self,module:&BytecodeModule,state:ReflectArgs)->Result<BuiltinOutcome,String>{
        use crate::vm::ops_classes::PropOutcome;
        let key=Value::String("length".into());
        let source=state.source.clone();
        let outcome=match self.vm_get_until_proxy(source.clone(),&key,source.clone())?{
            Ok(outcome)=>outcome,
            Err(_)=>return self.reflect_suboperation(module,ReflectContinuation::ArgsLength(state),"Reflect.get",vec![source,key]),
        };
        match outcome{
            PropOutcome::Value(v)=>self.reflect_args_length(module,state,v),
            PropOutcome::Getter(f,recv)=>self.reflect_callback(module,ReflectContinuation::ArgsLength(state),f,recv,vec![]),
        }
    }
    fn reflect_args_length(&mut self,module:&BytecodeModule,mut state:ReflectArgs,v:Value)->Result<BuiltinOutcome,String>{
        if self.reflect_object(&v){return self.reflect_args_number_lookup(module,state,v,0);}
        if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){return Err("TypeError: Cannot convert BigInt to number".into());}
        let n=crate::vm::helpers::as_f64(&v)?;
        let n=if n.is_nan()||n<=0.0{0}else{n.trunc().min(9007199254740991.0) as usize};
        // ES CreateListFromArrayLike supports sufficiently large argument
        // vectors. A 16384-element implementation guard rejected valid
        // String.fromCodePoint.apply calls of 24576 arguments. Bound total
        // allocation to 65536 to retain deterministic resource limits while
        // accepting practical engine-compatible call lists.
        if n>65536{return Err("RangeError: Reflect argument list exceeds supported budget".into());}
        state.length=n;
        state.values.try_reserve(n).map_err(|_|"RangeError: argument list allocation failed".to_string())?;
        self.reflect_args_next(module,state)
    }
    fn reflect_args_number_lookup(&mut self,module:&BytecodeModule,state:ReflectArgs,object:Value,stage:u8)->Result<BuiltinOutcome,String>{
        use crate::vm::ops_classes::PropOutcome;
        if stage>2{return Err("TypeError: Cannot convert object to primitive value".into());}
        let key=match stage{
            0=>Value::Symbol(crate::runtime::symbol::well_known_symbol("toPrimitive").unwrap()),
            1=>Value::String("valueOf".into()),
            _=>Value::String("toString".into()),
        };
        let outcome=match self.vm_get_until_proxy(object.clone(),&key,object.clone())?{
            Ok(outcome)=>outcome,
            Err(_)=>return self.reflect_suboperation(module,ReflectContinuation::ArgsNumber{state,object:object.clone(),stage,getter:true},"Reflect.get",vec![object,key]),
        };
        match outcome{
            PropOutcome::Value(v)=>self.reflect_args_number_method(module,state,object,stage,v),
            PropOutcome::Getter(f,recv)=>self.reflect_callback(module,ReflectContinuation::ArgsNumber{state,object,stage,getter:true},f,recv,vec![]),
        }
    }
    fn reflect_args_number_method(&mut self,module:&BytecodeModule,state:ReflectArgs,object:Value,stage:u8,f:Value)->Result<BuiltinOutcome,String>{
        if !self.reflect_callable(&f){
            if stage==0 && !matches!(f,Value::Null|Value::Undefined){return Err("TypeError: @@toPrimitive is not callable".into());}
            return self.reflect_args_number_lookup(module,state,object,stage+1);
        }
        let args=if stage==0{vec![Value::String("number".into())]}else{vec![]};
        self.reflect_callback(module,ReflectContinuation::ArgsNumber{state,object:object.clone(),stage,getter:false},f,object,args)
    }
    fn reflect_args_next(&mut self,module:&BytecodeModule,mut state:ReflectArgs)->Result<BuiltinOutcome,String>{
        use crate::vm::ops_classes::PropOutcome;
        while state.values.len()<state.length{
            let key=Value::String(state.values.len().to_string().into());
            let source=state.source.clone();
            let outcome=match self.vm_get_until_proxy(source.clone(),&key,source.clone())?{
                Ok(outcome)=>outcome,
                Err(_)=>return self.reflect_suboperation(module,ReflectContinuation::ArgsElement(state),"Reflect.get",vec![source,key]),
            };
            match outcome{
                PropOutcome::Value(v)=>{
                    if state.own_keys&&!matches!(v,Value::String(_)|Value::Utf16String(_)|Value::Symbol(_)){return Err("TypeError: ownKeys element must be string or symbol".into());}
                    state.values.push(v);
                },
                PropOutcome::Getter(f,recv)=>return self.reflect_callback(module,ReflectContinuation::ArgsElement(state),f,recv,vec![]),
            }
        }
        let ReflectArgs{target,receiver:nt,construct,own_keys,values:argv,..}=state;
        if own_keys{return self.proxy_keys_validate_start(module,target,argv);}
        if !construct{return self.call_function_value(module,target,nt,argv);}
        self.vm_construct_value(module,target,nt,argv)
    }

    fn await_using_lookup(&mut self,module:&BytecodeModule,resource:Value,fallback:bool)->Result<BuiltinOutcome,String>{
        let sym=crate::runtime::symbol::well_known_symbol(if fallback{"dispose"}else{"asyncDispose"}).ok_or("missing disposal symbol")?;
        self.reflect_suboperation(module,ReflectContinuation::AwaitUsingLookup{resource:resource.clone(),fallback},
            "Reflect.get",vec![resource,Value::Symbol(sym)])
    }
    fn numeric_builtin_value(&self,method:&str,v:&Value)->Result<Value,String>{
        if crate::vm::helpers::bigint_digits(&self.heap,v).is_some(){
            return Err("TypeError: Cannot convert a BigInt value to a number".into());
        }
        let n=crate::vm::helpers::to_number(v)?;
        if method=="String.fromCodePoint"&&(!n.is_finite()||n.fract()!=0.0||!(0.0..=1114111.0).contains(&n)){
            return Err("RangeError: invalid code point".into());
        }
        Ok(Value::Number(n))
    }
    fn numeric_builtin_next(&mut self,module:&BytecodeModule,method:String,receiver:Value,mut args:Vec<Value>,mut index:usize,count:usize)->Result<BuiltinOutcome,String>{
        while index<count.min(args.len()){
            let v=args[index].clone();
            if self.reflect_object(&v){
                return self.reflect_callback(module,ReflectContinuation::NumericBuiltin{method,receiver,args,index,count},
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()},Value::Undefined,vec![v]);
            }
            args[index]=self.numeric_builtin_value(&method,&v)?;
            index+=1;
        }
        self.call_builtin(module,&method,receiver,args)
    }
    fn parse_numeric_string_done(&mut self,module:&BytecodeModule,method:String,mut args:Vec<Value>,text:Value)->Result<BuiltinOutcome,String>{
        if args.is_empty(){args.push(text);}else{args[0]=text;}
        if method=="parseInt"{
            if let Some(radix)=args.get(1).filter(|v|self.reflect_object(v)).cloned(){
                return self.reflect_callback(module,ReflectContinuation::ParseNumericRadix{args},
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()},Value::Undefined,vec![radix]);
            }
        }
        self.call_builtin(module,&method,Value::Undefined,args)
    }
    fn error_ctor_start(&mut self,module:&BytecodeModule,name:&str,args:Vec<Value>,nt:Option<Value>)->Result<BuiltinOutcome,String>{
        if let Some(nt)=nt{
            // Preserve the actual newTarget while performing the observable
            // Get(newTarget,"prototype"). GetFunctionRealm and the default
            // intrinsic lookup are needed ONLY if this getter returns a
            // primitive. Computing that fallback eagerly would break valid
            // custom AggregateError prototypes (and the spec's effect order).
            return self.reflect_suboperation(module,
                ReflectContinuation::ErrorCtorProto{name:name.into(),args,new_target:nt.clone()},
                "Reflect.get",vec![nt,Value::String("prototype".into())]);
        }
        self.error_ctor_message(module,name,args,Value::Undefined)
    }
    fn error_ctor_message(&mut self,module:&BytecodeModule,name:&str,args:Vec<Value>,proto:Value)->Result<BuiltinOutcome,String>{
        let instance=self.vm_make_error(name,"")?;
        self.ctor_apply_observed_proto(instance.clone(),proto)?;
        let aggregate=name=="AggregateError";
        let msg=args.get(aggregate as usize).cloned().unwrap_or(Value::Undefined);
        if matches!(&msg,Value::Undefined){return self.error_ctor_cause(module,instance,args,aggregate);}
        if self.reflect_object(&msg){
            return self.reflect_callback(module,ReflectContinuation::ErrorCtorMessage{instance,args,aggregate},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},Value::Undefined,vec![msg]);
        }
        let BuiltinOutcome::Direct(text)=self.vm_finish_string_value(msg)? else{unreachable!()};
        self.error_ctor_message_done(module,instance,args,aggregate,text)
    }
    fn error_add_own(&mut self,instance:&Value,key:&str,v:Value)->Result<(),String>{
        let Value::Object(o)=instance else{return Err("invalid Error instance".into());};
        self.shape_transition_add(*o,key,v)?;
        self.property_attrs.insert((o.0,key.into()),(true,false,true));
        Ok(())
    }
    fn error_ctor_message_done(&mut self,module:&BytecodeModule,instance:Value,args:Vec<Value>,aggregate:bool,text:Value)->Result<BuiltinOutcome,String>{
        self.error_add_own(&instance,"message",text)?;
        self.error_ctor_cause(module,instance,args,aggregate)
    }
    fn error_ctor_cause(&mut self,module:&BytecodeModule,instance:Value,args:Vec<Value>,aggregate:bool)->Result<BuiltinOutcome,String>{
        let opts=args.get(1+aggregate as usize).cloned().unwrap_or(Value::Undefined);
        if self.reflect_object(&opts){
            return self.reflect_suboperation(module,ReflectContinuation::ErrorCtorHasCause{instance,args,aggregate},"Reflect.has",vec![opts,Value::String("cause".into())]);
        }
        self.error_ctor_finish(module,instance,args,aggregate)
    }
    fn error_ctor_finish(&mut self,module:&BytecodeModule,instance:Value,args:Vec<Value>,aggregate:bool)->Result<BuiltinOutcome,String>{
        if aggregate{return self.vm_iterable_collect_start(module,args.first().cloned().unwrap_or(Value::Undefined),"AggregateError",instance);}
        Ok(BuiltinOutcome::Direct(instance))
    }
    fn error_string_resume(&mut self,module:&BytecodeModule,receiver:Value,name:Value,phase:u8,v:Value)->Result<BuiltinOutcome,String>{
        if phase==0||phase==2{
            if self.reflect_object(&v){
                return self.reflect_callback(module,ReflectContinuation::ErrorString{receiver,name,phase:phase+1},
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},Value::Undefined,vec![v]);
            }
            let text=if matches!(&v,Value::Undefined){Value::String(if phase==0{"Error"}else{""}.into())}
                else{let BuiltinOutcome::Direct(t)=self.vm_finish_string_value(v)? else{unreachable!()};t};
            return self.error_string_resume(module,receiver,name,phase+1,text);
        }
        if phase==1{
            return self.reflect_suboperation(module,ReflectContinuation::ErrorString{receiver:receiver.clone(),name:v,phase:2},"Reflect.get",vec![receiver,Value::String("message".into())]);
        }
        let mut a=name.string_units().ok_or("invalid Error name")?;
        let b=v.string_units().ok_or("invalid Error message")?;
        if a.is_empty(){return Ok(BuiltinOutcome::Direct(v));}
        if b.is_empty(){return Ok(BuiltinOutcome::Direct(name));}
        a.extend([58u16,32u16]);a.extend(b);
        Ok(BuiltinOutcome::Direct(Value::from_utf16_units(a)))
    }
    fn ctor_apply_observed_proto(&mut self,instance:Value,proto:Value)->Result<BuiltinOutcome,String>{
        if self.reflect_object(&proto){
            if !matches!(proto,Value::Object(_)){return Err("TypeError: callable prototype storage requires continuation".into());}
            self.vm_set_proto(instance.clone(),proto)?;
        }
        Ok(BuiltinOutcome::Direct(instance))
    }
    fn dataview_ctor_start(&mut self,module:&BytecodeModule,args:Vec<Value>,nt:Option<Value>)->Result<BuiltinOutcome,String>{
        let buffer=args.first().cloned().unwrap_or(Value::Undefined);
        if !matches!(&buffer,Value::Object(o) if self.buffers.get(o.0).is_some()){
            return Err("TypeError: DataView requires an ArrayBuffer".into());
        }
        let off=args.get(1).cloned().unwrap_or(Value::Undefined);
        let length=args.get(2).cloned().unwrap_or(Value::Undefined);
        if self.reflect_object(&off){
            return self.reflect_callback(module,ReflectContinuation::DataViewOffset{buffer,length,nt},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()},Value::Undefined,vec![off]);
        }
        self.dataview_offset_done(module,buffer,length,nt,off)
    }
    fn dataview_offset_done(&mut self,module:&BytecodeModule,buffer:Value,length:Value,nt:Option<Value>,off:Value)->Result<BuiltinOutcome,String>{
        let off=self.vm_buffer_index(Some(&off))?;
        let Value::Object(b)=buffer else{return Err("TypeError: invalid DataView buffer".into());};
        if self.buffers.is_detached(b.0){return Err("TypeError: detached ArrayBuffer".into());}
        let remaining=self.buffers.byte_len(b.0).checked_sub(off).ok_or("RangeError: invalid DataView offset")?;
        if matches!(length,Value::Undefined){
            let len=if self.buffers.get(b.0).is_some_and(|b|b.max_byte_length.is_some()){None}else{Some(remaining)};
            return self.dataview_ctor_finish(module,Value::Object(b),off,len,nt);
        }
        if self.reflect_object(&length){
            return self.reflect_callback(module,ReflectContinuation::DataViewLength{buffer:Value::Object(b),off,remaining,nt},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()},Value::Undefined,vec![length]);
        }
        let len=self.vm_buffer_index(Some(&length))?;
        if len>remaining{return Err("RangeError: invalid DataView length".into());}
        self.dataview_ctor_finish(module,Value::Object(b),off,Some(len),nt)
    }
    fn dataview_ctor_finish(&mut self,module:&BytecodeModule,buffer:Value,off:usize,len:Option<usize>,nt:Option<Value>)->Result<BuiltinOutcome,String>{
        let args=vec![buffer,Value::Number(off as f64),len.map_or(Value::Undefined,|n|Value::Number(n as f64))];
        if let Some(nt)=nt{
            // GetPrototypeFromConstructor observes newTarget.prototype FIRST;
            // the realm intrinsic fallback resolves only after that Get
            // answers, so a throwing getter propagates its own abrupt
            // completion instead of an eager "missing primary intrinsic"
            // TypeError (and the main realm's DataView prototype is created
            // lazily by builtin_proto_for, never pre-cached).
            return self.reflect_suboperation(module,ReflectContinuation::DataViewProto{args,nt:nt.clone()},
                "Reflect.get",vec![nt,Value::String("prototype".into())]);
        }
        Ok(BuiltinOutcome::Direct(self.vm_construct_builtin("DataView",&args)?))
    }
    fn buffer_ctor_nt_start(&mut self,module:&BytecodeModule,method:String,args:Vec<Value>,nt:Value)->Result<BuiltinOutcome,String>{
        let length=args.first().cloned().unwrap_or(Value::Undefined);
        let options=args.get(1).cloned().unwrap_or(Value::Undefined);
        if self.reflect_object(&length){
            return self.reflect_callback(module,ReflectContinuation::BufferCtorLength{method,options,nt},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()},Value::Undefined,vec![length]);
        }
        self.buffer_ctor_nt_length(module,method,options,nt,length)
    }
    fn buffer_ctor_nt_length(&mut self,module:&BytecodeModule,method:String,options:Value,nt:Value,length:Value)->Result<BuiltinOutcome,String>{
        let n=self.vm_buffer_index(Some(&length))?;
        if self.reflect_object(&options){
            return self.reflect_suboperation(module,ReflectContinuation::BufferCtorOptions{method,n,nt},
                "Reflect.get",vec![options,Value::String("maxByteLength".into())]);
        }
        self.buffer_ctor_nt_proto(module,method,n,None,nt)
    }
    fn buffer_ctor_nt_options(&mut self,module:&BytecodeModule,method:String,n:usize,nt:Value,max:Value)->Result<BuiltinOutcome,String>{
        if matches!(max,Value::Undefined){return self.buffer_ctor_nt_proto(module,method,n,None,nt);}
        if self.reflect_object(&max){
            return self.reflect_callback(module,ReflectContinuation::BufferCtorMax{method,n,nt},
                Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()},Value::Undefined,vec![max]);
        }
        let max=self.vm_buffer_index(Some(&max))?;
        self.buffer_ctor_nt_proto(module,method,n,Some(max),nt)
    }
    fn buffer_ctor_nt_proto(&mut self,module:&BytecodeModule,method:String,n:usize,max:Option<usize>,nt:Value)->Result<BuiltinOutcome,String>{
        if max.is_some_and(|m|m<n){return Err("RangeError: byteLength exceeds maxByteLength".into());}
        // GetPrototypeFromConstructor MUST observe newTarget.prototype before
        // resolving its fallback intrinsic prototype. A bound newTarget may
        // have a throwing getter, and an eager realm lookup can incorrectly
        // throw instead (Test262: data-allocation-after-object-creation).
        // The newTarget remains rooted in the continuation across re-entry.
        self.reflect_suboperation(module,ReflectContinuation::BufferCtorProto{
            method,n,max,new_target:nt.clone(),
        }, "Reflect.get",vec![nt,Value::String("prototype".into())])
    }

    /// Convert buffer-view offsets and lengths in order before constructing.
    /// Reuse the VM's number-hint ToPrimitive protocol (including Proxy Get).
    pub(crate) fn vm_typed_buffer_ctor_next(&mut self,module:&BytecodeModule,method:&str,
            mut args:Vec<Value>,mut index:usize)->Result<BuiltinOutcome,String>{
        let ty=crate::runtime::buffer::ElemType::from_ctor(method).ok_or("invalid TypedArray kind")?;
        while index<args.len().min(3){
            let value=args[index].clone();
            // Undefined length (unlike an object converting to undefined)
            // requests the automatic length/tracking view.
            if index==2 && matches!(value,Value::Undefined){break;}
            if self.reflect_object(&value){
                return self.reflect_callback(module,
                    ReflectContinuation::TypedBufferIndex{method:method.into(),args,index},
                    Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"«InstantRoundNumber»".into()},
                    Value::Undefined,vec![value]);
            }
            let n=self.vm_buffer_index(Some(&value))?;
            if index==1 && n%ty.bpe()!=0{return Err("RangeError: unaligned TypedArray byte offset".into());}
            args[index]=Value::Number(n as f64);
            index+=1;
        }
        Ok(BuiltinOutcome::Direct(self.vm_typed_array_ctor(method,&args)?))
    }

    /// Common VM construction path for Reflect and builtin algorithms.
    pub(crate) fn vm_construct_value(&mut self,module:&BytecodeModule,target:Value,nt:Value,argv:Vec<Value>)->Result<BuiltinOutcome,String>{
        if !self.vm_is_constructor_exact(&target)||!self.vm_is_constructor_exact(&nt){
            return Err("TypeError: value is not a constructor".into());
        }
        // BoundFunction [[Construct]] (ES 10.4.1.2): recursively unwrap the
        // target and prepend bound arguments without using bound [[Call]].
        // Only when newTarget is the bound function itself does the spec
        // replace it with the underlying target. An explicit, different
        // Reflect.construct newTarget remains observable and unchanged.
        let original_target=target.clone();
        let (target,_bound_this,argv)=self.unwrap_bound(target,Value::Undefined,argv)?;
        let nt=if nt==original_target{target.clone()}else{nt};
        if self.vm_is_proxy(&target){return self.vm_proxy_construct(module,target,nt,argv);}
        if let Value::BuiltinMethod{method,..}=&target{
            if let Some((home,base))=crate::vm::realms::split_realm_builtin(method){
                // A realm provenance tag must not be passed as a builtin
                // constructor name to vm_construct_builtin: it is not a JS
                // identifier. Route to the exact canonical native in its
                // defining realm, with the ordinary GetPrototypeFromConstructor
                // operation for an explicit different newTarget.
                if target==nt {
                    return Ok(BuiltinOutcome::Direct(
                        self.vm_construct_foreign_builtin(home,base,&argv)?));
                }
                if matches!(base,"Array"|"Object"|"Date"|"RegExp")
                    && argv.iter().all(|v|!self.reflect_object(v)) {
                    let instance=self.vm_construct_foreign_builtin(home,base,&argv)?;
                    let fallback=self.vm_realm_prototype(
                        self.vm_function_value_realm(&nt),base)?;
                    if let Value::Object(o)=&instance{
                        set_proto_link(heap_get_mut(&mut self.heap,*o)?,Some(fallback));
                    }
                    return self.reflect_suboperation(module,
                        ReflectContinuation::InstantNewProto{instance},"Reflect.get",
                        vec![nt,Value::String("prototype".into())]);
                }
                return Err("TypeError: foreign builtin construct requires resumable native construction".into());
            }
            if method=="SuppressedError" {
                return self.vm_suppressed_construct_guest(module,argv,
                    if target==nt{None}else{Some(nt)});
            }
            if crate::vm::helpers::is_error_ctor(method){
                return self.error_ctor_start(module,method,argv,if target==nt{None}else{Some(nt)});
            }
            if method=="DataView"{
                return self.dataview_ctor_start(module,argv,if target==nt{None}else{Some(nt)});
            }
            if target!=nt{
                if matches!(method.as_str(),"ArrayBuffer"|"SharedArrayBuffer"){
                    return self.buffer_ctor_nt_start(module,method.clone(),argv,nt);
                }
                if crate::vm::helpers::is_typed_array_name(method){
                    // Primitive-length ToIndex precedes GetPrototypeFromConstructor;
                    // object sources (including buffers) observe prototype first.
                    let mut argv=argv;
                    if let Some(first)=argv.first(){
                        if !self.reflect_object(first){
                            let n=self.vm_buffer_index(Some(first))?;
                            argv[0]=Value::Number(n as f64);
                        }
                    }
                    return self.reflect_suboperation(module,
                        ReflectContinuation::TypedCtorProto{target:target.clone(),args:argv,
                            fallback_realm:self.vm_function_value_realm(&nt),fallback_method:method.clone()},
                        "Reflect.get",vec![nt,Value::String("prototype".into())]);
                }
                if matches!(method.as_str(),
                    "Temporal.Instant" | "WeakRef" | "FinalizationRegistry" |
                    "DisposableStack" | "AsyncDisposableStack" | "SuppressedError") {
                    // An intrinsic constructor with a different newTarget
                    // performs an *observable* [[Get]] of newTarget.prototype
                    // (including bound functions, accessors and Proxy traps).
                    // The saved instance remains VM-rooted through the existing
                    // InstantNewProto continuation and retains its intrinsic
                    // default prototype when the observed value is not Object.
                    // This is not a constructor call to newTarget: do not
                    // evaluate its body or repeat any successful effects.
                    // WeakRef target validation and FinalizationRegistry
                    // cleanup callback validation happen before the Get.
                    // DisposableStack/AsyncDisposableStack have no constructor
                    // arguments, while SuppressedError constructs its error
                    // object before the observable prototype Get.
                    let instance=match method.as_str(){
                        "Temporal.Instant"=>self.temporal_construct("Instant",&argv)?,
                        "WeakRef"=>self.vm_construct_weak_ref(
                            argv.first().cloned().unwrap_or(Value::Undefined))?,
                        "FinalizationRegistry"=>self.vm_construct_finalization(
                            argv.first().cloned().unwrap_or(Value::Undefined))?,
                        "DisposableStack"=>self.vm_disposable_construct()?,
                        "AsyncDisposableStack"=>self.vm_async_stack_construct()?,
                        "SuppressedError"=>self.vm_construct_suppressed_error(&argv)?,
                        _=>unreachable!("guarded intrinsic newTarget"),
                    };
                    return self.reflect_suboperation(module,
                        ReflectContinuation::InstantNewProto{instance},
                        "Reflect.get",vec![nt,Value::String("prototype".into())]);
                }
                // Intl constructors with a custom newTarget: perform the
                // observable `Get(newTarget, "prototype")` FIRST (spec order),
                // then construct. Constructing first would run option
                // validation before a throwing/poisoned prototype getter,
                // producing the wrong abrupt completion.
                if method.strip_prefix("Intl.")
                    .is_some_and(|n|crate::vm::intl_support::INTL_CONSTRUCTORS.contains(&n))
                {
                    return self.reflect_suboperation(module,
                        ReflectContinuation::IntlConstructProto{method:method.clone(),argv:argv.clone(),
                            fallback_realm:self.vm_function_value_realm(&nt)},
                        "Reflect.get",vec![nt.clone(),Value::String("prototype".into())]);
                }
                // Array/Object with primitive-only arguments have no guest
                // coercions before GetPrototypeFromConstructor. The instance
                // can be initialized privately, assigned newTarget's realm
                // intrinsic default prototype, then expose one observable
                // Get(newTarget, "prototype") through the existing resumable
                // Reflect continuation. If that Get returns an object, it
                // overrides the fallback exactly once; otherwise the fallback
                // from the constructor's actual home realm is retained.
                if matches!(method.as_str(),"Array"|"Object")
                    && argv.iter().all(|v|!self.reflect_object(v)) {
                    let instance=self.vm_construct_builtin(method,&argv)?;
                    let realm=self.vm_function_value_realm(&nt);
                    let fallback=self.vm_realm_prototype(realm,method)?;
                    if let Value::Object(o)=&instance {
                        set_proto_link(heap_get_mut(&mut self.heap,*o)?,Some(fallback));
                    }
                    return self.reflect_suboperation(module,
                        ReflectContinuation::InstantNewProto{instance},"Reflect.get",
                        vec![nt,Value::String("prototype".into())]);
                }
                let safe_builtin_newtarget=match method.as_str(){
                    "Number"|"String"|"Boolean"|"Date"|"RegExp"=>
                        argv.iter().all(|v|!self.reflect_object(v)),
                    // Empty/native collection constructors have no user
                    // iterable callback or guest coercion before allocation.
                    "Map"|"Set"|"WeakMap"|"WeakSet"=>
                        argv.is_empty() || (argv.len()==1 && matches!(argv[0],Value::Undefined)),
                    _=>false,
                };
                if safe_builtin_newtarget {
                    let instance=self.vm_construct_builtin(method,&argv)?;
                    let home=self.vm_function_value_realm(&nt);
                    let fallback=self.vm_realm_prototype(home,method)?;
                    if let Value::Object(o)=&instance {
                        set_proto_link(heap_get_mut(&mut self.heap,*o)?,Some(fallback));
                    }
                    return self.reflect_suboperation(module,
                        ReflectContinuation::InstantNewProto{instance},"Reflect.get",
                        vec![nt,Value::String("prototype".into())]);
                }
                return Err("TypeError: builtin newTarget continuation required".into());
            }
            if crate::vm::helpers::is_typed_array_name(method){
                return self.start_typed_array_ctor(module,method,argv);
            }
            if matches!(method.as_str(),"ArrayBuffer"|"SharedArrayBuffer"){
                return self.start_buffer_ctor(module,method,argv);
            }
            if method=="Date"{return self.start_date_construct(module,argv);}
            if method=="String"{
                if let Some(argument)=argv.first(){
                    if matches!(argument,Value::Symbol(_)){
                        return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                            "TypeError","new String cannot wrap a Symbol via ToString")?));
                    }
                    if self.reflect_object(argument){
                        return self.reflect_callback(module,
                            ReflectContinuation::StringConstruct,
                            Value::BuiltinMethod{
                                receiver:Box::new(Value::Null),
                                method:"TemplateToString".into(),
                            },Value::Undefined,vec![argument.clone()]);
                    }
                }
            }
            return Ok(BuiltinOutcome::Direct(self.vm_construct_builtin(method,&argv)?));
        }
        if matches!(&target,Value::Object(o) if crate::vm::helpers::is_class(&self.heap,*o)){
            if target==nt{
                self.prepare_class_call(module,target,argv)?;
                return Ok(BuiltinOutcome::Pushed);
            }
            // `Reflect.construct(C, args, otherNewTarget)`: the instance's
            // prototype comes from newTarget.prototype (ES 20.2.2.2 step 5)
            // and `new.target` inside the constructor is that newTarget, so
            // the class's own `.prototype` is NOT used. The Get is a real
            // (possibly re-entrant) property lookup, so it goes through the
            // Reflect continuation machinery.
            let state=ReflectContinuation::ConstructPrototype{target,nt:nt.clone(),args:argv};
            return self.reflect_suboperation(module,state,"Reflect.get",vec![nt,Value::String("prototype".into())]);
        }
        let state=ReflectContinuation::ConstructPrototype{target,nt:nt.clone(),args:argv};
        self.reflect_suboperation(module,state,"Reflect.get",vec![nt,Value::String("prototype".into())])
    }
    pub(crate) fn resume_reflect(&mut self,module:&BytecodeModule,state:ReflectContinuation,v:Value)->Result<BuiltinOutcome,String>{
        match state{
            ReflectContinuation::DefineMany{state,stage}=>self.vm_define_many_resume(module,state,stage,v),
            ReflectContinuation::Relational{state,getter:true}=>self.vm_relational_method(module,state,v),
            ReflectContinuation::Relational{state,getter:false}=>self.vm_relational_return(module,state,v),
            ReflectContinuation::Coerce(state)=>self.coerce_accept(module,state,v),
            ReflectContinuation::CoerceGet(state)=>self.coerce_get_accept(module,state,v),
            ReflectContinuation::TemporalPrepare{state,converted}=>self.r57_temporal_accept(module,state,v,converted),
            ReflectContinuation::InstantFormat{state,text}=>self.instant_format_accept(module,state,v,text),
            ReflectContinuation::InstantRound{state,converted}=>self.instant_round_accept(module,state,v,converted),
            ReflectContinuation::InstantConvert(state)=>self.instant_convert_text(module,state,v),
            ReflectContinuation::InstantDifference{state,converted}=>self.instant_difference_accept(module,state,v,converted),
            ReflectContinuation::DurationRead{state,converted}=>self.duration_read_accept(module,state,v,converted),
            ReflectContinuation::InstantLocaleList{state,phase}=>self.instant_locale_list_accept(module,state,phase,v),
            ReflectContinuation::InstantLocaleOptions{state,converted}=>self.instant_locale_options_accept(module,state,converted,v),
            ReflectContinuation::IntlListGuest{state,phase}=>self.intl_list_guest_resume(module,state,phase,v),
            ReflectContinuation::InstantSuper{instance}=>self.instant_super_done(instance,v),
            ReflectContinuation::InstantNewTarget{instance,new_target}=>{
                self.reflect_suboperation(module,ReflectContinuation::InstantNewProto{instance},"Reflect.get",
                    vec![new_target,Value::String("prototype".into())])
            }
            ReflectContinuation::InstantNewProto{instance}=>{
                if self.reflect_object(&v)&&matches!(v,Value::Object(_)){self.vm_set_proto(instance.clone(),v)?;}
                Ok(BuiltinOutcome::Direct(instance))
            },
            ReflectContinuation::IntlConstructProto{method,argv,fallback_realm}=>{
                // Get(newTarget,"prototype") has answered (any abrupt
                // completion already propagated). Now construct the Intl
                // instance with its intrinsic default prototype, then
                // override with the observed prototype when it is an Object
                // (GetPrototypeFromConstructor step 4); a non-Object keeps
                // the intrinsic default. The fallback resolves only now —
                // lazily — so a throwing prototype getter propagates its own
                // abrupt completion instead of an eager intrinsic-lookup
                // TypeError.
                let proto=if matches!(&v,Value::Object(_)){v}else{
                    if fallback_realm==0{Value::Object(self.builtin_proto_for(&method))}
                    else{Value::Object(self.vm_realm_prototype(fallback_realm,&method)?)}
                };
                let instance=self.vm_construct_builtin(&method,&argv)?;
                self.vm_set_proto(instance.clone(),proto)?;
                Ok(BuiltinOutcome::Direct(instance))
            },
            ReflectContinuation::TypedCtorProto{target,args,fallback_realm,fallback_method}=>{
                // The target's ordinary construction route supplies the canonical
                // TypedArray slots, including all guest iterator/coercion effects.
                // The fresh instance cannot escape before initialization finishes.
                let list=self.vm_array_from_values(args)?;
                self.reflect_suboperation(module,ReflectContinuation::TypedCtorResult{proto:v,fallback_realm,fallback_method},
                    "Reflect.construct",vec![target.clone(),list,target])
            },
            ReflectContinuation::TypedCtorResult{proto,fallback_realm,fallback_method}=>{
                // NewTarget.prototype is an observable Get performed exactly
                // once. Primitive values mean use NewTarget's actual home
                // realm's intrinsic default, not the caller's TypedArray. The
                // fallback resolves only now — after the observable Get — so a
                // throwing prototype getter propagates its own abrupt
                // completion rather than an eager intrinsic-lookup TypeError.
                let chosen=if matches!(&proto,Value::Object(_)){proto}else{
                    if fallback_realm==0{Value::Object(self.builtin_proto_for(&fallback_method))}
                    else{Value::Object(self.vm_realm_prototype(fallback_realm,&fallback_method)?)}
                };
                self.vm_set_proto(v.clone(),chosen)?;
                Ok(BuiltinOutcome::Direct(v))
            },
            ReflectContinuation::CollectIterable{source,target,op,phase}=>self.vm_iterable_collect_resume(module,source,target,op,phase,v),
            ReflectContinuation::ErrorCtorProto{name,args,new_target}=>{
                let proto=if matches!(&v,Value::Object(_)){v}else{
                    let home=self.vm_function_value_realm(&new_target);
                    let default=if home==0{self.builtin_proto_for(&name)}
                        else{self.vm_realm_prototype(home,&name)?};
                    Value::Object(default)
                };
                self.error_ctor_message(module,&name,args,proto)
            },
            ReflectContinuation::ErrorCtorMessage{instance,args,aggregate}=>self.error_ctor_message_done(module,instance,args,aggregate,v),
            ReflectContinuation::ErrorCtorHasCause{instance,args,aggregate}=>{
                if v==Value::Bool(true){
                    let opts=args.get(1+aggregate as usize).cloned().unwrap_or(Value::Undefined);
                    self.reflect_suboperation(module,ReflectContinuation::ErrorCtorCause{instance,args,aggregate},"Reflect.get",vec![opts,Value::String("cause".into())])
                }else{self.error_ctor_finish(module,instance,args,aggregate)}
            },
            ReflectContinuation::ErrorCtorCause{instance,args,aggregate}=>{
                self.error_add_own(&instance,"cause",v)?;
                self.error_ctor_finish(module,instance,args,aggregate)
            },
            ReflectContinuation::ErrorString{receiver,name,phase}=>self.error_string_resume(module,receiver,name,phase,v),
            ReflectContinuation::ErrorStackDescriptor{receiver,value}=>{
                if matches!(v,Value::Undefined){
                    let desc=self.vm_new_object()?;
                    for (key,v) in [("value",value),("writable",Value::Bool(true)),("enumerable",Value::Bool(true)),("configurable",Value::Bool(true))]{
                        self.vm_set_prop(desc.clone(),Value::String(key.into()),v)?;
                    }
                    self.reflect_suboperation(module,ReflectContinuation::ErrorStackSetDone,"Reflect.defineProperty",vec![receiver,Value::String("stack".into()),desc])
                }else{
                    self.reflect_suboperation(module,ReflectContinuation::ErrorStackSetDone,"Reflect.set",vec![receiver,Value::String("stack".into()),value])
                }
            },
            ReflectContinuation::ErrorStackSetDone=>{
                if v!=Value::Bool(true){return Err("TypeError: cannot set Error stack".into());}
                Ok(BuiltinOutcome::Direct(Value::Undefined))
            },
            ReflectContinuation::AwaitUsingLookup{resource,fallback}=>{
                if !fallback&&matches!(v,Value::Null|Value::Undefined){return self.await_using_lookup(module,resource,true);}
                if !self.reflect_callable(&v){return Err("TypeError: disposal method is not callable".into());}
                Ok(BuiltinOutcome::Direct(self.make_array_value(vec![v,resource,Value::Bool(fallback)])))
            },
            ReflectContinuation::NumericBuiltin{method,receiver,mut args,index,count}=>{
                args[index]=self.numeric_builtin_value(&method,&v)?;
                self.numeric_builtin_next(module,method,receiver,args,index+1,count)
            },
            ReflectContinuation::ParseNumericString{method,args}=>self.parse_numeric_string_done(module,method,args,v),
            ReflectContinuation::ParseNumericRadix{mut args}=>{
                args[1]=self.numeric_builtin_value("parseInt",&v)?;
                self.call_builtin(module,"parseInt",Value::Undefined,args)
            },
            ReflectContinuation::DataViewOffset{buffer,length,nt}=>self.dataview_offset_done(module,buffer,length,nt,v),
            ReflectContinuation::DataViewLength{buffer,off,remaining,nt}=>{
                let len=self.vm_buffer_index(Some(&v))?;
                if len>remaining{return Err("RangeError: invalid DataView length".into());}
                self.dataview_ctor_finish(module,buffer,off,Some(len),nt)
            },
            ReflectContinuation::DataViewProto{args,nt}=>{
                // The observed prototype is already in hand (any abrupt
                // completion from the getter propagated). Only a primitive
                // observed prototype needs the realm fallback, resolved now —
                // lazily — so a throwing getter is never masked by an eager
                // "missing primary intrinsic" TypeError.
                let proto=if matches!(&v,Value::Object(_)){v}else{
                    let realm=self.vm_function_value_realm(&nt);
                    if realm==0{Value::Object(self.builtin_proto_for("DataView"))}
                    else{Value::Object(self.vm_realm_prototype(realm,"DataView")?)}
                };
                let instance=self.vm_construct_builtin("DataView",&args)?;
                self.ctor_apply_observed_proto(instance,proto)
            },
            ReflectContinuation::BufferCtorLength{method,options,nt}=>self.buffer_ctor_nt_length(module,method,options,nt,v),
            ReflectContinuation::BufferCtorOptions{method,n,nt}=>self.buffer_ctor_nt_options(module,method,n,nt,v),
            ReflectContinuation::BufferCtorMax{method,n,nt}=>{
                let max=self.vm_buffer_index(Some(&v))?;
                self.buffer_ctor_nt_proto(module,method,n,Some(max),nt)
            },
            ReflectContinuation::BufferCtorProto{method,n,max,new_target}=>{
                // Only a primitive observed prototype needs realm fallback.
                // Crucially, lookup happens *after* the getter (or its throw),
                // and before allocating the backing store. The main realm's
                // intrinsic prototype lives in builtin_protos; non-main realms
                // use their own canonical intrinsic table.
                let proto=if matches!(&v,Value::Object(_)){v}else{
                    let realm=self.vm_function_value_realm(&new_target);
                    let fallback=if realm==0 {self.builtin_proto_for(&method)}
                        else {self.vm_realm_prototype(realm,&method)?};
                    Value::Object(fallback)
                };
                let instance=self.vm_alloc_buffer_max(&method,n,max)?;
                self.ctor_apply_observed_proto(instance,proto)
            },
            ReflectContinuation::TypedBufferIndex{method,mut args,index}=>{
                let n=self.vm_buffer_index(Some(&v))?;
                if index==1{
                    let ty=crate::runtime::buffer::ElemType::from_ctor(&method).ok_or("invalid TypedArray kind")?;
                    if n%ty.bpe()!=0{return Err("RangeError: unaligned TypedArray byte offset".into());}
                }
                args[index]=Value::Number(n as f64);
                self.vm_typed_buffer_ctor_next(module,&method,args,index+1)
            },
            ReflectContinuation::Splice(state)=>self.splice_resume(module,state,v),
            ReflectContinuation::ArrayOf{items,result,index,phase}=>
                self.vm_array_of_resume(module,items,result,index,phase,v),
            ReflectContinuation::BufferSlice(state)=>self.buffer_slice_resume(module,state,v),
            ReflectContinuation::BufferImmutable{state,phase}=>
                self.buffer_immutable_resume(module,state,phase,v),
            ReflectContinuation::RegExpToString{receiver,source,phase}=>
                self.regexp_to_string_accept(module,receiver,source,phase,v),
            ReflectContinuation::RegExpCompile{receiver,pattern,flags,phase}=>
                self.vm_regexp_compile_accept(module,receiver,pattern,flags,phase,v),
            ReflectContinuation::RegExpReplaceGuest{state,phase}=>
                self.vm_regexp_replace_guest_accept(module,state,phase,v),
            ReflectContinuation::RegExpReplaceInput{rx,replacement}=>
                self.vm_regexp_replace_prepare_text(module,rx,v,replacement),
            ReflectContinuation::RegExpReplaceText{rx,input}=>{
                // Fast native replacement is valid only when the intrinsic
                // RegExp flag getters are unshadowed. Own flags/global/
                // unicode getters and data overrides change @@replace
                // control flow, and must be observed through the guest
                // Reflect.get / ToString continuation instead.
                let flag_override=self.vm_is_proxy(&rx) ||
                    ["flags","global","unicode","unicodeSets"].iter()
                    .try_fold(false,|found,key|{
                        if found{Ok::<bool,String>(true)}
                        else{self.vm_has_own_prop(rx.clone(),Value::String((*key).into()))}
                    })?;
                if flag_override{
                    return self.vm_regexp_replace_guest_start(module,rx,input,v);
                }
                let custom=match self.vm_get_prop_or_accessor(
                    rx.clone(),Value::String("exec".into()))?{
                    crate::vm::ops_classes::PropOutcome::Getter(..)=>true,
                    crate::vm::ops_classes::PropOutcome::Value(method)=>{
                        !matches!(method,Value::BuiltinMethod{method,..} if
                            crate::vm::realms::split_realm_builtin(&method)
                                .map(|(_,base)|base).unwrap_or(&method)=="RegExp.exec")
                    }
                };
                if custom{
                    return self.vm_regexp_replace_guest_start(module,rx,input,v);
                }
                match self.vm_regexp_replace_native(rx,input,v){
                    Ok(value)=>Ok(BuiltinOutcome::Direct(value)),
                    Err(e)=>if let Some((typ,message))=crate::vm::helpers::js_exception(&e){
                        Ok(BuiltinOutcome::Raise(self.vm_make_error(typ,message)?))
                    }else{Err(e)}
                }
            },
            ReflectContinuation::StringLiteralReplacer{state,phase}=>
                self.vm_string_literal_replace_accept(module,state,phase,v),
            ReflectContinuation::StringReplace{state,phase}=>
                self.vm_string_replace_accept(module,state,phase,v),
            ReflectContinuation::StringSplitLookup{receiver,separator,args}=>
                self.vm_string_split_resolve(module,receiver,separator,args,v),
            ReflectContinuation::StringSplitReceiver{separator,args}=>
                self.vm_string_split_after_receiver(module,v,separator,args),
            ReflectContinuation::UriStringText{method}=>{
                match self.vm_uri_string_builtin(&method,v) {
                    Ok(v)=>Ok(BuiltinOutcome::Direct(v)),
                    Err(e) if e.starts_with("URIError: ")=>Ok(BuiltinOutcome::Raise(self.vm_make_error("URIError",&e[10..])?)),
                    Err(e) if e.starts_with("TypeError: ")=>Ok(BuiltinOutcome::Raise(self.vm_make_error("TypeError",&e[11..])?)),
                    Err(e)=>Err(e),
                }
            }
            ReflectContinuation::StringSplitLimit{receiver,separator,args}=>
                self.vm_string_split_after_limit(module,receiver,separator,args,v),
            ReflectContinuation::StringSplitSearch{receiver,mut args}=>{
                args[0]=v;
                Ok(BuiltinOutcome::Direct(self.vm_ported_string_method("String.split",receiver,&args)?))
            },
            ReflectContinuation::PromiseCatchLookup{receiver,handler}=>{
                if !self.reflect_callable(&v){
                    return Err("TypeError: Promise.prototype.catch requires callable then".into());
                }
                self.reflect_callback(module,ReflectContinuation::PromiseCatchDone,
                    v,receiver,vec![Value::Undefined,handler])
            },
            ReflectContinuation::PromiseCatchDone=>Ok(BuiltinOutcome::Direct(v)),
            ReflectContinuation::PromiseFinallyCtor{receiver,handler}=>{
                if matches!(v,Value::Undefined){
                    return self.vm_promise_finally_noncallable_invoke(module,receiver,handler);
                }
                if !self.reflect_object(&v){
                    return Err("TypeError: Promise.finally constructor must be an object".into());
                }
                let species=Value::Symbol(
                    crate::runtime::symbol::well_known_symbol("species")
                        .ok_or("missing well-known species symbol")?);
                self.reflect_suboperation(module,
                    ReflectContinuation::PromiseFinallySpecies{receiver,handler},
                    "Reflect.get",vec![v,species])
            },
            ReflectContinuation::PromiseFinallySpecies{receiver,handler}=>{
                if !matches!(v,Value::Null|Value::Undefined)
                    && !crate::vm::ops_classes::is_constructor_value(&self.heap,&v){
                    return Err("TypeError: Promise.finally @@species must be a constructor".into());
                }
                self.vm_promise_finally_noncallable_invoke(module,receiver,handler)
            },
            ReflectContinuation::PromiseFinallyThen{receiver,handler}=>{
                if !self.reflect_callable(&v){
                    return Err("TypeError: Promise.finally then is not callable".into());
                }
                self.reflect_callback(module,ReflectContinuation::PromiseFinallyDone,
                    v,receiver,vec![handler.clone(),handler])
            },
            ReflectContinuation::PromiseFinallyDone=>Ok(BuiltinOutcome::Direct(v)),
            ReflectContinuation::PromiseCapabilityConstruct{constructor,cell,method,args}=>{
                self.vm_guest_promise_capability_finish(module,constructor,cell,method,args,v)
            },
            ReflectContinuation::PromiseCapabilityDone{promise}=>{
                Ok(BuiltinOutcome::Direct(promise))
            },
            ReflectContinuation::StringMatchAll{state,phase}=>
                self.vm_string_matchall_accept(module,state,phase,v),
            ReflectContinuation::RegExpMatchAllInput{receiver}=>
                self.vm_regexp_matchall_after_input(module,receiver,v),
            ReflectContinuation::RegExpMatchAll{state,phase}=>
                self.vm_regexp_matchall_accept(module,state,phase,v),
            ReflectContinuation::RegExpMatchAllNext{state,phase}=>
                self.vm_regexp_matchall_next_accept(module,state,phase,v),
            ReflectContinuation::RegExpSplit{state,phase}=>
                self.vm_regexp_split_accept(module,state,phase,v),
            ReflectContinuation::RegExpSplitInput{receiver,limit}=>
                self.vm_regexp_split_guest_start(module,receiver,v,limit),
            ReflectContinuation::StringSymbolLookup{method,receiver,search}=>
                self.vm_string_symbol_resolve(module,&method,receiver,search,v),
            ReflectContinuation::StringSymbolPattern{method,receiver}=>
                self.vm_string_symbol_pattern(module,&method,receiver,v),
            ReflectContinuation::StringSymbolInvokeLookup{method,receiver,rx}=>
                self.vm_string_symbol_invoke(module,&method,receiver,rx,v),
            ReflectContinuation::StringSymbolDone=>Ok(BuiltinOutcome::Direct(v)),
            ReflectContinuation::RegExpSymbolInput{receiver,search}=>
                self.vm_regexp_symbol_async_start(module,receiver,v,search),
            ReflectContinuation::RegExpSymbol{state,phase}=>
                self.vm_regexp_symbol_accept(module,state,phase,v),
            ReflectContinuation::RegExpInput{receiver,test}=>{
                if test{
                    self.reflect_suboperation(module,ReflectContinuation::RegExpExecLookup{receiver:receiver.clone(),input:v},
                        "Reflect.get",vec![receiver,Value::String("exec".into())])
                }else{self.regexp_builtin_start(module,receiver,v,false)}
            }
            ReflectContinuation::RegExpExecLookup{receiver,input}=>{
                if self.reflect_callable(&v)
                    && !matches!(&v,Value::BuiltinMethod{method,..} if method=="RegExp.exec"){
                    self.reflect_callback(module,ReflectContinuation::RegExpCustomResult,v,receiver,vec![input])
                }else{self.regexp_builtin_start(module,receiver,input,true)}
            }
            ReflectContinuation::RegExpCustomResult=>{
                if !matches!(v,Value::Null)&&!self.reflect_object(&v){
                    return Err("TypeError: RegExp exec returned non-object value".into());
                }
                Ok(BuiltinOutcome::Direct(Value::Bool(!matches!(v,Value::Null))))
            }
            ReflectContinuation::RegExpIndex{receiver,input,test,converted}=>
                self.regexp_index_ready(module,receiver,input,test,converted,v),
            ReflectContinuation::RegExpWrite{input,matched,indices,test}=>{
                if v!=Value::Bool(true){
                    return Ok(BuiltinOutcome::Raise(self.vm_make_error(
                        "TypeError","cannot write RegExp lastIndex")?));
                }
                self.regexp_finish_match(input,matched,indices,test)
            }
            ReflectContinuation::SetDone=>Ok(BuiltinOutcome::Direct(Value::Bool(true))),
            ReflectContinuation::TypedArrayNumericSet{target,key,receiver}=>{
                // The guest ToPrimitive has already completed, including
                // arbitrary resize/detach effects; convert and write only
                // after it returns, without rerunning the guest callback.
                if self.reflect_object(&v){
                    return Err("TypeError: TypedArray element conversion returned object".into());
                }
                self.vm_reflect_call(module,"Reflect.set",&[target,key,v,receiver])
            },
            ReflectContinuation::StringTrim{leading,trailing}=>{
                Ok(BuiltinOutcome::Direct(self.vm_string_trim(v,leading,trailing)?))
            },
            ReflectContinuation::TemporalCtorNumeric{kind,mut args,index}=>{
                // No replay: the guest ToPrimitive result replaces exactly the
                // argument at the suspended index; validate before the next.
                args[index]=v;
                self.temporal_ctor_numeric_next(module,&kind,args,index)
            },
            ReflectContinuation::TemporalNormalize{method,receiver,mut args,index}=>{
                args[index]=v;
                self.temporal_normalize_next(module,method,receiver,args,index+1)
            },
            ReflectContinuation::TemporalPlainDateNumber{method,receiver,mut args,key}=>{
                if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){
                    return Err("TypeError: cannot convert BigInt to Temporal number".into());
                }
                let n=crate::runtime::coercion::primitive_to_number(&v)
                    .ok_or("TypeError: Temporal toPlainDate number requires primitive")??;
                if !n.is_finite(){return Err("RangeError: Temporal toPlainDate field must be finite".into());}
                let bag=self.vm_new_object()?;
                // A non-ISO PlainMonthDay can use era + eraYear instead
                // of year. Preserve the companion era data property when
                // normalizing its observable eraYear numeric coercion.
                if key=="eraYear" {
                    if let Some(era)=self.temporal_direct_data_field(&args[0],"era"){
                        self.vm_set_prop(bag.clone(),Value::String("era".into()),era)?;
                    }
                }
                self.vm_set_prop(bag.clone(),Value::String(key.into()),Value::Number(n.trunc()))?;
                args[0]=bag;
                self.call_builtin(module,&method,receiver,args)
            },
            ReflectContinuation::TemporalDifferenceOptions{
                method,receiver,args,converted,index,stage}=>{
                self.temporal_difference_option_accept(module,method,receiver,args,
                    converted,index,stage,v)
            },
            ReflectContinuation::TemporalMiscOptions{
                method,receiver,args,converted,index,stage}=>{
                self.temporal_misc_option_accept(module,method,receiver,args,
                    converted,index,stage,v)
            },
            ReflectContinuation::TemporalLeapWrappedTime{method,receiver,mut args}=>{
                let opt=args.first().cloned()
                    .ok_or("InternalError: missing toZonedDateTime options")?;
                let Value::Object(o)=opt else{return Err("InternalError: malformed plainTime options".into())};
                let fields={
                    let h=self.heap.get(o);
                    let shape=self.heap.get_shape(h.shape_id)
                        .ok_or("InternalError: missing plainTime option shape")?;
                    shape.field_names.iter().cloned().zip(h.fields.clone())
                        .collect::<Vec<_>>()
                };
                let new_opt=self.vm_new_object()?;
                for (key,old) in fields{
                    self.vm_set_prop(new_opt.clone(),Value::String(key.clone().into()),
                        if key=="plainTime"{v.clone()}else{old})?;
                }
                args[0]=new_opt;
                self.call_builtin(module,&method,receiver,args)
            },
            ReflectContinuation::TemporalRoundIncrement{method,receiver,args,option_index}=>{
                self.temporal_round_increment_accept(module,method,receiver,args,option_index,v)
            },
            ReflectContinuation::TemporalEnumOption{method,receiver,args,option_index,key}=>{
                self.temporal_enum_option_accept(module,method,receiver,args,option_index,key,v)
            },
            ReflectContinuation::TemporalRelativeTo{method,receiver,mut args,option_index}=>{
                let crate::runtime::temporal::NativeTemporal::PlainDateTime(dt)=
                    self.temporal_ext_value("PlainDateTime",v,false)? else {
                    return Err("InternalError: invalid relativeTo preparation".into());
                };
                let date=self.temporal_wrap_native(
                    crate::runtime::temporal::NativeTemporal::PlainDate(dt.to_plain_date()))?;
                let opt=args.get(option_index).ok_or("InternalError: options index")?.clone();
                let Value::Object(o)=opt else{return Err("InternalError: non-object options".into())};
                let pairs={
                    let h=self.heap.get(o);
                    let shape=self.heap.get_shape(h.shape_id)
                        .ok_or("InternalError: invalid options shape")?;
                    shape.field_names.iter().cloned().zip(h.fields.clone()).collect::<Vec<_>>()
                };
                let new_opts=self.vm_new_object()?;
                for (k,v) in pairs {
                    if k.starts_with('«'){return Err("TypeError: relativeTo accessor requires VM continuation".into());}
                    let value=if k=="relativeTo"{date.clone()}else{v};
                    self.vm_set_prop(new_opts.clone(),Value::String(k.into()),value)?;
                }
                args[option_index]=new_opts;
                self.call_builtin(module,&method,receiver,args)
            },
            ReflectContinuation::StringLocaleCompare{left,args,phase}=>match phase{
                0=>{
                    let compared=args.first().cloned().unwrap_or(Value::Undefined);
                    self.reflect_callback(module,
                        ReflectContinuation::StringLocaleCompare{left:v,args,phase:1},
                        Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()},
                        Value::Undefined,vec![compared])
                },
                1=>{
                    let collator_args:Vec<Value>=args.into_iter().skip(1).collect();
                    let collator=self.intl_collator_construct(&collator_args)?;
                    Ok(BuiltinOutcome::Direct(self.intl_collator_method(
                        "Intl.Collator.boundCompare",collator,&[left,v])?))
                },
                _=>Err("InternalError: invalid String.localeCompare state".into()),
            },
            ReflectContinuation::StringSubstr{start,length}=>{
                self.vm_string_substr_start(module,v,start,length)
            },
            ReflectContinuation::PortedStringEffect{state,phase}=>
                self.vm_ported_string_effect_accept(module,state,phase,v),
            ReflectContinuation::StringConstruct=>
                Ok(BuiltinOutcome::Direct(self.vm_wrap_primitive(v)?)),
            ReflectContinuation::JsonParseText{reviver}=>{
                let text = match v {
                    Value::String(s) => s,
                    Value::Utf16String(units) => String::from_utf16_lossy(&units).into(),
                    _ => return Err("InternalError: JSON.parse ToString continuation returned non-string".into()),
                };
                self.vm_json_parse_text(module,text.to_string(),reviver)
            },
            ReflectContinuation::SuppressedMessage{mut args,new_target}=>{
                if args.len()<3{args.resize(3,Value::Undefined);}
                // TemplateToString already ran observable @@toPrimitive,
                // toString/valueOf and any guest exception before arriving.
                if !matches!(v,Value::String(_)|Value::Utf16String(_)){
                    return Err("InternalError: SuppressedError message ToString did not produce string".into());
                }
                args[2]=v;
                self.vm_suppressed_construct_guest(module,args,new_target)
            },
            ReflectContinuation::PortedStringReceiver{method,args}=>
                // Re-enter the FULL builtin dispatch with the coerced text,
                // not just the ported-string sub-dispatch: methods such as
                // `String.substring`/`String.slice` have their own arms there.
                // The receiver is now a primitive string, so the coercion
                // guard cannot re-enter and loop.
                self.call_builtin(module,&method,v,args),
            ReflectContinuation::PortedStringSearch{method,receiver,mut args}=>{
                args[0]=v;
                Ok(BuiltinOutcome::Direct(self.vm_ported_string_method(&method,receiver,&args)?))
            },
            ReflectContinuation::PortedStringRegExpReplaceCoerced=>
                Err("VM continuation required for RegExp replacement".into()),
            ReflectContinuation::StringPad{text,length,fill,max,start,phase}=>match phase{
                0=>self.string_pad_length(module,v,length,fill,start),
                1=>self.string_pad_fill(module,text,v,fill,start),
                2=>self.string_pad_done(text,max,v,start),
                _=>Err("InternalError: invalid StringPad continuation".into()),
            },
            ReflectContinuation::ProxyIntegrity{state,stage}=>self.proxy_integrity_resume(module,state,stage,v),
            ReflectContinuation::IteratorFromProxy{source,iter,next,phase}=>
                self.vm_iterator_from_proxy_resume(module,source,iter,next,phase,v),
            ReflectContinuation::IteratorWrapperReturn{iter}=>
                self.vm_iterator_wrapper_return_after_proxy_get(module,iter,v),
            ReflectContinuation::IteratorProxyStart(mut state)=>{
                state.next=v;
                self.vm_iterator_start_complete(module,state)
            }
            ReflectContinuation::IteratorProxyWork(state)=>
                self.vm_iterator_drive(module,state,Some(v)),
            ReflectContinuation::ProxyCallLookup(state)=>self.proxy_call_lookup(module,state,v),
            ReflectContinuation::ProxyConstructLookup(state)=>self.proxy_construct_lookup(module,state,v),
            ReflectContinuation::ProxyConstructDone=>{
                if !self.reflect_object(&v){return Err("TypeError: construct trap must return an object".into());}
                Ok(BuiltinOutcome::Direct(v))
            }
            ReflectContinuation::ConstructPrototype{target,nt,args}=>self.construct_with_prototype(module,target,nt,args,v),
            ReflectContinuation::ProxyCallDone=>Ok(BuiltinOutcome::Direct(v)),
            ReflectContinuation::ProtoWalk{candidate,depth}=>{
                if matches!(v,Value::Null){
                    return Ok(BuiltinOutcome::Direct(Value::Bool(false)));
                }
                if crate::vm::helpers::same_value_heap(&self.heap,&v,&candidate){
                    return Ok(BuiltinOutcome::Direct(Value::Bool(true)));
                }
                if depth>=256{
                    return Err("RangeError: excessive prototype chain".into());
                }
                self.reflect_suboperation(
                    module,ReflectContinuation::ProtoWalk{candidate,depth:depth+1},
                    "Reflect.getPrototypeOf",vec![v],
                )
            }
            ReflectContinuation::LegacyProtoSetter=>{
                if v!=Value::Bool(true){
                    return Err("TypeError: cannot set prototype".into());
                }
                Ok(BuiltinOutcome::Direct(Value::Undefined))
            }
            ReflectContinuation::LegacyDefine=>{
                if v!=Value::Bool(true){
                    return Err("TypeError: cannot define legacy accessor".into());
                }
                Ok(BuiltinOutcome::Direct(Value::Undefined))
            }
            ReflectContinuation::LegacyLookupDescriptor(state)=>{
                if !matches!(v,Value::Undefined){
                    let field=if state.getter{"get"}else{"set"};
                    return Ok(BuiltinOutcome::Direct(
                        self.vm_get_prop(v,Value::String(field.into()))?
                    ));
                }
                self.reflect_suboperation(
                    module,ReflectContinuation::LegacyLookupPrototype(state.clone()),
                    "Reflect.getPrototypeOf",vec![state.target],
                )
            }
            ReflectContinuation::LegacyLookupPrototype(mut state)=>{
                if matches!(v,Value::Null){
                    return Ok(BuiltinOutcome::Direct(Value::Undefined));
                }
                state.depth+=1;
                if state.depth>256{
                    return Err("RangeError: accessor lookup prototype chain".into());
                }
                state.target=v.clone();
                self.reflect_suboperation(
                    module,ReflectContinuation::LegacyLookupDescriptor(state.clone()),
                    "Reflect.getOwnPropertyDescriptor",vec![v,state.key],
                )
            }
            ReflectContinuation::ObjectEnum{mut state,stage}=>{
                match stage {
                    ObjectEnumStage::Keys=>{
                        state.keys=self.proxy_key_list(v)?;
                        state.index=0;
                        self.vm_object_enum_next(module,state)
                    }
                    ObjectEnumStage::Descriptor=>self.vm_object_enum_descriptor(module,state,v),
                    ObjectEnumStage::Get=>self.vm_object_enum_got(module,state,v),
                }
            }
            ReflectContinuation::ObjectAssign{mut state,stage}=>{
                match stage{
                    ObjectAssignStage::Keys=>{
                        state.keys=self.proxy_key_list(v)?;
                        state.key_index=0;
                        self.object_assign_next_key(module,state)
                    }
                    ObjectAssignStage::Descriptor=>self.object_assign_descriptor(module,state,v),
                    ObjectAssignStage::Get=>self.object_assign_got(module,state,v),
                    ObjectAssignStage::Set=>{
                        if v!=Value::Bool(true){
                            return Err("TypeError: Object.assign target rejected property".into());
                        }
                        state.key_index+=1;
                        self.object_assign_next_key(module,state)
                    }
                }
            }
            ReflectContinuation::JsonStringify{state,phase}=>{
                self.vm_json_stringify_resume(module,state,phase,v)
            }
            ReflectContinuation::JsonRevive{state,phase}=>{
                self.vm_json_revive_resume(module,state,phase,v)
            }
            ReflectContinuation::OwnDescriptorsKeys{source,result}=>{
                let keys=self.proxy_key_list(v)?;
                self.vm_own_descriptors_next(module,OwnDescriptorsState{source,result,keys,index:0})
            }
            ReflectContinuation::OwnDescriptorsItem(mut state)=>{
                if !matches!(v,Value::Undefined){
                    self.vm_own_descriptors_install(&state.result,&state.keys[state.index],v)?;
                }
                state.index+=1;
                self.vm_own_descriptors_next(module,state)
            }
            ReflectContinuation::ProxyOwnCheck{enumerable}=>{
                let found=self.read_normalized_descriptor(v)?;
                Ok(BuiltinOutcome::Direct(Value::Bool(found.is_some_and(|d|!enumerable||d.enumerable==Some(true)))))
            }

            ReflectContinuation::ProxyKeys{state,stage}=>self.proxy_keys_resume(module,state,stage,v),
            ReflectContinuation::ProxySymbols=>{
                let keys=self.proxy_key_list(v)?.into_iter().filter(|v|matches!(v,Value::Symbol(_))).collect();
                Ok(BuiltinOutcome::Direct(self.vm_array_from_values(keys)?))
            }
            ReflectContinuation::ProxyNames=>{
                let keys=self.proxy_key_list(v)?.into_iter().filter(|v|matches!(v,Value::String(_)|Value::Utf16String(_))).collect();
                Ok(BuiltinOutcome::Direct(self.vm_array_from_values(keys)?))
            }
            ReflectContinuation::ProxyEnumStart(target)=>{
                let keys=self.proxy_key_list(v)?;
                self.proxy_enum_next(module,ProxyEnumState{target,keys,result:vec![],index:0})
            }
            ReflectContinuation::ProxyEnumDescriptor(mut state)=>{
                if self.read_normalized_descriptor(v)?.is_some_and(|d|d.enumerable==Some(true)){
                    state.result.push(state.keys[state.index].clone());
                }
                state.index+=1;self.proxy_enum_next(module,state)
            }
            ReflectContinuation::ImportAttrsKeys{owner,spec,attrs}=>
                self.module_proxy_import_keys(module,owner,spec,attrs,v),
            ReflectContinuation::ImportAttrsValue{owner,spec,attrs,keys,index}=>
                self.module_proxy_import_accept_value(module,owner,spec,attrs,keys,index,v),

            ReflectContinuation::ProxyDescriptor{state,stage}=>self.proxy_descriptor_resume(module,state,stage,v),
            ReflectContinuation::ProxyReceiverSet{receiver,key,value}=>{
                let old=self.read_normalized_descriptor(v)?;
                let d=if let Some(old)=old{
                    if old.accessor()||old.writable==Some(false){return Ok(BuiltinOutcome::Direct(Value::Bool(false)));}
                    crate::runtime::object::PropertyDesc{value:Some(value),..Default::default()}
                }else{crate::runtime::object::PropertyDesc{value:Some(value),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()}};
                self.normalized_define_dispatch(module,receiver,key,d)
            }

            ReflectContinuation::ProxyProperty{state,stage}=>self.proxy_property_resume(module,state,stage,v),
            ReflectContinuation::ProxyStrictWrite{strict}=>{
                if strict&&v==Value::Bool(false){return Err("TypeError: proxy rejected property operation".into());}
                Ok(BuiltinOutcome::Direct(v))
            }

            ReflectContinuation::ProxyMeta{state,stage}=>self.resume_proxy_meta(module,state,stage,v),
            ReflectContinuation::ObjectProxyResult(obj)=>{
                if v==Value::Bool(true){Ok(BuiltinOutcome::Direct(obj))}
                else{Err("TypeError: proxy rejected object operation".into())}
            }

            ReflectContinuation::ArrayLocale{state,phase}=>
                self.vm_array_locale_resume(module,state,phase,v),
            ReflectContinuation::ArrayCopyGuest{state,phase}=>
                self.vm_array_copy_guest_resume(module,state,phase,v),
            ReflectContinuation::ArrayFlatDepth{receiver}=>Ok(
                BuiltinOutcome::Direct(self.vm_array_flat(receiver,&[v])?)),
            ReflectContinuation::ArrayFillGuest{state,phase}=>
                self.vm_array_fill_guest_resume(module,state,phase,v),
            ReflectContinuation::ArrayMutationLength{method,target,args,converted}=>{
                if !converted && self.reflect_object(&v){
                    return self.reflect_callback(module,
                        ReflectContinuation::ArrayMutationLength{
                            method,target,args,converted:true,
                        },
                        Value::BuiltinMethod{
                            receiver:Box::new(Value::Null),
                            method:"«InstantRoundNumber»".into(),
                        },
                        Value::Undefined,vec![v]);
                }
                Ok(BuiltinOutcome::Direct(
                    self.vm_array_generic_mutation_preconverted(
                        &method,target,&args,v)?))
            }
            ReflectContinuation::ToLocaleStringCall{receiver}=>{
                if !self.reflect_callable(&v) {
                    return Err("TypeError: toString is not callable".into());
                }
                self.call_function_value(module,v,receiver,vec![])
            }
            ReflectContinuation::ToStringTag{fallback}=>{
                let tag=if let Value::String(s)=v{s.to_string()}else{fallback};
                Ok(BuiltinOutcome::Direct(Value::String(format!("[object {tag}]").into())))
            }
            ReflectContinuation::ArrayLengthNumber{target,desc,first,stage,getter:true}=>self.array_length_number_method(module,target,desc,first,stage,v),
            ReflectContinuation::ArrayLengthNumber{target,desc,first,stage,getter:false}=>self.array_length_number_result(module,target,desc,first,stage,v),
            ReflectContinuation::ArgsLength(state)=>self.reflect_args_length(module,state,v),
            ReflectContinuation::ArgsNumber{state,object,stage,getter:true}=>self.reflect_args_number_method(module,state,object,stage,v),
            ReflectContinuation::ArgsNumber{state,object,stage,getter:false}=>{
                if self.reflect_object(&v){
                    if stage==0{return Err("TypeError: @@toPrimitive returned an object".into());}
                    self.reflect_args_number_lookup(module,state,object,stage+1)
                }else{self.reflect_args_length(module,state,v)}
            }
            ReflectContinuation::ArgsElement(mut state)=>{
                if state.own_keys&&!matches!(v,Value::String(_)|Value::Utf16String(_)|Value::Symbol(_)){return Err("TypeError: ownKeys element must be string or symbol".into());}
                state.values.push(v);
                self.reflect_args_next(module,state)
            }
            ReflectContinuation::Key{method,mut args,stage,getter:true}=>self.reflect_key_method(module,method,args,stage,v),
            ReflectContinuation::Key{method,mut args,stage,getter:false}=>{
                if self.reflect_object(&v){
                    if stage==0{return Err("TypeError: @@toPrimitive returned an object".into());}
                    return self.reflect_key_lookup(module,method,args,stage+1);
                }
                if method=="RegExpToString"{
                    return self.resume_reflect(module,ReflectContinuation::RegExpInput{
                        receiver:args[0].clone(),test:args[2]==Value::Bool(true)},self.regexp_to_string_primitive(v)?);
                }
                if method=="RegExpToNumber"{
                    return self.regexp_index_ready(module,args[0].clone(),args[3].clone(),args[2]==Value::Bool(true),true,v);
                }
                if method=="AtomicsIndex" {
                    let Value::String(op)=&args[0] else{
                        return Err("invalid Atomics ToIndex continuation".into());
                    };
                    let op=op.clone();
                    let mut call_args=args.split_off(2);
                    if call_args.len()<2{
                        return Err("missing Atomics ToIndex arguments".into());
                    }
                    call_args[1]=v;
                    return self.vm_atomics_start(module,&op,call_args,None);
                }
                if method=="AtomicsArg" {
                    let Value::String(op)=&args[0] else{
                        return Err("invalid Atomics operand continuation".into());
                    };
                    let op=op.clone();
                    let idx=match args.get(2){
                        Some(Value::Int(i)) if *i>=0 => *i as usize,
                        _=>return Err("invalid Atomics operand position".into())
                    };
                    // Trailing element is the pre-coercion TypedArrayLength
                    // captured by `vm_atomics_start` before this getter ran.
                    let mut call_args=args.split_off(3);
                    let length_before=match call_args.pop(){
                        Some(Value::Number(l)) if l>=0.0 && l.is_finite()=>Some(l as usize),
                        _=>None,
                    };
                    let slot=call_args.get_mut(idx)
                        .ok_or("missing Atomics continued operand")?;
                    *slot=v;
                    return self.vm_atomics_start(module,&op,call_args,length_before);
                }
                if method=="SemanticToPropertyKey"{
                    return Ok(BuiltinOutcome::Direct(
                        crate::vm::semantic_property::vm_primitive_to_property_key(v)?
                    ));
                }
                if let Some(op)=method.strip_prefix("NumberFormatToNumber:"){
                    if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){return Err("TypeError: Cannot convert BigInt to number".into());}
                    let n=crate::runtime::coercion::primitive_to_number(&v).ok_or("TypeError: expected primitive number argument")??;
                    return self.call_builtin(module,op,args[0].clone(),vec![Value::Number(n)]);
                }
                if let Some(op)=method.strip_prefix("R57Numeric:"){
                    if let Some(width)=op.strip_prefix("bits:"){
                        if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){return Err("TypeError: Cannot convert BigInt to number".into());}
                        let n=crate::runtime::coercion::primitive_to_number(&v).ok_or("TypeError: expected primitive bits argument")??;
                        return self.call_builtin(module,width,Value::Undefined,vec![Value::Number(n),args[2].clone()]);
                    }
                    if let Some(width)=op.strip_prefix("bigint:"){
                        return self.call_builtin(module,width,Value::Undefined,vec![args[0].clone(),v]);
                    }
                    if op=="new:Number"{
                        let BuiltinOutcome::Direct(n)=self.call_builtin(module,"Number",Value::Undefined,vec![v])? else{return Err("InternalError: primitive Number conversion suspended".into());};
                        return Ok(BuiltinOutcome::Direct(self.vm_wrap_primitive(n)?));
                    }
                    return self.call_builtin(module,op,Value::Undefined,vec![v]);
                }
                if method=="StringIteratorToString"{
                    let BuiltinOutcome::Direct(text)=self.vm_finish_string_value(v)? else{
                        return Err("InternalError: String iterator ToString suspended".into());
                    };
                    return Ok(BuiltinOutcome::Direct(self.make_string_iterator_value(text)));
                }
                if let Some(name)=method.strip_prefix("StringWellFormedToString:"){
                    let BuiltinOutcome::Direct(text)=self.vm_finish_string_value(v)? else{
                        return Err("InternalError: String well-formed ToString suspended".into());
                    };
                    return Ok(BuiltinOutcome::Direct(self.vm_string_well_formed(
                        text,name=="String.toWellFormed")?));
                }
                if method=="JSONRawText"{
                    let BuiltinOutcome::Direct(text)=self.vm_finish_string_value(v)? else{
                        return Err("InternalError: rawJSON string conversion suspended".into());
                    };
                    let text=match text{
                        Value::String(s)=>s,
                        Value::Utf16String(u)=>String::from_utf16(&u)
                            .map_err(|_|"SyntaxError: invalid JSON raw text")?.into(),
                        _=>return Err("InternalError: rawJSON ToString did not produce text".into()),
                    };
                    return self.vm_allocate_raw_json(text.to_string());
                }
                if method=="ToStringValue"{return self.vm_finish_string_value(v);}
                if let Some(actual)=method.strip_prefix("StringIndexFirst:"){
                    // The first index argument has completed observable
                    // ToPrimitive. Preserve it and convert any second index
                    // argument in strict left-to-right order.
                    let mut call_args=vec![v];
                    if let Some(second)=args.get(2){call_args.push(second.clone());}
                    return self.call_builtin(module,actual,args[0].clone(),call_args);
                }
                if let Some(actual)=method.strip_prefix("StringIndexSecond:"){
                    return self.call_builtin(module,actual,args[0].clone(),
                        vec![args[2].clone(),v]);
                }
                if method=="StringSubstrToNumberStart"{
                    return self.vm_string_substr_start(module,args[0].clone(),v,args[2].clone());
                }
                if method=="StringSubstrToNumberLength"{
                    return Ok(BuiltinOutcome::Direct(self.vm_string_substr(args[0].clone(),args[2].clone(),v)?));
                }
                if matches!(method.as_str(),"InstantPrimitive"|"TemporalEpoch:RoundNumber"|"R57StringPrimitive"){
                    return Ok(BuiltinOutcome::Direct(v));
                }
                if method=="TemporalEpoch:Milliseconds"{return self.temporal_epoch_milliseconds(v);}
                if let Some(name)=method.strip_prefix("TemporalEpoch:"){
                    return self.temporal_construct_guest(module,name,vec![v]);
                }
                args[1]=if let Some(digits)=crate::vm::helpers::bigint_digits(&self.heap,&v){Value::String(digits.into())}else{crate::runtime::property_key::primitive_key(v)?};
                self.vm_reflect_call(module,&method,&args)
            }
            ReflectContinuation::DescriptorHas{target,key,source,field,desc,proxy_result}=>{
                if v==Value::Bool(false){return self.reflect_descriptor_next(module,target,key,source,field+1,desc,proxy_result);}
                let names=["enumerable","configurable","value","writable","get","set"];
                let args=vec![source.clone(),Value::String(names[field].into())];
                self.reflect_suboperation(module,ReflectContinuation::Descriptor{target,key,source,field,desc,proxy_result},"Reflect.get",args)
            }
            ReflectContinuation::Descriptor{target,key,source,field,mut desc,proxy_result}=>{
                match field{
                    0=>desc.enumerable=Some(crate::vm::helpers::to_boolean_heap(&self.heap,&v)),
                    1=>desc.configurable=Some(crate::vm::helpers::to_boolean_heap(&self.heap,&v)),
                    2=>desc.value=Some(v),
                    3=>desc.writable=Some(crate::vm::helpers::to_boolean_heap(&self.heap,&v)),
                    4|5=>{
                        if !matches!(v,Value::Undefined)&&!self.reflect_callable(&v){return Err("TypeError: descriptor accessor is not callable".into());}
                        if field==4{desc.get=Some(v);}else{desc.set=Some(v);}
                    }
                    _=>return Err("invalid Reflect descriptor continuation".into()),
                }
                self.reflect_descriptor_next(module,target,key,source,field+1,desc,proxy_result)
            }
        }
    }
}

impl Interpreter {
    /// Reflect uses the same ordinary property operations as Object, but
    /// preserves the internal Boolean result rather than throwing on rejection.
    pub(crate) fn vm_reflect_call(&mut self,module:&BytecodeModule,method:&str,args:&[Value])->Result<BuiltinOutcome,String>{
        use crate::runtime::object::PropertyDesc;
        use crate::vm::ops_classes::PropOutcome;
        use crate::vm::helpers::{to_prop_key,prop_key,prop_key_name,bigint_digits,proto_of};
        let arg=|i:usize|args.get(i).cloned().unwrap_or(Value::Undefined);
        let target=arg(0);
        let is_object=|vm:&Interpreter,v:&Value|matches!(v,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..}) && bigint_digits(&vm.heap,v).is_none();
        let direct=|v|Ok(BuiltinOutcome::Direct(v));
        if !is_object(self,&target){return Err("TypeError: Reflect target must be an object".into());}
        if self.vm_is_proxy(&target){
            if let Some(op)=ProxyMetaOp::from_method(method){return self.proxy_meta_start(module,op,target,arg(1));}
        }

        if matches!(method,"Reflect.get"|"Reflect.set"|"Reflect.has"|"Reflect.deleteProperty"|"Reflect.defineProperty"|"Reflect.getOwnPropertyDescriptor"){
            let key=arg(1);
            if self.reflect_object(&key){return self.reflect_key_lookup(module,method.into(),args.to_vec(),0);}
            if let Some(digits)=bigint_digits(&self.heap,&key){
                let mut args=args.to_vec();args[1]=Value::String(digits.into());
                return self.vm_reflect_call(module,method,&args);
            }
        }
        if self.vm_is_proxy(&target){
            if matches!(method,"Reflect.get"|"Reflect.set"|"Reflect.has"|"Reflect.deleteProperty"){
                return self.proxy_property_start(module,method,args);
            }
            if method=="Reflect.getOwnPropertyDescriptor"{return self.proxy_descriptor_start(module,target,arg(1),Value::Undefined,true);}
            if method=="Reflect.ownKeys"{return self.vm_proxy_own_keys(module,target);}
        }
        match method{
            "Reflect.get"=>{
                let key=to_prop_key(arg(1))?;
                let receiver=args.get(2).cloned().unwrap_or_else(||target.clone());
                let outcome=if matches!(target,Value::Object(_)){
                    match self.vm_get_until_proxy(target,&key,receiver.clone())?{
                        Ok(outcome)=>outcome,
                        Err(p)=>return self.vm_reflect_call(module,"Reflect.get",&[Value::Object(p),key,receiver]),
                    }
                }else{self.vm_get_with_receiver(target,key,receiver)?};
                match outcome{
                    PropOutcome::Value(v)=>direct(v),
                    PropOutcome::Getter(f,recv)=>self.call_function_value(module,f,recv,vec![]),
                }
            }
            "Reflect.has"=>{
                let key=to_prop_key(arg(1))?;
                let mut has=match self.vm_has_prop_until_proxy(target.clone(),&key)?{
                    Ok(b)=>b,
                    Err(p)=>return self.vm_reflect_call(module,"Reflect.has",&[Value::Object(p),key]),
                };
                if matches!(&target,Value::BuiltinMethod{method,..} if method=="Reflect"||method.starts_with("Reflect.")){
                    has|=!matches!(self.vm_object_get_own_property_descriptor(target,key)?,Value::Undefined);
                }
                direct(Value::Bool(has))
            }
            "Reflect.deleteProperty"=>{
                let key=to_prop_key(arg(1))?;
                if !matches!(target,Value::Object(_)) && !matches!(&target,Value::BuiltinMethod{method,..}
                    if method.starts_with("Reflect.")||method=="Object"||method=="$262.IsHTMLDDA"){
                    return Err("TypeError: intrinsic delete requires dispatch".into());
                }
                direct(Value::Bool(self.vm_del_prop(target,key)?))
            }
            "Reflect.defineProperty"=>{
                let key=to_prop_key(arg(1))?;
                let desc=arg(2);
                if !is_object(self,&desc){return Err("TypeError: property descriptor must be an object".into());}
                // Single observable pass; do not probe then replay getters.
                self.reflect_descriptor_next(module,target,key,desc,0,PropertyDesc::default(),None)
            }
            "Reflect.getOwnPropertyDescriptor"=>direct(self.vm_object_get_own_property_descriptor(target,to_prop_key(arg(1))?)?),
            "Reflect.getPrototypeOf"=>direct(self.vm_object_get_prototype_of(target)?),
            "Reflect.setPrototypeOf"=>{
                let p=arg(1);
                if !matches!(p,Value::Null) && !is_object(self,&p) && !matches!(p,Value::BuiltinMethod{..}) {return Err("TypeError: invalid prototype".into());}
                let Value::Object(o)=target else{return Err("TypeError: intrinsic prototype mutation requires dispatch".into());};
                // A callable prototype cannot be expressed as a heap link, so
                // the ordinary comparisons below cannot decide it. ES only
                // requires the prototype to be an Object (a builtin function
                // is one), and a CLASS object stores its superclass in the
                // «super» slot that `vm_set_proto` retargets — so the answer
                // is true exactly there.
                if matches!(p,Value::BuiltinMethod{..}) {
                    let ok=crate::vm::helpers::shape_name_of(&self.heap,o).as_deref()==Some("Class");
                    if ok { self.vm_set_proto(Value::Object(o),p)?; return direct(Value::Bool(true)); }
                    // Legal per ES but unrepresentable here; refuse so the
                    // driver answers with the reference interpreter rather
                    // than reporting a spec-violating `false`.
                    return Err("callable prototype storage requires dispatch".into());
                }
                let desired=match p{Value::Null=>None,Value::Object(p)=>Some(p),_=>return Err("TypeError: callable prototype storage requires dispatch".into())};
                let h=heap_get(&self.heap,o)?;
                if proto_of(h)==desired{return direct(Value::Bool(true));}
                if self.builtin_protos.get("ObjectPrototype")==Some(&o) || !crate::runtime::object::is_extensible(h)
                    || !crate::runtime::object::ordinary_proto_change_is_acyclic(&self.heap,o,desired){
                    return direct(Value::Bool(false));
                }
                self.vm_set_proto(Value::Object(o),p)?;
                direct(Value::Bool(true))
            }
            "Reflect.isExtensible"=>direct(self.vm_object_integrity(target,"isExtensible")?),
            "Reflect.preventExtensions"=>{
                self.vm_object_integrity(target,"preventExtensions")?;
                direct(Value::Bool(true))
            }
            "Reflect.ownKeys"=>direct(self.vm_reflect_own_keys(target)?),
            "Reflect.set"=>{
                let key=to_prop_key(arg(1))?;
                let name=prop_key_name(&prop_key(&key)?);
                let val=arg(2);
                let recv=args.get(3).cloned().unwrap_or_else(||target.clone());
                // IntegerIndexedElementSet performs ToNumber/ToBigInt BEFORE
                // checking that its index remains in range. That conversion
                // may execute arbitrary guest code (including resizing RABs).
                // Do not call ta_primitive_bits synchronously on an object:
                // suspend with rooted operands and reenter after ToPrimitive.
                // Ordinary named property writes retain their existing path.
                if let Value::Object(o)=&target {
                    let typed_name=crate::vm::helpers::shape_name_of(&self.heap,*o)
                        .filter(|sn|crate::vm::helpers::is_typed_array_name(sn));
                    if let (Some(sn),Some(index))=(typed_name,
                            crate::runtime::property_key::canonical_numeric_index(&name)) {
                        // Different receiver: invalid numeric index succeeds
                        // without ToNumber; a valid one uses OrdinarySet.
                        if recv!=target {
                            if crate::runtime::property_key::valid_integer_index(
                                index,self.ta_length(*o)).is_none(){
                                return direct(Value::Bool(true));
                            }
                        } else {
                        if self.reflect_object(&val){
                            return self.reflect_callback(module,
                                ReflectContinuation::TypedArrayNumericSet{
                                    target:target.clone(),key:Value::String(name.clone().into()),receiver:recv,
                                },Value::BuiltinMethod{receiver:Box::new(Value::Null),
                                    // Reuse the existing NUMBER-hint ToPrimitive
                                    // continuation (even for BigInt elements); it
                                    // returns a primitive, not an eager Number.
                                    method:"«InstantRoundNumber»".into()},
                                Value::Undefined,vec![val]);
                        }
                        // Conversion precedes bounds validation: a guest
                        // valueOf may resize this very buffer. The direct
                        // element writer uses the *current* view length and
                        // discards out-of-bounds writes while returning true.
                        let slot=crate::runtime::property_key::valid_integer_index(
                            index,self.ta_length(*o)).unwrap_or(usize::MAX);
                        self.ta_set_elem(&sn,*o,slot,val)?;
                        return direct(Value::Bool(true));
                        }
                    }
                }
                // OrdinarySetWithOwnDescriptor: first descriptor on the
                // target chain decides. Never call the receiver's setter
                // for a writable data descriptor on the target.
                let mut cur=target;
                let mut desc=Value::Undefined;
                for _ in 0..=self.heap.object_count(){
                    if matches!(cur,Value::Null){break;}
                    // OrdinarySet delegates to the first exotic prototype
                    // with the original receiver, not the prototype itself.
                    if self.vm_is_proxy(&cur){
                        return self.vm_reflect_call(module,"Reflect.set",&[cur,key,val,recv]);
                    }
                    if matches!(&cur,Value::Object(o) if self.is_module_namespace(*o)){return direct(Value::Bool(false));}
                    desc=self.vm_object_get_own_property_descriptor(cur.clone(),key.clone())?;
                    if !matches!(desc,Value::Undefined){break;}
                    cur=self.vm_object_get_prototype_of(cur)?;
                }
                if !matches!(desc,Value::Undefined){
                    if self.vm_has_own_prop(desc.clone(),Value::String("set".into()))?{
                        let f=self.vm_get_prop(desc,Value::String("set".into()))?;
                        if matches!(f,Value::Undefined){return direct(Value::Bool(false));}
                        // Guest callback resumes through the caller's normal
                        // call continuation. A setter return value is ignored.
                        return self.reflect_callback(module,ReflectContinuation::SetDone,f,recv,vec![val]);
                    }
                    if self.vm_get_prop(desc,Value::String("writable".into()))?==Value::Bool(false){
                        return direct(Value::Bool(false));
                    }
                }
                if self.vm_is_proxy(&recv){
                    return self.reflect_suboperation(module,ReflectContinuation::ProxyReceiverSet{receiver:recv.clone(),key:key.clone(),value:val},"Reflect.getOwnPropertyDescriptor",vec![recv,key]);
                }
                let Value::Object(o)=recv else{return direct(Value::Bool(false));};
                if bigint_digits(&self.heap,&Value::Object(o)).is_some(){return direct(Value::Bool(false));}
                let existing=self.vm_object_get_own_property_descriptor(Value::Object(o),key)?;
                let d=if matches!(existing,Value::Undefined){
                    PropertyDesc{value:Some(val),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default()}
                }else{
                    if self.vm_has_own_prop(existing.clone(),Value::String("set".into()))? ||
                        self.vm_get_prop(existing,Value::String("writable".into()))?==Value::Bool(false){return direct(Value::Bool(false));}
                    PropertyDesc{value:Some(val),..Default::default()}
                };
                if name=="length" && crate::vm::helpers::is_array(&self.heap,o)
                    && d.value.as_ref().is_some_and(|v|self.reflect_object(v)){
                    return self.normalized_define_dispatch(module,Value::Object(o),Value::String(name.into()),d);
                }
                match self.vm_apply_normalized_descriptor(o,&name,&d)?{
                    Some(b)=>direct(Value::Bool(b)),
                    None=>Err("TypeError: Reflect.set exotic receiver requires dispatch".into()),
                }
            }
            "Reflect.apply"|"Reflect.construct"=>{
                let callable=self.reflect_callable(&target);
                let construct=method=="Reflect.construct";
                let nt=if construct{args.get(2).cloned().unwrap_or_else(||target.clone())}else{Value::Undefined};
                if construct{
                    if !crate::vm::ops_classes::is_constructor_value(&self.heap,&target)||!crate::vm::ops_classes::is_constructor_value(&self.heap,&nt){
                        return Err("TypeError: Reflect.construct requires constructors".into());
                    }
                }else if !callable{return Err("TypeError: Reflect.apply target must be callable".into());}
                let list=arg(if construct{1}else{2});
                if !is_object(self,&list){return Err("TypeError: Reflect arguments list must be an object".into());}
                self.reflect_args_start(module,ReflectArgs{
                    target,receiver:if construct{nt}else{arg(1)},source:list,
                    construct,own_keys:false,length:0,values:Vec::new(),
                })
            }
            _=>Err("unknown Reflect method".into()),
        }
    }
}

mod regexp_vm_materialize {
use crate::{ir::types::{ElemKind,Type},runtime::{object::set_proto_link,regexp::Match,value::Value},vm::Interpreter};
fn named(m: &Match) -> Vec<(String, Option<usize>)> {
    let mut pairs: Vec<(String, Option<usize>)> = Vec::new();
    for (name, idx) in &m.names {
        let capture = m.groups.get(*idx).and_then(|v| v.as_ref()).map(|_| *idx);
        if let Some(p) = pairs.iter_mut().find(|p| p.0 == *name) {
            if capture.is_some() {
                p.1 = capture;
            }
        } else {
            pairs.push((name.clone(), capture));
        }
    }
    pairs
}
fn array(vm: &mut Interpreter, values: Vec<Value>) -> Result<Value, String> {
    let a = vm.vm_new_array(0)?;
    vm.vm_array_push_multi(a.clone(), values)?;
    Ok(a)
}
fn named_object(vm: &mut Interpreter, pairs: Vec<(String, Value)>) -> Result<Value, String> {
    if pairs.is_empty() {
        return Ok(Value::Undefined);
    }
    let shape = vm.heap.create_shape(
        "Object".into(),
        pairs.iter().map(|p| p.0.clone()).collect(),
        vec![Type::JxValue; pairs.len()],
        0,
        ElemKind::PackedObject,
    );
    let o = vm.heap.try_allocate(shape, pairs.len())?;
    let h = vm.heap.get_mut(o);
    h.fields = pairs.into_iter().map(|p| p.1).collect();
    set_proto_link(h, None);
    Ok(Value::Object(o))
}
fn put(vm: &mut Interpreter, o: &Value, key: &str, val: Value) -> Result<(), String> {
    // All callers create fresh unexposed dense arrays. CreateDataProperty
    // must not invoke inherited setters. Reuse the canonical named sidecar.
    let r = o.as_object().ok_or("InternalError: match array expected")?;
    let h = vm.heap.get(r);
    let shape = vm
        .heap
        .get_shape(h.shape_id)
        .ok_or("InternalError: match array shape missing")?;
    if shape.name != "Array"
        || !shape.field_names.is_empty()
        || vm.heap.array_named_property(r, key).is_some()
    {
        return Err("InternalError: nonfresh match property".into());
    }
    vm.heap.set_array_named_property(
        r,
        key.into(),
        crate::runtime::object::PropertyDesc {
            value: Some(val),
            writable: Some(true),
            enumerable: Some(true),
            configurable: Some(true),
            ..Default::default()
        },
    );
    Ok(())
}
/// Must be called only AFTER required lastIndex Set succeeds and legacy
/// RegExp statics are recorded. Never materialize on the boolean-only path.
pub fn materialize(
    vm: &mut Interpreter,
    subject: &[u16],
    m: &Match,
    indices: bool,
) -> Result<Value, String> {
    let mut captures = Vec::with_capacity(m.groups.len());
    for g in &m.groups {
        captures.push(match *g {
            Some((a, b)) => Value::from_utf16_units(
                subject
                    .get(a..b)
                    .ok_or("InternalError: invalid matcher range")?
                    .to_vec(),
            ),
            None => Value::Undefined,
        });
    }
    let names = named(m);
    let groups = named_object(
        vm,
        names
            .iter()
            .map(|(n, i)| {
                (
                    n.clone(),
                    i.map(|i| captures[i].clone()).unwrap_or(Value::Undefined),
                )
            })
            .collect(),
    )?;
    let arr = array(vm, captures)?;
    put(vm, &arr, "index", Value::Number(m.start as f64))?;
    put(vm, &arr, "input", Value::from_utf16_units(subject.to_vec()))?;
    put(vm, &arr, "groups", groups)?;
    if indices {
        let mut pairs = Vec::new();
        for g in &m.groups {
            pairs.push(match *g {
                Some((a, b)) => array(vm, vec![Value::Number(a as f64), Value::Number(b as f64)])?,
                None => Value::Undefined,
            });
        }
        // MakeIndicesArray aliases the corresponding indexed pair.
        let groups = named_object(
            vm,
            names
                .iter()
                .map(|(n, i)| {
                    (
                        n.clone(),
                        i.map(|i| pairs[i].clone()).unwrap_or(Value::Undefined),
                    )
                })
                .collect(),
        )?;
        let ix = array(vm, pairs)?;
        put(vm, &ix, "groups", groups)?;
        put(vm, &arr, "indices", ix)?;
    }
    Ok(arr)
}


}


// Fully VM-native, resumable Object.getOwnPropertyDescriptors enumeration.
impl Interpreter {
    fn vm_own_descriptors_install(
        &mut self,result:&Value,key:&Value,descriptor:Value
    )->Result<(),String>{
        let Value::Object(o)=result else{
            return Err("invalid Object.getOwnPropertyDescriptors result".into());
        };
        let k=crate::vm::helpers::prop_key_name(&crate::vm::helpers::prop_key(key)?);
        let d=crate::runtime::object::PropertyDesc{
            value:Some(descriptor),writable:Some(true),enumerable:Some(true),
            configurable:Some(true),..Default::default()
        };
        match self.vm_apply_normalized_descriptor(*o,&k,&d)?{
            Some(true)=>Ok(()),
            _=>Err("cannot create Object.getOwnPropertyDescriptors result".into())
        }
    }
    fn vm_own_descriptors_next(
        &mut self,module:&BytecodeModule,state:OwnDescriptorsState
    )->Result<BuiltinOutcome,String>{
        if state.index>=state.keys.len(){
            return Ok(BuiltinOutcome::Direct(state.result));
        }
        let key=state.keys[state.index].clone();
        let source=state.source.clone();
        self.reflect_suboperation(
            module,ReflectContinuation::OwnDescriptorsItem(state),
            "Reflect.getOwnPropertyDescriptor",vec![source,key]
        )
    }
}


// VM-only Object.assign: one observable operation at a time, resumable
// through proxy traps and guest getter/setter callbacks. The pending state
// traces every source, target, and collected key across moving GC.
impl Interpreter {
    fn object_assign_next_source(
        &mut self,module:&BytecodeModule,mut state:ObjectAssignState
    )->Result<BuiltinOutcome,String>{
        while state.source_index<state.sources.len(){
            let source=state.sources[state.source_index].clone();
            if matches!(source,Value::Null|Value::Undefined){
                state.source_index+=1;continue;
            }
            if matches!(source,Value::String(_)|Value::Utf16String(_)){
                let names=Self::primitive_string_names(&source,false)
                    .ok_or("missing Object.assign source string keys")?;
                state.keys=names.into_iter().map(|s| Value::String(s.into())).collect();
                state.key_index=0;
                return self.object_assign_next_key(module,state);
            }
            if !self.reflect_object(&source){
                // Number, Boolean, Symbol primitives have no own keys.
                state.source_index+=1;continue;
            }
            return self.reflect_suboperation(
                module,ReflectContinuation::ObjectAssign{
                    state,stage:ObjectAssignStage::Keys,
                },"Reflect.ownKeys",vec![source],
            );
        }
        Ok(BuiltinOutcome::Direct(state.target))
    }
    fn object_assign_next_key(
        &mut self,module:&BytecodeModule,mut state:ObjectAssignState
    )->Result<BuiltinOutcome,String>{
        if state.key_index>=state.keys.len(){
            state.source_index+=1;
            state.keys.clear();
            state.key_index=0;
            return self.object_assign_next_source(module,state);
        }
        let source=state.sources[state.source_index].clone();
        let key=state.keys[state.key_index].clone();
        if !self.reflect_object(&source){
            let descriptor=self.vm_object_get_own_property_descriptor(source,key)?;
            return self.object_assign_descriptor(module,state,descriptor);
        }
        self.reflect_suboperation(
            module,ReflectContinuation::ObjectAssign{
                state,stage:ObjectAssignStage::Descriptor,
            },"Reflect.getOwnPropertyDescriptor",vec![source,key],
        )
    }
    fn object_assign_descriptor(
        &mut self,module:&BytecodeModule,mut state:ObjectAssignState,
        descriptor:Value
    )->Result<BuiltinOutcome,String>{
        if matches!(descriptor,Value::Undefined)
            ||self.vm_get_prop(descriptor.clone(),Value::String("enumerable".into()))?
                !=Value::Bool(true){
            state.key_index+=1;
            return self.object_assign_next_key(module,state);
        }
        let source=state.sources[state.source_index].clone();
        let key=state.keys[state.key_index].clone();
        if !self.reflect_object(&source){
            // String exotic own indices are immutable data descriptors.
            // Their descriptor value is the original UTF-16 code unit;
            // vm_get_prop on an unboxed primitive is not a [[Get]] object.
            let v=self.vm_get_prop(descriptor,Value::String("value".into()))?;
            return self.object_assign_got(module,state,v);
        }
        self.reflect_suboperation(
            module,ReflectContinuation::ObjectAssign{
                state,stage:ObjectAssignStage::Get,
            },"Reflect.get",vec![source,key],
        )
    }
    fn object_assign_got(
        &mut self,module:&BytecodeModule,state:ObjectAssignState,
        value:Value
    )->Result<BuiltinOutcome,String>{
        let target=state.target.clone();
        let key=state.keys[state.key_index].clone();
        self.reflect_suboperation(
            module,ReflectContinuation::ObjectAssign{
                state,stage:ObjectAssignStage::Set,
            },"Reflect.set",vec![target,key,value],
        )
    }
}


// Native Object.values/entries EnumerateOwnProperties: own keys are snapped
// once, but each descriptor and [[Get]] runs in order and may invoke guest
// accessors or proxy traps. No callback is replayed across suspension.
impl Interpreter {
    fn vm_json_set_parsed_prototypes(
        &mut self,root:&Value,object_proto:ObjectRef,array_proto:ObjectRef
    ){
        // JSON has no cycles or shared object aliases; walk the parser's
        // freshly allocated tree without executing user code or allocating
        // new VM heap objects (no GC or moving-reference hazard).
        let Value::Object(start)=root else{return};
        let mut pending=vec![*start];
        while let Some(o)=pending.pop(){
            let h=self.heap.get(o);
            let shape=self.heap.get_shape(h.shape_id).map(|sh|sh.name.as_str());
            let target=match shape{
                Some("Object")=>object_proto,
                Some("Array")=>array_proto,
                _=>continue,
            };
            let children=h.fields.iter().filter_map(|v|
                if let Value::Object(child)=v{Some(*child)}else{None}
            ).collect::<Vec<_>>();
            pending.extend(children);
            crate::vm::helpers::set_proto_link(self.heap.get_mut(o),Some(target));
        }
    }
    fn vm_allocate_raw_json(&mut self,text:String)->Result<BuiltinOutcome,String>{
        // JSON.rawJSON: whitespace at either end is forbidden, and the JSON
        // text must be an ECMA-404 *primitive*. This parses to validate only;
        // the exact original text is preserved for JSON.stringify.
        if text.is_empty() || matches!(text.as_bytes()[0],b' '|b'\t'|b'\r'|b'\n')
            || matches!(*text.as_bytes().last().unwrap(),b' '|b'\t'|b'\r'|b'\n'){
            return Err("SyntaxError: invalid JSON raw text".into());
        }
        let parsed:serde_json::Value=serde_json::from_str(&text)
            .map_err(|_|"SyntaxError: invalid JSON raw text")?;
        if matches!(parsed,serde_json::Value::Array(_)|serde_json::Value::Object(_)){
            return Err("SyntaxError: rawJSON requires JSON primitive".into());
        }
        let shape=self.heap.create_shape("RawJSON".into(),vec!["rawJSON".into()],
            vec![crate::vm::helpers::dynamic_field_type()],0,
            crate::ir::types::ElemKind::PackedObject);
        let o=self.heap.try_allocate(shape,1)?;
        self.heap.get_mut(o).fields[0]=Value::String(text.into());
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o),None);
        crate::runtime::object::prevent_extensions(self.heap.get_mut(o));
        self.property_attrs.insert((o.0,"rawJSON".into()),(false,true,false));
        Ok(BuiltinOutcome::Direct(Value::Object(o)))
    }
    fn vm_object_enum_next(
        &mut self,module:&BytecodeModule,mut state:ObjectEnumState
    )->Result<BuiltinOutcome,String>{
        while state.index<state.keys.len(){
            if matches!(state.keys[state.index],Value::Symbol(_)){
                state.index+=1;continue;
            }
            let target=state.target.clone();
            let key=state.keys[state.index].clone();
            if !self.reflect_object(&target){
                let desc=self.vm_object_get_own_property_descriptor(target,key)?;
                return self.vm_object_enum_descriptor(module,state,desc);
            }
            return self.reflect_suboperation(
                module,ReflectContinuation::ObjectEnum{
                    state,stage:ObjectEnumStage::Descriptor,
                },"Reflect.getOwnPropertyDescriptor",vec![target,key],
            )
        }
        Ok(BuiltinOutcome::Direct(self.vm_array_from_values(state.values)?))
    }
    fn vm_object_enum_descriptor(
        &mut self,module:&BytecodeModule,mut state:ObjectEnumState,
        descriptor:Value
    )->Result<BuiltinOutcome,String>{
        if self.read_normalized_descriptor(descriptor.clone())?
            .is_none_or(|d|d.enumerable!=Some(true)){
            state.index+=1;return self.vm_object_enum_next(module,state);
        }
        let target=state.target.clone();
        let key=state.keys[state.index].clone();
        if !self.reflect_object(&target) {
            let v=self.vm_get_prop(descriptor,Value::String("value".into()))?;
            return self.vm_object_enum_got(module,state,v);
        }
        self.reflect_suboperation(
            module,ReflectContinuation::ObjectEnum{
                state,stage:ObjectEnumStage::Get,
            },"Reflect.get",vec![target,key],
        )
    }
    fn vm_object_enum_got(
        &mut self,module:&BytecodeModule,mut state:ObjectEnumState,value:Value
    )->Result<BuiltinOutcome,String>{
        if state.entries {
            let key=state.keys[state.index].clone();
            state.values.push(self.vm_array_from_values(vec![key,value])?);
        } else {
            state.values.push(value);
        }
        state.index+=1;
        self.vm_object_enum_next(module,state)
    }

    // -----------------------------------------------------------------
    // JSON.stringify (ES §24.5.2) — resumable
    // -----------------------------------------------------------------

    /// `JSON.stringify(value, replacer, space)`. Starts the state machine; the
    /// common case (no `toJSON`, no replacer, no accessor, no Proxy) never
    /// parks, so it runs to completion in this one call.
    pub(crate) fn vm_json_stringify_start(
        &mut self,module:&BytecodeModule,value:Value,replacer:Value,space:Value,
    )->Result<BuiltinOutcome,String>{
        // Replacer construction must precede space conversion; each Get of
        // a Proxy/array element and ToString of a boxed item may run guest
        // JavaScript. Never call these from an eager Rust loop.
        let replacer_fn=if self.reflect_callable(&replacer){
            Some(replacer.clone())
        }else{None};
        let property_list_replacer=if replacer_fn.is_none()
            && self.vm_json_is_array(&replacer)? { Some(replacer) } else { None };
        let holder=self.json_root_holder(value);
        let state=JsonStringifyState{
            stack:Vec::new(),replacer_fn,
            replacer_list:property_list_replacer.as_ref().map(|_|Vec::new()),
            holder,gap:String::new(),result:None,pending_bigint:None,
            property_list_replacer,property_list_space:Some(space),
            property_list_len:None,property_list_index:0,
        };
        self.vm_json_replacer_prelude(module,state)
    }

    /// Get the replacer array's observable length and each indexed element.
    /// `Reflect.get` resolves accessors, inherited properties, and Proxy
    /// traps without losing a guest call when the VM suspends. The walk is
    /// iterative: a replacer array with a very large `length` must not build
    /// one nested resume per element either.
    fn vm_json_replacer_prelude(
        &mut self,module:&BytecodeModule,mut state:JsonStringifyState,
    )->Result<BuiltinOutcome,String>{
        loop{
            let Some(replacer)=state.property_list_replacer.clone() else{
                return self.vm_json_stringify_after_replacer(module,state);
            };
            if state.property_list_len.is_none(){
                match self.json_parked(module,
                    ReflectContinuation::JsonStringify{
                        state,phase:JsonStringifyPhase::PropertyListLength,
                    },
                    JsonStepAction::Reflect{method:"Reflect.get",
                        args:vec![replacer,Value::String("length".into())]})?{
                    JsonParked::Answered{value,cont}=>{
                        state=json_stringify_state(cont)?;
                        // An object length runs observable ToNumber before
                        // ToLength clamps it (ES §7.1.20).
                        if self.reflect_object(&value){
                            match self.json_parked(module,
                                ReflectContinuation::JsonStringify{
                                    state,phase:JsonStringifyPhase::PropertyListLengthNumber,
                                },
                                JsonStepAction::Call{f:json_number_marker(),
                                    recv:Value::Undefined,argv:vec![value]})?{
                                JsonParked::Answered{value,cont}=>{
                                    state=json_stringify_state(cont)?;
                                    state.property_list_len=
                                        Some(self.json_replacer_length(&value)?);
                                }
                                JsonParked::Parked=>return Ok(BuiltinOutcome::Pushed),
                                JsonParked::Raise(v)=>return Ok(BuiltinOutcome::Raise(v)),
                            }
                        }else{
                            state.property_list_len=Some(self.json_replacer_length(&value)?);
                        }
                    }
                    JsonParked::Parked=>return Ok(BuiltinOutcome::Pushed),
                    JsonParked::Raise(v)=>return Ok(BuiltinOutcome::Raise(v)),
                }
                continue;
            }
            let len=state.property_list_len.unwrap_or(0);
            if state.property_list_index>=len{
                state.property_list_replacer=None;
                return self.vm_json_stringify_after_replacer(module,state);
            }
            let key=Value::String(state.property_list_index.to_string().into());
            match self.json_parked(module,
                ReflectContinuation::JsonStringify{
                    state,phase:JsonStringifyPhase::PropertyListItem,
                },
                JsonStepAction::Reflect{method:"Reflect.get",args:vec![replacer,key]})?{
                JsonParked::Answered{value,cont}=>{
                    state=json_stringify_state(cont)?;
                    // A boxed item runs observable ToString before it can
                    // name a property.
                    let wrapper=self.json_unbox(&value).is_some_and(|primitive|
                        matches!(primitive,Value::String(_)|Value::Utf16String(_)|
                            Value::Int(_)|Value::Float(_)|Value::Number(_)));
                    if wrapper{
                        match self.json_parked(module,
                            ReflectContinuation::JsonStringify{
                                state,phase:JsonStringifyPhase::PropertyListItemString,
                            },
                            JsonStepAction::Call{f:json_to_string_marker(),
                                recv:Value::Undefined,argv:vec![value]})?{
                            JsonParked::Answered{value,cont}=>{
                                state=json_stringify_state(cont)?;
                                self.json_replacer_push_name(&mut state,value);
                                state.property_list_index+=1;
                            }
                            JsonParked::Parked=>return Ok(BuiltinOutcome::Pushed),
                            JsonParked::Raise(v)=>return Ok(BuiltinOutcome::Raise(v)),
                        }
                    }else{
                        self.json_replacer_push_name(&mut state,value);
                        state.property_list_index+=1;
                    }
                }
                JsonParked::Parked=>return Ok(BuiltinOutcome::Pushed),
                JsonParked::Raise(v)=>return Ok(BuiltinOutcome::Raise(v)),
            }
        }
    }

    /// ToLength of an observed replacer-array length, with the ES size limit.
    fn json_replacer_length(&self,v:&Value)->Result<usize,String>{
        let len=self.vm_json_to_length(v)?;
        if len>JSON_REVIVE_KEY_LIMIT{
            return Err("RangeError: JSON replacer length limit".into());
        }
        Ok(len)
    }

    /// Append a converted PropertyList name, deduplicate in first-seen order.
    fn json_replacer_push_name(&self,state:&mut JsonStringifyState,v:Value){
        let name=match &v{
            Value::String(s)=>Some(s.to_string()),
            Value::Utf16String(units)=>Some(String::from_utf16_lossy(units)),
            Value::Int(i)=>Some(i.to_string()),
            Value::Float(n)|Value::Number(n)=>
                Some(crate::vm::helpers::js_number_to_string(*n)),
            _=>None,
        };
        if let (Some(name),Some(list))=(name,state.replacer_list.as_mut()){
            if !list.iter().any(|v|matches!(v,Value::String(s) if *s==name)){
                list.push(Value::String(name.into()));
            }
        }
    }

    /// Append a converted PropertyList name, deduplicate in first-seen order,
    /// and continue reading the replacer without repeating effects.
    fn vm_json_replacer_add_name(
        &mut self,module:&BytecodeModule,mut state:JsonStringifyState,v:Value,
    )->Result<BuiltinOutcome,String>{
        self.json_replacer_push_name(&mut state,v);
        state.property_list_index+=1;
        self.vm_json_replacer_prelude(module,state)
    }

    fn vm_json_stringify_after_replacer(
        &mut self,module:&BytecodeModule,mut state:JsonStringifyState,
    )->Result<BuiltinOutcome,String>{
        let space=state.property_list_space.take().unwrap_or(Value::Undefined);
        let boxed=self.json_unbox(&space).and_then(|v|match v{
            Value::Int(_)|Value::Float(_)|Value::Number(_)=>Some(true),
            Value::String(_)|Value::Utf16String(_)=>Some(false),
            _=>None,
        });
        if let Some(number)=boxed{
            let marker=if number{"«InstantRoundNumber»"}else{"TemplateToString"};
            return self.reflect_callback(module,
                ReflectContinuation::JsonStringify{
                    state,phase:JsonStringifyPhase::Space{number},
                },
                Value::BuiltinMethod{receiver:Box::new(Value::Null),method:marker.into()},
                Value::Undefined,vec![space]);
        }
        state.gap=self.json_gap(&space)?;
        let root=self.vm_get_prop(state.holder.clone(),Value::String(String::new().into()))?;
        self.vm_json_drive(module,state,JsonWork::Serialize(root,Value::String(String::new().into())))
    }

    /// A parked step answered. `v` is the value that step produced.
    pub(crate) fn vm_json_stringify_resume(
        &mut self,module:&BytecodeModule,state:JsonStringifyState,phase:JsonStringifyPhase,v:Value,
    )->Result<BuiltinOutcome,String>{
        match phase{
            JsonStringifyPhase::ToJson{key}=>self.vm_json_after_tojson(module,state,v,key),
            JsonStringifyPhase::Replacer{key}=>
                self.vm_json_drive(module,state,JsonWork::Emit(v,key)),
            JsonStringifyPhase::Got{key}=>
                self.vm_json_drive(module,state,JsonWork::Serialize(v,key)),
            JsonStringifyPhase::PropertyListLength=>{
                if self.reflect_object(&v){
                    return self.reflect_callback(module,
                        ReflectContinuation::JsonStringify{
                            state,phase:JsonStringifyPhase::PropertyListLengthNumber,
                        },Value::BuiltinMethod{
                            receiver:Box::new(Value::Null),method:"Number".into(),
                        },Value::Undefined,vec![v]);
                }
                let mut state=state;
                let len=self.vm_json_to_length(&v)?;
                if len>JSON_REVIVE_KEY_LIMIT{
                    return Err("RangeError: JSON replacer length limit".into());
                }
                state.property_list_len=Some(len);
                self.vm_json_replacer_prelude(module,state)
            }
            JsonStringifyPhase::PropertyListLengthNumber=>{
                let mut state=state;
                let len=self.vm_json_to_length(&v)?;
                if len>JSON_REVIVE_KEY_LIMIT{
                    return Err("RangeError: JSON replacer length limit".into());
                }
                state.property_list_len=Some(len);
                self.vm_json_replacer_prelude(module,state)
            }
            JsonStringifyPhase::PropertyListItem=>{
                let wrapper=self.json_unbox(&v).is_some_and(|primitive|
                    matches!(primitive,Value::String(_)|Value::Utf16String(_)|
                        Value::Int(_)|Value::Float(_)|Value::Number(_)));
                if wrapper{
                    return self.reflect_callback(module,
                        ReflectContinuation::JsonStringify{
                            state,phase:JsonStringifyPhase::PropertyListItemString,
                        },Value::BuiltinMethod{
                            receiver:Box::new(Value::Null),method:"TemplateToString".into(),
                        },Value::Undefined,vec![v]);
                }
                self.vm_json_replacer_add_name(module,state,v)
            }
            JsonStringifyPhase::PropertyListItemString=>
                self.vm_json_replacer_add_name(module,state,v),
            JsonStringifyPhase::ValueArrayLength=>{
                // A Proxy array's length may itself be an object; ToLength
                // observes @@toPrimitive/valueOf, including abrupt effects.
                if self.reflect_object(&v){
                    return self.reflect_callback(module,
                        ReflectContinuation::JsonStringify{
                            state,phase:JsonStringifyPhase::ValueArrayLengthNumber,
                        },Value::BuiltinMethod{
                            receiver:Box::new(Value::Null),method:"Number".into(),
                        },Value::Undefined,vec![v]);
                }
                self.vm_json_drive(module,state,JsonWork::ArrayLength(v))
            }
            JsonStringifyPhase::ValueArrayLengthNumber=>
                self.vm_json_drive(module,state,JsonWork::ArrayLength(v)),
            JsonStringifyPhase::Unbox{key,number}=>{
                let value=self.json_unbox_answer(number,v)?;
                self.vm_json_drive(module,state,JsonWork::Emit(value,key))
            }
            JsonStringifyPhase::Space{number}=>{
                let mut state=state;
                let gap_val=if number{
                    let n=crate::runtime::coercion::primitive_to_number(&v)
                        .ok_or("TypeError: space Number object conversion returned an object")??;
                    Value::Number(n)
                }else{v};
                state.gap=self.json_gap(&gap_val)?;
                let root=self.vm_get_prop(state.holder.clone(),Value::String(String::new().into()))?;
                self.vm_json_drive(module,state,JsonWork::Serialize(root,Value::String(String::new().into())))
            }
            JsonStringifyPhase::BigIntToJsonLookup{key}=>{
                let mut state=state;
                let bigint=state.pending_bigint.take()
                    .ok_or("InternalError: lost rooted BigInt for JSON")?;
                if self.reflect_callable(&v){
                    return self.reflect_callback(module,
                        ReflectContinuation::JsonStringify{
                            state,phase:JsonStringifyPhase::ToJson{key:key.clone()},
                        },v,bigint,vec![key]);
                }
                self.vm_json_after_tojson(module,state,bigint,key)
            }
        }
    }

/// Park one guest step of an iterative JSON walk. `cont` moves onto the
    /// caller frame's pending-Reflect stack; when the step completes without
    /// pushing a guest frame it is popped and handed back with its answer, so
    /// the walk keeps looping on a flat stack instead of resuming the
    /// continuation synchronously. That synchronous resume is what overflowed
    /// the Rust stack: serializing an N-element container used to cost N
    /// nested resumes. `JsonParked::Parked` leaves the continuation pushed, and
    /// the answer then arrives through `resume_reflect` exactly as before.
    fn json_parked(
        &mut self,module:&BytecodeModule,cont:ReflectContinuation,action:JsonStepAction<'_>,
    )->Result<JsonParked,String>{
        let caller=self.frames.len().checked_sub(1).ok_or("missing Reflect caller")?;
        if self.frames[caller].pending_reflect.len()>=128{
            return Err("RangeError: internal method nesting limit".into());
        }
        self.frames[caller].pending_reflect.push(cont);
        let outcome=match action{
            JsonStepAction::Reflect{method,args}=>self.vm_reflect_call(module,method,&args),
            JsonStepAction::Call{f,recv,argv}=>self.call_function_value(module,f,recv,argv),
        };
        match outcome{
            Ok(BuiltinOutcome::Pushed)=>Ok(JsonParked::Parked),
            Ok(BuiltinOutcome::Direct(v))=>{
                let cont=self.frames.get_mut(caller)
                    .and_then(|fr|fr.pending_reflect.pop())
                    .ok_or("missing internal method state")?;
                Ok(JsonParked::Answered{value:v,cont})
            }
            Ok(BuiltinOutcome::Raise(v))=>{
                if let Some(fr)=self.frames.get_mut(caller){fr.pending_reflect.pop();}
                Ok(JsonParked::Raise(v))
            }
            Err(e)=>{
                if let Some(fr)=self.frames.get_mut(caller){fr.pending_reflect.pop();}
                Err(e)
            }
        }
    }

    /// The `Unbox` phase's answer: a [[NumberData]] wrapper's observable
    /// ToNumber result (valueOf first), or a [[StringData]] wrapper's
    /// ToString result, ready to be JSON encoded.
    fn json_unbox_answer(&self,number:bool,v:Value)->Result<Value,String>{
        if number{
            let n=crate::runtime::coercion::primitive_to_number(&v)
                .ok_or("TypeError: Number object conversion returned an object")??;
            Ok(Value::Number(n))
        }else{
            Ok(v)
        }
    }

    /// SerializeJSONProperty step 2 for a parked entry point: apply the
    /// replacer function (when present) to an already-`toJSON`'d value.
    fn vm_json_after_tojson(
        &mut self,module:&BytecodeModule,state:JsonStringifyState,value:Value,key:Value,
    )->Result<BuiltinOutcome,String>{
        self.vm_json_drive(module,state,JsonWork::Replacer(value,key))
    }

    /// Drive `JSON.stringify` (ES §24.5.2) to completion. Every step that can
    /// finish without running guest code — a plain data-property read, a
    /// builtin replacer or `toJSON`, a boxed `ToPrimitive`, an internal array
    /// `length` — is answered by `json_parked` and fed straight back into this
    /// loop, so the walk's stack use is O(1) in the number of elements and
    /// O(nesting) only in the value's own depth (capped by `JSON_MAX_DEPTH`).
    /// Only genuine guest steps park as `ReflectContinuation::JsonStringify`,
    /// and their resume re-enters this same loop.
    fn vm_json_drive(
        &mut self,module:&BytecodeModule,mut state:JsonStringifyState,mut work:JsonWork,
    )->Result<BuiltinOutcome,String>{
        loop{
            match work{
                JsonWork::NextKey=>{
                    let Some(frame)=state.stack.last_mut() else{
                        let text=state.result.take().unwrap_or_default();
                        return Ok(BuiltinOutcome::Direct(if text==JSON_UNDEFINED{
                            Value::Undefined
                        }else{
                            Value::String(text.into())
                        }));
                    };
                    if frame.index>=frame.keys.len(){
                        let frame=state.stack.pop().ok_or("missing JSON frame")?;
                        let frame_key=frame.key.clone();
                        // The popped frame's 0-based depth: its contents indent one
                        // level deeper than its closing bracket (ES §24.5.2 gap).
                        let depth=state.stack.len();
                        let joined=if state.gap.is_empty(){
                            frame.parts.join(",")
                        }else{
                            let inner=state.gap.repeat(depth+1);
                            let indented:Vec<String>=frame.parts.iter()
                                .map(|p|format!("{inner}{p}")).collect();
                            indented.join(",\n")
                        };
                        let text=if frame.parts.is_empty(){
                            if frame.is_array{"[]".to_string()}else{"{}".to_string()}
                        }else if frame.is_array{
                            if state.gap.is_empty(){
                                format!("[{joined}]")
                            }else{
                                format!("[\n{joined}\n{}]",state.gap.repeat(depth))
                            }
                        }else if state.gap.is_empty(){
                            format!("{{{joined}}}")
                        }else{
                            format!("{{\n{joined}\n{}}}",state.gap.repeat(depth))
                        };
                        self.vm_json_append(&mut state,text,&frame_key);
                        continue;
                    }
                    let key=frame.keys[frame.index].clone();
                    let obj=frame.obj.clone();
                    frame.index+=1;
                    // `Reflect.get` is accessor- and Proxy-aware, and parks the read
                    // as a continuation when a getter or trap has to run. A plain
                    // data property answers here and the loop continues.
                    match self.json_parked(module,
                        ReflectContinuation::JsonStringify{
                            state,phase:JsonStringifyPhase::Got{key:key.clone()},
                        },
                        JsonStepAction::Reflect{method:"Reflect.get",args:vec![obj,key.clone()]})?{
                        JsonParked::Answered{value,cont}=>{
                            state=json_stringify_state(cont)?;
                            work=JsonWork::Serialize(value,key);
                        }
                        JsonParked::Parked=>return Ok(BuiltinOutcome::Pushed),
                        JsonParked::Raise(v)=>return Ok(BuiltinOutcome::Raise(v)),
                    }
                }
                JsonWork::Serialize(value,key)=>{
                    // ES SerializeJSONProperty performs GetV(value,"toJSON") for
                    // *every* Object and BigInt before applying replacer / IsCallable.
                    // An object with [[Call]] may still have a toJSON method.
                    if matches!(&value,Value::Object(_)) {
                        if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
                            // BigInt primitives use GetV, which searches BigInt.prototype
                            // with the primitive as Receiver. Unlike BigInt *wrappers*,
                            // the primitive is represented by a tagged heap handle whose
                            // own shape has no direct [[Prototype]] link.
                            let proto=Value::Object(self.builtin_proto_for("BigInt"));
                            state.pending_bigint=Some(value.clone());
                            return self.reflect_suboperation(module,
                                ReflectContinuation::JsonStringify{
                                    state,phase:JsonStringifyPhase::BigIntToJsonLookup{key},
                                },"Reflect.get",vec![proto,Value::String("toJSON".into()),value]);
                        }
                        let tojson=self.vm_get_prop(value.clone(),Value::String("toJSON".into()))?;
                        if self.reflect_callable(&tojson){
                            match self.json_parked(module,
                                ReflectContinuation::JsonStringify{
                                    state,phase:JsonStringifyPhase::ToJson{key:key.clone()},
                                },
                                JsonStepAction::Call{f:tojson,recv:value.clone(),
                                    argv:vec![key.clone()]})?{
                                JsonParked::Answered{value:v,cont}=>{
                                    state=json_stringify_state(cont)?;
                                    work=JsonWork::Replacer(v,key);
                                }
                                JsonParked::Parked=>return Ok(BuiltinOutcome::Pushed),
                                JsonParked::Raise(v)=>return Ok(BuiltinOutcome::Raise(v)),
                            }
                        }else{
                            work=JsonWork::Replacer(value,key);
                        }
                    }else{
                        work=JsonWork::Replacer(value,key);
                    }
                }
                JsonWork::Replacer(value,key)=>{
                    // SerializeJSONProperty step 2: the replacer function, when present.
                    if let Some(f)=state.replacer_fn.clone(){
                        // The spec's holder is the container being serialized; the root
                        // uses the synthetic `{ "": value }` wrapper.
                        let holder=state.stack.last().map(|fr|fr.obj.clone())
                            .unwrap_or_else(||state.holder.clone());
                        match self.json_parked(module,
                            ReflectContinuation::JsonStringify{
                                state,phase:JsonStringifyPhase::Replacer{key:key.clone()},
                            },
                            JsonStepAction::Call{f,recv:holder,argv:vec![key.clone(),value]})?{
                            JsonParked::Answered{value:v,cont}=>{
                                state=json_stringify_state(cont)?;
                                work=JsonWork::Emit(v,key);
                            }
                            JsonParked::Parked=>return Ok(BuiltinOutcome::Pushed),
                            JsonParked::Raise(v)=>return Ok(BuiltinOutcome::Raise(v)),
                        }
                    }else{
                        work=JsonWork::Emit(value,key);
                    }
                }
                JsonWork::Emit(value,key)=>{
                    // Boxed Number/String must run observable ToNumber/ToString,
                    // not silently read their internal primitive slot: user valueOf or
                    // toString can throw or override the conversion.
                    if let Value::Object(_)=&value{
                        let boxed=self.json_unbox(&value).and_then(|primitive|match primitive{
                            Value::Int(_)|Value::Float(_)|Value::Number(_)=>Some(true),
                            Value::String(_)|Value::Utf16String(_)=>Some(false),
                            _=>None,
                        });
                        if let Some(number)=boxed{
                            let marker=if number{"«InstantRoundNumber»"}else{"TemplateToString"};
                            match self.json_parked(module,
                                ReflectContinuation::JsonStringify{
                                    state,phase:JsonStringifyPhase::Unbox{key:key.clone(),number},
                                },
                                JsonStepAction::Call{
                                    f:Value::BuiltinMethod{
                                        receiver:Box::new(Value::Null),method:marker.into(),
                                    },
                                    recv:Value::Undefined,argv:vec![value],
                                })?{
                                JsonParked::Answered{value:v,cont}=>{
                                    state=json_stringify_state(cont)?;
                                    work=JsonWork::Emit(self.json_unbox_answer(number,v)?,key);
                                }
                                JsonParked::Parked=>return Ok(BuiltinOutcome::Pushed),
                                JsonParked::Raise(v)=>return Ok(BuiltinOutcome::Raise(v)),
                            }
                            continue;
                        }
                    }
                    // Boolean and BigInt wrappers expose [[BooleanData]] / [[BigIntData]].
                    if let Some(unwrapped)=self.json_unbox(&value){
                        work=JsonWork::Emit(unwrapped,key);
                        continue;
                    }
                    // BigInt is not JSON-serializable *after* user toJSON/replacer have
                    // both been given their chance to convert it.
                    if crate::vm::helpers::bigint_digits(&self.heap,&value).is_some(){
                        return Err("TypeError: Do not know how to serialize a BigInt".into());
                    }
                    if let Value::Object(o)=&value{
                        if crate::vm::helpers::shape_name_of(&self.heap,*o).as_deref()==Some("RawJSON") {
                            let text=match self.heap.get(*o).fields.first(){
                                Some(Value::String(s))=>s.clone(),
                                _=>return Err("InternalError: invalid RawJSON slot".into())
                            };
                            self.vm_json_append(&mut state,text.to_string(),&key);
                            work=JsonWork::NextKey;
                            continue;
                        }
                    }
                    if !matches!(&value,Value::Object(_)) {
                        // Primitives: null, boolean, finite number, string. Everything
                        // else (undefined, symbol, function) is the `undefined` sentinel.
                        let text=match &value{
                            Value::Null=>"null".to_string(),
                            Value::Bool(b)=>b.to_string(),
                            Value::Int(i)=>i.to_string(),
                            Value::Float(f)=>if f.is_finite(){
                                crate::vm::helpers::js_number_to_string(*f)
                            }else{"null".to_string()},
                            Value::Number(n)=>if n.is_finite(){
                                crate::vm::helpers::js_number_to_string(*n)
                            }else{"null".to_string()},
                            Value::String(s)=>crate::vm::helpers::json_quote(s),
                            Value::Utf16String(u)=>crate::runtime::string::json_quote_units(u),
                            _=>JSON_UNDEFINED.to_string(),
                        };
                        self.vm_json_append(&mut state,text,&key);
                        work=JsonWork::NextKey;
                        continue;
                    }
                    let Value::Object(o)=&value else{
                        return Err("InternalError: JSON serialize expected an object".into());
                    };
                    let o=*o;
                    // A callable object serializes to `undefined`.
                    if self.reflect_callable(&value){
                        self.vm_json_append(&mut state,JSON_UNDEFINED.to_string(),&key);
                        work=JsonWork::NextKey;
                        continue;
                    }
                    // A container already on the stack is a circular structure
                    // (ES §24.5.2: throw a TypeError). Identity, not depth: a shared but
                    // acyclic reference serializes twice, exactly as node does.
                    if state.stack.len()>=JSON_MAX_DEPTH
                        || state.stack.iter().any(|fr|matches!(&fr.obj,Value::Object(p) if *p==o))
                    {
                        return Err("TypeError: Converting circular structure to JSON".into());
                    }
                    if self.vm_json_is_array(&value)?{
                        // Follow Proxy [[ProxyTarget]] for IsArray without invoking a
                        // trap, but read `length` through the original Proxy receiver.
                        // Revoked proxies fail here before any JSON array traversal.
                        let fast_len=self.vm_json_fast_array_len(&value);
                        state.stack.push(JsonFrame{
                            obj:value.clone(),key:key.clone(),keys:Vec::new(),
                            index:0,parts:Vec::new(),is_array:true,
                        });
                        if let Some(len)=fast_len{
                            work=JsonWork::ArrayLength(
                                crate::vm::helpers::int_or_float(len as i64));
                            continue;
                        }
                        match self.json_parked(module,
                            ReflectContinuation::JsonStringify{
                                state,phase:JsonStringifyPhase::ValueArrayLength,
                            },
                            JsonStepAction::Reflect{method:"Reflect.get",
                                args:vec![value,Value::String("length".into())]})?{
                            JsonParked::Answered{value:v,cont}=>{
                                state=json_stringify_state(cont)?;
                                // A Proxy array's length may itself be an object;
                                // ToLength observes @@toPrimitive/valueOf.
                                if self.reflect_object(&v){
                                    match self.json_parked(module,
                                        ReflectContinuation::JsonStringify{
                                            state,
                                            phase:JsonStringifyPhase::ValueArrayLengthNumber,
                                        },
                                        JsonStepAction::Call{f:json_number_marker(),
                                            recv:Value::Undefined,argv:vec![v]})?{
                                        JsonParked::Answered{value:v,cont}=>{
                                            state=json_stringify_state(cont)?;
                                            work=JsonWork::ArrayLength(v);
                                        }
                                        JsonParked::Parked=>return Ok(BuiltinOutcome::Pushed),
                                        JsonParked::Raise(v)=>return Ok(BuiltinOutcome::Raise(v)),
                                    }
                                }else{
                                    work=JsonWork::ArrayLength(v);
                                }
                            }
                            JsonParked::Parked=>return Ok(BuiltinOutcome::Pushed),
                            JsonParked::Raise(v)=>return Ok(BuiltinOutcome::Raise(v)),
                        }
                        continue;
                    }
                    // PropertyList: the replacer array when one was given, else the
                    // object's own enumerable string keys (accessors included — the read
                    // below invokes the getter).
                    let keys:Vec<Value>=if let Some(list)=state.replacer_list.clone(){
                        list
                    }else{
                        self.own_enumerable_names(o)?
                            .into_iter().map(|s| Value::String(s.into())).collect()
                    };
                    state.stack.push(JsonFrame{obj:value.clone(),key,keys,index:0,
                        parts:Vec::new(),is_array:false});
                    work=JsonWork::NextKey;
                }
                JsonWork::ArrayLength(len_value)=>{
                    // LengthOfArrayLike for JSON array serialization. The stack frame
                    // roots the container across a Proxy length Get and any ToNumber call.
                    let len=self.vm_json_to_length(&len_value)?;
                    if len>JSON_REVIVE_KEY_LIMIT{
                        return Err("RangeError: JSON array serialization length limit".into());
                    }
                    let frame=state.stack.last_mut()
                        .ok_or("InternalError: missing JSON array frame")?;
                    if !frame.is_array{
                        return Err("InternalError: JSON array length on object frame".into());
                    }
                    frame.keys=(0..len).map(|i|Value::String(i.to_string().into())).collect();
                    work=JsonWork::NextKey;
                }
            }
        }
    }

    /// Append one serialized fragment to the container being built.
    fn vm_json_append(&self,state:&mut JsonStringifyState,text:String,key:&Value){
        let Some(frame)=state.stack.last_mut() else{
            state.result=Some(text);
            return;
        };
        if frame.is_array{
            frame.parts.push(if text==JSON_UNDEFINED{"null".to_string()}else{text});
            return;
        }
        if text==JSON_UNDEFINED{return;}
        let name=match key{
            Value::String(s)=>crate::vm::helpers::json_quote(s),
            Value::Int(i)=>crate::vm::helpers::json_quote(&i.to_string()),
            other=>crate::vm::helpers::json_quote(&format!("{other:?}")),
        };
        // With a gap the separator is `": "`, without it `":"` (ES §24.5.2).
        let sep=if state.gap.is_empty(){":"}else{": "};
        frame.parts.push(format!("{name}{sep}{text}"));
    }

    /// The indentation unit from `space` (ES §24.5.2): a Number clamps to
    /// 1..10 spaces, a String contributes its first 10 UTF-16 code units.
    fn json_gap(&self,space:&Value)->Result<String,String>{
        let n=match space{
            Value::Int(i)=>Some(*i as f64),
            Value::Float(f)|Value::Number(f)=>Some(*f),
            _=>None,
        };
        Ok(if let Some(n)=n{
            // ToIntegerOrInfinity then clamp: +Infinity is ten spaces, not
            // none (only NaN and values below one collapse the gap).
            if n.is_nan()||n<1.0{String::new()}
            else{" ".repeat(n.min(10.0) as usize)}
        }else{
            match space{
                Value::String(s)=>{
                    let units:Vec<u16>=s.encode_utf16().collect();
                    json_gap_units(&units)
                }
                Value::Utf16String(units)=>json_gap_units(units),
                _=>String::new(),
            }
        })
    }

    /// Split the replacer into its function and property-list forms.
    fn json_replacer(&mut self,replacer:&Value)->Result<(Option<Value>,Option<Vec<Value>>),String>{
        let Value::Object(o)=replacer else{return Ok((None,None))};
        let o=*o;
        if self.reflect_callable(replacer){
            return Ok((Some(replacer.clone()),None));
        }
        if crate::vm::helpers::is_array(&self.heap,o){
            let len=self.heap.array_length(o);
            let mut list:Vec<Value>=Vec::new();
            for i in 0..len{
                let v=self.vm_get_prop(replacer.clone(),Value::Int(i as i32))?;
                // PropertyList elements are stringified; only String and
                // Number entries contribute (ES §24.5.2 SerializeJSONObject).
                let name=match &v{
                    Value::String(s)=>Some(s.to_string()),
                    Value::Int(i)=>Some(i.to_string()),
                    Value::Float(f)|Value::Number(f)=>Some(crate::vm::helpers::js_number_to_string(*f)),
                    _=>None,
                };
                if let Some(name)=name{
                    if !list.iter().any(|e|matches!(e,Value::String(s) if *s==name)){
                        list.push(Value::String(name.into()));
                    }
                }
            }
            return Ok((None,Some(list)));
        }
        Ok((None,None))
    }

    /// The synthetic root holder `{ "": value }` the spec passes as the
    /// replacer's `this` for the top-level call.
    fn json_root_holder(&mut self,value:Value)->Value{
        // ES JSON.stringify step 10 uses OrdinaryObjectCreate(%Object.prototype%).
        // The `""` property is then created directly as an own *data*
        // property, bypassing inherited setters. The caller's replacer
        // observes the synthetic holder as `this` at the root call.
        let prototype=self.object_prototype();
        let shape=self.heap.create_shape(
            "Object".into(),
            vec![String::new()],
            vec![crate::vm::helpers::dynamic_field_type()],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let obj=self.heap.allocate(shape,1);
        {
            let h=&mut self.heap.get_mut(obj);
            h.fields[0]=value;
            crate::vm::helpers::set_proto_link(h,Some(prototype));
        }
        Value::Object(obj)
    }

    /// Heap-owned boxing metadata survives property shape transitions and
    /// does not confuse similarly numbered handles from another isolate.
    fn json_unbox(&self,value:&Value)->Option<Value>{
        crate::vm::helpers::wrapper_prim(Some(&self.heap),value)
    }

    // -----------------------------------------------------------------
    // JSON.parse (ES §24.5.1) — parse, then the resumable reviver walk
    // -----------------------------------------------------------------

    /// `JSON.parse(text, reviver)` once `text` is a String: parse it, publish
    /// the realm prototypes on the fresh tree, and — when `reviver` is
    /// callable — run `InternalizeJSONProperty` bottom-up over the result.
    /// A non-callable reviver is ignored, exactly as the spec's
    /// `IsCallable(reviver)` test requires.
    pub(crate) fn vm_json_parse_text(
        &mut self,module:&BytecodeModule,text:String,reviver:Value,
    )->Result<BuiltinOutcome,String>{
        // The parser builds detached ordinary heap objects. Supply the
        // *actual current realm* prototypes before publishing the result;
        // never reinterpret "__proto__" as a setter or as an internal
        // [[Prototype]] mutation.
        let object_proto=self.object_prototype();
        let array_proto=self.builtin_proto_for("Array");
        let (parsed,root_source,records)=self.vm_json_parse_with_sources(&text)?;
        self.vm_json_set_parsed_prototypes(&parsed,object_proto,array_proto);
        if !self.reflect_callable(&reviver){
            return Ok(BuiltinOutcome::Direct(parsed));
        }
        // Step 7: root = OrdinaryObjectCreate(%Object.prototype%), then
        // CreateDataPropertyOrThrow(root, "", unfiltered) — a data define, so
        // an inherited "" setter never runs (reviver-wrapper).
        let holder=self.json_root_holder(parsed.clone());
        if let Value::Object(o)=&holder{
            let o=*o;
            set_proto_link(self.heap.get_mut(o),Some(object_proto));
        }
        let mut records=records;
        if let Some(source)=root_source{
            if let Value::Object(o)=&holder{
                records.insert((o.0,String::new()),(parsed,source));
            }
        }
        let state=JsonReviveState{
            reviver,
            records:Rc::new(records),
            stack:vec![JsonReviveFrame{
                holder,
                key:Value::String(String::new().into()),
                val:Value::Undefined,
                keys:Vec::new(),
                index:0,
                stage:JsonReviveStage::GetVal,
            }],
        };
        self.vm_json_revive_drive(module,state)
    }

    /// Parse `text` (ES §24.5.1 ParseText), returning the unfiltered value,
    /// the exact source text of a primitive root, and the source text of
    /// every primitive the parser placed in a container. The accepted grammar
    /// is ECMA-404 as implemented by `vm::helpers::json_parse`; a repeated key
    /// keeps its first position with its last value (CreateDataProperty
    /// semantics), and `"__proto__"` is an ordinary own property here — the
    /// JSON.parse object-initializer early error is explicitly not applied.
    fn vm_json_parse_with_sources(
        &mut self,text:&str
    )->Result<(Value,Option<String>,HashMap<(usize,String),(Value,String)>),String>{
        let chars:Vec<char>=text.chars().collect();
        let mut parser=JsonSourceParser{
            chars:&chars,pos:0,heap:&mut self.heap,
            records:HashMap::new(),depth:0,
        };
        let (value,start,end)=parser.parse_value()?;
        parser.skip_ws();
        if parser.pos!=parser.chars.len(){
            return Err("SyntaxError: Unexpected token in JSON".into());
        }
        let root_source=if matches!(value,Value::Object(_)){
            None
        }else{
            Some(parser.chars[start..end].iter().collect())
        };
        Ok((value,root_source,parser.records))
    }

    /// Drive the reviver walk until it parks on a guest-observable step or
    /// finishes. Every stage that can run guest code returns through
    /// `reflect_suboperation`/`reflect_callback`, which park this state on the
    /// calling frame and resume it (with the same machinery the Intl and
    /// stringify continuations use) when the step answers.
    fn vm_json_revive_drive(
        &mut self,module:&BytecodeModule,mut state:JsonReviveState,
    )->Result<BuiltinOutcome,String>{
        loop{
            let Some(mut frame)=state.stack.pop() else{
                return Err("InternalError: JSON reviver walk stack underflow".into());
            };
            match frame.stage{
                JsonReviveStage::GetVal=>{
                    // Step 1: val = ? Get(holder, name). Reflect.get is
                    // accessor- and Proxy-aware, so a getter the reviver
                    // installed (or a prototype lookup) is observed here. A
                    // plain data property answers inline, so a large container
                    // walks on a flat stack instead of one nested resume per
                    // element.
                    let holder=frame.holder.clone();
                    let key=frame.key.clone();
                    frame.stage=JsonReviveStage::Classify;
                    state.stack.push(frame);
                    match self.json_parked(module,
                        ReflectContinuation::JsonRevive{state,phase:JsonRevivePhase::Got},
                        JsonStepAction::Reflect{method:"Reflect.get",
                            args:vec![holder,key]})?{
                        JsonParked::Answered{value,cont}=>{
                            state=json_revive_state(cont)?;
                            json_revive_got(&mut state.stack,value)?;
                        }
                        JsonParked::Parked=>return Ok(BuiltinOutcome::Pushed),
                        JsonParked::Raise(v)=>return Ok(BuiltinOutcome::Raise(v)),
                    }
                }
                JsonReviveStage::Classify=>{
                    let val=frame.val.clone();
                    if self.reflect_object(&val){
                        // Step 2: IsArray(val) runs no guest code, so it is
                        // resolved inline (a Proxy chain is followed, and a
                        // revoked proxy throws — revived-proxy-revoked).
                        frame.stage=if self.vm_json_is_array(&val)?{
                            JsonReviveStage::ArrayLength
                        }else{
                            JsonReviveStage::ObjectKeys
                        };
                        state.stack.push(frame);
                        continue;
                    }
                    frame.stage=JsonReviveStage::CallReviver;
                    state.stack.push(frame);
                    continue;
                }
                JsonReviveStage::ArrayLength=>{
                    let val=frame.val.clone();
                    // A real array's length is internal: no observable read.
                    if let Some(len)=self.vm_json_fast_array_len(&val){
                        if len>JSON_REVIVE_KEY_LIMIT{
                            return Err("RangeError: JSON array length limit".into());
                        }
                        frame.keys=(0..len).map(|i|Value::String(i.to_string().into())).collect();
                        frame.index=0;
                        frame.stage=JsonReviveStage::Walk;
                        state.stack.push(frame);
                        continue;
                    }
                    // A Proxy (or exotic length) observes Get(val, "length").
                    state.stack.push(frame);
                    return self.reflect_suboperation(
                        module,
                        ReflectContinuation::JsonRevive{state,phase:JsonRevivePhase::Length},
                        "Reflect.get",vec![val,Value::String("length".into())],
                    );
                }
                JsonReviveStage::ArrayLengthCoerce{ref length}=>{
                    // ToLength(Get(val, "length")): an object length runs
                    // ToNumber, which may invoke guest @@toPrimitive/valueOf
                    // (reviver-array-length-coerce-err).
                    let object_length=self.reflect_object(length);
                    let length=length.clone();
                    if object_length{
                        state.stack.push(frame);
                        return self.reflect_callback(
                            module,
                            ReflectContinuation::JsonRevive{state,phase:JsonRevivePhase::LengthNumber},
                            Value::BuiltinMethod{
                                receiver:Box::new(Value::Null),method:"Number".into(),
                            },
                            Value::Undefined,vec![length],
                        );
                    }
                    let len=self.vm_json_to_length(&length)?;
                    if len>JSON_REVIVE_KEY_LIMIT{
                        return Err("RangeError: JSON array length limit".into());
                    }
                    frame.keys=(0..len).map(|i|Value::String(i.to_string().into())).collect();
                    frame.index=0;
                    frame.stage=JsonReviveStage::Walk;
                    state.stack.push(frame);
                    continue;
                }
                JsonReviveStage::ObjectKeys=>{
                    let val=frame.val.clone();
                    if let Value::Object(o)=&val{
                        if !self.vm_is_proxy(&val){
                            // EnumerableOwnProperties(val, "key") for an
                            // ordinary object: own enumerable String keys in
                            // ordinary order, accessors included.
                            let names=self.own_enumerable_names(*o)?;
                            frame.keys=names.into_iter().map(|s| Value::String(s.into())).collect();
                            frame.index=0;
                            frame.stage=JsonReviveStage::Walk;
                            state.stack.push(frame);
                            continue;
                        }
                    }else{
                        // A callable has no enumerable own properties here.
                        frame.keys=Vec::new();
                        frame.index=0;
                        frame.stage=JsonReviveStage::Walk;
                        state.stack.push(frame);
                        continue;
                    }
                    // A Proxy observes its ownKeys trap; the list is then
                    // filtered key by key through getOwnPropertyDescriptor
                    // (reviver-object-own-keys-err).
                    state.stack.push(frame);
                    return self.reflect_suboperation(
                        module,
                        ReflectContinuation::JsonRevive{state,phase:JsonRevivePhase::OwnKeys},
                        "Reflect.ownKeys",vec![val],
                    );
                }
                JsonReviveStage::ObjectKeysFilter{index,out}=>{
                    if index>=frame.keys.len(){
                        frame.keys=out;
                        frame.index=0;
                        frame.stage=JsonReviveStage::Walk;
                        state.stack.push(frame);
                        continue;
                    }
                    let key=frame.keys[index].clone();
                    let target=frame.val.clone();
                    frame.stage=JsonReviveStage::ObjectKeysFilter{index,out};
                    state.stack.push(frame);
                    return self.reflect_suboperation(
                        module,
                        ReflectContinuation::JsonRevive{state,phase:JsonRevivePhase::KeyDescriptor},
                        "Reflect.getOwnPropertyDescriptor",vec![target,key],
                    );
                }
                JsonReviveStage::Walk=>{
                    if frame.index>=frame.keys.len(){
                        frame.stage=JsonReviveStage::CallReviver;
                        state.stack.push(frame);
                        continue;
                    }
                    // The key list is a snapshot taken when this frame was
                    // classified, so a sibling reviver's forward modification
                    // is observed by the children it has not reached yet.
                    let child_key=frame.keys[frame.index].clone();
                    frame.index+=1;
                    let holder=frame.val.clone();
                    if state.stack.len()>=JSON_REVIVE_DEPTH_LIMIT{
                        return Err("RangeError: JSON reviver nesting limit".into());
                    }
                    state.stack.push(frame);
                    state.stack.push(JsonReviveFrame{
                        holder,key:child_key,val:Value::Undefined,
                        keys:Vec::new(),index:0,stage:JsonReviveStage::GetVal,
                    });
                    continue;
                }
                JsonReviveStage::StoreChild{child_key,status}=>{
                    let target=frame.val.clone();
                    frame.stage=JsonReviveStage::Walk;
                    if matches!(status,Value::Undefined){
                        // ? val.[[Delete]](P): a false result is not an error,
                        // but a Proxy trap that throws propagates.
                        state.stack.push(frame);
                        match self.json_parked(module,
                            ReflectContinuation::JsonRevive{state,
                                phase:JsonRevivePhase::Stored},
                            JsonStepAction::Reflect{method:"Reflect.deleteProperty",
                                args:vec![target,child_key]})?{
                            JsonParked::Answered{cont,..}=>{
                                // The stage was already rewound to Walk
                                // before parking, so the walk just continues.
                                state=json_revive_state(cont)?;
                            }
                            JsonParked::Parked=>return Ok(BuiltinOutcome::Pushed),
                            JsonParked::Raise(v)=>return Ok(BuiltinOutcome::Raise(v)),
                        }
                        continue;
                    }
                    // ? CreateDataProperty(val, P, status): a full data
                    // descriptor, so an inherited setter never runs and a
                    // failed define (non-configurable target property) is
                    // silently ignored, exactly as the spec's
                    // `Perform ? CreateDataProperty` does.
                    use crate::runtime::object::PropertyDesc;
                    let desc=PropertyDesc{
                        value:Some(status),writable:Some(true),
                        enumerable:Some(true),configurable:Some(true),
                        ..PropertyDesc::default()
                    };
                    let proposed=self.normalized_descriptor_object(&desc)?;
                    state.stack.push(frame);
                    match self.json_parked(module,
                        ReflectContinuation::JsonRevive{state,
                            phase:JsonRevivePhase::Stored},
                        JsonStepAction::Reflect{method:"Reflect.defineProperty",
                            args:vec![target,child_key,proposed]})?{
                        JsonParked::Answered{cont,..}=>{
                            state=json_revive_state(cont)?;
                        }
                        JsonParked::Parked=>return Ok(BuiltinOutcome::Pushed),
                        JsonParked::Raise(v)=>return Ok(BuiltinOutcome::Raise(v)),
                    }
                    continue;
                }
                JsonReviveStage::CallReviver=>{
                    // Step 3-5: context = OrdinaryObjectCreate(...), carrying
                    // `source` only while the slot still holds the parsed
                    // primitive; then Call(reviver, holder, «key, val,
                    // context») with the holder as `this`. A builtin reviver
                    // answers inline, so it too walks on a flat stack.
                    let holder=frame.holder.clone();
                    let key=frame.key.clone();
                    let val=frame.val.clone();
                    let context=self.vm_json_revive_context(&state.records,&holder,&key,&val)?;
                    let reviver=state.reviver.clone();
                    state.stack.push(frame);
                    match self.json_parked(module,
                        ReflectContinuation::JsonRevive{state,
                            phase:JsonRevivePhase::Revived},
                        JsonStepAction::Call{f:reviver,recv:holder,
                            argv:vec![key,val,context]})?{
                        JsonParked::Answered{value,cont}=>{
                            state=json_revive_state(cont)?;
                            if let Some(result)=json_revive_revived(&mut state,value)?{
                                return Ok(BuiltinOutcome::Direct(result));
                            }
                        }
                        JsonParked::Parked=>return Ok(BuiltinOutcome::Pushed),
                        JsonParked::Raise(v)=>return Ok(BuiltinOutcome::Raise(v)),
                    }
                }
            }
        }
    }

    /// A parked reviver step answered. `v` is what that step produced.
    fn vm_json_revive_resume(
        &mut self,module:&BytecodeModule,mut state:JsonReviveState,
        phase:JsonRevivePhase,v:Value,
    )->Result<BuiltinOutcome,String>{
        match phase{
            JsonRevivePhase::Revived=>{
                // The frame's reviver answered: its result is the child status
                // the parent stores (or deletes), or the walk's own result at
                // the root.
                if let Some(result)=json_revive_revived(&mut state,v)?{
                    return Ok(BuiltinOutcome::Direct(result));
                }
            }
            JsonRevivePhase::Got=>{
                json_revive_got(&mut state.stack,v)?;
            }
            JsonRevivePhase::Length|JsonRevivePhase::LengthNumber=>{
                let top=state.stack.last_mut()
                    .ok_or("InternalError: JSON reviver frame underflow")?;
                top.stage=JsonReviveStage::ArrayLengthCoerce{length:v};
            }
            JsonRevivePhase::OwnKeys=>{
                let keys=self.proxy_key_list(v)?;
                let top=state.stack.last_mut()
                    .ok_or("InternalError: JSON reviver frame underflow")?;
                top.keys=keys;
                top.stage=JsonReviveStage::ObjectKeysFilter{index:0,out:Vec::new()};
            }
            JsonRevivePhase::KeyDescriptor=>{
                let top=state.stack.last_mut()
                    .ok_or("InternalError: JSON reviver frame underflow")?;
                let JsonReviveStage::ObjectKeysFilter{index,out}=&mut top.stage else{
                    return Err("InternalError: invalid JSON reviver key filter".into());
                };
                let key=top.keys.get(*index).cloned()
                    .ok_or("InternalError: JSON reviver key filter underflow")?;
                *index+=1;
                let enumerable=self.read_normalized_descriptor(v)?
                    .is_some_and(|d|d.enumerable==Some(true));
                if enumerable && matches!(key,Value::String(_)){
                    out.push(key);
                }
            }
            JsonRevivePhase::Stored=>{
                // The stage was already rewound to Walk before parking.
            }
        }
        self.vm_json_revive_drive(module,state)
    }

    /// IsArray (ES §7.2.6): no trap runs, so the Proxy target chain is
    /// followed inline. A revoked proxy throws, as the spec requires.
    fn vm_json_is_array(&self,v:&Value)->Result<bool,String>{
        let mut cur=v.clone();
        for _ in 0..256{
            let Value::Object(o)=cur else{return Ok(false)};
            let h=heap_get(&self.heap,o)?;
            if h.flags&crate::runtime::object::PROXY_INSTANCE!=0{
                let handler=h.fields.get(1).cloned().unwrap_or(Value::Null);
                if !self.reflect_object(&handler){
                    return Err(
                        "TypeError: Cannot perform IsArray on a proxy that has been revoked".into()
                    );
                }
                cur=h.fields.first().cloned().unwrap_or(Value::Null);
                continue;
            }
            return Ok(crate::vm::helpers::is_array(&self.heap,o));
        }
        Err("RangeError: proxy nesting limit".into())
    }

    /// The internal length of a real array, or `None` when the length is an
    /// observable property (a Proxy, or an exotic length override).
    fn vm_json_fast_array_len(&self,v:&Value)->Option<usize>{
        let Value::Object(o)=v else{return None};
        if !crate::vm::helpers::is_array(&self.heap,*o){return None;}
        Some(self.heap.array_length(*o))
    }

    /// ToLength of an already-primitive length value (ES §7.1.20).
    fn vm_json_to_length(&self,v:&Value)->Result<usize,String>{
        if crate::vm::helpers::bigint_digits(&self.heap,v).is_some(){
            return Err("TypeError: Cannot convert a BigInt value to a number".into());
        }
        let n=match v{
            Value::Utf16String(units)=>
                crate::runtime::number::string_to_number(&String::from_utf16_lossy(units)),
            _=>crate::runtime::coercion::primitive_to_number(v)
                .ok_or("TypeError: cannot convert value to number")??,
        };
        Ok(if n.is_nan()||n<=0.0{0}else{n.trunc().min(9_007_199_254_740_991.0) as usize})
    }

    /// The reviver's third argument: a plain object carrying `source` when the
    /// value being revived is still the primitive the parser produced.
    fn vm_json_revive_context(
        &mut self,
        records:&HashMap<(usize,String),(Value,String)>,
        holder:&Value,key:&Value,val:&Value,
    )->Result<Value,String>{
        let source=match (holder,key){
            (Value::Object(o),Value::String(k))=>records.get(&(o.0,k.to_string()))
                .filter(|(parsed,_)|crate::vm::helpers::same_value(parsed,val))
                .map(|(_,source)|source.clone()),
            _=>None,
        };
        let Some(source)=source else{return self.vm_new_object()};
        let shape=self.heap.create_shape(
            "Object".into(),
            vec!["source".into()],
            vec![crate::vm::helpers::dynamic_field_type()],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let obj=self.heap.try_allocate(shape,1)?;
        let home=self.vm_current_guest_realm();
        let proto=if home==0{self.object_prototype()}
            else{self.vm_realm_prototype(home,"Object")?};
        set_proto_link(self.heap.get_mut(obj),Some(proto));
        self.heap.get_mut(obj).fields[0]=Value::String(source.into());
        Ok(Value::Object(obj))
    }
}

/// Structural nesting limit for the JSON reviver walk (the reference
/// interpreter's `RangeError: JSON reviver nesting limit`).
const JSON_REVIVE_DEPTH_LIMIT:usize=512;
/// Largest index range an array-like `length` may expand into; a longer one
/// is a RangeError rather than an unbounded key list.
const JSON_REVIVE_KEY_LIMIT:usize=1<<22;

/// ES §24.5.1 ParseText with source bookkeeping: records the exact source
/// text of every primitive it produces, keyed by the `(object, key)` slot the
/// primitive lands in, so `JSON.parse`'s reviver can expose it as
/// `context.source` (json-parse-with-source). Objects and arrays carry no
/// source. The accepted grammar and every error message mirror
/// `vm::helpers::json_parse`; only the bookkeeping, the repeated-key
/// resolution and the nesting guard differ.
struct JsonSourceParser<'a,'h>{
    chars:&'a [char],
    pos:usize,
    heap:&'h mut crate::runtime::value::Heap,
    records:HashMap<(usize,String),(Value,String)>,
    depth:usize,
}

impl<'a,'h> JsonSourceParser<'a,'h>{
    fn peek(&self)->Option<char>{self.chars.get(self.pos).copied()}
    fn next(&mut self)->Option<char>{
        let c=self.peek();
        if c.is_some(){self.pos+=1;}
        c
    }
    fn skip_ws(&mut self){
        while matches!(self.peek(),Some(' '|'\t'|'\n'|'\r')){self.pos+=1;}
    }
    fn expect(&mut self,c:char)->Result<(),String>{
        if self.next()==Some(c){Ok(())}else{Err(format!("SyntaxError: Expected '{c}' in JSON"))}
    }
    /// Parse one value together with the exact source span of its text
    /// (leading whitespace excluded, trailing whitespace not yet consumed).
    fn parse_value(&mut self)->Result<(Value,usize,usize),String>{
        if self.depth>=JSON_REVIVE_DEPTH_LIMIT{
            return Err("RangeError: JSON nesting limit".into());
        }
        self.depth+=1;
        self.skip_ws();
        let start=self.pos;
        let result=self.parse_value_inner();
        self.depth-=1;
        result.map(|v|(v,start,self.pos))
    }
    fn parse_value_inner(&mut self)->Result<Value,String>{
        match self.peek(){
            Some('n')=>self.parse_lit("null",Value::Null),
            Some('t')=>self.parse_lit("true",Value::Bool(true)),
            Some('f')=>self.parse_lit("false",Value::Bool(false)),
            Some('"')=>self.parse_string(),
            Some('[')=>self.parse_array(),
            Some('{')=>self.parse_object(),
            Some(c) if c=='-'||c.is_ascii_digit()=>self.parse_number(),
            _=>Err("SyntaxError: Unexpected token in JSON".into()),
        }
    }
    fn parse_lit(&mut self,lit:&str,v:Value)->Result<Value,String>{
        for c in lit.chars(){
            if self.next()!=Some(c){
                return Err("SyntaxError: Invalid literal in JSON".into());
            }
        }
        Ok(v)
    }
    /// Parse a JSON string literal (ECMA-404 `JsonString`).
    ///
    /// Surrogate escapes follow ES `JSON.parse` semantics: a high surrogate
    /// `\uD800`..`\uDBFF` immediately followed by a low surrogate
    /// `\uDC00`..`\uDFFF` escape combines into one code point, while a lone
    /// surrogate is preserved as its own ill-formed UTF-16 code unit
    /// (`Value::Utf16String`) instead of being replaced by U+FFFD. Strings
    /// without surrogates stay plain UTF-8 `Value::String`s.
    fn parse_string(&mut self)->Result<Value,String>{
        self.expect('"')?;
        // Retain scalar UTF-8 on the ordinary path; only spill into a UTF-16
        // buffer when a surrogate escape appears, because a Rust char cannot
        // hold an unpaired surrogate.
        let mut out=String::new();
        let mut units:Option<Vec<u16>>=None;
        loop{
            match self.next(){
                None=>return Err("SyntaxError: Unterminated string in JSON".into()),
                Some('"')=>{
                    if let Some(mut u)=units{
                        u.extend(out.encode_utf16());
                        return Ok(Value::from_utf16_units(u));
                    }
                    return Ok(Value::String(out.into()));
                }
                Some('\\')=>match self.next(){
                    Some('"')=>out.push('"'),
                    Some('\\')=>out.push('\\'),
                    Some('/')=>out.push('/'),
                    Some('b')=>out.push('\u{08}'),
                    Some('f')=>out.push('\u{0c}'),
                    Some('n')=>out.push('\n'),
                    Some('r')=>out.push('\r'),
                    Some('t')=>out.push('\t'),
                    Some('u')=>{
                        let mut code=0u32;
                        for _ in 0..4{
                            let c=self.next().ok_or("SyntaxError: Bad \\u escape")?;
                            code=code*16
                                +c.to_digit(16).ok_or("SyntaxError: Bad \\u escape")?;
                        }
                        if (0xD800..=0xDBFF).contains(&code){
                            // High surrogate: combine with an immediately
                            // following low surrogate escape when there is
                            // one; otherwise keep the lone unit.
                            match self.peek_low_surrogate_escape(){
                                Some(low)=>{
                                    let cp=0x1_0000
                                        +((code-0xD800)<<10)
                                        +(low-0xDC00);
                                    out.push(char::from_u32(cp).unwrap_or('\u{fffd}'));
                                }
                                None=>{
                                    let buf=units.get_or_insert_with(Vec::new);
                                    buf.extend(out.encode_utf16());out.clear();buf.push(code as u16);
                                }
                            }
                        }else if (0xDC00..=0xDFFF).contains(&code){
                            // Lone low surrogate: kept as its own code unit.
                            let buf=units.get_or_insert_with(Vec::new);
                            buf.extend(out.encode_utf16());out.clear();buf.push(code as u16);
                        }else{
                            out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                        }
                    }
                    _=>return Err("SyntaxError: Bad escape in JSON".into()),
                },
                // Unescaped control characters U+0000..U+001F are never legal
                // JSONStringCharacters (ECMA-404).
                Some(c) if c<='\u{001f}'=>
                    return Err("SyntaxError: unescaped control character in JSON".into()),
                Some(c)=>out.push(c),
            }
        }
    }
    /// Consume a `\uXXXX` escape denoting a low surrogate if that is exactly
    /// what comes next; otherwise leave the parse position untouched so the
    /// escape is re-read (and diagnosed) by the main loop.
    fn peek_low_surrogate_escape(&mut self)->Option<u32>{
        if self.peek()!=Some('\\'){return None;}
        let save=self.pos;
        self.pos+=1;
        let mut code=0u32;
        let mut ok=self.peek()==Some('u');
        if ok{
            self.pos+=1;
            for _ in 0..4{
                match self.next(){
                    Some(c)=>match c.to_digit(16){
                        Some(d)=>code=code*16+d,
                        None=>{ok=false;break;}
                    },
                    None=>{ok=false;break;}
                }
            }
            ok=ok&&(0xDC00..=0xDFFF).contains(&code);
        }
        if !ok{self.pos=save;}
        if ok{Some(code)}else{None}
    }
    fn parse_number(&mut self)->Result<Value,String>{
        // JSONNumber grammar is narrower than Rust's float parser: no leading
        // zero, missing fractional/exponent digits, plus sign, hex,
        // Infinity or NaN. Keep the full original token for correctly
        // rounded conversion and signed-zero preservation.
        let start=self.pos;
        if self.peek()==Some('-'){self.pos+=1;}
        match self.peek(){
            Some('0')=>self.pos+=1,
            Some('1'..='9')=>{
                self.pos+=1;
                while matches!(self.peek(),Some(c) if c.is_ascii_digit()){self.pos+=1;}
            }
            _=>return Err("SyntaxError: Invalid number in JSON".into()),
        }
        if self.peek()==Some('.'){
            self.pos+=1;
            if !matches!(self.peek(),Some('0'..='9')){
                return Err("SyntaxError: Invalid fractional part in JSON".into());
            }
            while matches!(self.peek(),Some(c) if c.is_ascii_digit()){self.pos+=1;}
        }
        if matches!(self.peek(),Some('e'|'E')){
            self.pos+=1;
            if matches!(self.peek(),Some('+'|'-')){self.pos+=1;}
            if !matches!(self.peek(),Some('0'..='9')){
                return Err("SyntaxError: Invalid exponent in JSON".into());
            }
            while matches!(self.peek(),Some(c) if c.is_ascii_digit()){self.pos+=1;}
        }
        let text:String=self.chars[start..self.pos].iter().collect();
        text.parse::<f64>()
            .map(crate::vm::helpers::num_value)
            .map_err(|_|"SyntaxError: Invalid number in JSON".into())
    }
    fn parse_array(&mut self)->Result<Value,String>{
        self.expect('[')?;
        let mut elems:Vec<(Value,Option<(usize,usize)>)>=Vec::new();
        self.skip_ws();
        if self.peek()==Some(']'){
            self.pos+=1;
            return Ok(self.make_array(elems));
        }
        loop{
            let (value,start,end)=self.parse_value()?;
            let span=if matches!(value,Value::Object(_)){None}else{Some((start,end))};
            elems.push((value,span));
            self.skip_ws();
            match self.next(){
                Some(',')=>continue,
                Some(']')=>return Ok(self.make_array(elems)),
                _=>return Err("SyntaxError: Expected ',' or ']' in JSON".into()),
            }
        }
    }
    fn parse_object(&mut self)->Result<Value,String>{
        self.expect('{')?;
        let mut pairs:Vec<(String,Value,Option<(usize,usize)>)>=Vec::new();
        self.skip_ws();
        if self.peek()==Some('}'){
            self.pos+=1;
            return Ok(self.make_object(pairs));
        }
        loop{
            self.skip_ws();
            let key=match self.parse_string()?{
                Value::String(s)=>s,
                // Shape names are Rust Strings: a lone-surrogate key cannot
                // be represented and degrades to U+FFFD exactly as before,
                // while paired surrogates now combine into the proper key.
                Value::Utf16String(u)=>String::from_utf16_lossy(&u).into(),
                _=>String::new().into(),
            };
            self.skip_ws();
            self.expect(':')?;
            let (value,start,end)=self.parse_value()?;
            let span=if matches!(value,Value::Object(_)){None}else{Some((start,end))};
            pairs.push((key.to_string(),value,span));
            self.skip_ws();
            match self.next(){
                Some(',')=>continue,
                Some('}')=>return Ok(self.make_object(pairs)),
                _=>return Err("SyntaxError: Expected ',' or '}' in JSON".into()),
            }
        }
    }
    fn make_array(&mut self,elems:Vec<(Value,Option<(usize,usize)>)>)->Value{
        let shape=self.heap.create_shape(
            "Array".into(),
            vec![],
            vec![],
            crate::vm::helpers::FLAG_ARRAY,
            crate::ir::types::ElemKind::PackedObject,
        );
        let obj=self.heap.allocate(shape,elems.len());
        let id=obj.0;
        {
            let h=self.heap.get_mut(obj);
            for (i,(v,_)) in elems.iter().enumerate(){
                h.fields[i]=v.clone();
            }
        }
        for (i,(v,span)) in elems.into_iter().enumerate(){
            if let Some((start,end))=span{
                let source:String=self.chars[start..end].iter().collect();
                self.records.insert((id,i.to_string()),(v,source));
            }
        }
        Value::Object(obj)
    }
    fn make_object(&mut self,pairs:Vec<(String,Value,Option<(usize,usize)>)>)->Value{
        // CreateDataProperty semantics for a repeated key: the first
        // occurrence fixes the position, the last one the value.
        let mut names:Vec<String>=Vec::with_capacity(pairs.len());
        let mut kept:Vec<(String,Value,Option<(usize,usize)>)>=Vec::with_capacity(pairs.len());
        for (key,value,span) in pairs{
            if let Some(slot)=kept.iter_mut().find(|(k,_,_)|*k==key){
                slot.1=value;
                slot.2=span;
            }else{
                names.push(key.clone());
                kept.push((key,value,span));
            }
        }
        let shape=self.heap.create_shape(
            "Object".into(),
            names,
            vec![crate::vm::helpers::dynamic_field_type();kept.len()],
            0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let obj=self.heap.allocate(shape,kept.len());
        let id=obj.0;
        {
            let h=self.heap.get_mut(obj);
            for (i,(_,v,_)) in kept.iter().enumerate(){
                h.fields[i]=v.clone();
            }
        }
        for (key,v,span) in kept.into_iter(){
            if let Some((start,end))=span{
                let source:String=self.chars[start..end].iter().collect();
                self.records.insert((id,key),(v,source));
            }
        }
        Value::Object(obj)
    }
}
