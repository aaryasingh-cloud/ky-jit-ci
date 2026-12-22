// JX-VM Interpreter — Phase 1.3 (AGENTS.md §1.3, §9 Agent 3)
//
// Register-bytecode dispatch loop for the core opcode families (spec/
// bytecode-semantics.md §1): values, conversion, arithmetic/comparison,
// control flow, direct calls, exceptions. The verifier (`vm/verify.rs`) runs
// before any execution; the interpreter still returns `Err` (never panics)
// on malformed input.
//
// Frame = register file + PC + handler table (spec §1.8). Calls push frames;
// `Throw` unwinds to the innermost handler whose protected range contains the
// throwing PC — for a try/finally that handler IS the finally block, so
// finallys already run on throw — or propagates to the caller frame. `Ret`
// first consults the handler table via `exceptions::plan_unwind`: a return
// inside a try-with-finally enters the innermost finally block and suspends
// the return completion (`Interpreter::pending_stack`) until that block
// finishes, then resumes outward before the frame pops.

use std::rc::Rc;

use crate::reference::interpreter::{Heap, ObjectRef, Value};
use crate::vm::bytecode::{BytecodeFunction, BytecodeModule, Handler, Pc};
use crate::vm::exceptions::{self, Completion, UnwindPlan};
use crate::vm::helpers::{heap_get_mut, object_elem_kind};
use crate::vm::opcodes::{BlockId, Instr, Reg};
use crate::vm::verify::verify_module;

/// One execution frame: a register file, a bytecode PC, the function's
/// handler table (copied at frame entry; the pending exception is bound by
/// the handler-entry `Catch` instruction), plus the Phase 2 dynamic state:
/// the `this` binding, the closure environment object, and — for `New` —
/// the freshly allocated constructor `this` used as the result when the
/// constructor returns a non-object.
/// How a pushed reaction frame's return value becomes the promise delivered
/// to the `.then` call site (eager model): `Wrap` fulfills a fresh promise
/// with the callback's result; `Adopt` delivers the given promise unchanged
/// (`Promise.finally` passes the original state/value through).
#[derive(Debug, Clone, PartialEq)]
pub enum RetPromise {
    Wrap,
    Adopt(Value),
    Executor(Value),
    AsyncResume(Value),
    AsyncFromSyncConstructor(Value),
    AwaitConstructor(Value),
    Combinator { cell: Value, stage: crate::vm::ops_async::CombineStage },
    ThenGetter { target: Value, receiver: Value, restore: Option<Value>, deliver: Option<Value> },
}

/// Promise reaction/adoption work retains heap values, never raw pointers.
#[derive(Debug, Clone)]
pub(crate) struct PromiseJob {
    pub source: Value,
    pub target: Value,
    pub fulfill: Value,
    pub reject: Value,
    pub finally: bool,
    pub adopt: bool,
    pub thenable: bool,
    pub await_frame: Option<Box<SuspendedAsync>>,
    // When awaiting the result of a finally callback, a successful
    // completion restores this original settled promise.
    pub restore: Option<Value>,
}

impl PromiseJob {
    fn roots(&self, roots: &mut Vec<ObjectRef>) {
        use crate::vm::helpers::{push_value_roots, push_opt_value_roots};
        for v in [&self.source, &self.target, &self.fulfill, &self.reject] {
            push_value_roots(v, roots);
        }
        push_opt_value_roots(self.restore.as_ref(), roots);
        if let Some(s) = &self.await_frame {
            roots.extend(s.frame.gc_roots());
            push_opt_value_roots(s.pending.as_ref().and_then(|p| p.value.as_ref()), roots);
        }
    }
    fn remap(&mut self, remap: &[usize]) {
        use crate::vm::helpers::{remap_value_mut, remap_opt_value_mut};
        for v in [&mut self.source, &mut self.target, &mut self.fulfill, &mut self.reject] {
            remap_value_mut(v, remap);
        }
        remap_opt_value_mut(self.restore.as_mut(), remap);
        if let Some(s) = &mut self.await_frame {
            s.frame.remap_refs(remap);
            remap_opt_value_mut(s.pending.as_mut().and_then(|p| p.value.as_mut()), remap);
        }
    }
}

/// Suspended iterator-protocol step for `Instr::IteratorClose`: which frame
/// was pushed and what to do when it returns (spec IteratorClose / GetMethod).
#[derive(Debug, Clone)]
pub enum PendingIterProto {
    /// The `return` accessor's getter was pushed; its result is the close
    /// method to invoke with the recorded receiver.
    ReturnGetter { iter: Value, throwing: bool },
    /// The close method itself was pushed; its result must be an Object
    /// (a non-Object result is a TypeError, discarded when `throwing`).
    CloseMethod { throwing: bool },
}

#[derive(Debug, Clone)]
pub struct Frame {
    pub func: u32,
    pub regs: Vec<Value>,
    pub pc: Pc,
    pub handlers: Vec<Handler>,
    pub pending: Option<Value>,
    pub this_val: Value,
    pub env: Option<Value>,
    pub ctor_this: Option<Value>,
    /// The closure value this frame was called through (set by
    /// `prepare_call`), so a named function expression/declaration body can
    /// reference its own name (recursion) via `GetSelfClosure`.
    pub self_closure: Option<Value>,
    /// Yield queue of a generator frame (eager model, matching the reference
    /// interpreter): each `Yield`/`YieldStar` appends here; when the frame
    /// returns, `pop_return` packs the queue into a Generator object.
    pub yields: Vec<Value>,
    /// All call arguments (params occupy registers 0..param_count; the rest
    /// are only reachable through `RestArgs`, for rest parameters).
    pub args: Vec<Value>,
    /// The class object when this frame is running a class constructor
    /// (`new C()` / `super(...)` on a Class object), else None. Drives the
    /// derived-constructor `this`-initialization check on `Ret`.
    pub ctor_class: Option<Value>,
    pub(crate) new_target_override: Option<Value>,
    /// Set by `SuperCall` once the superclass constructor ran against this
    /// frame's `this` (derived-constructor initialization).
    pub super_initialized: bool,
    /// True when this frame was pushed by a `SuperCall` — its return marks
    /// the *caller's* frame super-initialized.
    pub is_super_ctor_call: bool,
    /// Env stack for `with`: `push_with_env` saves the current env here and
    /// `pop_env` restores it (nested `with`s stack). `PushEnv` (function
    /// entry) does not touch this stack.
    pub env_stack: Vec<Option<Value>>,
    /// Pending ToPrimitive chain for a `to_prop_key` op on an object:
    /// the object being converted and which method was last tried
    /// (0 = valueOf, 1 = toString). Set when the op pushes a method call;
    /// `pop_return` uses it to continue the chain when the method returns
    /// an object.
    pub tpk_obj: Option<Value>,
    pub tpk_stage: Option<u8>,
    /// Pending chained method call for `CallMethod`/`CallMethodSpread` whose
    /// key resolved to a getter: when the getter frame returns, its value is
    /// the callee and `pop_return` calls it with `this` = the receiver and
    /// the collected args (spec: `obj.m(...)` reads obj.m via [[Get]], which
    /// fires accessors).
    pub pending_mcall: Option<(Reg, Value, Vec<Value>)>,
    /// Pending iterator-protocol continuation for `Instr::IteratorClose`,
    /// set on the CALLER frame before the getter / close-method frame is
    /// pushed (spec GetMethod fires an accessor `return`, and the close
    /// method's own result must be an Object). `finish_call` resumes the
    /// protocol step when that frame returns.
    pub pending_iter_proto: Option<PendingIterProto>,
    pub pending_collection: Vec<crate::vm::ops_classes::CollectionCallback>,
    pub(crate) pending_reflect: Vec<crate::vm::ops_async::ReflectContinuation>,
    /// True on a frame pushed to run an iterator's `return` method — or the
    /// getter that produced it — during `IteratorClose`. When such a frame
    /// raises and the original completion was a throw, `unwind` discards
    /// the close error and resumes the original (spec IteratorClose: the
    /// original throw completion propagates).
    pub is_iter_close: bool,
    /// The `throwing` flag of the `IteratorClose` that pushed this frame.
    pub iter_close_throwing: bool,
    /// Set on a reaction frame pushed by `Promise.then`/`catch`/`finally`:
    /// `pop_return` turns the frame's return value into the promise written
    /// to the call site's `dst`.
    pub ret_promise: Option<RetPromise>,
    /// The Generator object this frame produces, materialised by the first
    /// `Yield` (true suspension, spec §25.2): the frame freezes itself into
    /// `Interpreter::suspended_gens` at every yield, so the object identity
    /// the caller saw is stable across suspensions.
    pub gen_obj: Option<Value>,
    /// True while this frame is a generator body resumed by
    /// `next()`/`throw()`: an exception escaping it must surface at that
    /// call site, so `unwind` stops here instead of continuing into the
    /// (parked) caller's handler table.
    pub is_gen_resume: bool,
    /// True on a frame pushed by a plain sync-generator call that has not
    /// started running yet (spec §25.2: calling `g` runs NO body code). The
    /// exec loop parks such a frame immediately — the Generator object is
    /// delivered to the call site and the body waits for the first `next()`.
    pub gen_start: bool,
}

/// An abrupt completion suspended while a frame's innermost finally handler
/// block runs. Set by the `Ret` path (a return inside a try-with-finally
/// enters the finally block instead of popping the frame); when that block
/// reaches its trailing `Throw` (`resume_pc`), the completion resumes
/// outward instead of rethrowing the value the entry `Catch` bound. The
/// `Throw` path does not need this — a finally block's trailing `Throw`
/// rethrows the caught value through `unwind` directly.
///
/// Stored in `Interpreter::pending_stack`, parallel to `frames`. Frames are
/// also pushed by `ops_calls::prepare_call`, which cannot touch this state,
/// so the stack is synced lazily by `sync_pending` (pad with `None` on push,
/// truncate on pop).
#[derive(Debug, Clone)]
struct PendingUnwind {
    completion: Completion,
    value: Option<Value>,
    resume_pc: Option<Pc>,
    /// For `Break`/`Continue` completions: the block to transfer to once all
    /// covering finally blocks have run.
    target: Option<BlockId>,
}

/// A sync generator body frozen at a `yield` (spec §25.2): the frame is
/// parked at the resume point (the instruction after the `Yield`) and
/// `yield_dst` is the register that receives the value passed to the
/// resuming `next(v)`. `GEN_START` marks a body that has not started yet
/// (the first `next()` binds no value).
#[derive(Debug, Clone)]
pub struct SuspendedGen {
    pub frame: Frame,
    pub yield_dst: Reg,
    /// The frame's suspended abrupt completion (a return/break/continue
    /// waiting on a covering finally block, or a throw bound by `unwind`),
    /// saved when the frame parked at a `yield` inside that block —
    /// `sync_pending` would otherwise truncate it with the frame. Restored
    /// on resume so the block's trailing `Throw` resumes the completion
    /// instead of rethrowing the catch-bound value.
    pub pending: Option<PendingUnwind>,
}

impl SuspendedGen {
    pub(crate) fn trace_pending(&self, roots: &mut Vec<ObjectRef>) {
        crate::vm::helpers::push_opt_value_roots(
            self.pending.as_ref().and_then(|p|p.value.as_ref()), roots);
    }
    pub(crate) fn remap_pending(&mut self, remap: &[usize]) -> bool {
        crate::vm::helpers::remap_opt_value_mut(
            self.pending.as_mut().and_then(|p|p.value.as_mut()), remap)
    }
}

/// AsyncFunction Await continuation. Keep the original PC for rejection;
/// normal completion advances exactly once after writing the destination.
#[derive(Debug, Clone)]
pub(crate) struct SuspendedAsync {
    frame: Frame,
    pending: Option<PendingUnwind>,
    dst: Reg,
}

/// `SuspendedGen::yield_dst` sentinel: the body has not started running, so
/// a resuming `next(v)` binds nothing (spec §25.2 `GeneratorStart`).
pub const GEN_START: Reg = u32::MAX;

/// Optional host-side Promise rejection evidence. Handled identities are
/// weak; unhandled rejections remain rooted until the host checkpoint.
#[derive(Default)]
struct RejectionAudit {
    handled: std::collections::HashSet<usize>,
    unhandled: std::collections::HashSet<usize>,
}

#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub struct AsyncAuditSnapshot {
    pub unhandled_rejections: usize,
    pub runnable_jobs: usize,
    pub pending_reactions: usize,
    pub active_job: bool,
    pub active_frames: usize,
    pub root_awaiting: bool,
}

/// The bytecode interpreter. Owns the call stack of frames and the heap the
/// object/array/closure opcodes allocate into (Phase 2).
pub struct Interpreter {
    pub frames: Vec<Frame>,
    /// Set when the entry frame returns; `exec` turns it into the result.
    done: Option<Value>,
    // A verified entry-frame Await can park before the host result exists.
    root_awaiting: bool,
    pub(crate) promise_jobs: std::collections::VecDeque<PromiseJob>,
    pub(crate) promise_waiters: Vec<PromiseJob>,
    pub(crate) active_promise_job: Option<PromiseJob>,
    rejection_audit: Option<RejectionAudit>,
    module_envs: std::collections::BTreeMap<crate::vm::modules::ModuleId,Value>,
    active_module_unit: Option<crate::vm::modules::ModuleId>,
    module_instantiating: bool,
    module_boundary_reached: bool,
    module_parked: std::collections::BTreeMap<crate::vm::modules::ModuleId,Frame>,
    module_graph_stepping: bool,
    module_awaiting: std::collections::BTreeMap<crate::vm::opcodes::FuncIdx,crate::vm::modules::ModuleId>,
    module_fulfilled: std::collections::BTreeSet<crate::vm::modules::ModuleId>,
    module_graph_result: Option<Value>,
    module_namespaces: std::collections::BTreeMap<crate::vm::modules::ModuleId,Value>,
    module_source_paths: std::collections::BTreeMap<crate::vm::modules::ModuleId,std::path::PathBuf>,
    module_identity_paths: std::collections::BTreeMap<std::path::PathBuf,crate::vm::modules::ModuleId>,
    module_cycle_group: std::collections::BTreeMap<crate::vm::modules::ModuleId,crate::vm::modules::ModuleId>,
    module_cycle_remaining: std::collections::BTreeMap<crate::vm::modules::ModuleId,usize>,
    module_cycle_promises: std::collections::BTreeMap<crate::vm::modules::ModuleId,Value>,
    module_failed: std::collections::BTreeMap<crate::vm::modules::ModuleId,Value>,
    module_loading_target: Option<Value>,
    pub heap: Heap,
    pub(crate) buffers: crate::runtime::buffer::BufferTable,
    /// Host output occurred during this run. Never echo a second completion.
    pub printed: bool,
    object_shape_id: Option<u32>,
    pub array_shape_id: Option<u32>,
    pub closure_shape_id: Option<u32>,
    /// Cached special-object shapes (see `ops_async.rs`): Generator objects,
    /// Promise objects, and `{value, done}` iterator results.
    pub generator_shape_id: Option<u32>,
    pub async_generator_shape_id: Option<u32>,
    pub promise_shape_id: Option<u32>,
    pub iter_result_shape_id: Option<u32>,
    /// Parallel to `frames` (lazily synced): the abrupt completion each
    /// frame has suspended while running a finally block, if any.
    pending_stack: Vec<Option<PendingUnwind>>,
    /// The global environment object (installed by `set_global_env`, emitted
    /// once at the top of `<main>`): the fallback env for GetEnv/SetEnv in
    /// frames with no closure env.
    pub global_env: Option<Value>,
    /// Whether standard builtins have been initialized on the global env.
    builtins_initialized: bool,
    /// Fresh-symbol counter for the `Symbol()` builtin (well-known symbols
    /// live at u64::MAX-*, so user symbols start at 1).
    pub next_symbol_id: u64,
    pub(crate) symbol_registry: crate::runtime::symbol::SymbolRegistry,
    /// Cached `X.prototype` objects for builtin constructors
    /// (`ops_classes::builtin_proto_for`).
    pub builtin_protos: std::collections::HashMap<String, crate::reference::interpreter::ObjectRef>,
    /// The module currently being executed. `eval`/`Function` merge their
    /// freshly compiled functions into this module (appended, fids
    /// remapped) so closures created at runtime stay callable; every exec
    /// iteration re-reads it, so existing frames keep valid func indices
    /// (appended functions never move earlier ones).
    pub module: Option<Rc<BytecodeModule>>,
    /// Bounded cache of runtime-compiled eval/Function sources.
    pub eval_cache: crate::vm::eval::EvalCache,
    /// The value of the most recent uncaught exception (set by `unwind`
    /// when the frame stack empties), so an `eval` frame's abrupt
    /// completion can be re-thrown in the caller as a JS exception.
    pub uncaught: Option<Value>,
    /// Per-object property attributes (writable, enumerable, configurable)
    /// for own named properties, keyed by (object index, plain key). The
    /// lowerer marks class/object-literal METHODS with a `«m»` key prefix,
    /// which `set_prop_object` strips and records here as non-enumerable
    /// (ES: methods are {writable: true, enumerable: false, configurable:
    /// true}); everything else defaults to (true, true, true).
    pub property_attrs: std::collections::HashMap<(usize, String), (bool, bool, bool)>,
    /// Temporal built-in function deletion tracked by stable method/key identity.
    pub object_static_storage: Option<ObjectRef>,
    /// Compiled RegExp slots keyed by the canonical heap object identity; never a second object/runtime.
    pub(crate) regexp_slots: std::collections::HashMap<usize,std::sync::Arc<crate::runtime::regexp::Regex>>,
    /// Native Temporal slots belong to the existing canonical heap owners.
    pub(crate) temporal_epoch_slots: std::collections::HashMap<usize,crate::runtime::temporal::NativeTemporal>,
    /// Observable native static properties are canonical heap objects, not a parallel object runtime.
    pub(crate) native_static_objects: std::collections::HashMap<String,ObjectRef>,
    pub temporal_builtin_deleted: std::collections::HashSet<(String,String)>,
    /// Properties deleted from an object that the builtin-method fast path
    /// (`builtin_method_for`) would otherwise re-serve — e.g.
    /// `delete Array.prototype[Symbol.iterator]`. Keyed by the object's heap
    /// index and the internal key name. A recorded deletion suppresses the
    /// fast path so the read walks the chain and returns `undefined`, exactly
    /// like node (a deleted builtin-served property is gone, not re-materialised).
    pub deleted_builtin_props: std::collections::HashSet<(usize, String)>,
    /// Sync generator bodies frozen at a `yield` (spec §25.2), keyed by the
    /// Generator object's heap index. A `Yield` snapshots the running frame
    /// here and hands the Generator object back to the caller; `next(v)` /
    /// `throw(e)` restore the snapshot and run the body until it parks
    /// again, returns, or an exception escapes the generator frame.
    pub suspended_gens: std::collections::HashMap<usize, SuspendedGen>,
    /// The generator object whose body is running inside a
    /// `next()`/`throw()` resume; the exec loop parks when that body yields.
    gen_run: Option<usize>,
    /// Set when the body running under `gen_run` parks (yields) or
    /// completes; observed by `run_gen_body`.
    gen_parked: bool,
    /// Set by `unwind` when an exception escapes a resumed generator body:
    /// the value to raise at the `next()`/`throw()` call site (the frame
    /// stack is already back to the parked caller).
    gen_escape: Option<Value>,
}

impl Interpreter {
    pub fn new() -> Self {
        let mut heap = Heap::new();
        // Base Object shape (id 1), matching the reference interpreter.
        let object_shape_id = Some(heap.create_shape(
            "Object".into(),
            vec![],
            vec![],
            0,
            crate::ir::types::ElemKind::PackedObject,
        ));
        Interpreter {
            frames: Vec::new(),
            done: None,
            root_awaiting: false,
            promise_jobs: std::collections::VecDeque::new(),
            promise_waiters: Vec::new(),
            active_promise_job: None,
            rejection_audit: None,
            module_envs: Default::default(),
            active_module_unit: None,
            module_instantiating:false,
            module_boundary_reached:false,
            module_parked:Default::default(),
            module_graph_stepping:false,
            module_awaiting:Default::default(),
            module_fulfilled:Default::default(),
            module_graph_result:None,
            module_namespaces:Default::default(),
            module_source_paths:Default::default(),
            module_identity_paths:Default::default(),
            module_cycle_group:Default::default(),
            module_cycle_remaining:Default::default(),
            module_cycle_promises:Default::default(),
            module_failed:Default::default(),
            module_loading_target:None,
            heap,
            buffers: Default::default(),
            printed: false,
            object_shape_id,
            array_shape_id: None,
            closure_shape_id: None,
            generator_shape_id: None,
            async_generator_shape_id: None,
            promise_shape_id: None,
            iter_result_shape_id: None,
            pending_stack: Vec::new(),
            global_env: None,
            builtins_initialized: false,
            next_symbol_id: 1,
            symbol_registry: Default::default(),
            builtin_protos: std::collections::HashMap::new(),
            module: None,
            eval_cache: crate::vm::eval::EvalCache::new(64),
            uncaught: None,
            property_attrs: std::collections::HashMap::new(),
            object_static_storage: None,
            regexp_slots: std::collections::HashMap::new(),
            temporal_epoch_slots: std::collections::HashMap::new(),
            native_static_objects: std::collections::HashMap::new(),
            temporal_builtin_deleted: std::collections::HashSet::new(),
            deleted_builtin_props: std::collections::HashSet::new(),
            suspended_gens: std::collections::HashMap::new(),
            gen_run: None,
            gen_parked: false,
            gen_escape: None,
        }
    }

    /// The cached base Object shape id.
    pub fn object_shape(&mut self) -> u32 {
        self.object_shape_id.unwrap_or_else(|| {
            let id = self.heap.create_shape(
                "Object".into(),
                vec![],
                vec![],
                0,
                crate::ir::types::ElemKind::PackedObject,
            );
            self.object_shape_id = Some(id);
            id
        })
    }

    /// Verify then execute the module's entry function. Returns its return
    /// value, or `Err` with the thrown value rendered as a string.
    pub fn run(&mut self, module: &BytecodeModule) -> Result<Value, String> {
        self.run_with_env(module,None)
    }

    fn run_with_env(&mut self,module:&BytecodeModule,entry_env:Option<Value>)->Result<Value,String>{
        self.printed=false;
        verify_module(module).map_err(|errs| format!("bytecode verify failed: {errs:?}"))?;
        let entry = module
            .functions
            .get(module.entry as usize)
            .ok_or_else(|| format!("entry function {} out of range", module.entry))?;
        let frame = Frame {
            func: module.entry,
            regs: vec![Value::Undefined; entry.register_count as usize],
            pc: Pc::new(0, 0),
            handlers: entry.handlers.clone(),
            pending: None,
            this_val: Value::Undefined,
            env: entry_env,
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
        };
        // The running module lives behind an Rc so `eval`/`Function` can
        // merge runtime-compiled functions into it (see `Interpreter::module`).
        self.module = Some(Rc::new(module.clone()));
        self.frames.push(frame);
        self.exec()
    }

    /// Execute another verified compilation unit in the same realm. Keep
    /// earlier function IDs stable: closures and suspended continuations
    /// created by the prelude still reference the original module arena.
    pub fn run_next_verified(&mut self, extra: &BytecodeModule) -> Result<Value, String> {
        self.run_next_with_env(extra,None)
    }

    fn run_next_with_env(&mut self,extra:&BytecodeModule,env:Option<Value>)->Result<Value,String>{
        if !self.frames.is_empty() || self.root_awaiting || self.done.is_some() {
            return Err("cannot enter another unit while guest execution is active".into());
        }
        verify_module(extra).map_err(|errs|format!("bytecode verify failed: {errs:?}"))?;
        let base = self.module.clone().ok_or("missing realm bytecode arena")?;
        let offset = base.functions.len();
        let mut merged = crate::vm::eval::merge_module(&base, extra, offset);
        merged.entry = u32::try_from(offset).ok().and_then(|o|o.checked_add(extra.entry)).ok_or("module entry index overflow")?;
        self.run_with_env(&merged,env)
    }

    pub(crate) fn publish_module_env(&mut self,env:Value)->Result<(),String>{
        if let Some(id)=self.active_module_unit {
            if !matches!(env,Value::Object(_)){return Err("invalid module declaration environment".into());}
            self.module_envs.insert(id,env);
        }
        Ok(())
    }

    pub(crate) fn module_instantiation_boundary(&mut self)->Result<(),String>{
        if self.module_instantiating {
            if self.active_module_unit.is_none()||self.frames.len()!=1{return Err("invalid module instantiation boundary".into());}
            self.module_boundary_reached=true;
        }
        Ok(())
    }

    /// A Script can request dynamic modules without becoming a module
    /// itself. The reserved host owner is not a registry record or an
    /// observable global binding; regular Script instantiation is intact.
    pub fn run_script_with_imports(&mut self,module:&BytecodeModule,path:&std::path::Path)->Result<Value,String>{
        let owner=crate::vm::modules::ModuleId(u32::MAX);
        if !self.frames.is_empty()||self.global_env.is_some()||self.module_graph_stepping{
            return Err("script dynamic import requires a fresh realm".into());
        }
        let path=std::path::absolute(path).map_err(|e|format!("invalid script source path: {e}"))?;
        self.module_source_paths.insert(owner,path);
        self.module_graph_stepping=true;
        let result=self.run(module);
        self.module_graph_stepping=false;
        let result=result?;
        self.module_graph_result=Some(result);
        self.module_fulfilled.insert(owner);
        let mut registry=crate::vm::modules::ModuleRegistry::new();
        self.evaluate_async_module_graph(&mut registry,owner,&[],&Default::default())
    }

    pub(crate) fn script_import_binding(&self)->Option<Value>{
        self.module_source_paths.contains_key(&crate::vm::modules::ModuleId(u32::MAX)).then(||Value::BuiltinMethod{
            method:"ModuleInternal.import".into(),receiver:Box::new(Value::Int(-1))
        })
    }

    pub(crate) fn has_linked_module_envs(&self)->bool{
        self.active_module_unit.is_some()||!self.module_envs.is_empty()
    }

    /// Evaluate a precompiled synchronous named-binding graph in
    /// an already initialized realm. Preflight all units and aliases before
    /// entering any module. All environments and hoisted functions are instantiated before any
    /// evaluation. Namespace objects and asynchronous graph scheduling are not
    /// silently substituted with ordinary objects or sequential awaits.
    pub fn run_linked_modules(&mut self,registry:&mut crate::vm::modules::ModuleRegistry,root:crate::vm::modules::ModuleId)->Result<Value,String>{
        use crate::vm::modules::ModuleStatus;
        if !self.frames.is_empty()||self.root_awaiting||self.done.is_some()||!self.module_envs.is_empty(){
            return Err("module graph requires an idle fresh realm".into());
        }
        if self.global_env.is_none(){return Err("missing initialized realm".into());}
        registry.link(root)?;
        let order=registry.evaluation_order(root)?;
        let dynamic_cache=order.iter().any(|id|registry.get(*id).is_some_and(|r|r.has_dynamic_import));
        let async_units=self.instantiate_module_units(registry,&order,dynamic_cache)?;
        if dynamic_cache||!async_units.is_empty(){
            return self.evaluate_async_module_graph(registry,root,&order,&async_units);
        }
        // Phase 3: resume each verified body exactly once in DFS postorder.
        // The bytecode arena already contains every function; closure IDs
        // stay stable across the entire graph, including circular calls.
        let mut result=Value::Undefined;
        for id in order{
            let frame=self.module_parked.remove(&id).ok_or("missing instantiated module frame")?;
            let arena=self.module.as_mut().ok_or("missing module bytecode arena")?;
            std::rc::Rc::make_mut(arena).entry=frame.func;
            registry.set_status(id,ModuleStatus::Evaluating)?;
            self.active_module_unit=Some(id);
            self.frames.push(frame);
            self.sync_pending();
            let evaluated=self.exec();
            self.active_module_unit=None;
            result=evaluated?;
            if dynamic_cache{self.module_mark_fulfilled(id)?;}
            registry.set_status(id,ModuleStatus::Evaluated)?;
        }
        // The entire synchronous graph evaluates in one job. Reactions
        // queued by dependencies must not run before the importing module.
        self.done=Some(result);
        self.exec()
    }

    fn instantiate_module_units(&mut self,registry:&crate::vm::modules::ModuleRegistry,order:&[crate::vm::modules::ModuleId],dynamic_cache:bool)->Result<std::collections::BTreeSet<crate::vm::modules::ModuleId>,String>{
        use crate::vm::modules::{ModuleStatus,ExportResolution,ResolvedBinding};
        let mut plans=Vec::new();
        let mut async_units=std::collections::BTreeSet::new();
        for id in order.iter().copied(){
            let r=registry.get(id).ok_or("missing linked record")?;
            if self.module_envs.contains_key(&id){continue;}
            if r.status!=ModuleStatus::Linked{return Err("module graph already evaluated or not linked".into());}
            verify_module(&r.module).map_err(|e|format!("bytecode verify failed: {e:?}"))?;
            let entry=r.module.functions.get(r.module.entry as usize).ok_or("missing module entry")?;
            if crate::vm::helpers::display_fn_name(&entry.name)!="«module-body»"{
                return Err("graph unit requires module bytecode".into());
            }
            if r.has_tla||entry.blocks.iter().flat_map(|b|&b.instrs).any(|i|matches!(i,Instr::Await{..})){
                async_units.insert(id);
            }
            let mut aliases=Vec::new();
            for i in &r.imports{
                let binding=if i.imported_name=="*"{ResolvedBinding::Namespace(i.module)}else{
                    match registry.resolve_binding(i.module,&i.imported_name)?{
                        ExportResolution::Binding(binding)=>binding,
                        _=>return Err("unsupported module import resolution".into()),
                    }
                };
                aliases.push((i.local_binding.clone(),binding));
            }
            plans.push((id,aliases));
        }
        if dynamic_cache {
            let (group,members)=registry.cycle_groups(order)?;
            for (id,units) in members{
                if units.iter().all(|u|self.module_cycle_group.contains_key(u)){continue;}
                if units.iter().any(|u|self.module_cycle_group.contains_key(u)){return Err("extension changed a previously linked SCC".into());}
                for unit in &units{
                    self.module_cycle_group.insert(*unit,*group.get(unit).ok_or("missing SCC group")?);
                }
                self.module_cycle_remaining.insert(id,units.len());
                let promise=self.vm_pending_promise()?;
                self.audit_promise_handled(&promise);
                self.module_cycle_promises.insert(id,promise);
            }
            for id in order{
                let r=registry.get(*id).ok_or("missing cached module")?;
                if let Some(path)=&r.source_path{self.module_source_paths.insert(*id,path.clone());}
                if let Some(path)=&r.identity_path{self.module_identity_paths.insert(path.clone(),*id);}
            }
        }
        // Phase 1: instantiate every reachable declaration environment.
        // The import record is initially empty; no guest body runs here.
        for (id,_) in &plans{
            let env=self.vm_new_object()?;
            let global=self.global_env.clone().ok_or("missing initialized realm")?;
            if !self.vm_set_prop(env.clone(),Value::String("«outer»".into()),global)?{
                return Err("cannot initialize import environment".into());
            }
            let record=registry.get(*id).ok_or("missing instantiating module")?;
            if record.has_import_meta {
                let path=record.source_path.as_ref().ok_or("import.meta requires a module source path")?;
                let mut url=String::from("file://");
                for b in path.to_string_lossy().bytes(){
                    if b.is_ascii_alphanumeric()||matches!(b,b'/'|b'-'|b'_'|b'.'|b'~'){url.push(char::from(b));}
                    else{use std::fmt::Write;let _=write!(&mut url,"%{b:02X}");}
                }
                let meta=self.vm_new_object()?;
                self.vm_set_proto(meta.clone(),Value::Null)?;
                if !self.vm_set_prop(meta.clone(),Value::String("url".into()),Value::String(url))? ||
                   !self.vm_set_prop(env.clone(),Value::String("«import.meta»".into()),meta)?{
                    return Err("cannot initialize import.meta".into());
                }
            }
            if record.has_dynamic_import {
                let receiver=Value::Int(i32::try_from(id.0).map_err(|_|"module id exceeds import range")?);
                let import=Value::BuiltinMethod{method:"ModuleInternal.import".into(),receiver:Box::new(receiver)};
                if !self.vm_set_prop(env.clone(),Value::String("«dynamic-import»".into()),import)?{return Err("cannot initialize import binding".into());}
            }
            self.active_module_unit=Some(*id);
            self.module_instantiating=true;
            let unit=&registry.get(*id).ok_or("missing module bytecode")?.module;
            let instantiated=self.run_next_with_env(unit,Some(env));
            self.module_instantiating=false;
            self.module_boundary_reached=false;
            self.active_module_unit=None;
            instantiated?;
            if !self.module_envs.contains_key(id)||!self.module_parked.contains_key(id){
                return Err("module did not reach declaration instantiation boundary".into());
            }
        }
        // Allocate only the namespaces requested, and their recursively
        // referenced namespace exports. All shells exist before wiring
        // any fields so namespace-export cycles preserve object identity.
        let mut namespaces=self.module_namespaces.clone();
        let mut needed:Vec<_>=plans.iter().flat_map(|(_,a)|a.iter().filter_map(|(_,b)|match b{
            ResolvedBinding::Namespace(id)=>Some(*id),_=>None})).collect();
        if dynamic_cache{needed.extend(order.iter().copied());}
        let mut ns_plans=Vec::new();
        while let Some(id)=needed.pop(){
            if namespaces.contains_key(&id){continue;}
            let bindings=registry.namespace_bindings(id)?;
            let tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").unwrap());
            let mut keys:Vec<_>=bindings.iter().map(|(k,_)|k.clone()).collect();
            if keys.iter().any(|k|k.starts_with("@@symbol:")||k.starts_with("@@sym:")){
                return Err("namespace export conflicts with internal symbol representation".into());
            }
            keys.push(tag.clone());
            let sid=self.heap.create_shape("ModuleNamespace".into(),keys.clone(),vec![],0,crate::vm::helpers::object_elem_kind());
            let obj=self.heap.allocate(sid,keys.len());
            let h=heap_get_mut(&mut self.heap,obj)?;
            crate::runtime::object::prevent_extensions(h);
            h.fields[keys.len()-1]=Value::String("Module".into());
            for name in &keys{let is_tag=name==&tag;self.property_attrs.insert((obj.0,name.clone()),(!is_tag,!is_tag,false));}
            namespaces.insert(id,Value::Object(obj));
            for (_,binding) in &bindings{if let ResolvedBinding::Namespace(target)=binding{needed.push(*target);}}
            ns_plans.push((id,bindings));
        }
        for (id,bindings) in ns_plans{
            let Value::Object(obj)=namespaces[&id] else{return Err("invalid namespace shell".into());};
            for (idx,(_,binding)) in bindings.into_iter().enumerate(){
                let record=match binding{
                    ResolvedBinding::Local{module,name}=>self.make_array_value(vec![self.module_envs.get(&module).cloned().ok_or("missing namespace environment")?,Value::String(name)]),
                    ResolvedBinding::Namespace(module)=>self.make_array_value(vec![namespaces.get(&module).cloned().ok_or("missing namespace")?,Value::Undefined]),
                };
                heap_get_mut(&mut self.heap,obj)?.fields[idx]=record;
            }
        }

        // Phase 2: wire imports to actual declaration slots, including
        // forward/back edges. All declaration environments are rooted.
        for (id,aliases) in &plans{
            let decl=self.module_envs.get(id).cloned().ok_or("missing module declaration environment")?;
            let env=self.vm_get_prop(decl,Value::String("«outer»".into()))?;
            if !matches!(env,Value::Object(_)){return Err("invalid module import environment".into());}
            for (local,binding) in aliases{
                let (value,alias)=match binding{
                    ResolvedBinding::Local{module,name}=>{
                        let target=self.module_envs.get(module).cloned().ok_or("missing target module environment")?;
                        (Value::Undefined,Some(self.make_array_value(vec![target,Value::String(name.clone())])))
                    },
                    ResolvedBinding::Namespace(module)=>(namespaces.get(module).cloned().ok_or("missing namespace import")?,None),
                };
                for (key,val) in [(local.clone(),value),(format!("«fnro»{local}"),Value::Bool(true))]{
                    if !self.vm_set_prop(env.clone(),Value::String(key),val)?{return Err("cannot initialize import binding".into());}
                }
                if let Some(alias)=alias{
                    if !self.vm_set_prop(env.clone(),Value::String(format!("«import»{local}")),alias)?{return Err("cannot initialize import alias".into());}
                }
            }
        }
        self.module_namespaces=namespaces;
        Ok(async_units)
    }

    /// Run one module frame or Promise reaction to its next suspension
    /// boundary. Async module completion itself is a Promise reaction,
    /// so parent bodies do not run one microtask too early.
    fn evaluate_async_module_graph(&mut self,registry:&mut crate::vm::modules::ModuleRegistry,root:crate::vm::modules::ModuleId,
        order:&[crate::vm::modules::ModuleId],async_units:&std::collections::BTreeSet<crate::vm::modules::ModuleId>)->Result<Value,String>{
        use crate::vm::modules::ModuleStatus;
        let mut deps=registry.async_dependencies(order)?;
        let mut order=order.to_vec();
        let mut async_units=async_units.clone();
        self.module_graph_stepping=true;
        let evaluated=(||->Result<Value,String>{
            let mut jobs=0usize;
            loop{
                for id in &order{
                    if let Some(reason)=self.module_failed.get(id).cloned(){
                        if *id==root{
                            self.uncaught=Some(reason.clone());
                            return Err(self.uncaught_err(&reason));
                        }
                        continue;
                    }
                    if self.module_fulfilled.contains(id){registry.set_status(*id,ModuleStatus::Evaluated)?;}
                    if registry.get(*id).ok_or("missing module record")?.status!=ModuleStatus::Linked{continue;}
                    if let Some(reason)=deps[id].iter().find_map(|d|self.module_failed.get(d).cloned()){
                        self.reject_module_group(*id,reason)?;
                        continue;
                    }
                    if !deps[id].iter().all(|d|self.module_fulfilled.contains(d)){continue;}
                    let frame=self.module_parked.remove(id).ok_or("missing instantiated module frame")?;
                    let arena=self.module.as_mut().ok_or("missing module arena")?;
                    std::rc::Rc::make_mut(arena).entry=frame.func;
                    registry.set_status(*id,ModuleStatus::Evaluating)?;
                    self.active_module_unit=Some(*id);
                    self.frames.push(frame);self.sync_pending();
                    match self.exec(){
                        Ok(result)=>self.finish_module_graph_step(root,&async_units,result)?,
                        Err(e)=>self.handle_module_graph_error(e)?,
                    }
                }
                if let Some(reason)=self.module_failed.get(&root).cloned(){
                    self.uncaught=Some(reason.clone());
                    return Err(self.uncaught_err(&reason));
                }
                if self.module_fulfilled.contains(&root)&&self.promise_jobs.is_empty(){
                    for id in &order{
                        if self.module_fulfilled.contains(id)||self.module_failed.contains_key(id){registry.set_status(*id,ModuleStatus::Evaluated)?;}
                    }
                    return Ok(self.module_graph_result.take().unwrap_or(Value::Undefined));
                }
                let job=self.promise_jobs.pop_front().ok_or("module graph remains pending with no runnable jobs")?;
                jobs+=1;if jobs>1_000_000{return Err("RangeError: module promise job limit exceeded".into());}
                if let Value::BuiltinMethod{method,receiver}=&job.fulfill{
                    if method=="ModuleInternal.load"{
                        let Value::String(path)=receiver.as_ref()else{return Err("invalid dynamic module path".into());};
                        let path=std::path::PathBuf::from(path);
                        self.module_loading_target=Some(job.target);
                        let loaded=self.load_dynamic_module(registry,&path,&mut order,&mut deps,&mut async_units);
                        let target=self.module_loading_target.take().ok_or("missing dynamic import target")?;
                        match loaded{
                            Ok(id)=>self.queue_module_import(id,target)?,
                            Err(e)=>match crate::vm::helpers::js_exception(&e){
                                Some((kind,msg))=>{let reason=self.vm_make_error(kind,msg)?;self.vm_reject_resolution(target,reason)?;},
                                None=>return Err(e),
                            },
                        }
                        continue;
                    }
                }
                let arena=self.module.clone().ok_or("missing module arena")?;
                match self.vm_run_promise_job(&arena,job).and_then(|_|self.exec()){
                    Ok(result)=>self.finish_module_graph_step(root,&async_units,result)?,
                    Err(e)=>self.handle_module_graph_error(e)?,
                }
            }
        })();
        self.module_graph_stepping=false;
        self.active_module_unit=None;
        let result=evaluated?;
        Ok(result)
    }

    fn load_dynamic_module(&mut self,registry:&mut crate::vm::modules::ModuleRegistry,path:&std::path::Path,
        order:&mut Vec<crate::vm::modules::ModuleId>,
        deps:&mut std::collections::BTreeMap<crate::vm::modules::ModuleId,std::collections::BTreeSet<crate::vm::modules::ModuleId>>,
        async_units:&mut std::collections::BTreeSet<crate::vm::modules::ModuleId>)->Result<crate::vm::modules::ModuleId,String>{
        let identity=path.canonicalize().map_err(|e|crate::vm::modules::GraphLoadError::HostResolution(format!("dynamic module resolution failed: {e}")).to_string())?;
        if let Some(id)=self.module_identity_paths.get(&identity){return Ok(*id);}
        let source=std::fs::read_to_string(path).map_err(|e|crate::vm::modules::GraphLoadError::HostResolution(format!("dynamic module read failed: {e}")).to_string())?;
        let program=crate::frontend::parse_module_program(&source).map_err(|e|format!("SyntaxError: {e}"))?;
        let root=crate::vm::modules::extend_source_graph(registry,path,&program).map_err(|e|e.to_string())?;
        let extra=registry.evaluation_order(root)?;
        let extra_deps=registry.async_dependencies(&extra)?;
        let added=self.instantiate_module_units(registry,&extra,true)?;
        async_units.extend(added);
        for id in extra{
            if !deps.contains_key(&id){
                deps.insert(id,extra_deps[&id].clone());
                order.push(id);
            }
        }
        Ok(root)
    }

    fn handle_module_graph_error(&mut self,error:String)->Result<(),String>{
        let Some(id)=self.active_module_unit.take()else{return Err(error);};
        if !self.frames.is_empty(){return Err(error);}
        if !self.module_cycle_group.contains_key(&id){return Err(error);}
        let Some(reason)=self.uncaught.take()else{return Err(error);};
        self.reject_module_group(id,reason)
    }

    fn reject_module_group(&mut self,id:crate::vm::modules::ModuleId,reason:Value)->Result<(),String>{
        if self.module_failed.contains_key(&id){return Ok(());}
        let group=self.module_cycle_group.get(&id).copied().ok_or("missing rejected module group")?;
        let units:Vec<_>=self.module_cycle_group.iter().filter_map(|(unit,g)|(*g==group).then_some(*unit)).collect();
        for unit in units{
            self.module_failed.insert(unit,reason.clone());
            self.module_parked.remove(&unit);
        }
        let promise=self.module_cycle_promises.get(&group).cloned().ok_or("missing rejected module capability")?;
        self.vm_settle_job_promise(promise,true,reason)
    }

    fn finish_module_graph_step(&mut self,root:crate::vm::modules::ModuleId,async_units:&std::collections::BTreeSet<crate::vm::modules::ModuleId>,result:Value)->Result<(),String>{
        let Some(id)=self.active_module_unit.take()else{return Ok(());};
        if self.module_awaiting.values().any(|waiting|*waiting==id){return Ok(());}
        if root==id{self.module_graph_result=Some(result);}
        if async_units.contains(&id){
            let source=self.make_promise(Value::Undefined)?;
            self.vm_queue_promise_job(PromiseJob{source,target:Value::Undefined,
                fulfill:Value::BuiltinMethod{method:"ModuleInternal.fulfilled".into(),receiver:Box::new(Value::Int(i32::try_from(id.0).map_err(|_|"module id exceeds job range")?))},
                reject:Value::Undefined,finally:false,adopt:false,thenable:false,restore:None,await_frame:None})
        }else{self.module_mark_fulfilled(id)}
    }

    fn module_mark_fulfilled(&mut self,id:crate::vm::modules::ModuleId)->Result<(),String>{
        if self.module_failed.contains_key(&id)||!self.module_fulfilled.insert(id){return Ok(());}
        if let Some(group)=self.module_cycle_group.get(&id).copied(){
            let left=self.module_cycle_remaining.get_mut(&group).ok_or("missing module completion counter")?;
            *left=left.checked_sub(1).ok_or("duplicate module completion")?;
            if *left==0{
                let promise=self.module_cycle_promises.get(&group).cloned().ok_or("missing module capability")?;
                self.vm_settle_job_promise(promise,false,Value::Undefined)?;
            }
        }
        Ok(())
    }

    /// Dynamic import uses a shared cached completion capability, or queues
    /// a graph-extension job. Module bodies are never executed reentrantly
    /// inside a guest call frame.
    pub(crate) fn module_cached_import(&mut self,owner:Value,args:Vec<Value>)->Result<Value,String>{
        let Value::Int(owner)=owner else{return Err("invalid import owner".into());};
        let owner=crate::vm::modules::ModuleId(if owner == -1{u32::MAX}else{u32::try_from(owner).map_err(|_|"invalid import owner id")?});
        // ImportCall creates a promise before primitive ToString or options
        // validation. A failure here rejects that promise, not the VM frame.
        // Object ToPrimitive and Proxy traps still need the guest-call ABI.
        let spec=match args.first().unwrap_or(&Value::Undefined){
            Value::String(s)=>s.clone(),
            Value::Utf16String(units)=>match String::from_utf16(units){
                Ok(s)=>s,
                Err(_)=>{
                    let reason=self.vm_make_error("TypeError","host cannot resolve ill-formed UTF-16 module specifier")?;
                    return self.make_rejected_promise(reason);
                }
            },
            Value::Symbol(_)=>{
                let reason=self.vm_make_error("TypeError","Cannot convert a Symbol value to a string")?;
                return self.make_rejected_promise(reason);
            },
            Value::Object(o)=>{
                if let Some(digits)=crate::vm::helpers::bigint_digits(&self.heap,&Value::Object(*o)){
                    digits.to_string()
                }else{
                    return Err("dynamic import specifier object requires resumable ToPrimitive guest call".into());
                }
            },
            Value::Closure{..}|Value::BuiltinMethod{..}=>{
                return Err("dynamic import specifier callable requires resumable ToPrimitive guest call".into());
            },
            Value::TdzSentinel=>return Err("uninitialized dynamic import specifier".into()),
            primitive=>crate::vm::helpers::render(primitive),
        };
        if let Some(options)=args.get(1){
            match options{
                Value::Undefined=>{},
                Value::Object(o)=>{
                    if crate::vm::helpers::shape_name_of(&self.heap,*o).as_deref()==Some("Proxy"){
                        return Err("dynamic import Proxy options require resumable guest-call dispatch".into());
                    }
                    let attrs=self.vm_get_prop(options.clone(),Value::String("with".into()))?;
                    match attrs{
                        Value::Undefined=>{},
                        Value::Object(a)=>{
                            if crate::vm::helpers::shape_name_of(&self.heap,a).as_deref()==Some("Proxy"){
                                return Err("dynamic import Proxy attributes require resumable ownKeys dispatch".into());
                            }
                            let keys=self.own_string_names(a,true)?;
                            for key in &keys{
                                let v=self.vm_get_prop(Value::Object(a),Value::String(key.clone()))?;
                                if !matches!(v,Value::String(_)|Value::Utf16String(_)){
                                    let reason=self.vm_make_error("TypeError","import attribute values must be strings")?;
                                    return self.make_rejected_promise(reason);
                                }
                            }
                            if !keys.is_empty(){
                                let reason=self.vm_make_error("TypeError","unsupported local import attribute key")?;
                                return self.make_rejected_promise(reason);
                            }
                        },
                        _=>{
                            let reason=self.vm_make_error("TypeError","import options.with must be an object")?;
                            return self.make_rejected_promise(reason);
                        }
                    }
                },
                _=>{
                    let reason=self.vm_make_error("TypeError","dynamic import options must be an object")?;
                    return self.make_rejected_promise(reason);
                }
            }
        }
        let path=self.module_source_paths.get(&owner).ok_or("missing lexical import owner path")?;
        let target=if spec.starts_with("./")||spec.starts_with("../"){
            path.parent().unwrap_or(std::path::Path::new(".")).join(spec)
        }else if std::path::Path::new(spec).is_absolute(){std::path::PathBuf::from(spec)}
        else{
            // The local-file host does not resolve bare package specifiers.
            // Host resolution failure rejects the import capability rather
            // than abruptly terminating guest execution.
            let reason=self.vm_make_error("TypeError","unsupported local module specifier")?;
            return self.make_rejected_promise(reason);
        };
        let identity=match target.canonicalize(){
            Ok(path)=>path,
            Err(e) if e.kind()==std::io::ErrorKind::NotFound=>{
                let reason=self.vm_make_error("TypeError","module file not found")?;
                return self.make_rejected_promise(reason);
            },
            Err(e)=>{
                let reason=self.vm_make_error("TypeError",&format!("dynamic import host resolution failed: {e}"))?;
                return self.make_rejected_promise(reason);
            },
        };
        let promise=self.vm_pending_promise()?;
        if let Some(id)=self.module_identity_paths.get(&identity).copied(){
            self.queue_module_import(id,promise.clone())?;
        }else{
            if !self.module_graph_stepping{return Err("dynamic graph loading outside module scheduler".into());}
            let path=target.to_str().ok_or("unsupported non-UTF8 dynamic import path")?;
            let source=self.make_promise(Value::Undefined)?;
            self.vm_queue_promise_job(PromiseJob{source,target:promise.clone(),
                fulfill:Value::BuiltinMethod{method:"ModuleInternal.load".into(),receiver:Box::new(Value::String(path.into()))},
                reject:Value::Undefined,finally:false,adopt:false,thenable:false,restore:None,await_frame:None})?;
        }
        Ok(promise)
    }

    fn queue_module_import(&mut self,id:crate::vm::modules::ModuleId,target:Value)->Result<(),String>{
        let group=*self.module_cycle_group.get(&id).ok_or("missing import completion group")?;
        let source=self.module_cycle_promises.get(&group).cloned().ok_or("missing import completion promise")?;
        let ns=self.module_namespaces.get(&id).cloned().ok_or("missing cached namespace")?;
        self.vm_queue_promise_job(PromiseJob{source,target,
            fulfill:Value::BuiltinMethod{method:"ModuleInternal.importReady".into(),receiver:Box::new(ns)},
            reject:Value::Undefined,finally:false,adopt:false,thenable:false,restore:None,await_frame:None})
    }

    pub(crate) fn module_graph_fulfilled(&mut self,id:&Value)->Result<(),String>{
        if !self.module_graph_stepping{return Err("module completion outside graph evaluation".into());}
        let Value::Int(id)=id else{return Err("invalid module completion identity".into());};
        let id=crate::vm::modules::ModuleId(u32::try_from(*id).map_err(|_|"invalid module id")?);
        self.module_mark_fulfilled(id)
    }

    /// Is the code currently running strict? (ES §11: a write to a
    /// non-writable own property is a TypeError in strict code and a silent
    /// no-op in sloppy code.) The lowerer stamps strictness into every
    /// function's `«meta:…;»` name marker; a frame whose function carries no
    /// marker (host/builtin frames) is sloppy.
    pub(crate) fn cur_strict(&self) -> bool {
        let frame = match self.frames.last() {
            Some(f) => f,
            None => return false,
        };
        let module = match self.module.as_ref() {
            Some(m) => m,
            None => return false,
        };
        let bf = match module.functions.get(frame.func as usize) {
            Some(f) => f,
            None => return false,
        };
        crate::vm::helpers::decode_fn_meta(&bf.name)
            .map(|(_, _, strict, _)| strict)
            .unwrap_or(false)
    }

    /// Heap objects reachable from interpreter state the VM collector cannot
    /// see (it walks frames, registers and the module arena only). Anything
    /// parked outside those roots — the completed value, an in-flight
    /// unwind's completion value, a generator's escaped object — must be
    /// handed to the collector explicitly or a moving collection would
    /// leave a dangling `ObjectRef` behind.
    fn gc_hidden_roots(&self) -> Vec<Value> {
        let mut hidden = Vec::new();
        if let Some(v) = &self.done {
            hidden.push(v.clone());
        }
        for p in self.pending_stack.iter().flatten() {
            if let Some(v) = &p.value {
                hidden.push(v.clone());
            }
        }
        if let Some(v) = &self.gen_escape {
            hidden.push(v.clone());
        }
        hidden
    }

    /// Enable before executing any guest code. Disabled by default so
    /// ordinary production Promise operations do not allocate audit records.
    pub fn enable_rejection_audit(&mut self) -> Result<(),String> {
        if self.module.is_some() || !self.frames.is_empty() || self.rejection_audit.is_some() {
            return Err("rejection audit must be enabled before guest execution".into());
        }
        self.rejection_audit=Some(RejectionAudit::default());
        Ok(())
    }

    pub fn async_audit_snapshot(&self)->Option<AsyncAuditSnapshot>{
        let a=self.rejection_audit.as_ref()?;
        Some(AsyncAuditSnapshot{
            unhandled_rejections:a.unhandled.len(),runnable_jobs:self.promise_jobs.len(),
            pending_reactions:self.promise_waiters.len(),active_job:self.active_promise_job.is_some(),
            active_frames:self.frames.len(),root_awaiting:self.root_awaiting,
        })
    }

    pub(crate) fn audit_promise_handled(&mut self,value:&Value){
        if let (Some(a),Value::Object(o))=(&mut self.rejection_audit,value){
            a.handled.insert(o.0);
            a.unhandled.remove(&o.0);
        }
    }

    pub(crate) fn audit_promise_rejected(&mut self,value:&Value){
        if let (Some(a),Value::Object(o))=(&mut self.rejection_audit,value){
            if !a.handled.contains(&o.0){a.unhandled.insert(o.0);}
        }
    }

    /// Queue state participates in both GC marking and compaction.
    pub(crate) fn promise_job_roots(&self, roots: &mut Vec<ObjectRef>) {
        for j in self.promise_jobs.iter().chain(self.promise_waiters.iter()).chain(self.active_promise_job.iter()) {
            j.roots(roots);
        }
        crate::vm::helpers::push_opt_value_roots(self.done.as_ref(), roots);
        crate::vm::helpers::push_opt_value_roots(self.module_graph_result.as_ref(),roots);
        for env in self.module_envs.values(){crate::vm::helpers::push_opt_value_roots(Some(env),roots);}
        for value in self.module_namespaces.values().chain(self.module_cycle_promises.values()){crate::vm::helpers::push_opt_value_roots(Some(value),roots);}
        for value in self.module_failed.values(){crate::vm::helpers::push_opt_value_roots(Some(value),roots);}
        crate::vm::helpers::push_opt_value_roots(self.module_loading_target.as_ref(),roots);
        for frame in self.module_parked.values(){roots.extend(frame.gc_roots());}
        if let Some(a)=&self.rejection_audit {
            roots.extend(a.unhandled.iter().copied().map(ObjectRef));
        }
    }
    pub(crate) fn remap_promise_jobs(&mut self, remap: &[usize]) {
        for j in self.promise_jobs.iter_mut().chain(self.promise_waiters.iter_mut()).chain(self.active_promise_job.iter_mut()) {
            j.remap(remap);
        }
        crate::vm::helpers::remap_opt_value_mut(self.done.as_mut(), remap);
        crate::vm::helpers::remap_opt_value_mut(self.module_graph_result.as_mut(),remap);
        for env in self.module_envs.values_mut(){crate::vm::helpers::remap_opt_value_mut(Some(env),remap);}
        for value in self.module_namespaces.values_mut().chain(self.module_cycle_promises.values_mut()){crate::vm::helpers::remap_opt_value_mut(Some(value),remap);}
        for value in self.module_failed.values_mut(){crate::vm::helpers::remap_opt_value_mut(Some(value),remap);}
        crate::vm::helpers::remap_opt_value_mut(self.module_loading_target.as_mut(),remap);
        for frame in self.module_parked.values_mut(){let _=frame.remap_refs(remap);}
        for p in self.pending_stack.iter_mut().flatten() {
            crate::vm::helpers::remap_opt_value_mut(p.value.as_mut(), remap);
        }
        crate::vm::helpers::remap_opt_value_mut(self.gen_escape.as_mut(), remap);
        if let Some(a)=&mut self.rejection_audit {
            for set in [&mut a.handled,&mut a.unhandled]{
                *set=std::mem::take(set).into_iter().filter_map(|i|remap.get(i).copied().filter(|n|*n!=usize::MAX)).collect();
            }
        }
    }

    fn exec(&mut self) -> Result<Value, String> {
        let mut jobs_run = 0usize;
        loop {
            if self.module_boundary_reached {
                self.module_boundary_reached=false;
                let id=self.active_module_unit.ok_or("missing instantiating module id")?;
                if self.frames.len()!=1||!self.module_instantiating{return Err("invalid parked module frame".into());}
                self.sync_pending();
                if self.pending_stack.pop().flatten().is_some(){return Err("abrupt completion during module instantiation".into());}
                let frame=self.frames.pop().ok_or("missing module frame")?;
                self.module_parked.insert(id,frame);
                return Ok(Value::Undefined);
            }
            // Budget-gated VM GC. The roots the collector derives on its own
            // (frames, registers, module arena) are scanned inside
            // `gc_maybe_collect`; the interpreter-private roots listed by
            // `gc_hidden_roots` are passed in so nothing parked outside a
            // frame is missed. A no-op until the allocation budget is spent.
            let hidden = self.gc_hidden_roots();
            crate::vm::helpers::gc_maybe_collect(self, &hidden);
            if self.module_graph_stepping && self.frames.is_empty(){
                return Ok(self.done.take().unwrap_or(Value::Undefined));
            }
            // A job checkpoint runs only after the current script/job's
            // frame stack has unwound, never during a nested guest call.
            if self.frames.is_empty() && (self.done.is_some() || self.root_awaiting) {
                if self.active_module_unit.is_some() && !self.root_awaiting {
                    return self.done.take().ok_or("missing module completion".into());
                }
                if let Some(job) = self.promise_jobs.pop_front() {
                    jobs_run += 1;
                    if jobs_run > 1_000_000 {
                        return Err("RangeError: promise job limit exceeded".into());
                    }
                    let module = self.module.clone().ok_or("promise job without module")?;
                    self.vm_run_promise_job(&module, job)?;
                    continue;
                }
                if self.root_awaiting {
                    return Err("entry await remains pending with no runnable jobs".into());
                }
                return self.done.take().ok_or("missing script completion".into());
            }
            // A plain sync-generator call parks before running any body code
            // (spec §25.2): the Generator object goes back to the call site
            // and the body waits for the first `next()`.
            if self.park_gen_start_if_needed()? {
                continue;
            }
            // Execute one instruction. An `Err` that is a JS abrupt completion
            // (`"TypeError: …"` / `"ReferenceError: …"` / …) is materialised as
            // a real error object and raised through the handler table, so
            // `try`/`catch` sees it exactly like a `throw` (spec: abrupt
            // completions are catchable). Internal errors (no error-kind
            // prefix) stay hard `Err`s — a clean refusal, never a wrong answer.
            match self.step_instr() {
                Ok(()) => {}
                Err(e) => {
                    if std::env::var_os("JX_VM_TRACE_ERRORS").is_some(){
                        if let (Some(frame),Some(module))=(self.frames.last(),self.module.as_ref()){
                            if let Some(f)=module.functions.get(frame.func as usize){
                                eprintln!("JX-VM-ERROR: function={} pc={:?} instruction={:?} error={}",f.name,frame.pc,f.instr_at(frame.pc),e);
                            }
                        }
                    }
                    if e == "«gen-escape»" {
                        // An exception escaped a generator body that a
                        // `next()`/`throw()` had resumed: raise the ORIGINAL
                        // value here, at the resume call site, so the
                        // caller's own handlers (and the value's identity)
                        // survive.
                        let v = self
                            .gen_escape
                            .take()
                            .ok_or("interpreter: gen-escape without a value")?;
                        let module = self
                            .module
                            .clone()
                            .ok_or_else(|| "interpreter: no module installed".to_string())?;
                        self.unwind(&module, v)?;
                    } else if let Some((kind, msg)) = crate::vm::helpers::js_exception(&e) {
                        let module = self
                            .module
                            .clone()
                            .ok_or_else(|| "interpreter: no module installed".to_string())?;
                        let v = match self.vm_make_error(kind, msg) {
                            Ok(v) => v,
                            Err(_) => return Err(e),
                        };
                        self.unwind(&module, v)?;
                    } else {
                        return Err(e);
                    }
                }
            }
        }
    }

    fn step_instr(&mut self) -> Result<(), String> {
        {
            // Re-read the module every iteration: `eval` may have merged new
            // functions into it (Rc clone is cheap; existing func indices
            // stay valid because merges only append).
            let module = self
                .module
                .clone()
                .ok_or_else(|| "interpreter: no module installed".to_string())?;
            let (func_idx, pc) = {
                let f = self.frames.last().ok_or("interpreter: empty frame stack")?;
                (f.func, f.pc)
            };
            let func = module
                .functions
                .get(func_idx as usize)
                .ok_or_else(|| format!("function index {func_idx} out of range"))?;
            let instr = func
                .instr_at(pc)
                .ok_or_else(|| format!("pc {pc:?} out of range in {}", func.name))?;
            match instr {
                Instr::Const { dst, k } => {
                    let (dst, k) = (*dst, *k);
                    let c = func.constants.get(k as usize).ok_or("const index out of range")?;
                    self.set_reg(dst, c.to_value())?;
                    self.step(pc);
                }
                Instr::Mov { dst, src } => {
                    let (dst, src) = (*dst, *src);
                    let v = self.get_reg(src)?;
                    self.set_reg(dst, v)?;
                    self.step(pc);
                }
                Instr::Undef { dst } => {
                    let dst = *dst;
                    { self.set_reg(dst, Value::Undefined)?; self.step(pc); }
                }
                Instr::Null { dst } => {
                    let dst = *dst;
                    { self.set_reg(dst, Value::Null)?; self.step(pc); }
                }
                Instr::Bool { dst, val } => {
                    let (dst, val) = (*dst, *val);
                    { self.set_reg(dst, Value::Bool(val))?; self.step(pc); }
                }
                Instr::Tdz { dst } => {
                    let dst = *dst;
                    { self.set_reg(dst, Value::TdzSentinel)?; self.step(pc); }
                }
                Instr::CheckTDZ { dst, src } => {
                    let (dst, src) = (*dst, *src);
                    let v = self.get_reg(src)?;
                    if matches!(v, Value::TdzSentinel) {
                        // pc_ssa.md §5.3 erratum E, exceptional continuation:
                        // a read of an uninitialized let/const binding is a
                        // ReferenceError abrupt completion, raised through the
                        // same handler mechanism as `Throw` (never a panic).
                        // Returned as an Err string; the exec loop materialises
                        // it as a real ReferenceError object and unwinds.
                        return Err(
                            "ReferenceError: Cannot access variable before initialization".into(),
                        );
                    } else {
                        self.set_reg(dst, v)?;
                        self.step(pc);
                    }
                }
                Instr::Str { dst, k } => {
                    let (dst, k) = (*dst, *k);
                    let c = func.constants.get(k as usize).ok_or("const index out of range")?;
                    match c {
                        crate::vm::bytecode::Constant::Str(_) | crate::vm::bytecode::Constant::Utf16(_) => {
                            self.set_reg(dst, c.to_value())?
                        }
                        _ => return Err("Str operand must be a string constant".into()),
                    }
                    self.step(pc);
                }
                Instr::ToBoolean { dst, src } => {
                    let (dst, src) = (*dst, *src);
                    let b = crate::vm::helpers::to_boolean_heap(&self.heap,&self.get_reg(src)?);
                    self.set_reg(dst, Value::Bool(b))?;
                    self.step(pc);
                }
                Instr::TypeOf { dst, src } => {
                    let (dst, src) = (*dst, *src);
                    let v = self.get_reg(src)?;
                    if matches!(v, Value::TdzSentinel) {
                        // `typeof` of an uninitialized let/const binding
                        // throws ReferenceError (spec), same as a read.
                        return Err(
                            "ReferenceError: Cannot access variable before initialization".into(),
                        );
                    } else {
                        let s = crate::vm::helpers::type_of(&v, &self.heap);
                        self.set_reg(dst, Value::String(s))?;
                        self.step(pc);
                    }
                }
                Instr::RefError { name, .. } => {
                    let name = *name;
                    // Reading an undeclared variable: ReferenceError abrupt
                    // completion through the handler table (never a panic).
                    let n = self.get_reg(name)?;
                    let label = match &n {
                        Value::String(s) => s.clone(),
                        other => render(other.clone()),
                    };
                    return Err(format!("ReferenceError: {label} is not defined"));
                }
                _ => self.exec_rest(&module, instr)?,
            }
            Ok(())
        }
    }

    fn exec_rest(&mut self, module: &BytecodeModule, instr: &Instr) -> Result<(), String> {
        let pc = self.frames.last().ok_or("empty frame stack")?.pc;
        match instr {
            Instr::Add { dst, a, b } => {
                let (dst, a, b) = (*dst, *a, *b);
                let (x, y) = (self.get_reg(a)?, self.get_reg(b)?);
                // ES `+` runs ToPrimitive(hint "default") on BOTH operands
                // before deciding string-concat vs numeric addition. A
                // primitive-wrapper object (`new String("a")`) carries no
                // user-installable valueOf/toString/@@toPrimitive the VM can
                // observe (writes to non-`Object` receivers are ignored and
                // only call/apply/bind are fabricated on closures), so
                // unwrapping its [[PrimitiveValue]] IS its ToPrimitive
                // result — exact, not a guess. Without this,
                // `new String("a") + 1` fell through to numeric addition
                // and answered NaN instead of "a1" (node: "a1").
                let x = self.to_prim_wrapper(x);
                let y = self.to_prim_wrapper(y);
                // String concat renders error objects as "Name: message"
                // (their toString), matching node.
                let v = if matches!(x, Value::String(_)) || matches!(y, Value::String(_)) {
                    let sx = self.render_val(&x);
                    let sy = self.render_val(&y);
                    Value::String(format!("{sx}{sy}"))
                } else if let Some(v)=self.vm_bigint_bin(crate::runtime::bigint::Binary::Add,&x,&y)?{
                    v
                } else {
                    add(x, y)?
                };
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::Sub { dst, a, b } | Instr::Mul { dst, a, b } | Instr::Div { dst, a, b }
            | Instr::Mod { dst, a, b } => {
                let (dst, a, b) = (*dst, *a, *b);
                let (x, y) = (self.get_reg(a)?, self.get_reg(b)?);
                let op = match instr {
                    Instr::Sub { .. } => NumOp::Sub,
                    Instr::Mul { .. } => NumOp::Mul,
                    Instr::Div { .. } => NumOp::Div,
                    _ => NumOp::Mod,
                };
                let exact=match op{
                    NumOp::Add=>crate::runtime::bigint::Binary::Add,
                    NumOp::Sub=>crate::runtime::bigint::Binary::Sub,
                    NumOp::Mul=>crate::runtime::bigint::Binary::Mul,
                    NumOp::Div=>crate::runtime::bigint::Binary::Div,
                    NumOp::Mod=>crate::runtime::bigint::Binary::Rem,
                };
                let v=if let Some(v)=self.vm_bigint_bin(exact,&x,&y)?{v}else{num_binop(op,x,y)?};
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::Neg { dst, a } => {
                let (dst, a) = (*dst, *a);
                let x=self.get_reg(a)?;
                let v=if let Some(n)=crate::vm::helpers::bigint_value(&self.heap,&x){
                    self.vm_make_bigint((-n).to_string())
                }else{neg(x)?};
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::Not { dst, a } => {
                let (dst, a) = (*dst, *a);
                let b = !crate::vm::helpers::to_boolean_heap(&self.heap,&self.get_reg(a)?);
                self.set_reg(dst, Value::Bool(b))?;
                self.step(pc);
            }
            Instr::BitNot { dst, a } => {
                let (dst, a) = (*dst, *a);
                let v = self.get_reg(a)?;
                let r=if let Some(n)=crate::vm::helpers::bigint_value(&self.heap,&v){
                    self.vm_make_bigint((!n).to_string())
                }else{Value::Int(!crate::vm::helpers::to_int32(&v)?)};
                self.set_reg(dst,r)?;
                self.step(pc);
            }
            Instr::ToNumeric { dst, src } => {
                let (dst,src)=(*dst,*src);
                let v=self.to_prim_wrapper(self.get_reg(src)?);
                let v=if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){
                    v
                }else{match v{
                    Value::Int(_)|Value::Float(_)|Value::Number(_)=>v,
                    _=>Value::Float(as_f64(&v)?),
                }};
                self.set_reg(dst,v)?;
                self.step(pc);
            }
            Instr::NumericStep { dst, src, inc } => {
                let (dst,src,inc)=(*dst,*src,*inc);
                let v=self.get_reg(src)?;
                let r=match v{
                    Value::Int(n)=>int_or_float(n as i64+if inc{1}else{-1}),
                    Value::Float(n)|Value::Number(n)=>Value::Float(n+if inc{1.0}else{-1.0}),
                    _=>{
                        let n=crate::vm::helpers::bigint_value(&self.heap,&v)
                            .ok_or("TypeError: numeric step requires numeric value")?;
                        self.vm_make_bigint((n+if inc{1i32}else{-1i32}).to_string())
                    }
                };
                self.set_reg(dst,r)?;
                self.step(pc);
            }
            Instr::ToNumber { dst, src } => {
                let (dst, src) = (*dst, *src);
                let v = self.get_reg(src)?;
                let n = match v {
                    Value::Int(i) => Value::Int(i),
                    other => Value::Float(as_f64(&other)?),
                };
                self.set_reg(dst, n)?;
                self.step(pc);
            }
            Instr::BitAnd { dst, a, b } | Instr::BitOr { dst, a, b } | Instr::BitXor { dst, a, b }
            | Instr::Shl { dst, a, b } | Instr::Shr { dst, a, b } | Instr::UShr { dst, a, b } => {
                let (dst, a, b) = (*dst, *a, *b);
                let (x, y) = (self.get_reg(a)?, self.get_reg(b)?);
                let op = match instr {
                    Instr::BitAnd { .. } => BitOp::And,
                    Instr::BitOr { .. } => BitOp::Or,
                    Instr::BitXor { .. } => BitOp::Xor,
                    Instr::Shl { .. } => BitOp::Shl,
                    Instr::Shr { .. } => BitOp::Shr,
                    _ => BitOp::UShr,
                };
                let exact=match op{
                    BitOp::And=>crate::runtime::bigint::Binary::And,
                    BitOp::Or=>crate::runtime::bigint::Binary::Or,
                    BitOp::Xor=>crate::runtime::bigint::Binary::Xor,
                    BitOp::Shl=>crate::runtime::bigint::Binary::Shl,
                    BitOp::Shr=>crate::runtime::bigint::Binary::Shr,
                    BitOp::UShr=>crate::runtime::bigint::Binary::UShr,
                };
                let v=if let Some(v)=self.vm_bigint_bin(exact,&x,&y)?{v}else{bit_binop(op,x,y)?};
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::Pow { dst, a, b } => {
                let (dst, a, b) = (*dst, *a, *b);
                let (x, y) = (self.get_reg(a)?, self.get_reg(b)?);
                let v=if let Some(v)=self.vm_bigint_bin(crate::runtime::bigint::Binary::Pow,&x,&y)?{v}else{pow(x,y)?};
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::Eq { dst, a, b } => {
                let (dst, a, b) = (*dst, *a, *b);
                { self.cmp(instr_op(&instr), dst, a, b)?; }
            }
            Instr::Ne { dst, a, b } => {
                let (dst, a, b) = (*dst, *a, *b);
                { self.cmp(instr_op(&instr), dst, a, b)?; }
            }
            Instr::StrictEq { dst, a, b } => {
                let (dst, a, b) = (*dst, *a, *b);
                { self.cmp(instr_op(&instr), dst, a, b)?; }
            }
            Instr::StrictNe { dst, a, b } => {
                let (dst, a, b) = (*dst, *a, *b);
                { self.cmp(instr_op(&instr), dst, a, b)?; }
            }
            Instr::Lt { dst, a, b } => {
                let (dst, a, b) = (*dst, *a, *b);
                { self.cmp(instr_op(&instr), dst, a, b)?; }
            }
            Instr::Le { dst, a, b } => {
                let (dst, a, b) = (*dst, *a, *b);
                { self.cmp(instr_op(&instr), dst, a, b)?; }
            }
            Instr::Gt { dst, a, b } => {
                let (dst, a, b) = (*dst, *a, *b);
                { self.cmp(instr_op(&instr), dst, a, b)?; }
            }
            Instr::Ge { dst, a, b } => {
                let (dst, a, b) = (*dst, *a, *b);
                { self.cmp(instr_op(&instr), dst, a, b)?; }
            }
            Instr::Jmp { target } => {
                let target = *target;
                self.jump(target)
            }
            Instr::LoopPoll { target } => {
                let target = *target;
                self.jump(target)
            }
            Instr::Jcc { cond, target } => {
                let (cond, target) = (*cond, *target);
                if crate::vm::helpers::to_boolean_heap(&self.heap,&self.get_reg(cond)?) {
                    self.jump(target);
                } else {
                    // Jcc is a block terminator: fall through to the next block.
                    self.jump(pc.block + 1);
                }
            }
            Instr::Ret { val } => {
                let val = *val;
                let v = self.get_reg(val)?;
                // Abrupt return completion: run any covering finally blocks
                // first (spec §1.8), then pop — see `return_completion`.
                self.return_completion(module, v)?;
            }
            _ => self.exec_tail(module, instr)?,
        }
        Ok(())
    }

    /// Unwrap `BoundFunction` objects (materialised by `Function.prototype.bind`):
    /// returns (target, bound this, bound args ++ call args). Chained binds
    /// unwrap iteratively (bounded).
    fn unwrap_bound(
        &mut self,
        f: Value,
        this_val: Value,
        argv: Vec<Value>,
    ) -> Result<(Value, Value, Vec<Value>), String> {
        let (mut f, mut this_val, mut argv) = (f, this_val, argv);
        for _ in 0..16 {
            let is_bound = match &f {
                Value::Object(o) => {
                    let shape_name = crate::vm::helpers::shape_name_of(&self.heap, *o);
                    // Check for "BoundFunction" shape or shape that has the bound function fields
                    shape_name.as_deref() == Some("BoundFunction") ||
                    // Also check for shapes that have the bound function fields
                    crate::vm::helpers::has_bound_function_fields(&self.heap, *o)
                }
                _ => false,
            };
            if !is_bound {
                break;
            }
            let Value::Object(o) = &f else { break };
            let fields = crate::vm::helpers::heap_get(&self.heap, *o)?.fields.clone();
            let target = fields[0].clone();
            let bthis = fields[1].clone();
            let bargs = match &fields[2] {
                Value::Object(a) => crate::vm::helpers::heap_get(&self.heap, *a)?
                    .fields
                    .clone(),
                _ => Vec::new(),
            };
            let mut combined = bargs;
            combined.extend(argv);
            f = target;
            this_val = bthis;
            argv = combined;
        }
        Ok((f, this_val, argv))
    }

    /// Shared guest-call dispatch used by bytecode calls and built-ins.
    /// The module must be the verified, currently installed module.
    /// Direct results and guest throws preserve their original Value;
    /// Pushed means a bytecode callee frame is installed and the caller
    /// must remain at its current continuation until finish_call. This
    /// interface does not advance the caller PC or replay guest effects.
    /// Native callback state still needs separate verified reconciliation.
    pub(crate) fn call_function_value(
        &mut self,
        module: &BytecodeModule,
        function: Value,
        this_arg: Value,
        args: Vec<Value>,
    ) -> Result<crate::vm::ops_async::BuiltinOutcome, String> {
        use crate::vm::ops_async::BuiltinOutcome;
        let (f, this_arg, args) = self.unwrap_bound(function, this_arg, args)?;
        match f {
            Value::Object(o) if crate::vm::helpers::is_proxy_revoker(&self.heap,o)=>{
                Ok(BuiltinOutcome::Direct(self.vm_call_revoker(o)?))
            }
            Value::Object(o) if self.vm_is_proxy(&Value::Object(o))=>{
                self.vm_call_proxy(module,o,this_arg,args)
            }
            Value::BuiltinMethod { receiver, method } => {
                // For prototype methods (ObjectProto.*, Array.*, etc.), the receiver
                // should be the `this_arg` (the object on which the method is called),
                // not the prototype object where the method was found.
                // FunctionProto.call/apply/bind use the BuiltinMethod's receiver (the function).
                let use_this_arg = matches!(
                    method.as_str(),
                    "ObjectProto.hasOwnProperty"
                        | "ObjectProto.propertyIsEnumerable"
                        | "ObjectProto.isPrototypeOf"
                        | "ObjectProto.toString"
                        | "ObjectProto.valueOf"
                        | "Array.forEach" | "Array.some" | "Array.every" | "Array.find" | "Array.findIndex" | "Array.findLast" | "Array.findLastIndex" | "Array.reduce" | "Array.reduceRight" | "Array.map" | "Array.filter" | "Array.flatMap" | "Array.concat" | "Array.splice" | "Array.from"
                        | "Array.push"
                        | "Array.pop"
                        | "Array.shift"
                        | "Array.unshift"
                        | "Array.slice"
                        | "Array.join"
                        | "Array.toString"
                        | "Array.sort"
                        | "Array.indexOf" | "Array.lastIndexOf" | "Array.includes" | "Array.at"
                        | "String.charAt"
                        | "String.charCodeAt"
                        | "String.codePointAt"
                        | "String.at"
                        | "String.lastIndexOf"
                        | "String.isWellFormed"
                        | "String.toWellFormed"
                        | "String.valueOf" | "Number.valueOf" | "Boolean.valueOf" | "Symbol.valueOf" | "Symbol.toPrimitive" | "Symbol.toString"
                        | "String.indexOf"
                        | "String.slice"
                        | "String.substring"
                        | "String.toString" | "Number.toString" | "Boolean.toString"
                        | "FunctionProto.bind"
                        | "FunctionProto.call"
                        | "FunctionProto.apply"
                        | "Generator.next"
                        | "Generator.throw"
                        | "Generator.return"
                        | "Promise.withResolvers"
                        | "Promise.then"
                        | "Promise.catch"
                        | "Promise.finally"
                        | "TAIterator.next"
                        | "TA.values"
                        | "TA.keys"
                        | "TA.entries"
                        | "StringIterator.next"
                        | "ArrayIterator.next"
                        | "ArrayProto.values" | "ArrayProto.keys" | "ArrayProto.entries"
                        | "StringProto.values"
                        | "Error.toString"
                );
                let use_this_arg=use_this_arg || method.starts_with("AsyncGenerator.") || method.starts_with("DataView.") || method.starts_with("TA.") || method.starts_with("Uint8Proto.") || method.starts_with("DateProto.") || method.starts_with("StringHTML.") || method.starts_with("RE.get ") || matches!(method.as_str(),"RegExp.test"|"RegExp.exec"|"RegExp.toString"|"RegExp.compile") || matches!(method.as_str(),"ArrayBuffer.resize"|"SharedArrayBuffer.grow"|"ArrayBuffer.transfer"|"ArrayBuffer.transferToFixedLength"|"ArrayBuffer.transferToImmutable") || matches!(method.as_str(),"MapIterator.next"|"SetIterator.next"|"IteratorSelf") || ["MapProto.","SetProto.","WeakMapProto.","WeakSetProto."].iter().any(|p|method.starts_with(p));
                let recv = if use_this_arg { this_arg.clone() } else { *receiver };
                self.call_builtin(module, &method, recv, args)
            }
            other => {
                self.prepare_call(module, other, this_arg, None, args)?;
                Ok(BuiltinOutcome::Pushed)
            }
        }
    }

    /// A ToPrimitive call inside `Instr::ToPropKey` returned. A primitive is
    /// canonicalized into `dst`; an object result continues the chain (stage
    /// 0 → valueOf) or is a TypeError once both stages are exhausted
    /// (OrdinaryToPrimitive). Returns `true` when a callee frame was pushed.
    pub(crate) fn finish_to_prop_key(
        &mut self,
        module: &BytecodeModule,
        dst: Reg,
        v: Value,
    ) -> Result<bool, String> {
        if !matches!(v, Value::Object(_)) {
            let key = crate::vm::helpers::to_prop_key(v)?;
            self.set_reg(dst, key)?;
            return Ok(false);
        }
        let next = {
            let c = self.frames.last_mut().ok_or("empty frame stack")?;
            match c.tpk_stage {
                Some(0) => {
                    c.tpk_stage = Some(1);
                    true
                }
                _ => false,
            }
        };
        if !next {
            return Err("TypeError: Cannot convert object to primitive value".into());
        }
        let obj = self
            .frames
            .last()
            .and_then(|c| c.tpk_obj.clone())
            .ok_or("to_prop_key: missing chain object")?;
        self.vm_to_prop_key(module, dst, obj)
    }

    fn exec_call(
        &mut self,
        module: &BytecodeModule,
        pc: Pc,
        dst: Reg,
        f: Value,
        this_val: Value,
        argv: Vec<Value>,
    ) -> Result<(), String> {
        use crate::vm::ops_async::BuiltinOutcome;
        match self.call_function_value(module, f, this_val, argv)? {
            BuiltinOutcome::Direct(value) => {
                self.set_reg(dst, value)?;
                self.step(pc);
            }
            BuiltinOutcome::Pushed => {
                // The caller is parked at this instruction. finish_call
                // delivers the result once, through the existing continuation.
            }
            BuiltinOutcome::Raise(reason) => self.unwind(module, reason)?,
        }
        Ok(())
    }

    /// Calls, closures, throw/catch — the remaining core families.
    fn exec_tail(&mut self, module: &BytecodeModule, instr: &Instr) -> Result<(), String> {
        let pc = self.frames.last().ok_or("empty frame stack")?.pc;
        match instr {
            Instr::Closure { dst, fid } => {
                let (dst, fid) = (*dst, *fid);
                self.set_reg(dst, Value::Closure { func: fid as usize, env: 0 })?;
                self.step(pc);
            }
            Instr::Call { dst, callee, args } => {
                let (dst, callee) = (*dst, *callee);
                let f = self.get_reg(callee)?;
                let argv = self.collect_args(&args)?;
                self.exec_call(module, pc, dst, f, Value::Undefined, argv)?;
            }
            // `call_this` — the callee was already fetched (the for-of head
            // fetches `next` once at GetIterator time, per spec
            // IteratorRecord), so no [[Get]] happens here.
            Instr::CallThis { dst, callee, this, args } => {
                let (dst, callee, this) = (*dst, *callee, *this);
                let f = self.get_reg(callee)?;
                let t = self.get_reg(this)?;
                let argv = self.collect_args(&args)?;
                self.exec_call(module, pc, dst, f, t, argv)?;
            }
            Instr::CallMethod { dst, obj, key, args } => {
                let (dst, obj, key) = (*dst, *obj, *key);
                let o = self.get_reg(obj)?;
                let k = self.get_reg(key)?;
                let argv = self.collect_args(&args)?;
                // [[Get]] fires accessors: a getter's return value is the
                // callee, chained through `pending_mcall` when it returns.
                if self.vm_is_proxy(&o){
                    let caller=self.frames.len().checked_sub(1).ok_or("missing proxy method caller")?;
                    match self.vm_proxy_opcode(module,"Reflect.get",vec![o.clone(),k],false)?{
                        crate::vm::ops_async::BuiltinOutcome::Direct(f)=>self.exec_call(module,pc,dst,f,o,argv)?,
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{
                            // The frame running the opcode may no longer be
                            // the top frame after the trap pushes its callee.
                            self.frames[caller].pending_mcall=Some((dst,o,argv));
                        }
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                    }
                    return Ok(());
                }
                let outcome=match self.vm_get_until_proxy(o.clone(),&k,o.clone())?{
                    Ok(outcome)=>outcome,
                    Err(p)=>{
                        let caller=self.frames.len().checked_sub(1).ok_or("missing inherited proxy method caller")?;
                        match self.vm_proxy_opcode(module,"Reflect.get",vec![Value::Object(p),k,o.clone()],false)?{
                            crate::vm::ops_async::BuiltinOutcome::Direct(f)=>self.exec_call(module,pc,dst,f,o,argv)?,
                            crate::vm::ops_async::BuiltinOutcome::Pushed=>{self.frames[caller].pending_mcall=Some((dst,o,argv));}
                            crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                        }
                        return Ok(());
                    }
                };
                match outcome {
                    crate::vm::ops_classes::PropOutcome::Value(f) => {
                        self.exec_call(module, pc, dst, f, o, argv)?;
                    }
                    crate::vm::ops_classes::PropOutcome::Getter(f, recv) => {
                        let fr = self.frames.last_mut().ok_or("empty frame stack")?;
                        fr.pending_mcall = Some((dst, o, argv));
                        self.prepare_call(module, f, recv, None, Vec::new())?;
                    }
                }
            }
            Instr::New { dst, ctor, args } => {
                let (dst, ctor) = (*dst, *ctor);
                let c = self.get_reg(ctor)?;
                let argv = self.collect_args(&args)?;

                if self.vm_is_proxy(&c){
                    match self.vm_construct_value(module,c.clone(),c,argv)?{
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg(dst,v)?;self.step(pc);},
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                    }
                    return Ok(());
                }
                if matches!(&c,Value::Object(o) if crate::vm::helpers::is_proxy_revoker(&self.heap,*o)){
                    return Err("TypeError: proxy revoker is not a constructor".into());
                }
                if let Value::BuiltinMethod { method, .. } = &c {
                    if let Some(name) = method.strip_prefix("Temporal.") {
                        let result = self.temporal_construct(name, &argv)?;
                        self.set_reg(dst, result)?;
                        self.step(pc);
                        return Ok(());
                    }
                }
                // Unwrap bound functions: for `new`, the bound this is ignored
                // and the fresh object is used as `this`.
                let argv_clone = argv.clone();
                let (c, _bound_this, argv) = self.unwrap_bound(c, Value::Undefined, argv_clone)?;
                if let Value::BuiltinMethod { method, .. } = &c {
                    // `new Object()` builds a fresh ordinary object.
                    if method == "Promise" {
                        return self.exec_call(module, pc, dst,
                            Value::BuiltinMethod { receiver: Box::new(Value::Null), method: "new:Promise".into() },
                            Value::Undefined, argv);
                    }
                    if method == "Object" {
                        let e = self.vm_new_object()?;
                        self.set_reg(dst, e)?;
                        self.step(pc);
                        return Ok(());
                    }
                    // Error constructors are constructible builtins: `new
                    // Error(m)` builds an error object directly.
                    if crate::vm::helpers::is_error_ctor(method) {
                        let msg = match argv.first() {
                            None | Some(Value::Undefined) => String::new(),
                            Some(v) => crate::vm::helpers::render(v),
                        };
                        let e = self.vm_make_error(method, &msg)?;
                        self.set_reg(dst, e)?;
                        self.step(pc);
                        return Ok(());
                    }
                    // TypedArray constructors: `new Uint8Array(n)` etc.
                    if crate::vm::helpers::is_typed_array_name(method) {
                        match self.start_typed_array_ctor(module,method,argv)?{
                            crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg(dst,v)?;self.step(pc);},
                            crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                            crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                        }
                        return Ok(());
                    }
                    if matches!(method.as_str(),"ArrayBuffer"|"SharedArrayBuffer"){
                        match self.start_buffer_ctor(module,method,argv)?{
                            crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg(dst,v)?;self.step(pc);},
                            crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                            crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                        }
                        return Ok(());
                    }
                    if matches!(method.as_str(), "PromiseInternal.resolve" | "PromiseInternal.reject") {
                        return Err("TypeError: Promise resolving function is not a constructor".into());
                    }
                    // A constructor obtained as a first-class value must
                    // use the same implementation as a statically named
                    // constructor (including values resumed from Await).
                    if crate::vm::ops_classes::is_constructible_builtin(method){
                        return self.exec_call(module,pc,dst,
                            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("new:{method}")},
                            Value::Undefined,argv);
                    }
                    return Err("TypeError: builtin method is not a constructor".into());
                }
                // `new C()` where C is a class object: fresh instance with
                // the class's `prototype` as its proto, then run the «ctor»
                // closure against it (mirrors the reference run_class_ctor).
                if let Value::Object(co) = &c {
                    if crate::vm::helpers::is_class(&self.heap, *co) {
                        self.prepare_class_call(module, c.clone(), argv)?;
                        return Ok(());
                    }
                }
                let this_obj = self.vm_new_object()?;
                // `new F()`: the fresh instance's prototype is `F.prototype`
                // when the constructor has one (ordinary functions do).
                if let Ok(Value::Object(p)) =
                    self.vm_get_prop(c.clone(), Value::String("prototype".into()))
                {
                    self.vm_set_proto(this_obj.clone(), Value::Object(p))?;
                }
                self.prepare_call(module, c, this_obj.clone(), Some(this_obj), argv)?;
            }
            Instr::NewSpread { dst, ctor, args } => {
                let (dst, ctor, args) = (*dst, *ctor, *args);
                let c = self.get_reg(ctor)?;
                let argv = self.spread_args(self.get_reg(args)?)?;

                if self.vm_is_proxy(&c){
                    match self.vm_construct_value(module,c.clone(),c,argv)?{
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg(dst,v)?;self.step(pc);},
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                    }
                    return Ok(());
                }
                if matches!(&c,Value::Object(o) if crate::vm::helpers::is_proxy_revoker(&self.heap,*o)){
                    return Err("TypeError: proxy revoker is not a constructor".into());
                }
                if let Value::BuiltinMethod { method, .. } = &c {
                    if let Some(name) = method.strip_prefix("Temporal.") {
                        let result = self.temporal_construct(name, &argv)?;
                        self.set_reg(dst, result)?;
                        self.step(pc);
                        return Ok(());
                    }
                }
                if let Value::BuiltinMethod { method, .. } = &c {
                    if method == "Promise" {
                        return self.exec_call(module, pc, dst,
                            Value::BuiltinMethod { receiver: Box::new(Value::Null), method: "new:Promise".into() },
                            Value::Undefined, argv);
                    }
                    if method == "Object" {
                        let e = self.vm_new_object()?;
                        self.set_reg(dst, e)?;
                        self.step(pc);
                        return Ok(());
                    }
                    if crate::vm::helpers::is_error_ctor(method) {
                        let msg = match argv.first() {
                            None | Some(Value::Undefined) => String::new(),
                            Some(v) => crate::vm::helpers::render(v),
                        };
                        let e = self.vm_make_error(method, &msg)?;
                        self.set_reg(dst, e)?;
                        self.step(pc);
                        return Ok(());
                    }
                    if crate::vm::helpers::is_typed_array_name(method) {
                        match self.start_typed_array_ctor(module,method,argv)?{
                            crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg(dst,v)?;self.step(pc);},
                            crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                            crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                        }
                        return Ok(());
                    }
                    if matches!(method.as_str(),"ArrayBuffer"|"SharedArrayBuffer"){
                        match self.start_buffer_ctor(module,method,argv)?{
                            crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg(dst,v)?;self.step(pc);},
                            crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                            crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                        }
                        return Ok(());
                    }
                    if matches!(method.as_str(), "PromiseInternal.resolve" | "PromiseInternal.reject") {
                        return Err("TypeError: Promise resolving function is not a constructor".into());
                    }
                    // A constructor obtained as a first-class value must
                    // use the same implementation as a statically named
                    // constructor (including values resumed from Await).
                    if crate::vm::ops_classes::is_constructible_builtin(method){
                        return self.exec_call(module,pc,dst,
                            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("new:{method}")},
                            Value::Undefined,argv);
                    }
                    return Err("TypeError: builtin method is not a constructor".into());
                }
                if let Value::Object(co) = &c {
                    if crate::vm::helpers::is_class(&self.heap, *co) {
                        self.prepare_class_call(module, c.clone(), argv)?;
                        return Ok(());
                    }
                }
                let this_obj = self.vm_new_object()?;
                if let Ok(Value::Object(p)) =
                    self.vm_get_prop(c.clone(), Value::String("prototype".into()))
                {
                    self.vm_set_proto(this_obj.clone(), Value::Object(p))?;
                }
                self.prepare_call(module, c, this_obj.clone(), Some(this_obj), argv)?;
            }
            Instr::CallThisSpread { dst,callee,this,args } => {
                let (dst, callee, this, args) = (*dst, *callee, *this, *args);
                let f=self.get_reg(callee)?;let recv=self.get_reg(this)?;
                let argv=self.spread_args(self.get_reg(args)?)?;
                self.exec_call(module,pc,dst,f,recv,argv)?;
            }
            Instr::CallSpread { dst, callee, args } => {
                let (dst, callee, args) = (*dst, *callee, *args);
                let f = self.get_reg(callee)?;
                let argv = self.spread_args(self.get_reg(args)?)?;
                if matches!(&f,Value::Object(o) if crate::vm::helpers::is_proxy_revoker(&self.heap,*o)||self.vm_is_proxy(&f)){
                    return self.exec_call(module,pc,dst,f,Value::Undefined,argv);
                }
                match f {
                    Value::BuiltinMethod { receiver, method } => {
                        match self.call_builtin(module, &method, *receiver, argv)? {
                            crate::vm::ops_async::BuiltinOutcome::Direct(r) => {
                                self.set_reg(dst, r)?;
                                self.step(pc);
                            }
                            crate::vm::ops_async::BuiltinOutcome::Pushed => {}
                            crate::vm::ops_async::BuiltinOutcome::Raise(v) => {
                                self.unwind(module, v)?;
                            }
                        }
                    }
                    _ => self.prepare_call(module, f, Value::Undefined, None, argv)?,
                }
            }
            Instr::CallMethodSpread { dst, obj, key, args } => {
                let (dst, obj, key, args) = (*dst, *obj, *key, *args);
                let o = self.get_reg(obj)?;
                let k = self.get_reg(key)?;
                let argv = self.spread_args(self.get_reg(args)?)?;
                if self.vm_is_proxy(&o){
                    let caller=self.frames.len().checked_sub(1).ok_or("missing proxy method caller")?;
                    match self.vm_proxy_opcode(module,"Reflect.get",vec![o.clone(),k],false)?{
                        crate::vm::ops_async::BuiltinOutcome::Direct(f)=>self.exec_call(module,pc,dst,f,o,argv)?,
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{
                            // The frame running the opcode may no longer be
                            // the top frame after the trap pushes its callee.
                            self.frames[caller].pending_mcall=Some((dst,o,argv));
                        }
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                    }
                    return Ok(());
                }
                let outcome=match self.vm_get_until_proxy(o.clone(),&k,o.clone())?{
                    Ok(outcome)=>outcome,
                    Err(p)=>{
                        let caller=self.frames.len().checked_sub(1).ok_or("missing inherited proxy method caller")?;
                        match self.vm_proxy_opcode(module,"Reflect.get",vec![Value::Object(p),k,o.clone()],false)?{
                            crate::vm::ops_async::BuiltinOutcome::Direct(f)=>self.exec_call(module,pc,dst,f,o,argv)?,
                            crate::vm::ops_async::BuiltinOutcome::Pushed=>{self.frames[caller].pending_mcall=Some((dst,o,argv));}
                            crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                        }
                        return Ok(());
                    }
                };
                match outcome {
                    crate::vm::ops_classes::PropOutcome::Value(callee_v) => {
                        match callee_v {
                            Value::BuiltinMethod { receiver, method } => {
                                let recv=if matches!(method.as_str(),"Symbol.valueOf"|"Symbol.toPrimitive"|"Symbol.toString"){o.clone()}else{*receiver};
                                match self.call_builtin(module, &method, recv, argv)? {
                                    crate::vm::ops_async::BuiltinOutcome::Direct(r) => {
                                        self.set_reg(dst, r)?;
                                        self.step(pc);
                                    }
                                    crate::vm::ops_async::BuiltinOutcome::Pushed => {}
                                    crate::vm::ops_async::BuiltinOutcome::Raise(v) => {
                                        self.unwind(module, v)?;
                                    }
                                }
                            }
                            _ => self.prepare_call(module, callee_v, o, None, argv)?,
                        }
                    }
                    crate::vm::ops_classes::PropOutcome::Getter(f, recv) => {
                        let fr = self.frames.last_mut().ok_or("empty frame stack")?;
                        fr.pending_mcall = Some((dst, o, argv));
                        self.prepare_call(module, f, recv, None, Vec::new())?;
                    }
                }
            }
            Instr::SuperCall { dst, args } => {
                let (dst, args) = (*dst, *args);
                let argv = self.spread_args(self.get_reg(args)?)?;
                let pushed = self.vm_super_call(module, dst, argv)?;
                if !pushed {
                    self.step(pc);
                }
            }
            Instr::SuperMethodCall { dst, key, args, home } => {
                let (dst, key, args, home) = (*dst, *key, *args, *home);
                let k = self.get_reg(key)?;
                let argv = self.spread_args(self.get_reg(args)?)?;
                // A `static` member body lowers its own home object
                // (`GetProto(class)`) — `vm_super_method_call` hardcodes the
                // instance rule. Re-derive here only when the lowering did
                // not supply one.
                let home_v = match home {
                    Some(h) => Some(self.get_reg(h)?),
                    None => None,
                };
                let pushed = match home_v {
                    Some(hv) => self.vm_super_method_call_home(module, dst, hv, k, argv)?,
                    None => self.vm_super_method_call(module, dst, k, argv)?,
                };
                if !pushed {
                    self.step(pc);
                }
            }
            Instr::Break { target } => {
                let target = *target;
                // Abrupt break completion: run covering finally blocks
                // first (spec §1.8), then transfer to `target`.
                self.completion_transfer(module, Completion::Break, None, Some(target))?;
            }
            Instr::Continue { target } => {
                let target = *target;
                self.completion_transfer(module, Completion::Continue, None, Some(target))?;
            }
            Instr::Yield { dst, val } => {
                let (dst, val) = (*dst, *val);
                let v = self.get_reg(val)?;
                self.vm_yield_instr(module, pc, dst, v)?;
            }
            Instr::YieldStar { dst, val } => {
                let (dst, val) = (*dst, *val);
                let v = self.get_reg(val)?;
                self.vm_yield_star(module, v)?;
                self.set_reg(dst, Value::Undefined)?;
                self.step(pc);
            }
            Instr::Await { dst, val } => {
                let (dst, val) = (*dst, *val);
                let v = self.get_reg(val)?;
                let ordinary_async = self.frames.last().and_then(|f| module.functions.get(f.func as usize))
                    .is_some_and(|f| crate::vm::ops_async::is_async_name(&f.name));
                let entry_await = self.frames.len() == 1
                    && self.active_promise_job.is_none()
                    && self.frames.last().is_some_and(|f| f.func == module.entry && f.self_closure.is_none());
                if ordinary_async || entry_await {
                    if let Some(source) = self.vm_await_source(v)? {
                        self.vm_suspend_await(module, dst, source)?;
                    }
                    return Ok(());
                }
                // Legacy non-async bytecode and async-generator path.
                match self.vm_await(v)? {
                    Ok(out) => {
                        self.set_reg(dst, out)?;
                        self.step(pc);
                    }
                    Err(reason) => self.unwind(module, reason)?,
                }
            }
            // The generator park marker (see `Opcode::GenParamBound`): the
            // park itself happens in `park_gen_start_if_needed` before the
            // instruction executes, and a resume starts just past it — so
            // reaching it here (a hand-built module, or a resume that landed
            // on it) is a no-op.
            Instr::GenParamBound => {
                self.step(pc);
            }
            Instr::Throw { val } => {
                let val = *val;
                let v = self.get_reg(val)?;
                let pc = self.frames.last().ok_or("empty frame stack")?.pc;
                // A `Throw` at the resume point of a suspended finally block
                // (its trailing rethrow) continues the pending abrupt
                // completion outward instead of rethrowing the value the
                // entry `Catch` bound.
                if let Some(p) = self.take_pending_resume_at(pc) {
                    match p.completion {
                        Completion::Return => {
                            self.completion_transfer(module, Completion::Return, p.value, None)?;
                        }
                        Completion::Break => {
                            self.completion_transfer(module, Completion::Break, None, p.target)?;
                        }
                        Completion::Continue => {
                            self.completion_transfer(module, Completion::Continue, None, p.target)?;
                        }
                        _ => {
                            let tv = p.value.unwrap_or(v);
                            self.set_pending_top(PendingUnwind {
                                completion: Completion::Throw,
                                value: Some(tv.clone()),
                                resume_pc: None,
                                target: None,
                            });
                            self.unwind(module, tv)?;
                        }
                    }
                } else {
                    // A fresh throw replaces any suspended completion.
                    self.set_pending_top(PendingUnwind {
                        completion: Completion::Throw,
                        value: Some(v.clone()),
                        resume_pc: None,
                        target: None,
                    });
                    self.unwind(module, v)?;
                }
            }
            Instr::Catch { dst } => {
                let dst = *dst;
                let frame = self.frames.last_mut().ok_or("empty frame stack")?;
                let v = frame.pending.take().ok_or("Catch with no pending exception")?;
                frame.regs.get_mut(dst as usize).ok_or("catch dst out of range")?;
                frame.regs[dst as usize] = v;
                self.step(pc);
            }
            other => self.exec_phase2(module, other)?,
        }
        Ok(())
    }

    fn collect_args(&mut self, args: &[Reg]) -> Result<Vec<Value>, String> {
        let mut v = Vec::with_capacity(args.len());
        for r in args {
            v.push(self.get_reg(*r)?);
        }
        Ok(v)
    }

    /// Phase 2 opcode families: objects (§1.4), arrays (§1.5), strings, and
    /// the extended call/env ops (§1.6). Semantics live in the ops_* modules;
    /// this is register plumbing only.
    fn exec_phase2(&mut self, module: &BytecodeModule, instr: &Instr) -> Result<(), String> {
        let pc = self.frames.last().ok_or("empty frame stack")?.pc;
        match instr {
            Instr::NewObject { dst } => {
                let dst = *dst;
                let v = self.vm_new_object()?;
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::GetProp { dst, obj, key } => {
                let (dst, obj, key) = (*dst, *obj, *key);
                let (o, k) = (self.get_reg(obj)?, self.get_reg(key)?);
                if self.vm_is_proxy(&o){
                    let strict=self.cur_strict();
                    let outcome=self.vm_proxy_opcode(module,"Reflect.get",vec![o,k],strict)?;
                    match outcome{
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{
                            self.set_reg(dst,v)?;
                            self.step(pc);
                        }
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                    }
                    return Ok(());
                }

                // A string receiver indexed by a *string* key that is a
                // canonical array index reads a code unit: `"foo"["0"]` ===
                // `"foo"[0]` (ES §6.1.7 — ToPropertyKey canonicalizes the
                // numeric key, so both spellings name the same property).
                // `vm_get_prop` only answers `PropKey::Index` for strings, so
                // normalize here. Object receivers are untouched (their path
                // already accepts both spellings).
                let k = match (&o, &k) {
                    (Value::String(_), Value::String(s)) => {
                        match crate::vm::helpers::canonical_array_index(s) {
                            Some(i) => Value::Int(i as i32),
                            None => k,
                        }
                    }
                    _ => k,
                };
                // Accessor dispatch: a `«get»<key>` slot on the object or its
                // prototype chain invokes the getter with the receiver as
                // `this` (a real call — may push a callee frame; `dst` is
                // written on its return, like `Call`).
                let outcome=match self.vm_get_until_proxy(o.clone(),&k,o.clone())?{
                    Ok(v)=>v,
                    Err(p)=>{
                        let strict=self.cur_strict();
                        match self.vm_proxy_opcode(module,"Reflect.get",vec![Value::Object(p),k,o],strict)?{
                            crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg(dst,v)?;self.step(pc);}
                            crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                            crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                        }
                        return Ok(());
                    }
                };
                match outcome {
                    crate::vm::ops_classes::PropOutcome::Value(v) => {
                        self.set_reg(dst, v)?;
                        self.step(pc);
                    }
                    crate::vm::ops_classes::PropOutcome::Getter(f, recv) => {
                        match self.call_function_value(module,f,recv,Vec::new())?{
                            crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg(dst,v)?;self.step(pc);}
                            crate::vm::ops_async::BuiltinOutcome::Pushed=>{}
                            crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                        }
                        // Pushed: pop_return writes dst and advances.
                    }
                }
            }
            Instr::SetProp { dst, obj, key, val } => {
                let (dst, obj, key, val) = (*dst, *obj, *key, *val);
                let (o, k, v) = (self.get_reg(obj)?, self.get_reg(key)?, self.get_reg(val)?);
                if self.vm_is_proxy(&o) || self.vm_needs_array_length_conversion(&o,&k,&v){
                    let strict=self.cur_strict();
                    let outcome=self.vm_proxy_opcode(module,"Reflect.set",vec![o,k,v],strict)?;
                    match outcome{
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{
                            self.set_reg(dst,v)?;
                            self.step(pc);
                        }
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                    }
                    return Ok(());
                }

                // Accessor dispatch: a `«set»<key>` slot invokes the setter
                // with (value) and the receiver as `this`; the op's result is
                // Bool(true) (written by pop_return). A getter-only accessor
                // silently ignores the write in sloppy mode.
                let outcome=match self.vm_set_until_proxy(o.clone(),&k,v.clone())?{
                    Ok(outcome)=>outcome,
                    Err(p)=>{
                        let strict=self.cur_strict();
                        match self.vm_proxy_opcode(module,"Reflect.set",vec![Value::Object(p),k,v,o],strict)?{
                            crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg(dst,v)?;self.step(pc);}
                            crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                            crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                        }
                        return Ok(());
                    }
                };
                match outcome {
                    crate::vm::ops_classes::SetOutcome::Done(ok) => {
                        self.set_reg(dst, Value::Bool(ok))?;
                        self.step(pc);
                    }
                    crate::vm::ops_classes::SetOutcome::Setter(f, recv, val) => {
                        match self.call_function_value(module,f,recv,vec![val])?{
                            crate::vm::ops_async::BuiltinOutcome::Direct(_)=>{self.set_reg(dst,Value::Bool(true))?;self.step(pc);}
                            crate::vm::ops_async::BuiltinOutcome::Pushed=>{}
                            crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                        }
                        // Pushed: pop_return writes Bool(true) to dst.
                    }
                }
            }
            Instr::DefineField { obj, key, val } => {
                let (obj, key, val) = (*obj, *key, *val);
                let (o, k, v) = (self.get_reg(obj)?, self.get_reg(key)?, self.get_reg(val)?);
                // Class field initializer: install the own private field. No
                // accessor dispatch and no brand check — the field comes into
                // existence here (see Opcode::DefineField).
                self.vm_define_field(o, k, v)?;
                self.step(pc);
            }
            Instr::DelProp { dst, obj, key } => {
                let (dst, obj, key) = (*dst, *obj, *key);
                let (o, k) = (self.get_reg(obj)?, self.get_reg(key)?);
                if self.vm_is_proxy(&o){
                    let strict=self.cur_strict();
                    let outcome=self.vm_proxy_opcode(module,"Reflect.deleteProperty",vec![o,k],strict)?;
                    match outcome{
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{
                            self.set_reg(dst,v)?;
                            self.step(pc);
                        }
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                    }
                    return Ok(());
                }

                let ok = self.vm_del_prop(o, k)?;
                if !ok && self.cur_strict(){return Err("TypeError: cannot delete non-configurable property".into());}
                self.set_reg(dst, Value::Bool(ok))?;
                self.step(pc);
            }
            Instr::HasProp { dst, obj, key } => {
                let (dst, obj, key) = (*dst, *obj, *key);
                let (o, k) = (self.get_reg(obj)?, self.get_reg(key)?);
                if self.vm_is_proxy(&o){
                    let strict=self.cur_strict();
                    let outcome=self.vm_proxy_opcode(module,"Reflect.has",vec![o,k],strict)?;
                    match outcome{
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{
                            self.set_reg(dst,v)?;
                            self.step(pc);
                        }
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                    }
                    return Ok(());
                }

                let has=match self.vm_has_prop_until_proxy(o,&k)?{
                    Ok(b)=>b,
                    Err(p)=>{
                        let strict=self.cur_strict();
                        match self.vm_proxy_opcode(module,"Reflect.has",vec![Value::Object(p),k],strict)?{
                            crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg(dst,v)?;self.step(pc);}
                            crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                            crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                        }
                        return Ok(());
                    }
                };
                self.set_reg(dst, Value::Bool(has))?;
                self.step(pc);
            }
            Instr::GetProto { dst, obj } => {
                let (dst, obj) = (*dst, *obj);
                let o = self.get_reg(obj)?;
                let v = self.vm_get_proto(o)?;
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::SetProto { obj, proto } => {
                let (obj, proto) = (*obj, *proto);
                let (o, p) = (self.get_reg(obj)?, self.get_reg(proto)?);
                self.vm_set_proto(o, p)?;
                self.step(pc);
            }
            Instr::NewArray { dst, len } => {
                let (dst, len) = (*dst, *len);
                let l = self.get_reg(len)?;
                let n = match &l {
                    Value::Int(i) => *i as i64,
                    Value::Float(f) => *f as i64,
                    other => return Err(format!("new_array length must be a number, got {other:?}")),
                };
                let v = self.vm_new_array(n)?;
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::GetElem { dst, arr, idx } => {
                let (dst, arr, idx) = (*dst, *arr, *idx);
                let (a, i) = (self.get_reg(arr)?, self.get_reg(idx)?);
                if self.vm_is_proxy(&a){
                    let strict=self.cur_strict();
                    let outcome=self.vm_proxy_opcode(module,"Reflect.get",vec![a,i],strict)?;
                    match outcome{
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{
                            self.set_reg(dst,v)?;
                            self.step(pc);
                        }
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                    }
                    return Ok(());
                }

                let indexed=match &a {
                    Value::Object(o) if crate::runtime::object::has_indexed_descriptors(self.heap.get(*o))=>{
                        crate::vm::helpers::prop_key(&i).ok().and_then(|k|
                            crate::runtime::property_key::canonical_index(&crate::vm::helpers::prop_key_name(&k)))
                            .is_some_and(|index|self.heap.indexed_accessor(*o,index).is_some())
                    }
                    _=>false,
                };
                let named_array=matches!(&a,Value::Object(o) if crate::vm::helpers::is_array(&self.heap,*o)) &&
                    crate::vm::helpers::prop_key(&i).ok().is_some_and(|k|
                        crate::runtime::property_key::canonical_index(&crate::vm::helpers::prop_key_name(&k)).is_none());
                let sparse=matches!(&a,Value::Object(o) if self.heap.array_length_override(*o).is_some());
                let arguments = matches!(&a,Value::Object(o) if self.heap.get_shape(self.heap.get(*o).shape_id).is_some_and(|s|s.name=="Arguments"));
                let ordinary=matches!(&a,Value::Object(o) if
                    self.heap.get_shape(self.heap.get(*o).shape_id).is_some_and(|sh|
                        sh.flags&crate::vm::helpers::FLAG_ARRAY==0 && !crate::vm::helpers::is_typed_array_name(&sh.name)));
                let hole=matches!(&a,Value::Object(o) if crate::vm::helpers::is_array(&self.heap,*o) && self.vm_array_index_miss(*o,&i));
                if indexed || named_array || sparse || arguments || ordinary || hole {
                    let outcome=match self.vm_get_until_proxy(a.clone(),&i,a.clone())?{
                        Ok(v)=>v,
                        Err(p)=>{
                            let strict=self.cur_strict();
                            match self.vm_proxy_opcode(module,"Reflect.get",vec![Value::Object(p),i,a],strict)?{
                                crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg(dst,v)?;self.step(pc);}
                                crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                                crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                            }
                            return Ok(());
                        }
                    };
                    match outcome {
                        crate::vm::ops_classes::PropOutcome::Value(v)=>{self.set_reg(dst,v)?;self.step(pc);}
                        crate::vm::ops_classes::PropOutcome::Getter(f,recv)=>{self.prepare_call(module,f,recv,None,Vec::new())?;}
                    }
                }else{
                    let v = self.vm_get_elem(a, i)?;
                    self.set_reg(dst, v)?;
                    self.step(pc);
                }
            }
            Instr::SetElem { arr, idx, val } => {
                let (arr, idx, val) = (*arr, *idx, *val);
                let (a, i, v) = (self.get_reg(arr)?, self.get_reg(idx)?, self.get_reg(val)?);
                if self.vm_is_proxy(&a) || self.vm_needs_array_length_conversion(&a,&i,&v){
                    let strict=self.cur_strict();
                    let outcome=self.vm_proxy_opcode(module,"Reflect.set",vec![a,i,v],strict)?;
                    match outcome{
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{
                            let _=v;
                            self.step(pc);
                        }
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                    }
                    return Ok(());
                }

                // A computed member write (`o[k] = v`) on a non-array object
                // must run the SAME accessor dispatch as `o.k = v` (ES
                // [[Set]]): a `«set»<k>` slot on the receiver or its
                // prototype chain invokes the setter. Array element writes
                // keep the fast path — no accessor can shadow an index
                // (Array.prototype has none) and the element store grows
                // the backing fields.
                let mut dispatched = false;
                if let Value::Object(oref) = &a {
                    let is_arr = crate::vm::helpers::obj_flags(&self.heap, *oref)
                        .map(|f| f & crate::vm::helpers::FLAG_ARRAY != 0)
                        .unwrap_or(false);
                    let indexed=is_arr && crate::runtime::object::has_indexed_descriptors(self.heap.get(*oref)) &&
                        crate::vm::helpers::prop_key(&i).ok().and_then(|k|
                            crate::runtime::property_key::canonical_index(&crate::vm::helpers::prop_key_name(&k)))
                            .is_some_and(|index|self.heap.indexed_accessor(*oref,index).is_some());
                    let named_array=is_arr && crate::vm::helpers::prop_key(&i).ok().is_some_and(|k|
                        crate::runtime::property_key::canonical_index(&crate::vm::helpers::prop_key_name(&k)).is_none());
                    let arguments = self.heap.get_shape(self.heap.get(*oref).shape_id).is_some_and(|s|s.name=="Arguments");
                    let typed=self.heap.get_shape(self.heap.get(*oref).shape_id).is_some_and(|sh|crate::vm::helpers::is_typed_array_name(&sh.name));
                    let hole=is_arr && self.vm_array_index_miss(*oref,&i);
                    if indexed || named_array || arguments || hole || (is_arr && self.heap.array_length_override(*oref).is_some()) ||
                        (!is_arr && (!typed || matches!(crate::vm::helpers::prop_key(&i), Ok(crate::vm::helpers::PropKey::Name(_))))) {
                        let outcome=match self.vm_set_until_proxy(a.clone(),&i,v.clone())?{
                            Ok(outcome)=>outcome,
                            Err(p)=>{
                                let strict=self.cur_strict();
                                match self.vm_proxy_opcode(module,"Reflect.set",vec![Value::Object(p),i,v,a],strict)?{
                                    crate::vm::ops_async::BuiltinOutcome::Direct(_)=>self.step(pc),
                                    crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                                    crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                                }
                                return Ok(());
                            }
                        };
                        match outcome {
                            crate::vm::ops_classes::SetOutcome::Done(_) => {
                                self.step(pc);
                                dispatched = true;
                            }
                            crate::vm::ops_classes::SetOutcome::Setter(f, recv, val) => {
                                self.prepare_call(module, f, recv, None, vec![val])?;
                                dispatched = true;
                            }
                        }
                    }
                }
                if !dispatched {
                    self.vm_set_elem(a, i, v)?;
                    self.step(pc);
                }
            }
            Instr::ArrayLength { dst, arr } => {
                let (dst, arr) = (*dst, *arr);
                let a = self.get_reg(arr)?;
                let v = self.vm_array_length(a)?;
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::ArrayPush { dst, arr, val } => {
                let (dst, arr, val) = (*dst, *arr, *val);
                let (a, v) = (self.get_reg(arr)?, self.get_reg(val)?);
                let n = self.vm_array_push(a, v)?;
                self.set_reg(dst, n)?;
                self.step(pc);
            }
            Instr::StrLen { dst, src } => {
                let (dst, src) = (*dst, *src);
                let s = self.get_reg(src)?;
                let v = self.vm_str_len_op(s)?;
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::StrCharAt { dst, src, idx } => {
                let (dst, src, idx) = (*dst, *src, *idx);
                let (s, i) = (self.get_reg(src)?, self.get_reg(idx)?);
                let v = self.vm_str_char_at_op(s, i)?;
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::StrSlice { dst, src, start, end } => {
                let (dst, src, start, end) = (*dst, *src, *start, *end);
                let (s, st, en) = (self.get_reg(src)?, self.get_reg(start)?, self.get_reg(end)?);
                let v = self.vm_str_slice_op(s, st, en)?;
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::GetThis { dst } => {
                let dst = *dst;
                let v = self.vm_get_this()?;
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::MakeArguments { dst } => {
                let dst = *dst;
                let f = self.frames.last().ok_or("missing arguments frame")?;
                let function = module.functions.get(f.func as usize).ok_or("missing arguments function")?;
                let v = if let Some(params) = crate::vm::helpers::decode_mapped_arguments(&function.name) {
                    if params.len() != function.param_count as usize { return Err("mapped arguments metadata does not match parameters".into()); }
                    self.vm_make_arguments(Some(&params))?
                } else {
                    self.vm_make_arguments(None)?
                };
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::GetSelfClosure { dst } => {
                let dst = *dst;
                let v = self.vm_get_self_closure()?;
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::ClosureEnv { dst, fid, env } => {
                let (dst, fid, env) = (*dst, *fid, *env);
                let e = self.get_reg(env)?;
                let v = self.vm_closure_env(fid, e)?;
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::GetEnv { dst, name } => {
                let (dst, name) = (*dst, *name);
                let n = self.get_reg(name)?;
                let v = self.vm_get_env(n)?;
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::SetEnv { name, src } => {
                let (name, src) = (*name, *src);
                let (n, s) = (self.get_reg(name)?, self.get_reg(src)?);
                match self.vm_set_env(module, n, s) {
                    Ok(crate::vm::ops_calls::EnvSet::Done) => {
                        self.step(pc);
                    }
                    Ok(crate::vm::ops_calls::EnvSet::Pushed) => {
                        // setter on a with-object: pop_return advances
                    }
                    Err(e) if e.starts_with("«tdz-write»") => {
                        // The marker carries the binding's name (see
                        // `vm_set_env`): node's message names it.
                        let label = &e["«tdz-write»".len()..];
                        return Err(format!(
                            "ReferenceError: Cannot access '{label}' before initialization"
                        ));
                    }
                    // `const c = …; c = v` — immutable binding (ES PutValue).
                    Err(e) if e.starts_with("«const-write»") => {
                        return Err("TypeError: Assignment to constant variable.".into());
                    }
                    Err(e) => return Err(e),
                }
            }
            Instr::PushWithEnv { obj } => {
                let obj = *obj;
                let v = self.get_reg(obj)?;
                if matches!(v, Value::Null | Value::Undefined) {
                    // `with (null/undefined)` — TypeError abrupt completion.
                    return Err("TypeError: with statement requires an object".into());
                } else {
                    self.vm_push_with_env(v)?;
                    self.step(pc);
                }
            }
            Instr::PopEnv => {
                self.vm_pop_env()?;
                self.step(pc);
            }
            Instr::GetEnvStrict { dst, name } => {
                let (dst, name) = (*dst, *name);
                let n = self.get_reg(name)?;
                match self.vm_get_env_dyn(module, n.clone(), true)? {
                    crate::vm::ops_calls::EnvGet::Value(v) => {
                        self.set_reg(dst, v)?;
                        self.step(pc);
                    }
                    crate::vm::ops_calls::EnvGet::Pushed => {
                        // getter on a with-object: dst written on return
                    }
                    crate::vm::ops_calls::EnvGet::NotFound => {
                        let label = match &n {
                            Value::String(s) => s.clone(),
                            other => render(other.clone()),
                        };
                        return Err(format!("ReferenceError: {label} is not defined"));
                    }
                }
            }
            Instr::DynDelete { dst, name } => {
                let (dst, name) = (*dst, *name);
                let n = self.get_reg(name)?;
                match self.vm_dyn_delete(n)? {
                    crate::vm::ops_calls::EnvGet::Value(v) => {
                        self.set_reg(dst, v)?;
                        self.step(pc);
                    }
                    crate::vm::ops_calls::EnvGet::Pushed => {}
                    crate::vm::ops_calls::EnvGet::NotFound => {
                        // sloppy `delete undeclared` → true
                        self.set_reg(dst, Value::Bool(true))?;
                        self.step(pc);
                    }
                }
            }
            Instr::Eval { dst, src } => {
                let (dst, src) = (*dst, *src);
                let v = self.get_reg(src)?;
                if !matches!(v, Value::String(_)) {
                    // eval(non-string) returns the argument unchanged.
                    self.set_reg(dst, v)?;
                    self.step(pc);
                } else {
                    let s = match &v {
                        Value::String(s) => s.clone(),
                        _ => {
                            return Err("eval: src must be a string here".into());
                        }
                    };
                    // Direct eval: the eval'd code runs with the CALLER's
                    // current env and `this`, and inherits the caller's
                    // strictness (ES PerformEval — `strictEval`).
                    let (env, this_val) = {
                        let f = self.frames.last().ok_or("empty frame stack")?;
                        (f.env.clone().or_else(|| self.global_env.clone()), self.vm_get_this()?)
                    };
                    // Direct eval inside an arrow uses the receiver of its
                    // lexical enclosing function, not its invocation receiver.
                    let is_arrow=self.frames.last()
                        .and_then(|f|module.functions.get(f.func as usize))
                        .is_some_and(|f|crate::vm::helpers::has_arrow_marker(&f.name));
                    let this_val=if is_arrow{self.vm_get_env(Value::String("«this»".into()))?}else{this_val};
                    let strict = self.cur_strict();
                    let new_target = self.vm_eval_new_target()?;
                    let super_ok = self.frames.last().and_then(|f|module.functions.get(f.func as usize))
                        .is_some_and(|f| f.name.contains("«home-method»"));
                    match self.vm_eval_context(&s, env, this_val, strict, new_target, super_ok) {
                        Ok(true) => {
                            // eval frame pushed: dst written on its return
                        }
                        Ok(false) => {
                            self.step(pc);
                        }
                        Err(thrown) => {
                            self.unwind(&module, thrown)?;
                        }
                    }
                }
            }
            Instr::NewArrayHoles { dst, len } => {
                let (dst, len) = (*dst, *len);
                let l = self.get_reg(len)?;
                let n = match &l {
                    Value::Int(i) => *i as i64,
                    Value::Float(f) => *f as i64,
                    other => return Err(format!("new_array_holes length must be a number, got {other:?}")),
                };
                let v = self.vm_new_array_holes(n)?;
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::IteratorClose { iter, throwing, done } => {
                let (iter, throwing, done) = (*iter, *throwing, *done);
                let (i, t) = (self.get_reg(iter)?, self.get_reg(throwing)?);
                let mut th = to_boolean(&t);
                // [[Done]] re-check: once the iterator reported done there is
                // nothing left to close (spec IteratorDestructuringAssignment-
                // Evaluation step 5 — `array-rest-put-prop-ref-user-err-iter-
                // close-skip.js`). Kept inside the op so the abrupt-completion
                // handler block can stay a single straight-line block ending
                // in its rethrow `Throw` (the shape `completion_transfer`
                // recognises as a finally).
                if let Some(d) = done {
                    if to_boolean(&self.get_reg(d)?) {
                        self.step(pc);
                        return Ok(());
                    }
                }
                // Inside a synthetic abrupt-completion handler (the for-of /
                // yield* close block), the suspended completion sits on
                // `pending_stack`: a throw completion closes with
                // throwing=true (a close error is discarded — spec
                // IteratorClose), while a break/continue that does not exit
                // the loop never closes (the loop's own break sites close
                // explicitly on their way out).
                self.sync_pending();
                let skip = match self.pending_stack.last() {
                    Some(Some(p)) => match p.completion {
                        Completion::Throw => {
                            th = true;
                            false
                        }
                        Completion::Break | Completion::Continue => true,
                        _ => false,
                    },
                    _ => false,
                };
                if skip {
                    self.step(pc);
                } else {
                    let pushed = self.vm_iterator_close(module, i, th)?;
                    if !pushed {
                        self.step(pc); // no callee frame: advance normally
                    }
                }
            }
            Instr::GetIterator { dst, obj } => {
                let (dst, obj) = (*dst, *obj);
                let o = self.get_reg(obj)?;
                let pushed = self.vm_get_iterator(module, dst, o)?;
                if !pushed {
                    self.step(pc); // iterator written directly: advance normally
                }
            }
            Instr::IteratorDone { dst, res } => {
                let (dst, res) = (*dst, *res);
                let r = self.get_reg(res)?;
                use crate::vm::ops_async::BuiltinOutcome;
                let outcome = if self.vm_is_proxy(&r) {
                    // IteratorComplete is an observable [[Get]], including
                    // proxy traps and their suspended guest calls.
                    self.vm_proxy_opcode(module, "Reflect.get", vec![r, Value::String("done".into())], false)?
                } else {
                    match self.vm_iterator_done(r)? {
                        crate::vm::ops_iter::DoneStep::Done(done) => BuiltinOutcome::Direct(Value::Bool(done)),
                        crate::vm::ops_iter::DoneStep::Getter(f, recv) => self.call_function_value(module, f, recv, Vec::new())?,
                    }
                };
                match outcome {
                    BuiltinOutcome::Direct(v) => {
                        self.set_reg(dst, Value::Bool(crate::vm::helpers::to_boolean_heap(&self.heap, &v)))?;
                        self.step(pc);
                    }
                    BuiltinOutcome::Pushed => {}, // finish_call applies ToBoolean
                    BuiltinOutcome::Raise(v) => self.unwind(module, v)?,
                }
            }
            Instr::EnumKeys { dst, obj } => {
                let (dst, obj) = (*dst, *obj);
                let o = self.get_reg(obj)?;
                let keys = self.vm_enum_keys(o)?;
                self.set_reg(dst, keys)?;
                self.step(pc);
            }
            Instr::SetGlobalEnv { env } => {
                let env = *env;
                let v = self.get_reg(env)?;
                if !matches!(v, Value::Object(_)) {
                    return Err(format!("set_global_env: env must be an object, got {v:?}"));
                }
                let first_time = self.global_env.is_none();
                self.global_env = Some(v.clone());
                if first_time && !self.builtins_initialized {
                    self.init_standard_builtins(v.clone())?;

                    let temporal_names = [
                        "PlainDate",
                        "PlainTime",
                        "PlainDateTime",
                        "PlainYearMonth",
                        "PlainMonthDay",
                        "Instant",
                        "Duration",
                        "ZonedDateTime",
                    ];

                    // The global Temporal namespace has a separate ordinary
                    // Temporal.Now object, with canonical shared methods and
                    // non-enumerable, configurable intrinsic fields.
                    let tag_key=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").unwrap());
                    let parent=self.object_prototype();
                    let now_names=crate::runtime::temporal_now::METHODS;
                    let now_shape=self.heap.create_shape("Temporal.Now".into(),
                        now_names.iter().map(|s|(*s).to_owned()).chain(std::iter::once(tag_key.clone())).collect(),
                        vec![],0,crate::ir::types::ElemKind::PackedObject);
                    let now=self.heap.allocate(now_shape,now_names.len()+1);
                    for (i,name) in now_names.iter().enumerate(){
                        self.heap.get_mut(now).fields[i]=Value::BuiltinMethod{
                            receiver:Box::new(Value::Null),method:format!("Temporal.Now.{name}")};
                        self.property_attrs.insert((now.0,(*name).into()),(true,false,true));
                    }
                    self.heap.get_mut(now).fields[now_names.len()]=Value::String("Temporal.Now".into());
                    crate::vm::helpers::set_proto_link(self.heap.get_mut(now),Some(parent));
                    self.property_attrs.insert((now.0,tag_key.clone()),(false,false,true));
                    let shape=self.heap.create_shape("Temporal".into(),
                        temporal_names.iter().map(|n|(*n).to_owned()).chain(["Now".into(),tag_key.clone()]).collect(),
                        vec![],0,crate::ir::types::ElemKind::PackedObject);
                    let namespace=self.heap.allocate(shape,temporal_names.len()+2);
                    for (i,name) in temporal_names.iter().enumerate(){
                        self.heap.get_mut(namespace).fields[i]=Value::BuiltinMethod{
                            receiver:Box::new(Value::Null),method:format!("Temporal.{name}")};
                        self.property_attrs.insert((namespace.0,(*name).into()),(true,false,true));
                    }
                    self.heap.get_mut(namespace).fields[temporal_names.len()]=Value::Object(now);
                    self.heap.get_mut(namespace).fields[temporal_names.len()+1]=Value::String("Temporal".into());
                    crate::vm::helpers::set_proto_link(self.heap.get_mut(namespace),Some(parent));
                    self.property_attrs.insert((namespace.0,"Now".into()),(true,false,true));
                    self.property_attrs.insert((namespace.0,tag_key),(false,false,true));

                    match self.vm_set_prop_or_accessor(
                        v.clone(),
                        Value::String("Temporal".into()),
                        Value::Object(namespace),
                    )? {
                        crate::vm::ops_classes::SetOutcome::Done(_) => {}
                        _ => return Err(
                            "TypeError: Temporal global initialization failed"
                                .into()
                        ),
                    }

                    self.builtins_initialized = true;
                }
                self.step(pc);
            }
            Instr::GetGlobalEnv { dst } => {
                let dst = *dst;
                let v = self
                    .global_env
                    .clone()
                    .ok_or("get_global_env: no global environment installed")?;
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::NewClass { dst, super_ } => {
                let (dst, super_) = (*dst, *super_);
                let s = self.get_reg(super_)?;
                let v = self.vm_new_class(s)?;
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::SuperProto { dst, super_ } => {
                let (dst, super_) = (*dst, *super_);
                let s = self.get_reg(super_)?;
                let v = self.vm_super_proto(s)?;
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::InstanceOf { dst, lhs, rhs } => {
                let (dst, lhs, rhs) = (*dst, *lhs, *rhs);
                let (l, r) = (self.get_reg(lhs)?, self.get_reg(rhs)?);
                let v = self.vm_instance_of(l, r)?;
                self.set_reg(dst, Value::Bool(v))?;
                self.step(pc);
            }
            Instr::ToPropKey { dst, src } => {
                let (dst, src) = (*dst, *src);
                let s = self.get_reg(src)?;
                if matches!(s, Value::Object(_)) {
                    // ToPrimitive on an object: valueOf/toString calls (may
                    // push a callee frame; dst is written on its return —
                    // see pop_return's ToPropKey arm).
                    let pushed = self.vm_to_prop_key(&module, dst, s)?;
                    if !pushed {
                        self.step(pc);
                    }
                } else {
                    let v = crate::vm::helpers::to_prop_key(s)?;
                    self.set_reg(dst, v)?;
                    self.step(pc);
                }
            }
            Instr::CheckBase { obj } => {
                let obj = *obj;
                // RequireObjectCoercible on the receiver, BEFORE the computed
                // key's ToPropertyKey runs (node's order — see the opcode doc).
                let o = self.get_reg(obj)?;
                if matches!(o, Value::Undefined | Value::Null) {
                    let what = match &o {
                        Value::Null => "null",
                        _ => "undefined",
                    };
                    return Err(format!("TypeError: Cannot read properties of {what}"));
                }
                self.step(pc);
            }
            Instr::RestArgs { dst, skip } => {
                let (dst, skip) = (*dst, *skip);
                let args = {
                    let f = self.frames.last().ok_or("empty frame stack")?;
                    f.args.get(skip as usize..).unwrap_or(&[]).to_vec()
                };
                let arr = self.vm_array_from_values(args)?;
                self.set_reg(dst, arr)?;
                self.step(pc);
            }
            Instr::GetCurEnv { dst } => {
                let dst = *dst;
                let v = {
                    let f = self.frames.last().ok_or("empty frame stack")?;
                    f.env.clone()
                }
                .or_else(|| self.global_env.clone())
                .ok_or("get_cur_env: no environment installed")?;
                self.set_reg(dst, v)?;
                self.step(pc);
            }
            Instr::PushEnv { env } => {
                let env = *env;
                let v = self.get_reg(env)?;
                if !matches!(v, Value::Object(_)) {
                    return Err(format!("push_env: env must be an object, got {v:?}"));
                }
                let f = self.frames.last_mut().ok_or("empty frame stack")?;
                f.env = Some(v);
                self.step(pc);
            }
            Instr::EnumOwnKeys { dst, obj } => {
                let (dst, obj) = (*dst, *obj);
                let o = self.get_reg(obj)?;
                // `vm_enum_own_keys` (ops_classes.rs) returns creation order
                // and drops symbol keys, so the object-rest / object-spread
                // copy would (a) fire getters in the wrong order and (b)
                // silently drop own symbol-keyed properties. Route through
                // the ordered, symbol-aware enumeration instead — the
                // instruction's only two emitters are the spread copy in
                // `lower_object_rest` and the object-literal `{...o}` copy,
                // both of which are spec CopyDataProperties.
                let keys = self.vm_enum_rest_keys(o)?;
                self.set_reg(dst, keys)?;
                self.step(pc);
            }
            // --- dynamic scope (`with`) -----------------------------------
            // `push_with_env` / `pop_env` / `get_env_strict` / `dyn_delete`
            // are handled above (in this dispatch) by the with-aware env
            // helpers in `ops_calls.rs` (`vm_push_with_env`, `vm_pop_env`,
            // `vm_get_env_dyn`, `vm_dyn_delete`). `set_env_strict` — a write
            // to a free name inside a `with` body — reuses the same
            // with-aware `vm_set_env` (the with-object is consulted first,
            // accessors fire); a pushed setter's return value is discarded
            // by the `pop_return` arm below.
            Instr::SetEnvStrict { name, src } => {
                let (name, src) = (*name, *src);
                let (n, v) = (self.get_reg(name)?, self.get_reg(src)?);
                match self.vm_set_env_checked(module, n, v, self.cur_strict()) {
                    Ok(crate::vm::ops_calls::EnvSet::Done) => {
                        self.step(pc);
                    }
                    Ok(crate::vm::ops_calls::EnvSet::Pushed) => {
                        // setter on a with-object pushed a callee frame;
                        // pop_return advances past this instruction.
                    }
                    Err(e) if e.starts_with("«tdz-write»") => {
                        // The marker carries the binding's name (see
                        // `vm_set_env`): node's message names it.
                        let label = &e["«tdz-write»".len()..];
                        return Err(format!(
                            "ReferenceError: Cannot access '{label}' before initialization"
                        ));
                    }
                    // `const c = …; c = v` — immutable binding (ES PutValue).
                    Err(e) if e.starts_with("«const-write»") => {
                        return Err("TypeError: Assignment to constant variable.".into());
                    }
                    Err(e) => return Err(e),
                }
            }
            other => return Err(format!("interpreter: unhandled instruction {other:?}")),
        }
        Ok(())
    }

    /// Unwind: find the innermost handler in the current frame covering `pc`,
    /// else pop the frame and retry in the caller; no frames left = uncaught.
    ///
    /// Handler selection goes through `exceptions::plan_unwind`, which takes
    /// the LAST covering entry in table order — identical to the previous
    /// inline loop. For a try/finally that entry is the finally block (its
    /// trailing `Throw` rethrows through here), so finallys already run on
    /// the throw path; for a try/catch it is the catch block (last covering
    /// handler wins — pinned by tests below).
    pub(crate) fn unwind(&mut self, module: &BytecodeModule, mut v: Value) -> Result<(), String> {
        use crate::vm::ops_arrays::{ArrayForEachStage,ArrayPredicate};
        use crate::vm::ops_classes::CollectionCallback;
        use crate::vm::ops_async::BuiltinOutcome;
        loop {
            // A parked Array.from mapper owns a live IteratorRecord.
            // Close it before abandoning the builtin continuation. When
            // close itself throws, preserve the original throw completion.
            let close=self.frames.last().and_then(|f|f.pending_collection.last()).is_some_and(|c|
                matches!(c,CollectionCallback::ArrayForEach(s) if s.mode==ArrayPredicate::From && s.from_iterator.is_some()
                    && matches!(s.stage,ArrayForEachStage::FromMapped|ArrayForEachStage::FromCloseCall|ArrayForEachStage::FromCloseDone)));
            if close{
                let Some(CollectionCallback::ArrayForEach(mut s))=self.frames.last_mut().and_then(|f|f.pending_collection.pop())else{unreachable!()};
                if matches!(s.stage,ArrayForEachStage::FromCloseCall|ArrayForEachStage::FromCloseDone){
                    v=s.accumulator.take().ok_or("missing Array.from close exception")?;
                }else{
                    s.accumulator=Some(v.clone());
                    s.stage=ArrayForEachStage::FromCloseGet;
                    match self.resume_array_foreach(module,s,Value::Undefined){
                        Ok(BuiltinOutcome::Pushed)=>return Ok(()),
                        Ok(BuiltinOutcome::Raise(reason))=>v=reason,
                        Ok(BuiltinOutcome::Direct(_))=>return Err("invalid Array.from close completion".into()),
                        Err(e)=>{
                            // Close errors cannot replace a pending throw.
                            // Do not suppress internal engine errors.
                            if crate::vm::helpers::js_exception(&e).is_none(){return Err(e);}
                        }
                    }
                }
            }
            // A throw reaching this frame abandons its parked builtin calls.
            // IteratorClose is owned by the suspended caller, not the first
            // callee: Reflect/Proxy callbacks may push further continuations.
            let mut discard_close_error = false;
            if let Some(frame)=self.frames.last_mut(){
                frame.pending_collection.clear();frame.pending_reflect.clear();frame.pending_mcall=None;
                discard_close_error = matches!(frame.pending_iter_proto.take(),
                    Some(PendingIterProto::ReturnGetter { throwing: true, .. } | PendingIterProto::CloseMethod { throwing: true }));
            }
            if discard_close_error {
                let pc = self.frames.last().ok_or("missing iterator close caller")?.pc;
                self.step(pc);
                return Ok(());
            }

            let (pc, handlers) = {
                let f = self.frames.last().ok_or_else(|| self.uncaught_err(&v))?;
                (f.pc, f.handlers.clone())
            };
            if let Some(plan) = exceptions::plan_unwind(&handlers, pc, Completion::Throw) {
                let frame = self.frames.last_mut().ok_or("empty frame stack")?;
                frame.pc = plan.target_pc;
                frame.pending = Some(v.clone());
                // Record the completion kind for ops that consult it while
                // the handler block runs (e.g. `iterator_close` discards a
                // close error when the original completion was a throw).
                // `resume_pc: None` keeps the `Throw` arm's pending-resume
                // check from matching, so the block's trailing `Throw`
                // rethrows through here exactly as before.
                self.set_pending_top(PendingUnwind {
                    completion: Completion::Throw,
                    value: Some(v),
                    resume_pc: None,
                    target: None,
                });
                return Ok(());
            }
            // No handler in this frame: pop and propagate to the caller, whose
            // PC is the call site (protected by the caller's own handlers).
            let popped = self.frames.pop().ok_or("empty frame stack")?;
            self.sync_pending();
            // A generator body that throws out is completed (spec §25.2):
            // drop its snapshot so a later `next()` answers `{done: true}`.
            if let Some(gen_obj) = popped.gen_obj.as_ref() {
                if let Ok(id) = crate::vm::ops_async::generator_object_id(gen_obj) {
                    self.suspended_gens.remove(&id);
                }
            }
            if let Some(gen) = popped.gen_obj.clone().filter(|_| module.functions.get(popped.func as usize).is_some_and(|f|crate::vm::ops_async::is_async_name(&f.name) && crate::vm::ops_async::is_generator_name(&f.name))) {
                return self.async_gen_finish_request(&gen, true, v, true);
            }
            if popped.is_gen_resume {
                // The body was resumed by `next()`/`throw()`: the exception
                // must surface at THAT call site, not inside the caller's
                // (parked) handler table. Remember the value and let the
                // resume loop raise it once the frame stack is back to the
                // caller.
                self.gen_escape = Some(v);
                return Err("«gen-escape»".into());
            }
            if let Some(RetPromise::AsyncResume(target)) = &popped.ret_promise {
                return self.vm_reject_resolution(target.clone(), v);
            }
            if matches!(popped.ret_promise,Some(RetPromise::AwaitConstructor(_))) {
                // Await's own PromiseResolve throws synchronously on a
                // constructor getter failure, not via a rejected adapter.
                continue;
            }
            if matches!(popped.ret_promise,Some(RetPromise::AsyncFromSyncConstructor(_))) {
                let result=self.make_rejected_promise(v)?;
                return self.finish_call(module,result);
            }
            if let Some(RetPromise::ThenGetter { target, deliver, .. }) = &popped.ret_promise {
                self.vm_reject_resolution(target.clone(), v)?;
                return match deliver {
                    Some(result) => self.finish_call(module, result.clone()),
                    None => Ok(()),
                };
            }
            // AsyncFunctionStart rejects its result promise when the body
            // completes abruptly. Do not propagate the throw into the
            // synchronous caller's handler table. Generator requests need
            // their own suspension protocol and are deliberately excluded.
            if ( !self.frames.is_empty() || self.active_promise_job.is_some())
                && module.functions.get(popped.func as usize).is_some_and(|func| {
                    crate::vm::ops_async::is_async_name(&func.name)
                        && !crate::vm::ops_async::is_generator_name(&func.name)
                })
            {
                let promise = self.make_rejected_promise(v)?;
                if let Some(RetPromise::Combinator { cell, stage }) = &popped.ret_promise {
                    let outcome=self.vm_combine_resume(module,cell.clone(),*stage,promise)?;
                    return self.finish_combinator_call(module,outcome);
                }
                let promise = match popped.ret_promise {
                    Some(rp) => self.vm_finish_promise_reaction(rp, promise)?,
                    None => promise,
                };
                return self.finish_call(module, promise);
            }
            if let Some(RetPromise::Combinator { cell, stage }) = &popped.ret_promise {
                let outcome=self.vm_combine_abrupt(module,cell.clone(),*stage,v)?;
                return self.finish_combinator_call(module,outcome);
            }
            if let Some(RetPromise::Executor(cell)) = &popped.ret_promise {
                let promise = self.vm_finish_promise_executor(cell.clone(), Some(v))?;
                return self.finish_call(module, promise);
            }
            if popped.ret_promise.is_some() {
                // ReactionJob turns a handler's abrupt completion into a
                // rejection of the derived promise, not a caller exception.
                let promise = self.make_rejected_promise(v)?;
                return self.finish_call(module, promise);
            }
            if self.frames.is_empty() && self.active_promise_job.is_some() {
                return self.vm_complete_promise_job(true, v);
            }
            if self.frames.is_empty() {
                // Remember the thrown value so an `eval` frame's abrupt
                // completion can be re-thrown in its caller (see `Eval`).
                self.uncaught = Some(v.clone());
                return Err(self.uncaught_err(&v));
            }
            let _ = module;
        }
    }

    /// Format an uncaught thrown value the way the reference interpreter's
    /// `uncaught_err` does (`reference/interpreter.rs:6084`), so the host
    /// harness (eshost / node) recognises the error type:
    ///
    /// - error objects (an error-constructor shape, or a prototype whose
    ///   shape is `<Kind>Prototype`) render as `"Name: message"` — the same
    ///   text `Error.prototype.toString` gives, read by field NAME so a
    ///   subclass instance, a reassigned `name`, or a non-string `message`
    ///   all render like node;
    /// - any other object renders as `"Error: uncaught exception"`;
    /// - a primitive renders as `"Error: Uncaught {v:?}"`.
    ///
    /// Only the FORMAT of the diagnostic changes — never which value is
    /// thrown, and never whether a program errors.
    pub fn uncaught_global_constructor(&self)->Option<String>{
        let Value::Object(obj)=self.uncaught.as_ref()? else{return None;};
        let Value::Object(global)=self.global_env.as_ref()? else{return None;};
        let own=|o:ObjectRef,key:&str|->Option<Value>{
            let h=crate::vm::helpers::heap_get(&self.heap,o).ok()?;
            let shape=self.heap.get_shape(h.shape_id)?;
            let i=shape.field_names.iter().position(|n|n==key)?;
            h.fields.get(i).cloned()
        };
        // Reject own constructor shadowing, accessor-only matches and
        // arbitrary name strings; the actual prototype's constructor must
        // be a verified closure and the same realm's global binding.
        if own(*obj,"constructor").is_some(){return None;}
        let proto=crate::vm::helpers::proto_of(crate::vm::helpers::heap_get(&self.heap,*obj).ok()?)?;
        let Value::Object(ctor)=own(proto,"constructor")? else{return None;};
        if !crate::vm::helpers::is_closure(&self.heap,ctor){return None;}
        let Value::Int(fid)=own(ctor,"fid")? else{return None;};
        let function=self.module.as_ref()?.functions.get(usize::try_from(fid).ok()?)?;
        let name=crate::vm::helpers::display_fn_name(&function.name);
        if name.is_empty()||!name.bytes().all(|b|b.is_ascii_alphanumeric()||b==b'_'||b==b'$'){return None;}
        if own(*global,name)!=Some(Value::Object(ctor))||own(ctor,"prototype")!=Some(Value::Object(proto)){return None;}
        Some(name.to_owned())
    }

    pub(crate) fn uncaught_err(&self, v: &Value) -> String {
        if let Value::Object(o) = v {
            if let Some(kind) = self.error_kind_of(*o) {
                // `Error.prototype.toString` semantics: `name` falls back
                // to the constructor kind when no own or inherited `name`
                // field is a string, so a `TypeError` never degrades to a
                // bare `Error`.
                let name = match self.error_field(*o, "name") {
                    Some(Value::String(s)) => s,
                    _ => kind,
                };
                let msg = match self.error_field(*o, "message") {
                    Some(Value::String(s)) => s,
                    Some(Value::Undefined) | None => String::new(),
                    Some(other) => format!("{other:?}"),
                };
                // The colon is ALWAYS present, even for an empty message:
                // the host harness (eshost) classifies a failure by type
                // from a `name: msg` regex, so `new TypeError()` must render
                // `TypeError: ` and not a bare `TypeError`. The reference
                // interpreter's `uncaught_err` formats the same way.
                return format!("{name}: {msg}");
            }
            return "Error: uncaught exception".to_string();
        }
        format!("Error: Uncaught {v:?}")
    }

    /// The error-constructor kind behind `obj`, or `None` when it is not an
    /// error object.
    ///
    /// The instance's own shape name carries the kind only until a field is
    /// added: `shape_transition_add` renames it to `shape+<field>`, so
    /// `new TypeError('m')` followed by `e.name = 'X'` becomes `shape+name`
    /// and a shape-name-only test would misclassify a real error as a
    /// generic uncaught object. The prototype keeps the kind, so the chain
    /// is walked and a `<Kind>Prototype` shape name recovers it — the same
    /// classification the reference interpreter gets from the prototype's
    /// `constructor`.
    pub(crate) fn error_kind_of(&self, obj: ObjectRef) -> Option<String> {
        let mut cur = Some(obj);
        for _ in 0..32 {
            let c = cur?;
            let h = crate::vm::helpers::heap_get(&self.heap, c).ok()?;
            if let Some(sn) = crate::vm::helpers::shape_name_of(&self.heap, c) {
                if crate::vm::helpers::is_error_ctor(&sn) {
                    return Some(sn);
                }
                if let Some(kind) = sn.strip_suffix("Prototype") {
                    if crate::vm::helpers::is_error_ctor(kind) {
                        return Some(kind.to_string());
                    }
                }
            }
            cur = crate::vm::helpers::proto_of(&h);
        }
        None
    }

    /// Value rendering for string conversion (`"" + e`, `String(e)`, `print`):
    /// error objects render as `"Name: message"` (their `toString`), matching
    /// node; everything else uses the plain `render`.
    /// ToPrimitive for a primitive-wrapper object: `new String/Number/
    /// Boolean/Symbol/BigInt(x)`. OrdinaryToPrimitive with hint "default"
    /// would try `valueOf` (which answers the object itself for these
    /// shapes) and then `toString` (which answers the wrapped primitive),
    /// so the result is exactly the [[PrimitiveValue]] the wrapper stores.
    /// Anything that is not a wrapper is returned unchanged — a plain
    /// `Object` with a user `valueOf`/`toString` needs a real re-entrant
    /// call, which the numeric opcodes do not attempt (they refuse instead
    /// of guessing).
    #[inline]
    fn to_prim_wrapper(&self, v: Value) -> Value {
        crate::vm::helpers::wrapper_prim(Some(&self.heap), &v).unwrap_or(v)
    }

    #[inline]
    fn vm_bigint_bin(&mut self,op:crate::runtime::bigint::Binary,x:&Value,y:&Value)->Result<Option<Value>,String>{
        // The common primitive Number path performs no heap lookup or allocation.
        if !matches!(x,Value::Object(_))&&!matches!(y,Value::Object(_)){return Ok(None);}
        let x=self.to_prim_wrapper(x.clone());
        let y=self.to_prim_wrapper(y.clone());
        let a=crate::vm::helpers::bigint_value(&self.heap,&x);
        let b=crate::vm::helpers::bigint_value(&self.heap,&y);
        match(a,b){
            (None,None)=>Ok(None),
            (Some(a),Some(b))=>Ok(Some(self.vm_make_bigint(crate::runtime::bigint::binary(op,a,b)?.to_string()))),
            _=>Err("TypeError: Cannot mix BigInt and other types".into()),
        }
    }

    pub(crate) fn vm_make_bigint(&mut self,digits:String)->Value{
        let shape=self.heap.create_shape(
            "BigInt".into(),vec!["«digits»".into()],vec![],0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let o=self.heap.allocate(shape,1);
        self.heap.get_mut(o).fields[0]=Value::String(digits);
        Value::Object(o)
    }

    pub fn format_completion(&self,v:&Value)->String {
        fn show(heap:&Heap,v:&Value,depth:usize,nested:bool)->String{
            match v {
                Value::Undefined|Value::TdzSentinel=>"undefined".into(),
                Value::Null=>"null".into(),
                Value::Bool(b)=>b.to_string(),
                Value::Int(i)=>i.to_string(),
                Value::Float(n)|Value::Number(n)=>crate::backend::x86_64::format_f64_v8(*n),
                Value::String(s)=>if nested{format!("'{s}'")}else{s.clone()},
                Value::Utf16String(u)=>String::from_utf16_lossy(u),
                Value::Closure{..}=>"[Function (anonymous)]".into(),
                Value::BuiltinMethod{method,..}=>format!("function {method}() {{ [native code] }}"),
                Value::Symbol(id)=>{
                    for n in ["toPrimitive","iterator","toStringTag","hasInstance","isConcatSpreadable","species","match","replace","search","split","unscopables","asyncIterator","dispose","asyncDispose","matchAll"] {
                        if crate::vm::helpers::well_known_symbol(n)==Some(*id){return format!("Symbol(Symbol.{n})");}
                    }
                    "Symbol()".into()
                }
                Value::Object(o)=>{
                    let Ok(obj)=crate::vm::helpers::heap_get(heap,*o) else{return "<invalid object>".into()};
                    let Some(shape)=heap.get_shape(obj.shape_id) else{return "{}".into()};
                    if shape.name=="BigInt" {
                        if let Some(Value::String(d))=obj.fields.first(){return format!("{d}n");}
                    }
                    if shape.flags&0x10!=0{
                        if depth>2{return "[Array]".into();}
                        if obj.fields.is_empty(){return "[]".into();}
                        let fields=obj.fields.iter().map(|f|show(heap,f,depth+1,true)).collect::<Vec<_>>();
                        format!("[ {} ]",fields.join(", "))
                    }else{
                        if depth>2{return "[Object]".into();}
                        if shape.field_names.is_empty(){return "{}".into();}
                        let fields=shape.field_names.iter().zip(&obj.fields)
                            .map(|(k,f)|format!("{k}: {}",show(heap,f,depth+1,true))).collect::<Vec<_>>();
                        format!("{{ {} }}",fields.join(", "))
                    }
                }
            }
        }
        show(&self.heap,v,0,false)
    }

    pub(crate) fn render_val(&self, v: &Value) -> String {
        if let Some(s)=crate::vm::helpers::bigint_digits(&self.heap,v){return s.to_owned();}
        if let Value::Object(o) = v {
            // `error_kind_of` walks the prototype chain, so an error object
            // whose shape transitioned (`e.name = 'X'` renames the shape to
            // `shape+name`) still renders as `"Name: message"` like node
            // instead of degrading to `"[object Object]"`.
            if let Some(kind) = self.error_kind_of(*o) {
                // `Error.prototype.toString`: "Name: message" with both
                // halves resolved through the prototype chain.
                return self.error_to_string(*o, &kind).unwrap_or(kind);
            }
        }
        crate::vm::helpers::render(v)
    }

    /// Keep `pending_stack` parallel to `frames`. Frames are also pushed by
    /// `ops_calls::prepare_call`, which does not touch the pending stack, so
    /// it is synced lazily here (pad with `None` on push, truncate on pop).
    pub(crate) fn async_close_context(&self, key: &str) -> Value {
        let pending=self.pending_stack.last().and_then(|p|p.as_ref());
        if key=="«async-close-target»" {
            return pending.and_then(|p|p.target).map(|b|Value::Number(b as f64)).unwrap_or(Value::Undefined);
        }
        Value::Int(match pending.map(|p|p.completion) {
            Some(Completion::Throw)=>1,
            Some(Completion::Break|Completion::Continue)=>2,
            _=>0,
        })
    }

    fn sync_pending(&mut self) {
        while self.pending_stack.len() < self.frames.len() {
            self.pending_stack.push(None);
        }
        self.pending_stack.truncate(self.frames.len());
    }

    fn set_pending_top(&mut self, p: PendingUnwind) {
        self.sync_pending();
        if let Some(slot) = self.pending_stack.last_mut() {
            *slot = Some(p);
        }
    }

    /// If the top frame has a suspended completion whose resume point is
    /// `pc` (the trailing `Throw` of the finally block it is running), take
    /// and return it.
    fn take_pending_resume_at(&mut self, pc: Pc) -> Option<PendingUnwind> {
        self.sync_pending();
        let hit = matches!(self.pending_stack.last(), Some(Some(p)) if p.resume_pc == Some(pc));
        if hit {
            match self.pending_stack.last_mut() {
                Some(slot) => slot.take(),
                None => None,
            }
        } else {
            None
        }
    }

    /// A return completion with value `v` at the current PC. If a finally
    /// handler covers the PC, enter the innermost one and suspend the return
    /// there (the block's entry `Catch` binds `pending`); when that block
    /// finishes, the suspended return resumes outward (see the `Throw`
    /// arm). Otherwise pop the frame and deliver `v` to the caller.
    fn return_completion(&mut self, module: &BytecodeModule, v: Value) -> Result<(), String> {
        self.completion_transfer(module, Completion::Return, Some(v), None)
    }

    /// Generic abrupt-completion transfer at the current PC (spec §1.8):
    /// `return`/`break`/`continue` all run covering *finally* blocks
    /// inner-to-outer before their final action; catch blocks never run for
    /// them. If the innermost covering handler is a finally, enter it and
    /// suspend the completion (`pending_stack`); its trailing `Throw`
    /// resumes via the `Throw` arm, which calls back here at the new PC so
    /// the next outer finally runs. When no finally covers the PC:
    /// - `Return` pops the frame and delivers the value to the caller;
    /// - `Break`/`Continue` jump to `target` (the lowerer-resolved label).
    fn completion_transfer(
        &mut self,
        module: &BytecodeModule,
        completion: Completion,
        value: Option<Value>,
        target: Option<BlockId>,
    ) -> Result<(), String> {
        let (func_idx, pc, handlers) = {
            let f = self.frames.last().ok_or("empty frame stack")?;
            (f.func, f.pc, f.handlers.clone())
        };
        if let Some(plan) = exceptions::plan_unwind(&handlers, pc, completion) {
            if let Some(func) = module.functions.get(func_idx as usize) {
                if let Some((fe_pc, resume_pc)) = innermost_finally(func, &handlers, &plan) {
                    let frame = self.frames.last_mut().ok_or("empty frame stack")?;
                    // The finally block's entry `Catch` binds `pending`; for
                    // break/continue there is no value, so bind a placeholder
                    // (the resume path uses `pending_stack`, not this slot).
                    frame.pending = Some(value.clone().unwrap_or(Value::Undefined));
                    frame.pc = fe_pc;
                    self.set_pending_top(PendingUnwind {
                        completion,
                        value,
                        resume_pc,
                        target,
                    });
                    return Ok(());
                }
            }
        }
        // No finally covers this PC: the completion takes its final action
        // now. Clear any suspended completion on this frame (e.g. a finally
        // body that ended with its own abrupt completion overrides it).
        self.sync_pending();
        if let Some(slot) = self.pending_stack.last_mut() {
            *slot = None;
        }
        match completion {
            Completion::Return => self.pop_return(module, value.unwrap_or(Value::Undefined)),
            Completion::Break => {
                let t = target.ok_or("break completion without a target block")?;
                self.jump(t);
                Ok(())
            }
            Completion::Continue => {
                let t = target.ok_or("continue completion without a target block")?;
                self.jump(t);
                Ok(())
            }
            _ => Err(format!("completion_transfer: unsupported completion {completion:?}")),
        }
    }

    /// Pop the top frame and deliver the return value `v` to the caller's
    /// call site (or finish the run when the entry frame returns).
    fn pop_return(&mut self, module: &BytecodeModule, v: Value) -> Result<(), String> {
        let mut popped = self.frames.pop();
        self.sync_pending();
        // A frame pushed by `SuperCall` marks its caller super-initialized.
        let was_super_call = popped.as_ref().map(|f| f.is_super_ctor_call).unwrap_or(false);
        // Derived class constructor: returning from a derived ctor without
        // calling `super()` (and without returning an object) is a
        // ReferenceError (mirrors the reference interpreter's
        // `«super_initialized»` check in run_ctor_body). Checked on the RAW
        // return value, before the `ctor_this` substitution below.
        if let Some(f) = &popped {
            if let Some(class_v) = &f.ctor_class {
                if !f.super_initialized && !matches!(v, Value::Object(_)) {
                    let derived = match class_v {
                        Value::Object(co) => {
                            matches!(
                                crate::vm::helpers::heap_get(&self.heap, *co)
                                    .ok()
                                    .and_then(|h| h.fields.get(2).cloned()),
                                Some(sv) if !matches!(sv, Value::Undefined | Value::Null)
                            )
                        }
                        _ => false,
                    };
                    if derived {
                        return Err(
                            "ReferenceError: Must call super constructor in derived class before returning from derived constructor"
                                .into(),
                        );
                    }
                }
            }
        }
        // `New`: a constructor returning a non-object yields the
        // freshly allocated `this` instead.
        let mut v = match &popped {
            Some(f) if f.ctor_this.is_some() && !matches!(v, Value::Object(_)) => {
                f.ctor_this.clone().unwrap()
            }
            _ => v,
        };
        // BindThisValue uses the actual object returned by Construct,
        // not necessarily the initially allocated instance. In particular
        // a superclass may return an exotic object (e.g. a namespace).
        if was_super_call {
            if let Some(caller)=self.frames.last_mut(){
                if caller.ctor_class.is_some(){
                    caller.super_initialized=true;
                    caller.this_val=v.clone();
                    caller.ctor_this=Some(v.clone());
                    if let Some(Value::Object(env))=caller.env.as_ref(){
                        let env=*env;
                        if let Some(slot)=self.heap.get_shape(crate::vm::helpers::heap_get(&self.heap,env)?.shape_id)
                            .and_then(|shape|shape.field_names.iter().position(|n|n=="«this»")){
                            heap_get_mut(&mut self.heap,env)?.fields[slot]=v.clone();
                        }
                    }
                }
            }
        }
        if let Some(RetPromise::AsyncResume(target)) =
            popped.as_ref().and_then(|f| f.ret_promise.clone())
        {
            return self.vm_resolve_async_return(target, v);
        }
        // Generator/async call results: a generator function call answers a
        // Generator object, an async function call a fulfilled Promise. The
        // flags travel as the parser's `«gen»`/`«async»` name markers on the
        // BytecodeFunction name.
        //
        // Sync generators use TRUE suspension (spec §25.2): the Generator
        // object was materialised at the first `Yield` and the frame is
        // frozen in `suspended_gens`, so a return here is either the resumed
        // body completing (park as done — the caller of `next()` is still
        // parked at its call site) or a body that never yielded (deliver the
        // object). Async generators keep the eager model: their `next()`
        // answers a promise, so there is nothing to suspend into.
        if let Some(f) = popped.as_mut() {
            if let Some(func) = module.functions.get(f.func as usize) {
                if crate::vm::ops_async::is_generator_name(&func.name)
                    && crate::vm::ops_async::is_async_name(&func.name)
                {
                    let gen = f.gen_obj.clone().ok_or("async generator returned before parking")?;
                    return self.async_gen_finish_request(&gen, false, v, true);
                } else if crate::vm::ops_async::is_generator_name(&func.name) {
                    match f.gen_obj.clone() {
                        Some(gen_obj) => {
                            // The object exists: record the return value in
                            // its «ret» field (what a later `next()` answers
                            // once the queue is drained).
                            self.gen_set_ret(&gen_obj, v.clone())?;
                            if self.gen_run
                                == crate::vm::ops_async::generator_object_id(&gen_obj).ok()
                            {
                                // Resumed body ran to completion: stop the
                                // resume loop without touching the caller.
                                self.gen_parked = true;
                                return Ok(());
                            }
                            v = gen_obj;
                        }
                        None => {
                            let yields = std::mem::take(&mut f.yields);
                            v = self.make_generator_object(yields, v)?;
                        }
                    }
                } else if crate::vm::ops_async::is_async_name(&func.name) {
                    v = self.vm_adopt_promise_result(v)?;
                }
            }
        }
        if let Some(RetPromise::AwaitConstructor(original))=popped.as_ref().and_then(|f|f.ret_promise.clone()) {
            return match self.vm_await_after_constructor(original,v)? {
                Some(source)=>self.finish_call(module,source),
                None=>Ok(()),
            };
        }
        if let Some(RetPromise::AsyncFromSyncConstructor(original))=popped.as_ref().and_then(|f|f.ret_promise.clone()) {
            let outcome=self.async_from_sync_after_constructor(original,v)?;
            return self.finish_combinator_call(module,outcome);
        }
        if let Some(RetPromise::ThenGetter { target, receiver, restore, deliver }) =
            popped.as_ref().and_then(|f| f.ret_promise.clone())
        {
            self.vm_finish_then_get(target, receiver, restore, v)?;
            return match deliver {
                Some(result) => self.finish_call(module, result),
                None => Ok(()),
            };
        }
        if let Some(RetPromise::Combinator { cell, stage }) =
            popped.as_ref().and_then(|f| f.ret_promise.clone())
        {
            let outcome=self.vm_combine_resume(module,cell,stage,v)?;
            return self.finish_combinator_call(module,outcome);
        }
        // A reaction frame pushed by Promise.then/catch/finally: its return
        // value becomes the promise delivered to the call site.
        if let Some(rp) = popped.as_ref().and_then(|f| f.ret_promise.clone()) {
            v = self.vm_finish_promise_reaction(rp, v)?;
        }
        // A pending chained method call (getter → callee) lives on the caller
        // frame; take it before borrowing the frame again below.
        self.finish_call(module, v)
    }

    // ------------------------------------------------------------------
    // Generator suspension (spec §25.2): a sync generator body parks at
    // every `yield` instead of running to completion. The frame is frozen
    // in `suspended_gens` keyed by the Generator object it produces, and
    // `next(v)`/`throw(e)` restore it — so the value a `yield` expression
    // evaluates to, the interleaving of side effects, and code after a
    // `yield` all match the spec.
    // ------------------------------------------------------------------

    /// `super.m(...)` in a STATIC member body: the caller supplies the home
    /// object (`GetProto(class)`) because `vm_super_method_call` hardcodes the
    /// instance rule (`GetProto(class.prototype)`), which cannot see a static
    /// superclass method. Everything else matches it: `[[Get]]` the method off
    /// the home object, then call it with the current `this` (the class, for a
    /// static member). Returns `true` when a frame was pushed.
    pub(crate) fn vm_super_method_call_home(
        &mut self,
        module: &BytecodeModule,
        dst: Reg,
        home: Value,
        key: Value,
        argv: Vec<Value>,
    ) -> Result<bool, String> {
        let callee = self.vm_get_prop(home, key)?;
        let this_val = self
            .frames
            .last()
            .ok_or("empty frame stack")?
            .this_val
            .clone();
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

    /// `yield rd, rv` — the interpreter entry point for the `Yield` opcode.
    /// Async generators keep the eager model (their `next()` answers a
    /// promise, so there is nothing to suspend into); sync generators park
    /// for real.
    pub(crate) fn vm_yield_instr(
        &mut self,
        module: &BytecodeModule,
        pc: Pc,
        dst: Reg,
        value: Value,
    ) -> Result<(), String> {
        if !self.in_generator_body(module)? {
            return Err("yield outside a generator body".into());
        }
        let is_async = crate::vm::ops_async::top_frame_is_async_generator(self, module)?;
        if is_async {
            self.sync_pending();
            let mut frame = self.frames.pop().ok_or("missing async generator frame")?;
            let pending = self.pending_stack.pop().flatten();
            let gen = frame.gen_obj.clone().ok_or("missing async generator")?;
            let id = crate::vm::ops_async::generator_object_id(&gen)?;
            frame.pc = Pc::new(pc.block, pc.offset + 1);
            self.suspended_gens.insert(id, SuspendedGen { frame, yield_dst:dst, pending });
            return self.async_gen_finish_request(&gen, false, value, false);
        }
        self.gen_yield_suspend(module, pc, dst, value)
    }

    /// Park a just-called plain sync-generator body before it runs any code
    /// (spec §25.2 `GeneratorStart`: `g()` answers a Generator object and
    /// runs nothing). Returns `true` when a frame was parked, so the driving
    /// loop must re-examine the restored caller frame instead of stepping.
    ///
    /// Every loop that drives `step_instr` must consult this: a generator
    /// called from inside an already-resumed body (`yield* g()`, or a plain
    /// `g()` inside a generator) is started by `run_gen_body`, not `exec`,
    /// and without the hook there its body would run eagerly up to the first
    /// `yield` — consuming the first `next(undefined)` and mis-aligning every
    /// value the caller later forwards.
    #[inline]
    fn park_gen_start_if_needed(&mut self) -> Result<bool, String> {
        let Some(frame) = self.frames.last() else {
            return Ok(false);
        };
        if !frame.gen_start {
            return Ok(false);
        }
        let pc = frame.pc;
        let module = self
            .module
            .clone()
            .ok_or_else(|| "interpreter: no module installed".to_string())?;
        // Park only at the end of the parameter prologue: the lowerer emits
        // `gen_param_bound` there (spec §25.2 + §10.2.3 — parameters,
        // including destructuring/defaults, bind at CALL time, before the
        // Generator object exists). Until the marker is reached the prologue
        // runs eagerly, so `g([1,2,3])` on a generator whose array pattern
        // needs a deleted `Array.prototype[Symbol.iterator]` throws at the
        // call site, exactly like node. A generator without such params has
        // the marker as its first body instruction, so the body still runs
        // no code before the first `next()`.
        let at_bound = match module
            .functions
            .get(frame.func as usize)
            .and_then(|f| f.instr_at(pc))
        {
            Some(Instr::GenParamBound) => true,
            _ => false,
        };
        if !at_bound {
            return Ok(false);
        }
        self.gen_park_start(&module, pc)?;
        Ok(true)
    }

    /// Park a just-called sync generator body at its parameter-prologue
    /// boundary (spec §25.2: `g()` answers a Generator object and runs no
    /// body code). The frame is frozen just past the `gen_param_bound`
    /// marker with the "start" sentinel as its yield destination, so the
    /// first `next()` binds no value and resumes after the prologue (whose
    /// registers — the bound parameters — are already in place).
    fn gen_park_start(&mut self, module: &BytecodeModule, bound_pc: Pc) -> Result<(), String> {
        let gen_obj = if crate::vm::ops_async::top_frame_is_async_generator(self,module)? {
            self.make_async_generator_object(Vec::new(), Value::String("idle".into()))?
        } else { self.make_generator_object(Vec::new(), Value::Undefined)? };
        self.sync_pending();
        let mut frame = self.frames.pop().ok_or("empty frame stack")?;
        let pending = self.pending_stack.pop().flatten();
        let combine = if matches!(frame.ret_promise,Some(RetPromise::Combinator{..})){frame.ret_promise.take()}else{None};
        frame.gen_start = false;
        if module.functions.get(frame.func as usize).is_some_and(|f|crate::vm::ops_async::is_async_name(&f.name)) {
            let candidate=if let Some(f)=frame.self_closure.clone(){self.vm_get_prop(f,Value::String("prototype".into()))?}else{Value::Undefined};
            let proto=match candidate {Value::Object(o)=>o,_=>self.builtin_proto_for("AsyncGenerator")};
            if let Value::Object(o)=&gen_obj {crate::vm::helpers::set_proto_link(heap_get_mut(&mut self.heap,*o)?,Some(proto));}
        }
        frame.gen_obj = Some(gen_obj.clone());
        // Resume just past the marker: the prologue already ran.
        frame.pc = Pc::new(bound_pc.block, bound_pc.offset + 1);
        let id = crate::vm::ops_async::generator_object_id(&gen_obj)?;
        self.suspended_gens.insert(
            id,
            SuspendedGen {
                frame,
                yield_dst: GEN_START,
                pending,
            },
        );
        if let Some(RetPromise::Combinator {cell,stage})=combine{
            let outcome=self.vm_combine_resume(module,cell,stage,gen_obj)?;
            return self.finish_combinator_call(module,outcome);
        }
        self.finish_call(module, gen_obj)
    }

    fn vm_suspend_await(&mut self, module: &BytecodeModule, dst: Reg, source: Value) -> Result<(), String> {
        self.sync_pending();
        let mut frame = self.frames.pop().ok_or("await without frame")?;
        let pending = self.pending_stack.pop().flatten();
        let previous = frame.ret_promise.take();
        if let Some(gen) = frame.gen_obj.clone().filter(|_| module.functions.get(frame.func as usize).is_some_and(|f| crate::vm::ops_async::is_async_name(&f.name) && crate::vm::ops_async::is_generator_name(&f.name))) {
            let id = crate::vm::ops_async::generator_object_id(&gen)?;
            self.vm_queue_promise_job(PromiseJob { source, target:Value::Undefined, fulfill:Value::Undefined, reject:Value::Undefined, finally:false, adopt:false, thenable:false, restore:None, await_frame:Some(Box::new(SuspendedAsync {frame,pending,dst})) })?;
            if self.gen_run == Some(id) { self.gen_parked = true; }
            return Ok(());
        }
        if self.module_graph_stepping && self.frames.is_empty() && self.active_promise_job.is_none()
            && previous.is_none() && frame.self_closure.is_none(){
            if let Some(id)=self.active_module_unit{
                self.module_awaiting.insert(frame.func,id);
                return self.vm_queue_promise_job(PromiseJob{source,target:Value::Undefined,fulfill:Value::Undefined,
                    reject:Value::Undefined,finally:false,adopt:false,thenable:false,restore:None,
                    await_frame:Some(Box::new(SuspendedAsync{frame,pending,dst}))});
            }
        }
        if self.frames.is_empty() && self.active_promise_job.is_none()
            && frame.func == module.entry && frame.self_closure.is_none()
            && previous.is_none()
            && !module.functions.get(frame.func as usize).is_some_and(|f| crate::vm::ops_async::is_async_name(&f.name))
        {
            self.root_awaiting = true;
            return self.vm_queue_promise_job(PromiseJob {
                source, target: Value::Undefined, fulfill: Value::Undefined, reject: Value::Undefined,
                finally: false, adopt: false, thenable: false, restore: None,
                await_frame: Some(Box::new(SuspendedAsync { frame, pending, dst })),
            });
        }
        let (target, first) = match &previous {
            Some(RetPromise::AsyncResume(p)) => (p.clone(), false),
            _ => (self.vm_pending_promise()?, true),
        };
        frame.ret_promise = Some(RetPromise::AsyncResume(target.clone()));
        self.vm_queue_promise_job(PromiseJob {
            source, target: target.clone(), fulfill: Value::Undefined, reject: Value::Undefined,
            finally: false, adopt: false, thenable: false, restore: None,
            await_frame: Some(Box::new(SuspendedAsync { frame, pending, dst })),
        })?;
        if !first { return Ok(()); }
        // On first suspension only, hand the result Promise back through
        // the original call continuation. Later awaits never replay it.
        match previous {
            Some(RetPromise::Combinator { cell, stage }) => {
                let outcome=self.vm_combine_resume(module,cell,stage,target)?;
                self.finish_combinator_call(module,outcome)
            }
            Some(RetPromise::AwaitConstructor(original)) => {
                match self.vm_await_after_constructor(original,target)? {
                    Some(source)=>self.finish_call(module,source),
                    None=>Ok(()),
                }
            }
            Some(RetPromise::AsyncFromSyncConstructor(original)) => {
                let outcome=self.async_from_sync_after_constructor(original,target)?;
                self.finish_combinator_call(module,outcome)
            }
            Some(RetPromise::ThenGetter { target: p, receiver, restore, deliver }) => {
                self.vm_finish_then_get(p, receiver, restore, target)?;
                if let Some(result) = deliver { self.finish_call(module, result)?; }
                Ok(())
            }
            Some(rp) => {
                let result = self.vm_finish_promise_reaction(rp, target)?;
                self.finish_call(module, result)
            }
            None => self.finish_call(module, target),
        }
    }

    pub(crate) fn vm_resume_await(&mut self, module: &BytecodeModule, suspended: SuspendedAsync, rejected: bool, value: Value) -> Result<(), String> {
        if !self.frames.is_empty() || self.active_promise_job.is_some() {
            return Err("await resumed outside job checkpoint".into());
        }
        let SuspendedAsync { frame, pending, dst } = suspended;
        if frame.ret_promise.is_none() && frame.gen_obj.is_none() {
            if let Some(id)=self.module_awaiting.remove(&frame.func){
                if self.module_failed.contains_key(&id){return Ok(());}
                if !self.module_graph_stepping||self.active_module_unit.is_some(){return Err("invalid graph await resumption".into());}
                self.active_module_unit=Some(id);
                let arena=self.module.as_mut().ok_or("missing module arena")?;
                std::rc::Rc::make_mut(arena).entry=frame.func;
            }else{
                if !self.root_awaiting { return Err("missing entry await continuation".into()); }
                self.root_awaiting = false;
            }
        }
        let pc = frame.pc;
        self.frames.push(frame);
        self.pending_stack.push(pending);
        if rejected {
            self.unwind(module, value)
        } else {
            self.set_reg(dst, value)?;
            self.step(pc);
            Ok(())
        }
    }

    /// Park a sync generator body at a `yield`: materialise the Generator
    /// object on the first yield (so the caller's identity is stable),
    /// append the value to its queue, freeze the frame at the resume point,
    /// and hand the object to the call site that started — or resumed — the
    /// body.
    fn gen_yield_suspend(
        &mut self,
        module: &BytecodeModule,
        pc: Pc,
        dst: Reg,
        value: Value,
    ) -> Result<(), String> {
        let gen_obj = match self.frames.last().and_then(|f| f.gen_obj.clone()) {
            Some(v) => v,
            None => {
                let obj = self.make_generator_object(Vec::new(), Value::Undefined)?;
                let f = self.frames.last_mut().ok_or("empty frame stack")?;
                f.gen_obj = Some(obj.clone());
                obj
            }
        };
        self.gen_queue_push(&gen_obj, value)?;
        // Freeze the frame just after the `Yield` and pop it: `yield` is
        // lexically scoped to the generator, so this frame is the top one.
        // Save the frame's pending-stack slot alongside it: a `yield` inside
        // a finally/catch block parks with an abrupt completion suspended
        // there, and the slot must survive the park so the block's trailing
        // `Throw` resumes it on the next resume.
        self.sync_pending();
        let mut frame = self.frames.pop().ok_or("empty frame stack")?;
        let pending = self.pending_stack.pop().flatten();
        frame.pc = Pc::new(pc.block, pc.offset + 1);
        let id = crate::vm::ops_async::generator_object_id(&gen_obj)?;
        self.suspended_gens.insert(
            id,
            SuspendedGen {
                frame,
                yield_dst: dst,
                pending,
            },
        );
        if self.gen_run == Some(id) {
            // A body resumed by `next()` parked again: stop the resume loop
            // and leave the caller parked at its call site.
            self.gen_parked = true;
            return Ok(());
        }
        self.finish_call(module, gen_obj)
    }

    /// Run a generator body resumed by `next()`/`throw()` until it parks at
    /// a `Yield`, completes, or an exception escapes the generator frame.
    fn run_gen_body(&mut self) -> Result<(), String> {
        loop {
            if self.gen_parked {
                self.gen_parked = false;
                return Ok(());
            }
            // A generator called from inside this resumed body parks at its
            // own call site (spec §25.2) — `yield*` desugars to exactly that
            // call, and the inner body must still be waiting for its first
            // `next()` when the outer one asks for it.
            if self.park_gen_start_if_needed()? {
                continue;
            }
            match self.step_instr() {
                Ok(()) => {}
                Err(e) => {
                    if let Some((kind, msg)) = crate::vm::helpers::js_exception(&e) {
                        let module = self
                            .module
                            .clone()
                            .ok_or_else(|| "interpreter: no module installed".to_string())?;
                        let v = match self.vm_make_error(kind, msg) {
                            Ok(v) => v,
                            Err(_) => return Err(e),
                        };
                        self.unwind(&module, v)?;
                    } else {
                        return Err(e);
                    }
                }
            }
        }
    }

    /// Resume a suspended generator body with `value` bound to the parked
    /// `Yield`'s destination register (spec §25.2 `GeneratorResume`). A
    /// no-op when the generator has no live suspended body — never started,
    /// already completed, or an async generator on the eager model. Returns
    /// `Some(v)` when an exception escaped the body: the caller raises it at
    /// the `next()` call site.
    pub(crate) fn generator_is_running(&self, id: usize) -> bool {
        if self.gen_run == Some(id) { return true; }
        if self.gen_run.is_none() { return false; }
        // An outer generator can be executing while an inner generator
        // resumes. Look at all active frames, not just the innermost ID.
        self.frames.iter().any(|f| f.is_gen_resume && f.gen_obj.as_ref()
            .and_then(|g| crate::vm::ops_async::generator_object_id(g).ok()) == Some(id))
    }

    pub(crate) fn resume_generator(
        &mut self,
        gen: &Value,
        value: Value,
    ) -> Result<Option<Value>, String> {
        let id = match crate::vm::ops_async::generator_object_id(gen) {
            Ok(id) => id,
            Err(_) => return Ok(None),
        };
        if self.generator_is_running(id) {
            // Re-entrant `next()` while the body is executing (spec §25.2:
            // GeneratorResume on an executing generator is a TypeError).
            return Err("TypeError: Generator is already running".into());
        }
        if !self.suspended_gens.contains_key(&id) {
            return Ok(None);
        }
        let mut s = self
            .suspended_gens
            .remove(&id)
            .ok_or("suspended generator vanished")?;
        // The "start" sentinel means the body has not run yet: `next(v)` binds
        // nothing (spec §25.2 `GeneratorStart`).
        if s.yield_dst != GEN_START {
            if let Some(r) = s.frame.regs.get_mut(s.yield_dst as usize) {
                *r = value.clone();
            }
        }
        s.frame.is_gen_resume = true;
        self.frames.push(s.frame);
        self.sync_pending();
        // Restore the completion that was suspended when the body parked
        // (e.g. a return waiting on a finally block containing the `yield`).
        if let Some(p) = s.pending.take() {
            self.set_pending_top(p);
        }
        let outer = self.gen_run.replace(id);
        let r = self.run_gen_body();
        self.gen_run = outer;
        self.finish_gen_resume(r)
    }

    /// Throw `e` into a suspended generator body at the parked `Yield`
    /// (spec §25.2 `GeneratorResumeAbrupt`): the exception is raised through
    /// the body's own handler table, so a `try`/`catch` inside the generator
    /// sees it, and an exception that escapes the body is returned as
    /// `Some(v)` for the caller to raise at the `throw()` call site.
    pub(crate) fn throw_into_generator(
        &mut self,
        gen: &Value,
        e: Value,
    ) -> Result<Option<Value>, String> {
        let id = match crate::vm::ops_async::generator_object_id(gen) {
            Ok(id) => id,
            Err(_) => return Ok(None),
        };
        if self.generator_is_running(id) {
            // Re-entrant `throw()` while the body is executing (spec §25.2:
            // GeneratorResumeAbrupt on an executing generator is a TypeError).
            return Err("TypeError: Generator is already running".into());
        }
        if !self.suspended_gens.contains_key(&id) {
            return Ok(None);
        }
        let mut s = self
            .suspended_gens
            .remove(&id)
            .ok_or("suspended generator vanished")?;
        if s.yield_dst == GEN_START {
            // suspendedStart: the body never runs — the throw propagates
            // directly and the generator is completed (spec §25.2
            // GeneratorResumeAbrupt).
            drop(s);
            return Ok(Some(e));
        }
        s.frame.is_gen_resume = true;
        self.frames.push(s.frame);
        self.sync_pending();
        // Restore the completion that was suspended when the body parked
        // (e.g. a return waiting on a finally block containing the `yield`).
        if let Some(p) = s.pending.take() {
            self.set_pending_top(p);
        }
        let outer = self.gen_run.replace(id);
        let module = self
            .module
            .clone()
            .ok_or_else(|| "interpreter: no module installed".to_string())?;
        let mut r = self.unwind(&module, e);
        if r.is_ok() {
            r = self.run_gen_body();
        }
        self.gen_run = outer;
        self.finish_gen_resume(r)
    }

    /// Resume a suspended generator body with a RETURN completion carrying
    /// `v` — what `%GeneratorPrototype%.return(v)` does (spec §25.2
    /// `GeneratorResumeAbrupt` with a return completion): covering finally
    /// blocks run (the return is suspended in `pending_stack` and resumed by
    /// the finally's trailing `Throw`), a `yield` inside a finally re-parks
    /// the body (the caller answers that yield with `done: false`), and a
    /// body that completes records `v` in the Generator's «ret» field.
    /// Returns `Some(v)` when an exception escaped the body, for the caller
    /// to raise at the `return()` call site; `None` when there is no live
    /// suspended body or the body parked/completed normally.
    pub(crate) fn return_into_generator(
        &mut self,
        gen: &Value,
        v: Value,
    ) -> Result<Option<Value>, String> {
        let id = match crate::vm::ops_async::generator_object_id(gen) {
            Ok(id) => id,
            Err(_) => return Ok(None),
        };
        if self.generator_is_running(id) {
            // Re-entrant `return()` while the body is executing (spec §25.2:
            // GeneratorResumeAbrupt on an executing generator is a TypeError).
            return Err("TypeError: Generator is already running".into());
        }
        if !self.suspended_gens.contains_key(&id) {
            return Ok(None);
        }
        let mut s = self
            .suspended_gens
            .remove(&id)
            .ok_or("suspended generator vanished")?;
        if s.yield_dst == GEN_START {
            // suspendedStart: complete without running the body; «ret» = v
            // so the answer is {value: v, done: true} (spec §25.2).
            drop(s);
            self.gen_set_ret(gen, v)?;
            return Ok(None);
        }
        s.frame.is_gen_resume = true;
        self.frames.push(s.frame);
        self.sync_pending();
        // Restore the completion that was suspended when the body parked
        // (e.g. a return waiting on a finally block containing the `yield`).
        if let Some(p) = s.pending.take() {
            self.set_pending_top(p);
        }
        let outer = self.gen_run.replace(id);
        let module = self
            .module
            .clone()
            .ok_or_else(|| "interpreter: no module installed".to_string())?;
        // A return completion at the parked `Yield`: run covering finally
        // blocks (suspended via `pending_stack`), then complete the body.
        let mut r = self.completion_transfer(&module, Completion::Return, Some(v), None);
        if r.is_ok() {
            r = self.run_gen_body();
        }
        self.gen_run = outer;
        self.finish_gen_resume(r)
    }

    /// Shared tail of a generator resume: an exception that escaped the body is
    /// handed back as `Some(v)` for the caller to raise at the resume call
    /// site, so the caller's own handlers apply (and a generator body that
    /// resumed this one propagates it further). `None` when the body parked
    /// or completed normally.
    fn finish_gen_resume(&mut self, r: Result<(), String>) -> Result<Option<Value>, String> {
        match r {
            Ok(()) => Ok(None),
            Err(e) if e == "«gen-escape»" => {
                let v = self
                    .gen_escape
                    .take()
                    .ok_or("interpreter: gen-escape without a value")?;
                Ok(Some(v))
            }
            Err(e) => Err(e),
        }
    }

    // AsyncGenerator requests are ordinary heap records, so parked frames,
    // Promise jobs and request values participate in existing GC tracing.
    fn async_gen_queue(&self, gen: &Value) -> Result<(ObjectRef, String), String> {
        let Value::Object(o) = gen else { return Err("TypeError: invalid async generator".into()); };
        let h = crate::vm::helpers::heap_get(&self.heap,*o)?;
        let (Some(Value::Object(q)),Some(Value::String(state))) = (h.fields.first(),h.fields.get(1)) else { return Err("invalid async generator state".into()); };
        Ok((*q,state.clone()))
    }

    fn async_gen_state(&mut self, gen: &Value, state: &str) -> Result<(),String> {
        let Value::Object(o) = gen else { return Err("invalid async generator".into()); };
        heap_get_mut(&mut self.heap,*o)?.fields[1] = Value::String(state.into());
        Ok(())
    }

    pub(crate) fn async_gen_request(&mut self, gen: Value, kind: &str, value: Value) -> Result<Value,String> {
        let (q,_) = self.async_gen_queue(&gen)?;
        let target = self.vm_pending_promise()?;
        let request = self.make_array_value(vec![Value::String(kind.into()),value,target.clone()]);
        heap_get_mut(&mut self.heap,q)?.fields.push(request);
        self.async_gen_drive(&gen)?;
        Ok(target)
    }

    fn async_gen_cursor(&self, gen: &Value) -> Result<usize,String> {
        let Value::Object(o)=gen else {return Err("invalid async generator".into());};
        match crate::vm::helpers::heap_get(&self.heap,*o)?.fields.get(2) {
            Some(Value::Number(n))=>Ok(*n as usize),
            _=>Err("invalid async generator request cursor".into()),
        }
    }

    fn async_gen_head(&self, gen: &Value, q: ObjectRef) -> Result<Option<(String,Value,Value)>,String> {
        let pos=self.async_gen_cursor(gen)?;
        let h = crate::vm::helpers::heap_get(&self.heap,q)?;
        let Some(Value::Object(r)) = h.fields.get(pos) else { return Ok(None); };
        let fields = &crate::vm::helpers::heap_get(&self.heap,*r)?.fields;
        match fields.as_slice() {
            [Value::String(kind),value,target] => Ok(Some((kind.clone(),value.clone(),target.clone()))),
            _ => Err("invalid async generator request".into()),
        }
    }

    fn async_gen_settle_head(&mut self, gen:&Value, rejected:bool, value:Value, done:bool) -> Result<(),String> {
        let (q,_) = self.async_gen_queue(gen)?;
        let (_,_,target) = self.async_gen_head(gen,q)?.ok_or("missing async generator request")?;
        let pos=self.async_gen_cursor(gen)?;
        let next={
            let queue=&mut heap_get_mut(&mut self.heap,q)?.fields;
            // Drop the consumed request immediately, including its promise
            // capability and value. Compact only after a substantial prefix
            // is consumed, giving amortized O(1) dequeue with bounded slack.
            queue[pos]=Value::Undefined;
            let next=pos+1;
            if next==queue.len() {queue.clear();0}
            else if next>=64 && next>=queue.len()-next {queue.drain(..next);0}
            else {next}
        };
        let Value::Object(o)=gen else{unreachable!()};
        heap_get_mut(&mut self.heap,*o)?.fields[2]=Value::Number(next as f64);
        self.async_gen_state(gen,if done {"closed"} else {"idle"})?;
        let answer = if rejected {value} else {self.make_iter_result(value,done)?};
        self.vm_settle_job_promise(target,rejected,answer)
    }

    fn async_gen_finish_request(&mut self, gen:&Value, rejected:bool, value:Value, done:bool) -> Result<(),String> {
        self.async_gen_settle_head(gen,rejected,value,done)?;
        let id = crate::vm::ops_async::generator_object_id(gen)?;
        if self.gen_run == Some(id) { self.gen_parked = true; Ok(()) }
        else { self.async_gen_drive(gen) }
    }

    fn async_gen_drive(&mut self, gen:&Value) -> Result<(),String> {
        loop {
            let (q,state) = self.async_gen_queue(gen)?;
            if !matches!(state.as_str(),"idle"|"closed") { return Ok(()); }
            let Some((kind,value,_)) = self.async_gen_head(gen,q)? else { return Ok(()); };
            if kind == "return" {
                self.async_gen_state(gen,if state=="closed" {"return-closed"} else {"return-idle"})?;
                // Queue AwaitReturn; resolution of foreign thenables may
                // itself invoke guest code and must run at a job checkpoint.
                return self.async_gen_schedule_return(gen.clone(),value);
            }
            if state=="closed" {
                self.async_gen_settle_head(gen,kind=="throw",if kind=="throw" {value} else {Value::Undefined},true)?;
                continue;
            }
            self.async_gen_resume_request(gen,&kind,value)?;
        }
    }

    fn async_gen_resume_request(&mut self,gen:&Value,kind:&str,value:Value) -> Result<(),String> {
        let id = crate::vm::ops_async::generator_object_id(gen)?;
        let mut s = self.suspended_gens.remove(&id).ok_or("missing suspended async generator")?;
        if s.yield_dst==GEN_START && kind!="next" {
            return self.async_gen_settle_head(gen,kind=="throw",value,true);
        }
        self.async_gen_state(gen,"running")?;
        // Only the explicit compiler-emitted selector immediately after
        // delegated Yield receives abrupt requests as data. Plain yield
        // still transfers throw/return through the ordinary unwind path.
        let module=self.module.clone().ok_or("missing async generator module")?;
        let delegate=if s.yield_dst!=GEN_START {
            match module.functions.get(s.frame.func as usize).and_then(|f|f.instr_at(s.frame.pc)) {
                Some(Instr::GetEnv{dst,name}) if matches!(s.frame.regs.get(*name as usize),Some(Value::String(k)) if k=="«delegate-resume-kind»")=>Some(*dst),
                _=>None,
            }
        }else{None};
        if let Some(dst)=delegate {
            *s.frame.regs.get_mut(dst as usize).ok_or("invalid delegation selector")?=Value::Int(match kind{"throw"=>1,"return"=>2,_=>0});
            s.frame.pc.offset+=1;
        }
        if (kind=="next" || delegate.is_some()) && s.yield_dst!=GEN_START {
            *s.frame.regs.get_mut(s.yield_dst as usize).ok_or("invalid async generator yield destination")?=value.clone();
        }
        let depth=self.frames.len();
        self.frames.push(s.frame);
        self.sync_pending();
        if let Some(p)=s.pending.take(){self.set_pending_top(p);}
        let outer=self.gen_run.replace(id);
        let r=match if delegate.is_some(){"next"}else{kind} {
            "throw"=>self.unwind(&module,value),
            "return"=>self.completion_transfer(&module,Completion::Return,Some(value),None),
            _=>Ok(()),
        };
        let r=if r.is_ok() && self.frames.len()>depth {self.run_gen_body()}else{r};
        self.gen_run=outer;
        self.gen_parked=false;
        r
    }

    pub(crate) fn async_gen_resume_return(&mut self,gen:&Value,rejected:bool,value:Value)->Result<(),String>{
        let (_,state)=self.async_gen_queue(gen)?;
        if state=="return-closed" {
            self.async_gen_settle_head(gen,rejected,value,true)?;
        } else if state=="return-idle" {
            self.async_gen_resume_request(gen,if rejected {"throw"}else{"return"},value)?;
        }else{return Err("unexpected async generator return continuation".into());}
        self.async_gen_drive(gen)
    }

    /// Append `v` to a Generator object's «queue» field (field 0).
    fn gen_queue_push(&mut self, gen: &Value, v: Value) -> Result<(), String> {
        let o = match gen {
            Value::Object(o) => *o,
            other => return Err(format!("generator object expected: {other:?}")),
        };
        let q = crate::vm::helpers::heap_get(&self.heap, o)?
            .fields
            .first()
            .cloned();
        if let Some(Value::Object(qo)) = q {
            crate::vm::helpers::heap_get_mut(&mut self.heap, qo)?.fields.push(v);
        }
        Ok(())
    }

    /// Record a generator's return value in its «ret» field (field 1) —
    /// what `next()` answers once the queue is drained.
    fn gen_set_ret(&mut self, gen: &Value, v: Value) -> Result<(), String> {
        let o = match gen {
            Value::Object(o) => *o,
            other => return Err(format!("generator object expected: {other:?}")),
        };
        let h = crate::vm::helpers::heap_get_mut(&mut self.heap, o)?;
        if h.fields.len() > 1 {
            h.fields[1] = v;
        }
        Ok(())
    }

    /// Deliver a call's result to the call site in the caller frame: the tail
    /// of `pop_return`, shared with generator suspension, which also
    /// "returns" — the Generator object, on the first yield, so the caller
    /// that started the body receives it.
    fn finish_combinator_call(&mut self,module:&BytecodeModule,outcome:crate::vm::ops_async::BuiltinOutcome)->Result<(),String>{
        match outcome{
            crate::vm::ops_async::BuiltinOutcome::Direct(v)=>self.finish_call(module,v),
            crate::vm::ops_async::BuiltinOutcome::Pushed=>Ok(()),
            crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v),
        }
    }

    fn finish_call(&mut self, module: &BytecodeModule, v: Value) -> Result<(), String> {
        let mut v=v;
        while let Some(state)=self.frames.last_mut().and_then(|f|f.pending_collection.pop()){
            match self.resume_collection_callback(module,state,v)?{
                crate::vm::ops_async::BuiltinOutcome::Direct(result)=>v=result,
                crate::vm::ops_async::BuiltinOutcome::Pushed=>return Ok(()),
                crate::vm::ops_async::BuiltinOutcome::Raise(reason)=>return self.unwind(module,reason),
            }
        }

        while let Some(state)=self.frames.last_mut().and_then(|f|f.pending_reflect.pop()){
            match self.resume_reflect(module,state,v)?{
                crate::vm::ops_async::BuiltinOutcome::Direct(result)=>v=result,
                crate::vm::ops_async::BuiltinOutcome::Pushed=>return Ok(()),
                crate::vm::ops_async::BuiltinOutcome::Raise(reason)=>return self.unwind(module,reason),
            }
        }
        let pending_mcall = self.frames.last_mut().and_then(|c| c.pending_mcall.take());
        let pending_iter_proto = self.frames.last_mut().and_then(|c| c.pending_iter_proto.take());
        match self.frames.last_mut() {
            None => {
                if self.active_promise_job.is_some() {
                    self.vm_complete_promise_job(false, v)
                } else {
                    self.done = Some(v);
                    Ok(())
                }
            }
            Some(caller) => {
                // `Ret` inside a callee returns to the caller's call site;
                // the call instruction's dst register receives the value.
                let ret_pc = caller.pc;
                let func = module
                    .functions
                    .get(caller.func as usize)
                    .ok_or("caller func out of range")?;
                match func.instr_at(ret_pc) {
                    // `obj.m(...)` where `m` was a getter: the getter's return
                    // value (v) is the callee — call it now with the recorded
                    // receiver/args instead of writing dst.
                    Some(Instr::CallMethod { .. } | Instr::CallMethodSpread { .. }) => {
                        match pending_mcall {
                            Some((pdst, this_v, argv)) => {
                                self.exec_call(module, ret_pc, pdst, v, this_v, argv)?;
                            }
                            None => {
                                let dst = match func.instr_at(ret_pc) {
                                    Some(Instr::CallMethod { dst, .. })
                                    | Some(Instr::CallMethodSpread { dst, .. }) => *dst,
                                    _ => unreachable!(),
                                };
                                caller.regs.get_mut(dst as usize).ok_or("call dst out of range")?;
                                caller.regs[dst as usize] = v;
                                self.step(ret_pc);
                            }
                        }
                    }
                    Some(Instr::GetIterator { dst, .. }) => {
                        let dst = *dst;
                        if let Some((_, receiver, _)) = pending_mcall {
                            if !self.vm_get_iterator_method(module, dst, receiver, v)? {
                                self.step(ret_pc);
                            }
                        } else {
                            self.vm_store_iterator(dst, v)?;
                            self.step(ret_pc);
                        }
                    }
                    Some(Instr::Call { dst, .. })
                    | Some(Instr::CallThis { dst, .. })
                    | Some(Instr::New { dst, .. })
                    | Some(Instr::GetProp { dst, .. })
                    | Some(Instr::GetElem { dst, .. })
                    | Some(Instr::SuperCall { dst, .. })
                    | Some(Instr::SuperMethodCall { dst, .. })
                    | Some(Instr::CallSpread { dst, .. })
                    | Some(Instr::CallThisSpread { dst, .. })
                    | Some(Instr::NewSpread { dst, .. })
                    | Some(Instr::GetEnvStrict { dst, .. })
                    | Some(Instr::HasProp { dst, .. })
                    | Some(Instr::DelProp { dst, .. })
                    | Some(Instr::Eval { dst, .. }) => {
                        let dst = *dst;
                        caller.regs.get_mut(dst as usize).ok_or("call dst out of range")?;
                        caller.regs[dst as usize] = v;
                        self.step(ret_pc);
                    }
                    Some(Instr::Await { dst, .. }) => {
                        let dst = *dst;
                        self.vm_suspend_await(module, dst, v)?;
                    }
                    // `to_prop_key` on an object ran ToPrimitive (valueOf /
                    // toString calls). A primitive result is canonicalized
                    // into dst; an object result continues the chain (stage
                    // 0 → valueOf) or is a TypeError after toString.
                    Some(Instr::ToPropKey { dst, .. }) => {
                        let dst = *dst;
                        let pushed = self.finish_to_prop_key(module, dst, v)?;
                        if !pushed {
                            self.step(ret_pc);
                        }
                    }
                    // `set_prop` on an accessor invokes the setter; the op's
                    // result is the success Bool, not the setter's return.
                    Some(Instr::SetProp { dst, .. }) => {
                        let dst = *dst;
                        caller.regs.get_mut(dst as usize).ok_or("set_prop dst out of range")?;
                        caller.regs[dst as usize] = Value::Bool(true);
                        self.step(ret_pc);
                    }
                    // `set_elem` on an accessor (`o[k] = v` where `k` names an
                    // accessor) invokes the setter; the op has no result
                    // register, so the setter's return value is discarded and
                    // execution continues at the next instruction.
                    Some(Instr::SetElem { .. }) => {
                        self.step(ret_pc);
                    }
                    // `iterator_close` runs the close protocol: a `return`
                    // getter's result is the close method (spec GetMethod),
                    // and the close method's own result must be an Object
                    // (spec IteratorClose). With no pending step the
                    // method's result is simply discarded.
                    Some(Instr::IteratorClose { .. }) => {
                        match pending_iter_proto {
                            Some(PendingIterProto::ReturnGetter { iter, throwing }) => {
                                let pushed =
                                    self.vm_iterator_close_value(module, iter, v, throwing)?;
                                if !pushed {
                                    self.step(ret_pc);
                                }
                            }
                            Some(PendingIterProto::CloseMethod { throwing }) => {
                                self.check_close_result(v, throwing)?;
                                self.step(ret_pc);
                            }
                            None => {
                                self.step(ret_pc);
                            }
                        }
                    }
                    // `iterator_done` whose `done` was an accessor: the
                    // getter's result is the done value — ToBoolean it into
                    // the op's dst (spec IteratorComplete).
                    Some(Instr::IteratorDone { dst, .. }) => {
                        let dst = *dst;
                        let b = crate::vm::helpers::to_boolean_heap(&self.heap, &v);
                        caller.regs.get_mut(dst as usize).ok_or("iterator_done dst out of range")?;
                        caller.regs[dst as usize] = Value::Bool(b);
                        self.step(ret_pc);
                    }
                    // `set_env_strict` on a with-object setter invokes the
                    // setter; the write itself already happened, so the
                    // setter's return value is discarded.
                    Some(Instr::SetEnvStrict { .. }) => {
                        self.step(ret_pc);
                    }
                    _ => return Err("return with no pending call".into()),
                }
                Ok(())
            }
        }
    }

    #[inline(always)]
    pub(crate) fn get_reg(&self, r: Reg) -> Result<Value, String> {
        let f = self.frames.last().ok_or("empty frame stack")?;
        f.regs.get(r as usize).cloned().ok_or_else(|| format!("register r{r} out of range"))
    }

    #[inline(always)]
    pub(crate) fn set_reg(&mut self, r: Reg, v: Value) -> Result<(), String> {
        let f = self.frames.last_mut().ok_or("empty frame stack")?;
        let slot = f.regs.get_mut(r as usize).ok_or_else(|| format!("register r{r} out of range"))?;
        *slot = v;
        Ok(())
    }

    /// Advance to the next instruction; if the current block is exhausted,
    /// fall through to the next block in layout order.
    #[inline(always)]
    fn step(&mut self, pc: Pc) {
        let f = self.frames.last_mut().unwrap();
        f.pc = Pc::new(pc.block, pc.offset + 1);
    }

    #[inline(always)]
    fn jump(&mut self, target: BlockId) {
        let f = self.frames.last_mut().unwrap();
        f.pc = Pc::new(target, 0);
    }

    // ------------------------------------------------------------------
    // Dynamic scope (`with`): the with-aware env helpers live in
    // `ops_calls.rs` (`vm_push_with_env`, `vm_pop_env`, `vm_get_env_dyn`,
    // `vm_set_env`, `vm_dyn_delete`); the dispatch arms above use them.
    // ------------------------------------------------------------------

    #[inline(always)]
    fn cmp(&mut self, op: CmpOp, dst: Reg, a: Reg, b: Reg) -> Result<(), String> {
        let (x, y) = (self.get_reg(a)?, self.get_reg(b)?);
        let r=match (crate::vm::helpers::bigint_digits(&self.heap,&x),crate::vm::helpers::bigint_digits(&self.heap,&y)){
            (Some(a),Some(b))=>{
                match op{
                    CmpOp::Eq|CmpOp::StrictEq=>a==b,
                    CmpOp::Ne|CmpOp::StrictNe=>a!=b,
                    _=>{
                        let a=num_bigint::BigInt::parse_bytes(a.as_bytes(),10).ok_or("invalid BigInt")?;
                        let b=num_bigint::BigInt::parse_bytes(b.as_bytes(),10).ok_or("invalid BigInt")?;
                        match op{CmpOp::Lt=>a<b,CmpOp::Le=>a<=b,CmpOp::Gt=>a>b,CmpOp::Ge=>a>=b,_=>unreachable!()}
                    }
                }
            },
            (Some(_),None)|(None,Some(_)) if matches!(op,CmpOp::StrictEq|CmpOp::StrictNe)=>matches!(op,CmpOp::StrictNe),
            (Some(d),None)|(None,Some(d))=>{
                use std::cmp::Ordering::*;
                let left=crate::vm::helpers::bigint_digits(&self.heap,&x).is_some();
                let n=num_bigint::BigInt::parse_bytes(d.as_bytes(),10).ok_or("invalid BigInt")?;
                let other=self.to_prim_wrapper(if left{y.clone()}else{x.clone()});
                let eq=matches!(op,CmpOp::Eq|CmpOp::Ne);
                let ord=if let Some(b)=crate::vm::helpers::bigint_value(&self.heap,&other){
                    Some(n.cmp(&b))
                }else{match &other{
                    Value::String(s)=>crate::runtime::bigint::string_to_bigint(s).map(|b|n.cmp(&b)),
                    Value::Utf16String(u)=>String::from_utf16(u).ok().and_then(|s|crate::runtime::bigint::string_to_bigint(&s)).map(|b|n.cmp(&b)),
                    Value::Null|Value::Undefined if eq=>None,
                    Value::Symbol(_) if eq=>None,
                    _=>crate::runtime::bigint::compare_number(&n,as_f64(&other)?),
                }};
                let ord=if left{ord}else{ord.map(|o|o.reverse())};
                match op{
                    CmpOp::Eq=>ord==Some(Equal),CmpOp::Ne=>ord!=Some(Equal),
                    CmpOp::Lt=>ord==Some(Less),CmpOp::Le=>matches!(ord,Some(Less|Equal)),
                    CmpOp::Gt=>ord==Some(Greater),CmpOp::Ge=>matches!(ord,Some(Greater|Equal)),
                    _=>unreachable!()
                }
            },
            _=>compare(op,&x,&y)?,
        };
        self.set_reg(dst, Value::Bool(r))?;
        let pc = self.frames.last().ok_or("empty frame stack")?.pc;
        self.step(pc);
        Ok(())
    }

    /// Initialize standard JavaScript builtins on the global environment object.
    /// This mirrors the reference interpreter's global scope initialization.
    fn init_standard_builtins(&mut self, global_env: Value) -> Result<(), String> {
        let Value::Object(genv) = global_env else {
            return Err("init_standard_builtins: global_env must be an object".into());
        };

        // Helper to set a builtin method on the global env
        let set_builtin = |interp: &mut Interpreter, name: &str, method: &str| -> Result<(), String> {
            let builtin_val = Value::BuiltinMethod {
                receiver: Box::new(Value::Null),
                method: method.to_string(),
            };
            // Get shape info first (immutable borrow)
            let (shape_id, field_names) = {
                let h = crate::vm::helpers::heap_get(&interp.heap, genv)?;
                (h.shape_id, h.shape_id)
            };
            // Actually, we need the field names from the shape
            let shape = interp.heap.get_shape(shape_id).cloned();
            let has_field = shape.as_ref().map(|s| s.field_names.iter().any(|f| f == name)).unwrap_or(false);
            
            if has_field {
                // Field exists, update it
                let h = heap_get_mut(&mut interp.heap, genv)?;
                if let Some(shape) = shape {
                    if let Some(idx) = shape.field_names.iter().position(|f| f == name) {
                        h.fields[idx] = builtin_val;
                        return Ok(());
                    }
                }
            }
            // Add new field via shape transition
            interp.shape_transition_add(genv, name, builtin_val)?;
            Ok(())
        };

        // Standard builtin constructors and namespaces
        for (name, method) in [
            ("Function", "Function"),
            ("Object", "Object"),
            ("Array", "Array"),
            ("String", "String"),
            ("Number", "Number"),
            ("BigInt", "BigInt"),
            ("Boolean", "Boolean"),
            ("Date", "Date"),
            ("RegExp", "RegExp"),
            ("Symbol", "Symbol"),
            ("Promise", "Promise"),
            ("Map", "Map"),
            ("Set", "Set"),
            ("WeakMap", "WeakMap"),
            ("WeakSet", "WeakSet"),
            ("ArrayBuffer", "ArrayBuffer"),
            ("DataView", "DataView"),
            ("SharedArrayBuffer", "SharedArrayBuffer"),
            ("Proxy", "Proxy"),
            ("Reflect", "Reflect"),
            ("JSON", "JSON"),
            ("Math", "Math"),
            ("parseInt", "parseInt"),
            ("parseFloat", "parseFloat"),
            ("isNaN", "isNaN"),
            ("isFinite", "isFinite"),
            ("eval", "eval"),
            ("encodeURIComponent", "encodeURIComponent"),
            ("decodeURIComponent", "decodeURIComponent"),
            ("encodeURI", "encodeURI"),
            ("decodeURI", "decodeURI"),
            ("escape", "escape"),
            ("unescape", "unescape"),
        ] {
            set_builtin(self, name, method)?;
        }

        // Error constructors
        for name in [
            "Error", "TypeError", "RangeError", "SyntaxError", "ReferenceError",
            "EvalError", "URIError", "AggregateError", "SuppressedError",
        ] {
            set_builtin(self, name, name)?;
        }

        // TypedArray constructors
        for name in [
            "Int8Array", "Uint8Array", "Uint8ClampedArray", "Int16Array", "Uint16Array",
            "Int32Array", "Uint32Array", "Float32Array", "Float64Array",
            "BigInt64Array", "BigUint64Array", "Float16Array",
        ] {
            set_builtin(self, name, name)?;
        }

        // Global values
        let set_value = |interp: &mut Interpreter, name: &str, val: Value| -> Result<(), String> {
            // Get shape info first (immutable borrow)
            let shape_id = {
                let h = crate::vm::helpers::heap_get(&interp.heap, genv)?;
                h.shape_id
            };
            let shape = interp.heap.get_shape(shape_id).cloned();
            let has_field = shape.as_ref().map(|s| s.field_names.iter().any(|f| f == name)).unwrap_or(false);
            
            if has_field {
                // Field exists, update it
                let h = heap_get_mut(&mut interp.heap, genv)?;
                if let Some(shape) = shape {
                    if let Some(idx) = shape.field_names.iter().position(|f| f == name) {
                        h.fields[idx] = val;
                        return Ok(());
                    }
                }
            }
            // Add new field via shape transition
            interp.shape_transition_add(genv, name, val)?;
            Ok(())
        };

        // Reflect is a namespace object, not a callable intrinsic. Give it
        // ordinary own properties so the canonical descriptor machinery
        // handles replacement, deletion, ordering and integrity operations.
        let reflect=self.vm_new_object()?;
        let Value::Object(ro)=reflect else{unreachable!()};
        for key in ["apply","construct","defineProperty","deleteProperty","get","getOwnPropertyDescriptor","getPrototypeOf","has","isExtensible","ownKeys","preventExtensions","set","setPrototypeOf"] {
            self.shape_transition_add(ro,key,Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("Reflect.{key}")})?;
            self.property_attrs.insert((ro.0,key.into()),(true,false,true));
        }
        let tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").unwrap());
        self.shape_transition_add(ro,&tag,Value::String("Reflect".into()))?;
        self.property_attrs.insert((ro.0,tag),(false,false,true));
        set_value(self,"Reflect",Value::Object(ro))?;
        // Math and JSON use the same ordinary namespace representation as
        // Reflect. Keep existing native implementations and descriptors.
        for (name,methods,constants) in [
            ("Math",&["abs","acos","acosh","asin","asinh","atan","atanh","atan2","cbrt","ceil","clz32","cos","cosh","exp","expm1","floor","fround","f16round","hypot","imul","log","log1p","log2","log10","max","min","pow","random","round","sign","sin","sinh","sqrt","tan","tanh","trunc"][..],&["E","LN10","LN2","LOG10E","LOG2E","PI","SQRT1_2","SQRT2"][..]),
            ("JSON",&["parse","stringify"][..],&[][..]),
        ] {
            let Value::Object(o)=self.vm_new_object()? else{unreachable!()};
            let legacy=Value::BuiltinMethod{receiver:Box::new(Value::Null),method:name.into()};
            for key in constants {
                let value=self.vm_get_prop(legacy.clone(),Value::String((*key).into()))?;
                self.shape_transition_add(o,key,value)?;
                self.property_attrs.insert((o.0,(*key).into()),(false,false,false));
            }
            for key in methods {
                self.shape_transition_add(o,key,Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("{name}.{key}")})?;
                self.property_attrs.insert((o.0,(*key).into()),(true,false,true));
            }
            let tag=format!("@@symbol:{}",crate::runtime::symbol::well_known_symbol("toStringTag").unwrap());
            self.shape_transition_add(o,&tag,Value::String(name.into()))?;
            self.property_attrs.insert((o.0,tag),(false,false,true));
            set_value(self,name,Value::Object(o))?;
        }


        set_value(self, "NaN", Value::Float(f64::NAN))?;
        set_value(self, "Infinity", Value::Float(f64::INFINITY))?;
        set_value(self, "undefined", Value::Undefined)?;
        // These three ECMAScript global value properties are immutable and
        // non-configurable. Eval declaration preflight consults these same
        // ordinary descriptors; do not special-case names in the evaluator.
        for name in ["NaN", "Infinity", "undefined"] {
            self.property_attrs.insert((genv.0, name.into()), (false, false, false));
        }

        // globalThis and this
        set_value(self, "globalThis", global_env.clone())?;
        set_value(self, "this", global_env)?;

        Ok(())
    }
}

/// Does the block at `block_id` end with `Throw { val: catch_reg }` — the
/// finally-exceptional rethrow pattern?
fn block_ends_with_rethrow(func: &BytecodeFunction, block_id: BlockId, catch_reg: Reg) -> bool {
    matches!(
        func.blocks.get(block_id as usize).and_then(|b| b.instrs.last()),
        Some(Instr::Throw { val }) if *val == catch_reg
    )
}

/// Is `h` a finally-exceptional handler — one that must run on an abrupt
/// *return*/*break*/*continue* completion (ECMAScript runs finally blocks,
/// never catch blocks, on those)?
///
/// In the lowerer's layout (`lower/semantic_to_bytecode.rs::lower_try`) a
/// try's finally handler block is `[Catch t, …finally body…, Throw t]` where
/// `t` is the handler's `catch_reg` (when the finally body ends abruptly the
/// sealed trailing `Throw t` lands in the next block as a single-instruction
/// block), while a catch handler block ends with a `Jmp`. So the rethrow
/// pattern identifies finallys — except for the pathological catch whose body
/// ends with `throw <catch-param>` (its block also ends with `Throw catch_reg`).
/// That case is disambiguated structurally: in the lowerer's layout the
/// finally-exceptional block of the same try immediately follows the catch
/// block (`fe_id == c_id + 1`), so `h` is such a catch iff a same-start sibling
/// handler's block is exactly `h.handler.block + 1` and is itself a rethrow
/// block. (A plain "same-start sibling with larger end" test would misclassify
/// the INNER finally of nested same-start try/finally as a catch.)
fn explicit_finally_resume(func: &BytecodeFunction, handler: Pc) -> Option<Pc> {
    func.markers.iter().find_map(|m| match m.kind {
        crate::vm::bytecode::MarkerKind::FinallyResume { handler: h } if h == handler => Some(m.pc),
        _ => None,
    })
}

fn is_finally_handler(func: &BytecodeFunction, handlers: &[Handler], h: Handler) -> bool {
    if explicit_finally_resume(func, h.handler).is_some() { return true; }
    if func.markers.iter().any(|m| m.pc == h.handler
        && m.kind == crate::vm::bytecode::MarkerKind::CatchHandler) { return false; }
    // Compatibility for hand-built in-memory bytecode without annotations.
    let self_rethrow = block_ends_with_rethrow(func, h.handler.block, h.catch_reg)
        || func
            .blocks
            .get(h.handler.block as usize + 1)
            .map(|b| b.instrs.len() == 1 && block_ends_with_rethrow(func, h.handler.block + 1, h.catch_reg))
            .unwrap_or(false);
    if !self_rethrow {
        return false;
    }
    for o in handlers {
        if o.start == h.start
            && o.end > h.end
            && o.handler.block == h.handler.block + 1
            && block_ends_with_rethrow(func, o.handler.block, o.catch_reg)
        {
            // `h` is the catch block immediately followed by its try's
            // finally-exceptional block — a catch, not a finally.
            return false;
        }
    }
    true
}

/// The innermost finally block among the plan's covering handlers —
/// candidates in innermost-first order are the plan's `target_pc` followed by
/// its `finally_pcs` (already innermost-first) — together with the PC of
/// that block's trailing `Throw` when it ends with one (the resume point).
fn innermost_finally(
    func: &BytecodeFunction,
    handlers: &[Handler],
    plan: &UnwindPlan,
) -> Option<(Pc, Option<Pc>)> {
    let mut candidates: Vec<Pc> = Vec::with_capacity(plan.finally_pcs.len() + 1);
    candidates.push(plan.target_pc);
    candidates.extend_from_slice(&plan.finally_pcs);
    for cand in candidates {
        let h = match handlers.iter().find(|h| h.handler == cand) {
            Some(h) => *h,
            None => continue,
        };
        if !is_finally_handler(func, handlers, h) {
            continue;
        }
        let resume_pc = explicit_finally_resume(func, cand).or_else(|| {
            [cand.block, cand.block.saturating_add(1)].into_iter().find_map(|block| {
                let b = func.blocks.get(block as usize)?;
                if block != cand.block && b.instrs.len() != 1 { return None; }
                matches!(b.instrs.last(), Some(Instr::Throw { val }) if *val == h.catch_reg)
                    .then(|| Pc::new(block, b.instrs.len() as u32 - 1))
            })
        });
        return Some((cand, resume_pc));
    }
    None
}

// ---------------------------------------------------------------------------
// Canonical semantic helpers live in `vm/helpers.rs` (FINAL.md §3.3); the
// wrappers below keep the Phase 1 call sites stable and delegate to them.
// ---------------------------------------------------------------------------

use crate::vm::helpers::{bit_binop, pow, BitOp, CmpOp, NumOp};

fn instr_op(i: &Instr) -> CmpOp {
    match i {
        Instr::Eq { .. } => CmpOp::Eq,
        Instr::Ne { .. } => CmpOp::Ne,
        Instr::StrictEq { .. } => CmpOp::StrictEq,
        Instr::StrictNe { .. } => CmpOp::StrictNe,
        Instr::Lt { .. } => CmpOp::Lt,
        Instr::Le { .. } => CmpOp::Le,
        Instr::Gt { .. } => CmpOp::Gt,
        _ => CmpOp::Ge,
    }
}

/// ToBoolean — never throws (spec §1.2).
pub fn to_boolean(v: &Value) -> bool {
    crate::vm::helpers::to_boolean(v)
}

/// `+` semantics: string concat if either side is a string, else numeric add.
fn add(a: Value, b: Value) -> Result<Value, String> {
    crate::vm::helpers::add(a, b)
}

fn neg(v: Value) -> Result<Value, String> {
    crate::vm::helpers::neg(v)
}

fn int_or_float(i: i64) -> Value {
    crate::vm::helpers::int_or_float(i)
}

/// Numeric binary op on Int/Float; Int op Int stays Int when it fits in i32
/// (JS would widen to double on overflow — skeleton widens to Float).
fn num_binop(op: NumOp, a: Value, b: Value) -> Result<Value, String> {
    crate::vm::helpers::num_binop(op, a, b)
}

fn as_f64(v: &Value) -> Result<f64, String> {
    crate::vm::helpers::as_f64(v)
}

fn render(v: Value) -> String {
    crate::vm::helpers::render(&v)
}

fn compare(op: CmpOp, a: &Value, b: &Value) -> Result<bool, String> {
    crate::vm::helpers::compare(op, a, b)
}

fn strict_eq(a: &Value, b: &Value) -> bool {
    crate::vm::helpers::strict_eq(a, b)
}

#[cfg(test)]
mod agent1_generator_gc_tests {
    use super::*;

    #[test]
    fn parked_completion_is_a_moving_gc_root() {
        for completion in [Completion::Return,Completion::Throw] {
        let mut vm=Interpreter::new();
        let shape=vm.object_shape();
        for _ in 0..3000 {vm.heap.allocate(shape,1);}
        let prog=crate::frontend::parse("function* g(){yield 1;} var it=g();it.next();").expect("parse");
        let lowered=crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&prog).expect("lower");
        crate::vm::verify_module(&lowered.module).expect("verify");
        vm.run(&lowered.module).expect("run");
        assert_eq!(vm.suspended_gens.len(),1);
        let keep=vm.heap.allocate(shape,1);
        vm.heap.get_mut(keep).fields[0]=Value::Int(12345);
        vm.suspended_gens.values_mut().next().unwrap().pending=Some(PendingUnwind{
            completion,value:Some(Value::Object(keep)),resume_pc:None,target:None});
        assert!(!vm.suspended_gens.values().next().unwrap().frame.gc_roots().contains(&keep));
        assert!(!vm.frames.iter().any(|f|f.gc_roots().contains(&keep)));
        let stats=vm.collect_garbage(&[]);
        assert!(stats.compacted);
        let pending=vm.suspended_gens.values().next().unwrap().pending.as_ref().unwrap();
        let Some(Value::Object(moved))=pending.value else{panic!("missing pending root")};
        assert_ne!(moved,keep);
        assert_eq!(vm.heap.get(moved).fields[0],Value::Int(12345));
        }
    }
}
