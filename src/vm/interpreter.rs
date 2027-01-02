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
use crate::vm::bytecode::{BytecodeFunction, BytecodeModule, Handler, Pc, BYTECODE_VERSION};
use crate::vm::exceptions::{self, Completion, UnwindPlan};
use crate::vm::helpers::{heap_get_mut, object_elem_kind};
use crate::vm::opcodes::{BlockId, ConstIdx, Instr, Opcode, Reg};
use crate::vm::verify::{verify_function, verify_module};

/// An immutable synthetic Tier-1 operation that passed bytecode verification.
#[derive(Clone)]
pub(crate) struct VerifiedBaselineOperation(Rc<BytecodeModule>);

impl VerifiedBaselineOperation {
    /// Verify a whole module from scratch. Used for standalone modules; the
    /// resume path uses [`Self::verify_synthetic`] to reuse an already-verified
    /// base table.
    #[allow(dead_code)]
    pub(crate) fn new(module: Rc<BytecodeModule>) -> Result<Self, String> {
        verify_module(&module).map_err(|errors| format!("bytecode verify failed: {errors:?}"))?;
        Ok(Self(module))
    }

    /// Verify a *resume* module whose base functions were **already verified**
    /// once as part of the base arena.
    ///
    /// `backend::baseline`'s `build_resume_module` appends exactly one new
    /// function — the synthetic operation body — to a byte-identical clone of
    /// the base arena's function table. Verifying that whole table again for
    /// every distinct fallback PC is the per-PC fixed cost this method
    /// removes: the base functions are the arena's own functions, verified
    /// once by `CompiledUnit::resume_module`, so only the appended synthetic
    /// body (always the last function) is verified here.
    ///
    /// ## Soundness
    ///
    /// * The caller verifies the base arena with `verify_module` before the
    ///   first resume module is built (fail-closed: a base that does not
    ///   verify declines), and re-verifies after the arena grows.
    /// * The merged module's functions `0..base_len` are byte-identical clones
    ///   of the verified base functions, so their verification result is
    ///   unchanged. A base function was verified against a module with
    ///   `base_len` functions, so every function-index operand it carries is
    ///   `< base_len < base_len + 1`; adding the synthetic function at index
    ///   `base_len` can therefore never turn a passing base function into a
    ///   failing one, nor vice-versa.
    /// * The module-header checks below mirror `verify_module`'s preamble, and
    ///   the synthetic body is verified in full against the merged module, so a
    ///   malformed synthetic body declines exactly as `new` would.
    ///
    /// A cache miss therefore verifies exactly what `new` verifies (base once,
    /// synthetic every time); verification is never skipped for any function
    /// that has not already been verified.
    pub(crate) fn verify_synthetic(module: Rc<BytecodeModule>) -> Result<Self, String> {
        if module.version != BYTECODE_VERSION {
            return Err(format!(
                "bytecode verify failed: bytecode version mismatch: got {}, expected {}",
                module.version, BYTECODE_VERSION
            ));
        }
        if module.functions.is_empty() {
            return Err("bytecode verify failed: module has no functions".into());
        }
        if module.entry as usize >= module.functions.len() {
            return Err(format!(
                "bytecode verify failed: entry function index {} out of bounds ({} functions)",
                module.entry,
                module.functions.len()
            ));
        }
        // The synthetic body is always the last function (the merged module is
        // `base.functions.clone()` followed by exactly one `push`).
        let synthetic = module
            .functions
            .last()
            .expect("non-empty function table checked above");
        verify_function(synthetic, &module)
            .map_err(|errors| format!("bytecode verify failed: {errors:?}"))?;
        Ok(Self(module))
    }

    pub(crate) fn function_count(&self) -> usize {
        self.0.functions.len()
    }
}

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
    /// Derived-class Promise super constructor retains the original instance
    /// and its resolver cell across guest callbacks and moving GC.
    SuperPromiseExecutor { cell: Value, instance: Value },
    /// Promise.try callback completion retains its capability across guest frames.
    Try(Value),
    /// Generic Promise.try uses a real guest-defined NewPromiseCapability.
    /// The three fields remain roots while the callback is running.
    TryGuest { promise:Value, resolve:Value, reject:Value },
    /// Resume the original .use() call after an observable @@dispose getter.
    StackUse { stack: Value, resource: Value },
    /// Resume LIFO DisposeResources callbacks after a real VM frame returns.
    StackDispose(Value),
    /// Observable @@asyncDispose / @@dispose getter suspended inside .use().
    AsyncStackUse { stack: Value, resource: Value, stage: u8 },
    AsyncResume(Value),
    AsyncFromSyncConstructor(Value),
    AwaitConstructor(Value),
    Combinator { cell: Value, stage: crate::vm::ops_async::CombineStage },
    ThenGetter { target: Value, receiver: Value, restore: Option<Value>, deliver: Option<Value> },
    /// Verified guest getter continuation. Contains no GC heap references.
    ImportOptionsGetter { owner: i32, spec: String },
    /// ImportCall ToPrimitive continuation. Original arguments are GC roots.
    ImportSpecifier { owner: Value, args: Vec<Value>, stage: u8, after_getter: bool },
    /// ImportCall attribute Get continuation. The attribute bag stays rooted
    /// while the observable getter runs; the next key is never read twice.
    ImportAttributeGetter {
        owner: crate::vm::modules::ModuleId,
        spec: String,
        attrs: Value,
        keys: Vec<String>,
        next: usize,
    },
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
    /// Pending chained method call for `CallMethod`/`CallMethodConst`/
    /// `CallMethodSpread` whose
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
    /// Pending `instanceof` whose right-hand side resolved `prototype`
    /// through an accessor: `(dst, lhs, rhs)`. Set on the caller frame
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
    /// Read-only verifier hint for native code: the pending completion type
    /// stays private to the VM's unwinding implementation.
    pub fn has_pending_completion(&self)->bool{self.pending.is_some()}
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

/// Resource stop for `Function.prototype.bind` chain unwrapping.
///
/// A bound chain is unwrapped iteratively (see `Interpreter::unwrap_bound`) —
/// a bound function's `«target»` is fixed at creation, so the chain cannot
/// cycle and no Rust stack grows with it. This cap only bounds the work an
/// adversarial chain can ask for; it is far above anything a program builds
/// (node answers a 50 000-layer chain; measured) and reports the ordinary
/// catchable `RangeError` rather than a host error.
pub(crate) const MAX_BOUND_UNWRAP: usize = 1_000_000;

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

/// Annex-B legacy static RegExp captures are realm-local, scalar text only.
/// No VM ObjectRefs or other GC roots live here; successful matching is the
/// only operation updating the captures. Writing RegExp.input updates its
/// independent input value without changing the previous match.
///
/// The subject is stored as an `Rc<Vec<u16>>` shared with the identity-keyed
/// subject cache (`ops_classes::regexp_subject_view`), never as an owned copy.
/// That makes "the state already holds exactly this subject" an **O(1)
/// allocation-identity** test (`Rc::ptr_eq`) instead of an O(len) unit compare,
/// which was the residual O(matches · len) term of a global
/// `while (re.exec(s))` / `replace(/X/g, fn)` loop. `Rc` contents are
/// immutable, so the same allocation is exactly the same code units; a guest
/// `RegExp.input = …` write (or a match on a different subject) installs a
/// *different* allocation, so a stale or guest-written state can never be
/// mistaken for the current subject. No GC roots: these are plain Rust `Vec`s.
#[derive(Debug,Clone,Default)]
pub(crate) struct LegacyRegExpState {
    pub input:Rc<Vec<u16>>,
    pub last:Option<(Rc<Vec<u16>>,usize,usize,Vec<Option<(usize,usize)>>)>,
}

impl LegacyRegExpState {
    /// True iff `input` and `last.0` are the **same allocation** as `subject`.
    /// `Rc` contents are immutable, so allocation identity is content
    /// identity — an exact test, not a length or partial guess. Every other
    /// writer stores a different allocation, so this is never true for stale
    /// or guest-written units (fail-closed: false ⇒ full install).
    #[inline]
    pub(crate) fn holds(&self,subject:&Rc<Vec<u16>>)->bool{
        self.last.as_ref().is_some_and(|(t,_,_,_)|Rc::ptr_eq(t,subject))
            &&Rc::ptr_eq(&self.input,subject)
    }
    /// Install `subject` as the current legacy subject and record the match.
    /// Both the `input` slot and `last.0` keep the `Rc` alive (a refcount
    /// bump, O(1) — never a copy of the units).
    pub(crate) fn install(&mut self,subject:&Rc<Vec<u16>>,start:usize,end:usize,
        groups:&[Option<(usize,usize)>]){
        self.input=subject.clone();
        self.last=Some((subject.clone(),start,end,groups.to_vec()));
    }
    /// Keep the installed subject (same allocation) and replace only the match
    /// range/groups. Only valid after `holds` answered true.
    pub(crate) fn update_match(&mut self,start:usize,end:usize,
        groups:&[Option<(usize,usize)>]){
        if let Some(last)=&mut self.last{
            last.1=start;last.2=end;last.3=groups.to_vec();
        }
    }
}

/// Per-function inline-cache sidecar: the precomputed flat-PC site index plus
/// the mutable per-site slot state.
///
/// Built lazily, the first time a function executes an IC-eligible property
/// site, so a module pays nothing for functions it never runs. `blocks_len` /
/// `constants_len` are the structural fingerprint of the function this was
/// built from; they are re-checked on every use so an in-place arena
/// mutation (`Rc::make_mut`) can never leave a stale index behind.
#[derive(Debug, Clone, Default)]
pub(crate) struct FunctionIc {
    pub blocks_len: u32,
    pub constants_len: u32,
    pub table: crate::vm::bytecode::PcSiteTable,
    pub slots: Vec<crate::ic::vm_ic::InlineCacheSlot>,
}

impl FunctionIc {
    fn build(func: &BytecodeFunction) -> FunctionIc {
        let table = crate::vm::bytecode::PcSiteTable::build(func);
        let n = table.site_count() as usize;
        FunctionIc {
            blocks_len: func.blocks.len() as u32,
            constants_len: func.constants.len() as u32,
            table,
            slots: vec![crate::ic::vm_ic::InlineCacheSlot::new(); n],
        }
    }

    /// True when this sidecar still describes `func`.
    #[inline]
    fn matches(&self, func: &BytecodeFunction) -> bool {
        self.blocks_len == func.blocks.len() as u32
            && self.constants_len == func.constants.len() as u32
    }

    /// Retire the site at `pc` so it is never resolved or probed again.
    fn retire_site(&mut self, pc: Pc) {
        self.table.retire_site(pc);
    }
}

/// A read-only copy of one function's saturating execution feedback.
///
/// Returned by [`Interpreter::feedback_snapshot`] so tests and diagnostics can
/// observe the counters without touching the mutable sidecar.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FeedbackSnapshot {
    /// Saturating count of entries into the function's body.
    pub entries: crate::vm::bytecode::SatCount,
    /// Block ids that are loop headers (backedge targets), ascending.
    pub loop_headers: Vec<u32>,
    /// Executed-backedge count for each header in `loop_headers`, parallel.
    pub backedges: Vec<crate::vm::bytecode::SatCount>,
}

/// The process entry file, when the host is the `jx` driver (or any host
/// whose usage is `host [flags] file`): the LAST command-line argument that
/// names an existing file. Scanning from the end keeps flag values
/// (`-o out`, `--profile p`, `--prelude p`) from ever winning over the
/// entry file, and an argument that is not a file (a unit-test filter, a
/// subcommand name) never answers — so an embedded realm with no entry file
/// keeps `None` and its eval-scope `import(…)` stays a clean ReferenceError.
fn host_entry_script_from_argv() -> Option<std::path::PathBuf> {
    std::env::args_os()
        .rev()
        .find(|arg| std::path::Path::new(arg).is_file())
        .map(std::path::PathBuf::from)
}

/// The outcome of a bounded tail-handoff sub-run
/// ([`Interpreter::resume_baseline_tail_to`]).
///
/// A *bottom-frame* handoff (`stop_depth == 0`) runs an activation's last frame
/// to its completion and reports that completion; a *callee* handoff
/// (`stop_depth >= 1`, the depth-`>= 2` park) runs one nested frame to its
/// completion, stops with the caller's frame back on top, and reports the
/// callee's completion so the native caller can deliver it at its own call
/// site — exactly once.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum BaselineTail {
    /// `stop_depth == 0`: the activation is over (the frame stack is empty).
    /// Unchanged contract — the historical bottom-frame handoff.
    Activation(Result<Value, String>),
    /// `stop_depth >= 1`: the parked frame completed and `frames.len()` is back
    /// at `stop_depth` (the caller's frame is still live and its PC was never
    /// touched). `Ok` = the value the callee returned, `Err` = the value it
    /// threw — a `Value`, not a rendered `String`, so the caller's own
    /// `try`/`catch` still sees the original thrown value.
    Frame(Result<Value, Value>),
    /// The sub-run returned without reaching the stop depth, or reached it on a
    /// frame shape the stop point may not capture. Unreachable by construction
    /// (the caller re-checks every precondition before anything runs); fails
    /// closed to an error — never to a value, never to a SIGSEGV.
    Engine(String),
}

/// One learned environment-binding fact for ONE bytecode site: "on a record
/// with this immutable shape, the binding is the data slot at `slot`".
///
/// The fact deliberately carries no object identity. An activation record is a
/// fresh object on every call, but its shape — and therefore the binding's slot
/// — is stable, so keying on the shape serves every call the way the property
/// IC serves every receiver of a shape. The authoritative name check on each
/// hit is the shape's own field name at `slot` (immutable), so an instruction
/// whose name register holds a different string can never read a wrong slot.
///
/// Runtime-owned and rebuilt from nothing: a stale entry fails its shape/name
/// guard and the canonical path answers.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct EnvBindSite {
    /// `(fid + 1) << 32 | block << 16 | (offset + 1)`; 0 = never touched.
    key: u64,
    /// Heap owner the shape id belongs to.
    owner: u64,
    shape: u32,
    slot: u32,
    /// The fact also proves SetMutableBinding stores in place: no `«const»` /
    /// `«fnro»` companion, no accessor, no non-writable descriptor.
    storable: bool,
    /// The site was proved unlearnable; skip its (allocating) learn attempt.
    dead: bool,
}

/// Direct-mapped environment-binding site cache (see [`EnvBindSite`]).
const ENV_BIND_SITES: usize = 256;

/// Kill switch for the environment-binding site cache. `JX_ENV_BIND_IC=0`
/// restores the per-instruction environment walk for every site, so ONE
/// artifact can A/B the lane against itself.
#[inline]
fn env_bind_ic_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("JX_ENV_BIND_IC").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

/// The bytecode interpreter. Owns the call stack of frames and the heap the
/// object/array/closure opcodes allocate into (Phase 2).
pub struct Interpreter {
    pub frames: Vec<Frame>,
    /// Builtin → (guest | builtin) re-entries currently live on the Rust
    /// stack. See `Interpreter::MAX_BUILTIN_REENTRY` in `vm/ops_async.rs`.
    ///
    /// `frames.len()` bounds *guest→guest* recursion only. A builtin whose
    /// Rust body re-enters guest/builtin execution inline (an iterator
    /// helper driving its callback, `IteratorHelper.*` chaining, a generator
    /// `next()` that resumes a body which calls `next()` again) adds Rust
    /// frames without pushing a guest frame, so the 8000-frame guard in
    /// `ops_calls::prepare_*_frame` is structurally unreachable from those
    /// cycles and the cycle ends by exhausting the native stack (SIGABRT).
    /// `call_builtin` is the one boundary every such re-entry passes through
    /// (both proven cycles pass it once per level), so it owns this counter.
    pub(crate) builtin_reentry: u32,
    // Recycled guest call buffers contain NO live Values: each Vec is cleared
    // before it leaves a completed frame. These are capacity-only caches,
    // never GC roots, objects, continuations or speculative frames.
    pub(crate) reusable_guest_regs: Vec<Vec<Value>>,
    pub(crate) reusable_guest_args: Vec<Vec<Value>>,
    /// Set when the entry frame returns; `exec` turns it into the result.
    done: Option<Value>,
    // A verified entry-frame Await can park before the host result exists.
    pub(crate) root_awaiting: bool,
    pub(crate) promise_jobs: std::collections::VecDeque<PromiseJob>,
    pub(crate) promise_waiters: Vec<PromiseJob>,
    pub(crate) active_promise_job: Option<PromiseJob>,
    // Host-level multiagent communication is shared; JS heaps NEVER cross
    // threads. The callback value is a moving-GC root in its owning VM.
    pub(crate) agent_host: Option<std::sync::Arc<crate::vm::agent_host::AgentHost>>,
    pub(crate) agent_id: Option<u64>,
    pub(crate) agent_broadcast_callback: Option<Value>,
    /// Native shared-backing wait registrations; Promise objects are VM roots.
    pub(crate) atomics_async_waiters:Vec<crate::vm::atomics_async::AsyncAtomicWaiter>,
    /// Parked `instanceof` prototype getters, innermost last: the frame-stack
    /// depth of the caller that parked, the op's dst, and the two operands.
    /// A stack (not a slot) so a getter that itself runs an accessor-
    /// `prototype` `instanceof` cannot clobber the outer continuation; the
    /// recorded depth lets a stale entry left by an unwind be discarded.
    pub(crate) pending_iop: Vec<(usize, Reg, Value, Value)>,
    /// Parked `with` + `@@unscopables` checks, innermost last: the frame-stack
    /// depth of the caller that parked, and the walk context. A stack (not a
    /// slot) so a getter that itself performs a `with` lookup cannot clobber
    /// the outer continuation; the recorded depth lets a stale entry left by
    /// an unwind be discarded. The destination register is NOT stored here —
    /// it is read back from the parked instruction (`GetEnvStrict` or the
    /// `«with-allows-binding»` call) when the check resumes.
    pub(crate) pending_with_unscopables: Vec<(
        usize,
        crate::vm::ops_calls::WithUnscopablesPending,
    )>,
    rejection_audit: Option<RejectionAudit>,
    /// ES GetTemplateObject cache: stable object identity for every source
    /// template site in this realm. Values participate in moving-GC roots.
    pub(crate) template_registry: std::collections::HashMap<String,Value>,
    module_envs: std::collections::BTreeMap<crate::vm::modules::ModuleId,Value>,
    active_module_unit: Option<crate::vm::modules::ModuleId>,
    module_instantiating: bool,
    module_boundary_reached: bool,
    module_parked: std::collections::BTreeMap<crate::vm::modules::ModuleId,Frame>,
    module_graph_stepping: bool,
    /// The host's active script path — the ES GetActiveScriptOrModule
    /// referrer for a Script. A dynamic `import(…)` reached through `eval`
    /// or a `Function` body resolves its relative specifier against this
    /// base when no module referrer applies (the module branch of
    /// `script_import_binding_phase` still wins while a module body runs).
    /// A host that knows its entry file sets it explicitly; otherwise it is
    /// derived from the process entry file (the jx driver's last argument).
    active_script_path: Option<std::path::PathBuf>,
    /// Set when a dynamic `import(…)` dispatched OUTSIDE a module graph had
    /// to open the graph scheduler mid-run (an eval/`Function` scope in a
    /// plain Script or standalone-module entry). The entry runner drains the
    /// scheduler once the frame stack unwinds, exactly as
    /// `run_script_with_imports` does for a top-level dynamic import.
    plain_dynamic_drain: bool,
    /// A Tier-1 (baseline native) PARKED OPERATION is running its resumed
    /// bytecode body. Such an operation is one step of a synchronous program
    /// that is still executing, so its `exec` must NOT take the promise-job
    /// checkpoint: ES `HostEnqueuePromiseJob` ordering says a queued reaction
    /// runs when the running script/job completes, not between two statements
    /// of it. While this is set the checkpoint hands the operation's
    /// completion value straight back to the native caller and leaves
    /// `promise_jobs` untouched; the driver's script boundary drains it
    /// through [`Interpreter::drain_microtasks_at_script_end`], and the outer
    /// top-level `exec` keeps its own checkpoint unchanged.
    in_baseline_op: bool,
    module_awaiting: std::collections::BTreeMap<crate::vm::opcodes::FuncIdx,crate::vm::modules::ModuleId>,
    module_fulfilled: std::collections::BTreeSet<crate::vm::modules::ModuleId>,
    module_graph_result: Option<Value>,
    module_namespaces: std::collections::BTreeMap<crate::vm::modules::ModuleId,Value>,
    /// Distinct namespace identity for `import defer * as ns`; rooted and
    /// remapped alongside eager namespaces under moving GC.
    pub(crate) module_deferred_namespaces: std::collections::BTreeMap<crate::vm::modules::ModuleId,Value>,
    /// Depth checkpoints for synchronous deferred-namespace evaluation.
    /// Only numeric frame counts; all GC roots remain on the real VM stack.
    deferred_eval_depth: Vec<usize>,
    /// Frame depth at which a *callee* (nested-frame) tail-handoff sub-run must
    /// stop: `Some(D-1)` while such a sub-run is in flight, `None` otherwise.
    ///
    /// `None` is the one load-and-test each stop hook pays, so an interpreter
    /// that never armed a sub-run is byte-identical to the pre-primitive one:
    /// the primitive is a no-op until [`Interpreter::resume_baseline_tail_to`]
    /// arms it, and that entry is only reachable from the Tier-1 park path.
    baseline_stop_depth: Option<usize>,
    /// The completion captured at that stop: `Ok` = the callee's return value,
    /// `Err` = the value it threw. Taken exactly once by
    /// [`Interpreter::resume_baseline_tail_to`]; rooted while held
    /// ([`Interpreter::gc_hidden_roots`]) so a collection inside the sub-run
    /// can never drop or move it out from under the capture.
    baseline_stop_result: Option<Result<Value, Value>>,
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
    /// Cache of one immutable fact per canonical semantic Shape ID:
    /// 0 unknown, 1 no numeric property names, 2 contains indexed names.
    /// No object identity/GC reference is cached. Dynamic additions always
    /// transition to a fresh shape ID; own descriptors/prototypes/flags are
    /// still rechecked on every indexed write.
    pub(crate) indexed_shape_name_cache: Vec<u8>,
    pub closure_shape_id: Option<u32>,
    /// The %ThrowTypeError% poison pill (restricted function properties).
    pub(crate) throw_type_error: Option<Value>,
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
    pub builtin_protos: crate::vm::fast_hash::FxHashMap<String, crate::reference::interpreter::ObjectRef>,
    /// Independent ECMAScript realm records in the SAME indexed semantic
    /// heap. Home-realm intrinsics stay strongly rooted across moving GC.
    pub realms: Vec<crate::vm::realms::RealmRecord>,
    /// Realm owning a currently executing native function, if foreign.
    /// Nested builtins restore the previous provenance on return.
    pub(crate) native_call_realm: Option<u32>,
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
    /// Parked ShadowRealm continuations (see `vm/ops_shadowrealm.rs`). One
    /// entry per in-flight `evaluate` / `importValue` / wrapped-function
    /// operation, tagged with the frame depth and PC that is waiting for it so
    /// a stale entry can never be consumed by an unrelated return. Carries no
    /// `Value`, so it needs no GC root family.
    pub(crate) shadowrealm_pending: Vec<crate::vm::ops_shadowrealm::ShadowRealmPark>,
    /// Function id of the ShadowRealm "not directly callable" stub, shared by
    /// every ShadowRealm function object's `fid` slot.
    pub(crate) shadowrealm_stub_fid: Option<u32>,
    /// Cached helper closures used to run observable guest operations
    /// (`CopyNameAndLength`, `ToString`) in a specific realm.
    pub(crate) shadowrealm_helpers: std::collections::HashMap<(u32, String), Value>,
    /// Per-object property attributes (writable, enumerable, configurable)
    /// for own named properties, keyed by (object index, plain key). The
    /// lowerer marks class/object-literal METHODS with a `«m»` key prefix,
    /// which `set_prop_object` strips and records here as non-enumerable
    /// (ES: methods are {writable: true, enumerable: false, configurable:
    /// true}); everything else defaults to (true, true, true).
    pub property_attrs: crate::vm::fast_hash::PropertyAttrs,
    /// Per-`fid` closure construction cache. Everything cached here is a
    /// pure function of the bytecode function's name marker, so it is
    /// computed once per function and reused for every closure object
    /// built from it — closure creation is a hot path (a loop that builds
    /// one closure per iteration pays it millions of times). Object
    /// references are deliberately NOT cached: compaction may relocate
    /// them. Invalidated when the module arena is replaced.
    pub(crate) closure_meta: Vec<Option<crate::vm::ops_calls::ClosureMeta>>,
    /// Identity of the module arena `closure_meta` was built for.
    pub(crate) closure_meta_mod: usize,
    /// Per-`fid` call-path flags (strictness, generator), for the same
    /// reason as `closure_meta`: both are parsed out of the function name
    /// marker on every call otherwise.
    pub(crate) call_flags: Vec<Option<crate::vm::ops_calls::CallFlags>>,
    /// Identity of the module arena `call_flags` was built for.
    pub(crate) call_flags_mod: usize,
    /// Per-`fid` "this frame must retain its argument list" bit: 0 unknown,
    /// 1 needs, 2 does not. A body "needs" its argument list when it contains
    /// `RestArgs`/`MakeArguments`. Pure function of the immutable bytecode,
    /// cached for the same reason as `call_flags`: the register-call fast path
    /// decides argument retention once per (module arena, fid) instead of
    /// rescanning the callee body on every call.
    pub(crate) arg_retention: Vec<u8>,
    /// Identity of the module arena `arg_retention` was built for.
    pub(crate) arg_retention_mod: usize,
    /// One-entry memo for the plain-return fast path: `(arena, fid)` →
    /// "this body is neither a generator nor an async function, so an
    /// ordinary `Ret` delivers its value to the call site unchanged".
    ///
    /// Derived from the SAME per-`fid` `CallFlags` the general
    /// `pop_return` reads (name markers, arena-guarded), so a miss
    /// re-derives the identical predicate; the memo only spares the hot
    /// return path the `call_flags_for` lookup. Reset with `arg_retention`
    /// whenever the installed module arena changes identity.
    pub(crate) ret_plain_mod: usize,
    pub(crate) ret_plain_fid: u32,
    pub(crate) ret_plain: bool,
    /// One-entry memos for the register-call hot path. Each caches a value
    /// that is a PURE function of its key, so a hit can never disagree with a
    /// fresh derivation (a stale key simply misses):
    ///  * `rc_obj`/`rc_obj_shape` identify the last `Value::Object` callee
    ///    (heap index + immutable shape id); `rc_plain` is that shape's
    ///    `["fid","env"]`-prefix classification. A shape's field names are
    ///    immutable, so the classification depends only on the shape id, and
    ///    the heap index only guards against a different object.
    ///  * `ret_dst_memo` caches `plain_return_dst(module, func, pc)` — a pure
    ///    read of the immutable bytecode — keyed by module-arena identity,
    ///    function index and packed PC, so the return path skips re-decoding
    ///    the caller's call instruction on every return.
    /// `JX_VM_CALLMEMO=0` restores the un-memoised derivations for an
    /// in-artifact A/B.
    pub(crate) callmemo_on: bool,
    pub(crate) rc_obj: usize,
    pub(crate) rc_obj_shape: u32,
    pub(crate) rc_plain: bool,
    pub(crate) rc_obj_valid: bool,
    pub(crate) ret_dst_memo: Option<(usize, u32, u64, Option<Reg>)>,
    /// Plain-return fast path enabled (default ON). `JX_VM_CALLFAST=0`
    /// routes every return through the canonical `completion_transfer` /
    /// `pop_return` chain, so ONE artifact A/Bs against itself.
    pub(crate) call_fast_on: bool,
    /// How many returns took the plain-return lane. Test builds only: it
    /// exists so a unit test can prove the lane is REACHABLE (a lane that
    /// never fires is a silent no-op), and costs nothing in a release build.
    #[cfg(test)]
    pub(crate) fast_return_hits: u64,
    /// Per-bytecode-site own-DATA inline-cache sidecar, parallel to
    /// `module.functions`.
    ///
    /// Runtime-owned, NEVER serialized and NEVER a field of
    /// `BytecodeFunction` (that struct stays plain, immutable data). One
    /// `FunctionIc` per compiled function: the precomputed flat-PC site index
    /// plus the mutable `InlineCacheSlot` state the fast lane reads. Rebuilt
    /// from scratch whenever the installed module arena changes identity —
    /// module replacement, dynamic `eval`/`Function` merging, isolate
    /// teardown — so a stale site can never be read against a different
    /// instruction stream.
    pub(crate) ic_sites: Vec<Option<Box<FunctionIc>>>,
    /// Environment-binding site facts (see [`EnvBindSite`]): a
    /// `GetEnv`/`GetEnvStrict`/`SetEnvRef` site resolves its name to a
    /// record slot ONCE instead of walking the chain and probing the
    /// record's field list on every execution.
    pub(crate) env_bind_sites: Vec<EnvBindSite>,
    /// Identity (`Rc::as_ptr`) of the module arena `ic_sites` was built for.
    pub(crate) ic_sites_mod: usize,
    /// Predecoded (fixed-width, flattened) form of each compiled function,
    /// built lazily on first execution — VM plan P4.
    ///
    /// Same ownership discipline as `ic_sites`: runtime-only, never
    /// serialized, dropped wholesale when the installed module arena changes
    /// identity (dynamic `eval`/`Function` merging and module loading install
    /// a brand-new `Rc<BytecodeModule>`; the only in-place `Rc::make_mut`
    /// writes the scalar `entry` field, never an instruction stream). Each
    /// entry additionally re-validates its structural fingerprint against the
    /// live function before use, so a stale decode is impossible.
    pub(crate) decoded: crate::vm::bytecode::DecodedArena,
    /// Per-function decode entries, indexed by function id. `None` until the
    /// function first executes.
    pub(crate) decoded_entries: Vec<Option<crate::vm::bytecode::DecodedEntry>>,
    /// Identity (`Rc::as_ptr`) of the module arena `decoded` was built for.
    /// Doubles as the arena generation: `decoded_key_mod` (below) holds the
    /// same value, so a mismatch invalidates both the cached block span and
    /// the arena itself.
    pub(crate) decoded_mod: usize,
    /// Cached block resolution the inner dispatch loop walks: the function
    /// id, block id and module identity `decoded_block_span` was resolved
    /// for. A pure opcode never changes any of them, so a run of pure
    /// opcodes in one block resolves the span once instead of per step.
    pub(crate) decoded_key_fid: u32,
    pub(crate) decoded_key_block: u32,
    pub(crate) decoded_key_mod: usize,
    /// Flat index of the cached block's first instruction, and its length.
    pub(crate) decoded_block_span: (u32, u32),
    /// Recent block spans for the current immutable module arena.
    decoded_span_cache: [Option<(u32, u32, (u32, u32))>; 8],
    /// Kill switch for the predecoded dispatch epoch (`JX_VM_PREDECODE=0`).
    ///
    /// The defined fallback of the freeze rule: with it off, `exec_inner`
    /// calls the canonical `step_instr_cached` directly and the epoch is
    /// never entered, which is exactly the pre-P4 behaviour. Read once at
    /// construction, so the hot path pays nothing for it.
    pub(crate) predecode_on: bool,
    /// Kill switch for the per-bytecode-site own-DATA IC (`JX_VM_SITE_IC=0`).
    ///
    /// The defined fallback of the freeze rule: with it off, every site
    /// answers `None` and the unchanged generic lane
    /// (`try_fast_ordinary_own_load_name` / `vm_fast_ordinary_own_store_slot`)
    /// runs, which is exactly the pre-optimisation behaviour. It is read once
    /// at construction, never per access.
    pub(crate) ic_site_ic_on: bool,
    /// Enables the per-site IC hit/miss counters (`JX_PROPERTY_IC_STATS`).
    /// Read once at construction, so the hot path pays one predictable branch
    /// rather than a thread-local probe.
    pub(crate) ic_stats_on: bool,
    /// Per-site IC fast-path hits (diagnostic only).
    pub(crate) ic_site_hits: u64,
    /// Per-site IC fast-path misses (diagnostic only).
    pub(crate) ic_site_misses: u64,
    /// Temporal built-in function deletion tracked by stable method/key identity.
    pub object_static_storage: Option<ObjectRef>,
    /// Compiled RegExp slots keyed by the canonical heap object identity; never a second object/runtime.
    pub(crate) regexp_slots: std::collections::HashMap<usize,std::sync::Arc<crate::runtime::regexp::Regex>>,
    pub(crate) legacy_regexp_state:LegacyRegExpState,
    /// Native Temporal slots belong to the existing canonical heap owners.
    pub(crate) temporal_epoch_slots: std::collections::HashMap<usize,crate::runtime::temporal::NativeTemporal>,
    /// Observable native static properties are canonical heap objects, not a parallel object runtime.
    ///
    /// Every probe of this map is on the hot builtin path — one per
    /// `Number.isInteger`/`Date.now`/`Array.isArray`/`String.fromCharCode`
    /// read and one per expando-bag test — and the key is a short intrinsic
    /// name (`"Number"`, `"«expando»Number"`). SipHash-1-3 showed up as 4.9%
    /// of a `Number.isInteger` read loop purely hashing those few bytes; the
    /// FxHash build hasher is the one the VM's other name-keyed side tables
    /// already use (`vm::fast_hash`). The map still compares keys on every
    /// probe, and only engine-generated names are ever inserted, so the
    /// collision-resistance SipHash buys is worth nothing here.
    pub(crate) native_static_objects:
        std::collections::HashMap<String,ObjectRef,crate::vm::fast_hash::FxBuildHasher>,
    /// Weak-keyed native own-property owners for Intl bound format/compare
    /// functions. The formatter key is not itself a GC root. The collector
    /// traces this sidecar iff its formatter becomes reachable.
    pub(crate) intl_bound_function_objects: std::collections::HashMap<(String,ObjectRef),ObjectRef>,
    /// WeakRef weak targets are NOT ordinary heap fields and are NOT roots.
    /// The key is the real WeakRef instance; the optional target is cleared
    /// by the canonical VM collector when unmarked, then both are relocated.
    pub(crate) weak_ref_targets: std::collections::HashMap<ObjectRef,Value>,
    /// ECMAScript AddToKeptObjects: targets constructed/dereferenced in this
    /// job remain rooted until the next job checkpoint. Cleared at the
    /// script/job boundary, never mid-frame.
    pub(crate) weak_kept_alive: Vec<Value>,
    /// Weak targets and unregister tokens for live FinalizationRegistry
    /// owners. Held values are traced conditionally while their owner is live.
    pub(crate) finalization_records: std::collections::HashMap<ObjectRef,
        Vec<crate::vm::ops_finalization::FinalizationRegistration>>,
    /// Host cleanup jobs generated only after genuine VM GC finds a dead
    /// target. Callback and holdings remain rooted until job execution.
    pub(crate) finalization_pending: std::collections::VecDeque<
        crate::vm::ops_finalization::FinalizationCleanup>,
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
    /// One-shot gate for previously validated native state.
    native_continuation_ready: bool,
    /// This VM instance is now owned by one already-entered native program;
    /// public run() may not restart that program after an effect or exception.
    native_execution_observed: bool,
    /// Opt-in, source-verified pure-loop binding; never trusted by name alone.
    #[cfg(feature="llvm-backend")]
    pub(crate) verified_spp_source: Option<crate::vm::spp_fill_pairs_entry::FillPairsSourceBinding>,
    /// Set by `unwind` when an exception escapes a resumed generator body:
    /// the value to raise at the `next()`/`throw()` call site (the frame
    /// stack is already back to the parked caller).
    gen_escape: Option<Value>,
    /// The one `{value, done}` iterator-result record a `for-of` STEP over a
    /// guest-visible Map/Set iterator rewrites in place instead of allocating
    /// (see `ops_iter::vm_collection_iterator_next`). Only a `for-of` step can
    /// name it — the record never reaches guest code — so reuse is
    /// unobservable. Held between steps, therefore a hidden GC root
    /// (`gc_hidden_roots`) and relocated by `remap_promise_jobs`.
    pub(crate) iter_step_result: Option<Value>,
    /// Memoized constant-pool method keys for `CallMethodConst`, one
    /// direct-mapped slot per hashed (function, constant) pair.
    ///
    /// A compiled function's constant pool is immutable, so the `Value` a
    /// `CallMethodConst` key denotes is identical on every execution. The
    /// `Const`/`Str` arm gets that for free — its destination register keeps
    /// an equal String, so a hot loop allocates once — but a constant-pool
    /// key has no register to reuse, and the generic [[Get]] path
    /// materializes the key TWICE (`Value::String`, then `PropKey::Name`).
    /// Without this memo every method call would pay two allocate/copy/free
    /// cycles: on richards-5k that is 610k allocations, which measured
    /// SLOWER than the `Str` it replaced.
    ///
    /// The slot holds `Rc<Value>`, so a hit is one refcount bump and the
    /// shared call path receives the key by reference — no copy at all. Each
    /// hit is validated against the live pool, so a rebuilt module can never
    /// serve a stale key; a collision simply re-materializes.
    method_key_memo: Vec<Option<(u32, ConstIdx, std::rc::Rc<Value>)>>,
    /// Direct-mapped memo of const-pool *property-key* `Value`s (see
    /// `const_key_value`). A `SharedString` clone is one refcount bump, so a
    /// hot `GetPropConst`/`SetPropConst` site that misses the own-data IC no
    /// longer re-materializes its key on every execution. A hit is validated
    /// against the live pool (the caller hands over the constant it just read),
    /// so a rebuilt module arena can never be served a stale key; a collision
    /// simply re-materializes.
    const_key_memo: Vec<Option<(u32, ConstIdx, crate::runtime::shared_string::SharedString)>>,
    /// Env-gated opcode-family execution census (`JX_VM_OPCOUNTS`). Read once
    /// per interpreter so the hot loop pays one plain bool load instead of an
    /// environment lookup per instruction. Off by default: the branch is
    /// perfectly predicted and no counter is touched.
    vm_op_counts: bool,
    /// Diagnostics only: actual predecoded block-span lookups, not an
    /// estimate from emitted bytecode or the opcode-family census.
    vm_decode_stats: bool,
    vm_decode_cache_hits: u64,
    vm_decode_cache_misses: u64,
    /// Per-function saturating execution feedback (entry + backedge counters).
    ///
    /// Same ownership discipline as `ic_sites`: runtime-only, never
    /// serialized, dropped wholesale when the installed module arena changes
    /// identity (dynamic `eval`/`Function` merging and module loading install
    /// a brand-new `Rc<BytecodeModule>`; the only in-place `Rc::make_mut`
    /// writes the scalar `entry` field, never an instruction stream). Each
    /// entry re-validates its structural fingerprint against the live
    /// function before use.
    ///
    /// The counters are ADVISORY: every consumer maps "not hot yet" onto the
    /// unchanged generic lane, so a stale or wrong counter can only cost
    /// speed, never correctness.
    ///
    /// DELIBERATELY THE LAST FIELD GROUP in this struct: `Interpreter` is
    /// large and the dispatch loop touches `decoded`, `decoded_key_*` and
    /// `decoded_block_span` on every instruction, so inserting fields anywhere
    /// else shifts those onto different cache lines and costs more than the
    /// whole sidecar does. Appending leaves every pre-existing field exactly
    /// where it was.
    pub(crate) feedbacks: Vec<Option<Box<crate::vm::bytecode::FunctionFeedback>>>,
    /// Identity (`Rc::as_ptr`) of the module arena `feedbacks` was built for.
    pub(crate) feedback_mod: usize,
    /// Cached sidecar resolution the branch arms read: the function id, the
    /// arena identity and the index into `feedbacks` the last lookup resolved.
    ///
    /// A pure opcode never changes any of them, and a branch never changes the
    /// function it is in, so a run of branches in one body resolves the
    /// sidecar once instead of per branch. Same discipline as
    /// `decoded_key_fid`/`decoded_key_block` for the block-span cache: the
    /// slow path re-validates the structural fingerprint, so a stale index is
    /// impossible.
    pub(crate) feedback_key_fid: u32,
    pub(crate) feedback_key_mod: usize,
    pub(crate) feedback_idx: usize,
    /// The same one-entry memo for the FUNCTION-ENTRY counter, kept separate
    /// from the backedge memo above.
    ///
    /// Both counters live in the same per-`fid` sidecar, but they are noted
    /// from different points of a call: the backedge memo is refreshed while
    /// the CALLER's body runs (its loop branches), the entry memo when a
    /// callee is pushed. Sharing one memo made an ordinary `loop { f() }`
    /// alternate `fid` between the caller and the callee on every iteration,
    /// so both notes missed and re-resolved the sidecar — two out-of-line
    /// `feedback_resolve` walks per call. One memo each turns that into two
    /// memo hits.
    pub(crate) fb_entry_key_fid: u32,
    pub(crate) fb_entry_key_mod: usize,
    pub(crate) fb_entry_idx: usize,
    /// Kill switch for the whole feedback sidecar (`JX_VM_FEEDBACK=0`).
    ///
    /// The defined fallback of the freeze rule: with it off, no counter is
    /// touched, the predecoded arena carries no site map, and every property
    /// access resolves its site exactly as it did before this sidecar
    /// existed. Read once at construction, so the hot path pays one
    /// predictable branch rather than an environment lookup.
    pub(crate) feedback_on: bool,
    /// Kill switch for the SECOND generation of decoded-epoch lanes
    /// (`JX_VM_EPOCH_LANES2=0`).
    ///
    /// The four shapes it covers — primitive ToBoolean, the
    /// already-canonical `Int`/`String` property key, the exact-`Int32`
    /// arithmetic leaf, and the inlined backedge note — all answer exactly
    /// what the canonical helper answers, and this switch routes every one of
    /// them back through that helper. One artifact can therefore A/B itself:
    /// both arms are the same binary and the same guards, differing only in
    /// this register-resident predicate. Read once at construction and once
    /// per epoch entry, never per instruction.
    pub(crate) epoch_lanes2: bool,
    /// Direct-mapped memo for `builtin_method_uses_this_arg`.
    ///
    /// Every builtin-method call resolves its this-arg rule before it
    /// dispatches; the not-in-list names (`Math.*`, `Reflect.*`, …) walk the
    /// whole match chain each time, so a hot loop pays that fallthrough per
    /// call. The name set is small and fixed, so a hot loop hits the same
    /// slot every iteration. A hit is a cheap prefix hash + one inline
    /// byte-compare; the stored name is compared in full before its verdict
    /// is used, so a collision can only cost a re-walk, never a wrong
    /// receiver. Names are stored inline (no per-entry allocation), so even
    /// a thrashing pair costs a memcpy rather than a malloc. Appended last
    /// so no hot dispatch field moves.
    builtin_this_memo: [BuiltinThisEntry; BUILTIN_THIS_MEMO_SLOTS],
    /// Cached `BigInt`/`«digits»` shape id for the primitive box.
    ///
    /// `vm::ops_bigint::make_bigint` builds one box per BigInt operator
    /// result, and re-interning the same three-part descriptor for each was
    /// a hash plus two vectors per result. Re-validated against the
    /// descriptor before every use, so a reclaimed or reused id can only
    /// cost a rebuild. Appended last so no hot dispatch field moves.
    pub(crate) bigint_shape_id: Option<u32>,
    /// Direct-mapped dynamic-key `GetProp` inline cache (see [`PropKeyMemo`]).
    prop_key_memo: Vec<Option<PropKeyMemo>>,
    /// Kill switch for that IC (`JX_VM_PROPKEY_IC=0`).
    epoch_propkey_ic: bool,
    /// Deferred digits of a BigInt that a fused `BigInt(x)` call produced.
    ///
    /// `make_bigint` boxes the digits as a heap object holding a
    /// `SharedString`: three allocations per call. The overwhelmingly common
    /// consumer is the arithmetic opcode that immediately follows
    /// (`s += BigInt(i)` lowers to `Call BigInt; Add`), and it needs only the
    /// DIGITS. So the call leaves them here as an `i64` and writes no register
    /// at all; the arithmetic arm consumes them and boxes only its own result.
    ///
    /// The register named here therefore holds a STALE value until
    /// [`Self::materialize_pending_bigint`] runs. That happens at every epoch
    /// re-resolution point, on every exit from the epoch, at
    /// `step_instr_cached`'s entry, and before every instruction that
    /// [`Self::epoch_pending_step`] does not name — so no call, store, return,
    /// native hand-off or error dump can observe the stale slot.
    pending_bigint: Option<(Reg, i64)>,
    /// True while [`Self::decoded_epoch`] is on the stack.
    ///
    /// Only that dispatcher guarantees a materialisation point before the next
    /// instruction, so only it may defer a BigInt; the single-step dispatcher
    /// boxes the result exactly as before.
    epoch_active: bool,
}

/// Number of direct-mapped `CallMethodConst` key slots. A real function has
/// a handful of literal method keys, so 256 slots keeps the side table at a
/// few KiB and makes collisions vanishingly rare; a collision costs one
/// re-materialization, never a wrong answer.
const METHOD_KEY_MEMO_SLOTS: usize = 256;

/// Number of direct-mapped const-pool property-key slots (see
/// `const_key_value`). Property sites outnumber method-call sites by an order
/// of magnitude, so this table is four times `METHOD_KEY_MEMO_SLOTS`; a
/// collision costs one re-materialization, never a wrong answer.
const CONST_KEY_MEMO_SLOTS: usize = 1024;

/// Direct-mapped slot count for the dynamic-key `GetProp` inline cache.
const PROP_KEY_MEMO_SLOTS: usize = 512;

/// One resolved dynamic-key `GetProp` site: the exact key string and the
/// immutable receiver shape it named, plus the own-data slot that shape
/// binds the key to. Re-proved against the live heap on every hit (see
/// [`Interpreter::epoch_prop_key_load`]).
#[derive(Clone)]
struct PropKeyMemo {
    owner: u64,
    fid: u32,
    flat: u32,
    key: crate::runtime::shared_string::SharedString,
    shape: u32,
    slot: u32,
}

/// Direct-mapped `builtin_method_uses_this_arg` memo slots. A power of two
/// so the slot is a mask, not a modulo. 512 keeps the small fixed builtin
/// name set collision-free on the hot methods while the side table stays a
/// few KiB; a collision re-walks the match, never mis-answers.
const BUILTIN_THIS_MEMO_SLOTS: usize = 512;

/// Longest builtin method name cached inline. Every hot name (`Math.floor`,
/// `Array.map`, `String.split`, …) is well under this; longer names are rare
/// and never hot, so they resolve directly and keep the table tiny.
const BUILTIN_THIS_INLINE: usize = 24;

/// One inline memo entry: a builtin method name (≤ `BUILTIN_THIS_INLINE`
/// bytes), its length (`0` marks an empty slot), and the cached verdict.
#[derive(Clone, Copy)]
struct BuiltinThisEntry {
    name: [u8; BUILTIN_THIS_INLINE],
    len: u8,
    uses_this: bool,
}

impl Default for BuiltinThisEntry {
    fn default() -> Self {
        BuiltinThisEntry { name: [0u8; BUILTIN_THIS_INLINE], len: 0, uses_this: false }
    }
}

/// Opcode-family execution counters, one slot per `Opcode` variant.
/// Diagnostic only: enabled by `JX_VM_OPCOUNTS`, dumped by `exec` when the
/// run finishes. Relaxed atomics — the counts are a census, never a
/// synchronization point, and the VM is single-threaded per instance.
static VM_OP_COUNTS: [std::sync::atomic::AtomicU64; VM_OPCODE_SLOTS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; VM_OPCODE_SLOTS];

/// Number of `Opcode` variants in `src/vm/opcodes.rs` (111 at the time this
/// census was added). A table this size is 888 bytes of BSS and is only
/// touched when `JX_VM_OPCOUNTS` is set.
const VM_OPCODE_SLOTS: usize = 114;

/// Family label for a census slot index, in `Opcode` discriminant order.
fn vm_opcode_label(slot: usize) -> &'static str {
    const NAMES: [&str; VM_OPCODE_SLOTS] = [
        "Const", "Mov", "Undef", "Null", "Bool", "Str", "Tdz", "CheckTDZ",
        "ToBoolean", "ToNumber", "TypeOf", "RefError", "Add", "Sub", "Mul", "Div",
        "Mod", "Neg", "Not", "BitNot", "BitAnd", "BitOr", "BitXor", "Shl",
        "Shr", "UShr", "Pow", "Eq", "Ne", "StrictEq", "StrictNe", "Lt",
        "Le", "Gt", "Ge", "Jmp", "Jcc", "Ret", "LoopPoll", "Break",
        "Continue", "Closure", "Call", "CallThis", "Throw", "Catch", "NewObject", "GetProp",
        "SetProp", "DefineField", "DelProp", "HasProp", "GetProto", "SetProto", "NewArray", "GetElem",
        "SetElem", "ArrayLength", "ArrayPush", "CallMethod", "New", "GetThis", "MakeArguments", "GetSelfClosure",
        "ClosureEnv", "GetEnv", "SetEnv", "StrLen", "StrCharAt", "StrSlice", "IteratorClose", "GetIterator",
        "IteratorDone", "EnumKeys", "SetGlobalEnv", "GetGlobalEnv", "Yield", "YieldStar", "Await", "GenParamBound",
        "NewClass", "SuperProto", "InstanceOf", "SuperCall", "SuperMethodCall", "ToPropKey", "CheckBase", "RestArgs",
        "GetCurEnv", "PushEnv", "EnumOwnKeys", "CallSpread", "CallMethodSpread", "NewSpread", "PushWithEnv", "PopEnv",
        "GetEnvStrict", "DynDelete", "SetEnvStrict", "Eval", "NewArrayHoles", "CallThisSpread", "ToNumeric", "NumericStep",
        "UsingBind", "Dispose", "DisposeSeed", "DisposeEnd", "GetEnvRef", "SetEnvRef", "SetLiteralProto",
        "GetPropConst", "SetPropConst", "CallMethodConst",
    ];
    NAMES[slot.min(VM_OPCODE_SLOTS - 1)]
}

/// Dump the opcode-family census to stderr, largest family first.
/// Only called when `JX_VM_OPCOUNTS` is set.
fn dump_vm_op_counts() {
    use std::sync::atomic::Ordering::Relaxed;
    let mut rows: Vec<(usize, u64)> = VM_OP_COUNTS
        .iter()
        .enumerate()
        .map(|(i, c)| (i, c.load(Relaxed)))
        .filter(|(_, n)| *n > 0)
        .collect();
    if rows.is_empty() {
        return;
    }
    rows.sort_unstable_by(|a, b| b.1.cmp(&a.1));
    let total: u64 = rows.iter().map(|(_, n)| *n).sum();
    eprintln!("JX-VM-OPCOUNTS total={total}");
    for (i, n) in rows {
        eprintln!(
            "JX-VM-OPCOUNT {} {} {:.4}%",
            vm_opcode_label(i),
            n,
            (n as f64) * 100.0 / (total as f64)
        );
    }
}

/// Single source of truth for "a prototype-resolved `BuiltinMethod` must
/// observe the dynamic `this` value of the call, not the placeholder receiver
/// stored when the method was looked up on its prototype".
///
/// A prototype lookup stores a placeholder (often `Null`) receiver inside the
/// `BuiltinMethod`. Generic prototype methods (`Array.prototype.*`,
/// `Object.prototype.*`, ...) are non-strict-generic in the sense that their
/// observable `this` is the receiver of the call site, so both the
/// `CallMethod` arm (via `call_function_value`) and the `CallMethodSpread` arm
/// must substitute the real object operand. Keeping the predicate in ONE place
/// prevents the two call paths from drifting apart (the spread arm previously
/// carried a shorter list, so `a.splice(1,0,...b)` threw
/// "receiver is nullish").
fn builtin_method_uses_this_arg(method: &str) -> bool {
    let effective_method = crate::vm::realms::split_realm_builtin(method)
        .map(|(_, base)| base)
        .unwrap_or(method);
    let use_this_arg = matches!(
        effective_method,
        "ObjectProto.hasOwnProperty"
            | "ObjectProto.propertyIsEnumerable"
            | "ObjectProto.isPrototypeOf"
            | "ObjectProto.toString"
            | "ObjectProto.toLocaleString"
            | "ObjectProto.__proto__get"
            | "ObjectProto.__proto__set"
            | "ObjectProto.__defineGetter__"
            | "ObjectProto.__defineSetter__"
            | "ObjectProto.__lookupGetter__"
            | "ObjectProto.__lookupSetter__"
            | "ObjectProto.valueOf"
            | "Array.forEach" | "Array.some" | "Array.every" | "Array.find" | "Array.findIndex" | "Array.findLast" | "Array.findLastIndex" | "Array.reduce" | "Array.reduceRight" | "Array.map" | "Array.filter" | "Array.flat" | "Array.flatMap" | "Array.concat" | "Array.splice" | "Array.from"
            | "Array.push"
            | "Array.pop"
            | "Array.shift"
            | "Array.unshift"
            | "Array.slice"
            | "Array.join"
            | "Array.toString"
            | "Array.toLocaleString"
            | "Array.sort"
            | "Array.indexOf" | "Array.lastIndexOf" | "Array.includes" | "Array.at"
            | "Array.toReversed" | "Array.toSorted" | "Array.toSpliced" | "Array.with"
            | "Array.of"
            | "Array.reverse" | "Array.fill" | "Array.copyWithin"
            | "String.concat" | "String.includes" | "String.startsWith" | "String.endsWith"
            | "String.repeat" | "String.split" | "String.replace" | "String.replaceAll"
            | "String.match" | "String.search" | "String.matchAll"
            | "String.normalize" | "String.toLowerCase" | "String.toUpperCase"
            | "String.toLocaleLowerCase" | "String.toLocaleUpperCase"
            | "String.localeCompare"
            | "String.charAt"
            | "String.charCodeAt"
            | "String.codePointAt"
            | "String.at"
            | "String.lastIndexOf"
            | "String.isWellFormed"
            | "String.toWellFormed"
            | "String.valueOf" | "Number.valueOf" | "Boolean.valueOf" | "Symbol.valueOf" | "Symbol.toPrimitive" | "Symbol.toString" | "Symbol.get description"
            | "String.indexOf"
            | "String.slice"
            | "String.substring" | "String.substr"
            | "String.split"
            | "String.toString" | "Number.toString" | "Boolean.toString"
            | "Number.toFixed" | "Number.toPrecision" | "Number.toExponential"
            | "ErrorProto.get stack" | "ErrorProto.set stack"
            | "Number.toLocaleString" | "BigInt.toLocaleString"
            | "BigInt.valueOf" | "BigInt.toString"
            | "FunctionProto.bind"
            | "FunctionProto.call"
            | "FunctionProto.apply"
            // Function.prototype.toString is non-generic. Its
            // [[Call]] receiver is the observable thisArg, not
            // the cached BuiltinMethod's stored lookup receiver.
            | "FunctionProto.toString"
            | "FunctionProto.hasInstance"
            | "Generator.next"
            | "Generator.throw"
            | "Generator.return"
            | "Promise.withResolvers"
            | "Promise.try"
            | "Promise.resolve" | "Promise.reject"
            | "Promise.all" | "Promise.allSettled" | "Promise.any" | "Promise.race"
            | "Promise.allKeyed" | "Promise.allSettledKeyed"
            | "Promise.get [Symbol.species]"
            | "AsyncIteratorProto.identity"
            | "AsyncIteratorProto.[Symbol.asyncDispose]"
            | "Map.get [Symbol.species]"
            | "Set.get [Symbol.species]"
            | "Array.get [Symbol.species]"
            | "ArrayBuffer.get [Symbol.species]"
            | "RegExp.get [Symbol.species]"
            | "TypedArray.get [Symbol.species]"
            | "Promise.then"
            | "Promise.catch"
            | "Promise.finally"
            | "TAIterator.next"
            | "TA.values"
            | "TA.keys"
            | "TA.entries"
            | "StringIterator.next"
            | "RegExpStringIterator.next"
            | "ArrayIterator.next"
            | "ArrayProto.values" | "ArrayProto.keys" | "ArrayProto.entries"
            | "StringProto.values"
            | "Error.toString"
    );
    let foreign_this = crate::vm::realms::split_realm_builtin(method)
        .is_some_and(|(_, base)| {
            base.starts_with("RE.get ")
                || matches!(base, "RegExp.test" | "RegExp.exec" | "RegExp.toString" | "RegExp.compile")
        });
    // ECMA-402 intrinsic prototype accessors/methods receive the dynamic
    // ECMAScript this value. Bound format/compare closures instead
    // capture their receiver and ignore call/apply.
    let intl_proto_this = effective_method.starts_with("Intl.")
        && !effective_method.ends_with(".boundFormat")
        && !effective_method.ends_with(".boundCompare");
    use_this_arg
        || foreign_this
        || intl_proto_this
        || effective_method.starts_with("FinalizationRegistryProto.")
        || effective_method.starts_with("WeakRefProto.")
        || effective_method.starts_with("DisposableStackProto.")
        || effective_method.starts_with("AsyncDisposableStackProto.")
        || effective_method.starts_with("AsyncGenerator.")
        || effective_method.starts_with("DataView.")
        || effective_method.starts_with("TA.")
        || effective_method.starts_with("RegExpLegacy.")
        || effective_method.starts_with("AB.get ")
        || effective_method.starts_with("SAB.get ")
        || effective_method.starts_with("DV.get ")
        || effective_method.starts_with("Uint8Proto.")
        || effective_method.starts_with("DateProto.")
        || effective_method.starts_with("StringHTML.")
        || effective_method.starts_with("RE.get ")
        || matches!(effective_method,"RegExp.test"|"RegExp.exec"|"RegExp.toString"|"RegExp.compile"|"RegExp.[Symbol.match]"|"RegExp.[Symbol.search]"|"RegExp.[Symbol.split]"|"RegExp.[Symbol.replace]"|"RegExp.[Symbol.matchAll]"|"RegExpStringIterator.next")
        || matches!(effective_method,"ArrayBuffer.resize"|"SharedArrayBuffer.grow"|"ArrayBuffer.transfer"|"ArrayBuffer.transferToFixedLength"|"ArrayBuffer.transferToImmutable"|"ArrayBuffer.slice"|"SharedArrayBuffer.slice"|"ArrayBuffer.sliceToImmutable")
        || matches!(effective_method,"MapIterator.next"|"SetIterator.next"|"IteratorSelf")
        || effective_method.starts_with("IteratorProto.")
        || effective_method.starts_with("IteratorHelper.")
        || effective_method.starts_with("IteratorWrapper.")
        || ["MapProto.","SetProto.","WeakMapProto.","WeakSetProto."].iter().any(|p|effective_method.starts_with(p))
        || effective_method.starts_with("TemporalGetter.")
        || effective_method.strip_prefix("Temporal.").and_then(|s|s.rsplit_once('.')).is_some_and(|(kind,name)|crate::runtime::temporal::prototype_field_kind(kind,name)==Some(false))
        || matches!(effective_method,"String.trim"|"String.trimStart"|"String.trimEnd"|"String.padStart"|"String.padEnd")
}

/// The `Math` members whose entire definition is `runtime::math::scalar` on
/// an already-numeric argument: a pure `f64 -> f64` function with no argument
/// coercion, no allocation, no exception and no realm dependency.
///
/// The list is the exact complement of the members that are NOT scalar —
/// variadic (`min`/`max`/`hypot`), two-argument (`atan2`/`pow`/`imul`),
/// impure (`random`) and iterable (`sumPrecise`) — so a call to one of these
/// names on a numeric primitive can be answered without leaving the decoded
/// epoch. Returns the member name as a `&'static str`, so a caller never
/// holds a borrow of the callee value it admitted.
#[inline]
fn math_scalar_name(method: &str) -> Option<&'static str> {
    let name = method.strip_prefix("Math.")?;
    Some(match name {
        "abs" => "abs",
        "acos" => "acos",
        "acosh" => "acosh",
        "asin" => "asin",
        "asinh" => "asinh",
        "atan" => "atan",
        "atanh" => "atanh",
        "cbrt" => "cbrt",
        "ceil" => "ceil",
        "clz32" => "clz32",
        "cos" => "cos",
        "cosh" => "cosh",
        "exp" => "exp",
        "expm1" => "expm1",
        "f16round" => "f16round",
        "floor" => "floor",
        "fround" => "fround",
        "log" => "log",
        "log10" => "log10",
        "log1p" => "log1p",
        "log2" => "log2",
        "round" => "round",
        "sign" => "sign",
        "sin" => "sin",
        "sinh" => "sinh",
        "sqrt" => "sqrt",
        "tan" => "tan",
        "tanh" => "tanh",
        "trunc" => "trunc",
        _ => return None,
    })
}

/// A dynamic-import load failure, split exactly where the guest boundary is.
///
/// `Guest` is a rejection the program may observe and catch — node's error
/// kind, message and (when node sets one) `code`; `Internal` is a host fault
/// that must abort, never reach a guest. The split used to be made by parsing
/// an `Err(String)` back into "kind: message", which made a host diagnostic
/// look like a guest error; it is explicit and typed here.
enum DynamicLoadFailure {
    Guest {
        kind: &'static str,
        message: String,
        code: Option<&'static str>,
        resolved: Option<std::path::PathBuf>,
    },
    Internal(String),
}

impl DynamicLoadFailure {
    fn guest(kind: &'static str, message: String) -> Self {
        Self::Guest { kind, message, code: None, resolved: None }
    }
    fn syntax(message: &str) -> Self {
        Self::guest("SyntaxError", message.to_string())
    }
    fn internal(message: String) -> Self {
        Self::Internal(message)
    }
    /// node's `ERR_MODULE_NOT_FOUND`: the module URL does not exist.
    fn missing(resolved: &std::path::Path, importer: &std::path::Path) -> Self {
        Self::Guest {
            kind: "Error",
            message: Interpreter::module_resolution_message("ERR_MODULE_NOT_FOUND", resolved, importer),
            code: Some("ERR_MODULE_NOT_FOUND"),
            resolved: Some(resolved.to_path_buf()),
        }
    }
    /// A read of a module file that exists: node surfaces the system error, so
    /// EACCES keeps its own `code` instead of becoming a host TypeError.
    fn read(path: &std::path::Path, error: &std::io::Error) -> Self {
        if error.kind() == std::io::ErrorKind::PermissionDenied {
            return Self::Guest {
                kind: "Error",
                message: format!("EACCES: permission denied, open '{}'", path.display()),
                code: Some("EACCES"),
                resolved: None,
            };
        }
        Self::guest("Error", error.to_string())
    }
    /// Classify a graph-load failure. Every variant that names a module URL the
    /// host cannot provide becomes node's coded error; a guest-visible
    /// diagnostic keeps its node kind; anything else is internal.
    fn graph(error: crate::vm::modules::GraphLoadError) -> Self {
        use crate::vm::modules::GraphLoadError as Graph;
        match error {
            Graph::Unresolvable { importer, resolved, code, .. } => {
                let importer = importer.canonicalize().unwrap_or(importer);
                Self::Guest {
                    kind: "Error",
                    message: Interpreter::module_resolution_message(code, &resolved, &importer),
                    code: Some(code),
                    resolved: Some(resolved),
                }
            }
            Graph::ResolutionSyntax(message) => Self::syntax(&message),
            Graph::HostResolution(message) => Self::guest("TypeError", message),
            Graph::Unsupported(message) => Self::Internal(message),
        }
    }
}

impl Interpreter {
    /// Diagnostic snapshot of one function's saturating execution feedback.
    ///
    /// Read-only and copy-valued: the mutable sidecar stays private, so no
    /// caller can forge or corrupt a counter. Returns `None` when the function
    /// has never executed (no sidecar was built for it) or is out of range.
    ///
    /// The counters are ADVISORY. Nothing in the engine's semantics reads them
    /// except the hotness gate, and "not hot" always selects the unchanged
    /// generic lane — so this snapshot is a measurement, never a control
    /// surface.
    pub fn feedback_snapshot(&self, fid: u32) -> Option<FeedbackSnapshot> {
        let fb = self.feedbacks.get(fid as usize)?.as_ref()?;
        let mut loop_headers = Vec::new();
        let mut backedges = Vec::new();
        for (block, &is_header) in fb.loop_headers.iter().enumerate() {
            if is_header {
                loop_headers.push(block as u32);
                backedges.push(fb.loop_heat(block as u32));
            }
        }
        Some(FeedbackSnapshot { entries: fb.entries, loop_headers, backedges })
    }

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
            builtin_reentry: 0,
            reusable_guest_regs: Vec::new(),
            reusable_guest_args: Vec::new(),
            done: None,
            root_awaiting: false,
            promise_jobs: std::collections::VecDeque::new(),
            promise_waiters: Vec::new(),
            active_promise_job: None,
            agent_host: None,
            agent_id: None,
            agent_broadcast_callback: None,
            atomics_async_waiters:Vec::new(),
            pending_iop: Vec::new(),
            pending_with_unscopables: Vec::new(),
            rejection_audit: None,
            template_registry: Default::default(),
            module_envs: Default::default(),
            active_module_unit: None,
            module_instantiating:false,
            module_boundary_reached:false,
            module_parked:Default::default(),
            module_graph_stepping:false,
            active_script_path:None,
            plain_dynamic_drain:false,
            in_baseline_op:false,
            module_awaiting:Default::default(),
            module_fulfilled:Default::default(),
            module_graph_result:None,
            module_namespaces:Default::default(),
            module_deferred_namespaces:Default::default(),
            deferred_eval_depth:Vec::new(),
            baseline_stop_depth:None,
            baseline_stop_result:None,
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
            indexed_shape_name_cache: Vec::new(),
            closure_shape_id: None,
            throw_type_error: None,
            generator_shape_id: None,
            async_generator_shape_id: None,
            promise_shape_id: None,
            iter_result_shape_id: None,
            bigint_shape_id: None,
            pending_bigint: None,
            epoch_active: false,
            pending_stack: Vec::new(),
            global_env: None,
            builtins_initialized: false,
            next_symbol_id: 1,
            symbol_registry: Default::default(),
            builtin_protos: Default::default(),
            realms: Vec::new(),
            native_call_realm: None,
            module: None,
            eval_cache: crate::vm::eval::EvalCache::new(64),
            uncaught: None,
            property_attrs: Default::default(),
            closure_meta: Vec::new(),
            closure_meta_mod: 0,
            call_flags: Vec::new(),
            call_flags_mod: 0,
            arg_retention: Vec::new(),
            arg_retention_mod: 0,
            ret_plain_mod: 0,
            ret_plain_fid: u32::MAX,
            ret_plain: false,
            callmemo_on: callmemo_enabled(),
            rc_obj: usize::MAX,
            rc_obj_shape: 0,
            rc_plain: false,
            rc_obj_valid: false,
            ret_dst_memo: None,
            call_fast_on: call_fast_enabled(),
            #[cfg(test)]
            fast_return_hits: 0,
            ic_sites: Vec::new(),
            env_bind_sites: vec![EnvBindSite::default(); ENV_BIND_SITES],
            ic_sites_mod: 0,
            decoded: crate::vm::bytecode::DecodedArena::default(),
            decoded_entries: Vec::new(),
            decoded_mod: 0,
            decoded_key_fid: u32::MAX,
            decoded_key_block: u32::MAX,
            decoded_key_mod: 0,
            decoded_block_span: (0, 0),
            decoded_span_cache: [None; 8],
            predecode_on: std::env::var_os("JX_VM_PREDECODE").as_deref() != Some(std::ffi::OsStr::new("0")),
            ic_site_ic_on: std::env::var_os("JX_VM_SITE_IC")
                .map(|v| v != "0" && !v.is_empty())
                .unwrap_or(true),
            ic_stats_on: std::env::var_os("JX_PROPERTY_IC_STATS").is_some(),
            ic_site_hits: 0,
            ic_site_misses: 0,
            object_static_storage: None,
            regexp_slots: std::collections::HashMap::new(),
            legacy_regexp_state:LegacyRegExpState::default(),
            temporal_epoch_slots: std::collections::HashMap::new(),
            native_static_objects: std::collections::HashMap::default(),
            intl_bound_function_objects: std::collections::HashMap::new(),
            weak_ref_targets: std::collections::HashMap::new(),
            weak_kept_alive: Vec::new(),
            finalization_records: std::collections::HashMap::new(),
            finalization_pending: std::collections::VecDeque::new(),
            temporal_builtin_deleted: std::collections::HashSet::new(),
            deleted_builtin_props: std::collections::HashSet::new(),
            suspended_gens: std::collections::HashMap::new(),
            gen_run: None,
            gen_parked: false,
            native_continuation_ready: false,
            native_execution_observed: false,
            #[cfg(feature="llvm-backend")]
            verified_spp_source: None,
            gen_escape: None,
            iter_step_result: None,
            shadowrealm_pending: Vec::new(),
            shadowrealm_stub_fid: None,
            shadowrealm_helpers: std::collections::HashMap::new(),
            vm_op_counts: std::env::var_os("JX_VM_OPCOUNTS").is_some(),
            vm_decode_stats: std::env::var_os("JX_VM_DECODE_STATS").is_some(),
            feedbacks: Vec::new(),
            feedback_mod: 0,
            feedback_key_fid: u32::MAX,
            feedback_key_mod: 0,
            feedback_idx: usize::MAX,
            fb_entry_key_fid: u32::MAX,
            fb_entry_key_mod: 0,
            fb_entry_idx: usize::MAX,
            feedback_on: std::env::var_os("JX_VM_FEEDBACK")
                .map(|v| v != "0" && !v.is_empty())
                .unwrap_or(true),
            epoch_lanes2: std::env::var_os("JX_VM_EPOCH_LANES2").as_deref()
                != Some(std::ffi::OsStr::new("0")),
            vm_decode_cache_hits: 0,
            vm_decode_cache_misses: 0,
            method_key_memo: vec![None; METHOD_KEY_MEMO_SLOTS],
            const_key_memo: vec![None; CONST_KEY_MEMO_SLOTS],
            prop_key_memo: vec![None; PROP_KEY_MEMO_SLOTS],
            epoch_propkey_ic: std::env::var_os("JX_VM_PROPKEY_IC").as_deref()
                != Some(std::ffi::OsStr::new("0")),
            builtin_this_memo: [BuiltinThisEntry::default(); BUILTIN_THIS_MEMO_SLOTS],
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

    /// Release only VM-semantic receipt tokens consumed by a rejected
    /// transfer. The existing Heap checks owner, generation and liveness;
    /// physically native GcHandle tokens remain with their producer.
    fn release_abandoned_native_receipts(
        &mut self, receipts: &[(ObjectRef, crate::runtime::value::CanonicalRoot)]
    ) {
        let mut seen=std::collections::HashSet::new();
        for (_,root) in receipts {
            if seen.insert(*root) && self.heap.resolve_root(*root).is_some(){
                self.heap.release_root(*root);
            }
        }
    }

    /// Enter a callback on the *existing* VM's current function arena, after
    /// its setup script has finished. This is used by a real Test262 agent
    /// thread and preserves all closure/env/heap identities.
    pub(crate) fn vm_agent_invoke(&mut self, callback:Value, args:Vec<Value>) -> Result<(),String>{
        if !self.frames.is_empty(){return Err("agent callback requires completed setup script".into());}
        let module=self.module.clone().ok_or("agent callback missing bytecode arena")?;
        match self.call_function_value(&module,callback,Value::Undefined,args)?{
            crate::vm::ops_async::BuiltinOutcome::Direct(_)=>{},
            crate::vm::ops_async::BuiltinOutcome::Pushed=>{self.exec()?;},
            crate::vm::ops_async::BuiltinOutcome::Raise(e)=>return Err(format!("agent callback raised {e:?}")),
        }
        Ok(())
    }

    /// A true native-compiled -> guest-JX-VM callback, using the SAME
    /// register-bytecode VM and the existing prepare_call/exec machinery.
    /// No program-entry replay, no copied interpreter or replacement heap.
    ///
    /// The Metal scalar producer currently admits only a statically proven
    /// primitive-return, zero-argument guest function with no hidden heap
    /// state. General callbacks need actual nested frames and GC stackmaps.
    pub fn execute_verified_guest_call_from_metal(
        &mut self,
        module: &BytecodeModule,
        fid: u32,
    ) -> Result<Value,String> {
        if !self.native_execution_observed || self.native_continuation_ready
            || !self.frames.is_empty() || self.done.is_some()
            || self.global_env.is_some() || !self.realms.is_empty()
            || !self.promise_jobs.is_empty() || !self.promise_waiters.is_empty()
        {
            return Err("native guest call needs an empty same-isolate VM callback slot".into());
        }
        let candidate=module.functions.get(fid as usize)
            .ok_or("native guest callback function outside verified module")?;
        if candidate.param_count!=0 {
            return Err("native guest callback arguments lack machine evidence".into());
        }
        if let Some(active)=self.module.as_ref() {
            if crate::vm::native_transfer::verified_bytecode_hash(active) !=
                crate::vm::native_transfer::verified_bytecode_hash(module)
            {
                return Err("native guest callback bytecode identity mismatch".into());
            }
        }
        self.module=Some(Rc::new(module.clone()));
        self.prepare_call(module,Value::Closure{func:fid as usize,env:0},
                          Value::Undefined,None,Vec::new())?;
        self.exec()
    }

    /// Bridge the complete EXISTING JX-VM semantic reference graph into the
    /// *one* native GcHeap for a compiled allocating safepoint.
    ///
    /// The native collector cannot infer the dynamic JS references stored
    /// in HeapObject.fields: Vec<Value>, prototype links, property
    /// descriptors, index accessors, or generator/Promise hidden records
    /// from the fixed-shape native payload bytes. Reuse exactly the VM's
    /// own mark graph and VM root census, then pin every reachable migrated
    /// physical ordinary object before the native copying collector runs.
    ///
    /// This is a conservative stop-the-world bridge, not a claim that
    /// post-register-allocation derived machine pointers are supported.
    /// Callers must release EVERY returned native alias after the GC poll.
    /// No semantic ObjectRef is ever cast to a GcHandle.
    pub fn pin_native_gc_graph_for_safepoint(
        &mut self,
        compiled_roots:&[crate::runtime::value::CanonicalRoot],
    ) -> Result<Vec<crate::gc::generational::GcHandle>,String> {
        let hidden=self.gc_hidden_roots();
        let mut roots=crate::vm::helpers::gather_vm_roots(self,&hidden);
        for root in compiled_roots {
            let obj=self.heap.resolve_root(*root)
                .ok_or("native GC safepoint: foreign, released or stale canonical root")?;
            roots.push(obj);
        }
        // The SAME tracer the semantic moving collector uses, including
        // out-of-line Vec<Value> children and ordinary property prototype,
        // descriptor, index and mapped-argument edges.
        let live=self.heap.mark_reachable(&roots);
        let mut native_handles=Vec::new();
        for (index,is_live) in live.into_iter().enumerate() {
            if !is_live {continue;}
            if let Some(handle)=self.heap.pin_physical_root(
                crate::reference::interpreter::ObjectRef(index)
            ) {
                native_handles.push(handle);
            }
        }
        Ok(native_handles)
    }

    /// Fail-closed marker set immediately before starting compiled native
    /// execution. Even a malformed/absent native transfer cannot authorize
    /// replay of an entry function after observable native effects.
    pub fn forbid_native_replay_after_entry(&mut self) {
        self.native_execution_observed = true;
    }

    /// Versioned Metal V2 preflight. This does NOT replace the current
    /// native-to-VM receiver: it only checks the finalized physical register
    /// evidence and physical ownership before using install_native_vm_exit.
    /// Until native GcHeap objects can be decoded as canonical VM Values,
    /// object-bearing transfers are rejected with the producer retaining its
    /// native GcHandle receipts. Semantic VM roots are consumed on failure.
    pub fn install_native_vm_exit_v2(
        &mut self,
        module: &BytecodeModule,
        exit: crate::vm::native_transfer::NativeVmExit,
        evidence: crate::vm::native_transfer::NativeV2ProducerEvidence,
        installed_artifact_hash: [u8; 32],
        physical_heap: &crate::runtime::heap::Heap,
    ) -> Result<(), String> {
        // Native execution has already begun; a V2 failure is terminal.
        self.native_execution_observed=true;
        if let Err(reason)=evidence.validate_for_vm(
            &exit, installed_artifact_hash, physical_heap
        ){
            self.release_abandoned_native_receipts(&exit.canonical_roots);
            return Err(reason);
        }
        self.install_native_vm_exit(module,exit)
    }

    /// Physically rooted compiled-object V2 entry, kept separate from the
    /// accepted scalar receiver. Reject if the supplied GcHandle resolves
    /// to a *different* ordinary VM object's address, even in the same heap.
    /// Owns and releases submitted semantic roots on ALL failures. The Metal
    /// producer still owns/relinquishes its independently pinned native aliases.
    pub fn install_native_vm_exit_v2_rooted(
        &mut self,
        module: &BytecodeModule,
        exit: crate::vm::native_transfer::NativeVmExit,
        evidence: crate::vm::native_transfer::NativeV2ProducerEvidence,
        installed_artifact_hash: [u8; 32],
    ) -> Result<(), String> {
        self.native_execution_observed = true;
        let preflight=(|| {
            let physical = self.heap.native_physical_heap()
                .ok_or("native V2 rooted transfer lacks an actual VM native GcHeap")?;
            evidence.validate_rooted_for_vm(&exit,installed_artifact_hash,physical)?;
            if evidence.physical_roots.len()!=exit.canonical_roots.len(){
                return Err("native V2 canonical/physical receipt count mismatch".to_string());
            }
            for ((obj,root),alias) in exit.canonical_roots.iter()
                .zip(evidence.physical_roots.iter())
            {
                if self.heap.resolve_root(*root)!=Some(*obj){
                    return Err("native V2 semantic root does not name the claimed object".into());
                }
                let current=self.heap.pin_physical_from_canonical_root(*root)
                    .ok_or("native V2 root is not physically owned ordinary object")?;
                let native=self.heap.native_physical_heap_mut()
                    .ok_or("native V2 lost the physical heap owner")?;
                let expected=native.resolve_native_handle(current);
                let received=native.resolve_native_handle(*alias);
                let identical=expected.is_some() && expected==received;
                let released=native.release_native_handle(current);
                if !released || !identical {
                    return Err("native V2 physical alias does not belong to its canonical VM object".into());
                }
            }
            Ok(())
        })();
        if let Err(reason)=preflight {
            self.release_abandoned_native_receipts(&exit.canonical_roots);
            return Err(reason);
        }
        self.install_native_vm_exit(module,exit)
    }

    /// The exact-V2 receiver for a compiled *caller* which starts a real
    /// synchronous guest Generator and later returns its parked Generator
    /// object. The Generator family still has semantic VM heap ownership;
    /// it must NOT be disguised as a physically migrated ordinary object.
    /// Exactly one native Call and one parked same-module guest function
    /// must be independently proven before consuming the CanonicalRoot.
    pub fn install_native_vm_exit_v2_guest_generator(
        &mut self,
        module:&BytecodeModule,
        exit:crate::vm::native_transfer::NativeVmExit,
        evidence:crate::vm::native_transfer::NativeV2ProducerEvidence,
        installed_artifact_hash:[u8;32],
    )->Result<(),String>{
        self.native_execution_observed=true;
        let preflight=(||{
            // There is no GC handle for the (unmigrated) Generator family.
            // V2 preflight verifies the bytecode/phase/machine locations and
            // one and only one canonical token, NOT a fake physical alias.
            let physical=crate::runtime::heap::Heap::new();
            evidence.validate_guest_generator_for_vm(
                &exit,installed_artifact_hash,&physical
            )?;
            let [(obj,root)]=exit.canonical_roots.as_slice() else {
                return Err("compiled guest Generator lacks exactly one semantic receipt".into());
            };
            if self.heap.resolve_root(*root)!=Some(*obj){
                return Err("compiled guest Generator token belongs to foreign/stale VM".into());
            }
            let h=self.heap.get(*obj);
            if !self.heap.get_shape(h.shape_id).is_some_and(|shape|shape.name=="Generator"){
                return Err("compiled guest Call returned an unproven non-Generator object".into());
            }
            let parked=self.suspended_gens.get(&obj.0)
                .ok_or("compiled guest Generator did not actually suspend")?;
            if !crate::vm::ops_async::is_generator_name(
                &module.functions.get(parked.frame.func as usize)
                    .ok_or("compiled guest Generator function no longer exists")?.name
            ){
                return Err("compiled guest suspended frame has wrong generator kind".into());
            }
            Ok(())
        })();
        if let Err(reason)=preflight{
            self.release_abandoned_native_receipts(&exit.canonical_roots);
            return Err(reason);
        }
        self.install_native_vm_exit(module,exit)
    }

    /// Resume the SAME parked synchronous Generator returned by compiled
    /// Metal. The callee body executes only when next() is requested. This
    /// is a cross-tier lifetime/continuation check, not native codegen for
    /// the generator body itself.
    pub fn resume_native_guest_generator_next(
        &mut self,gen:&Value,input:Value
    )->Result<(Value,bool),String>{
        let id=crate::vm::ops_async::generator_object_id(gen)?;
        if !self.suspended_gens.contains_key(&id){
            return Err("native guest Generator no longer has a parked continuation".into());
        }
        if let Some(thrown)=self.resume_generator(gen,input)? {
            return Err(format!("native guest Generator escaped with {thrown:?}"));
        }
        self.gen_take_answer(crate::reference::interpreter::ObjectRef(id))
    }

    /// Install a previously executed native region's exact logical VM state.
    /// The full interpreter Frame (not the legacy VmFrame skeleton) owns
    /// getters, proxies, lexical captures, iterator close, constructor, and
    /// generator/promise continuations, including moving-GC root tracing.
    ///
    /// This is a typed VM receiver, NOT the missing native machine ABI symbol.
    pub fn install_native_vm_exit(
        &mut self,
        module: &BytecodeModule,
        exit: crate::vm::native_transfer::NativeVmExit,
    ) -> Result<(), String> {
        use crate::vm::native_transfer::{validate_native_vm_exit,verified_bytecode_hash,NativeResumePhase};
        // This API consumes the producer's root receipts. On any failure,
        // release every valid submitted token exactly once. The native
        // producer has already performed effects and must not retry from
        // entry. Foreign-heap tokens cannot be released through this heap.
        self.native_execution_observed=true;
        let idle=self.frames.is_empty() && self.done.is_none() &&
            !self.root_awaiting && !self.native_continuation_ready &&
            self.pending_stack.is_empty() &&
            self.active_promise_job.is_none() &&
            self.promise_jobs.is_empty() &&
            self.promise_waiters.is_empty() &&
            !self.module_instantiating && !self.module_graph_stepping &&
            !self.module_boundary_reached && self.gen_run.is_none();
        let preflight=(||{
            if !idle {
                return Err("native-to-VM continuation rejected: VM realm is not idle".into());
            }
            if let Some(active)=&self.module {
                if verified_bytecode_hash(active)!=verified_bytecode_hash(module){
                    return Err("native-to-VM continuation rejected: installed bytecode realm differs".into());
                }
            }
            validate_native_vm_exit(&exit,module,&self.heap,&self.global_env)
        })();
        if let Err(reason)=preflight{
            self.release_abandoned_native_receipts(&exit.canonical_roots);
            return Err(reason);
        }
        let crate::vm::native_transfer::NativeVmExit {
            frames,pending_finally,phase,canonical_roots,already_printed,..
        }=exit;
        // Install before releasing strong receipts; the collector then
        // scans all real Frame fields and pending completion values.
        self.frames=frames;
        self.pending_stack=pending_finally.into_iter().map(|p|p.map(|p|PendingUnwind{
            completion:p.completion,value:p.value,
            resume_pc:p.resume_pc,target:p.target
        })).collect();
        self.module=Some(Rc::new(module.clone()));
        self.printed=already_printed;
        self.native_continuation_ready=true;
        self.native_execution_observed=true;
        // Keep native receipts pinned while an exceptional completion moves
        // into the VM's handler/finally state. This root ownership transfer
        // must also release tokens on an uncaught-exception failure.
        let unwind_result=if let NativeResumePhase::Throw{value,..}=phase{
            self.unwind(module,value)
        }else{Ok(())};
        let mut released=true;
        for (_,root) in canonical_roots {
            released &= self.heap.release_root(root);
        }
        if !released {
            self.native_continuation_ready=false;
            return Err("native-to-VM continuation: root receipt invalidated during installation".into());
        }
        if unwind_result.is_err() {
            // A failed exceptional installation is terminal, not a second
            // chance to replay an already executed native operation.
            self.native_continuation_ready=false;
        }
        unwind_result
    }

    /// Resume checked existing frames. Never call run(), which would build
    /// a fresh entry frame and repeat native observable effects.
    pub fn resume_installed_native_vm_exit(&mut self)->Result<Value,String>{
        if !self.native_continuation_ready {
            return Err("no installed native VM continuation".into());
        }
        self.native_continuation_ready=false;
        self.exec()
    }

    /// Safe forced moving-GC checkpoint for a parked native continuation.
    /// Hidden suspended finally completion values stay rooted.
    pub fn collect_installed_native_gc(&mut self)->Result<crate::vm::helpers::VmGcStats,String>{
        if !self.native_continuation_ready {
            return Err("native continuation not parked for GC".into());
        }
        let hidden=self.gc_hidden_roots();
        Ok(self.collect_garbage(&hidden))
    }

    /// Verify then execute the module's entry function. Returns its return
    /// value, or `Err` with the thrown value rendered as a string.
    pub fn run(&mut self, module: &BytecodeModule) -> Result<Value, String> {
        if self.native_execution_observed {
            return Err("native program already entered: script-entry replay is forbidden".into());
        }
        self.run_with_env(module,None)
    }

    fn run_with_env(&mut self,module:&BytecodeModule,entry_env:Option<Value>)->Result<Value,String>{
        verify_module(module).map_err(|errors| format!("bytecode verify failed: {errors:?}"))?;
        self.run_verified_module(Rc::new(module.clone()), entry_env)
    }

    /// Execute the cached immutable arena so its address remains unique for
    /// the lifetime of Tier-1's decoded and call-site cache entries.
    pub(crate) fn run_baseline_operation(&mut self, module: &VerifiedBaselineOperation) -> Result<Value, String> {
        if self.native_execution_observed {
            return Err("native program already entered: script-entry replay is forbidden".into());
        }
        // A parked operation is ONE step of a program that is still running
        // synchronously, so its resumed body must return its completion
        // without draining the microtask queue (`in_baseline_op` explains
        // why). The previous value is restored rather than cleared, so a
        // future nested entry cannot lift the outer suppression.
        let outer = std::mem::replace(&mut self.in_baseline_op, true);
        let ran = self.run_verified_module(Rc::clone(&module.0), None);
        self.in_baseline_op = outer;
        ran
    }

    /// Hand the **rest** of a Tier-1 (baseline native) activation's execution
    /// to the VM.
    ///
    /// A Tier-1 frame *is* a live VM [`Frame`]: `NativeCtx::regs` is
    /// `frame.regs`, the emitter writes registers in place, and every call it
    /// makes goes through `prepare_call`. When the *bottom* frame of a
    /// single-activation program parks — the JX-VM is asked to perform one
    /// bytecode operation — the sound answer for a body whose parks dominate
    /// its work is to let the VM run the remainder of that frame: no transfer
    /// object, no register copy, no pin/unpin pass, no synthetic resume
    /// module, and no second interpreter activation per operation.
    ///
    /// `pc` is the parked operation's own PC. It has **not** executed yet (the
    /// park *is* its execution), so the frame is placed back at it and the VM
    /// performs it exactly once before continuing to the frame's completion.
    ///
    /// Returns `None` when a precondition fails *before anything runs* — the
    /// caller then takes the historical per-operation park, so a refusal can
    /// never be observed as a wrong answer. `Some(_)` means the VM has run:
    /// the outcome is terminal (the parked frame is gone; the activation is
    /// over), so the caller must report it and must not continue natively.
    ///
    /// The caller checks [`Interpreter::baseline_tail_idle`] and the frame
    /// identity first; the checks repeated here are the ones that make this
    /// entry self-defending.
    pub(crate) fn resume_baseline_tail(
        &mut self,
        module: Rc<BytecodeModule>,
        pc: Pc,
    ) -> Option<Result<Value, String>> {
        match self.resume_baseline_tail_to(module, pc, 0)? {
            BaselineTail::Activation(outcome) => Some(outcome),
            BaselineTail::Frame(_) => Some(Err(
                "Tier-1 tail handoff: a bottom-frame handoff cannot stop at a nested frame"
                    .into(),
            )),
            BaselineTail::Engine(e) => Some(Err(e)),
        }
    }

    /// Run a tail-handoff sub-run **bounded to `stop_depth`**: resume the top
    /// frame at `pc` and let the VM run until the frame stack is back at
    /// `stop_depth`, capturing that frame's completion on the way out.
    ///
    /// * `stop_depth == 0` — the historical bottom-frame handoff: the frame
    ///   stack must hold exactly the one parked frame, and the sub-run ends
    ///   when the activation is over. Returns
    ///   [`BaselineTail::Activation`], byte for byte what
    ///   [`Interpreter::resume_baseline_tail`] always returned.
    /// * `stop_depth >= 1` — a *callee* handoff. The stack must hold
    ///   `stop_depth + 1` frames: the caller's (unchanged, its PC never
    ///   written) and the parked frame on top. The VM runs the parked frame to
    ///   completion — normally or abruptly — stops with the caller's frame back
    ///   on top, and returns [`BaselineTail::Frame`] carrying the callee's
    ///   completion. The caller delivers it at its own call site.
    ///
    /// Why this is sound for every `D >= 2` without per-depth state: at a park
    /// the parked frame is `frames.last()` and it is a Tier-1 activation, so
    /// `pending_native.len() == frames.len()` holds by construction and the
    /// frame at `D-2` is *always* the `call_inner` Rust frame that entered the
    /// parked activation. The delivery point is therefore identical for every
    /// depth; nothing is reconstructed.
    ///
    /// Returns `None` when a precondition fails *before anything runs* — the
    /// caller then takes the historical per-operation park, so a refusal can
    /// never be observed as a wrong answer. `Some(_)` means the VM has run and
    /// the outcome is terminal.
    ///
    /// The caller checks [`Interpreter::baseline_tail_idle`] and the frame
    /// identity first; the checks repeated here are the ones that make this
    /// entry self-defending.
    pub(crate) fn resume_baseline_tail_to(
        &mut self,
        module: Rc<BytecodeModule>,
        pc: Pc,
        stop_depth: usize,
    ) -> Option<BaselineTail> {
        if self.frames.len() != stop_depth.checked_add(1)? {
            return None;
        }
        // The arena the frame's `func` indexes must be the installed one, and
        // the caller must have handed us that very arena: a different module
        // would resolve the frame's PC against another program's bytecode.
        if !self.module.as_ref().is_some_and(|m| Rc::ptr_eq(m, &module)) {
            return None;
        }
        if self.done.is_some() || self.root_awaiting || self.native_continuation_ready {
            return None;
        }
        let frame = self.frames.last_mut()?;
        // The parked operation has not run: resume AT it. The frame's PC is
        // not maintained by native code (the emitter tracks it in the
        // instruction stream), so it must be written here.
        frame.pc = pc;
        // The synchronous program this frame belongs to is still running, so
        // the promise-job checkpoint stays suppressed exactly as it is for a
        // per-operation park (`in_baseline_op` explains why); the driver
        // drains the queue at the script boundary
        // (`drain_microtasks_at_script_end`).
        let outer = std::mem::replace(&mut self.in_baseline_op, true);
        // Arm the stop BEFORE anything runs. This is the only place the
        // primitive becomes reachable; `replace`/`take` keep a (never
        // exercised) nested arming from lifting an outer one.
        //
        // A bottom-frame handoff (`stop_depth == 0`) is deliberately NOT armed:
        // its completion is the VM's own `done`/job checkpoint, so leaving the
        // stop depth `None` for the whole sub-run keeps that path byte-identical
        // to the pre-primitive code (every hook is inert on `None`).
        let armed = if stop_depth == 0 { None } else { Some(stop_depth) };
        let outer_stop = std::mem::replace(&mut self.baseline_stop_depth, armed);
        let outer_result = self.baseline_stop_result.take();
        let ran = self.exec_inner();
        // Cleared on EVERY exit: a stale stop depth would silently truncate a
        // later, unrelated run.
        self.baseline_stop_depth = outer_stop;
        let stop = self.baseline_stop_result.take();
        self.baseline_stop_result = outer_result;
        self.in_baseline_op = outer;
        if stop_depth == 0 {
            // The VM unwinds a frame that completes, normally or abruptly, so a
            // live stack here means the loop returned for a reason this entry
            // did not authorize. That is not a decline (work has already
            // happened): report it instead of guessing.
            if !self.frames.is_empty() {
                return Some(BaselineTail::Engine(
                    "Tier-1 tail handoff: the VM returned with a live frame".into(),
                ));
            }
            return Some(BaselineTail::Activation(ran));
        }
        // A callee sub-run must stop with the caller's frame back on top AND a
        // captured completion. Anything else happened after work was already
        // done: report it, never guess a value.
        match (stop, self.frames.len() == stop_depth) {
            (Some(outcome), true) => Some(BaselineTail::Frame(outcome)),
            (None, _) => Some(BaselineTail::Engine(match ran {
                Ok(_) => "Tier-1 callee handoff: the sub-run ended without reaching the stop depth"
                    .into(),
                Err(e) => format!(
                    "Tier-1 callee handoff: the sub-run failed before the stop depth: {e}"
                ),
            })),
            (Some(_), false) => Some(BaselineTail::Engine(
                "Tier-1 callee handoff: the sub-run stopped at the wrong frame depth".into(),
            )),
        }
    }

    /// May a callee tail-handoff sub-run **capture** this frame's completion?
    ///
    /// Only a PLAIN call frame may: every special shape below re-derives its
    /// completion from state the stop point deliberately has not reached yet
    /// (`ctor_this` / `ctor_class` substitute the constructed instance,
    /// `is_super_ctor_call` binds `this`, the generator/async markers wrap the
    /// value, `ret_promise` continues a promise protocol, the parked-builtin
    /// vectors own a live continuation). Each of those keeps the historical
    /// per-operation park, which is why the Tier-1 trigger refuses the same
    /// shapes. A frame that slips through here is *not* captured: the sub-run
    /// still stops (it must — the caller's native frame is below it) and the
    /// entry reports [`BaselineTail::Engine`], i.e. fails closed.
    fn subrun_stop_is_plain(&mut self, frame: &Frame) -> bool {
        if frame.ctor_this.is_some()
            || frame.ctor_class.is_some()
            || frame.is_super_ctor_call
            || frame.gen_obj.is_some()
            || frame.is_gen_resume
            || frame.is_iter_close
            || frame.ret_promise.is_some()
            || frame.tpk_obj.is_some()
            || frame.pending_mcall.is_some()
            || frame.pending_iter_proto.is_some()
            || !frame.pending_collection.is_empty()
            || !frame.pending_reflect.is_empty()
        {
            return false;
        }
        // The `«gen»`/`«async»` markers live in the function NAME; the per-fid
        // `CallFlags` memo is exactly the predicate `pop_return` reads below.
        // It reads the installed arena, which the entry point has already
        // proven identical (`Rc::ptr_eq`) to the caller's.
        let flags = self.call_flags_for(frame.func as usize);
        !flags.is_gen && !flags.is_async
    }

    /// Is the interpreter in the state the bottom-frame tail handoff requires?
    ///
    /// Every clause is a piece of VM state a per-operation park leaves alone
    /// but that the VM's own entry points assume: a completion already
    /// published, a suspended top-level `await`, a native-continuation
    /// receipt, an active module-graph step, an instantiation boundary, a
    /// deferred-eval checkpoint, an in-flight promise job, a suspended abrupt
    /// completion, or a `with`/`@@unscopables` lookup that names a frame
    /// depth. Any of them means this is not simply "the program is running
    /// its bottom frame", so the historical per-operation park is used.
    pub(crate) fn baseline_tail_idle(&self) -> bool {
        !self.native_execution_observed
            && self.done.is_none()
            && !self.root_awaiting
            && !self.native_continuation_ready
            && self.active_module_unit.is_none()
            && !self.module_graph_stepping
            && !self.module_instantiating
            && !self.module_boundary_reached
            && self.deferred_eval_depth.is_empty()
            && self.active_promise_job.is_none()
            && self.gen_run.is_none()
            && self.pending_with_unscopables.is_empty()
            && self.pending_stack.iter().all(|p| p.is_none())
    }

    /// The driver's script boundary: run the pending promise-job checkpoint
    /// exactly where the VM's own top-level `exec` would run it.
    ///
    /// A Tier-1 (baseline native) program executes its body natively and hands
    /// single operations to [`Interpreter::run_baseline_operation`], which
    /// suppresses the checkpoint so a queued reaction cannot run between two
    /// statements of the same program. The queue must still be drained once
    /// that program completes — the driver calls this at exactly that point.
    /// It is a no-op on an empty queue and never runs while a frame is live, so
    /// a mid-script caller cannot steal a checkpoint.
    pub(crate) fn drain_microtasks_at_script_end(&mut self) -> Result<(), String> {
        // A live frame means a synchronous program is still on the stack: this
        // is not a script boundary, so no checkpoint is owed here (and none may
        // be stolen from the real boundary).
        if !self.frames.is_empty() {
            return Ok(());
        }
        // A module graph run owns its own scheduler drain; never interleave.
        if self.module_graph_stepping || self.active_module_unit.is_some() {
            return Ok(());
        }
        // Nothing queued: no checkpoint is owed. (Atomics waiters alone cannot
        // make progress here, and waiting for one is the outer `exec`
        // checkpoint's job, not a script-boundary drain's.)
        if self.promise_jobs.is_empty() && self.finalization_pending.is_empty() {
            return Ok(());
        }
        // A job needs the arena it runs against; without one there is nothing
        // this boundary could soundly run, and the queue is left for a caller
        // that has an arena (never a wrong answer, never a silent drop).
        if self.module.is_none() {
            return Ok(());
        }
        // Reuse the ONE canonical checkpoint: publish a completion so the
        // checkpoint can fire, let it drain the queue, then restore the
        // caller's completion state exactly as it was.
        let saved_done = self.done.take();
        self.done = Some(saved_done.clone().unwrap_or(Value::Undefined));
        let drained = self.exec();
        self.done = saved_done;
        drained.map(|_| ())
    }

    fn run_verified_module(&mut self, module: Rc<BytecodeModule>, entry_env: Option<Value>) -> Result<Value, String> {
        if self.native_continuation_ready {
            return Err("native continuation already installed: use exact-PC resume, not source-entry replay".into());
        }
        self.printed=false;
        // Publish the host's active-script referrer BEFORE any guest code
        // runs, so an `import(…)` reached through eval or a `Function` body
        // resolves against this entry file instead of failing with
        // `ReferenceError: «dynamic-import» is not defined`. The entry is
        // inert for a unit that never dispatches a dynamic import (the
        // binding is only consulted by that lookup), and a linked module
        // graph keeps its own per-module referrer, which still wins.
        if !self.module_graph_stepping {
            self.ensure_script_import_owner();
        }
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
        if !self.module.as_ref().is_some_and(|live| Rc::ptr_eq(live, &module)) {
            // A released arena's address may be reused on a later run.
            self.decoded_mod = 0;
            self.decoded_key_mod = 0;
            self.decoded_key_fid = u32::MAX;
            self.decoded_span_cache = [None; 8];
            self.ic_sites.clear();
            self.ic_sites_mod = 0;
            // A reused arena address must not serve a stale per-`fid`
            // argument-retention bit (it drives whether the register-call
            // fast path keeps the callee's argument list on the frame).
            self.arg_retention.clear();
            self.arg_retention_mod = 0;
            // Same reasoning for the plain-return classification memo.
            self.ret_plain_mod = 0;
            self.ret_plain_fid = u32::MAX;
            self.ret_plain = false;
        }
        self.module = Some(module);
        self.frames.push(frame);
        let entered = self.exec();
        // A dynamic `import(…)` dispatched outside a module graph opened the
        // scheduler mid-run (`exec` handed control back as soon as the frame
        // stack unwound). Drain it here — the same graph drain
        // `run_script_with_imports` performs for a top-level dynamic import —
        // so the loaded module is evaluated and the import capability is
        // completed. The entry's own completion value is the drain's result.
        if self.plain_dynamic_drain {
            self.plain_dynamic_drain = false;
            let value = entered?;
            self.module_graph_result = Some(value);
            self.module_fulfilled.insert(crate::vm::modules::ModuleId(u32::MAX));
            let mut registry = crate::vm::modules::ModuleRegistry::new();
            return self.evaluate_async_module_graph(
                &mut registry,
                crate::vm::modules::ModuleId(u32::MAX),
                &[],
                &Default::default(),
            );
        }
        entered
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

    /// Whether a deferred namespace belongs to a module whose bytecode body
    /// is still parked (and therefore needs EvaluateSync on an observable
    /// exported-string access). No raw ObjectRef leaks into a GC cache.
    pub(crate) fn deferred_namespace_activation_pending(&self,o:ObjectRef)->Option<bool>{
        self.module_deferred_namespaces.iter().find_map(|(id,ns)|
            matches!(ns,Value::Object(current) if *current==o)
                .then(||self.module_parked.contains_key(id)))
    }

    /// Link-time deferred namespaces are rooted in the canonical VM heap.
    /// Return the owning ModuleId without borrowing the shape across a
    /// re-entrant EvaluateSync (which may trigger moving GC).
    pub(crate) fn deferred_namespace_id(&self,o:ObjectRef)->Option<crate::vm::modules::ModuleId>{
        self.module_deferred_namespaces.iter().find_map(|(id,ns)|
            matches!(ns,Value::Object(current) if *current==o).then_some(*id))
    }

    /// The full declarative environment was created at graph instantiation.
    /// Evaluate only on a triggering namespace operation. Every frame runs
    /// in the existing VM stack and shares its lexical environment and GC
    /// roots; do not recreate the module or use the reference AST executor.
    pub(crate) fn vm_activate_deferred_sync(&mut self,
        id:crate::vm::modules::ModuleId)->Result<(),String>{
        if self.module_fulfilled.contains(&id) || !self.module_parked.contains_key(&id){return Ok(());}
        // An async top-level-await module is not ready for EvaluateSync; the
        // synchronous path may only run simple fully instantiated bytecode.
        let frame=self.module_parked.remove(&id).ok_or("missing deferred module frame")?;
        if self.module.as_ref().and_then(|m|m.functions.get(frame.func as usize))
            .is_some_and(|f|f.blocks.iter().flat_map(|b|&b.instrs)
                .any(|instr|matches!(instr,Instr::Await{..}))) {
            self.module_parked.insert(id,frame);
            return Err("TypeError: asynchronous deferred module cannot EvaluateSync".into());
        }
        let checkpoint=self.frames.len();
        let previous=self.active_module_unit.replace(id);
        self.deferred_eval_depth.push(checkpoint);
        self.frames.push(frame);
        self.sync_pending();
        let result=self.exec_inner();
        self.deferred_eval_depth.pop();
        self.active_module_unit=previous;
        result?;
        if self.frames.len()!=checkpoint{return Err("deferred evaluation escaped its VM frame checkpoint".into());}
        self.module_fulfilled.insert(id);
        Ok(())
    }

    /// The host's active script path (ES GetActiveScriptOrModule for a
    /// Script). A host that knows the file it is running publishes it here;
    /// otherwise the interpreter derives it from the process entry file.
    /// Only the dynamic-import referrer reads it.
    pub fn set_active_script_path(&mut self, path: &std::path::Path) {
        self.active_script_path =
            Some(std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()));
    }

    /// The active script path: the host-published one when set, else the
    /// process entry file. `None` for a host with no entry file (an embedded
    /// realm), which keeps an eval-scope `import(…)` a clean ReferenceError
    /// rather than resolving against a guessed base.
    fn host_active_script_path(&self) -> Option<std::path::PathBuf> {
        if let Some(p) = &self.active_script_path {
            return Some(p.clone());
        }
        host_entry_script_from_argv()
    }

    /// Publish the reserved script owner (`u32::MAX`) as the dynamic-import
    /// referrer for eval/`Function` scopes, based on the host's active
    /// script. Idempotent, and a no-op when a linked module graph already
    /// registered its own owner or the host has no entry file. Returns
    /// whether a referrer base is now available.
    pub(crate) fn ensure_script_import_owner(&mut self) -> bool {
        let owner = crate::vm::modules::ModuleId(u32::MAX);
        if self.module_source_paths.contains_key(&owner) {
            return true;
        }
        let Some(path) = self.host_active_script_path() else {
            return false;
        };
        self.module_source_paths.insert(owner, path);
        true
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
        self.script_import_binding_phase(false)
    }
    pub(crate) fn script_import_binding_phase(&self,source:bool)->Option<Value>{
        // Direct/indirect eval inside a module body resolves `import(…)`
        // against the enclosing module (the HostResolveImportedModule
        // referrer). A module env owns the `«dynamic-import»` slot only when
        // the module reaches a *top-level* dynamic `import(…)`, so an import
        // that exists solely inside an eval string falls through to this
        // fallback. While a module body evaluates, `active_module_unit` names
        // it and eval neither pushes a new module nor clears it, so the eval
        // scope inherits that module referrer. Only answer when the chosen
        // referrer has a base path in `module_source_paths`; otherwise the
        // existing script-owner branch (or `None`) still applies, preserving
        // today's behavior for scripts and source-phase imports.
        if !source {
            if let Some(id)=self.active_module_unit {
                if self.module_source_paths.contains_key(&id) {
                    if let Ok(receiver)=i32::try_from(id.0) {
                        return Some(Value::BuiltinMethod{
                            method:"ModuleInternal.import".into(),
                            receiver:Box::new(Value::Int(receiver)),
                        });
                    }
                }
            }
        }
        self.module_source_paths.contains_key(&crate::vm::modules::ModuleId(u32::MAX)).then(||Value::BuiltinMethod{
            method:"ModuleInternal.import".into(),
            // -2 is the source phase, never a valid ModuleId. Its completion
            // is a rejected Promise after specifier/options validation.
            receiver:Box::new(Value::Int(if source{-2}else{-1}))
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
        let full_order=registry.evaluation_order(root)?;
        // Defer-only imports are linked and instantiated, never evaluated
        // eagerly. Keep postorder of the *eager* dependency graph, retaining
        // the ability to activate deferred units on a later export access.
        let order=registry.eager_evaluation_order(root)?;
        let dynamic_cache=order.iter().any(|id|registry.get(*id).is_some_and(|r|r.has_dynamic_import));
        let mut async_units=self.instantiate_module_units(registry,&full_order,dynamic_cache)?;
        let eager:std::collections::BTreeSet<_>=order.iter().copied().collect();
        async_units.retain(|id|eager.contains(id));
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
                let binding=if i.imported_name=="*" {
                    if r.deferred_import_bindings.contains(&i.local_binding){
                        ResolvedBinding::DeferredNamespace(i.module)
                    }else{ResolvedBinding::Namespace(i.module)}
                } else {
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
        }
        // Register every reachable module's source/identity path UNCONDITIONALLY,
        // not only when `dynamic_cache` holds. A dynamic `import(…)` reached only
        // through `eval` is invisible to the parser's top-level scan (so the graph
        // has `has_dynamic_import=false`), yet that import still resolves against
        // the enclosing module's URL — which needs the module's path registered
        // here so the eval-scope referrer has a base.
        for id in order{
            let r=registry.get(*id).ok_or("missing cached module")?;
            if let Some(path)=&r.source_path{self.module_source_paths.insert(*id,path.clone());}
            if let Some(path)=&r.identity_path{self.module_identity_paths.insert(path.clone(),*id);}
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
                let url=Self::module_file_url(path);
                // node >= 20.11 host extension (NOT ECMA-262: the spec defines
                // only `url`): `filename` is the module's resolved absolute
                // path and `dirname` its directory, both ordinary writable
                // enumerable configurable strings. node provides them ONLY for
                // file-backed modules — an eval'd or `data:` module has no file
                // path and node omits both — and this engine creates
                // `import.meta` only when a module has a real source path, so
                // the same rule holds here by construction. `url` keeps its
                // historical (non-realpath) spelling; the two new fields use
                // the real path, which is what node reports.
                let physical=path.canonicalize().unwrap_or_else(|_|path.clone());
                let filename=physical.to_string_lossy().into_owned();
                let dirname=match physical.parent(){
                    Some(parent) => parent.to_string_lossy().into_owned(),
                    None => String::from("/"),
                };
                let meta=self.vm_new_object()?;
                self.vm_set_proto(meta.clone(),Value::Null)?;
                // Property order matches node's own `import.meta` order
                // (dirname, filename, … , url — `url` is LAST), so an
                // unsorted `Object.keys(import.meta)` agrees too.
                if !self.vm_set_prop(meta.clone(),Value::String("dirname".into()),Value::String(dirname.into()))? ||
                   !self.vm_set_prop(meta.clone(),Value::String("filename".into()),Value::String(filename.into()))? ||
                   !self.vm_set_prop(meta.clone(),Value::String("url".into()),Value::String(url.into()))? ||
                   !self.vm_set_prop(env.clone(),Value::String("«import.meta»".into()),meta)?{
                    return Err("cannot initialize import.meta".into());
                }
            }
            if record.has_dynamic_import {
                let receiver=Value::Int(i32::try_from(id.0).map_err(|_|"module id exceeds import range")?);
                for (key,receiver) in [
                    ("«dynamic-import»",receiver),
                    ("«dynamic-import-source»",Value::Int(-2)),
                ]{
                    let import=Value::BuiltinMethod{
                        method:"ModuleInternal.import".into(),receiver:Box::new(receiver)};
                    if !self.vm_set_prop(env.clone(),Value::String(key.into()),import)?{
                        return Err("cannot initialize import binding".into());
                    }
                }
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
        let mut deferred_namespaces=self.module_deferred_namespaces.clone();
        let mut needed:Vec<_>=plans.iter().flat_map(|(_,a)|a.iter().filter_map(|(_,b)|match b{
            ResolvedBinding::Namespace(id)=>Some((*id,false)),
            ResolvedBinding::DeferredNamespace(id)=>Some((*id,true)),
            _=>None})).collect();
        // Every module that a dynamic `import(…)` might reach needs its
        // namespace shell, including one reached only through eval (whose graph
        // has `has_dynamic_import=false`). Allocating namespaces eagerly (as the
        // dynamic-cache path already does) costs only an inert shell for modules
        // never dynamically imported and lets the eval-scope import complete.
        needed.extend(order.iter().copied().map(|id|(id,false)));
        let mut ns_plans=Vec::new();
        while let Some((id,is_deferred))=needed.pop(){
            if if is_deferred{deferred_namespaces.contains_key(&id)}else{namespaces.contains_key(&id)} {continue;}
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
            // Deferred module namespaces have a distinct @@toStringTag,
            // while an ordinary eager namespace keeps "Module". The tag is
            // a non-writable, non-enumerable, non-configurable own Symbol.
            h.fields[keys.len()-1]=Value::String(
                if is_deferred{"Deferred Module"}else{"Module"}.into());
            for name in &keys{let is_tag=name==&tag;self.property_attrs.insert((obj.0,name.clone()),(!is_tag,!is_tag,false));}
            if is_deferred {deferred_namespaces.insert(id,Value::Object(obj));}
            else {namespaces.insert(id,Value::Object(obj));}
            for (_,binding) in &bindings{
                match binding{
                    ResolvedBinding::Namespace(target)=>needed.push((*target,false)),
                    ResolvedBinding::DeferredNamespace(target)=>needed.push((*target,true)),
                    _=>{},
                }
            }
            ns_plans.push((id,is_deferred,bindings));
        }
        for (id,is_deferred,bindings) in ns_plans{
            let obj_value=if is_deferred{&deferred_namespaces[&id]}else{&namespaces[&id]};
            let Value::Object(obj)=obj_value else{return Err("invalid namespace shell".into());};
            let obj=*obj;
            for (idx,(_,binding)) in bindings.into_iter().enumerate(){
                let record=match binding{
                    ResolvedBinding::Local{module,name}=>self.make_array_value(vec![self.module_envs.get(&module).cloned().ok_or("missing namespace environment")?,Value::String(name.into())]),
                    ResolvedBinding::Namespace(module)=>self.make_array_value(vec![namespaces.get(&module).cloned().ok_or("missing namespace")?,Value::Undefined]),
                    ResolvedBinding::DeferredNamespace(module)=>self.make_array_value(vec![deferred_namespaces.get(&module).cloned().ok_or("missing deferred namespace")?,Value::Undefined]),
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
                        (Value::Undefined,Some(self.make_array_value(vec![target,Value::String(name.clone().into())])))
                    },
                    ResolvedBinding::Namespace(module)=>(namespaces.get(module).cloned().ok_or("missing namespace import")?,None),
                    ResolvedBinding::DeferredNamespace(module)=>(deferred_namespaces.get(module).cloned().ok_or("missing deferred namespace import")?,None),
                };
                for (key,val) in [(local.clone(),value),(format!("«fnro»{local}"),Value::Bool(true))]{
                    if !self.vm_set_prop(env.clone(),Value::String(key.into()),val)?{return Err("cannot initialize import binding".into());}
                }
                if let Some(alias)=alias{
                    if !self.vm_set_prop(env.clone(),Value::String(format!("«import»{local}").into()),alias)?{return Err("cannot initialize import alias".into());}
                }
            }
        }
        self.module_namespaces=namespaces;
        self.module_deferred_namespaces=deferred_namespaces;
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
                            // A failure the guest may catch rejects the import
                            // capability with node's error shape; an internal
                            // fault still aborts the host (never a guest-visible
                            // engine error).
                            Err(DynamicLoadFailure::Guest{kind,message,code,resolved})=>{
                                let reason=self.vm_make_error(kind,&message)?;
                                let reason=self.tag_module_rejection(reason,code,
                                    resolved.as_deref())?;
                                self.vm_reject_resolution(target,reason)?;
                            }
                            Err(DynamicLoadFailure::Internal(e))=>return Err(e),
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
        async_units:&mut std::collections::BTreeSet<crate::vm::modules::ModuleId>)->Result<crate::vm::modules::ModuleId,DynamicLoadFailure>{
        let identity=path.canonicalize()
            .map_err(|_e|DynamicLoadFailure::missing(path,path))?;
        if let Some(id)=self.module_identity_paths.get(&identity){return Ok(*id);}
        let bytes=std::fs::read(path).map_err(|e|DynamicLoadFailure::read(path,&e))?;
        // node parity: a module whose bytes are not valid UTF-8 is a guest
        // SyntaxError ("Invalid or unexpected token", measured v22.24.0), not a
        // host read failure — so no host-decoder wording reaches the promise.
        let source=String::from_utf8(bytes)
            .map_err(|_|DynamicLoadFailure::syntax("Invalid or unexpected token"))?;
        let program=crate::frontend::parse_module_program(&source)
            .map_err(|e|DynamicLoadFailure::syntax(&e))?;
        let root=crate::vm::modules::extend_source_graph(registry,path,&program)
            .map_err(DynamicLoadFailure::graph)?;
        let extra=registry.evaluation_order(root).map_err(DynamicLoadFailure::internal)?;
        let extra_deps=registry.async_dependencies(&extra).map_err(DynamicLoadFailure::internal)?;
        let added=self.instantiate_module_units(registry,&extra,true)
            .map_err(DynamicLoadFailure::internal)?;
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

    // Only use this synchronous fast path for ordinary data-property reads.
    // Guest getters and Proxy traps must use the verified guest-call
    // continuation path; silently skipping them would miscompile ImportCall.
    fn module_import_plain_get(&mut self,value:Value,key:&str)->Result<Value,String>{
        let Value::Object(start)=value else{return Err("invalid dynamic import options object".into());};
        let getter=format!("«get»{key}");
        let setter=format!("«set»{key}");
        let mut current=Some(start);
        for _ in 0..256{
            let Some(o)=current else{return self.vm_get_prop(value,Value::String(key.into()));};
            let h=crate::vm::helpers::heap_get(&self.heap,o)?;
            let shape=self.heap.get_shape(h.shape_id).ok_or("missing import options object shape")?;
            if shape.name=="Proxy"{
                return Err("dynamic import Proxy options require resumable guest-call dispatch".into());
            }
            if shape.field_names.iter().any(|n|n==&getter||n==&setter){
                return Err("dynamic import accessor options require resumable guest-call dispatch".into());
            }
            if shape.field_names.iter().any(|n|n.as_str()==key){
                return self.vm_get_prop(value,Value::String(key.into()));
            }
            current=crate::vm::helpers::proto_of(h);
        }
        Err("dynamic import options prototype chain exceeds guard depth".into())
    }

    /// Dispatch observable options accessors through the verified guest-call ABI.
    /// Regular data-property imports retain the existing optimized fast path.
    pub(crate) fn module_dispatch_import(
        &mut self,module:&BytecodeModule,owner:Value,args:Vec<Value>
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        use crate::vm::ops_classes::PropOutcome;
        // Run specifier ToString with string-hint guest callbacks before
        // observing the options object.
        if args.first().is_some_and(|v|self.reflect_object(v)){
            return self.module_import_specifier_lookup(module,owner,args,0);
        }
        if let (Value::Int(owner_index),[Value::String(spec),options@Value::Object(o)])=(&owner,args.as_slice()){
            if crate::vm::helpers::bigint_digits(&self.heap,options).is_none()
                && crate::vm::helpers::shape_name_of(&self.heap,*o).as_deref()!=Some("Proxy")
            {
                match self.module_import_plain_get(options.clone(),"with") {
                    Ok(attrs)=>{
                        let id=crate::vm::modules::ModuleId(match *owner_index{
                            -1=>u32::MAX,-2=>u32::MAX-1,
                            _=>u32::try_from(*owner_index).map_err(|_|"invalid import owner id")?});
                        return self.module_dispatch_import_after_with(module,id,spec.to_string(),attrs);
                    }
                    Err(e) if e=="dynamic import accessor options require resumable guest-call dispatch" => {
                        let outcome=self.vm_get_prop_or_accessor(options.clone(),Value::String("with".into()))?;
                        if let PropOutcome::Getter(getter,receiver)=outcome {
                            return match self.call_function_value(module,getter,receiver,Vec::new())?{
                                BuiltinOutcome::Direct(attrs)=>{
                                    let id=crate::vm::modules::ModuleId(match *owner_index{
                                        -1=>u32::MAX,-2=>u32::MAX-1,
                                        _=>u32::try_from(*owner_index).map_err(|_|"invalid import owner id")?});
                                    self.module_dispatch_import_after_with(module,id,spec.to_string(),attrs)
                                },
                                BuiltinOutcome::Pushed=>{
                                    let frame=self.frames.last_mut().ok_or("missing dynamic import getter frame")?;
                                    if frame.ret_promise.is_some(){return Err("dynamic import getter continuation collision".into());}
                                    frame.ret_promise=Some(RetPromise::ImportOptionsGetter{owner:*owner_index,spec:spec.to_string()});
                                    Ok(BuiltinOutcome::Pushed)
                                },
                                BuiltinOutcome::Raise(reason)=>{
                                    Ok(BuiltinOutcome::Direct(self.make_rejected_promise(reason)?))
                                }
                            };
                        }
                        return Err("dynamic import accessor not callable through verified guest interface".into());
                    }
                    Err(_)=>{}
                }
            }
        }
        Ok(BuiltinOutcome::Direct(self.module_cached_import(owner,args)?))
    }

    /// Dynamic import uses a shared cached completion capability, or queues
    /// a graph-extension job. Module bodies are never executed reentrantly
    /// inside a guest call frame.
    pub(crate) fn module_cached_import(&mut self,owner:Value,args:Vec<Value>)->Result<Value,String>{
        let Value::Int(owner)=owner else{return Err("invalid import owner".into());};
        let owner=crate::vm::modules::ModuleId(match owner{
            -1=>u32::MAX,
            -2=>u32::MAX-1,
            _=>u32::try_from(owner).map_err(|_|"invalid import owner id")?,
        });
        // ImportCall creates a promise before primitive ToString or options
        // validation. A failure here rejects that promise, not the VM frame.
        // Object ToPrimitive and Proxy traps still need the guest-call ABI.
        let spec=match args.first().unwrap_or(&Value::Undefined){
            Value::String(s)=>s.to_string(),
            Value::Utf16String(units)=>match String::from_utf16(units){
                Ok(s)=>s,
                Err(_)=>{
                    let reason=self.vm_make_error("TypeError","host cannot resolve ill-formed UTF-16 module specifier")?;
                    return self.make_rejected_promise(reason);
                }
            }.into(),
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
        let attrs=match args.get(1){
            None | Some(Value::Undefined)=>Value::Undefined,
            Some(options@Value::Object(o))=>{
                if crate::vm::helpers::shape_name_of(&self.heap,*o).as_deref()==Some("Proxy"){
                    return Err("dynamic import Proxy options require resumable guest-call dispatch".into());
                }
                if crate::vm::helpers::bigint_digits(&self.heap,options).is_some(){
                    let reason=self.vm_make_error("TypeError","dynamic import options must be an object")?;
                    return self.make_rejected_promise(reason);
                }
                self.module_import_plain_get(options.clone(),"with")?
            },
            Some(_)=>{
                let reason=self.vm_make_error("TypeError","dynamic import options must be an object")?;
                return self.make_rejected_promise(reason);
            }
        };
        self.module_cached_import_after_with(owner,spec,attrs)
    }

    fn module_import_specifier_lookup(
        &mut self,module:&BytecodeModule,owner:Value,args:Vec<Value>,stage:u8
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        use crate::vm::ops_classes::PropOutcome;
        if stage>2{
            let e=self.vm_make_error("TypeError","Cannot convert object to primitive value")?;
            return Ok(BuiltinOutcome::Direct(self.make_rejected_promise(e)?));
        }
        let obj=args.first().cloned().ok_or("missing import specifier")?;
        if matches!(&obj,Value::Object(o) if crate::vm::helpers::shape_name_of(&self.heap,*o).as_deref()==Some("Proxy")){
            return Err("dynamic import Proxy specifier requires resumable [[Get]] trap".into());
        }
        let key=match stage{
            0=>Value::Symbol(crate::runtime::symbol::well_known_symbol("toPrimitive").ok_or("missing @@toPrimitive")?),
            1=>Value::String("toString".into()),
            _=>Value::String("valueOf".into()),
        };
        match self.vm_get_prop_or_accessor(obj,key)?{
            PropOutcome::Value(method)=>self.module_import_specifier_method(module,owner,args,stage,method),
            PropOutcome::Getter(getter,receiver)=>{
                match self.call_function_value(module,getter,receiver,Vec::new())?{
                    BuiltinOutcome::Direct(method)=>self.module_import_specifier_method(module,owner,args,stage,method),
                    BuiltinOutcome::Pushed=>{
                        let frame=self.frames.last_mut().ok_or("missing import specifier getter frame")?;
                        if frame.ret_promise.is_some(){return Err("specifier getter continuation collision".into());}
                        frame.ret_promise=Some(RetPromise::ImportSpecifier{owner,args,stage,after_getter:true});
                        Ok(BuiltinOutcome::Pushed)
                    }
                    BuiltinOutcome::Raise(reason)=>Ok(BuiltinOutcome::Direct(self.make_rejected_promise(reason)?)),
                }
            }
        }
    }

    fn module_import_specifier_method(
        &mut self,module:&BytecodeModule,owner:Value,args:Vec<Value>,stage:u8,method:Value
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        if !self.reflect_callable(&method){
            if stage==0&&!matches!(method,Value::Undefined|Value::Null){
                let e=self.vm_make_error("TypeError","@@toPrimitive is not callable")?;
                return Ok(BuiltinOutcome::Direct(self.make_rejected_promise(e)?));
            }
            return self.module_import_specifier_lookup(module,owner,args,stage+1);
        }
        let receiver=args.first().cloned().ok_or("missing import specifier")?;
        let argv=if stage==0{vec![Value::String("string".into())]}else{Vec::new()};
        match self.call_function_value(module,method,receiver,argv)?{
            BuiltinOutcome::Direct(value)=>self.module_import_specifier_result(module,owner,args,stage,value),
            BuiltinOutcome::Pushed=>{
                let frame=self.frames.last_mut().ok_or("missing import specifier call frame")?;
                if frame.ret_promise.is_some(){return Err("specifier call continuation collision".into());}
                frame.ret_promise=Some(RetPromise::ImportSpecifier{owner,args,stage,after_getter:false});
                Ok(BuiltinOutcome::Pushed)
            }
            BuiltinOutcome::Raise(reason)=>Ok(BuiltinOutcome::Direct(self.make_rejected_promise(reason)?)),
        }
    }

    fn module_import_specifier_result(
        &mut self,module:&BytecodeModule,owner:Value,mut args:Vec<Value>,stage:u8,value:Value
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        if self.reflect_object(&value){
            if stage==0{
                let e=self.vm_make_error("TypeError","@@toPrimitive must return primitive")?;
                return Ok(BuiltinOutcome::Direct(self.make_rejected_promise(e)?));
            }
            return self.module_import_specifier_lookup(module,owner,args,stage+1);
        }
        if args.is_empty(){args.push(value);}else{args[0]=value;}
        self.module_dispatch_import(module,owner,args)
    }

    /// Execute observable Get of each enumerable own string attribute key.
    /// Guest getters park on an existing verified VM call frame, and the
    /// continuation carries the next index plus GC-rooted attribute object.
    /// This deliberately does not fake Proxy ownKeys or host-supported types.
    fn module_dispatch_import_attribute_values(
        &mut self, module:&BytecodeModule, owner:crate::vm::modules::ModuleId,
        spec:String, attrs:Value, keys:Vec<String>, start:usize
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        use crate::vm::ops_classes::PropOutcome;
        for index in start..keys.len(){
            let outcome=self.vm_get_prop_or_accessor(attrs.clone(),Value::String(keys[index].clone().into()))?;
            let value=match outcome{
                PropOutcome::Value(v)=>v,
                PropOutcome::Getter(getter,receiver)=>{
                    match self.call_function_value(module,getter,receiver,Vec::new())?{
                        BuiltinOutcome::Direct(v)=>v,
                        BuiltinOutcome::Pushed=>{
                            let frame=self.frames.last_mut().ok_or("missing import attribute getter frame")?;
                            if frame.ret_promise.is_some(){return Err("import attribute getter continuation collision".into());}
                            frame.ret_promise=Some(RetPromise::ImportAttributeGetter{
                                owner,spec,attrs,keys,next:index+1
                            });
                            return Ok(BuiltinOutcome::Pushed);
                        }
                        BuiltinOutcome::Raise(reason)=>{
                            return Ok(BuiltinOutcome::Direct(self.make_rejected_promise(reason)?));
                        }
                    }
                }
            };
            if !matches!(value,Value::String(_)|Value::Utf16String(_)){
                let reason=self.vm_make_error("TypeError","import attribute values must be strings")?;
                return Ok(BuiltinOutcome::Direct(self.make_rejected_promise(reason)?));
            }
        }
        // The local-file host advertises no supported attribute keys.
        // Even unsupported keys must have their getters evaluated first.
        if !keys.is_empty(){
            let reason=self.vm_make_error("TypeError","unsupported local import attribute key")?;
            return Ok(BuiltinOutcome::Direct(self.make_rejected_promise(reason)?));
        }
        Ok(BuiltinOutcome::Direct(self.module_cached_import_after_with(owner,spec,Value::Undefined)?))
    }


    /// Proxy import attributes reuse the ordinary Object.keys continuation,
    /// including Proxy [[OwnPropertyKeys]] and [[GetOwnProperty]] validation.
    /// The outer ImportAttrsKeys state remains rooted in the current VM frame.
    fn module_proxy_import_begin(
        &mut self,module:&BytecodeModule,owner:crate::vm::modules::ModuleId,
        spec:String,attrs:Value
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::{BuiltinOutcome,ReflectContinuation};
        let frame=self.frames.last_mut().ok_or("missing import callback frame")?;
        frame.pending_reflect.push(ReflectContinuation::ImportAttrsKeys{
            owner,spec:spec.clone(),attrs:attrs.clone()
        });
        let outcome=self.call_builtin(module,"Object.keys",Value::Undefined,vec![attrs.clone()]);
        match outcome{
            Ok(BuiltinOutcome::Pushed)=>Ok(BuiltinOutcome::Pushed),
            result=>{
                let frame=self.frames.last_mut().ok_or("missing import callback frame")?;
                let state=frame.pending_reflect.pop().ok_or("missing import keys continuation")?;
                if !matches!(state,ReflectContinuation::ImportAttrsKeys{..}){
                    return Err("misnested import keys continuation".into());
                }
                match result{
                    Ok(BuiltinOutcome::Direct(keys))=>self.module_proxy_import_keys(module,owner,spec,attrs,keys),
                    Ok(BuiltinOutcome::Raise(reason))=>Ok(BuiltinOutcome::Direct(self.make_rejected_promise(reason)?)),
                    Err(e)=>self.module_proxy_import_error(e),
                    Ok(BuiltinOutcome::Pushed)=>unreachable!(),
                }
            }
        }
    }

    fn module_proxy_import_error(&mut self,e:String)
        ->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        if let Some((kind,msg))=crate::vm::helpers::js_exception(&e){
            let reason=self.vm_make_error(kind,msg)?;
            return Ok(BuiltinOutcome::Direct(self.make_rejected_promise(reason)?));
        }
        Err(e)
    }

    /// Receive the actual array returned by Object.keys and process its
    /// enumerable string keys in specification order. No raw Proxy fields
    /// are inspected; every observable operation uses the VM's guest ABI.
    pub(crate) fn module_proxy_import_keys(
        &mut self,module:&BytecodeModule,owner:crate::vm::modules::ModuleId,
        spec:String,attrs:Value,keys_value:Value
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        let Value::Object(keys_obj)=keys_value.clone() else{
            return Err("invalid internal import enumerable keys array".into());
        };
        if !crate::vm::helpers::is_array(&self.heap,keys_obj){
            return Err("invalid internal import enumerable keys representation".into());
        }
        let count=self.heap.array_length(keys_obj);
        let mut keys=Vec::with_capacity(count);
        for i in 0..count{
            let v=self.vm_get_prop(keys_value.clone(),Value::String(i.to_string().into()))?;
            let Value::String(key)=v else{
                return Err("invalid internal import enumerable key".into());
            };
            keys.push(key.to_string());
        }
        self.module_proxy_import_next_value(module,owner,spec,attrs,keys,0)
    }

    fn module_proxy_import_next_value(
        &mut self,module:&BytecodeModule,owner:crate::vm::modules::ModuleId,
        spec:String,attrs:Value,keys:Vec<String>,index:usize
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::{BuiltinOutcome,ReflectContinuation};
        if index>=keys.len(){
            if !keys.is_empty(){
                let reason=self.vm_make_error("TypeError","unsupported local import attribute key")?;
                return Ok(BuiltinOutcome::Direct(self.make_rejected_promise(reason)?));
            }
            return Ok(BuiltinOutcome::Direct(self.module_cached_import_after_with(owner,spec,Value::Undefined)?));
        }
        let frame=self.frames.last_mut().ok_or("missing import attribute callback frame")?;
        frame.pending_reflect.push(ReflectContinuation::ImportAttrsValue{
            owner,spec:spec.clone(),attrs:attrs.clone(),keys:keys.clone(),index
        });
        let outcome=self.vm_reflect_call(module,"Reflect.get",&[attrs.clone(),Value::String(keys[index].clone().into())]);
        match outcome{
            Ok(BuiltinOutcome::Pushed)=>Ok(BuiltinOutcome::Pushed),
            result=>{
                let frame=self.frames.last_mut().ok_or("missing import attribute callback frame")?;
                let state=frame.pending_reflect.pop().ok_or("missing attribute value continuation")?;
                if !matches!(state,ReflectContinuation::ImportAttrsValue{..}){
                    return Err("misnested import value continuation".into());
                }
                match result{
                    Ok(BuiltinOutcome::Direct(value))=>self.module_proxy_import_accept_value(module,owner,spec,attrs,keys,index,value),
                    Ok(BuiltinOutcome::Raise(reason))=>Ok(BuiltinOutcome::Direct(self.make_rejected_promise(reason)?)),
                    Err(e)=>self.module_proxy_import_error(e),
                    Ok(BuiltinOutcome::Pushed)=>unreachable!(),
                }
            }
        }
    }

    pub(crate) fn module_proxy_import_accept_value(
        &mut self,module:&BytecodeModule,owner:crate::vm::modules::ModuleId,
        spec:String,attrs:Value,keys:Vec<String>,index:usize,value:Value
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        if !matches!(value,Value::String(_)|Value::Utf16String(_)){
            let reason=self.vm_make_error("TypeError","import attribute values must be strings")?;
            return Ok(BuiltinOutcome::Direct(self.make_rejected_promise(reason)?));
        }
        self.module_proxy_import_next_value(module,owner,spec,attrs,keys,index+1)
    }

    /// Dispatch the attribute bag without running getters synchronously or
    /// bypassing the verified guest-call ABI.
    fn module_dispatch_import_after_with(
        &mut self,module:&BytecodeModule,owner:crate::vm::modules::ModuleId,
        spec:String,attrs:Value
    )->Result<crate::vm::ops_async::BuiltinOutcome,String>{
        use crate::vm::ops_async::BuiltinOutcome;
        if let Value::Object(a)=&attrs{
            if crate::vm::helpers::shape_name_of(&self.heap,*a).as_deref()==Some("Proxy"){
                return self.module_proxy_import_begin(module,owner,spec,attrs);
            }
            if crate::vm::helpers::bigint_digits(&self.heap,&attrs).is_none(){
                let keys=self.own_string_names(*a,true)?;
                return self.module_dispatch_import_attribute_values(module,owner,spec,attrs,keys,0);
            }
        }
        Ok(BuiltinOutcome::Direct(self.module_cached_import_after_with(owner,spec,attrs)?))
    }

    /// Resume after the observable with-property read. Shared with ordinary fast path.
    fn module_cached_import_after_with(
        &mut self,owner:crate::vm::modules::ModuleId,spec:String,attrs:Value
    )->Result<Value,String>{
        match attrs{
            Value::Undefined=>{},
            Value::Object(a)=>{
                if crate::vm::helpers::shape_name_of(&self.heap,a).as_deref()==Some("Proxy"){
                    return Err("dynamic import Proxy attributes require resumable ownKeys dispatch".into());
                }
                if crate::vm::helpers::bigint_digits(&self.heap,&Value::Object(a)).is_some(){
                    let reason=self.vm_make_error("TypeError","import options.with must be an object")?;
                    return self.make_rejected_promise(reason);
                }
                let keys=self.own_string_names(a,true)?;
                for key in &keys{
                    let v=self.module_import_plain_get(Value::Object(a),key)?;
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
        if owner.0 == u32::MAX - 1 {
            // This host's source-text module records do not expose a
            // ModuleSource object (ECMA-262 GetModuleSource abrupt). Reject
            // only after ToString and all observable import-option reads.
            let reason=self.vm_make_error("SyntaxError",
                "SourceTextModule source-phase import is unavailable")?;
            return self.make_rejected_promise(reason);
        }
        let path=self.module_source_paths.get(&owner).ok_or("missing lexical import owner path")?;
        // The importing module's own path as node names it in a resolution
        // diagnostic: its real path, not the URL and not the lexical one.
        let referrer=path.canonicalize().unwrap_or_else(|_|path.clone());
        let target=if spec.starts_with("./")||spec.starts_with("../"){
            path.parent().unwrap_or(std::path::Path::new(".")).join(spec)
        }else if std::path::Path::new(&spec).is_absolute(){std::path::PathBuf::from(spec)}
        else{
            // The local-file host does not resolve bare package specifiers.
            // Host resolution failure rejects the import capability rather
            // than abruptly terminating guest execution.
            let reason=self.vm_make_error("TypeError","unsupported local module specifier")?;
            return self.make_rejected_promise(reason);
        };
        let identity=match target.canonicalize(){
            Ok(path)=>path,
            Err(_)=>{
                // node parity (measured v22.24.0): EVERY unresolvable
                // relative/absolute specifier rejects the import capability
                // with an `Error` — never a `TypeError` — whose `code` is
                // "ERR_MODULE_NOT_FOUND", whose message names the resolved
                // path and the importing module, and whose own `url` is the
                // target's file URL. ENOENT and ENOTDIR (a non-directory path
                // component) are indistinguishable to the guest, and
                // `catch (e) { if (e.code === "ERR_MODULE_NOT_FOUND") … }` is
                // the standard idiom a handle-less TypeError breaks.
                let missing=Self::module_path_display(&target);
                let reason=self.module_rejection("Error",
                    &Self::module_resolution_message("ERR_MODULE_NOT_FOUND",&missing,&referrer),
                    "ERR_MODULE_NOT_FOUND",&missing)?;
                return self.make_rejected_promise(reason);
            },
        };
        if identity.is_dir(){
            // node parity: a specifier that resolves to a directory is
            // "ERR_UNSUPPORTED_DIR_IMPORT" — ES modules have no directory or
            // index resolution. (The read would otherwise fail with a raw
            // host errno string, which names neither the rule nor the path.)
            // The message and `url` use the *resolved* (real) directory, which
            // is what node's resolved URL names.
            let reason=self.module_rejection("Error",
                &Self::module_resolution_message("ERR_UNSUPPORTED_DIR_IMPORT",&identity,&referrer),
                "ERR_UNSUPPORTED_DIR_IMPORT",&identity)?;
            return self.make_rejected_promise(reason);
        }
        let promise=self.vm_pending_promise()?;
        if let Some(id)=self.module_identity_paths.get(&identity).copied(){
            self.queue_module_import(id,promise.clone())?;
        }else{
            // A dynamic `import(…)` dispatched OUTSIDE a module graph — an
            // eval or `Function` scope in a plain Script or standalone-module
            // entry — still needs the graph scheduler to load, instantiate
            // and evaluate the target. Open it here: `exec` hands control
            // back to the entry runner as soon as the frame stack unwinds,
            // and that runner drains the scheduler (see
            // `run_verified_module`'s `plain_dynamic_drain` arm), exactly as
            // `run_script_with_imports` does for a top-level dynamic import.
            if !self.module_graph_stepping{
                self.module_graph_stepping=true;
                self.plain_dynamic_drain=true;
            }
            let path=target.to_str().ok_or("unsupported non-UTF8 dynamic import path")?;
            let source=self.make_promise(Value::Undefined)?;
            self.vm_queue_promise_job(PromiseJob{source,target:promise.clone(),
                fulfill:Value::BuiltinMethod{method:"ModuleInternal.load".into(),receiver:Box::new(Value::String(path.into()))},
                reject:Value::Undefined,finally:false,adopt:false,thenable:false,restore:None,await_frame:None})?;
        }
        Ok(promise)
    }

    /// node's wording for the two host-resolution failures an ES module import
    /// can reject with, given the resolved target and the importing module.
    /// The direct `import(…)` path and a failure inside a newly loaded graph
    /// both build their message here, so they cannot drift apart.
    fn module_resolution_message(code:&str,resolved:&std::path::Path,
        importer:&std::path::Path)->String{
        match code{
            "ERR_UNSUPPORTED_DIR_IMPORT"=>format!(
                "Directory import '{}' is not supported resolving ES modules imported from {}",
                resolved.display(),importer.display()),
            _=>format!("Cannot find module '{}' imported from {}",
                resolved.display(),importer.display()),
        }
    }

    /// `file:` URL of a module path with the historical JX percent-encoding
    /// (unreserved ASCII kept verbatim, every other byte `%XX`). Used for
    /// `import.meta.url` and for the `url` node puts on a dynamic-import
    /// rejection, so both spell the same URL for the same file.
    fn module_file_url(path:&std::path::Path)->String{
        let mut url=String::from("file://");
        for b in path.to_string_lossy().bytes(){
            if b.is_ascii_alphanumeric()||matches!(b,b'/'|b'-'|b'_'|b'.'|b'~'){url.push(char::from(b));}
            else{use std::fmt::Write;let _=write!(&mut url,"%{b:02X}");}
        }
        url
    }

    /// Lexically normalise a path for a diagnostic: drop `.` segments and
    /// resolve `..` against the parent chain WITHOUT touching the file system,
    /// clamped at the root. A path that resolved cannot contain either (it was
    /// canonicalised), so this only affects the path that does not exist — and
    /// it makes the message name the path node names when the specifier
    /// itself carries `..`.
    fn module_path_display(path:&std::path::Path)->std::path::PathBuf{
        use std::path::{Component,PathBuf};
        let mut out=PathBuf::new();
        for c in path.components(){
            match c{
                Component::CurDir=>{},
                Component::ParentDir=>{
                    if !out.pop()&&!out.has_root(){out.push("..");}
                },
                other=>out.push(other.as_os_str()),
            }
        }
        if out.as_os_str().is_empty(){out.push(".");}
        out
    }

    /// A dynamic-import rejection reason shaped like node's: an `Error` of
    /// `kind` whose own enumerable `code` is `code` and whose own enumerable
    /// `url` is the file URL of `target`. node's loader errors carry both
    /// (measured v22.24.0), and guests branch on `code`.
    fn module_rejection(&mut self,kind:&str,message:&str,code:&str,
        target:&std::path::Path)->Result<Value,String>{
        let reason=self.vm_make_error(kind,message)?;
        self.tag_module_rejection(reason,Some(code),Some(target))
    }

    /// Attach node's `code` / `url` own enumerable properties to an already
    /// allocated rejection reason. Either may be absent (a system read error
    /// keeps node's `code` but has no module URL; a syntax error has neither).
    fn tag_module_rejection(&mut self,reason:Value,code:Option<&str>,
        target:Option<&std::path::Path>)->Result<Value,String>{
        if let Some(code)=code{
            if !self.vm_set_prop(reason.clone(),Value::String("code".into()),
                    Value::String(code.into()))?{
                return Err("cannot tag dynamic import rejection".into());
            }
        }
        if let Some(target)=target{
            if !self.vm_set_prop(reason.clone(),Value::String("url".into()),
                    Value::String(Self::module_file_url(target).into()))?{
                return Err("cannot tag dynamic import rejection".into());
            }
        }
        Ok(reason)
    }

    fn queue_module_import(&mut self,id:crate::vm::modules::ModuleId,target:Value)->Result<(),String>{
        let ns=self.module_namespaces.get(&id).cloned().ok_or("missing cached namespace")?;
        // A dynamic `import(…)` reached only through `eval` leaves the graph
        // with no completion group: the cycle bookkeeping is set up only when a
        // module has a *top-level* dynamic `import(…)`, so an eval-only graph
        // runs the synchronous path with empty groups. When the group is absent
        // the target module is already linked and its namespace is ready, so
        // complete the import from an already-fulfilled source — the synchronous
        // graph's final job drain fulfils it exactly as the group promise would
        // in the asynchronous graph.
        let source=match self.module_cycle_group.get(&id).copied(){
            Some(group)=>self.module_cycle_promises.get(&group).cloned().ok_or("missing import completion promise")?,
            None=>self.make_promise(Value::Undefined)?,
        };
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
    pub(crate) fn gc_hidden_roots(&self) -> Vec<Value> {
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
        // The recyclable `for-of` step result (see `iter_step_result`): it is
        // held between two steps of a loop, so a collection inside the body
        // must keep it alive.
        if let Some(v) = &self.iter_step_result {
            hidden.push(v.clone());
        }
        // A callee tail-handoff sub-run's captured completion is held between
        // the stop hook and `resume_baseline_tail_to`'s `take()`. Nothing
        // allocates in that window today, but rooting it makes the capture
        // safe by construction rather than by argument.
        if let Some(outcome) = &self.baseline_stop_result {
            hidden.push(match outcome {
                Ok(v) | Err(v) => v.clone(),
            });
        }
        if let Some(v) = &self.agent_broadcast_callback {
            hidden.push(v.clone());
        }
        hidden
    }

    /// Pin the same complete JavaScript root census that the VM's collector
    /// traces, *before* entering an admitted native region. This covers
    /// frame/closure/callback/constructor state, parked generators, Promise
    /// reactions, module continuations, global and per-realm intrinsics,
    /// pending exceptions/finally values and the interpreter's hidden roots.
    ///
    /// The native emitter must STILL provide precise machine stackmaps and
    /// code-generated V2 values; this bridge cannot certify actual execution.
    pub fn pin_all_roots_before_native(
        &mut self,
    ) -> Result<crate::vm::native_root_bridge::NativeVmRootSet, String> {
        let hidden = self.gc_hidden_roots();
        let roots = crate::vm::helpers::gather_vm_roots(self, &hidden);
        crate::vm::native_root_bridge::NativeVmRootSet::pin_object_roots(
            &mut self.heap,
            &roots,
        )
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
            // Reactions live on their promise (`vm_pending_reaction_count`
            // counts those plus the flat waiter list); the flat list alone
            // would report zero for a reaction parked on a pending promise.
            pending_reactions:self.vm_pending_reaction_count(),active_job:self.active_promise_job.is_some(),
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
        for w in &self.atomics_async_waiters {
            crate::vm::helpers::push_value_roots(&w.promise,roots);
        }
        for j in self.promise_jobs.iter().chain(self.promise_waiters.iter()).chain(self.active_promise_job.iter()) {
            j.roots(roots);
        }
        crate::vm::helpers::push_opt_value_roots(self.done.as_ref(), roots);
        crate::vm::helpers::push_opt_value_roots(self.module_graph_result.as_ref(),roots);
        for env in self.module_envs.values(){crate::vm::helpers::push_opt_value_roots(Some(env),roots);}
        for value in self.module_namespaces.values()
            .chain(self.module_deferred_namespaces.values())
            .chain(self.module_cycle_promises.values()){
            crate::vm::helpers::push_opt_value_roots(Some(value),roots);
        }
        for value in self.module_failed.values(){crate::vm::helpers::push_opt_value_roots(Some(value),roots);}
        for value in self.template_registry.values(){crate::vm::helpers::push_value_roots(value,roots);}
        crate::vm::helpers::push_opt_value_roots(self.module_loading_target.as_ref(),roots);
        crate::vm::helpers::push_opt_value_roots(self.agent_broadcast_callback.as_ref(),roots);
        for frame in self.module_parked.values(){roots.extend(frame.gc_roots());}
        // The generator currently executing is owned by this interpreter even
        // when no frame register retains its object after a guest callback.
        if let Some(id)=self.gen_run { roots.push(ObjectRef(id)); }
        if let Some(a)=&self.rejection_audit {
            roots.extend(a.unhandled.iter().copied().map(ObjectRef));
        }
    }
    pub(crate) fn remap_promise_jobs(&mut self, remap: &[usize]) {
        for w in &mut self.atomics_async_waiters {
            assert!(crate::vm::helpers::remap_value_mut(&mut w.promise,remap),
                "asynchronous Atomics wait Promise must be a moving-GC root");
        }
        for j in self.promise_jobs.iter_mut().chain(self.promise_waiters.iter_mut()).chain(self.active_promise_job.iter_mut()) {
            j.remap(remap);
        }
        crate::vm::helpers::remap_opt_value_mut(self.done.as_mut(), remap);
        crate::vm::helpers::remap_opt_value_mut(self.module_graph_result.as_mut(),remap);
        for env in self.module_envs.values_mut(){crate::vm::helpers::remap_opt_value_mut(Some(env),remap);}
        for value in self.module_namespaces.values_mut()
            .chain(self.module_deferred_namespaces.values_mut())
            .chain(self.module_cycle_promises.values_mut()){
            crate::vm::helpers::remap_opt_value_mut(Some(value),remap);
        }
        for value in self.module_failed.values_mut(){crate::vm::helpers::remap_opt_value_mut(Some(value),remap);}
        for value in self.template_registry.values_mut(){
            assert!(crate::vm::helpers::remap_value_mut(value,remap),
                "cached template object must remain a valid moving-GC root");
        }
        crate::vm::helpers::remap_opt_value_mut(self.module_loading_target.as_mut(),remap);
        crate::vm::helpers::remap_opt_value_mut(self.agent_broadcast_callback.as_mut(),remap);
        for frame in self.module_parked.values_mut(){let _=frame.remap_refs(remap);}
        for p in self.pending_stack.iter_mut().flatten() {
            crate::vm::helpers::remap_opt_value_mut(p.value.as_mut(), remap);
        }
        crate::vm::helpers::remap_opt_value_mut(self.gen_escape.as_mut(), remap);
        crate::vm::helpers::remap_opt_value_mut(self.iter_step_result.as_mut(), remap);
        // The captured callee completion is a live root while a sub-run is
        // stopping (`gc_hidden_roots` lists it), so a moving collection must
        // relocate it like every other hidden root.
        if let Some(outcome) = self.baseline_stop_result.as_mut() {
            let v = match outcome {
                Ok(v) | Err(v) => v,
            };
            crate::vm::helpers::remap_opt_value_mut(Some(v), remap);
        }
        if let Some(old)=self.gen_run {
            let next=remap.get(old).copied().filter(|&id|id!=usize::MAX)
                .expect("running generator identity must be a moving-GC root");
            self.gen_run=Some(next);
        }
        if let Some(a)=&mut self.rejection_audit {
            for set in [&mut a.handled,&mut a.unhandled]{
                *set=std::mem::take(set).into_iter().filter_map(|i|remap.get(i).copied().filter(|n|*n!=usize::MAX)).collect();
            }
        }
    }

    fn exec(&mut self) -> Result<Value, String> {
        let r = self.exec_inner();
        // Opcode-family census dump (diagnostic, `JX_VM_OPCOUNTS`). Wrapping
        // the loop rather than sprinkling dumps over every exit keeps the hot
        // path untouched and covers normal, abrupt and error returns alike.
        if self.vm_op_counts {
            dump_vm_op_counts();
        }
        if self.vm_decode_stats {
            let total=self.vm_decode_cache_hits+self.vm_decode_cache_misses;
            eprintln!(
                "JX-VM-DECODE-CACHE hits={} misses={} lookups={} hit_rate={:.4}%",
                self.vm_decode_cache_hits,self.vm_decode_cache_misses,total,
                if total==0{0.0}else{self.vm_decode_cache_hits as f64*100.0/total as f64}
            );
        }
        if self.ic_stats_on && (self.ic_site_hits != 0 || self.ic_site_misses != 0) {
            let total = self.ic_site_hits + self.ic_site_misses;
            eprintln!(
                "JX-VM-SITE-IC hits={} misses={} total={} hit_rate={:.4}%",
                self.ic_site_hits,
                self.ic_site_misses,
                total,
                (self.ic_site_hits as f64) * 100.0 / (total as f64)
            );
        }
        r
    }

    fn exec_inner(&mut self) -> Result<Value, String> {
        let mut jobs_run = 0usize;
        // Keep one strong bytecode arena reference for the entire stable epoch.
        // Dynamic eval/Function and module merging replace or make_mut the Rc;
        // the pointer identity check below invalidates this cache immediately.
        // No instruction pointer or heap object is retained across safepoints.
        let mut dispatch_module: Option<Rc<BytecodeModule>> = None;
        loop {
            // A nested EvaluateSync stops exactly when the deferred module
            // returns to its caller depth, before executing any caller op.
            if self.deferred_eval_depth.last().is_some_and(|limit|
                self.frames.len()==*limit){return Ok(Value::Undefined);}
            // A callee tail-handoff sub-run is over the moment the stack is back
            // at the depth its caller asked for — a capture hook below already
            // recorded the completion, and the frame now on top is the caller's
            // (a native Tier-1 frame) which must NOT run a bytecode op. `<=` is
            // the fail-closed form: an over-popped stack stops here too instead
            // of running the caller's caller. Inert (`None`) on every run that
            // never armed a sub-run.
            if self.baseline_stop_depth.is_some_and(|d| self.frames.len()<=d) {
                return Ok(Value::Undefined);
            }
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
            // The collector itself is a no-op until collection_due(). Do
            // not allocate/copy the hidden-root list every bytecode step;
            // build the identical root census only at a real safepoint.
            // GC schedule, threshold, precise roots and remapping unchanged.
            if self.heap.collection_due() {
                let hidden = self.gc_hidden_roots();
                crate::vm::helpers::gc_maybe_collect(self, &hidden);
            }
            // One frame-stack length load serves both "no frames left"
            // checkpoints below (module-graph drain and job checkpoint).
            // The two conditions are disjoint in what they do, so the merged
            // test keeps each body's guards exactly as they were.
            let frames_empty = self.frames.is_empty();
            if self.module_graph_stepping && frames_empty{
                return Ok(self.done.take().unwrap_or(Value::Undefined));
            }
            // A job checkpoint runs only after the current script/job's
            // frame stack has unwound, never during a nested guest call.
            if frames_empty && (self.done.is_some() || self.root_awaiting) {
                // A PARKED Tier-1 operation just returned to its native
                // caller. The synchronous program it belongs to is still
                // running, so the promise-job checkpoint is not owed here: a
                // reaction queued earlier must not run between two statements
                // of the same script (`HostEnqueuePromiseJob` ordering). Hand
                // the operation's completion value back with `promise_jobs`
                // untouched; the driver's script boundary drains the queue
                // (`drain_microtasks_at_script_end`), and a top-level `exec`
                // keeps this checkpoint unchanged. `root_awaiting` is NOT
                // short-circuited: that operation is itself suspended and can
                // only make progress through the checkpoint below.
                if self.in_baseline_op && self.done.is_some() && !self.root_awaiting {
                    return self.done.take().ok_or("missing operation completion".into());
                }
                // Resolve notified or timed-out waitAsync Promises in VM job
                // order. A non-observed Promise does not retain the process.
                if self.vm_atomics_async_poll()? {continue;}
                if self.active_module_unit.is_some() && !self.root_awaiting {
                    return self.done.take().ok_or("missing module completion".into());
                }
                if let Some(job) = self.promise_jobs.pop_front() {
                    // ClearWeakRefs: a microtask starts a new Job. A target
                    // dereferenced by the *previous* Job must no longer be a
                    // strong root unless ordinary JS references still own it.
                    self.weak_kept_alive.clear();
                    jobs_run += 1;
                    if jobs_run > 1_000_000 {
                        return Err("RangeError: promise job limit exceeded".into());
                    }
                    let module = self.module.clone().ok_or("promise job without module")?;
                    self.vm_run_promise_job(&module, job)?;
                    continue;
                }
                // A GC finalizer is a host job, not an ordinary JS call
                // running reentrantly inside the collector. Schedule only
                // after all normal Promise jobs at this checkpoint. A fresh
                // fulfilled source Promise carries the held value as the
                // exact callback argument; its receiver is undefined.
                if let Some(cleanup)=self.finalization_pending.pop_front(){
                    let source=self.vm_pending_promise()?;
                    self.vm_settle_job_promise(source.clone(),false,cleanup.holdings)?;
                    let target=self.vm_pending_promise()?;
                    self.vm_queue_promise_job(PromiseJob{
                        source,target,fulfill:cleanup.callback,
                        reject:Value::Undefined,finally:false,adopt:false,
                        thenable:false,restore:None,await_frame:None,
                    })?;
                    continue;
                }
                if self.vm_atomics_async_is_observed() {
                    // Pending async waiters have already been registered with
                    // the canonical SharedBacking. A different OS agent can
                    // notify them while this VM has no runnable guest job.
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    continue;
                }
                if self.root_awaiting {
                    return Err("entry await remains pending with no runnable jobs".into());
                }
                self.weak_kept_alive.clear();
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
            let installed = self.module.as_ref().ok_or("interpreter: no module installed")?;
            if !dispatch_module.as_ref().is_some_and(|m| Rc::ptr_eq(m, installed)) {
                dispatch_module = Some(Rc::clone(installed));
            }
            // Predecoded dispatch epoch (VM plan P4). Runs a whole stable
            // epoch of instructions through the flattened fixed-width
            // instruction stream, and returns here at the first
            // re-resolution point — a call, a return, an exception, a GC
            // guard, `eval`/`Function`, a module change, a generator park, a
            // job boundary, or an opcode outside the inline set. Every
            // opcode outside that set is executed by the canonical
            // `step_instr_cached`, so behaviour is unchanged; the epoch only
            // removes per-step dispatch machinery.
            //
            // `JX_VM_PREDECODE=0` is the defined fallback: the canonical
            // single-step dispatcher runs directly, exactly as before.
            let stepped = if self.predecode_on {
                self.decoded_epoch(dispatch_module.as_deref().unwrap())
            } else {
                // The single-step path has no pure batch to keep alive, so the
                // "was this a fused leaf" answer is dropped here.
                self.step_instr_cached(dispatch_module.as_deref().unwrap(), true)
                    .map(|_| ())
            };
            match stepped {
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
                        let home=self.vm_current_guest_realm();
                        let v = match if home==0 {self.vm_make_error(kind,msg)}
                            else {self.vm_make_error_for_realm(home,kind,msg)} {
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
        // Nested generator continuation uses this conservative single-step
        // entry; the main loop goes through step_instr_cached instead.
        let module = self.module.clone().ok_or("interpreter: no module installed")?;
        self.step_instr_cached(&module, true).map(|_| ())
    }

    /// True when [`Self::step_instr_cached`] executes `op` in its OWN inline
    /// lane, before it delegates to `exec_rest`.
    ///
    /// This enumeration is what lets the predecoded epoch skip the inline-lane
    /// re-match: an opcode OUTSIDE this set is handled entirely by `exec_rest`,
    /// so calling `exec_rest` directly from the epoch is the same call
    /// `step_instr_cached` would make, minus the instruction re-fetch and the
    /// re-match of the 40-byte `Instr` against every inline arm. An opcode
    /// INSIDE the set keeps the canonical route.
    ///
    /// Both failure directions are benign. A set that is too LARGE only loses
    /// the saving (the canonical route still runs the same body). A set that is
    /// too SMALL makes `exec_rest` report `unhandled instruction` loudly rather
    /// than executing anything wrong. Keep it in lockstep with the arms of
    /// `step_instr_cached`.
    #[inline]
    fn step_inline_lane(op: Opcode) -> bool {
        matches!(
            op,
            Opcode::Const
                | Opcode::Mov
                | Opcode::Undef
                | Opcode::Null
                | Opcode::Bool
                | Opcode::Tdz
                | Opcode::CheckTDZ
                | Opcode::Str
                | Opcode::ToBoolean
                | Opcode::TypeOf
                | Opcode::RefError
                | Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::Div
                | Opcode::Mod
                | Opcode::BitAnd
                | Opcode::Lt
                | Opcode::Le
                | Opcode::Gt
                | Opcode::Ge
                | Opcode::Ne
                | Opcode::StrictNe
                | Opcode::Jmp
                | Opcode::LoopPoll
                | Opcode::Jcc
                | Opcode::Closure
                | Opcode::Call
                | Opcode::Ret
        )
    }

    /// Execute the instruction at the top frame's PC.
    ///
    /// `count` gates the opcode-family census. The predecoded epoch counts
    /// every instruction it dispatches itself (inline or delegated), so it
    /// passes `false` here; every other caller passes `true`. Either way the
    /// census sees exactly one increment per executed instruction.
    ///
    /// Returns `true` only when the instruction was a FUSED NUMERIC LEAF call,
    /// which writes one register, advances the PC and provably touches nothing
    /// else (no frame push/pop, no module/realm change, no generator start, no
    /// deferred-eval or module boundary), so the predecoded epoch may continue
    /// its pure batch. A fused `BigInt(<primitive>)` call qualifies too, but
    /// only while the GC budget is not due: it allocates the result box, so it
    /// reports the budget poll instead of deferring a collection. Every other
    /// path returns `false` and the epoch re-runs its re-resolution checks.
    ///
    /// # Why this is `#[inline(never)]` (code layout, not logic)
    ///
    /// `decoded_epoch` delegates to this function on EVERY path that leaves
    /// the pure batch — a per-arm lane miss, the whole `_` fallback, and the
    /// constant/register guard failures — which is 17 distinct
    /// call sites inside one 1 000-line loop. With `#[inline(always)]` the
    /// optimiser duplicated this ~390-line instruction executor at ALL 17 of
    /// them, and `decoded_epoch` grew to **198 KB** of machine code (measured
    /// with `nm --size-sort` on the CI artifact: 0x30585 bytes) — six times the
    /// whole 32 KB L1 instruction cache, for a function whose actually-executed
    /// working set is ~19 KB. The copies also duplicated ~21 error-`format!`
    /// sites, ~40 `Value` drop-glue blocks and ~12 panic landing pads apiece.
    ///
    /// Outlining it gives ONE shared body plus one `call` per *delegated*
    /// instruction. A delegated instruction is by definition one that runs real
    /// work (a call, an allocation, a property store, a throw), so a call frame
    /// there is noise; and the opcodes that stay on the pure path never touch
    /// this function at all, so the hot dispatch loop gets strictly tighter.
    ///
    /// The body, the guards, the order, the error text, the PC advance and the
    /// returned flag are byte-identical — only the physical code layout moves.
    #[inline(never)]
    fn step_instr_cached(&mut self, module: &BytecodeModule, count: bool) -> Result<bool, String> {
        // The delegated dispatcher reads the register file directly, so a
        // deferred BigInt ([`Self::pending_bigint`]) is boxed before it runs.
        self.materialize_pending_bigint()?;
        {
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
            // Opcode-family census (diagnostic, `JX_VM_OPCOUNTS`). One plain
            // bool load off `self` when off — no environment lookup, no
            // counter touch, and the branch is perfectly predicted.
            if count && self.vm_op_counts {
                VM_OP_COUNTS[instr.opcode() as usize]
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            match instr {
                Instr::Const { dst, k } => {
                    let (dst, k) = (*dst, *k);
                    let c = func.constants.get(k as usize).ok_or("const index out of range")?;
                    // A string constant is re-materialized into its register
                    // on EVERY execution — a loop-invariant property key pays
                    // one String allocation per iteration. When the
                    // destination register already holds an equal String, keep
                    // it: JS strings compare by value, so the register's
                    // semantic content is unchanged, and the comparison is far
                    // cheaper than the clone's allocate/copy/free cycle.
                    if let crate::vm::bytecode::Constant::Str(s) = c {
                        let f = self.frames.last_mut().ok_or("empty frame stack")?;
                        let slot = f.regs.get_mut(dst as usize)
                            .ok_or_else(|| Self::reg_oob(dst))?;
                        if !matches!(slot, Value::String(cur) if cur == s) {
                            *slot = Value::String(s.clone().into());
                        }
                        f.pc = Pc::new(pc.block, pc.offset + 1);
                        return Ok(false);
                    }
                    self.set_reg_step(dst, c.to_value(), pc)?;
                }
                Instr::Mov { dst, src } => {
                    let (dst, src) = (*dst, *src);
                    // One frame resolution for the source read AND the
                    // destination write: get_reg + set_reg_step each
                    // re-resolved the top frame (a length load, a bounds
                    // check and a pointer computation apiece).
                    //
                    // The source register stays live after a `Mov` (registers
                    // are read-many), so this read MUST copy; it uses the
                    // inlined clone so a scalar move never pays the outlined
                    // `Value::clone` call.
                    let f = self.frames.last_mut().ok_or("empty frame stack")?;
                    let v = f.regs.get(src as usize)
                        .map(crate::vm::ops_objects::clone_value)
                        .ok_or_else(|| Self::reg_oob(src))?;
                    let slot = f.regs.get_mut(dst as usize)
                        .ok_or_else(|| Self::reg_oob(dst))?;
                    Self::store_value(slot, v);
                    f.pc = Pc::new(pc.block, pc.offset + 1);
                }
                Instr::Undef { dst } => {
                    let dst = *dst;
                    { self.set_reg_step(dst, Value::Undefined, pc)?; }
                }
                Instr::Null { dst } => {
                    let dst = *dst;
                    { self.set_reg_step(dst, Value::Null, pc)?; }
                }
                Instr::Bool { dst, val } => {
                    let (dst, val) = (*dst, *val);
                    { self.set_reg_step(dst, Value::Bool(val), pc)?; }
                }
                Instr::Tdz { dst } => {
                    let dst = *dst;
                    { self.set_reg_step(dst, Value::TdzSentinel, pc)?; }
                }
                Instr::CheckTDZ { dst, src } => {
                    let (dst, src) = (*dst, *src);
                    // One frame resolution for the TDZ test AND the write
                    // (the former `get_reg` + `set_reg_step` pair resolved
                    // the top frame twice). The sentinel test is a
                    // discriminant compare on the borrowed slot, so the
                    // common "already initialized" path takes no extra copy.
                    let f = self.frames.last_mut().ok_or("empty frame stack")?;
                    let tdz = matches!(
                        f.regs
                            .get(src as usize)
                            .ok_or_else(|| Self::reg_oob(src))?,
                        Value::TdzSentinel
                    );
                    if tdz {
                        // pc_ssa.md §5.3 erratum E, exceptional continuation:
                        // a read of an uninitialized let/const binding is a
                        // ReferenceError abrupt completion, raised through the
                        // same handler mechanism as `Throw` (never a panic).
                        // Returned as an Err string; the exec loop materialises
                        // it as a real ReferenceError object and unwinds.
                        return Err(
                            "ReferenceError: Cannot access variable before initialization".into(),
                        );
                    }
                    if dst != src {
                        let v = f
                            .regs
                            .get(src as usize)
                            .map(crate::vm::ops_objects::clone_value)
                            .ok_or_else(|| Self::reg_oob(src))?;
                        let slot = f
                            .regs
                            .get_mut(dst as usize)
                            .ok_or_else(|| Self::reg_oob(dst))?;
                        Self::store_value(slot, v);
                    }
                    f.pc = Pc::new(pc.block, pc.offset + 1);
                }
                Instr::Str { dst, k } => {
                    let (dst, k) = (*dst, *k);
                    let c = func.constants.get(k as usize).ok_or("const index out of range")?;
                    match c {
                        crate::vm::bytecode::Constant::Str(s) => {
                            // A string constant is re-materialized into its
                            // register on EVERY execution — a loop-invariant
                            // property key pays one String allocation per
                            // iteration. When the destination register already
                            // holds an equal String, keep it: JS strings
                            // compare by value, so the register's semantic
                            // content is unchanged, and the comparison is far
                            // cheaper than the clone's allocate/copy/free
                            // cycle. Same recipe as the `Const` arm above.
                            let f = self.frames.last_mut().ok_or("empty frame stack")?;
                            let slot = f.regs.get_mut(dst as usize)
                                .ok_or_else(|| Self::reg_oob(dst))?;
                            if !matches!(slot, Value::String(cur) if cur == s) {
                                *slot = Value::String(s.clone().into());
                            }
                            f.pc = Pc::new(pc.block, pc.offset + 1);
                        }
                        crate::vm::bytecode::Constant::Utf16(u) => {
                            // Same value-equality recipe for the ill-formed
                            // (lone-surrogate) string family: the register
                            // keeps its current code units when they already
                            // equal the constant's.
                            let f = self.frames.last_mut().ok_or("empty frame stack")?;
                            let slot = f.regs.get_mut(dst as usize)
                                .ok_or_else(|| Self::reg_oob(dst))?;
                            if !matches!(slot, Value::Utf16String(cur) if cur == u) {
                                *slot = Value::from_utf16_units(u.clone());
                            }
                            f.pc = Pc::new(pc.block, pc.offset + 1);
                        }
                        _ => return Err("Str operand must be a string constant".into()),
                    }
                }
                Instr::ToBoolean { dst, src } => {
                    let (dst, src) = (*dst, *src);
                    let b = crate::vm::helpers::to_boolean_heap(&self.heap, self.get_reg_ref(src)?);
                    self.set_reg_step(dst, Value::Bool(b), pc)?;
                }
                Instr::TypeOf { dst, src } => {
                    let (dst, src) = (*dst, *src);
                    let v = self.get_reg_ref(src)?;
                    if matches!(v, Value::TdzSentinel) {
                        // `typeof` of an uninitialized let/const binding
                        // throws ReferenceError (spec), same as a read.
                        return Err(
                            "ReferenceError: Cannot access variable before initialization".into(),
                        );
                    } else {
                        // %Function.prototype% is callable even though it
                        // has a canonical heap object, not a closure fid.
                        let s=if matches!(v,Value::Object(o) if self.vm_is_function_prototype(*o)){
                            "function".to_owned()
                        }else{crate::vm::helpers::type_of(v,&self.heap)};
                        self.set_reg_step(dst,Value::String(s.into()),pc)?;
                    }
                }
                Instr::RefError { name, .. } => {
                    let name = *name;
                    // Reading an undeclared variable: ReferenceError abrupt
                    // completion through the handler table (never a panic).
                    let n = self.get_reg_ref(name)?;
                    let label = match n {
                        Value::String(s) => s.clone(),
                        other => render(other.clone()).into(),
                    };
                    return Err(format!("ReferenceError: {label} is not defined"));
                }
                // Primitive-only numeric lane: no observable ToPrimitive,
                // conversion callbacks, BigInt, allocation or GC checkpoint.
                // Reuse the canonical numeric helper for exact signed-zero,
                // division, overflow and NaN semantics. Other types retain
                // the full interpreter path and its exception boundaries.
                Instr::Add { dst, a, b } | Instr::Sub { dst, a, b }
                | Instr::Mul { dst, a, b } | Instr::Div { dst, a, b }
                | Instr::Mod { dst, a, b } => {
                    let (dst, a, b) = (*dst, *a, *b);
                    let op = match instr {
                        Instr::Add { .. } => NumOp::Add,
                        Instr::Sub { .. } => NumOp::Sub,
                        Instr::Mul { .. } => NumOp::Mul,
                        Instr::Div { .. } => NumOp::Div,
                        _ => NumOp::Mod,
                    };
                    if !self.fused_numeric_binop_step(a,b,dst,pc,op)? {
                        self.exec_rest(module,instr)?;
                    }
                }
                // ECMAScript bitwise AND of two Int32 primitives has no
                // observable ToNumeric step and no BigInt/heap involvement.
                // Int32 bitwise AND is precisely Rust i32 bitwise AND.
                Instr::BitAnd { dst,a,b } => {
                    let (dst,a,b)=(*dst,*a,*b);
                    if !self.fused_int_binop_step(a,b,dst,pc,|x,y|Value::Int(x & y))? {
                        self.exec_rest(module,instr)?;
                    }
                }
                // Compare exact primitive Int32 operands with no coercion.
                // Signed order, equality and inequality are those of JS
                // Number for i32, including no NaN or signed-zero risk.
                Instr::Lt {dst,a,b} | Instr::Le {dst,a,b}
                | Instr::Gt {dst,a,b} | Instr::Ge {dst,a,b}
                | Instr::Eq {dst,a,b} | Instr::Ne {dst,a,b}
                | Instr::StrictEq {dst,a,b} | Instr::StrictNe {dst,a,b} => {
                    let (dst,a,b)=(*dst,*a,*b);
                    let cmp: fn(i32,i32)->bool = match instr {
                        Instr::Lt{..}=>|x,y| x<y,
                        Instr::Le{..}=>|x,y| x<=y,
                        Instr::Gt{..}=>|x,y| x>y,
                        Instr::Ge{..}=>|x,y| x>=y,
                        Instr::Ne{..}|Instr::StrictNe{..}=>|x,y| x!=y,
                        _=>|x,y| x==y,
                    };
                    if !self.fused_int_binop_step(a,b,dst,pc,|x,y|Value::Bool(cmp(x,y)))? {
                        self.exec_rest(module,instr)?;
                    }
                }
                // Collapse the common pure control-flow and call dispatch
                // levels; all continuation, realm and exception machinery
                // remains in the existing canonical helpers.
                Instr::Jmp { target } | Instr::LoopPoll { target } => {
                    let target = *target;
                    // Saturating backedge counter (advisory). Same rule as the
                    // predecoded epoch's branch arms, so the census is
                    // identical whether or not the epoch is enabled.
                    if self.feedback_on {
                        let fid = self.frames.last().map(|f| f.func).unwrap_or(u32::MAX);
                        self.feedback_note_backedge(module, fid, pc.block, target);
                    }
                    self.jump(target)
                }
                Instr::Jcc { cond, target } => {
                    let taken = crate::vm::helpers::to_boolean_heap(&self.heap, self.get_reg_ref(*cond)?);
                    if taken {
                        if self.feedback_on {
                            let fid = self.frames.last().map(|f| f.func).unwrap_or(u32::MAX);
                            self.feedback_note_backedge(module, fid, pc.block, *target);
                        }
                        self.jump(*target);
                    } else {
                        self.jump(pc.block+1);
                    }
                }
                Instr::Closure { dst, fid } => {
                    self.set_reg_step(*dst, Value::Closure { func: *fid as usize, env: 0 }, pc)?;
                }
                Instr::Call { dst, callee, args } => {
                    // A verified leaf containing ONLY non-allocating scalar
                    // bytecode may execute as one fused VM Call. It never
                    // installs an AST interpreter, guest callback or native
                    // engine; all other calls use the exact existing path.
                    //
                    // The callee is read through ONE frame resolution, and the
                    // owned copy `exec_call` needs is taken only when the callee
                    // cannot possibly be a fused leaf — so a non-leaf call pays
                    // exactly what it paid before, while a fused call skips the
                    // `Value` clone (and its `Drop`) entirely.
                    // `BigInt(<primitive>)` on the global builtin: the digits
                    // are a pure function of the argument, so the canonical
                    // call's argument `Vec`, frame push and name dispatch are
                    // pure overhead. Tried before the callee is cloned — the
                    // clone is two allocations per call. The fused form
                    // allocates the result box, so it stays a pure step only
                    // while the GC budget is not due; the epoch's top-of-loop
                    // check then collects.
                    if self.try_fused_bigint_call(*callee, args, *dst, pc)? {
                        return Ok(!self.heap.collection_due());
                    }
                    let mut callee_owned: Option<Value> = None;
                    let inline_fid = {
                        let f = self.frames.last().ok_or("empty frame stack")?;
                        let v = f.regs.get(*callee as usize)
                            .ok_or_else(|| Self::reg_oob(*callee))?;
                        let fid = match v {
                            Value::Closure{func,..}=>Some(*func),
                            Value::Object(o) if crate::vm::helpers::is_closure(&self.heap,*o)=>{
                                crate::vm::helpers::heap_get(&self.heap,*o).ok().and_then(|h|{
                                    match h.fields.first() {
                                        Some(Value::Int(n)) if *n>=0=>Some(*n as usize),
                                        Some(Value::Float(n)) if n.is_finite() && *n>=0.0
                                            && n.fract()==0.0=>Some(*n as usize),
                                        _=>None,
                                    }
                                })
                            }
                            _=>None,
                        };
                        if fid.is_none() {
                            callee_owned = Some(v.clone());
                        }
                        fid
                    };
                    if let Some(fid)=inline_fid {
                        // `true` = the call was fused into this instruction and
                        // left the world exactly as it found it (register write
                        // + PC advance only), so a predecoded epoch may keep
                        // dispatching without re-running its re-resolution
                        // checks. Every other path reports `false`.
                        if self.try_inline_numeric_leaf_step(module,fid,args,*dst,pc)? {
                            return Ok(true);
                        }
                    }
                    // A leaf-shaped callee that could not be fused (non-numeric
                    // operand, GC due, parked continuation, depth, second
                    // realm) takes the canonical call, which needs the owned
                    // value: re-read it, exactly as `get_reg` would.
                    let f = match callee_owned {
                        Some(v) => v,
                        None => self.get_reg(*callee)?,
                    };
                    // Register-source fast path: a plain guest closure fills
                    // its frame straight from the caller's argument registers
                    // (one clone per argument, no argument Vec). Any other
                    // callee — builtin, bound function, Proxy, the verified
                    // fill-pairs target — takes the canonical dispatcher,
                    // which collects the argument Vec exactly as before.
                    if let Some((f, this_v)) =
                        self.try_prepare_register_call(module, f, Value::Undefined, args)?
                    {
                        let argv=self.collect_args(args)?;
                        self.exec_call(module,pc,*dst,f,this_v,argv)?;
                    }
                }
                Instr::Ret { val } => {
                    let v=self.get_reg(*val)?;
                    self.return_completion(module,v)?;
                }
                _ => self.exec_rest(&module, instr)?,
            }
            Ok(false)
        }
    }

    // ------------------------------------------------------------------
    // Predecoded dispatch epoch (VM plan P4)
    //
    // `step_instr_cached` above is the canonical single-step dispatcher and
    // stays the correctness floor: it resolves the active frame, the
    // function, the instruction and the opcode family on every step. Every
    // opcode arm lives either in its inline lane or in `exec_rest`, which is
    // the SINGLE body for every delegated opcode (it used to be split across
    // `exec_rest` -> `exec_tail` -> `exec_phase2`, each level re-matching the
    // same `Instr`). `exec_inner` additionally re-runs its job/GC/module
    // checkpoints around each of those steps.
    //
    // This epoch loop amortizes that per-step machinery across a run of
    // instructions while the world is provably unchanged:
    //
    //   * the instruction stream is read from the function's predecoded
    //     fixed-width form (`vm/bytecode.rs::DecodedFunction`), so one
    //     bounds check and one dense opcode jump table replace the block
    //     lookup + instruction lookup + enum match;
    //   * the active frame, its PC and its register file are resolved once
    //     per instruction from `self.frames`, with no intermediate
    //     `&mut self` helper call;
    //   * the `exec_inner` checkpoints (deferred-eval boundary, module
    //     boundary, GC budget, generator park, module identity) are
    //     re-evaluated at every re-resolution point instead of at every
    //     instruction.
    //
    // Re-resolution points — the only places the epoch yields back to
    // `exec_inner` — are exactly the ones the plan names: a call, a return,
    // an exception, a GC guard, `eval`/`Function`, a module change, a
    // generator park, a job boundary, or an opcode outside the inline set.
    // Everything else runs inline against the frame's own registers.
    //
    // Semantics are preserved by construction:
    //   * every inline arm is a verbatim copy of the corresponding
    //     `step_instr_cached` arm, including its error strings, its
    //     register bounds checks and its PC-advance rule;
    //   * any opcode NOT in the inline set is executed by calling
    //     `step_instr_cached` itself, so its behaviour is bit-identical;
    //   * the GC guard is checked at the top of every iteration, which is
    //     at least as often as `exec_inner` checked it, so no allocation
    //     boundary can skip a poll;
    //   * the opcode census is incremented exactly once per executed
    //     instruction, in the same place it always was.
    // ------------------------------------------------------------------

    /// Ensure the predecoded form of function `fid` is cached for `module`, and
    /// report whether `module` is still the live arena.
    ///
    /// Returns `false` when the installed arena is no longer `module` (dynamic
    /// `eval`/`Function` merging or module loading installed a new
    /// `Rc<BytecodeModule>`): the decode is then invalid and the caller must
    /// hand control back to `exec_inner`. One call covers both the arena
    /// identity check and the cache generation, so the epoch loop pays for
    /// them together.
    #[inline]
    fn decoded_sync(&mut self, module: &BytecodeModule) -> bool {
        let id = module as *const BytecodeModule as usize;
        let live = self
            .module
            .as_ref()
            .is_some_and(|m| Rc::as_ptr(m) as usize == id);
        // `decoded_key_mod` doubles as the arena generation: it holds the
        // module identity the cached block span (and therefore the whole
        // arena) was resolved for, so a mismatch means the arena is stale.
        if self.decoded_mod != id {
            self.decoded = crate::vm::bytecode::DecodedArena::default();
            self.decoded_entries.clear();
            self.decoded_span_cache = [None; 8];
            self.decoded_mod = id;
            // The cached block span belongs to the dropped arena.
            self.decoded_key_mod = 0;
            self.decoded_key_fid = u32::MAX;
        }
        live
    }

    /// The decode entry for function `fid`, building it on first use.
    fn decoded_entry(
        &mut self,
        module: &BytecodeModule,
        fid: u32,
    ) -> Option<crate::vm::bytecode::DecodedEntry> {
        // decoded_sync pins the arena identity, and installed bytecode
        // functions are immutable for its lifetime. Validate/build once.
        if self.decoded_mod == module as *const BytecodeModule as usize {
            if let Some(Some(entry)) = self.decoded_entries.get(fid as usize) {
                return Some(*entry);
            }
        }
        let func = module.functions.get(fid as usize)?;
        if self.decoded_entries.len() <= fid as usize {
            self.decoded_entries.resize_with(fid as usize + 1, || None);
        }
        let slot = self.decoded_entries.get_mut(fid as usize)?;
        let stale = slot.is_some_and(|e| {
            !crate::vm::bytecode::DecodedArena::entry_matches(&e, func)
        });
        if slot.is_none() || stale {
            *slot = self.decoded.entry_for(func, self.feedback_on);
        }
        *slot
    }

    /// The flat index of the instruction at `pc` in function `fid`, building
    /// the function's decode on first use.
    ///
    /// Returns an INDEX, not the record. That is deliberate: the epoch's hot
    /// fetch reads the record's fields straight out of the arena into
    /// registers ([`crate::vm::bytecode::DecodedHot`]), and handing it a
    /// reassembled 20-byte aggregate instead is what used to cost six stores
    /// and a second copy per dispatched instruction.
    ///
    /// The common case is ONE arena read: `entries[fid]` → the block's flat
    /// span → `instrs[start + offset]`. The miss path (first execution of a
    /// function, a new block, or an out-of-range PC) resolves the span and
    /// retries once; a second miss is the canonical error path.
    #[inline]
    fn decoded_locate(
        &mut self,
        module: &BytecodeModule,
        fid: u32,
        pc: Pc,
    ) -> Option<u32> {
        let mod_id = module as *const BytecodeModule as usize;
        if self.decoded_key_fid == fid
            && self.decoded_key_block == pc.block
            && self.decoded_key_mod == mod_id
            && pc.offset < self.decoded_block_span.1
        {
            if self.vm_decode_stats {
                self.vm_decode_cache_hits=self.vm_decode_cache_hits.saturating_add(1);
            }
            // hot_at checks the final arena index before reading it.
            return Some(self.decoded_block_span.0 + pc.offset);
        }
        // Alternating loop blocks often miss the one-entry span above.
        // The cache is invalidated together with the decoded arena.
        let cache_idx = ((fid as usize).wrapping_mul(5) ^ pc.block as usize) & 7;
        if self.decoded_mod == mod_id {
            if let Some((cached_fid, block, span)) = self.decoded_span_cache[cache_idx] {
                if cached_fid == fid && block == pc.block && pc.offset < span.1 {
                    self.decoded_key_fid = fid;
                    self.decoded_key_block = pc.block;
                    self.decoded_key_mod = mod_id;
                    self.decoded_block_span = span;
                    if self.vm_decode_stats {
                        self.vm_decode_cache_hits=self.vm_decode_cache_hits.saturating_add(1);
                    }
                    return Some(span.0 + pc.offset);
                }
            }
        }
        if self.vm_decode_stats {
            self.vm_decode_cache_misses=self.vm_decode_cache_misses.saturating_add(1);
        }
        // Resolve (or rebuild) this function's decode, then this block's span.
        let entry = self.decoded_entry(module, fid)?;
        let span = self.decoded.block_span(&entry, pc.block)?;
        self.decoded_span_cache[cache_idx] = Some((fid, pc.block, span));
        self.decoded_key_fid = fid;
        self.decoded_key_block = pc.block;
        self.decoded_key_mod = mod_id;
        self.decoded_block_span = span;
        if pc.offset >= span.1 {
            return None;
        }
        let flat = span.0 + pc.offset;
        if self.decoded.valid_flat(flat) {
            Some(flat)
        } else {
            None
        }
    }


    /// A pure branch's decoded target already contains the valid flat span.
    /// Publishing it directly skips a function-entry/block-span lookup at
    /// the next instruction.  No guest state or heap object is changed.
    /// Decoded metadata is immutable within this module arena and gets
    /// invalidated when dynamic eval installs a different module.
    #[inline(always)]
    fn decoded_prefetch_taken(
        &mut self, module: &BytecodeModule, fid: u32,
        block: u32, flat: u32, len: u32
    ) {
        static PREFETCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*PREFETCH.get_or_init(|| {
            std::env::var_os("JX_VM_PREFETCH_BRANCH").as_deref()
                != Some(std::ffi::OsStr::new("0"))
        }) || flat == u32::MAX || len == 0 {
            return;
        }
        if self.decoded_key_fid != fid
            || self.decoded_key_mod != module as *const BytecodeModule as usize
            || self.decoded_key_block == block {
            return;
        }
        self.decoded_key_block = block;
        self.decoded_block_span = (flat, len);
    }

    /// The epoch's scalar binary lane, shared by the arithmetic arm
    /// (`Add`/`Sub`/`Mul`/`Div`/`Mod`) and the bitwise/comparison arm.
    ///
    /// `Ok(Some(v))` is exactly the value the corresponding arm computes for
    /// the register pair `(a, b)`; `Ok(None)` means the operand shape is not
    /// admitted and the caller must delegate to the canonical
    /// `step_instr_cached`; `Err` is the arm's own error. The guards, their
    /// order, the `lanes2` gate and the helpers are the arms' own — the two
    /// arm bodies moved here verbatim, so a caller (and the fusion that reuses
    /// it) can never drift from the canonical answer.
    #[inline(always)]
    fn epoch_scalar_binop(
        &mut self,
        op: Opcode,
        a: Reg,
        b: Reg,
        lanes2: bool,
    ) -> Result<Option<Value>, String> {
        let f = self.frames.last_mut().ok_or("empty frame stack")?;
        match op {
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div | Opcode::Mod => {
                let nop = match op {
                    Opcode::Add => NumOp::Add,
                    Opcode::Sub => NumOp::Sub,
                    Opcode::Mul => NumOp::Mul,
                    Opcode::Div => NumOp::Div,
                    _ => NumOp::Mod,
                };
                match (f.regs.get(a as usize), f.regs.get(b as usize)) {
                    // Exact-`Int32` pair: the whole arm is a pure function of
                    // two i32s, so it runs with no `num_binop` call, no
                    // `Value` clone and no coercion probe. `int_num_binop` is
                    // the canonical helper's `(Int, Int)` answer whatever the
                    // result is, so this cannot change any value, exception or
                    // widening.
                    (Some(Value::Int(x)), Some(Value::Int(y))) if lanes2 => {
                        Ok(Some(int_num_binop(nop, *x, *y)))
                    }
                    (Some(sx), Some(sy)) => match (scalar_num(sx), scalar_num(sy)) {
                        (Some(x), Some(y)) => {
                            crate::vm::helpers::num_binop(nop, x, y).map(Some)
                        }
                        _ => Ok(None),
                    },
                    _ => Ok(None),
                }
            }
            // Exact-`Int32` lanes: no observable ToNumeric step, no BigInt and
            // no heap involvement.
            _ => match (f.regs.get(a as usize), f.regs.get(b as usize)) {
                (Some(Value::Int(x)), Some(Value::Int(y))) => {
                    Ok(Some(int_fast_binop(op, *x, *y)))
                }
                // NULLISH STRICT-EQUALITY LANE. Strict equality against `null`
                // or `undefined` is decided by the two tags alone: neither
                // literal is strictly equal to anything but itself (ES
                // §7.2.16 — `helpers::strict_eq` has no other null/undefined
                // arm), so every other operand shape (object, string, symbol,
                // BigInt box, closure, TDZ sentinel) answers `false` without
                // touching the heap. Without this lane an `?.` link's guard
                // (`x === null; Jcc; x === undefined; Jcc`, emitted by
                // `semantic_to_bytecode::lower_optional_chain`) compared a
                // non-`Int` receiver, missed the `Int` pair above, and left the
                // epoch for the canonical four-level route on EVERY link of the
                // chain. Answering here also re-enables the comparison + `Jcc`
                // pair fusion below, so a link's guard stays in the batch.
                // Gated on the `lanes2` register (`JX_VM_EPOCH_LANES2=0`
                // restores the canonical route), like every other exact lane
                // this arm adds.
                (Some(x), Some(y))
                    if lanes2
                        && matches!(op, Opcode::StrictEq | Opcode::StrictNe)
                        && (matches!(x, Value::Null | Value::Undefined)
                            || matches!(y, Value::Null | Value::Undefined)) =>
                {
                    let equal = matches!(
                        (x, y),
                        (Value::Null, Value::Null) | (Value::Undefined, Value::Undefined)
                    );
                    Ok(Some(Value::Bool(match op {
                        Opcode::StrictNe => !equal,
                        _ => equal,
                    })))
                }
                _ => Ok(None),
            },
        }
    }

    /// True for the comparison opcodes whose result is `Value::Bool` — the
    /// opcodes eligible for the comparison + `Jcc` pair fusion.
    #[inline]
    fn epoch_cmp_op(op: Opcode) -> bool {
        matches!(
            op,
            Opcode::Lt
                | Opcode::Le
                | Opcode::Gt
                | Opcode::Ge
                | Opcode::Eq
                | Opcode::Ne
                | Opcode::StrictEq
                | Opcode::StrictNe
        )
    }

    /// The `ToNumeric` + `NumericStep` (+ trailing `Mov`) adjacency the
    /// lowering emits for `x++` / `x--` / `++x` / `--x`
    /// (`semantic_to_bytecode::lower_update`).
    ///
    /// Returns `(step_dst, inc, trailing_move_dst)` when the decoded stream at
    /// `flat + 1` / `flat + 2` inside the SAME block matches that shape for a
    /// `ToNumeric` writing `dst`. This mirrors — operand for operand — the
    /// overlap check the canonical `Instr::ToNumeric` arm in `exec_rest`
    /// performs against the undecoded instruction stream: the step's source
    /// must be this `ToNumeric`'s destination, and the trailing `Mov`'s source
    /// must be the step's destination.
    #[inline]
    fn epoch_numeric_step_pair(
        &self,
        flat: u32,
        block_len: u32,
        offset: u32,
        dst: Reg,
    ) -> Option<(Reg, bool, Option<Reg>)> {
        if offset + 1 >= block_len {
            return None;
        }
        let step = self.decoded.hot_at(flat + 1)?;
        if step.op != Opcode::NumericStep || step.a != dst {
            return None;
        }
        let step_dst = step.dst;
        let inc = step.aux != 0;
        let trailing = if offset + 2 < block_len {
            self.decoded.hot_at(flat + 2).and_then(|mov| {
                if mov.op == Opcode::Mov && mov.a == step_dst {
                    Some(mov.dst)
                } else {
                    None
                }
            })
        } else {
            None
        };
        Some((step_dst, inc, trailing))
    }

    /// The `Jcc` at `flat + 1` when it branches on register `dst` and lies in
    /// the same decoded block — the comparison + branch pair fusion (the twin
    /// of the `Not` + `Jcc` fusion in the `Not` arm).
    #[inline]
    fn epoch_follower_jcc(
        &self,
        flat: u32,
        block_len: u32,
        offset: u32,
        dst: Reg,
    ) -> Option<crate::vm::bytecode::DecodedInstr> {
        if offset + 1 >= block_len {
            return None;
        }
        let next = self.decoded.instr(flat + 1)?;
        if next.op == Opcode::Jcc && next.a == dst {
            Some(next)
        } else {
            None
        }
    }

    /// The `StrictEq; Jcc; StrictEq; Jcc` quartet one `?.` link lowers to
    /// (`semantic_to_bytecode::lower_optional_chain`): both comparisons test
    /// the same register, and both branches name one target block.
    ///
    /// Returns `(second_dst, second_b, target, target_flat, target_len)` when
    /// `flat + 1 ..= flat + 3` lie in the same decoded block and match, with
    /// the second comparison writing a register different from the first.
    /// `None` leaves every instruction to its own arm.
    #[inline]
    fn epoch_nullish_guard_quartet(
        &self,
        flat: u32,
        block_len: u32,
        offset: u32,
        dst: Reg,
        a: Reg,
    ) -> Option<(Reg, Reg, u32, Reg, Reg)> {
        if offset + 3 >= block_len {
            return None;
        }
        let jcc = self.decoded.hot_at(flat + 1)?;
        if jcc.op != Opcode::Jcc || jcc.a != dst {
            return None;
        }
        let second = self.decoded.hot_at(flat + 2)?;
        if second.op != Opcode::StrictEq || second.a != a || second.dst == dst {
            return None;
        }
        let jcc2 = self.decoded.hot_at(flat + 3)?;
        if jcc2.op != Opcode::Jcc || jcc2.a != second.dst || jcc2.aux != jcc.aux {
            return None;
        }
        // No register the quartet writes may be one the second comparison
        // reads: the fused step reads both compared-against operands once,
        // BEFORE either result is stored, which is only the same program when
        // the stores cannot feed the other comparison.
        let first_b = self.decoded.b_at(flat);
        let second_b = self.decoded.b_at(flat + 2);
        let writes = [dst, second.dst];
        let reads = [a, first_b, second_b];
        if writes.iter().any(|w| reads.contains(w)) {
            return None;
        }
        Some((
            second.dst,
            second_b,
            jcc.aux,
            // A `Jcc` record carries its target block own flat start and
            // length in `dst` / `b` (the branch-prefetch hint the `Jcc` arm
            // hands to `decoded_prefetch_taken`).
            jcc2.dst,
            self.decoded.b_at(flat + 3),
        ))
    }

    /// Run one `?.` link whole nullish guard in THIS dispatch: the
    /// `StrictEq; Jcc; StrictEq; Jcc` quartet costs one decode instead of
    /// four.
    ///
    /// The compared-against operands are re-checked against the live register
    /// file: both must be `null`/`undefined`, the only shape where the
    /// substitution is exact, because strict equality against a nullish
    /// operand is decided by the two tags alone (`helpers::strict_eq` answers
    /// `true` only for `(undefined, undefined)` and `(null, null)`). Running
    /// both comparisons and taking the shared branch is then the same program
    /// the unfused quartet runs, short circuit included: the second
    /// comparison register is written only when the first one falls through,
    /// and both registers hold exactly the Booleans the separate arms would
    /// store. Both comparisons are heap-free and cannot allocate, throw or run
    /// guest code, so the epoch stays pure.
    ///
    /// Returns whether the quartet was consumed; `false` means "not this
    /// shape", and the caller keeps the unchanged single comparison route.
    /// The consumed opcodes are counted so `JX_VM_OPCOUNTS` is unchanged.
    fn epoch_nullish_guard_step(
        &mut self,
        module: &BytecodeModule,
        fid: u32,
        pc: Pc,
        flat: u32,
        dst: Reg,
        a: Reg,
        counts: bool,
    ) -> Result<bool, String> {
        let Some((second_dst, second_b, target, target_flat, target_len)) = self
            .epoch_nullish_guard_quartet(flat, self.decoded_block_span.1, pc.offset, dst, a)
        else {
            return Ok(false);
        };
        let (first_equal, second_equal) = {
            let f = self.frames.last().ok_or("empty frame stack")?;
            let value = f.regs.get(a as usize).ok_or_else(|| Self::reg_oob(a))?;
            let first_b = self.decoded.b_at(flat);
            let against_first = f
                .regs
                .get(first_b as usize)
                .ok_or_else(|| Self::reg_oob(first_b))?;
            let against_second = f
                .regs
                .get(second_b as usize)
                .ok_or_else(|| Self::reg_oob(second_b))?;
            if !matches!(against_first, Value::Null | Value::Undefined)
                || !matches!(against_second, Value::Null | Value::Undefined)
            {
                return Ok(false);
            }
            let eq = |x: &Value, y: &Value| {
                matches!(
                    (x, y),
                    (Value::Null, Value::Null) | (Value::Undefined, Value::Undefined)
                )
            };
            (eq(value, against_first), eq(value, against_second))
        };
        {
            let f = self.frames.last_mut().ok_or("empty frame stack")?;
            let slot = f
                .regs
                .get_mut(dst as usize)
                .ok_or_else(|| Self::reg_oob(dst))?;
            Self::store_value(slot, Value::Bool(first_equal));
            if !first_equal {
                let slot = f
                    .regs
                    .get_mut(second_dst as usize)
                    .ok_or_else(|| Self::reg_oob(second_dst))?;
                Self::store_value(slot, Value::Bool(second_equal));
            }
            // Both `Jcc` arms advance to the next block when the condition is
            // false; the quartet lives in one block, so that is one block on
            // from the block the last consumed `Jcc` sits in.
            f.pc = if first_equal || second_equal {
                Pc::new(target, 0)
            } else {
                Pc::new(pc.block + 1, 0)
            };
        }
        if counts {
            for op in [Opcode::Jcc, Opcode::StrictEq, Opcode::Jcc] {
                VM_OP_COUNTS[op as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if first_equal || second_equal {
            if self.feedback_on {
                self.feedback_note_backedge(module, fid, pc.block, target);
            }
            self.decoded_prefetch_taken(module, fid, target, target_flat, target_len);
        }
        Ok(true)
    }

    /// Answer a DYNAMIC-key `GetProp` from a remembered own-data slot.
    ///
    /// The optional-chain lowering and `o[k]` reach `GetProp` with the key in a
    /// register, so the emitter's constant-key site IC (`GetPropConst`) never
    /// applies and every execution re-resolves the name. A hit re-proves the
    /// same facts the constant-key IC re-proves: the live heap owner, an
    /// identical immutable shape id, no `PROXY_INSTANCE` bit, an in-range
    /// non-TDZ field, and the exact key string. Entries are written only by
    /// [`Self::epoch_prop_key_learn`] after the canonical
    /// `try_fast_ordinary_own_load_name` admitted the read, so a hit answers
    /// exactly what that lane would.
    #[inline]
    fn epoch_prop_key_load(
        &self,
        fid: u32,
        flat: u32,
        o: ObjectRef,
        key: &crate::runtime::shared_string::SharedString,
    ) -> Option<Value> {
        if !self.epoch_propkey_ic {
            return None;
        }
        let e = self.prop_key_memo[Self::prop_key_memo_slot(fid, flat)].as_ref()?;
        if e.fid != fid || e.flat != flat || e.key.as_str() != key.as_str() {
            return None;
        }
        if o.0 >= self.heap.object_count() || self.heap.owner_id() != e.owner {
            return None;
        }
        let h = self.heap.get(o);
        if h.shape_id != e.shape
            || h.flags & crate::runtime::object::PROXY_INSTANCE != 0
        {
            return None;
        }
        let v = h.fields.get(e.slot as usize)?;
        if matches!(v, Value::TdzSentinel) {
            return None;
        }
        Some(crate::vm::ops_objects::clone_value(v))
    }

    /// Remember the slot `try_fast_ordinary_own_load_name` just answered for a
    /// dynamic-key `GetProp` site. Only a plainly ordinary, flag-free shape is
    /// cached, exactly like the constant-key site IC's learn; every other
    /// receiver keeps re-resolving through the canonical lane.
    fn epoch_prop_key_learn(
        &mut self,
        fid: u32,
        flat: u32,
        o: ObjectRef,
        key: &crate::runtime::shared_string::SharedString,
    ) {
        if !self.epoch_propkey_ic || o.0 >= self.heap.object_count() {
            return;
        }
        let (owner, shape_id, slot) = {
            let h = self.heap.get(o);
            if h.flags & crate::runtime::object::PROXY_INSTANCE != 0 {
                return;
            }
            let Some(shape) = self.heap.get_shape(h.shape_id) else {
                return;
            };
            let name = shape.name.as_str();
            if shape.flags != 0 || !(name == "Object" || name.starts_with("shape+")) {
                return;
            }
            let Some(slot) =
                crate::vm::ops_objects::cached_own_field_slot(&self.heap, shape, key.as_str())
            else {
                return;
            };
            if slot >= h.fields.len() || matches!(h.fields[slot], Value::TdzSentinel) {
                return;
            }
            (self.heap.owner_id(), h.shape_id, slot as u32)
        };
        self.prop_key_memo[Self::prop_key_memo_slot(fid, flat)] = Some(PropKeyMemo {
            owner,
            fid,
            flat,
            key: key.clone(),
            shape: shape_id,
            slot,
        });
    }

    #[inline]
    fn prop_key_memo_slot(fid: u32, flat: u32) -> usize {
        ((flat as usize).wrapping_mul(0x9E37_79B1) ^ ((fid as usize) << 8))
            & (PROP_KEY_MEMO_SLOTS - 1)
    }

    /// The `ToPropKey` + `GetProp` neighbours at `flat + 1` / `flat + 2` when
    /// they form the computed element-read idiom `a[i]` for receiver `obj` —
    /// the `CheckBase; ToPropKey; GetProp` triple the lowering emits
    /// (`semantic_to_bytecode::member_key_read`). Returns
    /// `(key_reg, key_src, result_reg)`:
    ///   * `key_reg` — the `ToPropKey` destination, which must be the
    ///     `GetProp` key register (`get.b`);
    ///   * `key_src` — the `ToPropKey` source (the evaluated key expression);
    ///   * `result_reg` — the `GetProp` destination.
    ///
    /// `None` when either neighbour is a different opcode, lies outside the
    /// same block, or names different registers — the caller then keeps the
    /// plain single-step `CheckBase`. The three opcodes never branch, so
    /// `flat + 1` / `flat + 2` are exactly the next two instructions that would
    /// execute.
    #[inline]
    fn epoch_dense_read_triple(
        &self,
        flat: u32,
        block_len: u32,
        offset: u32,
        obj: Reg,
    ) -> Option<(Reg, Reg, Reg)> {
        if offset + 2 >= block_len {
            return None;
        }
        // Read the two neighbours through the hot 16-byte prefix (no aggregate
        // formed), and the `GetProp` key operand from the parallel cold array —
        // the same fetch discipline the dispatch loop itself uses.
        let tpk = self.decoded.hot_at(flat + 1)?;
        if tpk.op != Opcode::ToPropKey {
            return None;
        }
        let (key_reg, key_src) = (tpk.dst, tpk.a);
        let get = self.decoded.hot_at(flat + 2)?;
        if get.op != Opcode::GetProp || get.a != obj {
            return None;
        }
        // `b_at` is valid: `hot_at(flat + 2)` already bounds-checked the index.
        if self.decoded.b_at(flat + 2) != key_reg {
            return None;
        }
        Some((key_reg, key_src, get.dst))
    }

    /// Store `v` into `dst`, advance the PC past the instruction at `pc`, and —
    /// when `branch` is the `Jcc` fused onto this instruction — take that
    /// branch in the SAME dispatch instead of paying a second decode.
    ///
    /// The store and the PC write are exactly the arm's own. The branch half is
    /// the `Jcc` arm's body: the register now holds `v`, so the branch
    /// condition is `to_boolean_heap(v)` — and the fusion is admitted only for
    /// the comparison lane, whose result is always `Value::Bool`, where
    /// `to_boolean_heap` is the identity. Every other value shape (impossible
    /// for an admitted comparison, but fail-closed regardless) falls back to
    /// the unfused PC advance, leaving the `Jcc` to its own dispatch.
    ///
    /// Returns whether the branch was applied, so the caller can count the
    /// consumed `Jcc` in the opcode census (keeping the census identical).
    #[inline(always)]
    fn epoch_store_and_branch(
        &mut self,
        module: &BytecodeModule,
        fid: u32,
        pc: Pc,
        dst: Reg,
        v: Value,
        branch: Option<crate::vm::bytecode::DecodedInstr>,
    ) -> Result<bool, String> {
        let branch = match (branch, &v) {
            (Some(br), Value::Bool(taken)) => Some((br, *taken)),
            _ => None,
        };
        {
            let f = self.frames.last_mut().ok_or("empty frame stack")?;
            let slot = f
                .regs
                .get_mut(dst as usize)
                .ok_or_else(|| Self::reg_oob(dst))?;
            Self::store_value(slot, v);
            f.pc = match branch {
                Some((br, true)) => Pc::new(br.aux, 0),
                Some((_, false)) => Pc::new(pc.block + 1, 0),
                None => Pc::new(pc.block, pc.offset + 1),
            };
        }
        let applied = branch.is_some();
        if let Some((br, true)) = branch {
            if self.feedback_on {
                self.feedback_note_backedge(module, fid, pc.block, br.aux);
            }
            self.decoded_prefetch_taken(module, fid, br.aux, br.dst, br.b);
        }
        Ok(applied)
    }

    /// Pure global-environment own-data read for the decoded epoch.
    ///
    /// The exact fast path at the head of `env_lookup_from` /
    /// `env_global_own_data_read`: the active frame's environment head is the
    /// primary global record, no module environment is linked, and the name is
    /// an own plain data property of that record (no accessor marker, no TDZ
    /// sentinel). Only then does it answer `Some(value)`; a lexical or `with`
    /// record, a module alias, a TDZ binding, an accessor, or an unbound name
    /// returns `None` so the caller runs the unchanged resumable walk. Reading
    /// an existing global data slot allocates nothing, pushes no frame and runs
    /// no guest code, so it belongs in the pure batch.
    fn epoch_global_env_own_data_read(&self, name: &Value) -> Option<Value> {
        let n = match name {
            Value::String(s) if !s.starts_with('«') => s.as_str(),
            _ => return None,
        };
        let g = match self.global_env.as_ref() {
            Some(Value::Object(g)) => *g,
            _ => return None,
        };
        // `env_head()`: the frame's own env, else (a single realm) the global env.
        let head_is_global = match self.frames.last().and_then(|f| f.env.as_ref()) {
            Some(Value::Object(o)) => *o == g,
            Some(_) => false,
            None => self.realms.len() <= 1,
        };
        if !head_is_global || self.has_linked_module_envs() {
            return None;
        }
        let h = crate::vm::helpers::heap_get(&self.heap, g).ok()?;
        if h.flags & crate::runtime::object::PROXY_INSTANCE != 0 {
            return None;
        }
        let shape_id = h.shape_id;
        // Direct-mapped slot cache: only the slot is cached, validated against
        // the live shape id, and the value is always re-read from the field.
        // Any redefinition is a shape transition that changes the shape id, so
        // a hit answers exactly what the guarded derivation below answers. The
        // shape id fully determines the field layout, so a matching slot is the
        // binding's slot.
        let idx = global_env_slot_index(g.0, n);
        let cached = GLOBAL_ENV_SLOT.with(|c| c.borrow()[idx]);
        if cached.0 == g.0 as u64 && cached.1 == shape_id {
            if let Some(v) = h.fields.get(cached.2 as usize) {
                if !matches!(v, Value::TdzSentinel) {
                    return Some(crate::vm::ops_objects::clone_value(v));
                }
            }
        }
        let v = self.try_fast_ordinary_own_load_name(g, n)?;
        if matches!(v, Value::TdzSentinel) {
            return None;
        }
        let shape = self.heap.get_shape(shape_id)?;
        if self
            .property_attrs
            .contains_key(&crate::vm::fast_hash::attr_key(g.0, n))
            && crate::vm::ops_objects::shape_has_accessor_marker(&self.heap, shape, n)
        {
            return None;
        }
        if let Some(slot) = crate::vm::ops_objects::cached_own_field_slot(&self.heap, shape, n) {
            let idx = global_env_slot_index(g.0, n);
            GLOBAL_ENV_SLOT.with(|c| c.borrow_mut()[idx] = (g.0 as u64, shape_id, slot as u32));
        }
        Some(v)
    }

    /// One predecoded dispatch epoch. Returns to `exec_inner` at the first
    /// re-resolution point; `exec_inner` then runs its own checkpoints and
    /// re-enters.
    fn decoded_epoch(&mut self, module: &BytecodeModule) -> Result<(), String> {
        // A deferred BigInt ([`Self::pending_bigint`]) names a register whose
        // slot is stale until the box is built, so every exit must either
        // materialise it or drop it. The `Err` arm drops it: unwinding may
        // already have left the frame that owned the slot.
        let was_active = self.epoch_active;
        self.epoch_active = true;
        let r = self.decoded_epoch_inner(module);
        self.epoch_active = was_active;
        match r {
            Ok(()) => self.materialize_pending_bigint(),
            Err(e) => {
                self.pending_bigint = None;
                Err(e)
            }
        }
    }

    fn decoded_epoch_inner(&mut self, module: &BytecodeModule) -> Result<(), String> {
        'epoch: loop {
            // A deferred BigInt never crosses a re-resolution point: the checks
            // below can park a generator (capturing the register file), hand
            // control back to `exec_inner`, or run a collection.
            self.materialize_pending_bigint()?;
            // ---- re-resolution checks (mirror of `exec_inner`'s) ----
            // These are all "yield back to `exec_inner`" exits, so their
            // relative order carries no semantics — only the set does. Each
            // is a load-and-compare the branch predictor takes for free.
            //
            // A nested EvaluateSync stops exactly when the deferred module
            // returns to its caller depth, before executing any caller op.
            let frames_len = self.frames.len();
            if frames_len == 0 {
                return Ok(());
            }
            if self
                .deferred_eval_depth
                .last()
                .is_some_and(|limit| frames_len == *limit)
            {
                return Ok(());
            }
            // A callee tail-handoff sub-run is over the moment the stack is back
            // at the depth its caller asked for — a capture hook already
            // recorded the completion, and the frame now on top is the caller's
            // (a native Tier-1 frame) whose `pc` the native code does not
            // maintain. Dispatching it here would re-execute a stale caller op
            // and re-enter the callee forever, so the epoch must yield exactly
            // where `exec_inner` does. `<=` is the fail-closed form (an
            // over-popped stack stops too), and `None` — the never-armed
            // sentinel — can never take this branch.
            if self.baseline_stop_depth.is_some_and(|d| frames_len <= d) {
                return Ok(());
            }
            if self.module_boundary_reached {
                return Ok(());
            }
            // Budget-gated VM GC. Same guard, same cadence: polled at the
            // top of every iteration, so an inline run can never skip a
            // collection that a single-step run would have taken.
            if self.heap.collection_due() {
                return Ok(());
            }
            // A plain sync-generator call parks before running any body code.
            // `gen_start` is a per-frame flag only the call path sets, so the
            // common case is one load and a predicted branch instead of a
            // call into the full park machinery.
            let gen_start = self.frames.last().is_some_and(|f| f.gen_start);
            if gen_start && self.park_gen_start_if_needed()? {
                return Ok(());
            }
            // The arena was replaced (dynamic eval/Function, module load):
            // the decode is no longer valid, so hand control back. Same
            // pointer-identity test `exec_inner` uses for `dispatch_module`.
            if !self.decoded_sync(module) {
                return Ok(());
            }

            // ---- resolve the active frame's instruction ----
            // The inner loop runs straight through a run of PURE inline
            // opcodes. A pure opcode provably cannot change anything the
            // re-resolution checks test: it never pushes or pops a frame,
            // never installs a new module arena, never allocates on the VM
            // heap (so the GC budget cannot come due), never starts a
            // generator and never reaches a module or deferred-eval boundary.
            // So those checks run only where the world can actually have
            // changed: at epoch entry, and after every delegated (or
            // VM-heap-allocating) instruction. This is what makes the epoch
            // cheaper than the single-step loop rather than merely different.
            // Within this pure epoch the module and function sidecars cannot
            // change. Validate the sidecar once per active function, lazily
            // at its first decoded property site.
            let mut ic_ready_fid = None;
            // Resolved once per epoch, not per instruction: the pure scalar
            // lanes below (`CheckBase`, primitive `ToPropKey`, scalar
            // `ToNumeric`, dense element `GetProp`) are each gated on this
            // register-resident flag so one artifact can measure them on and
            // off (see [`epoch_lanes_enabled`]).
            let lanes = epoch_lanes_enabled();
            // Loop-invariant flags hoisted per epoch. The arm bodies below call
            // `&mut self` methods, so the compiler cannot prove these fields are
            // unchanged across an iteration and reloads them on the hot path —
            // the per-instruction census test (~once per instruction) and the
            // per-back-edge feedback test (`Jmp`/`LoopPoll`/`Jcc`). Reading them
            // once into locals keeps them in registers; neither field changes
            // after construction, so the behaviour is identical.
            let counts = self.vm_op_counts;
            let feedback = self.feedback_on;
            // Second-generation lane register (primitive ToBoolean, the
            // canonical `Int`/`String` property key, the exact-`Int32`
            // arithmetic leaf). Same discipline: resolved once per epoch,
            // never re-read per instruction, and `JX_VM_EPOCH_LANES2=0`
            // restores the canonical helper for every one of those shapes.
            let lanes2 = self.epoch_lanes2;
            // Pair-fusion switch (`JX_VM_PAIRS=0`), resolved once per epoch
            // exactly like the lane flags above — never read per instruction.
            let fuse = epoch_pairs_enabled();
            // Dense-read triple-fusion switch (`JX_VM_EPOCH_TRIPLE=0`),
            // resolved once per epoch exactly like the flags above.
            let triple = epoch_triple_enabled();
            'inner: loop {
                let (fid, pc) = {
                    let f = self.frames.last().ok_or("interpreter: empty frame stack")?;
                    (f.func, f.pc)
                };
                // The fetch reads the 16-byte hot prefix by REFERENCE and copies
                // its four fields into scalars: two 8-byte loads that live in
                // registers for the whole instruction, with no aggregate ever
                // formed (and so no field ever spilled to the stack). `b` — the
                // operand the inline arms read least often — is fetched from the
                // arena's cold array by the arms that name it.
                let flat: u32 = match self.decoded_locate(module, fid, pc) {
                    Some(f) => f,
                    // An out-of-range PC or function index: the canonical
                    // dispatcher produces the exact same hard `Err`, and it
                    // counts the opcode itself.
                    None => {
                        self.step_instr_cached(module, true)?;
                        break 'inner;
                    }
                };
                let (op, dst, a, aux): (Opcode, Reg, Reg, u32) =
                    match self.decoded.hot_at(flat) {
                        Some(h) => (h.op, h.dst, h.a, h.aux),
                        // Bounds check only; the canonical dispatcher answers.
                        None => {
                            self.step_instr_cached(module, true)?;
                            break 'inner;
                        }
                    };
                // Opcode-family census (diagnostic, `JX_VM_OPCOUNTS`). Exactly
                // one increment per executed instruction: the epoch counts
                // every instruction it dispatches, and every delegation passes
                // `false` so `step_instr_cached` does not count it twice.
                if counts {
                    VM_OP_COUNTS[op as usize]
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                // A deferred BigInt may only outlive the instructions
                // [`Self::epoch_pending_step`] names. One predictable branch
                // while nothing is deferred.
                if let Some((pending, _)) = self.pending_bigint {
                    if !Self::epoch_pending_step(op, pending, dst, a, self.decoded.b_at(flat)) {
                        self.materialize_pending_bigint()?;
                    }
                }
                // Set to `false` by any path that leaves the pure region.
                let mut pure = true;

                // ---- inline dispatch (pure, frame-local opcodes only) ----
                match op {
                    Opcode::Const => {
                        let c = match module
                            .functions
                            .get(fid as usize)
                            .and_then(|f| f.constants.get(aux as usize))
                        {
                            Some(c) => c,
                            None => {
                                self.step_instr_cached(module, false)?;
                                break 'inner;
                            }
                        };
                        let f = self.frames.last_mut().ok_or("empty frame stack")?;
                        let slot = f
                            .regs
                            .get_mut(dst as usize)
                            .ok_or_else(|| Self::reg_oob(dst))?;
                        // A string constant is re-materialized into its register
                        // on EVERY execution; when the register already holds an
                        // equal String, keep it (JS strings compare by value).
                        // Same recipe as `step_instr_cached`'s `Const` arm.
                        if let crate::vm::bytecode::Constant::Str(s) = c {
                            if !matches!(slot, Value::String(cur) if cur == s) {
                                Self::store_value(slot, Value::String(s.clone().into()));
                            }
                        } else {
                            Self::store_value(slot, c.to_value());
                        }
                        f.pc = Pc::new(pc.block, pc.offset + 1);
                    }
                    Opcode::Str => {
                        let c = match module
                            .functions
                            .get(fid as usize)
                            .and_then(|f| f.constants.get(aux as usize))
                        {
                            Some(c) => c,
                            None => {
                                self.step_instr_cached(module, false)?;
                                break 'inner;
                            }
                        };
                        let f = self.frames.last_mut().ok_or("empty frame stack")?;
                        let slot = f
                            .regs
                            .get_mut(dst as usize)
                            .ok_or_else(|| Self::reg_oob(dst))?;
                        match c {
                            crate::vm::bytecode::Constant::Str(s) => {
                                if !matches!(slot, Value::String(cur) if cur == s) {
                                    *slot = Value::String(s.clone().into());
                                }
                                f.pc = Pc::new(pc.block, pc.offset + 1);
                            }
                            crate::vm::bytecode::Constant::Utf16(u) => {
                                if !matches!(slot, Value::Utf16String(cur) if cur == u) {
                                    *slot = Value::from_utf16_units(u.clone());
                                }
                                f.pc = Pc::new(pc.block, pc.offset + 1);
                            }
                            _ => return Err("Str operand must be a string constant".into()),
                        }
                    }
                    Opcode::Mov => {
                        let f = self.frames.last_mut().ok_or("empty frame stack")?;
                        // Registers are read-many, so a `Mov` source is live
                        // after the copy and this read must clone; it clones
                        // inline (scalar variants are a plain bit copy) rather
                        // than through the outlined `Value::clone`.
                        let v = f
                            .regs
                            .get(a as usize)
                            .map(crate::vm::ops_objects::clone_value)
                            .ok_or_else(|| Self::reg_oob(a))?;
                        let slot = f
                            .regs
                            .get_mut(dst as usize)
                            .ok_or_else(|| Self::reg_oob(dst))?;
                        Self::store_value(slot, v);
                        f.pc = Pc::new(pc.block, pc.offset + 1);
                    }
                    // Proven ordinary own-DATA reads are pure: no getter, Proxy,
                    // prototype walk, coercion, or VM heap allocation. A hit stays
                    // in the decoded epoch; all misses use the canonical opcode.
                    // Only the current plain lexical record is admitted.
                    // Dynamic scope, module aliases, global bindings and TDZ
                    // continue through the canonical resumable resolver.
                    Opcode::GetEnvStrict => {
                        // Learned binding fact first (one shape guard and one
                        // slot load), then the plain lexical head record, then
                        // the canonical resumable resolver.
                        let env_key = Self::env_bind_key(fid, pc);
                        let value = match self.env_bind_read_reg(env_key, a) {
                            Some(v) => Some(v),
                            None => self.vm_plain_lexical_head(a),
                        };
                        if let Some(value) = value {
                            {
                                let f = self.frames.last_mut().ok_or("empty frame stack")?;
                                let slot = f.regs.get_mut(dst as usize)
                                    .ok_or_else(|| Self::reg_oob(dst))?;
                                Self::store_value(slot, value);
                                f.pc = Pc::new(pc.block, pc.offset + 1);
                            }
                            self.env_bind_learn_reg(env_key, a);
                        } else {
                            self.step_instr_cached(module, false)?;
                            break 'inner;
                        }
                    }
                    Opcode::GetProp => {
                        let key_reg = self.decoded.b_at(flat);
                        let mut prop_key_hit = false;
                        let own = self.frames.last().and_then(|frame| {
                            match (frame.regs.get(a as usize), frame.regs.get(key_reg as usize)) {
                                (Some(Value::Object(o)), Some(Value::String(n))) => {
                                    if let Some(v) = self.epoch_prop_key_load(fid, flat, *o, n) {
                                        prop_key_hit = true;
                                        Some(v)
                                    } else {
                                        self.try_fast_ordinary_own_load_name(*o, n)
                                    }
                                }
                                // Dense element read: `array[index]` lowers to
                                // `GetProp` (never `GetElem`). The canonical
                                // path reaches the identical backing-store read
                                // from `get_prop_dispatch`, but only after two
                                // more dispatch levels (this epoch's fetch, then
                                // `step_instr_cached`, then `exec_rest`).
                                // `vm_try_dense_array_read` is the SAME guard
                                // set that call site uses — ordinary `FLAG_ARRAY`
                                // shape, no `PROXY_INSTANCE`, no length override,
                                // no named-property or indexed-descriptor
                                // sidecar, in-range non-hole slot — and it is a
                                // pure heap read (no guest code, no allocation,
                                // no frame or module change), so a hit answers
                                // exactly the value the canonical path would and
                                // every other shape declines to the unchanged
                                // delegated path. The `PROXY_INSTANCE` bit that
                                // `get_prop_dispatch` tests first is one of the
                                // guards here, so skipping that test cannot
                                // change an answer: a Proxy always declines.
                                (Some(recv), Some(key)) if lanes =>
                                    self.vm_try_dense_array_read(recv, key),
                                _ => None,
                            }
                        });
                        if let Some(value) = own {
                            if !prop_key_hit {
                                let learn = {
                                    let f = self.frames.last().ok_or("empty frame stack")?;
                                    match (f.regs.get(a as usize), f.regs.get(key_reg as usize)) {
                                        (Some(Value::Object(o)), Some(Value::String(n))) =>
                                            Some((*o, n.clone())),
                                        _ => None,
                                    }
                                };
                                if let Some((o, n)) = learn {
                                    self.epoch_prop_key_learn(fid, flat, o, &n);
                                }
                            }
                            let f = self.frames.last_mut().ok_or("empty frame stack")?;
                            let slot = f.regs.get_mut(dst as usize)
                                .ok_or_else(|| Self::reg_oob(dst))?;
                            Self::store_value(slot, value);
                            f.pc = Pc::new(pc.block, pc.offset + 1);
                        } else {
                            self.step_instr_cached(module, false)?;
                            break 'inner;
                        }
                    }
                    Opcode::GetPropConst => {
                        let name = module.functions.get(fid as usize)
                            .and_then(|func| func.constants.get(aux as usize))
                            .and_then(|c| match c {
                                crate::vm::bytecode::Constant::Str(s) => Some(s.as_str()),
                                _ => None,
                            });
                        // Keep per-site hit/miss diagnostics identical when
                        // requested; production runs can fuse the positive load.
                        //
                        // TWO disjoint paths, and the disabled one is BYTE-FOR-
                        // BYTE the pre-sidecar code: with the sidecar off there
                        // is no predecoded site map, so the site is resolved by
                        // `ic_site_index` exactly as it always was. Resolving it
                        // here as well would pay the whole sidecar walk twice
                        // per property access.
                        //
                        // With the sidecar on, the site index is one bounds
                        // check and one load off the parallel map the decode
                        // already carries, so the property access no longer
                        // re-walks the function's blocks to find its own site.
                        // A builtin-namespace static member (`Math.sqrt`,
                        // `Math.floor`, …): `epoch_static_member_load` answers
                        // the read in place and keeps the pure batch, instead of
                        // leaving the epoch for a delegation chain that rebuilds
                        // a `String` and a `Box` on every execution.
                        // Diagnostics keep the canonical lane, exactly as the
                        // site-IC arms below do: a requested census must count the
                        // accesses the unchanged dispatcher would have counted.
                        let static_load = !self.ic_stats_on
                            && name.is_some_and(|n| {
                                self.epoch_static_member_load(pc, a, dst, n)
                            });
                        let own = if static_load {
                            None
                        } else if self.ic_stats_on {
                            None
                        } else if feedback {
                            // Flat index of THIS instruction. `decoded_locate`
                            // leaves `decoded_block_span` describing
                            // `pc.block`, so this is the same index the decode
                            // itself used — no second lookup, and nothing
                            // computed on the path of an instruction that is
                            // not a property site.
                            let flat: u32 = self.decoded_block_span.0 + pc.offset;
                            match (self.decoded.site_of(flat), name) {
                                (Some(site), Some(n)) => {
                                    if self.ic_site_ic_on && ic_ready_fid != Some(fid) {
                                        self.ic_ensure(module, fid);
                                        ic_ready_fid = Some(fid);
                                    }
                                    self.ic_fast_own_load_site(fid, pc, site as usize, a, n)
                                }
                                _ => None,
                            }
                        } else {
                            name.and_then(|n| self.ic_fast_own_load(module, fid, pc, a, n))
                        };
                        if static_load {
                            // The destination holds the answer and the PC has
                            // advanced, so the pure batch continues.
                            pure = true;
                        } else if let Some(value) = own {
                            let f = self.frames.last_mut().ok_or("empty frame stack")?;
                            let slot = f.regs.get_mut(dst as usize)
                                .ok_or_else(|| Self::reg_oob(dst))?;
                            Self::store_value(slot, value);
                            f.pc = Pc::new(pc.block, pc.offset + 1);
                        } else {
                            self.step_instr_cached(module, false)?;
                            break 'inner;
                        }
                    }
                    // An ordinary own-DATA SetPropConst is just a guarded
                    // field replacement. No JS callback, heap allocation,
                    // shape transition or VM safepoint is possible after the
                    // existing site guard succeeds. Keep successful writes
                    // inside this decoded epoch instead of paying the full
                    // block/enum dispatcher and the exec_inner re-entry.
                    // All exotic/missing/descriptor cases still execute the
                    // unchanged canonical SetPropConst arm.
                    Opcode::SetPropConst => {
                        static FAST_STORE: std::sync::OnceLock<bool> =
                            std::sync::OnceLock::new();
                        let enabled = *FAST_STORE.get_or_init(|| {
                            std::env::var_os("JX_VM_DECODED_STORE").as_deref()
                                != Some(std::ffi::OsStr::new("0"))
                        });
                        let name = module.functions.get(fid as usize)
                            .and_then(|func| func.constants.get(aux as usize))
                            .and_then(|c| match c {
                                crate::vm::bytecode::Constant::Str(s) => Some(s.as_str()),
                                _ => None,
                            });
                        let own = if enabled && !self.ic_stats_on {
                            let val = self.decoded.b_at(flat);
                            match name {
                                Some(key) if feedback => {
                                    let flat = self.decoded_block_span.0 + pc.offset;
                                    match self.decoded.site_of(flat) {
                                        Some(site) => {
                                            if self.ic_site_ic_on && ic_ready_fid != Some(fid) {
                                                self.ic_ensure(module, fid);
                                                ic_ready_fid = Some(fid);
                                            }
                                            self.ic_fast_own_store_site(
                                                fid, pc, site as usize, a, val, key
                                            )?
                                        },
                                        None => false,
                                    }
                                }
                                Some(key) => self.ic_fast_own_store(
                                    module, fid, pc, a, val, key
                                )?,
                                None => false,
                            }
                        } else {
                            false
                        };
                        if own {
                            let f = self.frames.last_mut()
                                .ok_or("empty frame stack")?;
                            let dst = f.regs.get_mut(dst as usize)
                                .ok_or_else(|| Self::reg_oob(dst))?;
                            *dst = Value::Bool(true);
                            f.pc = Pc::new(pc.block, pc.offset + 1);
                        } else {
                            self.step_instr_cached(module, false)?;
                            break 'inner;
                        }
                    }
                    // Literal definitions and TDZ checks: cold (0.000 % of
                    // dispatched opcodes on every VM benchmark) and outlined,
                    // so the hot arms stay adjacent. Body verbatim in
                    // `epoch_cold_def_const` / `epoch_cold_check_tdz`.
                    Opcode::Undef | Opcode::Null | Opcode::Bool | Opcode::Tdz => {
                        self.epoch_cold_def_const(op, pc, dst, aux)?;
                    }
                    Opcode::CheckTDZ => {
                        self.epoch_cold_check_tdz(pc, dst, a)?;
                    }
                    Opcode::GetThis => {
                        self.epoch_cold_get_this(pc, dst)?;
                    }
                    Opcode::GetSelfClosure => {
                        self.epoch_cold_get_self_closure(pc, dst)?;
                    }
                    Opcode::GetCurEnv => {
                        self.epoch_cold_get_cur_env(pc, dst)?;
                    }
                    Opcode::Jmp | Opcode::LoopPoll => {
                        // Saturating backedge counter (advisory). A branch to
                        // a block that is not a loop header costs one length
                        // test on an empty vector, so a loop-free function
                        // pays nothing and a straight-line jump pays one
                        // predicted branch.
                        if feedback {
                            self.feedback_note_backedge(module, fid, pc.block, aux);
                        }
                        let f = self.frames.last_mut().ok_or("empty frame stack")?;
                        f.pc = Pc::new(aux, 0);
                        self.decoded_prefetch_taken(module, fid, aux, dst, self.decoded.b_at(flat));
                    }
                    Opcode::Jcc => {
                        let b = {
                            let f = self.frames.last().ok_or("empty frame stack")?;
                            let cond = f
                                .regs
                                .get(a as usize)
                                .ok_or_else(|| Self::reg_oob(a))?;
                            // A primitive's truth is the exact identity of the
                            // canonical heap-aware ToBoolean (see
                            // [`scalar_truth`]); every other shape keeps it.
                            match if lanes2 { scalar_truth(cond) } else { None } {
                                Some(b) => b,
                                None => crate::vm::helpers::to_boolean_heap(&self.heap, cond),
                            }
                        };
                        if b && feedback {
                            self.feedback_note_backedge(module, fid, pc.block, aux);
                        }
                        let f = self.frames.last_mut().ok_or("empty frame stack")?;
                        f.pc = if b { Pc::new(aux, 0) } else { Pc::new(pc.block + 1, 0) };
                        if b {
                            self.decoded_prefetch_taken(module, fid, aux, dst, self.decoded.b_at(flat));
                        }
                    }
                    Opcode::Closure => {
                        self.epoch_cold_closure(pc, dst, aux)?;
                    }
                    Opcode::Not => {
                        let b = {
                            let f = self.frames.last().ok_or("empty frame stack")?;
                            let a = f
                                .regs
                                .get(a as usize)
                                .ok_or_else(|| Self::reg_oob(a))?;
                            // Same identity as the `Jcc` arm: a primitive's
                            // truth is exactly `to_boolean_heap`'s answer.
                            match if lanes2 { scalar_truth(a) } else { None } {
                                Some(b) => !b,
                                None => !crate::vm::helpers::to_boolean_heap(&self.heap, a),
                            }
                        };
                        // Fuse `Not dst, src; Jcc dst, target`: the branch
                        // consumes the Boolean just produced here, so perform
                        // both register and PC updates in one decoded dispatch.
                        // The exact adjacency and register guard keeps every
                        // other shape on the unchanged instruction path.
                        let branch = if pc.offset + 1 < self.decoded_block_span.1 {
                            self.decoded
                                .instr(self.decoded_block_span.0 + pc.offset + 1)
                                .filter(|next| next.op == Opcode::Jcc && next.a == dst)
                        } else {
                            None
                        };
                        if let Some(branch) = branch {
                            if counts {
                                VM_OP_COUNTS[Opcode::Jcc as usize]
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                            {
                                let f = self.frames.last_mut().ok_or("empty frame stack")?;
                                let slot = f
                                    .regs
                                    .get_mut(dst as usize)
                                    .ok_or_else(|| Self::reg_oob(dst))?;
                                Self::store_value(slot, Value::Bool(b));
                                f.pc = if b {
                                    Pc::new(branch.aux, 0)
                                } else {
                                    Pc::new(pc.block + 1, 0)
                                };
                            }
                            if b && feedback {
                                self.feedback_note_backedge(module, fid, pc.block, branch.aux);
                            }
                            if b {
                                self.decoded_prefetch_taken(
                                    module, fid, branch.aux, branch.dst, branch.b,
                                );
                            }
                        } else {
                            let f = self.frames.last_mut().ok_or("empty frame stack")?;
                            let slot = f
                                .regs
                                .get_mut(dst as usize)
                                .ok_or_else(|| Self::reg_oob(dst))?;
                            Self::store_value(slot, Value::Bool(b));
                            f.pc = Pc::new(pc.block, pc.offset + 1);
                        }
                    }
                    // Explicit `ToBoolean` and `typeof`: cold opcodes, outlined
                    // (body verbatim in `epoch_cold_to_boolean` /
                    // `epoch_cold_typeof`). `Jcc`/`Not` — the truthiness shapes
                    // that actually dominate — stay inline above/below.
                    Opcode::ToBoolean => {
                        self.epoch_cold_to_boolean(pc, dst, a, lanes2)?;
                    }
                    Opcode::TypeOf => {
                        self.epoch_cold_typeof(pc, dst, a)?;
                    }
                    // Primitive-only numeric lanes: no observable ToPrimitive,
                    // conversion callbacks, BigInt, allocation or GC checkpoint.
                    // Any other operand shape falls through to the canonical arm,
                    // which keeps the full interpreter path and its exception
                    // boundaries. Both are cold opcodes (0.000 % census) and are
                    // outlined; the helper returns the arm's own `pure` verdict.
                    Opcode::Neg => {
                        pure = self.epoch_cold_neg(module, pc, dst, a)?;
                    }
                    // `ToNumeric` itself is handled by the scalar lane below:
                    // it fuses nothing there and delegates whenever the
                    // canonical arm would (an adjacent `NumericStep`, or a
                    // source that needs coercion), so the opcode census is
                    // unchanged.
                    Opcode::ToNumber => {
                        pure = self.epoch_cold_to_number(module, pc, dst, a)?;
                    }
                    // RequireObjectCoercible on a register, before the
                    // computed key's ToPropertyKey runs (node's order). No
                    // guest code, no allocation, no frame push, no module or
                    // generator change: pure, so it runs in this single
                    // dispatch instead of `step_instr_cached` → `exec_rest`.
                    // The refusal text and the un-advanced PC on the error
                    // path are the canonical arm's exactly.
                    Opcode::CheckBase => {
                        // DENSE-READ TRIPLE FUSION. A computed element read
                        // `a[i]` lowers to exactly
                        // `CheckBase{obj:a}; ToPropKey{dst:k,src:i}; GetProp{obj:a,key:k}`
                        // (`semantic_to_bytecode::member_key_read`). Run all
                        // three in ONE dispatch — validate the receiver,
                        // canonicalize the key, then the dense backing-store
                        // read — instead of three decode/dispatch rounds. Every
                        // guard, the error text, the `tpk_stage` reset, the
                        // register writes, the PC advance and the opcode census
                        // are the three canonical arms' own. Any shape outside
                        // the idiom (a non-object key source, or a dense read
                        // the guard set declines) falls back to the unchanged
                        // single-step route. `triple` is `JX_VM_EPOCH_TRIPLE`,
                        // resolved once per epoch.
                        let mut triple_done = false;
                        if triple && lanes {
                            if let Some((key_reg, key_src, res_reg)) = self
                                .epoch_dense_read_triple(
                                    flat,
                                    self.decoded_block_span.1,
                                    pc.offset,
                                    a,
                                )
                            {
                                // The key source must be a NON-object: an
                                // Object runs the reentrant ToPrimitive chain,
                                // which the canonical `ToPropKey` delegates.
                                let object_src = self
                                    .frames
                                    .last()
                                    .and_then(|f| f.regs.get(key_src as usize))
                                    .is_some_and(|s| matches!(s, Value::Object(_)));
                                if !object_src {
                                    // (1) RequireObjectCoercible(obj) —
                                    // canonical `CheckBase`.
                                    {
                                        let f = self.frames.last().ok_or("empty frame stack")?;
                                        let o = f
                                            .regs
                                            .get(a as usize)
                                            .ok_or_else(|| Self::reg_oob(a))?;
                                        match o {
                                            Value::Null => return Err(
                                                "TypeError: Cannot read properties of null".into(),
                                            ),
                                            Value::Undefined => return Err(
                                                "TypeError: Cannot read properties of undefined"
                                                    .into(),
                                            ),
                                            _ => {}
                                        }
                                    }
                                    // (2) ToPropertyKey(src) — canonical
                                    // non-object lane. `canonical_prop_key` is
                                    // the identity for Int/String (gated on
                                    // `lanes2`, exactly like the canonical
                                    // arm); every other primitive falls back to
                                    // the pure `to_prop_key` helper.
                                    let key = {
                                        let f = self.frames.last().ok_or("empty frame stack")?;
                                        let src = f
                                            .regs
                                            .get(key_src as usize)
                                            .ok_or_else(|| Self::reg_oob(key_src))?;
                                        if lanes2 {
                                            canonical_prop_key(src)
                                        } else {
                                            None
                                        }
                                    };
                                    let key = match key {
                                        Some(v) => v,
                                        None => {
                                            let s = self.get_reg(key_src)?;
                                            crate::vm::helpers::to_prop_key(s)?
                                        }
                                    };
                                    // Commit `ToPropKey`: the canonical stage
                                    // reset, the key register write, and the
                                    // PC advance past `CheckBase` + `ToPropKey`.
                                    {
                                        let f =
                                            self.frames.last_mut().ok_or("empty frame stack")?;
                                        f.tpk_stage = Some(0);
                                        f.tpk_obj = None;
                                        let slot = f
                                            .regs
                                            .get_mut(key_reg as usize)
                                            .ok_or_else(|| Self::reg_oob(key_reg))?;
                                        Self::store_value(slot, key);
                                        f.pc = Pc::new(pc.block, pc.offset + 2);
                                    }
                                    // (3) GetProp: the EXACT `own` computation
                                    // of the canonical `GetProp` arm — an
                                    // Object+String pair answers through
                                    // `try_fast_ordinary_own_load_name`, every
                                    // other pair through the dense backing-store
                                    // read — with `key_reg` (== the `GetProp`
                                    // key register) as the key operand and the
                                    // receiver register `a` (== the `GetProp`
                                    // obj). Same guards, same order, same
                                    // fail-closed `None`.
                                    let dense = {
                                        let f = self.frames.last().ok_or("empty frame stack")?;
                                        match (
                                            f.regs.get(a as usize),
                                            f.regs.get(key_reg as usize),
                                        ) {
                                            (Some(Value::Object(o)), Some(Value::String(n))) => {
                                                self.try_fast_ordinary_own_load_name(*o, n)
                                            }
                                            (Some(recv), Some(k)) if lanes => {
                                                self.vm_try_dense_array_read(recv, k)
                                            }
                                            _ => None,
                                        }
                                    };
                                    if let Some(value) = dense {
                                        let f =
                                            self.frames.last_mut().ok_or("empty frame stack")?;
                                        let slot = f
                                            .regs
                                            .get_mut(res_reg as usize)
                                            .ok_or_else(|| Self::reg_oob(res_reg))?;
                                        Self::store_value(slot, value);
                                        f.pc = Pc::new(pc.block, pc.offset + 3);
                                        if counts {
                                            // `CheckBase` was counted at the top
                                            // of this dispatch; count the two it
                                            // consumed so `JX_VM_OPCOUNTS` is
                                            // byte-identical.
                                            VM_OP_COUNTS[Opcode::ToPropKey as usize].fetch_add(
                                                1,
                                                std::sync::atomic::Ordering::Relaxed,
                                            );
                                            VM_OP_COUNTS[Opcode::GetProp as usize].fetch_add(
                                                1,
                                                std::sync::atomic::Ordering::Relaxed,
                                            );
                                        }
                                    } else if counts {
                                        // Dense guard declined: `CheckBase` +
                                        // `ToPropKey` ran, `GetProp` dispatches
                                        // on its own next iteration.
                                        VM_OP_COUNTS[Opcode::ToPropKey as usize].fetch_add(
                                            1,
                                            std::sync::atomic::Ordering::Relaxed,
                                        );
                                    }
                                    triple_done = true;
                                }
                            }
                        }
                        if !triple_done {
                            let bad = {
                                let f = self.frames.last().ok_or("empty frame stack")?;
                                let o = f
                                    .regs
                                    .get(a as usize)
                                    .ok_or_else(|| Self::reg_oob(a))?;
                                match o {
                                    Value::Null => Some("null"),
                                    Value::Undefined => Some("undefined"),
                                    _ => None,
                                }
                            };
                            match bad {
                                Some(what) => {
                                    return Err(format!(
                                        "TypeError: Cannot read properties of {what}"
                                    ))
                                }
                                None => {
                                    let f =
                                        self.frames.last_mut().ok_or("empty frame stack")?;
                                    f.pc = Pc::new(pc.block, pc.offset + 1);
                                }
                            }
                        }
                    }
                    // ToPropertyKey on a NON-object source. `to_prop_key` is a
                    // pure helper for a primitive (no `@@toPrimitive`, no
                    // toString/valueOf, no allocation, no frame), so the whole
                    // instruction is one register write. The canonical arm's
                    // frame-chain reset runs first and identically, and an
                    // Object source — the reentrant ToPrimitive chain — still
                    // delegates. When the NEXT instruction is a `SetElem` the
                    // canonical arm may fuse the pair into one dispatch (and
                    // under-counts the `SetElem` in the opcode census), so that
                    // shape delegates too and both the fusion and the census
                    // are unchanged.
                    Opcode::ToPropKey => {
                        let next_setelem = pc.offset + 1 < self.decoded_block_span.1
                            && self
                                .decoded
                                .hot_at(flat + 1)
                                .is_some_and(|h| h.op == Opcode::SetElem);
                        // One frame resolution for the canonical stage reset
                        // and both operand reads. `canonical_key` (see
                        // [`canonical_prop_key`]) is only computed on the
                        // shape that stays in the lane, so a delegating
                        // instruction clones nothing it will not use.
                        let (object_src, canonical_key) = {
                            let f = self.frames.last_mut().ok_or("empty frame stack")?;
                            f.tpk_stage = Some(0);
                            f.tpk_obj = None;
                            let src = f.regs.get(a as usize);
                            let object_src = matches!(src, Some(Value::Object(_)));
                            let key = if lanes && lanes2 && !next_setelem && !object_src {
                                src.and_then(canonical_prop_key)
                            } else {
                                None
                            };
                            (object_src, key)
                        };
                        if object_src || !lanes || next_setelem {
                            self.step_instr_cached(module, false)?;
                            break 'inner;
                        }
                        // An already-canonical primitive key: `primitive_key`
                        // is the identity for `String` and `Int`, and
                        // `to_prop_key` only rewrites a `Symbol` (and rejects
                        // `Utf16String`) — neither is admitted here. So the
                        // canonical answer for these two shapes is exactly
                        // this value, and the pair of outlined helper calls it
                        // elides cannot allocate or throw.
                        let v = match canonical_key {
                            Some(v) => v,
                            None => {
                                let s = self.get_reg(a)?;
                                crate::vm::helpers::to_prop_key(s)?
                            }
                        };
                        let f = self.frames.last_mut().ok_or("empty frame stack")?;
                        let slot = f
                            .regs
                            .get_mut(dst as usize)
                            .ok_or_else(|| Self::reg_oob(dst))?;
                        Self::store_value(slot, v);
                        f.pc = Pc::new(pc.block, pc.offset + 1);
                    }
                    // ToNumeric on an already-numeric source: ToPrimitive is
                    // the identity, `needs_coercion` is false and no BigInt is
                    // involved, so the canonical arm ends in exactly one
                    // register copy. Pure, hence one dispatch. A source that
                    // needs coercion delegates; the `NumericStep` adjacency the
                    // canonical arm fuses into one dispatch is fused here too,
                    // and here it does not even leave the epoch (see below),
                    // while the census stays exactly the canonical one's.
                    Opcode::ToNumeric => {
                        // ToNumeric of a recognised BigInt box is that same
                        // box (spec ToNumeric step 1: a BigInt is already
                        // numeric). It needs no ToPrimitive step, runs no guest
                        // code, cannot throw and allocates nothing, so it stays
                        // in the pure batch. The canonical arm reached the same
                        // copy through the re-entrant coercion continuation.
                        if self.epoch_bigint_tonumeric_step(dst, a, pc)? {
                            continue 'inner;
                        }
                        let next_step = pc.offset + 1 < self.decoded_block_span.1
                            && self
                                .decoded
                                .hot_at(flat + 1)
                                .is_some_and(|h| h.op == Opcode::NumericStep);
                        // COUNTING-LOOP FUSION (`x++` / `x--`). The lowering
                        // emits `ToNumeric rT, rS; NumericStep rN, rT, inc;
                        // Mov rS, rN`, and the canonical arm in `exec_rest`
                        // already executes all three in one of ITS dispatches.
                        // Here the same three register writes are performed
                        // without leaving the decoded epoch at all — that is,
                        // without the epoch exit, the re-resolution round, the
                        // `step_instr_cached` inline-lane match and the
                        // `exec_rest` match that the delegation pays for a
                        // counting loop's every iteration.
                        //
                        // Admission is exactly the canonical scalar fusion's:
                        // the source must already be a numeric primitive (so
                        // ToPrimitive is the identity, `needs_coercion` is
                        // false, no BigInt and no guest callback is involved)
                        // and the adjacency must be the emitted one. The three
                        // writes, their order and the PC they leave behind are
                        // the canonical body's, so a later reader cannot tell
                        // which dispatch ran them. Three register writes with no
                        // allocation, no guest code and no safepoint provably
                        // leave the pure batch's invariants intact.
                        //
                        // Every other shape keeps the pre-existing route: the
                        // plain copy lane for a non-adjacent numeric source, and
                        // the canonical dispatcher for a source that needs
                        // coercion or a step this lowering did not emit.
                        if fuse && lanes && next_step {
                            let pair = self.epoch_numeric_step_pair(
                                flat,
                                self.decoded_block_span.1,
                                pc.offset,
                                dst,
                            );
                            let Some((step_dst, inc, move_dst)) = pair else {
                                self.step_instr_cached(module, false)?;
                                break 'inner;
                            };
                            let original = self.get_reg(a)?;
                            let stepped = match &original {
                                Value::Int(n) => {
                                    Some(int_or_float(*n as i64 + if inc { 1 } else { -1 }))
                                }
                                Value::Float(n) | Value::Number(n) => {
                                    Some(Value::Float(*n + if inc { 1.0 } else { -1.0 }))
                                }
                                _ => None,
                            };
                            let Some(stepped) = stepped else {
                                // Non-primitive source: the canonical
                                // dispatcher owns the coercion.
                                self.step_instr_cached(module, false)?;
                                break 'inner;
                            };
                            self.set_reg(dst, original)?;
                            self.set_reg(step_dst, stepped.clone())?;
                            if let Some(move_dst) = move_dst {
                                self.set_reg(move_dst, stepped)?;
                            }
                            let f = self.frames.last_mut().ok_or("empty frame stack")?;
                            f.pc = Pc::new(
                                pc.block,
                                pc.offset + 2 + u32::from(move_dst.is_some()),
                            );
                            // No census bump for the consumed
                            // `NumericStep`/`Mov`: the canonical fused path
                            // does not count them either, so `JX_VM_OPCOUNTS`
                            // is unchanged.
                        } else {
                            let v = if lanes && !next_step {
                                let f = self.frames.last().ok_or("empty frame stack")?;
                                match f.regs.get(a as usize) {
                                    Some(
                                        v @ (Value::Int(_)
                                        | Value::Float(_)
                                        | Value::Number(_)),
                                    ) => Some(crate::vm::ops_objects::clone_value(v)),
                                    _ => None,
                                }
                            } else {
                                None
                            };
                            match v {
                                Some(v) => {
                                    let f = self.frames.last_mut().ok_or("empty frame stack")?;
                                    let slot = f
                                        .regs
                                        .get_mut(dst as usize)
                                        .ok_or_else(|| Self::reg_oob(dst))?;
                                    Self::store_value(slot, v);
                                    f.pc = Pc::new(pc.block, pc.offset + 1);
                                }
                                None => {
                                    self.step_instr_cached(module, false)?;
                                    break 'inner;
                                }
                            }
                        }
                    }
                    Opcode::Add
                    | Opcode::Sub
                    | Opcode::Mul
                    | Opcode::Div
                    | Opcode::Mod => {
                        // Scalar-numeric lane (the fused fast path), then the
                        // canonical arm. Same guards, same order, same fallback
                        // as `step_instr_cached` — the lane body lives in
                        // [`Self::epoch_scalar_binop`] so the two arms that use
                        // it cannot drift from each other.
                        //
                        // A deferred `BigInt(x)` from the instruction that just
                        // ran answers this operation straight from its digits,
                        // so the operand box and its rendered string are never
                        // built. It is consulted BEFORE the scalar lane: the
                        // deferred register still holds its previous value.
                        let deferred = if self.pending_bigint.is_some() {
                            self.epoch_pending_bigint_binop(op, a, self.decoded.b_at(flat))?
                        } else {
                            None
                        };
                        let lane = match deferred {
                            Some(v) => Some(v),
                            None => self.epoch_scalar_binop(
                                op, a, self.decoded.b_at(flat), lanes2,
                            )?,
                        };
                        match lane {
                            Some(v) => {
                                let f = self.frames.last_mut().ok_or("empty frame stack")?;
                                let slot = f
                                    .regs
                                    .get_mut(dst as usize)
                                    .ok_or_else(|| Self::reg_oob(dst))?;
                                Self::store_value(slot, v);
                                f.pc = Pc::new(pc.block, pc.offset + 1);
                            }
                            None => {
                                // Two BigInt primitives: exact, cannot throw,
                                // and allocates only the result box. Staying
                                // in the pure batch is what makes a hot BigInt
                                // loop cheap — leaving it costs the whole epoch
                                // re-resolution on every iteration. The GC
                                // budget is polled here instead, so the
                                // collection cadence matches the single-step
                                // dispatcher's.
                                if self.epoch_bigint_binop_step(
                                    op, dst, a, self.decoded.b_at(flat), pc,
                                )? {
                                    if self.heap.collection_due() {
                                        break 'inner;
                                    }
                                } else {
                                    self.step_instr_cached(module, false)?;
                                    break 'inner;
                                }
                            }
                        }
                    }
                    // Exact-Int32 lanes: no observable ToNumeric step, no BigInt
                    // and no heap involvement. Anything else falls through to the
                    // canonical arm.
                    Opcode::BitAnd
                    | Opcode::BitOr
                    | Opcode::BitXor
                    | Opcode::Shl
                    | Opcode::Shr
                    | Opcode::UShr
                    | Opcode::Lt
                    | Opcode::Le
                    | Opcode::Gt
                    | Opcode::Ge
                    | Opcode::Eq
                    | Opcode::Ne
                    | Opcode::StrictEq
                    | Opcode::StrictNe => {
                        // NULLISH SHORT-CIRCUIT QUARTET FUSION. One `?.` link
                        // tests its value against `null` and then against
                        // `undefined` and branches to one target block, so the
                        // four opcodes are one decision. Running them in one
                        // decode removes three dispatches per link, and the
                        // registers and PC are written exactly as the four arms
                        // write them (see [`Self::epoch_nullish_guard_step`]).
                        if fuse
                            && op == Opcode::StrictEq
                            && self.epoch_nullish_guard_step(
                                module, fid, pc, flat, dst, a, counts,
                            )?
                        {
                            continue 'inner;
                        }
                        match self.epoch_scalar_binop(op, a, self.decoded.b_at(flat), lanes2)? {
                            Some(v) => {
                                // COMPARISON + BRANCH PAIR FUSION — the twin of
                                // the `Not` + `Jcc` fusion below. A bounded loop
                                // is `Lt rC, rI, rK; Jcc rC, exit` on every
                                // iteration, and a branch decision is
                                // `StrictEq rC, …; Jcc rC, else` in ordinary
                                // code; the compare's own lane result is what
                                // the `Jcc` reads, so both instructions are
                                // applied here, in order, in one decode.
                                // `epoch_store_and_branch` writes the register
                                // exactly as the `Lt` arm does (a later reader
                                // still sees the Boolean) and takes the `Jcc`'s
                                // edge; the consumed `Jcc` is counted in the
                                // census so `JX_VM_OPCOUNTS` is unchanged.
                                let branch = if fuse && Self::epoch_cmp_op(op) {
                                    self.epoch_follower_jcc(
                                        flat,
                                        self.decoded_block_span.1,
                                        pc.offset,
                                        dst,
                                    )
                                } else {
                                    None
                                };
                                let applied = self.epoch_store_and_branch(
                                    module, fid, pc, dst, v, branch,
                                )?;
                                if applied && counts {
                                    VM_OP_COUNTS[Opcode::Jcc as usize]
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                            None => {
                                self.step_instr_cached(module, false)?;
                                break 'inner;
                            }
                        }
                    }
                    // The generator park marker. `park_gen_start_if_needed` must run while
                    // the PC is still ON this instruction — it parks a just-called
                    // generator body exactly here (spec §25.2) — so the marker
                    // never executes inside the pure batch. Leaving the inner
                    // loop without executing it hands control to the outer loop's
                    // park check; when no park applies the marker is a no-op step
                    // and the loop simply re-enters. Cold in the census, so the
                    // body lives in `epoch_cold_gen_param_bound`.
                    Opcode::GenParamBound => {
                        self.epoch_cold_gen_param_bound(module)?;
                        pure = false;
                    }
                    // Return. Not a pure opcode — it pops the frame — so the
                    // epoch exits after running it, but the completion itself
                    // runs HERE, exactly as `step_instr_cached`'s `Ret` arm runs
                    // it. Returns are the most frequent delegated opcode, and
                    // this saves them a second fetch and a second `Instr` match.
                    Opcode::Ret => {
                        let v = self.get_reg(a)?;
                        self.return_completion(module, v)?;
                        pure = false;
                    }
                    // Everything else — calls, exceptions, property and element
                    // access, environments, allocation, suspension, classes,
                    // iteration — is executed by the canonical delegated
                    // executor. `exec_rest` is the ONE body for every opcode
                    // `step_instr_cached` does not run in its own inline lane, so
                    // an opcode outside that lane is handed to it DIRECTLY
                    // instead of bouncing through `step_instr_cached`, which
                    // would re-fetch the instruction and re-match the whole
                    // 40-byte `Instr` against its inline arms only to fall
                    // through to the same call. Same body, one enum match fewer.
                    // A global-environment own-data read is pure: it reads one
                    // existing slot, writes one register and advances the PC —
                    // no frame push, no heap allocation, no guest code, no
                    // module or generator change. Answering it here keeps the
                    // pure batch across a hot loop's global reads instead of
                    // paying an epoch exit (the re-resolution set plus the
                    // `exec_rest` re-dispatch) on every one. Every other shape —
                    // a lexical/`with` head, a module alias, a TDZ binding, an
                    // accessor, an unbound name — returns `None` from the helper
                    // and takes the unchanged canonical route below.
                    Opcode::GetEnv => {
                        static EPOCH_GETENV: std::sync::OnceLock<bool> =
                            std::sync::OnceLock::new();
                        let lane_on = *EPOCH_GETENV.get_or_init(|| {
                            std::env::var_os("JX_VM_EPOCH_GETENV").as_deref()
                                != Some(std::ffi::OsStr::new("0"))
                        });
                        let name = self
                            .frames
                            .last()
                            .and_then(|f| f.regs.get(a as usize))
                            .cloned();
                        let fast = if lane_on {
                            name.and_then(|n| self.epoch_global_env_own_data_read(&n))
                        } else {
                            None
                        };
                        match fast {
                            Some(v) => {
                                let f = self.frames.last_mut().ok_or("empty frame stack")?;
                                let slot = f
                                    .regs
                                    .get_mut(dst as usize)
                                    .ok_or_else(|| Self::reg_oob(dst))?;
                                Self::store_value(slot, v);
                                f.pc = Pc::new(pc.block, pc.offset + 1);
                            }
                            None => {
                                match module
                                    .functions
                                    .get(fid as usize)
                                    .and_then(|func| func.instr_at(pc))
                                {
                                    Some(instr) => self.exec_rest(module, instr)?,
                                    None => {
                                        self.step_instr_cached(module, false)?;
                                    }
                                }
                                pure = false;
                            }
                        }
                    }
                    // An opcode inside the lane keeps the canonical route, and a
                    // failed re-fetch falls back to it too, so the canonical
                    // error text is unchanged.
                    _ => {
                        // A static `Math` scalar call on a numeric primitive is
                        // the second lane opcode that provably leaves every
                        // re-resolution invariant untouched: it writes one
                        // register and advances the PC, and touches no frame,
                        // heap object, realm, module or generator. Fusing it
                        // here keeps the epoch's pure batch — the call opcode
                        // itself is outside `step_inline_lane`, so without this
                        // every `Math.*` call in a loop body would break the
                        // batch and re-run the re-resolution checks.
                        if op == Opcode::CallThis
                            && self.try_inline_math_scalar_step(module, pc, dst, a)
                        {
                            // pure: only `dst` and the PC changed.
                        } else if Self::step_inline_lane(op) {
                            // The lane test comes SECOND: an inline-lane opcode
                            // must not pay a fetch here only for
                            // `step_instr_cached` to repeat it.
                            // A fused numeric-leaf `Call` is one of the two
                            // lane opcodes that provably leave every
                            // re-resolution invariant untouched (one register
                            // write and a PC advance; no frame, heap, realm,
                            // module or generator change), and
                            // `step_instr_cached` says
                            // so by answering `true`. Staying in the pure batch
                            // saves the fused call a second full dispatch plus
                            // this loop's re-resolution checks. Every other lane
                            // opcode answers `false`, so behaviour is exactly
                            // what it was before the return value existed.
                            pure = self.step_instr_cached(module, false)?;
                        } else {
                            match module
                                .functions
                                .get(fid as usize)
                                .and_then(|func| func.instr_at(pc))
                            {
                                Some(instr) => self.exec_rest(module, instr)?,
                                // Unreachable in practice (`decoded_locate`
                                // already resolved this PC); the canonical
                                // dispatcher owns the error text.
                                None => {
                                    self.step_instr_cached(module, false)?;
                                }
                            }
                            pure = false;
                        }
                    }
                }
                // A pure opcode leaves the world exactly as it found it, so
                // the next instruction can be dispatched without re-running
                // the re-resolution checks. Anything else falls back to the
                // outer loop, which re-runs them.
                if !pure {
                    break 'inner;
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Outlined COLD arms of [`Self::decoded_epoch`] (code layout only)
    // ------------------------------------------------------------------
    //
    // `decoded_epoch` is the VM's hot dispatch loop: one 1 000-line function
    // that runs a whole batch of provably-pure instructions per re-resolution.
    // Its *executed* working set on the dense-array-read / call / for-of
    // benchmarks is the branch arms, the property arms and the arithmetic arms
    // (measured with `perf` + `JX_VM_OPCOUNTS`: `Lt`/`Jcc`/`LoopPoll`/
    // `ToNumeric`/`ToPropKey`/`GetProp`/`Add`/`CheckBase` account for ~99 % of
    // dispatched opcodes). Everything below is the OPPOSITE: arms whose opcode
    // census is 0.000 % on every VM benchmark — literal definitions of the
    // rarer kinds, TDZ checks, environment/`this`/self-closure reads, closure
    // creation, explicit `ToBoolean`, `typeof`, unary `-`, `ToNumber` and the
    // generator park marker.
    //
    // Each body is the arm's body VERBATIM — same guards in the same order,
    // same helpers, same error text, same `store_value`, same PC advance,
    // same delegation to `step_instr_cached` — moved behind `#[inline(never)]`
    // so it cannot be inlined back into the loop. Behaviour is identical by
    // construction; only the physical code layout changes, which keeps the
    // hot arms of `decoded_epoch` physically adjacent (I-cache density).
    //
    // Return value convention: `Ok(())` means "the arm finished and the epoch
    // may keep the pure batch" (the arm did not touch `pure`); `Ok(true)` /
    // `Ok(false)` is the arm's own `pure` verdict, exactly as the arm assigned
    // it inline. An `Err` is the arm's `return Err(...)`, propagated unchecked
    // by `?` at the call site.

    /// `register r{n} out of range` — the register bounds-check message.
    ///
    /// Outlined because it is the ONE message the dispatch loop can raise at
    /// ~40 register accesses (each `get_reg`/`set_reg`/arm slot read): inlined,
    /// every one of those sites carried its own `format!` machinery —
    /// `Arguments` setup, a heap allocation and the `fmt` call — inside the
    /// hot function, for a path that never runs. One outlined body answers all
    /// of them with the identical string.
    #[inline(never)]
    fn reg_oob(r: Reg) -> String {
        format!("register r{r} out of range")
    }

    /// Cold `Undef` / `Null` / `Bool` / `Tdz` arm: write the literal, advance.
    #[inline(never)]
    fn epoch_cold_def_const(
        &mut self,
        op: Opcode,
        pc: Pc,
        dst: Reg,
        aux: u32,
    ) -> Result<(), String> {
        let v = match op {
            Opcode::Undef => Value::Undefined,
            Opcode::Null => Value::Null,
            Opcode::Bool => Value::Bool(aux != 0),
            _ => Value::TdzSentinel,
        };
        let f = self.frames.last_mut().ok_or("empty frame stack")?;
        let slot = f
            .regs
            .get_mut(dst as usize)
            .ok_or_else(|| Self::reg_oob(dst))?;
        Self::store_value(slot, v);
        f.pc = Pc::new(pc.block, pc.offset + 1);
        Ok(())
    }

    /// Cold `CheckTDZ` arm: the sentinel test and the copy, with the exact
    /// ReferenceError text and the un-advanced PC of the canonical arm.
    #[inline(never)]
    fn epoch_cold_check_tdz(&mut self, pc: Pc, dst: Reg, src: Reg) -> Result<(), String> {
        let f = self.frames.last_mut().ok_or("empty frame stack")?;
        let tdz = matches!(
            f.regs
                .get(src as usize)
                .ok_or_else(|| Self::reg_oob(src))?,
            Value::TdzSentinel
        );
        if tdz {
            // pc_ssa.md §5.3 erratum E, exceptional continuation: a read of an
            // uninitialized let/const binding is a ReferenceError abrupt
            // completion, raised through the same handler mechanism as `Throw`
            // (never a panic). Returned as an Err string; the exec loop
            // materialises it as a real ReferenceError object and unwinds.
            return Err(
                "ReferenceError: Cannot access variable before initialization".into(),
            );
        }
        if dst != src {
            let v = f
                .regs
                .get(src as usize)
                .map(crate::vm::ops_objects::clone_value)
                .ok_or_else(|| Self::reg_oob(src))?;
            let slot = f
                .regs
                .get_mut(dst as usize)
                .ok_or_else(|| Self::reg_oob(dst))?;
            Self::store_value(slot, v);
        }
        f.pc = Pc::new(pc.block, pc.offset + 1);
        Ok(())
    }

    /// Cold `GetThis` arm.
    #[inline(never)]
    fn epoch_cold_get_this(&mut self, pc: Pc, dst: Reg) -> Result<(), String> {
        let v = self.vm_get_this()?;
        let f = self.frames.last_mut().ok_or("empty frame stack")?;
        let slot = f
            .regs
            .get_mut(dst as usize)
            .ok_or_else(|| Self::reg_oob(dst))?;
        Self::store_value(slot, v);
        f.pc = Pc::new(pc.block, pc.offset + 1);
        Ok(())
    }

    /// Cold `GetSelfClosure` arm.
    #[inline(never)]
    fn epoch_cold_get_self_closure(&mut self, pc: Pc, dst: Reg) -> Result<(), String> {
        let v = self.vm_get_self_closure()?;
        let f = self.frames.last_mut().ok_or("empty frame stack")?;
        let slot = f
            .regs
            .get_mut(dst as usize)
            .ok_or_else(|| Self::reg_oob(dst))?;
        Self::store_value(slot, v);
        f.pc = Pc::new(pc.block, pc.offset + 1);
        Ok(())
    }

    /// Cold `GetCurEnv` arm: one frame resolution for the read AND the write,
    /// with the same disjoint-field split `step_instr_cached` uses.
    #[inline(never)]
    fn epoch_cold_get_cur_env(&mut self, pc: Pc, dst: Reg) -> Result<(), String> {
        let Interpreter { frames, global_env, .. } = self;
        let f = frames.last_mut().ok_or("empty frame stack")?;
        let v = match &f.env {
            Some(v) => v.clone(),
            None => global_env
                .clone()
                .ok_or("get_cur_env: no environment installed")?,
        };
        let slot = f
            .regs
            .get_mut(dst as usize)
            .ok_or_else(|| Self::reg_oob(dst))?;
        Self::store_value(slot, v);
        f.pc = Pc::new(pc.block, pc.offset + 1);
        Ok(())
    }

    /// Cold `Closure` arm: materialise the closure record into the register.
    #[inline(never)]
    fn epoch_cold_closure(&mut self, pc: Pc, dst: Reg, aux: u32) -> Result<(), String> {
        let f = self.frames.last_mut().ok_or("empty frame stack")?;
        let slot = f
            .regs
            .get_mut(dst as usize)
            .ok_or_else(|| Self::reg_oob(dst))?;
        Self::store_value(slot, Value::Closure { func: aux as usize, env: 0 });
        f.pc = Pc::new(pc.block, pc.offset + 1);
        Ok(())
    }

    /// Cold `ToBoolean` arm: the scalar truth lane first (identical to the
    /// `Jcc`/`Not` arms), then the heap-aware canonical answer.
    #[inline(never)]
    fn epoch_cold_to_boolean(
        &mut self,
        pc: Pc,
        dst: Reg,
        src: Reg,
        lanes2: bool,
    ) -> Result<(), String> {
        let b = {
            let f = self.frames.last().ok_or("empty frame stack")?;
            let a = f
                .regs
                .get(src as usize)
                .ok_or_else(|| Self::reg_oob(src))?;
            match if lanes2 { scalar_truth(a) } else { None } {
                Some(b) => b,
                None => crate::vm::helpers::to_boolean_heap(&self.heap, a),
            }
        };
        let f = self.frames.last_mut().ok_or("empty frame stack")?;
        let slot = f
            .regs
            .get_mut(dst as usize)
            .ok_or_else(|| Self::reg_oob(dst))?;
        Self::store_value(slot, Value::Bool(b));
        f.pc = Pc::new(pc.block, pc.offset + 1);
        Ok(())
    }

    /// Cold `TypeOf` arm. `typeof` of an uninitialized let/const binding throws
    /// ReferenceError (spec), same as a read.
    #[inline(never)]
    fn epoch_cold_typeof(&mut self, pc: Pc, dst: Reg, src: Reg) -> Result<(), String> {
        let s = {
            let f = self.frames.last().ok_or("empty frame stack")?;
            let a = f
                .regs
                .get(src as usize)
                .ok_or_else(|| Self::reg_oob(src))?;
            if matches!(a, Value::TdzSentinel) {
                return Err(
                    "ReferenceError: Cannot access variable before initialization".into(),
                );
            }
            // %Function.prototype% is callable even though it has a canonical
            // heap object, not a closure fid.
            if matches!(a, Value::Object(o) if self.vm_is_function_prototype(*o)) {
                Some("function".to_owned())
            } else {
                Some(crate::vm::helpers::type_of(a, &self.heap))
            }
        };
        let f = self.frames.last_mut().ok_or("empty frame stack")?;
        let slot = f
            .regs
            .get_mut(dst as usize)
            .ok_or_else(|| Self::reg_oob(dst))?;
        *slot = Value::String(s.unwrap_or_default().into());
        f.pc = Pc::new(pc.block, pc.offset + 1);
        Ok(())
    }

    /// Cold `Neg` arm. Primitive-only numeric lane: no observable
    /// ToPrimitive, conversion callbacks, BigInt allocation... any other
    /// operand shape delegates to the canonical arm. Returns the arm's own
    /// `pure` verdict: `false` when a BigInt result was allocated on the VM
    /// heap (the GC budget can come due), `true` otherwise.
    #[inline(never)]
    fn epoch_cold_neg(
        &mut self,
        module: &BytecodeModule,
        pc: Pc,
        dst: Reg,
        src: Reg,
    ) -> Result<bool, String> {
        let (done, neg_pure) = {
            let f = self.frames.last().ok_or("empty frame stack")?;
            // The operand register stays live across `Neg`, so this read
            // copies; `clone_value` keeps the copy inline for the scalars.
            let a = crate::vm::ops_objects::clone_value(
                f.regs
                    .get(src as usize)
                    .ok_or_else(|| Self::reg_oob(src))?,
            );
            // `-x` is ToNumeric(ToPrimitive(x, number)): unwrap a primitive
            // wrapper FIRST, exactly like `epoch_cold_to_number` below and the
            // canonical `Instr::Neg` arm. This lane is the one the fast
            // dispatch actually runs for `Opcode::Neg`, so without it
            // `-Object(1n)` never reached the canonical arm: the wrapper
            // failed `needs_coercion` (a wrapper is not an ordinary object),
            // missed the BigInt arm (a wrapper is not the `«digits»` box) and
            // fell to `neg`'s heap-free `as_f64` → "Cannot convert object to
            // primitive value" where node answers the bigint `-1n`.
            let a = crate::vm::helpers::wrapper_prim(Some(&self.heap), &a).unwrap_or(a);
            if crate::vm::coerce::needs_coercion(&self.heap, &a) {
                (None, false)
            } else if let Some(n) = crate::vm::helpers::bigint_value(&self.heap, &a) {
                // A BigInt result allocates a VM-heap object, so the GC budget
                // can come due here: leave the pure region and let the outer
                // loop re-poll.
                (Some(self.vm_make_bigint((-n).to_string())), false)
            } else {
                (Some(neg(a)?), true)
            }
        };
        match done {
            Some(v) => {
                let f = self.frames.last_mut().ok_or("empty frame stack")?;
                let slot = f
                    .regs
                    .get_mut(dst as usize)
                    .ok_or_else(|| Self::reg_oob(dst))?;
                Self::store_value(slot, v);
                f.pc = Pc::new(pc.block, pc.offset + 1);
                Ok(neg_pure)
            }
            None => {
                self.step_instr_cached(module, false)?;
                Ok(false)
            }
        }
    }

    /// Cold `ToNumber` arm: wrapper unwrap, coercion test, then Int stays Int
    /// and everything else becomes Float; a coercing source delegates.
    #[inline(never)]
    fn epoch_cold_to_number(
        &mut self,
        module: &BytecodeModule,
        pc: Pc,
        dst: Reg,
        src: Reg,
    ) -> Result<bool, String> {
        let done = {
            let f = self.frames.last().ok_or("empty frame stack")?;
            let a = crate::vm::ops_objects::clone_value(
                f.regs
                    .get(src as usize)
                    .ok_or_else(|| Self::reg_oob(src))?,
            );
            // Unwrap a Number/String/Boolean wrapper object first, exactly
            // like the canonical arm's `to_prim_wrapper`.
            let v = crate::vm::helpers::wrapper_prim(Some(&self.heap), &a).unwrap_or(a);
            if crate::vm::coerce::needs_coercion(&self.heap, &v) {
                None
            } else {
                // ToNumber: Int stays Int, everything else becomes Float.
                Some(match v {
                    Value::Int(i) => Value::Int(i),
                    other => Value::Float(as_f64(&other)?),
                })
            }
        };
        match done {
            Some(v) => {
                let f = self.frames.last_mut().ok_or("empty frame stack")?;
                let slot = f
                    .regs
                    .get_mut(dst as usize)
                    .ok_or_else(|| Self::reg_oob(dst))?;
                Self::store_value(slot, v);
                f.pc = Pc::new(pc.block, pc.offset + 1);
                Ok(true)
            }
            None => {
                self.step_instr_cached(module, false)?;
                Ok(false)
            }
        }
    }

    /// Cold `GenParamBound` arm — the generator park marker.
    ///
    /// `park_gen_start_if_needed` must run while the PC is still ON this
    /// instruction — it parks a just-called generator body exactly here
    /// (spec §25.2) — so the marker never executes inside the pure batch:
    /// when the frame is a generator start the arm returns without executing
    /// it and the outer loop's park check handles it; otherwise the canonical
    /// step runs it as a no-op marker.
    #[inline(never)]
    fn epoch_cold_gen_param_bound(&mut self, module: &BytecodeModule) -> Result<(), String> {
        if self.frames.last().is_some_and(|f| f.gen_start) {
            return Ok(());
        }
        self.step_instr_cached(module, false)?;
        Ok(())
    }

    /// The static members of a builtin NAMESPACE whose read is exactly
    /// `BuiltinMethod { receiver: Null, method: "<ns>.<key>" }`.
    ///
    /// This is `ops_objects::get_prop`'s `("Math", …)` arm and nothing else: the
    /// numeric CONSTANTS (`Math.PI`) answer `Float`, and `name`/`length` are
    /// answered earlier from the virtual function metadata, so neither is a
    /// member here.
    #[inline]
    fn builtin_namespace_static(namespace: &str, key: &str) -> bool {
        namespace == "Math"
            && matches!(
                key,
                "abs" | "acos" | "acosh" | "asin" | "asinh" | "atan" | "atanh" | "atan2"
                    | "cbrt" | "ceil" | "clz32" | "cos" | "cosh" | "exp" | "expm1"
                    | "floor" | "fround" | "f16round" | "hypot" | "imul" | "log" | "log1p"
                    | "log2" | "log10" | "max" | "min" | "pow" | "random" | "round" | "sign"
                    | "sin" | "sinh" | "sqrt" | "tan" | "tanh" | "trunc" | "sumPrecise"
            )
    }

    /// The read of a builtin namespace's static member (`Math.sqrt(i)`, …),
    /// answered inside the decoded epoch.
    ///
    /// `vm_get_prop_ref` answers this pair with
    /// `BuiltinMethod { receiver: Null, method: "<ns>.<key>" }` and nothing
    /// else: the Proxy test, `builtin_static_own_data`, the dense-array and
    /// typed-array lanes, the string-key normalisation, the prototype walk and
    /// `native_static_storage` all decline a `BuiltinMethod` receiver with a
    /// static-member key, and the namespace arm that finally answers builds the
    /// value from the namespace name and the key alone. So the answer is a pure
    /// function of `(namespace, key)`, and this lane produces exactly it —
    /// skipping the whole delegation chain the miss path paid per execution
    /// (`step_instr_cached` → `exec_rest` → `get_prop_dispatch` →
    /// `vm_get_prop_ref`), which for a loop body was a re-resolution of the
    /// epoch plus a `String` and a `Box` rebuilt on every iteration.
    ///
    /// Every part of the answer is pinned: the base register must still hold
    /// that namespace's own `BuiltinMethod` with the placeholder `Null`
    /// receiver (a shadowed `Math`, a bound method and a realm-tagged namespace
    /// are different values and decline), the key must be one of the
    /// namespace's static members, and no guest may have mutated a native
    /// function value at all — an expando bag, an overridden `[[Prototype]]` or
    /// a realm sidecar lives in `native_static_objects`, which
    /// `vm_get_prop_ref` consults before the namespace arm, so the lane steps
    /// aside as soon as one exists.
    ///
    /// The destination is left untouched when it already holds the produced
    /// value (the `Const` arm's recipe for its equal-string case), so a second
    /// execution of the site writes nothing.
    ///
    /// Returns `true` when the destination holds the answer and the PC has
    /// advanced; every refusal leaves registers and PC untouched for the
    /// canonical lane.
    #[inline]
    fn epoch_static_member_load(&mut self, pc: Pc, base: Reg, dst: Reg, key: &str) -> bool {
        if base == dst {
            return false;
        }
        if !self.native_static_objects.is_empty() {
            return false;
        }
        let plan = {
            let Some(frame) = self.frames.last() else { return false };
            let namespace = match frame.regs.get(base as usize) {
                Some(Value::BuiltinMethod { receiver, method })
                    if matches!(receiver.as_ref(), Value::Null) =>
                {
                    method.as_str()
                }
                _ => return false,
            };
            if !Self::builtin_namespace_static(namespace, key) {
                return false;
            }
            let already = match frame.regs.get(dst as usize) {
                Some(Value::BuiltinMethod { receiver, method })
                    if matches!(receiver.as_ref(), Value::Null) =>
                {
                    // `== "<namespace>.<key>"` without building the string: the
                    // namespace arm inserts exactly one `.`.
                    let (ns, held) = (namespace.as_bytes(), method.as_bytes());
                    held.len() == ns.len() + 1 + key.len()
                        && held[ns.len()] == b'.'
                        && &held[..ns.len()] == ns
                        && &held[ns.len() + 1..] == key.as_bytes()
                }
                _ => false,
            };
            if already {
                None
            } else {
                Some(format!("{namespace}.{key}"))
            }
        };
        let Some(frame) = self.frames.last_mut() else { return false };
        if let Some(method) = plan {
            let Some(slot) = frame.regs.get_mut(dst as usize) else { return false };
            Self::store_value(
                slot,
                Value::BuiltinMethod { receiver: Box::new(Value::Null), method },
            );
        }
        frame.pc = Pc::new(pc.block, pc.offset + 1);
        true
    }

    /// A static `Math` scalar call — `Math.sqrt(x)`, `Math.floor(x)`, … — on
    /// an already-numeric argument is fused into its `CallThis` instruction.
    ///
    /// The lowering resolves a member call into `GetPropConst` + `CallThis`
    /// (`semantic_to_bytecode::lower_chain_call`), so by the time the call
    /// executes the callee is a register holding the namespace's own static
    /// builtin. Such a call is a pure function of two registers: the callee
    /// must be a `BuiltinMethod` with the placeholder `Null` receiver and a
    /// `Math.<scalar>` name, and the one argument must already be a numeric
    /// primitive. The answer is then EXACTLY the canonical arm's:
    /// `call_function_value` keeps the stored receiver for a non-`this`
    /// builtin ([`builtin_method_uses_this_arg`] has no `Math.` member),
    /// `call_builtin`'s `Math.` arm runs `ToNumber` — the identity on a
    /// numeric primitive — and `runtime::math::scalar`, and the result is
    /// stored with `num_value`. The fused form therefore differs from the
    /// canonical one only in what it does NOT do: no argument `Vec`, no
    /// `Value` clone (and `Drop`) of the callee, no builtin re-entry
    /// bookkeeping, no frame push, and no exit from the pure batch.
    ///
    /// Returns `true` when the call was fused — destination register written
    /// and PC advanced, nothing else touched, so the predecoded epoch may keep
    /// dispatching without re-running its re-resolution checks. Every refusal
    /// (a real receiver, a non-scalar or shadowed name, a non-numeric or
    /// coercible argument, a different argument count, an out-of-range
    /// register) leaves the registers and the PC untouched and reports
    /// `false`, so the caller runs the canonical dispatcher unchanged.
    #[inline]
    fn try_inline_math_scalar_step(
        &mut self,
        module: &BytecodeModule,
        pc: Pc,
        dst: Reg,
        callee: Reg,
    ) -> bool {
        let name = {
            let Some(frame) = self.frames.last() else { return false };
            match frame.regs.get(callee as usize) {
                Some(Value::BuiltinMethod { receiver, method })
                    if matches!(receiver.as_ref(), Value::Null) =>
                {
                    match math_scalar_name(method) {
                        Some(name) => name,
                        None => return false,
                    }
                }
                _ => return false,
            }
        };
        // The operand list lives only in the undecoded instruction; a callee
        // register that is not this instruction's callee, or a call whose
        // argument list is not the single register below, is refused.
        let x = {
            let Some(frame) = self.frames.last() else { return false };
            let Some(func) = module.functions.get(frame.func as usize) else { return false };
            let Some(Instr::CallThis { callee: operand, args, .. }) = func.instr_at(pc) else {
                return false;
            };
            if *operand != callee || args.len() != 1 {
                return false;
            }
            match frame.regs.get(args[0] as usize) {
                Some(Value::Int(i)) => *i as f64,
                Some(Value::Float(v)) | Some(Value::Number(v)) => *v,
                _ => return false,
            }
        };
        let Ok(r) = crate::runtime::math::scalar(name, x, 0.0) else { return false };
        let v = crate::vm::helpers::num_value(r);
        let Some(frame) = self.frames.last_mut() else { return false };
        let Some(slot) = frame.regs.get_mut(dst as usize) else { return false };
        Self::store_value(slot, v);
        frame.pc = Pc::new(pc.block, pc.offset + 1);
        true
    }

    /// A verified, three-op numeric leaf is fused into its Call instruction.
    /// Exactly Const(op), numeric binop, Ret: no dynamic effects, suspension,
    /// nonnumeric conversion, allocation, handler, observable callback or
    /// hidden user-code execution. A compiler-generated unreachable second
    /// block is accepted but never executed. All guards run before changes
    /// to guest registers/PC; a miss executes the canonical VM call.
    ///
    /// Returns `true` when the call was fused (the destination register holds
    /// the result and the PC has advanced by one instruction), `false` when
    /// nothing was touched and the caller must run the canonical VM call.
    ///
    /// The guards are ordered by cost, so the monomorphic fast case touches
    /// the fewest objects:
    ///
    /// 1. the argument count — two register-only loads, no memory;
    /// 2. the cached body shape — a non-leaf body bails here, before the heap
    ///    budget, the realm stack or the caller frame's four parked-continuation
    ///    slots are read at all;
    /// 3. the dynamic preconditions that only a fused call needs;
    /// 4. the operand's numeric test, which is also the register read.
    ///
    /// The result is written straight into the destination register and the
    /// PC advanced in the SAME frame resolution, so a fused call costs no
    /// `Option<Value>` round trip, no second `frames.last_mut()` and no frame
    /// push.
    #[inline]
    fn try_inline_numeric_leaf_step(
        &mut self, _module:&BytecodeModule, fid:usize, call_args:&[Reg],
        dst:Reg, pc:Pc,
    )->Result<bool,String>{
        if call_args.len()!=1 {return Ok(false);}
        // The body shape is a pure function of the (module arena, fid) pair
        // and `call_flags_for` decodes it once, so a call that is NOT a leaf
        // pays one cache read instead of re-matching the whole body — the
        // latter was the single largest outlined cost of a call-heavy run.
        // Every static guard the fused path needs (register count, parameter
        // count, handler table, block layout, marker, constant kind, operand
        // order, generator/async) is re-checked nowhere: `numeric_leaf_of`
        // applies the identical tests and `leaf` is `None` otherwise.
        let leaf = match self.leaf_of(fid) { Some(l)=>l, None=>return Ok(false) };
        // Dynamic preconditions: a collection must not be due (a fused call
        // allocates nothing, so it may not defer one), the frame stack must
        // have room for the call this replaces, and a second realm would make
        // the operand's realm observable.
        if self.heap.collection_due() || self.frames.len()>=8000
            || self.realms.len()>1 {return Ok(false);}
        // A parked continuation on the caller means the value this call
        // returns is consumed by that continuation (collection callback,
        // reflect, chained method call, iterator protocol, ShadowRealm), not
        // written to `dst` — the fused store would be unobservable garbage.
        let caller=self.frames.last().ok_or("empty frame stack")?;
        if !caller.pending_collection.is_empty() || !caller.pending_reflect.is_empty()
            || caller.pending_mcall.is_some() || caller.pending_iter_proto.is_some()
            || self.sr_has_pending(){return Ok(false);}
        // The one argument must already be a numeric primitive: a string,
        // BigInt, object, boolean, undefined, null or symbol operand keeps the
        // canonical call (which owns ToPrimitive, `Symbol.toPrimitive`,
        // BigInt mixing errors and the throwing conversions). `_` also covers
        // an out-of-range argument register, exactly as before.
        let arg = match caller.regs.get(call_args[0] as usize) {
            Some(Value::Int(x)) => Value::Int(*x),
            Some(Value::Float(x)) => Value::Float(*x),
            Some(Value::Number(x)) => Value::Number(*x),
            _ => return Ok(false),
        };
        let num = if leaf.is_float {
            Value::Float(leaf.kfloat)
        } else {
            Value::Int(leaf.kint as i32)
        };
        let (a, b) = if leaf.const_left { (&num, &arg) } else { (&arg, &num) };
        // `leaf_binop` is `num_binop` restricted to the operand set proved
        // above, and answers `None` for anything else — so a miss here falls
        // back to the canonical call rather than inventing a result.
        let v = match crate::vm::ops_calls::leaf_binop(leaf.op, a, b) {
            Some(v) => v,
            None => return Ok(false),
        };
        // One frame resolution for the register write and the PC advance.
        // Same body (and same error text) as `set_reg_step`, which would
        // re-resolve the top frame a second time.
        let f = self.frames.last_mut().ok_or("empty frame stack")?;
        let slot = f.regs.get_mut(dst as usize)
            .ok_or_else(|| Self::reg_oob(dst))?;
        Self::store_value(slot, v);
        f.pc = Pc::new(pc.block, pc.offset + 1);
        Ok(true)
    }

    /// Fused scalar-int binary op with ONE frame resolution: reads both
    /// Int32 operands, applies `op`, writes the destination register and
    /// advances the PC. Returns `Ok(false)` — with no state change — when
    /// either operand is not an exact `Value::Int` (or a register is out of
    /// range), so the caller runs the canonical generic arm, exactly like
    /// the former `scalar_int_pair` probe miss.
    #[inline(always)]
    fn fused_int_binop_step(
        &mut self,
        a: Reg,
        b: Reg,
        dst: Reg,
        pc: Pc,
        op: impl FnOnce(i32, i32) -> Value,
    ) -> Result<bool, String> {
        let f = self.frames.last_mut().ok_or("empty frame stack")?;
        let (x, y) = match (f.regs.get(a as usize), f.regs.get(b as usize)) {
            (Some(Value::Int(x)), Some(Value::Int(y))) => (*x, *y),
            _ => return Ok(false),
        };
        let v = op(x, y);
        let slot = f.regs.get_mut(dst as usize)
            .ok_or_else(|| Self::reg_oob(dst))?;
        Self::store_value(slot, v);
        f.pc = Pc::new(pc.block, pc.offset + 1);
        Ok(true)
    }

    /// Fused scalar-numeric binary op with ONE frame resolution. Same
    /// contract as [`Self::fused_int_binop_step`], for the Int/Float/Number
    /// operand set the generic arithmetic arm admits; `num_binop`'s error
    /// (if any) propagates before any register or PC change, exactly like
    /// the former `set_reg_step(dst, num_binop(..)?, pc)` order.
    #[inline(always)]
    fn fused_numeric_binop_step(
        &mut self,
        a: Reg,
        b: Reg,
        dst: Reg,
        pc: Pc,
        op: crate::vm::helpers::NumOp,
    ) -> Result<bool, String> {
        fn scalar(v: &Value) -> Option<Value> {
            match v {
                Value::Int(x) => Some(Value::Int(*x)),
                Value::Float(x) => Some(Value::Float(*x)),
                Value::Number(x) => Some(Value::Number(*x)),
                _ => None,
            }
        }
        let f = self.frames.last_mut().ok_or("empty frame stack")?;
        let (x, y) = match (f.regs.get(a as usize), f.regs.get(b as usize)) {
            (Some(sx), Some(sy)) => match (scalar(sx), scalar(sy)) {
                (Some(x), Some(y)) => (x, y),
                _ => return Ok(false),
            },
            _ => return Ok(false),
        };
        let v = crate::vm::helpers::num_binop(op, x, y)?;
        let slot = f.regs.get_mut(dst as usize)
            .ok_or_else(|| Self::reg_oob(dst))?;
        Self::store_value(slot, v);
        f.pc = Pc::new(pc.block, pc.offset + 1);
        Ok(true)
    }

    /// Both operands are the VM's BigInt primitive boxes.
    ///
    /// `coerce::needs_coercion` answers `true` for a BigInt box (it is an
    /// `Object` in this value model), so every BigInt arithmetic opcode used to
    /// enter the re-entrant coercion machinery, which then recognised the same
    /// two boxes with `is_bigint_box` and answered exactly
    /// `vm_bigint_bin(op, a, b)`. That detour costs four extra heap lookups
    /// (`to_prim_wrapper` and `needs_coercion` both call `wrapper_prim`), two
    /// `Value` clones and the whole `CoerceState` walk per operation. A pair of
    /// recognised boxes has no observable ToPrimitive step, runs no guest code
    /// and cannot throw a conversion error, so the canonical arithmetic answer
    /// is reached directly. Anything else — one BigInt operand, a wrapper, a
    /// coercible object — keeps the canonical arm and its exact error texts.
    #[inline]
    fn bigint_pair(&self, x: &Value, y: &Value) -> bool {
        crate::vm::helpers::bigint_digits(&self.heap, x).is_some()
            && crate::vm::helpers::bigint_digits(&self.heap, y).is_some()
    }

    /// `ToNumeric` of a recognised BigInt box, for the decoded epoch.
    ///
    /// A BigInt is already numeric, so the operation is the identity: it
    /// copies the same box into `dst`, exactly as the canonical arm's coercion
    /// continuation did, but without the coercion walk and without leaving the
    /// pure batch. Nothing is allocated, no guest code runs and nothing can
    /// throw, so the pure-batch invariants hold unchanged.
    ///
    /// `Ok(false)` — no state change — for every other source, including an
    /// object whose `valueOf` could still produce a numeric primitive.
    #[inline]
    fn epoch_bigint_tonumeric_step(
        &mut self,
        dst: Reg,
        src: Reg,
        pc: Pc,
    ) -> Result<bool, String> {
        let is_bigint = match self.frames.last() {
            Some(f) => match f.regs.get(src as usize) {
                Some(v) => crate::vm::helpers::bigint_digits(&self.heap, v).is_some(),
                None => false,
            },
            None => false,
        };
        if !is_bigint {
            return Ok(false);
        }
        let v = self.get_reg(src)?;
        self.set_reg_step(dst, v, pc)?;
        Ok(true)
    }

    /// The `runtime::bigint::Binary` of an arithmetic opcode.
    #[inline]
    fn bigint_binop_of(op: Opcode) -> crate::runtime::bigint::Binary {
        use crate::runtime::bigint::Binary;
        match op {
            Opcode::Add => Binary::Add,
            Opcode::Sub => Binary::Sub,
            Opcode::Mul => Binary::Mul,
            Opcode::Div => Binary::Div,
            _ => Binary::Rem,
        }
    }

    /// Exact `i64` value of a canonical decimal digit string.
    ///
    /// Exactly `ops_bigint::parse_small`'s acceptance — an optional `-`, no
    /// leading zero, at most 19 digits, `checked` accumulation — so every value
    /// this accepts is one the canonical arm would have answered from the same
    /// `i64`, and every value it declines goes to that arm unchanged.
    #[inline]
    fn parse_canonical_i64(digits: &str) -> Option<i64> {
        let (negative, body) = match digits.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, digits),
        };
        if body.is_empty() || body.len() > 19 {
            return None;
        }
        if body.len() > 1 && body.as_bytes()[0] == b'0' {
            return None;
        }
        let mut acc: i64 = 0;
        for &b in body.as_bytes() {
            if !b.is_ascii_digit() {
                return None;
            }
            let digit = (b - b'0') as i64;
            acc = if negative {
                acc.checked_mul(10)?.checked_sub(digit)?
            } else {
                acc.checked_mul(10)?.checked_add(digit)?
            };
        }
        Some(acc)
    }

    /// `Binary` on an exact `i64` pair: `ops_bigint::small_binop`'s rule for
    /// the five arithmetic opcodes (`Rem` is the fallthrough arm). `None` means
    /// the canonical arm owns the answer — an `i64` overflow, a zero divisor,
    /// or `i64::MIN / -1`.
    #[inline]
    fn i64_binop(op: Opcode, l: i64, r: i64) -> Option<i64> {
        match op {
            Opcode::Add => l.checked_add(r),
            Opcode::Sub => l.checked_sub(r),
            Opcode::Mul => l.checked_mul(r),
            Opcode::Div => l.checked_div(r),
            _ => {
                if r == -1 {
                    Some(0)
                } else {
                    l.checked_rem(r)
                }
            }
        }
    }

    /// May a deferred BigInt outlive `op`?
    ///
    /// Two ways, and no others. An arithmetic opcode that names the deferred
    /// register as an operand consumes it (the arm below answers from the
    /// digits). Any other opcode may run past it only when every register it
    /// touches — the read operands `a`/`b` and the written `dst` — is some
    /// other register, so it provably neither loads the stale slot nor gets
    /// clobbered by the later materialisation. `Jmp`/`LoopPoll` touch no
    /// register at all. Everything else — a call (its arguments are not in
    /// `a`/`b`), a property access, a comparison fusion (whose follower writes
    /// its own registers), a return, a delegated arm — materialises first.
    #[inline]
    fn epoch_pending_step(op: Opcode, pending: Reg, dst: Reg, a: Reg, b: Reg) -> bool {
        match op {
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div | Opcode::Mod
                if pending == a || pending == b =>
            {
                true
            }
            Opcode::Jmp | Opcode::LoopPoll => true,
            Opcode::Const
            | Opcode::Str
            | Opcode::Undef
            | Opcode::Null
            | Opcode::Bool
            | Opcode::Tdz
            | Opcode::Mov => pending != a && pending != b && pending != dst,
            _ => false,
        }
    }

    /// Build the deferred BigInt into its register, if one is pending.
    ///
    /// The PC was already advanced when the value was deferred, so this only
    /// writes the slot — with exactly the box `make_bigint` would have built
    /// there in the first place.
    fn materialize_pending_bigint(&mut self) -> Result<(), String> {
        let Some((r, v)) = self.pending_bigint.take() else {
            return Ok(());
        };
        let boxed = self.vm_make_bigint(v.to_string());
        let f = self.frames.last_mut().ok_or("empty frame stack")?;
        let slot = f.regs.get_mut(r as usize).ok_or_else(|| Self::reg_oob(r))?;
        Self::store_value(slot, boxed);
        Ok(())
    }

    /// Answer one arithmetic opcode whose operand is the deferred BigInt.
    ///
    /// `Ok(Some(v))` is exactly the box the canonical BigInt arm would have
    /// produced for this pair. `Ok(None)` means the deferred value cannot
    /// answer this operation — a partner that is not an `i64`-range BigInt, an
    /// `i64` overflow, a zero divisor — and it has been boxed, so the caller
    /// must take the unchanged canonical path with two real boxes in place.
    fn epoch_pending_bigint_binop(
        &mut self,
        op: Opcode,
        a: Reg,
        b: Reg,
    ) -> Result<Option<Value>, String> {
        let Some((pending, left)) = self.pending_bigint else {
            return Ok(None);
        };
        if pending != a && pending != b {
            // Unreachable through the epoch guard; fail closed rather than let
            // the scalar lane read the stale slot.
            self.materialize_pending_bigint()?;
            return Ok(None);
        }
        let (l, r) = if pending == a && pending == b {
            (left, left)
        } else {
            let other = if pending == a { b } else { a };
            let partner = match self.frames.last().and_then(|f| f.regs.get(other as usize)) {
                Some(v) => {
                    crate::vm::helpers::bigint_digits(&self.heap, v)
                        .and_then(Self::parse_canonical_i64)
                }
                None => None,
            };
            let Some(other_value) = partner else {
                self.materialize_pending_bigint()?;
                return Ok(None);
            };
            if pending == a {
                (left, other_value)
            } else {
                (other_value, left)
            }
        };
        let Some(v) = Self::i64_binop(op, l, r) else {
            self.materialize_pending_bigint()?;
            return Ok(None);
        };
        self.pending_bigint = None;
        Ok(Some(self.vm_make_bigint(v.to_string())))
    }

    /// Fused `BigInt <op> BigInt` for the decoded epoch's arithmetic arm.
    ///
    /// Answers the same value as the canonical arm and writes it with the same
    /// single register store, so the only difference is what it does NOT do:
    /// leave the pure batch. A hot BigInt loop pays the epoch's re-resolution
    /// checks on every iteration otherwise, which costs several times the
    /// operation itself.
    ///
    /// `Ok(false)` — no state change — unless BOTH operands are recognised
    /// BigInt boxes; every mixed or exotic pair keeps the canonical arm.
    #[inline]
    fn epoch_bigint_binop_step(
        &mut self,
        op: Opcode,
        dst: Reg,
        a: Reg,
        b: Reg,
        pc: Pc,
    ) -> Result<bool, String> {
        // One digits lookup per operand. Two `i64`-range boxes answer here
        // directly; the canonical route below would look each operand up twice
        // more (`bigint_pair`, then `ops_bigint::binary`) and clone both
        // `Value`s to hand them over.
        let pair = {
            let f = match self.frames.last() {
                Some(f) => f,
                None => return Ok(false),
            };
            match (f.regs.get(a as usize), f.regs.get(b as usize)) {
                (Some(x), Some(y)) => match (
                    crate::vm::helpers::bigint_digits(&self.heap, x),
                    crate::vm::helpers::bigint_digits(&self.heap, y),
                ) {
                    (Some(dx), Some(dy)) => {
                        (Self::parse_canonical_i64(dx), Self::parse_canonical_i64(dy))
                    }
                    _ => return Ok(false),
                },
                _ => return Ok(false),
            }
        };
        if let (Some(x), Some(y)) = pair {
            if let Some(v) = Self::i64_binop(op, x, y) {
                let boxed = self.vm_make_bigint(v.to_string());
                self.set_reg_step(dst, boxed, pc)?;
                return Ok(true);
            }
        }
        let (x, y) = {
            let f = self.frames.last().ok_or("empty frame stack")?;
            (
                f.regs.get(a as usize).cloned().ok_or_else(|| Self::reg_oob(a))?,
                f.regs.get(b as usize).cloned().ok_or_else(|| Self::reg_oob(b))?,
            )
        };
        let v = match self.vm_bigint_bin(Self::bigint_binop_of(op), &x, &y)? {
            Some(v) => v,
            None => return Ok(false),
        };
        self.set_reg_step(dst, v, pc)?;
        Ok(true)
    }

    /// Canonical `num_bigint` decimal rendering (`-?` then digits, no leading
    /// zero, never `-0`). `None` for every other spelling — a hex/octal/binary
    /// literal, surrounding whitespace, a `+` sign, `-0` — so `BigInt(x)` keeps
    /// `runtime::bigint::string_to_bigint`'s parse and its exact SyntaxError.
    #[inline]
    fn canonical_bigint_digits(s: &str) -> Option<&str> {
        let (negative, body) = match s.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, s),
        };
        if body.is_empty() || (body.len() > 1 && body.as_bytes()[0] == b'0') {
            return None;
        }
        if negative && body == "0" {
            return None;
        }
        if !body.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        Some(s)
    }

    /// Fused `BigInt(x)` on the global builtin with ONE primitive argument.
    ///
    /// The `"BigInt"` arm of the builtin dispatcher answers
    /// `vm_make_bigint(<digits of x>)` for an `Int` (its own `to_string`), a
    /// `Boolean`, a BigInt box, and a String that is already the canonical
    /// decimal rendering — after the argument `Vec`, the frame push and the
    /// method-name dispatch. Those digits are a pure function of the argument,
    /// so the box can be built here instead. Every argument the canonical arm
    /// answers with an error or through `num_bigint` (a non-integral Number,
    /// `undefined`/`null`/Symbol, an exotic or non-decimal string, a Proxy or
    /// any other object) is refused with no state change, so the exact texts
    /// and the Syntax/Range/TypeError kinds stay where they are.
    ///
    /// Returns `Ok(true)` when the box was stored in `dst` and the PC advanced.
    /// The caller may stay in its pure batch only while the GC budget is not
    /// due — the fused form allocates the result box, so it polls that budget
    /// itself rather than deferring a collection the single-step dispatcher
    /// would have taken.
    #[inline]
    fn try_fused_bigint_call(
        &mut self,
        callee: Reg,
        args: &[Reg],
        dst: Reg,
        pc: Pc,
    ) -> Result<bool, String> {
        if args.len() != 1 {
            return Ok(false);
        }
        // Read the callee and the argument straight out of the frame: cloning
        // the callee `Value` (`BuiltinMethod { method: String, receiver:
        // Box<Value> }`) is two heap allocations plus two frees, and a hot
        // `BigInt(i)` loop paid them on every iteration.
        let digits = {
            let f = match self.frames.last() {
                Some(f) => f,
                None => return Ok(false),
            };
            match f.regs.get(callee as usize) {
                Some(Value::BuiltinMethod { method, receiver })
                    if method == "BigInt" && matches!(**receiver, Value::Null) => {}
                _ => return Ok(false),
            }
            match f.regs.get(args[0] as usize) {
                Some(Value::Int(n)) => n.to_string(),
                Some(Value::Bool(b)) => {
                    if *b {
                        "1".to_string()
                    } else {
                        "0".to_string()
                    }
                }
                Some(Value::String(s)) => match Self::canonical_bigint_digits(s.as_str()) {
                    Some(d) => d.to_owned(),
                    None => return Ok(false),
                },
                // `BigInt(1n)` is the same BigInt: the box is a primitive, not
                // an object to convert, and its digits are already canonical.
                Some(v @ Value::Object(_)) => {
                    match crate::vm::helpers::bigint_digits(&self.heap, v) {
                        Some(d) => d.to_owned(),
                        None => return Ok(false),
                    }
                }
                _ => return Ok(false),
            }
        };
        // The consumer of this box is almost always the arithmetic opcode that
        // immediately follows, and it needs only the digits: leave them
        // deferred ([`Self::pending_bigint`]) so neither the box nor its
        // rendered string is built. Any other next instruction materialises
        // the box first, so the register is never read stale. Only the decoded
        // epoch guarantees that; the single-step dispatcher boxes here.
        if self.epoch_active {
            if let Some(v) = Self::parse_canonical_i64(&digits) {
                self.materialize_pending_bigint()?;
                self.pending_bigint = Some((dst, v));
                let f = self.frames.last_mut().ok_or("empty frame stack")?;
                f.pc = Pc::new(pc.block, pc.offset + 1);
                return Ok(true);
            }
        }
        let v = self.vm_make_bigint(digits);
        self.set_reg_step(dst, v, pc)?;
        Ok(true)
    }

    fn exec_rest(&mut self, module: &BytecodeModule, instr: &Instr) -> Result<(), String> {
        let (fid, pc) = {
            let f = self.frames.last().ok_or("empty frame stack")?;
            (f.func, f.pc)
        };
        match instr {
            Instr::Add { dst, a, b } => {
                let (dst, a, b) = (*dst, *a, *b);
                let (x, y) = (self.get_reg(a)?, self.get_reg(b)?);
                // Two BigInt primitives: `+` is exactly
                // `vm_bigint_bin(Add, x, y)` — no ToPrimitive step, no guest
                // code, no throwing conversion — so answer it here instead of
                // walking the coercion machinery to the same call.
                if self.bigint_pair(&x, &y) {
                    if let Some(v) =
                        self.vm_bigint_bin(crate::runtime::bigint::Binary::Add, &x, &y)?
                    {
                        self.set_reg_step(dst, v, pc)?;
                        return Ok(());
                    }
                }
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
                if crate::vm::coerce::needs_coercion(&self.heap,&x)
                    || crate::vm::coerce::needs_coercion(&self.heap,&y)
                {
                    // An ordinary object operand needs a re-entrant
                    // ToPrimitive (`@@toPrimitive`/`valueOf`/`toString`).
                    // Park here; `finish_call`'s arithmetic arm resumes.
                    match crate::vm::coerce::coerce_start(self,&module,
                        crate::vm::coerce::CoerceKind::Add,dst,x,y)?
                    {
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg_step(dst,v, pc)?;}
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{}
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(&module,v)?,
                    }
                    return Ok(());
                }
                let v = if matches!(x, Value::Utf16String(_)) || matches!(y, Value::Utf16String(_)) {
                    // ECMAScript strings are UTF-16 code-unit sequences, and
                    // lone surrogates are legal code units. Rendering a
                    // Utf16String through Rust's lossy UTF-8 conversion
                    // replaces every lone surrogate with U+FFFD, silently
                    // corrupting the string (test262's regExpUtils.js
                    // `buildString` concatenates ranges that contain
                    // U+DC00..U+DFFF). Concatenate the raw code units
                    // instead; only a non-string operand falls back to
                    // ToString, and that still renders an error object as
                    // "Name: message" through `render_val`. ONE code-unit
                    // vector for both operands (no per-operand vectors).
                    crate::vm::helpers::concat_units(&x, &y, |v| self.render_val(v))
                } else if matches!(x, Value::String(_)) || matches!(y, Value::String(_)) {
                    // When BOTH operands are well-formed strings, build a lazy
                    // rope (O(1), flatten-on-read) so a chained `s = s + a + b`
                    // never re-copies the running prefix. Content is identical
                    // to the eager copy. Any non-string operand (Int/Bool/
                    // BigInt/error object) falls back to the one-allocation
                    // eager render below.
                    crate::vm::ops_strings::concat_string_values(&x, &y).unwrap_or_else(|| {
                        Value::String(
                            crate::vm::helpers::concat_text(&x, &y, |v| self.render_val(v)).into(),
                        )
                    })
                } else if let Some(v)=self.vm_bigint_bin(crate::runtime::bigint::Binary::Add,&x,&y)?{
                    v
                } else {
                    add(x, y)?
                };
                self.set_reg_step(dst, v, pc)?;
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
                // Two BigInt primitives (see the `Add` arm above).
                if self.bigint_pair(&x, &y) {
                    if let Some(v) = self.vm_bigint_bin(exact, &x, &y)? {
                        self.set_reg_step(dst, v, pc)?;
                        return Ok(());
                    }
                }
                if crate::vm::coerce::needs_coercion(&self.heap,&x)
                    || crate::vm::coerce::needs_coercion(&self.heap,&y)
                {
                    match crate::vm::coerce::coerce_start(self,&module,
                        crate::vm::coerce::CoerceKind::Num(op),dst,x,y)?
                    {
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg_step(dst,v, pc)?;}
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{}
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(&module,v)?,
                    }
                    return Ok(());
                }
                let v=if let Some(v)=self.vm_bigint_bin(exact,&x,&y)?{v}else{num_binop(op,x,y)?};
                self.set_reg_step(dst, v, pc)?;
            }
            Instr::Neg { dst, a } => {
                let (dst, a) = (*dst, *a);
                // `-x` is ToNumeric(ToPrimitive(x, number)). Unwrap a
                // primitive wrapper FIRST, exactly like `ToNumber`,
                // `ToNumeric` and `Add` above: without this, `-Object(1n)`
                // saw the BigInt *wrapper* (not the BigInt it wraps), missed
                // the BigInt arm below and fell through to `neg`'s heap-free
                // `as_f64`, which answers "Cannot convert object to primitive
                // value". node answers the bigint `-1n` (typeof "bigint").
                let x = self.to_prim_wrapper(self.get_reg(a)?);
                // Exact BigInt negation, before the re-entrant coercion
                // machinery: a BigInt box is a primitive (§6.1.6.2), so its
                // negation is another bigint and never a Number (a Float here
                // would print `-1` with typeof "number").
                if let Some(n) = crate::vm::helpers::bigint_value(&self.heap, &x) {
                    let v = self.vm_make_bigint((-n).to_string());
                    self.set_reg_step(dst, v, pc)?;
                    return Ok(());
                }
                if crate::vm::coerce::needs_coercion(&self.heap,&x){
                    match crate::vm::coerce::coerce_start(self,&module,
                        crate::vm::coerce::CoerceKind::Neg,dst,x,Value::Undefined)?
                    {
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg_step(dst,v, pc)?;}
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{}
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(&module,v)?,
                    }
                    return Ok(());
                }
                let v=neg(x)?;
                self.set_reg_step(dst, v, pc)?;
            }
            Instr::Not { dst, a } => {
                let (dst, a) = (*dst, *a);
                let b = !crate::vm::helpers::to_boolean_heap(&self.heap, self.get_reg_ref(a)?);
                self.set_reg_step(dst, Value::Bool(b), pc)?;
            }
            Instr::BitNot { dst, a } => {
                let (dst, a) = (*dst, *a);
                // `~x` is ToNumeric(ToPrimitive(x, number)) complemented.
                // Unwrap a primitive wrapper first, exactly as in `Neg`
                // above: `~Object(1n)` must complement the wrapped BigInt
                // (`-2n`), not refuse the wrapper object.
                let v = self.to_prim_wrapper(self.get_reg(a)?);
                // Exact BigInt complement: `~1n` is the bigint `-2n`.
                if let Some(n) = crate::vm::helpers::bigint_value(&self.heap, &v) {
                    let r = self.vm_make_bigint((!n).to_string());
                    self.set_reg_step(dst,r, pc)?;
                    return Ok(());
                }
                if crate::vm::coerce::needs_coercion(&self.heap,&v){
                    // `~x` needs ToInt32(ToNumber(ToPrimitive(x, number)));
                    // the parked kind applies the complement itself.
                    match crate::vm::coerce::coerce_start(self,&module,
                        crate::vm::coerce::CoerceKind::BitNot,dst,v,Value::Undefined)?
                    {
                        crate::vm::ops_async::BuiltinOutcome::Direct(r)=>{
                            self.set_reg_step(dst,r, pc)?;
                        }
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>return Ok(()),
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(&module,v)?,
                    }
                    return Ok(());
                }
                let r=Value::Int(!crate::vm::helpers::to_int32(&v)?);
                self.set_reg_step(dst,r, pc)?;
            }
            Instr::ToNumeric { dst, src } => {
                let (dst,src)=(*dst,*src);
                let original=self.get_reg(src)?;
                // Numeric primitives need no wrapper coercion. For an
                // immediately adjacent NumericStep in the SAME verified
                // block we can execute both pure operations in one dispatch.
                // No user callbacks, exceptional edges, GC safepoints, or
                // observable state exist between the two numeric primitives.
                let primitive_step=match &original {
                    Value::Int(n)=>Some(*n as f64),
                    Value::Float(n)|Value::Number(n)=>Some(*n),
                    _=>None,
                };
                if primitive_step.is_some(){
                    let next=module.functions.get(self.frames.last().unwrap().func as usize)
                        .and_then(|f|f.instr_at(Pc::new(pc.block,pc.offset+1)))
                        .and_then(|i|match i{
                            Instr::NumericStep{dst:next_dst,src:next_src,inc}
                                if *next_src==dst=>Some((*next_dst,*inc)),
                            _=>None,
                        });
                    if let Some((next_dst,inc))=next{
                        let stepped=match &original {
                            Value::Int(n)=>int_or_float(*n as i64+if inc{1}else{-1}),
                            Value::Float(n)|Value::Number(n)=>Value::Float(*n+if inc{1.0}else{-1.0}),
                            _=>unreachable!(),
                        };
                        // The lowering of local ++/-- immediately follows
                        // this numeric step with Mov(local,new). It is another
                        // pure register operation: execute it in the same VM
                        // dispatch when it is adjacent in the SAME block.
                        // No guest calls, allocation, exceptional edge, or
                        // GC trace obligation lies between these operations.
                        let trailing_move=module.functions.get(self.frames.last().unwrap().func as usize)
                            .and_then(|f|f.instr_at(Pc::new(pc.block,pc.offset+2)))
                            .and_then(|i|match i {
                                Instr::Mov{dst:move_dst,src:move_src}
                                    if *move_src==next_dst=>Some(*move_dst),
                                _=>None,
                            });
                        self.set_reg(dst,original)?;
                        self.set_reg(next_dst,stepped.clone())?;
                        if let Some(move_dst)=trailing_move{
                            self.set_reg(move_dst,stepped)?;
                        }
                        self.frames.last_mut().unwrap().pc=Pc::new(pc.block,pc.offset+2+u32::from(trailing_move.is_some()));
                        return Ok(());
                    }
                }
                let v=self.to_prim_wrapper(original);
                // A recognised BigInt box is already numeric: ToNumeric
                // answers the same box, with no ToPrimitive step and no guest
                // code (see [`Self::epoch_bigint_tonumeric_step`]).
                if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){
                    self.set_reg_step(dst,v, pc)?;
                    return Ok(());
                }
                // Every object-valued ToNumeric must use the reentrant VM
                // ToPrimitive continuation, even when it is followed by a
                // NumericStep. The scalar-only fusion above stays unchanged.
                // Previously this first ToNumeric arm called primitive-only
                // as_f64(Object), rejecting observable valueOf/toString and
                // shadowing the lower (unreachable) correct ToNumeric arm.
                if crate::vm::coerce::needs_coercion(&self.heap,&v){
                    match crate::vm::coerce::coerce_start(self,&module,
                        crate::vm::coerce::CoerceKind::ToNumeric,dst,v,Value::Undefined)?
                    {
                        crate::vm::ops_async::BuiltinOutcome::Direct(r)=>{
                            self.set_reg_step(dst,r, pc)?;
                        }
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>return Ok(()),
                        crate::vm::ops_async::BuiltinOutcome::Raise(x)=>self.unwind(&module,x)?,
                    }
                    return Ok(());
                }
                let v=if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){
                    v
                }else{match v{
                    Value::Int(_)|Value::Float(_)|Value::Number(_)=>v,
                    _=>Value::Float(as_f64(&v)?),
                }};
                self.set_reg_step(dst,v, pc)?;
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
                self.set_reg_step(dst,r, pc)?;
            }
            Instr::ToNumeric { dst, src } => {
                let (dst,src)=(*dst,*src);
                let v=self.to_prim_wrapper(self.get_reg(src)?);
                if crate::vm::coerce::needs_coercion(&self.heap,&v){
                    match crate::vm::coerce::coerce_start(self,&module,
                        crate::vm::coerce::CoerceKind::ToNumeric,dst,v,Value::Undefined)?
                    {
                        crate::vm::ops_async::BuiltinOutcome::Direct(r)=>{
                            self.set_reg_step(dst,r, pc)?;
                        }
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>return Ok(()),
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(&module,v)?,
                    }
                    return Ok(());
                }
                let v=if crate::vm::helpers::bigint_digits(&self.heap,&v).is_some(){
                    v
                }else{match v{
                    Value::Int(_)|Value::Float(_)|Value::Number(_)=>v,
                    _=>Value::Float(as_f64(&v)?),
                }};
                self.set_reg_step(dst,v, pc)?;
            }
            Instr::ToNumber { dst, src } => {
                let (dst, src) = (*dst, *src);
                let v = self.to_prim_wrapper(self.get_reg(src)?);
                if crate::vm::coerce::needs_coercion(&self.heap,&v){
                    match crate::vm::coerce::coerce_start(self,&module,
                        crate::vm::coerce::CoerceKind::ToNumber,dst,v,Value::Undefined)?
                    {
                        crate::vm::ops_async::BuiltinOutcome::Direct(r)=>{
                            self.set_reg_step(dst,r, pc)?;
                        }
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>return Ok(()),
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(&module,v)?,
                    }
                    return Ok(());
                }
                let n = match v {
                    Value::Int(i) => Value::Int(i),
                    other => Value::Float(as_f64(&other)?),
                };
                self.set_reg_step(dst, n, pc)?;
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
                // Two BigInt primitives (see the `Add` arm above).
                if self.bigint_pair(&x, &y) {
                    if let Some(v) = self.vm_bigint_bin(exact, &x, &y)? {
                        self.set_reg_step(dst, v, pc)?;
                        return Ok(());
                    }
                }
                if crate::vm::coerce::needs_coercion(&self.heap,&x)
                    || crate::vm::coerce::needs_coercion(&self.heap,&y)
                {
                    match crate::vm::coerce::coerce_start(self,&module,
                        crate::vm::coerce::CoerceKind::Bit(op),dst,x,y)?
                    {
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg_step(dst,v, pc)?;}
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{}
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(&module,v)?,
                    }
                    return Ok(());
                }
                let v=if let Some(v)=self.vm_bigint_bin(exact,&x,&y)?{v}else{bit_binop(op,x,y)?};
                self.set_reg_step(dst, v, pc)?;
            }
            Instr::Pow { dst, a, b } => {
                let (dst, a, b) = (*dst, *a, *b);
                let (x, y) = (self.get_reg(a)?, self.get_reg(b)?);
                // Two BigInt primitives (see the `Add` arm above).
                if self.bigint_pair(&x, &y) {
                    if let Some(v) =
                        self.vm_bigint_bin(crate::runtime::bigint::Binary::Pow, &x, &y)?
                    {
                        self.set_reg_step(dst, v, pc)?;
                        return Ok(());
                    }
                }
                if crate::vm::coerce::needs_coercion(&self.heap,&x)
                    || crate::vm::coerce::needs_coercion(&self.heap,&y)
                {
                    match crate::vm::coerce::coerce_start(self,&module,
                        crate::vm::coerce::CoerceKind::Pow,dst,x,y)?
                    {
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg_step(dst,v, pc)?;}
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{}
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(&module,v)?,
                    }
                    return Ok(());
                }
                let v=if let Some(v)=self.vm_bigint_bin(crate::runtime::bigint::Binary::Pow,&x,&y)?{v}else{pow(x,y)?};
                self.set_reg_step(dst, v, pc)?;
            }
            Instr::Eq { dst, a, b } => {
                let (dst, a, b) = (*dst, *a, *b);
                let (x,y)=(self.get_reg(a)?,self.get_reg(b)?);
                if crate::vm::coerce::needs_coercion(&self.heap,&x)
                    || crate::vm::coerce::needs_coercion(&self.heap,&y)
                {
                    match crate::vm::coerce::coerce_start(self,&module,
                        crate::vm::coerce::CoerceKind::LooseEq(false),dst,x,y)?
                    {
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg_step(dst,v, pc)?;}
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>return Ok(()),
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(&module,v)?,
                    }
                    return Ok(());
                }
                self.cmp(instr_op(&instr), dst, a, b)?;
            }
            Instr::Ne { dst, a, b } => {
                let (dst, a, b) = (*dst, *a, *b);
                let (x,y)=(self.get_reg(a)?,self.get_reg(b)?);
                if crate::vm::coerce::needs_coercion(&self.heap,&x)
                    || crate::vm::coerce::needs_coercion(&self.heap,&y)
                {
                    match crate::vm::coerce::coerce_start(self,&module,
                        crate::vm::coerce::CoerceKind::LooseEq(true),dst,x,y)?
                    {
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg_step(dst,v, pc)?;}
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>return Ok(()),
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(&module,v)?,
                    }
                    return Ok(());
                }
                self.cmp(instr_op(&instr), dst, a, b)?;
            }
            Instr::StrictEq { dst, a, b } => {
                let (dst, a, b) = (*dst, *a, *b);
                { self.cmp(instr_op(&instr), dst, a, b)?; }
            }
            Instr::StrictNe { dst, a, b } => {
                let (dst, a, b) = (*dst, *a, *b);
                { self.cmp(instr_op(&instr), dst, a, b)?; }
            }
            Instr::Lt { dst, a, b } | Instr::Le { dst, a, b }
            | Instr::Gt { dst, a, b } | Instr::Ge { dst, a, b } => {
                let (dst,a,b)=(*dst,*a,*b);
                // Borrow both operands for the observable-callback gate: the
                // gate and the canonical primitive comparison only read them,
                // so no `Value` clone (nor its `Drop`) is needed on the common
                // primitive path. The re-entrant relational path still takes
                // owned copies, exactly as before.
                let needs_object = {
                    let x = self.get_reg_ref(a)?;
                    let y = self.get_reg_ref(b)?;
                    self.reflect_object(x) || self.reflect_object(y)
                };
                if needs_object {
                    let (x, y) = (self.get_reg(a)?, self.get_reg(b)?);
                    match self.vm_relational_start(module,instr_op(&instr),x,y)?{
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{
                            self.set_reg_step(dst,v, pc)?;
                        }
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                    }
                }else{
                    // This opcode already fetched the two primitive operands
                    // for its observable-callback gate. Do not read the
                    // register file a second time via cmp(): keep the
                    // identical canonical primitive comparison algorithm.
                    let x = self.get_reg_ref(a)?;
                    let y = self.get_reg_ref(b)?;
                    let result=self.vm_compare_primitive_values(instr_op(&instr),x,y)?;
                    self.set_reg_step(dst,Value::Bool(result), pc)?;
                }
            }
            Instr::Jmp { target } => {
                let target = *target;
                if self.feedback_on {
                    let fid = self.frames.last().map(|f| f.func).unwrap_or(u32::MAX);
                    self.feedback_note_backedge(module, fid, pc.block, target);
                }
                self.jump(target)
            }
            Instr::LoopPoll { target } => {
                let target = *target;
                if self.feedback_on {
                    let fid = self.frames.last().map(|f| f.func).unwrap_or(u32::MAX);
                    self.feedback_note_backedge(module, fid, pc.block, target);
                }
                self.jump(target)
            }
            Instr::Jcc { cond, target } => {
                let (cond, target) = (*cond, *target);
                if crate::vm::helpers::to_boolean_heap(&self.heap, self.get_reg_ref(cond)?) {
                    if self.feedback_on {
                        let fid = self.frames.last().map(|f| f.func).unwrap_or(u32::MAX);
                        self.feedback_note_backedge(module, fid, pc.block, target);
                    }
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
            Instr::Closure { dst, fid } => {
                let (dst, fid) = (*dst, *fid);
                self.set_reg_step(dst, Value::Closure { func: fid as usize, env: 0 }, pc)?;
            }
            Instr::Call { dst, callee, args } => {
                let (dst, callee) = (*dst, *callee);
                // `BigInt(<primitive>)` on the global builtin, before the
                // callee clone (see [`Self::try_fused_bigint_call`]).
                if self.try_fused_bigint_call(callee, &args, dst, pc)? {
                    return Ok(());
                }
                let f = self.get_reg(callee)?;
                if let Some((f, this_v)) =
                    self.try_prepare_register_call(module, f, Value::Undefined, &args)?
                {
                    let argv = self.collect_args(&args)?;
                    self.exec_call(module, pc, dst, f, this_v, argv)?;
                }
            }
            // `call_this` — the callee was already fetched (the for-of head
            // fetches `next` once at GetIterator time, per spec
            // IteratorRecord), so no [[Get]] happens here.
            Instr::CallThis { dst, callee, this, args } => {
                let (dst, callee, this) = (*dst, *callee, *this);
                let f = self.get_reg(callee)?;
                let t = self.get_reg(this)?;
                // `t` is handed to the register-call lane BY VALUE; the lane
                // gives it straight back when it cannot take the call, so the
                // former `t.clone()` is gone (one clone + drop per call).
                if let Some((f, t)) = self.try_prepare_register_call(module, f, t, &args)? {
                    let argv = self.collect_args(&args)?;
                    self.exec_call(module, pc, dst, f, t, argv)?;
                }
            }
            Instr::CallMethod { dst, obj, key, args } => {
                let (dst, obj, key) = (*dst, *obj, *key);
                let o = self.get_reg(obj)?;
                let k = self.get_reg(key)?;
                self.exec_call_method(module, pc, dst, o, &k, &args)?;
            }
            // `call_method_const rd, ro, K, args[]` — the `CallMethod` twin of
            // `GetPropConst`: the method key is the constant-pool string at
            // index K, resolved ONCE per site instead of through a
            // per-execution `Str` register. Everything after the key is
            // resolved runs the SAME `exec_call_method` path as `CallMethod`
            // (receiver semantics, [[Get]]/getter chaining, Proxy traps,
            // builtin receiver substitution, exceptions, suspension), so the
            // two opcodes cannot drift apart.
            Instr::CallMethodConst { dst, obj, method, args } => {
                let (dst, obj, method) = (*dst, *obj, *method);
                let o = self.get_reg(obj)?;
                let func_idx = self.frames.last().ok_or("empty frame stack")?.func;
                // Memoized per (function, constant): a hit is one refcount
                // bump, so the key costs no allocation on a hot path.
                let k = self.const_method_key(module, func_idx, method)?;
                self.exec_call_method(module, pc, dst, o, &k, &args)?;
            }
            Instr::New { dst, ctor, args } => {
                let (dst, ctor) = (*dst, *ctor);
                let c = self.get_reg(ctor)?;
                let argv = self.collect_args(&args)?;

                if self.vm_is_proxy(&c){
                    match self.vm_construct_value(module,c.clone(),c,argv)?{
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg_step(dst,v, pc)?;},
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                    }
                    return Ok(());
                }
                if matches!(&c,Value::Object(o) if crate::vm::helpers::is_proxy_revoker(&self.heap,*o)){
                    return Err("TypeError: proxy revoker is not a constructor".into());
                }
                if let Value::BuiltinMethod{method,..}=&c{
                    if let Some((home,base))=crate::vm::realms::split_realm_builtin(method){
                        let v=self.vm_construct_foreign_builtin(home,base,&argv)?;
                        self.set_reg_step(dst,v, pc)?;
                        return Ok(());
                    }
                }
                if let Value::BuiltinMethod { method, .. } = &c {
                    if let Some(name) = method.strip_prefix("Temporal.") {
                        // Preserve the frozen all-primitive fast path (and
                        // heap-backed BigInt primitives). Only guest-object
                        // arguments enter the resumable numeric conversion.
                        if !argv.iter().any(|v|self.reflect_object(v) &&
                            crate::vm::helpers::bigint_digits(&self.heap,v).is_none()){
                            let result=self.temporal_construct(name,&argv)?;
                            self.set_reg_step(dst,result, pc)?;
                            return Ok(());
                        }
                        return self.exec_call(module,pc,dst,
                            Value::BuiltinMethod{receiver:Box::new(Value::Null),
                                method:format!("new:Temporal.{name}")},
                            Value::Undefined,argv);
                    }
                }
                // Unwrap bound functions: for `new`, the bound this is ignored
                // and the fresh object is used as `this`.
                let argv_clone = argv.clone();
                let (c, _bound_this, argv) = self.unwrap_bound(c, Value::Undefined, argv_clone)?;
                // An ordinary bound function may wrap a *constructible*
                // Proxy. Once bound arguments are unwrapped, invoke its
                // [[Construct]] path rather than incorrectly falling into
                // the ordinary call dispatcher (which uses [[Call]]).
                if self.vm_is_proxy(&c){
                    match self.vm_construct_value(module,c.clone(),c,argv)?{
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg_step(dst,v,pc)?;},
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                    }
                    return Ok(());
                }
                if let Value::BuiltinMethod { method, .. } = &c {
                    // `new Object()` builds a fresh ordinary object.
                    if method == "Promise" {
                        return self.exec_call(module, pc, dst,
                            Value::BuiltinMethod { receiver: Box::new(Value::Null), method: "new:Promise".into() },
                            Value::Undefined, argv);
                    }
                    if method == "Object" {
                        let e = self.vm_new_object()?;
                        self.set_reg_step(dst, e, pc)?;
                        return Ok(());
                    }
                    // Error constructors are constructible builtins: `new
                    // Error(m)` builds an error object directly.
                    if crate::vm::helpers::is_error_ctor(method) {
                        return self.exec_call(module,pc,dst,
                            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("new:{method}")},
                            Value::Undefined,argv);
                    }
                    // TypedArray constructors: `new Uint8Array(n)` etc.
                    if crate::vm::helpers::is_typed_array_name(method) {
                        match self.start_typed_array_ctor(module,method,argv)?{
                            crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg_step(dst,v, pc)?;},
                            crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                            crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                        }
                        return Ok(());
                    }
                    if matches!(method.as_str(),"ArrayBuffer"|"SharedArrayBuffer"){
                        match self.start_buffer_ctor(module,method,argv)?{
                            crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg_step(dst,v, pc)?;},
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
                // IsConstructor is checked after argument evaluation but
                // BEFORE allocating an instance or running the function.
                // Async, generator, async-generator and arrow functions have
                // [[Call]] but not [[Construct]], even if they have an own
                // `.prototype` field (generators do).
                if !self.vm_is_constructor_exact(&c){
                    return Err("TypeError: value is not a constructor".into());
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
                // BoundFunction [[Construct]] ignores bound this and
                // prepends bound arguments. Ordinary New already unwraps
                // this wrapper; NewSpread must do the same BEFORE proxy
                // and builtin constructor dispatch.
                let (c, _bound_this, argv) = self.unwrap_bound(c,Value::Undefined,argv)?;

                if self.vm_is_proxy(&c){
                    match self.vm_construct_value(module,c.clone(),c,argv)?{
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg_step(dst,v, pc)?;},
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                    }
                    return Ok(());
                }
                if matches!(&c,Value::Object(o) if crate::vm::helpers::is_proxy_revoker(&self.heap,*o)){
                    return Err("TypeError: proxy revoker is not a constructor".into());
                }
                // `new ShadowRealm()` where the callee resolved to a realm's
                // own constructor OBJECT (a foreign realm's global, or a value
                // detached from it): construct through the ShadowRealm path, not
                // the class/closure paths below.
                if let Value::Object(co) = &c {
                    if crate::vm::helpers::shape_name_ref(&self.heap, *co)
                        == Some(crate::vm::ops_shadowrealm::CTOR_SHAPE)
                    {
                        let home = self.sr_ctor_realm(*co);
                        let v = self.sr_construct(home)?;
                        self.set_reg_step(dst, v, pc)?;
                        return Ok(());
                    }
                }
                if let Value::BuiltinMethod{method,..}=&c{
                    if let Some((home,base))=crate::vm::realms::split_realm_builtin(method){
                        let v=self.vm_construct_foreign_builtin(home,base,&argv)?;
                        self.set_reg_step(dst,v, pc)?;
                        return Ok(());
                    }
                }
                if let Value::BuiltinMethod { method, .. } = &c {
                    if let Some(name) = method.strip_prefix("Temporal.") {
                        // Preserve the frozen all-primitive fast path (and
                        // heap-backed BigInt primitives). Only guest-object
                        // arguments enter the resumable numeric conversion.
                        if !argv.iter().any(|v|self.reflect_object(v) &&
                            crate::vm::helpers::bigint_digits(&self.heap,v).is_none()){
                            let result=self.temporal_construct(name,&argv)?;
                            self.set_reg_step(dst,result, pc)?;
                            return Ok(());
                        }
                        return self.exec_call(module,pc,dst,
                            Value::BuiltinMethod{receiver:Box::new(Value::Null),
                                method:format!("new:Temporal.{name}")},
                            Value::Undefined,argv);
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
                        self.set_reg_step(dst, e, pc)?;
                        return Ok(());
                    }
                    if crate::vm::helpers::is_error_ctor(method) {
                        return self.exec_call(module,pc,dst,
                            Value::BuiltinMethod{receiver:Box::new(Value::Null),method:format!("new:{method}")},
                            Value::Undefined,argv);
                    }
                    if crate::vm::helpers::is_typed_array_name(method) {
                        match self.start_typed_array_ctor(module,method,argv)?{
                            crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg_step(dst,v, pc)?;},
                            crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                            crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                        }
                        return Ok(());
                    }
                    if matches!(method.as_str(),"ArrayBuffer"|"SharedArrayBuffer"){
                        match self.start_buffer_ctor(module,method,argv)?{
                            crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg_step(dst,v, pc)?;},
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
                if !self.vm_is_constructor_exact(&c){
                    return Err("TypeError: value is not a constructor".into());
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
                                self.set_reg_step(dst, r, pc)?;
                            }
                            crate::vm::ops_async::BuiltinOutcome::Pushed => {}
                            crate::vm::ops_async::BuiltinOutcome::Raise(v) => {
                                self.unwind(module, v)?;
                            }
                        }
                    }
                    // BoundFunction is an ordinary callable Object, not a
                    // raw Closure. The CallSpread fast path must go through
                    // the same verified callable dispatcher as Call/CallThis,
                    // which unwraps bound targets and prepends bound args.
                    // Calling prepare_call directly treated valid bound
                    // functions as non-callable objects.
                    _ => self.exec_call(module,pc,dst,f,Value::Undefined,argv)?,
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
                                let recv=if self.builtin_method_uses_this_arg_cached(&method){o.clone()}else{*receiver};
                                match self.call_builtin(module, &method, recv, argv)? {
                                    crate::vm::ops_async::BuiltinOutcome::Direct(r) => {
                                        self.set_reg_step(dst, r, pc)?;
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
                self.set_reg_step(dst, Value::Undefined, pc)?;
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
                        self.set_reg_step(dst, out, pc)?;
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
            Instr::UsingBind { recv, method, src } => {
                let (recv, method, src) = (*recv, *method, *src);
                let v = self.get_reg(src)?;
                self.vm_using_bind(module, recv, method, v)?;
                // Step forward only if this frame is still current at the same
                // PC (the bind did not push a callee, suspend, or pop the frame
                // via an escaping disposal error). An empty frame stack means
                // the operation completed the frame — there is nothing to
                // advance, and stepping would panic on the empty stack.
                if self.frames.last().map_or(false, |f| f.pc == pc) {
                    self.step(pc);
                }
            }
            Instr::Dispose { recv, method, err } => {
                let (recv, method, err) = (*recv, *method, *err);
                self.vm_dispose_one(module, recv, method, err)?;
                // See `UsingBind`: never step when the frame stack is empty
                // (a disposal error may have popped this frame via `unwind`).
                if self.frames.last().map_or(false, |f| f.pc == pc) {
                    self.step(pc);
                }
            }
            Instr::DisposeSeed { err, src } => {
                let (err, src) = (*err, *src);
                // The completion this handler block is running is still the
                // frame's suspended one (nothing has run since the entry
                // `Catch`), so the kind read here is the scope's own.
                self.sync_pending();
                let is_throw = matches!(
                    self.pending_stack.last(),
                    Some(Some(p)) if p.completion == Completion::Throw
                );
                if is_throw {
                    let v = self.get_reg(src)?;
                    self.set_reg(err, v)?;
                }
                // Guard like the other disposal ops: never step on an empty
                // frame stack (defensive — the seed runs at handler entry with
                // the frame present, but keeps the family panic-free).
                if self.frames.last().map_or(false, |f| f.pc == pc) {
                    self.step(pc);
                }
            }
            Instr::DisposeEnd { err } => {
                let err = *err;
                self.vm_dispose_end(module, err)?;
                // See `UsingBind`: `vm_dispose_end` raises the accumulated
                // disposal error via `unwind`, which can pop this frame (the
                // error becomes the entry/async frame's rejection). Never step
                // on an empty frame stack.
                if self.frames.last().map_or(false, |f| f.pc == pc) {
                    self.step(pc);
                }
            }
            Instr::NewObject { dst } => {
                let dst = *dst;
                let v = self.vm_new_object()?;
                self.set_reg_step(dst, v, pc)?;
            }
            Instr::GetProp { dst, obj, key } => {
                let (dst, obj, key) = (*dst, *obj, *key);
                // Interpreter-register own-data fast lane. For a proven
                // primitive String key on a live ordinary object, we can
                // inspect the CURRENT register values by borrow. The generic
                // path would clone both registers, check for Proxy, then
                // repeat the very same guarded own-slot test. No key coercion,
                // getter, prototype access, Proxy trap or GC effect is skipped:
                // the helper admits only an existing ordinary own DATA field.
                // All other cases, including missing/out-of-range registers,
                // keep the original generic and error paths unchanged.
                let direct_own = self.frames.last().and_then(|frame| {
                    match (frame.regs.get(obj as usize), frame.regs.get(key as usize)) {
                        (Some(Value::Object(o)), Some(Value::String(n))) =>
                            self.try_fast_ordinary_own_load_name(*o, n),
                        _ => None,
                    }
                });
                if let Some(value) = direct_own {
                    self.set_reg_step(dst, value, pc)?;
                    return Ok(());
                }
                let (o, k) = (self.get_reg(obj)?, self.get_reg(key)?);
                self.get_prop_dispatch(module, dst, o, k, pc)?;
            }
            Instr::GetPropConst { dst, obj, key } => {
                let (dst, obj, key) = (*dst, *obj, *key);
                // Const-pool key: resolve the string literal ONCE from the
                // pool instead of re-materializing a `Str` register on every
                // execution (the Dec-5 census fix — `Str` was 23.5% of VM
                // instructions on richards; 26.98M loop materializations). The
                // own-data fast lane borrows the object register and passes the
                // pool `&str` directly, so the common case allocates nothing.
                // Every other case runs the SAME generic path as `GetProp` via
                // `get_prop_dispatch` — accessors, Proxy traps, prototype walk,
                // ICs and shape transitions are byte-for-byte identical.
                let func_idx = self.frames.last().ok_or("empty frame stack")?.func;
                let func = module.functions.get(func_idx as usize)
                    .ok_or_else(|| format!("function index {func_idx} out of range"))?;
                match func.constants.get(key as usize) {
                    Some(crate::vm::bytecode::Constant::Str(s)) => {
                        // Per-bytecode-site own-DATA IC: one sidecar slot per
                        // bytecode PC, resolved in O(1) from the precomputed
                        // flat-PC index. A hit skips the shape-name/flags
                        // checks, the environment-record probe and the
                        // thread-local own-slot cache; a miss (or a
                        // non-admitted shape) falls through to the SAME
                        // guarded lane below, unchanged.
                        if let Some(value) = self.ic_fast_own_load(module, func_idx, pc, obj, s) {
                            self.set_reg_step(dst, value, pc)?;
                            return Ok(());
                        }
                        let direct_own = self.frames.last().and_then(|frame| {
                            match frame.regs.get(obj as usize) {
                                Some(Value::Object(o)) =>
                                    self.try_fast_ordinary_own_load_name(*o, s),
                                _ => None,
                            }
                        });
                        if let Some(value) = direct_own {
                            self.set_reg_step(dst, value, pc)?;
                            return Ok(());
                        }
                        let o = self.get_reg(obj)?;
                        // Memoized per (function, constant): a hit is one
                        // refcount bump, so the key costs no allocation on a
                        // site that misses the own-data IC (array `length`,
                        // prototype methods, accessors, inherited slots).
                        let k = self.const_key_value(func_idx, key, s);
                        self.get_prop_dispatch(module, dst, o, k, pc)?;
                    }
                    Some(crate::vm::bytecode::Constant::Utf16(u)) => {
                        // Ill-formed (lone-surrogate) key: no `&str` fast lane,
                        // so go straight to the generic path with the value.
                        let o = self.get_reg(obj)?;
                        self.get_prop_dispatch(
                            module, dst, o, Value::from_utf16_units(u.clone()), pc,
                        )?;
                    }
                    _ => return Err("GetPropConst key must be a string constant".into()),
                }
            }
            Instr::SetProp { dst, obj, key, val } => {
                let (dst, obj, key, val) = (*dst, *obj, *key, *val);
                // Bytecode-site ordinary own-store: inspect Object+String
                // registers by borrow before cloning three guest Values and
                // before any conversion or virtual-dispatch plumbing.
                // The guard rejects every exotic/descriptor/accessor case,
                // which continues through the unchanged generic algorithm.
                let direct_slot=self.frames.last().and_then(|frame|
                    match (frame.regs.get(obj as usize),frame.regs.get(key as usize)) {
                        (Some(Value::Object(o)),Some(Value::String(n)))
                            if !n.contains(crate::vm::helpers::PROP_KEY_ESCAPE) =>
                            self.vm_fast_ordinary_own_store_slot(*o,n)
                                .map(|slot|(*o,slot)),
                        _=>None,
                    }
                );
                if let Some((o,slot))=direct_slot {
                    // The guard was made on live shape+object metadata and
                    // get_reg is pure. No guest effects or GC safepoint occur
                    // between proof and store. Clone only the new guest
                    // value, never the receiver/key; preserve destination
                    // and PC effects of SetOutcome::Done(true).
                    let new_value=self.get_reg(val)?;
                    heap_get_mut(&mut self.heap,o)?.fields[slot]=new_value;
                    crate::vm::ops_objects::property_ic_direct_store();
                    self.set_reg_step(dst,Value::Bool(true), pc)?;
                    return Ok(());
                }
                let (o, k, v) = (self.get_reg(obj)?, self.get_reg(key)?, self.get_reg(val)?);
                self.set_prop_dispatch(module, dst, o, k, v, pc)?;
            }
            Instr::SetPropConst { dst, obj, key, val } => {
                let (dst, obj, key, val) = (*dst, *obj, *key, *val);
                // Const-pool key twin of SetProp: resolve the string literal
                // ONCE from the pool (no per-execution `Str` register), run the
                // ordinary own-store fast lane with the pool `&str`, and fall
                // through to the SAME generic [[Set]] path as SetProp via
                // `set_prop_dispatch` — dense-array append, Proxy, array-length
                // conversion, accessors and shape transitions are identical.
                let func_idx = self.frames.last().ok_or("empty frame stack")?.func;
                let func = module.functions.get(func_idx as usize)
                    .ok_or_else(|| format!("function index {func_idx} out of range"))?;
                match func.constants.get(key as usize) {
                    Some(crate::vm::bytecode::Constant::Str(s)) => {
                        // Per-bytecode-site own-DATA IC (the SetPropConst twin
                        // of the GetPropConst lane above): a cached
                        // (owner, shape, key) → slot hit stores directly and
                        // skips the shape checks, the accessor-prefix scan and
                        // the thread-local own-slot cache. Every miss,
                        // non-admitted shape and megamorphic site runs the
                        // SAME guarded lane below, unchanged.
                        if !s.contains(crate::vm::helpers::PROP_KEY_ESCAPE)
                            && self.ic_fast_own_store(module, func_idx, pc, obj, val, s)? {
                            self.set_reg_step(dst,Value::Bool(true), pc)?;
                            return Ok(());
                        }
                        let direct_slot=self.frames.last().and_then(|frame|
                            match frame.regs.get(obj as usize) {
                                Some(Value::Object(o))
                                    if !s.contains(crate::vm::helpers::PROP_KEY_ESCAPE) =>
                                    self.vm_fast_ordinary_own_store_slot(*o,s)
                                        .map(|slot|(*o,slot)),
                                _=>None,
                            }
                        );
                        if let Some((o,slot))=direct_slot {
                            let new_value=self.get_reg(val)?;
                            heap_get_mut(&mut self.heap,o)?.fields[slot]=new_value;
                            crate::vm::ops_objects::property_ic_direct_store();
                            self.set_reg_step(dst,Value::Bool(true), pc)?;
                            return Ok(());
                        }
                        let o = self.get_reg(obj)?;
                        let v = self.get_reg(val)?;
                        // SetPropConst twin of the GetPropConst key memo: the
                        // pool key is materialized once per site instead of on
                        // every execution that misses the own-store IC.
                        let k = self.const_key_value(func_idx, key, s);
                        self.set_prop_dispatch(module, dst, o, k, v, pc)?;
                    }
                    Some(crate::vm::bytecode::Constant::Utf16(u)) => {
                        let o = self.get_reg(obj)?;
                        let v = self.get_reg(val)?;
                        self.set_prop_dispatch(
                            module, dst, o, Value::from_utf16_units(u.clone()), v, pc,
                        )?;
                    }
                    _ => return Err("SetPropConst key must be a string constant".into()),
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
                            self.set_reg_step(dst,v, pc)?;
                        }
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                    }
                    return Ok(());
                }

                let ok = self.vm_del_prop(o, k)?;
                if !ok && self.cur_strict(){return Err("TypeError: cannot delete non-configurable property".into());}
                self.set_reg_step(dst, Value::Bool(ok), pc)?;
            }
            Instr::HasProp { dst, obj, key } => {
                let (dst, obj, key) = (*dst, *obj, *key);
                let (o, k) = (self.get_reg(obj)?, self.get_reg(key)?);
                if self.vm_is_proxy(&o){
                    let strict=self.cur_strict();
                    let outcome=self.vm_proxy_opcode(module,"Reflect.has",vec![o,k],strict)?;
                    match outcome{
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{
                            self.set_reg_step(dst,v, pc)?;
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
                            crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg_step(dst,v, pc)?;}
                            crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                            crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                        }
                        return Ok(());
                    }
                };
                self.set_reg_step(dst, Value::Bool(has), pc)?;
            }
            Instr::GetProto { dst, obj } => {
                let (dst, obj) = (*dst, *obj);
                let o = self.get_reg(obj)?;
                let v = self.vm_get_proto(o)?;
                self.set_reg_step(dst, v, pc)?;
            }
            Instr::SetProto { obj, proto } => {
                let (obj, proto) = (*obj, *proto);
                let (o, p) = (self.get_reg(obj)?, self.get_reg(proto)?);
                self.vm_set_proto(o, p)?;
                self.step(pc);
            }
            Instr::SetLiteralProto { obj, proto } => {
                let (o, p) = (self.get_reg(*obj)?, self.get_reg(*proto)?);
                // Prototype setter syntax only acts on object/null values.
                // Non-object primitive initializers are evaluated but don't
                // define '__proto__' or mutate [[Prototype]].
                if matches!(p,Value::Object(_)|Value::Null|
                    Value::Closure{..}|Value::BuiltinMethod{..}) {
                    self.vm_set_proto(o,p)?;
                }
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
                self.set_reg_step(dst, v, pc)?;
            }
            Instr::GetElem { dst, arr, idx } => {
                let (dst, arr, idx) = (*dst, *arr, *idx);
                let (a, i) = (self.get_reg(arr)?, self.get_reg(idx)?);
                // ---- ONE receiver resolution for the whole element preamble ----
                // The guards below ask seven independent questions about the
                // receiver: Proxy?, indexed descriptors?, Array?, length
                // override?, Arguments?, ordinary object?, own-slot miss?
                // (plus the exotic receivers — TypedArray and the StringObj
                // wrapper — classified here so they need no second probe).
                // Each used to re-resolve the receiver, i.e. seven
                // `Heap::object_at` two-level chases per element read, and
                // `vm_get_elem` then added an eighth. The marginal cost of one
                // element read is ~170 ns — essentially one chase — so every
                // fact is now read from ONE header borrow plus ONE interned
                // shape borrow and copied into plain `Copy`/owned locals. No
                // borrow of `self.heap` survives this block, so every
                // `&mut self` call below may allocate, move objects or collect.
                let mut is_proxy = false;
                let mut indexed = false;
                let mut named_array = false;
                let mut sparse = false;
                let mut arguments = false;
                let mut ordinary = false;
                let mut hole = false;
                // Present, non-hole own dense element of a plain Array. This is
                // the exact value `vm_get_elem`'s packed path would return, so
                // the arm can consume it without the second resolution.
                let mut packed: Option<Value> = None;
                if let Value::Object(o) = &a {
                    let o = *o;
                    // `heap_get` is the range-guarded read the canonical body
                    // uses. An unresolvable reference leaves every fact false
                    // and falls through to `vm_get_elem`, which reports it —
                    // never a silent read of a stale slot.
                    if let Ok(h) = crate::vm::helpers::heap_get(&self.heap, o) {
                        let obj_flags = h.flags;
                        let shape = self.heap.get_shape(h.shape_id);
                        let shape_flags = shape.map(|s| s.flags).unwrap_or(0);
                        let array = shape_flags & crate::vm::helpers::FLAG_ARRAY != 0;
                        let typed = shape
                            .is_some_and(|s| crate::vm::helpers::is_typed_array_name(&s.name));
                        let desc = crate::runtime::object::has_indexed_descriptors(h);
                        let override_bit =
                            obj_flags & crate::runtime::object::ARRAY_LENGTH_OVERRIDE != 0;
                        // One key→index computation feeds both the
                        // indexed-descriptor probe and the own-slot probe. The
                        // `Int >= 0` lane is exactly what `prop_key` would
                        // canonicalise to (`PropKey::Index`), so it is the same
                        // answer without the key-string round trip.
                        let index: Option<usize> = match &i {
                            Value::Int(n) if *n >= 0 => Some(*n as usize),
                            _ => crate::vm::helpers::prop_key(&i).ok().and_then(|k|
                                    crate::runtime::property_key::canonical_index(
                                        &crate::vm::helpers::prop_key_name(&k))),
                        };
                        // Own dense slot, read under the same borrow. A hole
                        // (`TdzSentinel`) or an out-of-range index is NOT a hit
                        // — those keep the canonical miss behaviour (prototype
                        // walk through `hole`).
                        let slot = index.and_then(|ix| h.fields.get(ix)).and_then(|v| match v {
                            Value::TdzSentinel => None,
                            other => Some(other.clone()),
                        });
                        is_proxy = obj_flags & crate::runtime::object::PROXY_INSTANCE != 0;
                        arguments = shape.is_some_and(|s| s.name == "Arguments");
                        // TypedArray views and the StringObj wrapper carry
                        // `FLAG_ARRAY == 0`; both are excluded from the
                        // ordinary-object walk exactly as before (a TypedArray
                        // declines here and is served by `vm_get_elem`, a
                        // StringObj is an ordinary exotic receiver). An
                        // unresolvable shape is NOT ordinary: the original
                        // guard was `get_shape(..).is_some_and(..)`, so a
                        // missing shape keeps the canonical reader.
                        ordinary = shape.is_some() && !array && !typed;
                        // A set override bit still consults the canonical
                        // accessor, so a hypothetical stale bit can only route
                        // this read down the ordered path (fail closed).
                        sparse = override_bit && self.heap.array_length_override(o).is_some();
                        indexed = desc
                            && index.is_some_and(|ix| self.heap.indexed_accessor(o, ix).is_some());
                        hole = array && index.is_some() && slot.is_none();
                        named_array = array && !crate::vm::helpers::key_is_canonical_index(&i);
                        // Packed lane: exactly the predicate set
                        // `vm_get_elem` uses to return `fields[i]` directly
                        // (no length override, no indexed descriptor), plus the
                        // fact that no earlier guard diverts this read.
                        if array
                            && matches!(&i, Value::Int(n) if *n >= 0)
                            && !override_bit
                            && !desc
                            && !arguments
                        {
                            packed = slot;
                        }
                    }
                }
                if is_proxy {
                    let strict=self.cur_strict();
                    let outcome=self.vm_proxy_opcode(module,"Reflect.get",vec![a,i],strict)?;
                    match outcome{
                        crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{
                            self.set_reg_step(dst,v, pc)?;
                        }
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                        crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                    }
                    return Ok(());
                }

                if let Some(v) = packed {
                    // Plain Array, canonical index, own present element, no
                    // override/descriptor: the identical value `vm_get_elem`
                    // would return, without re-resolving the receiver.
                    self.set_reg_step(dst, v, pc)?;
                } else if indexed || named_array || sparse || arguments || ordinary || hole {
                    let outcome=match self.vm_get_until_proxy(a.clone(),&i,a.clone())?{
                        Ok(v)=>v,
                        Err(p)=>{
                            let strict=self.cur_strict();
                            match self.vm_proxy_opcode(module,"Reflect.get",vec![Value::Object(p),i,a],strict)?{
                                crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg_step(dst,v, pc)?;}
                                crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                                crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                            }
                            return Ok(());
                        }
                    };
                    match outcome {
                        crate::vm::ops_classes::PropOutcome::Value(v)=>{self.set_reg_step(dst,v, pc)?;}
                        crate::vm::ops_classes::PropOutcome::Getter(f,recv)=>{self.prepare_call(module,f,recv,None,Vec::new())?;}
                    }
                }else{
                    let v = self.vm_get_elem(a, i)?;
                    self.set_reg_step(dst, v, pc)?;
                }
            }
            Instr::SetElem { arr, idx, val } => {
                let (arr, idx, val) = (*arr, *idx, *val);
                let (a, i, v) = (self.get_reg(arr)?, self.get_reg(idx)?, self.get_reg(val)?);
                // Fast, fully guarded path for sequential indexed writes into
                // ordinary dense Arrays. Critical to the million-code-point
                // generated RegExp tests; exotic/prototype cases fall through.
                if self.vm_try_dense_array_append(&a, &i, &v)? {
                    self.step(pc);
                    return Ok(());
                }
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
                    let named_array=is_arr && !crate::vm::helpers::key_is_canonical_index(&i);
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
                self.set_reg_step(dst, v, pc)?;
            }
            Instr::ArrayPush { dst, arr, val } => {
                let (dst, arr, val) = (*dst, *arr, *val);
                let (a, v) = (self.get_reg(arr)?, self.get_reg(val)?);
                let n = self.vm_array_push(a, v)?;
                self.set_reg_step(dst, n, pc)?;
            }
            Instr::StrLen { dst, src } => {
                let (dst, src) = (*dst, *src);
                let s = self.get_reg(src)?;
                let v = self.vm_str_len_op(s)?;
                self.set_reg_step(dst, v, pc)?;
            }
            Instr::StrCharAt { dst, src, idx } => {
                let (dst, src, idx) = (*dst, *src, *idx);
                let (s, i) = (self.get_reg(src)?, self.get_reg(idx)?);
                let v = self.vm_str_char_at_op(s, i)?;
                self.set_reg_step(dst, v, pc)?;
            }
            Instr::StrSlice { dst, src, start, end } => {
                let (dst, src, start, end) = (*dst, *src, *start, *end);
                let (s, st, en) = (self.get_reg(src)?, self.get_reg(start)?, self.get_reg(end)?);
                let v = self.vm_str_slice_op(s, st, en)?;
                self.set_reg_step(dst, v, pc)?;
            }
            Instr::GetThis { dst } => {
                let dst = *dst;
                let v = self.vm_get_this()?;
                self.set_reg_step(dst, v, pc)?;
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
                self.set_reg_step(dst, v, pc)?;
            }
            Instr::GetSelfClosure { dst } => {
                let dst = *dst;
                let v = self.vm_get_self_closure()?;
                self.set_reg_step(dst, v, pc)?;
            }
            Instr::ClosureEnv { dst, fid, env } => {
                let (dst, fid, env) = (*dst, *fid, *env);
                let e = self.get_reg(env)?;
                let v = self.vm_closure_env(fid, e)?;
                self.set_reg_step(dst, v, pc)?;
            }
            Instr::GetEnv { dst, name } => {
                let (dst, name) = (*dst, *name);
                let n = self.get_reg(name)?;
                // `«…»` names are compiler-private sentinels resolved by
                // `vm_get_env` BEFORE any environment walk (builtin handles,
                // `new.target`, the lexical `«this»` TDZ wording), so that path
                // stays byte-identical. Every other name takes the resumable
                // walk: a global accessor binding and a `with`-object's getter /
                // Proxy trap / `@@unscopables` accessor are guest code that must
                // run (and may throw) instead of being refused, and the shared
                // `Instr::GetEnvStrict` continuation cannot be used because a
                // missing name answers `undefined` here, not ReferenceError.
                if matches!(&n, Value::String(s) if s.starts_with('«')) {
                    let v = self.vm_get_env(n)?;
                    self.set_reg_step(dst, v, pc)?;
                } else {
                    let env_key = Self::env_bind_key(fid, pc);
                    if let Value::String(s) = &n {
                        if let Some(v) = self.env_bind_read(env_key, s.as_str()) {
                            self.set_reg_step(dst, v, pc)?;
                            return Ok(());
                        }
                    }
                    match self.vm_get_env_dyn(module, dst, n, false)? {
                        crate::vm::ops_calls::EnvGet::Value(v) => {
                            self.set_reg_step(dst, v, pc)?;
                            self.env_bind_learn_reg(env_key, name);
                        }
                        // A getter / Proxy trap on a `with`-object: `dst` is
                        // written when it returns, and a parked `with` check
                        // resumes through `resume_with_unscopables`.
                        crate::vm::ops_calls::EnvGet::Pushed => {}
                        // Sloppy read of an unbound name (`GetEnv`, not
                        // `GetEnvStrict`): `undefined`, never ReferenceError.
                        crate::vm::ops_calls::EnvGet::NotFound => {
                            self.set_reg_step(dst, Value::Undefined, pc)?;
                        }
                    }
                }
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
                    Ok(crate::vm::ops_calls::EnvSet::PendingWith) => {
                        // An accessor deciding whether the with-object binds
                        // the name (`@@unscopables`, its per-name flag, or a
                        // Proxy `has` trap) is running: the write resumes
                        // through `resume_with_unscopables` when it returns.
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
            Instr::GetEnvRef { dst, name } => {
                let (dst, name) = (*dst, *name);
                let n = self.get_reg(name)?;
                let v = self.vm_env_ref(n)?;
                self.set_reg_step(dst, v, pc)?;
            }
            Instr::SetEnvRef { env, name, src } => {
                let (env, name, src) = (*env, *name, *src);
                let (e, n, s) = (self.get_reg(env)?, self.get_reg(name)?, self.get_reg(src)?);
                let env_key = Self::env_bind_key(fid, pc);
                if let (Value::Object(o), Value::String(k)) = (&e, &n) {
                    if self.env_bind_store(env_key, *o, k.as_str(), &s) {
                        self.step(pc);
                        return Ok(());
                    }
                }
                // Charge the (allocating) learn attempt once per site, and only
                // when the canonical store actually completed below.
                let learn_name: Option<String> = if env_bind_ic_enabled()
                    && !self.env_bind_touched(env_key)
                {
                    match &n {
                        Value::String(k) => Some(k.as_str().to_owned()),
                        _ => None,
                    }
                } else {
                    None
                };
                match self.vm_set_env_ref(module, e, n, s) {
                    Ok(crate::vm::ops_calls::EnvSet::Done) => {
                        if let Some(k) = learn_name {
                            let target = match self
                                .frames
                                .last()
                                .and_then(|f| f.regs.get(env as usize))
                            {
                                Some(Value::Object(o)) => Some(*o),
                                _ => None,
                            };
                            if let Some(o) = target {
                                self.env_bind_learn(env_key, o, &k, true, false);
                            }
                        }
                        self.step(pc);
                    }
                    // `set_env_ref` never dispatches guest code (an environment
                    // object's slots are plain data properties), so the
                    // with-accessor continuations of `set_env` are unreachable
                    // here — refuse rather than guess.
                    Ok(_) => {
                        return Err(
                            "internal: set_env_ref produced a pending with continuation".into()
                        )
                    }
                    Err(e) if e.starts_with("«tdz-write»") => {
                        let label = &e["«tdz-write»".len()..];
                        return Err(format!(
                            "ReferenceError: Cannot access '{label}' before initialization"
                        ));
                    }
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
                // One owned copy of the name, not the former
                // `get_reg` + `n.clone()` pair: every lexical read paid two
                // String allocations, and the second existed only so the cold
                // `NotFound` arm could still name the binding. The walk never
                // pushes a frame on the `NotFound` path (a getter, Proxy trap
                // or `@@unscopables` accessor answers `Pushed` instead), so
                // re-reading the untouched register there is exact.
                let n = self.get_reg(name)?;
                let env_key = Self::env_bind_key(fid, pc);
                if let Value::String(s) = &n {
                    if let Some(v) = self.env_bind_read(env_key, s.as_str()) {
                        self.set_reg_step(dst, v, pc)?;
                        return Ok(());
                    }
                }
                match self.vm_get_env_dyn(module, dst, n, true)? {
                    crate::vm::ops_calls::EnvGet::Value(v) => {
                        self.set_reg_step(dst, v, pc)?;
                        self.env_bind_learn_reg(env_key, name);
                    }
                    crate::vm::ops_calls::EnvGet::Pushed => {
                        // getter on a with-object: dst written on return
                    }
                    crate::vm::ops_calls::EnvGet::NotFound => {
                        let label = match self.get_reg_ref(name)? {
                            Value::String(s) => s.clone(),
                            other => render(other.clone()).into(),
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
                        self.set_reg_step(dst, v, pc)?;
                    }
                    crate::vm::ops_calls::EnvGet::Pushed => {}
                    crate::vm::ops_calls::EnvGet::NotFound => {
                        // sloppy `delete undeclared` → true
                        self.set_reg_step(dst, Value::Bool(true), pc)?;
                    }
                }
            }
            Instr::Eval { dst, src } => {
                let (dst, src) = (*dst, *src);
                let v = self.get_reg(src)?;
                if !matches!(v, Value::String(_)) {
                    // eval(non-string) returns the argument unchanged.
                    self.set_reg_step(dst, v, pc)?;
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
                    let super_route = self.frames.last()
                        .and_then(|f|module.functions.get(f.func as usize))
                        .map(|f|crate::vm::helpers::super_route_of_frame(&f.name))
                        .unwrap_or(crate::vm::helpers::SUPER_ROUTE_NONE);
                    match self.vm_eval_context(&s, env, this_val, strict, new_target, super_route) {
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
                self.set_reg_step(dst, v, pc)?;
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
                    // Fast path: a plain iterator-result object carrying its
                    // own `done` DATA field. This is exactly the first probe
                    // `vm_iterator_done` → `vm_get_prop_or_accessor` runs, so a
                    // hit is byte-identical to the generic path while skipping
                    // the per-read `"done"` String allocation and the outlined
                    // lookup. Everything else (accessor, inherited `done`,
                    // exotic/BigInt receiver, primitive) falls through to the
                    // unchanged generic path.
                    let fast = if let Value::Object(o) = &r {
                        self.try_fast_ordinary_own_load_name(*o, "done")
                    } else {
                        None
                    };
                    if let Some(d) = fast {
                        BuiltinOutcome::Direct(Value::Bool(crate::vm::helpers::to_boolean_heap(&self.heap, &d)))
                    } else {
                        match self.vm_iterator_done(r)? {
                            crate::vm::ops_iter::DoneStep::Done(done) => BuiltinOutcome::Direct(Value::Bool(done)),
                            crate::vm::ops_iter::DoneStep::Getter(f, recv) => self.call_function_value(module, f, recv, Vec::new())?,
                        }
                    }
                };
                match outcome {
                    BuiltinOutcome::Direct(v) => {
                        self.set_reg_step(dst, Value::Bool(crate::vm::helpers::to_boolean_heap(&self.heap, &v)), pc)?;
                    }
                    BuiltinOutcome::Pushed => {}, // finish_call applies ToBoolean
                    BuiltinOutcome::Raise(v) => self.unwind(module, v)?,
                }
            }
            Instr::EnumKeys { dst, obj } => {
                let (dst, obj) = (*dst, *obj);
                let o = self.get_reg(obj)?;
                let keys = self.vm_enum_keys(o)?;
                self.set_reg_step(dst, keys, pc)?;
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
                    .vm_global_for_realm(self.vm_current_guest_realm())
                    .ok_or("get_global_env: no global environment installed")?;
                self.set_reg_step(dst, v, pc)?;
            }
            Instr::NewClass { dst, super_ } => {
                let (dst, super_) = (*dst, *super_);
                let s = self.get_reg(super_)?;
                let v = self.vm_new_class(s)?;
                self.set_reg_step(dst, v, pc)?;
            }
            Instr::SuperProto { dst, super_ } => {
                let (dst, super_) = (*dst, *super_);
                let s = self.get_reg(super_)?;
                let v = self.vm_super_proto(s)?;
                self.set_reg_step(dst, v, pc)?;
            }
            Instr::InstanceOf { dst, lhs, rhs } => {
                let (dst, lhs, rhs) = (*dst, *lhs, *rhs);
                let (l, r) = (self.get_reg(lhs)?, self.get_reg(rhs)?);
                // ES §13.5.2 step 2: GetMethod(R, @@hasInstance) runs BEFORE
                // the IsCallable check, so a plain object carrying
                // `[Symbol.hasInstance]` is a valid right-hand side.
                if self.vm_instance_of_handler(&module, dst, &l, &r)? {
                    return Ok(());
                }
                // OrdinaryHasInstance step 4 reads `prototype` through [[Get]],
                // which fires an accessor when one is installed.
                if self.vm_instanceof_proto_getter(&module, dst, &l, &r)? {
                    return Ok(());
                }
                let v = self.vm_instance_of(l, r)?;
                self.set_reg_step(dst, Value::Bool(v), pc)?;
            }
            Instr::ToPropKey { dst, src } => {
                let (dst, src) = (*dst, *src);
                // A NEW ToPropertyKey always starts the ES ToPrimitive chain at
                // `@@toPrimitive`. The chain state lives on the frame (it must
                // survive the re-entrant method call), so it has to be cleared
                // here: a previous ToPropKey in the same frame leaves it at
                // whichever stage it finished on, which would silently skip
                // `@@toPrimitive` for the next key (node: `a[obj2]; b[obj1]`
                // where obj1 has @@toPrimitive and obj2 only toString).
                {
                    let fr = self.frames.last_mut().ok_or("empty frame stack")?;
                    fr.tpk_stage = Some(0);
                    fr.tpk_obj = None;
                }
                let s = self.get_reg(src)?;
                if matches!(s, Value::Object(_)) {
                    // Each independent ToPropertyKey evaluation starts with
                    // GetMethod(@@toPrimitive), never stale conversion state
                    // from a previous key in this activation.
                    if let Some(f)=self.frames.last_mut(){
                        f.tpk_stage=None;f.tpk_obj=None;
                    }
                    let pushed = self.vm_to_prop_key(&module, dst, s)?;
                    if !pushed {
                        self.step(pc);
                    }
                } else {
                    let v = crate::vm::helpers::to_prop_key(s)?;
                    self.set_reg(dst, v.clone())?;
                    // A numeric computed key followed directly by an ordinary
                    // dense Array element append contains no observable guest
                    // effects between ToPropertyKey and [[Set]]. The existing
                    // array append guard proves the full mutable prototype,
                    // inherited descriptor, extensibility and length contract.
                    // Fuse ONLY this exact adjacent pure pair in one verified
                    // bytecode block; on any other key/receiver/path run the
                    // original SetElem, including all proxy callbacks.
                    if matches!(&v, Value::Int(i) if *i>=0 && *i < (1<<22)) {
                        let next=module.functions.get(self.frames.last().unwrap().func as usize)
                            .and_then(|f|f.instr_at(Pc::new(pc.block,pc.offset+1)))
                            .and_then(|i|match i {
                                Instr::SetElem{arr,idx,val} if *idx==dst=>Some((*arr,*val)),
                                _=>None,
                            });
                        if let Some((arr,val))=next {
                            // Read AFTER publishing the key register: the
                            // subsequent SetElem can legally alias arr/val
                            // with ToPropKey.dst in arbitrary verified input.
                            let a=self.get_reg(arr)?;
                            let value=self.get_reg(val)?;
                            if self.vm_try_dense_array_append(&a,&v,&value)? {
                                self.frames.last_mut().unwrap().pc=Pc::new(pc.block,pc.offset+2);
                                return Ok(());
                            }
                        }
                    }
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
                self.set_reg_step(dst, arr, pc)?;
            }
            Instr::GetCurEnv { dst } => {
                let dst = *dst;
                // One frame resolution for the read AND the write. `frames`
                // and `global_env` are disjoint fields, so the split borrow
                // below lets the fallback be read without releasing the
                // frame. Semantics unchanged: the frame's own env wins, the
                // global env is the fallback, and a missing one is the same
                // hard Err.
                let Interpreter { frames, global_env, .. } = self;
                let f = frames.last_mut().ok_or("empty frame stack")?;
                let v = match &f.env {
                    Some(v) => v.clone(),
                    None => global_env
                        .clone()
                        .ok_or("get_cur_env: no environment installed")?,
                };
                let slot = f
                    .regs
                    .get_mut(dst as usize)
                    .ok_or_else(|| Self::reg_oob(dst))?;
                Self::store_value(slot, v);
                f.pc = Pc::new(pc.block, pc.offset + 1);
            }
            Instr::PushEnv { env } => {
                let env = *env;
                // One frame resolution for the read AND the write: the former
                // `get_reg` + `frames.last_mut()` pair resolved the top frame
                // twice and cloned the env value on the way through.
                let f = self.frames.last_mut().ok_or("empty frame stack")?;
                let v = f
                    .regs
                    .get(env as usize)
                    .ok_or_else(|| Self::reg_oob(env))?;
                if !matches!(v, Value::Object(_)) {
                    return Err(format!("push_env: env must be an object, got {v:?}"));
                }
                // Copy out before the field write so the register borrow and
                // the `env` write never overlap.
                let owned = v.clone();
                f.env = Some(owned);
                f.pc = Pc::new(pc.block, pc.offset + 1);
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
                self.set_reg_step(dst, keys, pc)?;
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
                    Ok(crate::vm::ops_calls::EnvSet::PendingWith) => {
                        // An accessor deciding whether the with-object binds
                        // the name (`@@unscopables`, its per-name flag, or a
                        // Proxy `has` trap) is running: the write resumes
                        // through `resume_with_unscopables` when it returns.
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

    /// Unwrap `BoundFunction` objects (materialised by `Function.prototype.bind`):
    /// returns (target, bound this, bound args ++ call args). Chained binds
    /// unwrap iteratively (bounded).
    /// Shared guest-call dispatch used by bytecode calls and built-ins.
    /// The module must be the verified, currently installed module.
    /// Direct results and guest throws preserve their original Value;
    /// Pushed means a bytecode callee frame is installed and the caller
    /// must remain at its current continuation until finish_call. This
    /// interface does not advance the caller PC or replay guest effects.
    /// Native callback state still needs separate verified reconciliation.
    #[inline]
    pub(crate) fn unwrap_bound(
        &mut self,
        f: Value,
        this_val: Value,
        argv: Vec<Value>,
    ) -> Result<(Value, Value, Vec<Value>), String> {
        let (mut f, mut this_val, mut argv) = (f, this_val, argv);
        // Every bound layer is unwrapped, not just the first 16.
        //
        // `Function.prototype.bind` is the one callable whose dispatch is a
        // loop, not a recursion: a bound function's `«target»` is fixed at
        // creation (it is the value being bound), so a chain can never cycle
        // and unwrapping it iteratively costs one header probe per layer and
        // no Rust stack. The former 16-layer cap left the 17th bound object
        // as the callee, which `prepare_call` then rejected with
        // `TypeError: Object(ObjectRef(n)) is not a function`: a legitimate
        // 100-deep chain (node answers it) failed, and the 50 000-deep case
        // spun in the retry path instead of answering. The cap below is a
        // resource stop, not a semantics stop, and it reports the ordinary
        // catchable `RangeError` like every other depth guard in the VM.
        let mut layers = 0usize;
        loop {
            let is_bound = match &f {
                Value::Object(o) => crate::vm::helpers::is_bound_function_object(&self.heap, *o),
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
            layers += 1;
            if layers >= MAX_BOUND_UNWRAP {
                return Err("RangeError: Maximum call stack size exceeded".into());
            }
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
    /// Every guest call in the VM passes through here, so this is the one
    /// place a function-body entry can be counted without touching a single
    /// call site.
    ///
    /// The wrapper adds ONE predicted branch on a path that already resolves a
    /// callee, binds `this`, collects arguments and pushes a frame; a loop
    /// that never calls anything never reaches it.
    pub(crate) fn call_function_value(
        &mut self,
        module: &BytecodeModule,
        function: Value,
        this_arg: Value,
        args: Vec<Value>,
    ) -> Result<crate::vm::ops_async::BuiltinOutcome, String> {
        // One dispatch hook, inert for every call that is not the exact shape:
        // `%ArrayIteratorPrototype%.next` over an `ArrayIterator` whose
        // `[[IteratedArrayLike]]` is a Proxy. That step can only read its
        // `length`/element through a guest `get` trap, which the synchronous
        // record reader cannot run, so it is answered by the resumable stepper
        // in `ops_iter` (which parks on the ordinary VM call stack and can
        // return `Pushed`). Everything else — including every ArrayIterator
        // over a plain array — takes the unchanged path below.
        //
        // The two inline tests are a cheap SUPERSET of the lane's own
        // admission test (they only keep the call off every other call in the
        // program); the lane decides, and a name that merely ends with
        // `ArrayIterator.next` is still refused there unless the record is an
        // `ArrayIterator` standing over a Proxy. `next` ignores its arguments
        // (ES §23.1.5.2.1 takes none), so a `yield*` delegation's
        // `next(recv)` takes this lane too.
        if let Value::BuiltinMethod { method, .. } = &function {
            if method.ends_with("ArrayIterator.next") {
                if let Some(outcome) =
                    self.array_iterator_step_lane(module, &function, &this_arg, &args)?
                {
                    return Ok(outcome);
                }
            }
        }
        let out = self.call_function_value_inner(module, function, this_arg, args);
        if self.feedback_on {
            if let Ok(crate::vm::ops_async::BuiltinOutcome::Pushed) = &out {
                // Saturating function-entry counter (advisory). Read the
                // function id off the frame that was just pushed: it is the
                // body that is about to run, which is exactly what "entry"
                // means.
                if let Some(f) = self.frames.last() {
                    let fid = f.func;
                    self.feedback_note_entry(module, fid);
                }
            }
        }
        out
    }

    fn call_function_value_inner(
        &mut self,
        module: &BytecodeModule,
        function: Value,
        this_arg: Value,
        args: Vec<Value>,
    ) -> Result<crate::vm::ops_async::BuiltinOutcome, String> {
        use crate::vm::ops_async::BuiltinOutcome;
        // Exact canonical VM-owned guest-closure shape: not a bound function,
        // Proxy, revoker or ShadowRealm wrapper. All frame checks, strict-this
        // binding, call-depth limits and generator handling remain inside
        // prepare_call. Any modified/exotic shape takes the generic path.
        if let (Value::Object(o), Some(closure_id)) = (&function, self.closure_shape_id) {
            let ordinary_closure = crate::vm::helpers::heap_get(&self.heap, *o)
                .ok()
                .is_some_and(|h| h.shape_id == closure_id
                    && h.flags & crate::runtime::object::PROXY_INSTANCE == 0);
            if ordinary_closure {
                self.prepare_call(module, function, this_arg, None, args)?;
                return Ok(BuiltinOutcome::Pushed);
            }
        }
        let (f, this_arg, args) = self.unwrap_bound(function, this_arg, args)?;
        // ES %Function.prototype% is itself an ordinary built-in function
        // with [[Call]] that ignores arguments and returns undefined. It is
        // not constructible, and its identity may survive shape transitions.
        if matches!(&f,Value::Object(o) if self.vm_is_function_prototype(*o)){
            return Ok(BuiltinOutcome::Direct(Value::Undefined));
        }
        // ShadowRealm function objects are ordinary heap objects branded
        // callable (FLAG_CLOSURE) so their own name/length/prototype
        // descriptors are observable; their [[Call]] is implemented here
        // rather than by running a bytecode body.
        if let Value::Object(o) = &f {
            use crate::vm::ops_shadowrealm as sr;
            match crate::vm::helpers::shape_name_ref(&self.heap, *o) {
                Some(sr::CTOR_SHAPE) => {
                    // ShadowRealm is a constructor: calling it without `new`
                    // is a TypeError (ES: no [[Call]] internal method).
                    return Err("TypeError: ShadowRealm is not a function".into());
                }
                Some(sr::METHOD_SHAPE) => {
                    let name = crate::vm::helpers::heap_get(&self.heap, *o)?
                        .fields
                        .get(3)
                        .cloned()
                        .unwrap_or(Value::Undefined);
                    let method = match &name {
                        Value::String(s) if s == "importValue" => "importValue",
                        _ => "evaluate",
                    };
                    return if method == "importValue" {
                        self.sr_import_value(module, &this_arg, &args)
                    } else {
                        self.sr_evaluate(module, &this_arg, &args)
                    };
                }
                Some(sr::WRAPPED_SHAPE) => {
                    return self.sr_call_wrapped(module, &f, &args);
                }
                _ => {}
            }
        }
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
                let recv=if self.builtin_method_uses_this_arg_cached(&method){this_arg.clone()}else{*receiver};
                // An Array mutator over a Proxy receiver can observe every one
                // of its `[[Get]]`/`[[HasProperty]]`/`[[Set]]`/`[[Delete]]`
                // steps as a trap, so it must run as a parked VM continuation
                // (`ops_arrays::start_array_mutation_lane`) instead of the
                // synchronous builtin lane. The gate is one cheap name test
                // plus — only for those seven names — a Proxy flag read, so
                // every other builtin call is unchanged.
                if Self::array_mutation_lane_method(&method)
                    && self.array_mutation_lane_receiver(&recv)
                {
                    return self.start_array_mutation_lane(module, &method, recv, args);
                }
                self.call_builtin(module, &method, recv, args)
            }
            other => {
                self.prepare_call(module, other, this_arg, None, args)?;
                Ok(BuiltinOutcome::Pushed)
            }
        }
    }

    /// A ToPrimitive call inside `Instr::ToPropKey` returned. A primitive is
    /// canonicalized into `dst`; an object result continues the chain
    /// (@@toPrimitive → toString → valueOf) or is a TypeError once all three
    /// stages are exhausted (OrdinaryToPrimitive). Returns `true` when a
    /// callee frame was pushed.
    pub(crate) fn finish_to_prop_key(
        &mut self,
        module: &BytecodeModule,
        dst: Reg,
        v: Value,
    ) -> Result<bool, String> {
        // OrdinaryToPrimitive accepts a method result only when it is NOT an
        // Object (ES step 3), so a primitive *wrapper* (`Object(12345)`) must
        // advance the chain exactly like a plain `{}` does. A BigInt box is a
        // heap object in this VM but a primitive in ES, so it stays an
        // acceptable result.
        let still_object = matches!(v, Value::Object(_))
            && crate::vm::helpers::bigint_digits(&self.heap, &v).is_none();
        if !still_object {
            let key = crate::vm::helpers::to_prop_key(v)?;
            self.set_reg(dst, key)?;
            return Ok(false);
        }
        // ES ToPrimitive step 2.b.ii: an OBJECT result from `@@toPrimitive` is
        // a TypeError, not a fallthrough to OrdinaryToPrimitive (node:
        // "Cannot convert object to primitive value").
        let was_to_primitive = self
            .frames
            .last()
            .map(|c| c.tpk_stage == Some(0))
            .unwrap_or(false);
        if was_to_primitive {
            return Err("TypeError: Cannot convert object to primitive value".into());
        }
        let next = {
            let c = self.frames.last_mut().ok_or("empty frame stack")?;
            match c.tpk_stage {
                // `toString` returned an object → ES OrdinaryToPrimitive
                // step 4 tries `valueOf` next. Stage 0 (`@@toPrimitive`)
                // never reaches this table: an object result there is a
                // TypeError, rejected by the `was_to_primitive` arm above.
                Some(1) => {
                    c.tpk_stage = Some(2);
                    true
                }
                // `valueOf` returned an object too → step 5's TypeError.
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
        #[cfg(feature="llvm-backend")]
        if let Some(result)=self.try_verified_fill_pairs_call(module,&f,&argv)?{
            self.set_reg_step(dst,result,pc)?;
            return Ok(());
        }
        match self.call_function_value(module, f, this_val, argv)? {
            BuiltinOutcome::Direct(value) => {
                self.set_reg_step(dst, value, pc)?;
            }
            BuiltinOutcome::Pushed => {
                // The caller is parked at this instruction. finish_call
                // delivers the result once, through the existing continuation.
            }
            BuiltinOutcome::Raise(reason) => self.unwind(module, reason)?,
        }
        Ok(())
    }

    /// Direct-mapped memo slot for a (function, constant) method key.
    #[inline]
    fn method_key_slot(func_idx: u32, kidx: ConstIdx) -> usize {
        // Fibonacci hashing on the pair: cheap, and spreads the small dense
        // indices a real constant pool produces across the table.
        let h = (func_idx as u64).wrapping_mul(0x9E3779B97F4A7C15)
            ^ (kidx as u64).wrapping_mul(0xC2B2AE3D27D4EB4F);
        ((h >> 32) as usize) % METHOD_KEY_MEMO_SLOTS
    }

    /// Direct-mapped memo slot for a builtin method name. A cheap rotate-mix
    /// over the first ≤8 bytes plus the length: no multiply (whose latency
    /// would dominate the short-name chain), and the full inline byte-compare
    /// on a hit is the real validator, so this only has to spread the fixed
    /// name set — a collision costs one re-walk, never a wrong verdict.
    #[inline]
    fn builtin_this_slot(method: &str) -> usize {
        let b = method.as_bytes();
        let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (b.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let n = b.len().min(8);
        for &byte in &b[..n] {
            h = (h ^ byte as u64).rotate_left(5);
        }
        h ^= h >> 29;
        (h as usize) & (BUILTIN_THIS_MEMO_SLOTS - 1)
    }

    /// `builtin_method_uses_this_arg`, memoized per method name.
    ///
    /// The free function is the single source of truth and is unchanged; this
    /// wrapper only caches its verdict in a direct-mapped inline table so a
    /// hot builtin call resolves its this-arg rule once per distinct name
    /// instead of re-walking the match chain per call. A hit validates the
    /// stored name in full before returning, so the answer is byte-for-byte
    /// the free function's; a miss (or a name too long to cache) simply
    /// re-walks and, when cacheable, records the verdict.
    #[inline]
    fn builtin_method_uses_this_arg_cached(&mut self, method: &str) -> bool {
        let mb = method.as_bytes();
        // Names longer than the inline buffer are rare and never hot; resolve
        // them directly so the table stays tiny and allocation-free.
        if mb.len() > BUILTIN_THIS_INLINE {
            return builtin_method_uses_this_arg(method);
        }
        let slot = Self::builtin_this_slot(method);
        let e = &self.builtin_this_memo[slot];
        // `len` is 0 only for an empty slot, and a real name is never empty,
        // so the length test both validates occupancy and gates the compare.
        if e.len as usize == mb.len() && mb.len() != 0 && &e.name[..mb.len()] == mb {
            return e.uses_this;
        }
        let u = builtin_method_uses_this_arg(method);
        if !mb.is_empty() {
            let e = &mut self.builtin_this_memo[slot];
            e.name[..mb.len()].copy_from_slice(mb);
            e.len = mb.len() as u8;
            e.uses_this = u;
        }
        u
    }

    /// The `CallMethodConst` key at `kidx` in `func_idx`'s constant pool, as
    /// a shared `Rc<Value>`.
    ///
    /// A hit is validated against the live pool before it is served (a
    /// module whose function table was rebuilt can never hand back a stale
    /// key) and costs one refcount bump. A miss materializes the key once
    /// and caches it, so a hot loop pays one allocation per SITE instead of
    /// two per CALL.
    fn const_method_key(
        &mut self,
        module: &BytecodeModule,
        func_idx: u32,
        kidx: ConstIdx,
    ) -> Result<std::rc::Rc<Value>, String> {
        let slot = Self::method_key_slot(func_idx, kidx);
        if let Some((f, k, v)) = &self.method_key_memo[slot] {
            if *f == func_idx && *k == kidx && Self::memo_key_is_live(module, func_idx, kidx, v) {
                return Ok(std::rc::Rc::clone(v));
            }
        }
        let func = module
            .functions
            .get(func_idx as usize)
            .ok_or_else(|| format!("function index {func_idx} out of range"))?;
        let key = match func.constants.get(kidx as usize) {
            Some(crate::vm::bytecode::Constant::Str(s)) => Value::String(s.clone().into()),
            Some(crate::vm::bytecode::Constant::Utf16(u)) => Value::from_utf16_units(u.clone()),
            _ => {
                return Err(format!(
                    "CallMethodConst key must be a string constant (index {kidx})"
                ))
            }
        };
        let rc = std::rc::Rc::new(key);
        self.method_key_memo[slot] = Some((func_idx, kidx, std::rc::Rc::clone(&rc)));
        Ok(rc)
    }

    /// Is the memoized `cached` key still exactly the constant now at
    /// `kidx`? A pure value comparison — no allocation, no guest effects.
    fn memo_key_is_live(
        module: &BytecodeModule,
        func_idx: u32,
        kidx: ConstIdx,
        cached: &Value,
    ) -> bool {
        match module
            .functions
            .get(func_idx as usize)
            .and_then(|f| f.constants.get(kidx as usize))
        {
            Some(crate::vm::bytecode::Constant::Str(s)) => {
                matches!(cached, Value::String(cur) if cur == s)
            }
            Some(crate::vm::bytecode::Constant::Utf16(u)) => {
                matches!(cached, Value::Utf16String(cur) if cur == u)
            }
            _ => false,
        }
    }

    /// Direct-mapped memo slot for a const-pool *property key*. Same mixing as
    /// `method_key_slot`, but a separate table: property sites are far more
    /// numerous than method-call sites and would evict every method key.
    #[inline]
    fn const_key_slot(func_idx: u32, kidx: ConstIdx) -> usize {
        let h = (func_idx as u64).wrapping_mul(0x9E3779B97F4A7C15)
            ^ (kidx as u64).wrapping_mul(0xC2B2AE3D27D4EB4F);
        ((h >> 32) as usize) % CONST_KEY_MEMO_SLOTS
    }

    /// The `Value::String` for the const-pool key `s` at `kidx` in
    /// `func_idx`'s pool, materialized ONCE per (function, constant) site.
    ///
    /// `GetPropConst` and `SetPropConst` evaluated
    /// `Value::String(s.clone().into())` on every execution that missed the
    /// own-data IC — a `String` clone plus the `SharedString` allocation, two
    /// mallocs per access to an array `length`, a prototype method, an
    /// accessor or any inherited slot. (A register key, `a[k]`, paid none:
    /// the key already lives in the register.) The key is a pure function of
    /// the immutable bytecode, so it is memoized here and a hit costs one
    /// refcount bump.
    ///
    /// `s` is the constant the caller just read from the LIVE pool, so
    /// `cached == s` proves the entry still names THIS site's key — a rebuilt
    /// module arena can never be served a stale key, and a collision only
    /// costs one re-materialization. Same discipline as `const_method_key`,
    /// with a content compare instead of a second pool read.
    #[inline]
    fn const_key_value(&mut self, func_idx: u32, kidx: ConstIdx, s: &str) -> Value {
        let slot = Self::const_key_slot(func_idx, kidx);
        if let Some((f, k, v)) = &self.const_key_memo[slot] {
            if *f == func_idx && *k == kidx && v.as_str() == s {
                return Value::String(v.clone());
            }
        }
        let v: crate::runtime::shared_string::SharedString = s.into();
        self.const_key_memo[slot] = Some((func_idx, kidx, v.clone()));
        Value::String(v)
    }

    /// Exact fast lane for `[[Get]](<native function value>, "<name>")`.
    ///
    /// ## What it replaces
    ///
    /// A native function/namespace value (`Value::BuiltinMethod`) carries no
    /// heap link, so the intrinsic statics it publishes (`Number.isInteger`,
    /// `Array.isArray`, `Date.now`, `String.fromCharCode`, `Array.from`,
    /// `Iterator.from`, `Symbol.for`, `ArrayBuffer.isView`, `Error.isError`, …)
    /// live in a **canonical sidecar**: a real ordinary heap object created by
    /// `ops_objects::native_canonical_storage` and reachable through
    /// `native_static_objects[method]`. The fully general read of one of those
    /// properties pays, per access:
    ///
    /// 1. `memoized_prop_key` + `prop_key` (the key handle),
    /// 2. `native_canonical_storage`, which *formats* the `@@symbol:<id>` key
    ///    with `format!` before it can test any family gate,
    /// 3. a hash probe of `native_static_objects`, then
    /// 4. `builtin_expando`, which formats the `«expando»<method>` key and
    ///    probes again, then
    /// 5. `vm_has_own_prop(sidecar, key)` — which materializes a whole
    ///    `PropertyDescriptor` object (new shape, new 4-field object) purely to
    ///    answer "does this key exist", then
    /// 6. `get_prop_or_accessor_object`, which walks the sidecar again to find
    ///    the slot and clone the value.
    ///
    /// Measured on a 300 k-iteration loop (`--tier=vm-only`): the whole
    /// `Number.isInteger(1)` call is 3.5 µs, of which the property read is
    /// ~3.0 µs and the call itself (against a pre-bound callee) ~0.5 µs. A
    /// *synthesized* static read of the same shape (`Math.abs`, no sidecar)
    /// costs ~0.05 µs, which is what isolates the sidecar machinery as the
    /// cost.
    ///
    /// ## Why this is exactly equivalent
    ///
    /// Both canonical entry points — `get_prop_object` (used by
    /// `vm_get_prop_ref`) and `get_prop_or_accessor_walk` (used by
    /// `vm_get_prop_or_accessor`, which is what `CallMethod`/`CallMethodConst`
    /// and `GetProp` reach) — start by asking
    /// `try_fast_ordinary_own_load[_name](sidecar, key)`. That helper answers
    /// ONLY an ordinary own **data** field of an ordinary (`"Object"`-shaped,
    /// flag-free, non-Proxy) object, and both entry points stop there and
    /// return that value. So a hit here is by construction the answer the
    /// canonical algorithm produces, and this lane only removes the machinery
    /// that ran *before* that same query.
    ///
    /// ## Fail-closed
    ///
    /// Everything else DECLINES (`None`) and runs the canonical algorithm
    /// unchanged:
    ///
    /// * no sidecar for this name yet — including every guest-created expando
    ///   property (`Number.zzz = 1`), which is stored in a *different* object
    ///   under the `«expando»` key and is therefore never answered here;
    /// * an accessor slot (`«get»x` / `«set»x`), so a getter installed with
    ///   `Object.defineProperty(Number, 'isInteger', {get(){…}})` still runs;
    /// * a deleted or otherwise non-data slot, a `Value::Undefined` produced by
    ///   a shadowing write, a Proxy-branded or exotic sidecar.
    ///
    /// Patching (`Number.isInteger = f`) and deleting (`delete
    /// Number.isInteger`) mutate the sidecar field itself, so this lane reads
    /// the patched value or declines into the walk that sees the mutation. A
    /// Proxy receiver is never a `Value::BuiltinMethod` (Proxies are heap
    /// objects), so no trap can be skipped; `.call`/`.apply`/`bind` resolve
    /// through the same lane and then run the unchanged builtin dispatcher.
    #[inline]
    fn builtin_static_own_data(&self, recv: &Value, key: &Value) -> Option<Value> {
        let Value::BuiltinMethod { method, .. } = recv else {
            return None;
        };
        let Value::String(name) = key else {
            return None;
        };
        let sidecar = *self.native_static_objects.get(method.as_str())?;
        self.try_fast_ordinary_own_load_name(sidecar, name.as_str())
    }

    /// The shared method-call path for `CallMethod` and `CallMethodConst`.
    ///
    /// Both opcodes differ ONLY in where the key `Value` comes from (a
    /// register vs. the constant pool); everything observable from here on is
    /// identical, so the two arms cannot drift apart:
    ///   * `[[Get]](obj, key)` fires accessors — a getter's return value is
    ///     the callee, chained through `pending_mcall` when it returns;
    ///   * a Proxy receiver routes through `Reflect.get` and an inherited
    ///     Proxy through the prototype's trap;
    ///   * the callee is invoked with `this = obj` (the receiver), which is
    ///     what makes builtin receiver substitution (`builtin_method_uses_this_arg`)
    ///     observe the real object.
    /// `o` is the receiver, `key` the resolved key (borrowed — the caller
    /// owns it), `sources` the caller's argument registers (borrowed; the
    /// argument `Vec` is materialized only on the paths that genuinely need
    /// one).
    fn exec_call_method(
        &mut self,
        module: &BytecodeModule,
        pc: Pc,
        dst: Reg,
        o: Value,
        key: &Value,
        sources: &[Reg],
    ) -> Result<(), String> {
        if self.vm_is_proxy(&o){
            let argv = self.collect_args(sources)?;
            let caller=self.frames.len().checked_sub(1).ok_or("missing proxy method caller")?;
            match self.vm_proxy_opcode(module,"Reflect.get",vec![o.clone(),key.clone()],false)?{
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
        let outcome=match self.builtin_static_own_data(&o,key){
            Some(f)=>crate::vm::ops_classes::PropOutcome::Value(f),
            None=>match self.vm_get_until_proxy(o.clone(),key,o.clone())?{
            Ok(outcome)=>outcome,
            Err(p)=>{
                let argv = self.collect_args(sources)?;
                let caller=self.frames.len().checked_sub(1).ok_or("missing inherited proxy method caller")?;
                match self.vm_proxy_opcode(module,"Reflect.get",vec![Value::Object(p),key.clone(),o.clone()],false)?{
                    crate::vm::ops_async::BuiltinOutcome::Direct(f)=>self.exec_call(module,pc,dst,f,o,argv)?,
                    crate::vm::ops_async::BuiltinOutcome::Pushed=>{self.frames[caller].pending_mcall=Some((dst,o,argv));}
                    crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                }
                return Ok(());
            }
        }};
        match outcome {
            crate::vm::ops_classes::PropOutcome::Value(f) => {
                // Register-source fast path: when the resolved method is a
                // plain guest closure, fill its frame straight from the
                // caller's argument registers (one clone per argument, no
                // argument Vec). Everything else — builtins, bound
                // functions, Proxies, ShadowRealm wrappers, the verified-SPP
                // fill-pairs target — falls back to the generic dispatcher,
                // which collects the argument Vec exactly as before.
                // `o` (the method receiver) is handed to the register-call
                // lane BY VALUE and returned untouched when the lane cannot
                // take the call, so the former `o.clone()` is gone.
                if let Some((f, o)) = self.try_prepare_register_call(module, f, o, sources)? {
                    let argv = self.collect_args(sources)?;
                    self.exec_call(module, pc, dst, f, o, argv)?;
                }
            }
            crate::vm::ops_classes::PropOutcome::Getter(f, recv) => {
                // A getter may itself be a native ECMA-402 intrinsic,
                // not only a guest closure. Invoke it exactly once;
                // direct results are then called with the original
                // method receiver, while suspended guest getters park
                // the existing method-call continuation.
                let argv = self.collect_args(sources)?;
                let caller=self.frames.len().checked_sub(1).ok_or("empty frame stack")?;
                match self.call_function_value(module,f,recv,Vec::new())? {
                    crate::vm::ops_async::BuiltinOutcome::Direct(got) =>
                        self.exec_call(module,pc,dst,got,o,argv)?,
                    crate::vm::ops_async::BuiltinOutcome::Pushed =>
                        self.frames[caller].pending_mcall=Some((dst,o,argv)),
                    crate::vm::ops_async::BuiltinOutcome::Raise(e) => self.unwind(module,e)?,
                }
            }
        }
        Ok(())
    }

    /// `true` when `fid`'s body reads its argument list (`RestArgs` /
    /// `MakeArguments`), i.e. the frame must retain the supplied argument
    /// values. A pure function of the immutable bytecode; cached per (module
    /// arena, fid) so the register-call fast path pays one indexed load on a
    /// hit instead of rescanning the callee body on every call.
    fn frame_retains_args(&mut self, module: &BytecodeModule, fid: usize) -> bool {
        let mod_id = module as *const BytecodeModule as usize;
        if self.arg_retention_mod != mod_id {
            self.arg_retention.clear();
            self.arg_retention_mod = mod_id;
        }
        if self.arg_retention.len() <= fid {
            self.arg_retention.resize(fid + 1, 0);
        }
        match self.arg_retention[fid] {
            1 => true,
            2 => false,
            _ => {
                let needs = module
                    .functions
                    .get(fid)
                    .map(Self::frame_needs_arguments)
                    .unwrap_or(false);
                self.arg_retention[fid] = if needs { 1 } else { 2 };
                needs
            }
        }
    }

    /// Register-source fast path for the direct call opcodes (`Call`,
    /// `CallThis`, and the resolved-callee `CallMethod`/`CallMethodConst`).
    ///
    /// When `callee` is a plain guest closure — a `Value::Closure`, or an
    /// ordinary closure-shaped heap object that is not a Proxy instance —
    /// fill the callee frame's parameter registers DIRECTLY from the
    /// caller's argument registers. That is one `Value` clone per argument,
    /// exactly as many as the old `collect_args` + `prepare_call` path paid
    /// twice (register→Vec, then Vec→frame), and it allocates no per-call
    /// argument `Vec` at all.
    ///
    /// Returns `Ok(true)` when it pushed the callee frame (the caller is
    /// parked at this instruction, exactly like the generic `Pushed`
    /// outcome). Returns `Ok(false)` when the caller must fall back to
    /// `collect_args` + `exec_call`: builtins, bound functions, Proxies,
    /// revokers, ShadowRealm wrappers, a corrupt closure slot, a callee the
    /// generic dispatcher would reject, or the verified-SPP fill-pairs
    /// target (whose native body inspects the argument `Vec` directly).
    ///
    /// Semantics are identical to the generic path: `prepare_register_call`
    /// runs the SAME `prepare_guest_frame` (strict `this` binding, sloppy
    /// primitive boxing, call-depth limit, generator park, argument
    /// retention for `RestArgs`/`MakeArguments`) that `prepare_call` runs;
    /// only the source of the argument values differs. The caller's
    /// registers are read while the caller frame is still on top (no frame
    /// has been pushed yet); `sources` is a borrow of the immutable bytecode
    /// operand list, never a GC-managed reference, so it may be held across
    /// the frame-fill allocations. The cloned argument values are written into
    /// the callee frame's register file exactly as the generic path writes
    /// them, so GC rooting is unchanged.
    ///
    /// `callee` and `this_val` are taken BY VALUE and handed straight back
    /// (still owned — no clone) when the call is not eligible for this lane,
    /// so the caller can run the canonical dispatcher with the values it
    /// already has. The previous `&Value` + `callee.clone()` form paid one
    /// `Value` clone and its `Drop` on EVERY call, including the ones this
    /// lane then rejected.
    fn try_prepare_register_call(
        &mut self,
        module: &BytecodeModule,
        callee: Value,
        this_val: Value,
        sources: &[Reg],
    ) -> Result<Option<(Value, Value)>, String> {
        // The verified-SPP fill-pairs target runs a native body over the
        // collected argument slice; keep it on the generic dispatch so that
        // acceleration is never bypassed. The binding only exists in the
        // LLVM-enabled build (`try_verified_fill_pairs_call` is likewise
        // `cfg(feature="llvm-backend")`-gated in `exec_call`).
        #[cfg(feature="llvm-backend")]
        if self.verified_spp_source.is_some() {
            return Ok(Some((callee, this_val)));
        }
        let (fid, env) = match self.register_call_target(module, &callee) {
            Some(target) => target,
            // Not a plain guest closure: hand both values back untouched.
            None => return Ok(Some((callee, this_val))),
        };
        // Argument-list retention is a pure function of the callee body,
        // cached per (module arena, fid): a hit is one indexed load rather
        // than a per-call scan of the callee's instructions.
        let keep = self.frame_retains_args(module, fid);
        self.prepare_register_call(module, callee, this_val, fid, env, sources, Some(keep))?;
        // Mirror the shared dispatcher's advisory function-entry feedback so
        // OSR / adaptive entry counting is byte-for-byte unchanged.
        //
        // The memo HIT is inlined here: this runs on every register-lane guest
        // call, and the outlined helper's call + prologue cost more than the
        // two loads and the saturating increment it wraps (the same trade the
        // `call_flags_for` hit path in `prepare_guest_frame` makes). A miss, a
        // fresh arena or a disabled sidecar still goes through the full
        // helper, so the counting itself is unchanged.
        if self.feedback_on {
            if let Some(fr) = self.frames.last() {
                let fid_now = fr.func;
                let id = module as *const BytecodeModule as usize;
                if self.fb_entry_key_fid == fid_now && self.fb_entry_key_mod == id {
                    let idx = self.fb_entry_idx;
                    if let Some(Some(fb)) = self.feedbacks.get_mut(idx) {
                        fb.note_entry();
                    }
                } else {
                    self.feedback_note_entry(module, fid_now);
                }
            }
        }
        Ok(None)
    }

    /// Classify `callee` for the register-source call lane.
    ///
    /// `Some((fid, env))` only for a plain guest closure; `None` for every
    /// other callable brand, which keeps the canonical dispatcher in charge.
    /// Pure: reads the heap, allocates nothing, runs no guest code.
    fn register_call_target(
        &mut self,
        module: &BytecodeModule,
        callee: &Value,
    ) -> Option<(usize, Option<Value>)> {
        let (fid, env) = match callee {
            // `Value::Closure` always carries `env = 0` in the VM; a captured
            // environment is a `Value::Object` closure, handled below.
            Value::Closure { func, .. } => (*func, None),
            Value::Object(o) => {
                // Resolve the object ONCE and copy out everything the
                // classification and the fid/env extraction need, so no heap
                // borrow is held while the memo below is updated.
                let (shape_id, fid_opt, env_opt) = {
                    let h = match crate::vm::helpers::heap_get(&self.heap, *o) {
                        Ok(h) => h,
                        Err(_) => return None,
                    };
                    let shape_id = h.shape_id;
                    let fid_opt = match h.fields.first() {
                        Some(Value::Int(i)) if *i >= 0 => Some(*i as usize),
                        Some(Value::Float(f))
                            if f.is_finite() && *f >= 0.0 && f.fract() == 0.0 =>
                        {
                            Some(*f as usize)
                        }
                        _ => None,
                    };
                    let env_opt = match h.fields.get(1) {
                        Some(Value::Object(e)) => Some(Value::Object(*e)),
                        _ => None,
                    };
                    (shape_id, fid_opt, env_opt)
                };
                // A plain guest closure carries the canonical `["fid", "env"]`
                // shape prefix (both the 2-field base and the learned 4-field
                // `[fid, env, name, length]` variant, and any later user
                // properties, preserve fields 0 and 1). Every other callable
                // brand is excluded by that prefix:
                //   * BoundFunction      -> fields ["«target»","«this»","«args»"]
                //   * Proxy instance     -> fields ["«proxyTarget»","«proxyHandler»"]
                //   * ShadowRealm ctor / method / wrapped
                //                        -> field 1 is "«env»" (guillemets),
                //                           NOT "env", even though field 0 is
                //                           an integer fid — so the FIELD NAME,
                //                           not the field type, discriminates it.
                // The `FLAG_CLOSURE` bit cannot be used: it aliases
                // `PROXY_INSTANCE` (both 0x20).
                //
                // A shape's field names are immutable, so this classification
                // is a pure function of `shape_id`: a hit (same heap index and
                // shape) reuses it without a `get_shape`/name compare, a miss
                // derives it. Only the confirmed-plain case is recorded.
                let is_plain_closure = if self.callmemo_on
                    && self.rc_obj_valid
                    && self.rc_obj == o.0
                    && self.rc_obj_shape == shape_id
                {
                    self.rc_plain
                } else {
                    let plain = self
                        .heap
                        .get_shape(shape_id)
                        .map(|s| {
                            s.field_names.len() >= 2
                                && s.field_names[0] == "fid"
                                && s.field_names[1] == "env"
                        })
                        .unwrap_or(false);
                    if plain && self.callmemo_on {
                        self.rc_obj = o.0;
                        self.rc_obj_shape = shape_id;
                        self.rc_plain = true;
                        self.rc_obj_valid = true;
                    }
                    plain
                };
                if !is_plain_closure {
                    return None;
                }
                // A corrupt fid slot: let the generic path produce the exact
                // diagnostic it always produced.
                let fid = match fid_opt {
                    Some(f) => f,
                    None => return None,
                };
                if fid >= module.functions.len() {
                    return None;
                }
                (fid, env_opt)
            }
            _ => return None,
        };
        Some((fid, env))
    }

    fn collect_args(&mut self, args: &[Reg]) -> Result<Vec<Value>, String> {
        let mut v = self.reusable_guest_args.pop().unwrap_or_default();
        v.reserve(args.len());
        // Reads are pure; take one frame ref instead of resolving and
        // checking the top frame again for every argument.
        let f = self.frames.last().ok_or("empty frame stack")?;
        for &r in args {
            v.push(f.regs.get(r as usize)
                .map(crate::vm::ops_objects::clone_value)
                .ok_or_else(|| Self::reg_oob(r))?);
        }
        Ok(v)
    }

    /// Phase 2 opcode families: objects (§1.4), arrays (§1.5), strings, and
    /// the extended call/env ops (§1.6). Semantics live in the ops_* modules;
    /// this is register plumbing only.

    // -----------------------------------------------------------------------
    // Per-function saturating execution feedback (sidecar)
    // -----------------------------------------------------------------------

    /// Drop the whole feedback sidecar when the module arena changed identity.
    ///
    /// Same trigger, same reasoning as `ic_sync`: dynamic `eval`/`Function`
    /// merging and module loading install a brand-new `Rc<BytecodeModule>`, so
    /// a function index can name a different instruction stream and every
    /// cached counter is retracted rather than re-validated.
    #[inline]
    fn feedback_sync(&mut self, module: &BytecodeModule) {
        let id = module as *const BytecodeModule as usize;
        if self.feedback_mod != id {
            self.feedbacks.clear();
            self.feedback_mod = id;
            // The cached index belongs to the dropped table.
            self.feedback_key_fid = u32::MAX;
            self.feedback_idx = usize::MAX;
            self.fb_entry_key_fid = u32::MAX;
            self.fb_entry_idx = usize::MAX;
        }
    }

    /// Resolve (and cache) `fid`'s feedback sidecar: build it on first use,
    /// rebuild it when the structural fingerprint no longer describes the live
    /// function, and drop the whole table when the arena changed identity.
    ///
    /// Does NOT publish a memo — [`Self::feedback_resolve`] and
    /// [`Self::feedback_resolve_entry`] own the two independent memos.
    #[inline(never)]
    fn feedback_slot(&mut self, module: &BytecodeModule, fid: u32) -> Option<usize> {
        self.feedback_sync(module);
        let func = module.functions.get(fid as usize)?;
        if self.feedbacks.len() <= fid as usize {
            self.feedbacks.resize_with(fid as usize + 1, || None);
        }
        let stale = self
            .feedbacks
            .get(fid as usize)
            .and_then(|f| f.as_ref())
            .is_some_and(|fic| !fic.matches(func));
        let slot = self.feedbacks.get_mut(fid as usize)?;
        if slot.is_none() || stale {
            *slot = Some(Box::new(crate::vm::bytecode::FunctionFeedback::build(func)));
        }
        Some(fid as usize)
    }

    /// Publish a resolved slot in the backedge memo and answer it.
    ///
    /// The memo is published only after the table is settled, so the cached
    /// index can never name a slot that is about to be replaced.
    #[inline(never)]
    fn feedback_resolve(&mut self, module: &BytecodeModule, fid: u32) -> Option<usize> {
        let idx = self.feedback_slot(module, fid)?;
        self.feedback_key_fid = fid;
        self.feedback_key_mod = module as *const BytecodeModule as usize;
        self.feedback_idx = idx;
        Some(idx)
    }

    /// Publish a resolved slot in the ENTRY memo instead (same reasoning as
    /// [`Self::feedback_resolve`]; the memo is a different one so a call does
    /// not evict the caller's backedge entry).
    #[inline(never)]
    fn feedback_resolve_entry(&mut self, module: &BytecodeModule, fid: u32) -> Option<usize> {
        let idx = self.feedback_slot(module, fid)?;
        self.fb_entry_key_fid = fid;
        self.fb_entry_key_mod = module as *const BytecodeModule as usize;
        self.fb_entry_idx = idx;
        Some(idx)
    }

    /// Record one entry into function `fid`'s body.
    ///
    /// Called only from the single choke point every guest call passes through
    /// (`call_function_value`), so a loop that never calls anything pays
    /// nothing. Out of line, for the same reason as
    /// [`Self::feedback_note_backedge`].
    #[inline(never)]
    fn feedback_note_entry(&mut self, module: &BytecodeModule, fid: u32) {
        let id = module as *const BytecodeModule as usize;
        let idx = if self.fb_entry_key_fid == fid && self.fb_entry_key_mod == id {
            self.fb_entry_idx
        } else {
            let Some(i) = self.feedback_resolve_entry(module, fid) else {
                return;
            };
            i
        };
        if let Some(Some(fb)) = self.feedbacks.get_mut(idx) {
            fb.note_entry();
        }
    }

    // History: this helper used to be ONE `#[inline(never)]` body, on the
    // grounds that inlining the whole thing (including its out-of-line
    // `feedback_resolve` call and the spill code that call forces) measured
    // ~16 extra instructions per dispatched bytecode instruction on
    // richards-5k — far more than the counter costs. That reasoning applies
    // to the COLD half only. 2026-12-23: the body was split so the hot half
    // (two integer compares against the resident `(fid, arena)` key, the
    // backedge test, the saturating bump) is inlined and the cold half
    // (`feedback_resolve`) stays `#[inline(never)]`. Call sites and the
    // `feedback_on` guard are unchanged.
    /// Record one taken branch into the per-function feedback sidecar.
    ///
    /// Advisory bookkeeping only: nothing in the interpreter's *answers*
    /// depends on it, so the split below is a pure hot/cold scheduling
    /// decision and cannot change behaviour. The three callers are the
    /// hottest instructions in a scalar loop (`Jmp`/`LoopPoll`, `Jcc`, and
    /// the fused `Not; Jcc`), so the whole hot path — two integer compares
    /// against the resident `(fid, arena)` key, the backedge test and the
    /// counter bump — is emitted in line, and only the cold re-resolution
    /// (`feedback_resolve`, an out-of-line fingerprint walk) stays a call.
    #[inline]
    fn feedback_note_backedge(
        &mut self,
        module: &BytecodeModule,
        fid: u32,
        from: u32,
        target: u32,
    ) {
        let id = module as *const BytecodeModule as usize;
        if self.feedback_key_fid != fid || self.feedback_key_mod != id {
            return self.feedback_note_backedge_cold(module, fid, from, target);
        }
        // Same guard pair and the same saturating bump the canonical body
        // runs, with the already-resolved index.
        if target <= from {
            if let Some(Some(fb)) = self.feedbacks.get_mut(self.feedback_idx) {
                if fb.is_loop_header(target) {
                    fb.note_backedge(target);
                }
            }
        }
    }

    /// Cold half of [`Self::feedback_note_backedge`]: resolve (and cache)
    /// the sidecar for a `(module, fid)` pair the fast path has not seen.
    #[inline(never)]
    fn feedback_note_backedge_cold(
        &mut self,
        module: &BytecodeModule,
        fid: u32,
        from: u32,
        target: u32,
    ) {
        // Cold: resolve (and cache) the sidecar. Out of line, so the spill
        // code around it never sits on the hot path.
        let Some(idx) = self.feedback_resolve(module, fid) else {
            return;
        };
        if target <= from {
            if let Some(Some(fb)) = self.feedbacks.get_mut(idx) {
                // A backedge CLOSES a cycle: the branch must go to a block at or
                // before its own. Without that test, the initial jump INTO a loop
                // header counts as a backedge too, and every loop reads one
                // iteration hot.
                if fb.is_loop_header(target) {
                    fb.note_backedge(target);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Per-bytecode-site own-DATA inline cache (sidecar, O(1) flat-PC index)
    // -----------------------------------------------------------------------

    /// Drop the whole sidecar when the module arena changed identity.
    ///
    /// Dynamic `eval`/`Function` merge freshly compiled functions into the
    /// arena and module loading replaces it outright; either way every cached
    /// (owner, shape, key) → slot fact is retracted rather than re-validated,
    /// because a function index can name a different instruction stream.
    #[inline]
    fn ic_sync(&mut self, module: &BytecodeModule) {
        let id = module as *const BytecodeModule as usize;
        if self.ic_sites_mod != id {
            self.ic_sites.clear();
            self.ic_sites_mod = id;
        }
    }

    /// The site index of the property site at `pc` in function `fid`, building
    /// the function's sidecar on first use.
    ///
    /// Returns `None` when `pc` is not an IC-eligible site, the function is
    /// out of range, or its sidecar no longer matches the live function.
    #[inline]
    fn ic_site_index(&mut self, module: &BytecodeModule, fid: u32, pc: Pc) -> Option<usize> {
        self.ic_sync(module);
        let func = module.functions.get(fid as usize)?;
        if self.ic_sites.len() <= fid as usize {
            self.ic_sites.resize_with(fid as usize + 1, || None);
        }
        let slot = self.ic_sites.get_mut(fid as usize)?.get_or_insert_with(|| {
            Box::new(FunctionIc::build(func))
        });
        if !slot.matches(func) {
            *slot = Box::new(FunctionIc::build(func));
        }
        slot.table.site_of(pc).map(|s| s as usize)
    }

    /// The receiver object in register `obj_reg` of the top frame, if it is one.
    #[inline]
    fn ic_receiver(&self, obj_reg: Reg) -> Option<ObjectRef> {
        match self.frames.last().and_then(|f| f.regs.get(obj_reg as usize)) {
            Some(Value::Object(o)) => Some(*o),
            _ => None,
        }
    }

    /// Ensure function `fid`'s IC sidecar exists and still describes the live
    /// function.
    ///
    /// Nearly free in the steady state — one pointer compare, one bounds
    /// check, one `Option` test and two integer compares — and it never hands
    /// back a borrow, so the caller's own borrows of the frame and the heap
    /// stay independent of it.
    #[inline]
    fn ic_ensure(&mut self, module: &BytecodeModule, fid: u32) {
        self.ic_sync(module);
        let Some(func) = module.functions.get(fid as usize) else {
            return;
        };
        if self.ic_sites.len() <= fid as usize {
            self.ic_sites.resize_with(fid as usize + 1, || None);
        }
        let Some(slot) = self.ic_sites.get_mut(fid as usize) else {
            return;
        };
        if slot.as_ref().is_none_or(|fic| !fic.matches(func)) {
            *slot = Some(Box::new(FunctionIc::build(func)));
        }
    }

    /// Is `o` an **environment record** — the object whose own data fields
    /// *are* the bindings of a scope?
    ///
    /// This is the one authoritative answer in the VM. `ops_calls::env_is_record`
    /// answers it by the record's leading marker, and its global arm requires
    /// that marker to be `«this»` **and** the object to be `global_env`. That
    /// arm can never fire for the primary global record: `init_standard_builtins`
    /// seeds the builtins into the record *before* the lowerer's `«this»` seed
    /// (`semantic_to_bytecode.rs:3575`), so the record's first field is a
    /// builtin `Function` (measured: `JX_ENV_STORE_PROBE=1` prints
    /// `obj=0 … first=Some("Function")`). Every compiler-built *lexical* record
    /// is `«outer»`-first by construction (`new_env_object`), so the global
    /// record is the only record `env_is_record` misses — and every consumer
    /// that needs it has had to add `|| global_env == o` by hand.
    ///
    /// The authoritative test for the global record is therefore object
    /// **identity** with `global_env`: the object the program entry's prologue
    /// installs (`Instr::NewObject` + `Instr::SetGlobalEnv`,
    /// `semantic_to_bytecode.rs:3573–3574`). That is the only emission site of
    /// `SetGlobalEnv` in the crate, and `eval`/`Function` bodies never execute
    /// it — `vm::eval::compile_source` wraps the source as a function and points
    /// the module entry at that function, so the `<main>` prologue in the eval
    /// module is never run (verified: a global declared by a mid-loop `eval`
    /// lands in the *same* record — §3.1 of the lane's STATUS). Asking identity
    /// first makes the predicate true for the object it names without widening
    /// it to anything else.
    ///
    /// (Invariant this relies on: `SetGlobalEnv` must not run a second time in a
    /// live realm. If it ever did, `global_env` would name a fresh object and
    /// this test would simply stop matching the original record — a *miss*, i.e.
    /// the pre-existing conservative behaviour, never a wrong answer.)
    ///
    /// It can never admit an ordinary object that merely carries a `Function`
    /// (or any other) first field: no guest-created object is ever `global_env`,
    /// and a marker-first field alone is still not enough — a record must be
    /// `«outer»`-first, or `«this»`-first *and* `global_env`.
    ///
    /// Consumers must still decide *what they need*: a lane that must serve the
    /// global record (the store floor, the site-IC learn admission, the native
    /// binding chain) wants this predicate; a lane whose global semantics differ
    /// from a lexical record's (`ops_calls::env_plain_bind`'s
    /// `SetMutableBinding`) must keep excluding the global explicitly rather
    /// than widening on this answer.
    #[inline]
    pub(crate) fn env_record(
        &self, o: ObjectRef, shape: &crate::runtime::value::Shape,
    ) -> bool {
        matches!(self.global_env, Some(Value::Object(g)) if g == o)
            || self.env_is_record(o, shape)
    }

    /// Read a binding in the current plain declarative record. A refusal
    /// leaves the full dynamic resolver responsible for all observable cases.
    #[inline]
    pub(crate) fn vm_plain_lexical_head(&self, name: Reg) -> Option<Value> {
        let f = self.frames.last()?;
        let Value::String(key) = f.regs.get(name as usize)? else { return None };
        if key.starts_with('«') || self.has_linked_module_envs() {
            return None;
        }
        let Some(Value::Object(o)) = f.env.as_ref() else { return None };
        // The global record has its own read lane (`tier1_plain_env_read` /
        // the global slot IC) and its own `this`/`delete` semantics, so this
        // lexical-record lane keeps excluding it by identity — the exclusion is
        // about *which lane* serves the binding, not about record-ness.
        if matches!(self.global_env.as_ref(), Some(Value::Object(g)) if g == o) {
            return None;
        }
        let h = crate::vm::helpers::heap_get(&self.heap, *o).ok()?;
        let shape = self.heap.get_shape(h.shape_id)?;
        // The slot scan runs BEFORE the per-object probes below: a name this
        // record does not own is a miss on either order, and in a hot loop
        // most reads miss here (the binding lives in an outer record), so the
        // record-ness, backing-store and mapped-arguments probes are only
        // worth paying once a candidate slot exists. No predicate moved, so
        // the set of reads that answer is unchanged.
        let slot = if shape.field_names.len() <= 8 {
            let mut found = None;
            for (i, field) in shape.field_names.iter().enumerate() {
                if field == "«with»" {
                    return None;
                }
                if found.is_none() && crate::vm::ops_objects::inline_str_eq(field, key) {
                    found = Some(i);
                }
            }
            found?
        } else {
            if crate::vm::ops_objects::cached_own_field_slot(&self.heap, shape, "«with»").is_some() {
                return None;
            }
            crate::vm::ops_objects::cached_own_field_slot(&self.heap, shape, key)?
        };
        if h.flags != 0 || shape.flags != 0
            || !(shape.name == "Object" || shape.name.starts_with("shape+"))
            || !self.env_record(*o, shape)
            || self.buffers.get(o.0).is_some()
            || self.heap.arguments_map(*o).is_some()
        {
            return None;
        }
        let value = h.fields.get(slot)?;
        if matches!(value, Value::TdzSentinel) {
            return None;
        }
        Some(crate::vm::ops_objects::clone_value(value))
    }

    /// Bytecode-site key for the environment-binding cache.
    #[inline]
    fn env_bind_key(fid: u32, pc: Pc) -> u64 {
        ((fid as u64 + 1) << 32) | ((pc.block as u64) << 16) | (pc.offset as u64 + 1)
    }

    #[inline]
    fn env_bind_index(key: u64) -> usize {
        ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 55) as usize) & (ENV_BIND_SITES - 1)
    }

    /// The live fact for this site, if it belongs to this heap.
    #[inline]
    fn env_bind_site(&self, key: u64) -> Option<EnvBindSite> {
        if !env_bind_ic_enabled() {
            return None;
        }
        let e = *self.env_bind_sites.get(Self::env_bind_index(key))?;
        (e.key == key && !e.dead && e.owner == self.heap.owner_id()).then_some(e)
    }

    /// True once this site holds a fact or a cached refusal.
    #[inline]
    fn env_bind_touched(&self, key: u64) -> bool {
        match self.env_bind_sites.get(Self::env_bind_index(key)) {
            Some(e) => e.key == key && e.owner == self.heap.owner_id(),
            None => false,
        }
    }

    /// The environment head the canonical walk starts from, as an object index.
    ///
    /// `None` for a non-object head, an empty frame stack, and the multi-realm
    /// case whose global depends on the running guest realm — the canonical
    /// walk resolves that per call and this lane fails closed.
    #[inline]
    fn env_bind_head(&self) -> Option<ObjectRef> {
        let f = self.frames.last()?;
        if let Some(Value::Object(o)) = f.env.as_ref() {
            return Some(*o);
        }
        if f.env.is_some() || self.realms.len() > 1 {
            return None;
        }
        match self.global_env.as_ref()? {
            Value::Object(o) => Some(*o),
            _ => None,
        }
    }

    /// Answer a `GetEnv`/`GetEnvStrict` of `name` from the learned site fact.
    ///
    /// The fact can only answer while the frame's environment head record has
    /// the learned shape: the walk resolves a name at the FIRST record that
    /// owns it, so a `with` wrapper (a different shape) or a linked module
    /// alias earlier in the chain keeps the canonical walk in charge. A TDZ
    /// slot, a deleted binding (a shape change) and every accessor (ruled out
    /// when the fact was learned, and a permanent property of that immutable
    /// shape) decline to `None`.
    fn env_bind_read(&self, key: u64, name: &str) -> Option<Value> {
        let e = self.env_bind_site(key)?;
        if self.has_linked_module_envs() {
            return None;
        }
        let head = self.env_bind_head()?;
        if head.0 >= self.heap.object_count() {
            return None;
        }
        let h = self.heap.get(head);
        if h.shape_id != e.shape {
            return None;
        }
        if self
            .heap
            .get_shape(e.shape)?
            .field_names
            .get(e.slot as usize)
            .map(String::as_str)
            != Some(name)
        {
            return None;
        }
        let v = h.fields.get(e.slot as usize)?;
        if matches!(v, Value::TdzSentinel) {
            return None;
        }
        Some(crate::vm::ops_objects::clone_value(v))
    }

    /// [`Self::env_bind_read`] with the name taken from a register.
    #[inline]
    fn env_bind_read_reg(&self, key: u64, name_reg: Reg) -> Option<Value> {
        if !env_bind_ic_enabled() {
            return None;
        }
        let n = match self.frames.last().and_then(|f| f.regs.get(name_reg as usize)) {
            Some(Value::String(n)) => n.as_str(),
            _ => return None,
        };
        self.env_bind_read(key, n)
    }

    /// Store `val` into a `SetEnvRef` binding from the learned site fact.
    ///
    /// True only when SetMutableBinding on that record performs exactly this
    /// in-place data store: the record has the learned immutable shape (so the
    /// binding slot, the absence of an accessor and of the `«const»`/`«fnro»`
    /// companions are all still true), the slot still holds a non-TDZ value,
    /// and no non-writable descriptor row exists.
    fn env_bind_store(&mut self, key: u64, o: ObjectRef, name: &str, val: &Value) -> bool {
        let e = match self.env_bind_site(key) {
            Some(e) if e.storable => e,
            _ => return false,
        };
        if o.0 >= self.heap.object_count() {
            return false;
        }
        {
            let h = self.heap.get(o);
            if h.shape_id != e.shape {
                return false;
            }
            match h.fields.get(e.slot as usize) {
                None | Some(Value::TdzSentinel) => return false,
                _ => {}
            }
        }
        match self.heap.get_shape(e.shape) {
            Some(shape)
                if shape.field_names.get(e.slot as usize).map(String::as_str) == Some(name) => {}
            _ => return false,
        }
        if self
            .property_attrs
            .get(&crate::vm::fast_hash::attr_key(o.0, name))
            .is_some_and(|a| !a.0)
        {
            return false;
        }
        let v = val.clone();
        match crate::vm::helpers::heap_get_mut(&mut self.heap, o) {
            Ok(h) => match h.fields.get_mut(e.slot as usize) {
                Some(slot) => {
                    *slot = v;
                    true
                }
                None => false,
            },
            Err(_) => false,
        }
    }

    /// Learn — or permanently refuse — the environment-binding fact of a site.
    ///
    /// `require_head` is the read form: the fact may only answer for the
    /// frame's environment head record, so only the head may be learned. The
    /// store form writes the record `SetEnvRef` carries in a register and
    /// needs no head constraint. A refusal is cached as a dead entry: learning
    /// inspects marker companions with an allocating key, and a site that can
    /// never keep a fact must not pay that on every execution.
    fn env_bind_learn(
        &mut self,
        key: u64,
        o: ObjectRef,
        name: &str,
        storable: bool,
        require_head: bool,
    ) {
        if !env_bind_ic_enabled() || self.has_linked_module_envs() {
            return;
        }
        if self.env_bind_touched(key) {
            return;
        }
        let fact = self.env_bind_admit(key, o, name, storable, require_head);
        let idx = Self::env_bind_index(key);
        let owner = self.heap.owner_id();
        self.env_bind_sites[idx] = fact.unwrap_or(EnvBindSite {
            key,
            owner,
            shape: u32::MAX,
            slot: 0,
            storable: false,
            dead: true,
        });
    }

    /// Learn the read fact of a `GetEnv`/`GetEnvStrict` site from the register
    /// that holds its name, charging the admission once per site.
    fn env_bind_learn_reg(&mut self, key: u64, name_reg: Reg) {
        if !env_bind_ic_enabled() || self.env_bind_touched(key) {
            return;
        }
        let name = match self.frames.last().and_then(|f| f.regs.get(name_reg as usize)) {
            Some(Value::String(n)) => n.as_str().to_owned(),
            _ => return,
        };
        let head = match self.env_bind_head() {
            Some(o) => o,
            None => return,
        };
        self.env_bind_learn(key, head, &name, false, true);
    }

    /// The admission a learned fact must satisfy, or `None`.
    ///
    /// Everything here is a property of the record's IMMUTABLE shape (or of a
    /// descriptor row that the hit path re-checks), so a learned fact stays
    /// true for as long as its shape id matches: the record is a plain
    /// environment record (`«outer»`-first, or the live global record), has no
    /// `with` wrapper marker, no own accessor for the name, a live non-TDZ own
    /// data slot, and — for the store form — no `«const»`/`«fnro»` companion
    /// and no non-writable descriptor.
    fn env_bind_admit(
        &self,
        key: u64,
        o: ObjectRef,
        name: &str,
        storable: bool,
        require_head: bool,
    ) -> Option<EnvBindSite> {
        if name.is_empty()
            || name.starts_with('«')
            || name.contains(crate::vm::helpers::PROP_KEY_ESCAPE)
            || o.0 >= self.heap.object_count()
        {
            return None;
        }
        // A mapped `arguments` record answers its indices through the parameter
        // bindings, not through the field; the store floor excludes it too.
        if self.heap.arguments_map(o).is_some() {
            return None;
        }
        if require_head && self.env_bind_head() != Some(o) {
            return None;
        }
        let h = self.heap.get(o);
        if h.flags & crate::runtime::object::PROXY_INSTANCE != 0 {
            return None;
        }
        let shape = self.heap.get_shape(h.shape_id)?;
        if shape.flags != 0 || !self.env_record(o, shape) {
            return None;
        }
        if crate::vm::ops_objects::cached_own_field_slot(&self.heap, shape, "«with»").is_some() {
            return None;
        }
        if crate::vm::ops_objects::shape_has_accessor_marker(&self.heap, shape, name) {
            return None;
        }
        let slot = crate::vm::ops_objects::cached_own_field_slot(&self.heap, shape, name)?;
        if matches!(h.fields.get(slot), None | Some(Value::TdzSentinel)) {
            return None;
        }
        if storable {
            if shape.field_slot(&format!("«const»{name}")).is_some() {
                return None;
            }
            if shape.field_slot(&format!("«fnro»{name}")).is_some() {
                return None;
            }
            if self
                .property_attrs
                .get(&crate::vm::fast_hash::attr_key(o.0, name))
                .is_some_and(|a| !a.0)
            {
                return None;
            }
        }
        Some(EnvBindSite {
            key,
            owner: self.heap.owner_id(),
            shape: h.shape_id,
            slot: slot as u32,
            storable,
            dead: false,
        })
    }

    /// Per-bytecode-site own-DATA load fast lane for `GetPropConst`.
    ///
    /// Returns `Some(value)` only when a cached entry's full guard triple
    /// `(heap owner, immutable shape id, exact key)` matches AND the per-object
    /// predicates a shape cannot prove still hold. Every other outcome is
    /// `None`, and the caller runs the unchanged generic lane
    /// (`try_fast_ordinary_own_load_name` → prototype walk / accessor /
    /// Proxy), so there is no behavioural delta by construction.
    ///
    /// Only POSITIVE own-data slots are ever cached: an absent own field is
    /// never recorded, so a prototype or accessor answer can never be
    /// short-circuited (negative own-miss semantics preserved; no negative
    /// prototype caching anywhere).
    fn ic_fast_own_load(
        &mut self, module: &BytecodeModule, fid: u32, pc: Pc, obj_reg: Reg, key: &str,
    ) -> Option<Value> {
        if !self.ic_site_ic_on {
            return None;
        }
        // `ic_site_index` builds AND fingerprint-validates the sidecar, so the
        // shared core below reads it without resolving it a second time.
        let site = self.ic_site_index(module, fid, pc)?;
        self.ic_own_load_core(fid, pc, site, obj_reg, key)
    }

    /// [`Self::ic_fast_own_load`] with the site index already resolved.
    ///
    /// The predecoded epoch takes this form: it reads the site index straight
    /// out of the parallel map the decode carries, so a property access no
    /// longer re-walks the function's blocks to find its own site. The sidecar
    /// is still built and fingerprint-validated here, exactly as
    /// `ic_site_index` does it, so a stale sidecar is still impossible.
    ///
    /// A retired site is honoured through the slot's terminal state (the probe
    /// answers `None` and every learn is refused) rather than through the site
    /// index, which is what keeps retirement exact when the index is
    /// precomputed instead of resolved per access.
    fn ic_fast_own_load_site(
        &mut self, fid: u32, pc: Pc, site: usize, obj_reg: Reg, key: &str,
    ) -> Option<Value> {
        if !self.ic_site_ic_on {
            return None;
        }
        self.ic_own_load_core(fid, pc, site, obj_reg, key)
    }

    /// The shared own-DATA load probe. The caller has already built and
    /// fingerprint-validated `fid`'s sidecar, so this reads it directly.
    ///
    /// A retired site needs no special case here: its slot is terminal, so
    /// `lookup` answers `None`, `can_learn`/`learn` refuse, and
    /// `note_fruitless_miss` is a no-op — the generic lane runs unchanged,
    /// which is exactly what the pre-sidecar early exit achieved.
    ///
    /// ## Why the hit guard no longer probes the two per-object side tables
    ///
    /// `BufferTable` (typed-array / ArrayBuffer backing stores) and
    /// `Heap::arguments_maps` (mapped arguments) are keyed by *object id*, so a
    /// shape id alone cannot prove them absent — they used to be hash-probed on
    /// every hit. The guard is instead the cached entry itself:
    ///
    /// * An entry can only exist because [`Self::ic_learn_own_load`] (or
    ///   [`Self::ic_learn_own_store`]) admitted its `shape_id`, and both
    ///   admissions require `shape.flags == 0`, an ordinary name
    ///   (`"Object"` / `"shape+*"`) and a first field that is not an engine
    ///   `«…»` marker. No other code writes a site slot.
    /// * Shape descriptors are interned and immutable, and `next_shape_id` is
    ///   monotone (`checked_add`, never reissued), so `entry.shape_id` naming an
    ///   admitted shape is a permanent property of that id — `lookup` matching
    ///   the receiver's `shape_id` therefore re-proves it on every hit.
    /// * For such a shape no object can be registered in either table:
    ///   `BufferTable` entries are installed only for objects whose shape was
    ///   *created* with the exotic's name (`"ArrayBuffer"`,
    ///   `"SharedArrayBuffer"`, a TypedArray constructor, `"DataView"`) — a
    ///   TypedArray *view* is not in the table at all, and `rekey` in
    ///   `adopt_builtin_instance` copies the *source* shape onto its target, so
    ///   a rekeyed object stays non-ordinary; and `arguments_maps` entries are
    ///   installed only by `vm_make_arguments`, whose `"Arguments"` name every
    ///   rename path preserves (add and delete keep the brand, and the one
    ///   unconditional rename in `materialize_index_object` runs only for
    ///   `«idx:N»` shapes).
    ///
    /// This is the same admission the correctness floor
    /// (`ops_objects::try_fast_ordinary_own_load_name`) already applies when it
    /// answers an ordinary-shaped own load without consulting either table, so
    /// the fast path can only return the value that floor returns. Every
    /// receiver that is not provably plain — a typed array, a mapped
    /// `arguments`, a Proxy, a string exotic, a namespace — misses the entry
    /// and runs the unchanged generic lane, which keeps the original probes.
    #[inline]
    fn ic_own_load_core(
        &mut self, fid: u32, pc: Pc, site: usize, obj_reg: Reg, key: &str,
    ) -> Option<Value> {
        let owner = self.heap.owner_id();
        let o = self.ic_receiver(obj_reg)?;

        // Phase A + B — ONE heap resolution serves the shape guard and the
        // direct-offset terminal. A cached entry is used only when its full
        // guard triple `(heap owner, immutable shape id, exact key)` matches
        // AND the receiver is not a Proxy instance. The two per-object side
        // tables are no longer probed here: the entry's own provenance proves
        // the shape ordinary (see this method's docs). Every other outcome
        // falls through to the unchanged generic lane, which keeps both
        // probes.
        let hit: Option<Value> = match crate::vm::helpers::heap_get(&self.heap, o) {
            Ok(h) => {
                let entry = self
                    .ic_sites
                    .get(fid as usize)
                    .and_then(|f| f.as_ref())
                    .and_then(|fic| fic.slots.get(site))
                    .and_then(|slot| slot.lookup(owner, h.shape_id, key));
                match entry {
                    Some(e) if h.flags & crate::runtime::object::PROXY_INSTANCE == 0 => {
                        // The field stays live in the object, so the load must
                        // copy; `clone_value` keeps the copy inline.
                        h.fields
                            .get(e.slot as usize)
                            .map(crate::vm::ops_objects::clone_value)
                    }
                    _ => None,
                }
            }
            Err(_) => None,
        };
        if let Some(v) = hit {
            if self.ic_stats_on {
                self.ic_site_hits += 1;
            }
            return Some(v);
        }
        if self.ic_stats_on {
            self.ic_site_misses += 1;
        }

        // Phase C — miss: the existing guarded lane answers the value, and the
        // site learns the (owner, shape, key) → slot fact it just proved. The
        // derivation is paid ONLY when the site would keep the fact, so a
        // megamorphic or already-full site costs one guard compare and then
        // runs the generic lane unchanged.
        //
        // A generic lane that answers "no own data field here" is itself a
        // fruitless probe: the site records it so it can retire, instead of
        // probing forever for a property this fast path can never serve.
        let value = match self.try_fast_ordinary_own_load_name(o, key) {
            Some(v) => v,
            None => {
                self.ic_note_fruitless(fid, site, pc);
                return None;
            }
        };
        if !self.ic_learn_own_load(fid, site, pc, o, key) {
            self.ic_note_fruitless(fid, site, pc);
        }
        Some(value)
    }

    /// Learn the (owner, shape, key) → slot fact the generic load lane just
    /// proved. Returns true when the site accepted it.
    ///
    /// The derivation is paid only when the site would keep the fact, so a
    /// megamorphic or already-full site never pays it.
    fn ic_learn_own_load(
        &mut self, fid: u32, site: usize, pc: Pc, o: ObjectRef, key: &str,
    ) -> bool {
        let owner = self.heap.owner_id();
        let plan: Option<(u32, usize)> = {
            let fic = match self.ic_sites.get(fid as usize).and_then(|f| f.as_ref()) {
                Some(f) => f,
                None => return false,
            };
            let slot = match fic.slots.get(site) {
                Some(s) => s,
                None => return false,
            };
            let h = match crate::vm::helpers::heap_get(&self.heap, o) {
                Ok(h) => h,
                Err(_) => return false,
            };
            if !slot.can_learn(owner, h.shape_id) {
                return false;
            }
            let shape = match self.heap.get_shape(h.shape_id) {
                Some(s) => s,
                None => return false,
            };
            // Admission the fast path assumes but the generic lane does not: an
            // ordinary `Object`/`shape+*` shape whose FIRST field is not an
            // engine marker. A marker first field means the environment-record
            // predicate is per-object (the `«this»` global-env case), so
            // eligibility is not shape-determined and the site must stay on
            // the generic lane.
            if shape.flags != 0
                || !(shape.name == "Object" || shape.name.starts_with("shape+"))
                || shape.field_names.first().is_some_and(|f| f.starts_with('«'))
            {
                return false;
            }
            match crate::vm::ops_objects::cached_own_field_slot(&self.heap, shape, key) {
                Some(slot_idx) => Some((h.shape_id, slot_idx)),
                None => return false,
            }
        };
        match plan {
            Some((shape_id, slot_idx)) => {
                let entry =
                    crate::ic::vm_ic::OwnDataSiteEntry::new(owner, shape_id, slot_idx, key);
                let ok = match self.ic_sites.get_mut(fid as usize).and_then(|f| f.as_mut()) {
                    Some(fic) => match fic.slots.get_mut(site) {
                        Some(s) => s.learn_for_key(entry, key),
                        None => false,
                    },
                    None => false,
                };
                ok
            }
            None => false,
        }
    }

    /// Record a probe that neither hit nor learned; retire the site when it
    /// has proved it can never serve the fast path.
    fn ic_note_fruitless(&mut self, fid: u32, site: usize, pc: Pc) {
        let retire = match self.ic_sites.get_mut(fid as usize).and_then(|f| f.as_mut()) {
            Some(fic) => match fic.slots.get_mut(site) {
                Some(s) => s.note_fruitless_miss(),
                None => false,
            },
            None => false,
        };
        if retire {
            if let Some(fic) = self.ic_sites.get_mut(fid as usize).and_then(|f| f.as_mut()) {
                fic.retire_site(pc);
            }
        }
    }

    /// Per-bytecode-site own-DATA store fast lane for `SetPropConst`.
    ///
    /// Same guard contract as [`Self::ic_fast_own_load`]: the cached entry's
    /// `(heap owner, immutable shape id, exact key)` triple must match, and the
    /// per-object predicates (Proxy/array header, ArrayBuffer sidecar, mapped
    /// arguments, array named properties, non-writable descriptor attrs) are
    /// re-checked on every access. Any failure returns `None` and the caller
    /// runs the unchanged generic `[[Set]]` lane.
    ///
    /// Returns `Some(slot)` — the caller performs the store and writes
    /// `Bool(true)` to `dst`, exactly as the existing fast lane does.
    fn ic_fast_own_store(
        &mut self, module: &BytecodeModule, fid: u32, pc: Pc, obj_reg: Reg,
        val_reg: Reg, key: &str,
    ) -> Result<bool, String> {
        if !self.ic_site_ic_on {
            return Ok(false);
        }
        let Some(site) = self.ic_site_index(module, fid, pc) else {
            return Ok(false);
        };
        self.ic_own_store_core(fid, pc, site, obj_reg, val_reg, key)
    }

    /// The decoded form already has the bytecode site index.
    fn ic_fast_own_store_site(
        &mut self, fid: u32, pc: Pc, site: usize, obj_reg: Reg,
        val_reg: Reg, key: &str,
    ) -> Result<bool, String> {
        if !self.ic_site_ic_on {
            return Ok(false);
        }
        self.ic_own_store_core(fid, pc, site, obj_reg, val_reg, key)
    }

    /// Guard and update a cached own data slot with one checked heap borrow.
    /// The miss path retains the ordinary semantic admission checks.
    #[inline]
    fn ic_own_store_core(
        &mut self, fid: u32, pc: Pc, site: usize, obj_reg: Reg, val_reg: Reg, key: &str,
    ) -> Result<bool, String> {
        if key.contains(crate::vm::helpers::PROP_KEY_ESCAPE) {
            return Ok(false);
        }
        let Some(o) = self.ic_receiver(obj_reg) else { return Ok(false) };
        let owner = self.heap.owner_id();
        // These tables can carry per-object behavior even when the shape matches.
        // A named-property flag conservatively sends the whole object to the
        // ordinary path, where the individual key is checked.
        if self.buffers.get(o.0).is_none() && self.heap.arguments_map(o).is_none() {
            if let Ok(h) = crate::vm::helpers::heap_get_mut(&mut self.heap, o) {
                let entry = self.ic_sites.get(fid as usize)
                    .and_then(|f| f.as_ref())
                    .and_then(|f| f.slots.get(site))
                    .and_then(|slot| slot.lookup(owner, h.shape_id, key));
                if let Some(e) = entry {
                    let slot = e.slot as usize;
                    if h.flags & (crate::runtime::object::PROXY_INSTANCE
                        | crate::vm::helpers::FLAG_ARRAY
                        | crate::runtime::object::ARRAY_NAMED_PROPERTIES) == 0
                        && h.fields.get(slot).is_some()
                        && self.property_attrs
                            .get(&crate::vm::fast_hash::attr_key(o.0, key))
                            .is_none_or(|a| a.0)
                    {
                        // The stored value's register stays live, so this read
                        // copies; `clone_value` keeps the copy inline.
                        let value = self.frames.last().ok_or("empty frame stack")?
                            .regs.get(val_reg as usize)
                            .map(crate::vm::ops_objects::clone_value)
                            .ok_or_else(|| Self::reg_oob(val_reg))?;
                        h.fields[slot] = value;
                        if self.ic_stats_on {
                            self.ic_site_hits += 1;
                        }
                        crate::vm::ops_objects::property_ic_direct_store();
                        return Ok(true);
                    }
                }
            }
        }
        if self.ic_stats_on {
            self.ic_site_misses += 1;
        }
        let Some(slot) = self.vm_fast_ordinary_own_store_slot(o, key) else {
            self.ic_note_fruitless(fid, site, pc);
            return Ok(false);
        };
        if !self.ic_learn_own_store(fid, site, o, key) {
            self.ic_note_fruitless(fid, site, pc);
        }
        let value = self.get_reg(val_reg)?;
        crate::vm::helpers::heap_get_mut(&mut self.heap, o)?.fields[slot] = value;
        crate::vm::ops_objects::property_ic_direct_store();
        Ok(true)
    }

    /// Learn the (owner, shape, key) → slot fact the generic store lane just
    /// proved. Returns true when the site accepted it.
    fn ic_learn_own_store(&mut self, fid: u32, site: usize, o: ObjectRef, key: &str) -> bool {
        let owner = self.heap.owner_id();
        let plan: Option<(u32, usize)> = {
            let fic = match self.ic_sites.get(fid as usize).and_then(|f| f.as_ref()) {
                Some(f) => f,
                None => return false,
            };
            let slot = match fic.slots.get(site) {
                Some(s) => s,
                None => return false,
            };
            let h = match crate::vm::helpers::heap_get(&self.heap, o) {
                Ok(h) => h,
                Err(_) => return false,
            };
            if !slot.can_learn(owner, h.shape_id) {
                return false;
            }
            let shape = match self.heap.get_shape(h.shape_id) {
                Some(s) => s,
                None => return false,
            };
            // The learn admission must be **exactly** the one the store floor
            // (`ops_classes::vm_fast_ordinary_own_store_slot`) applies, or the
            // site can never keep a fact the floor just proved and retires
            // after `FRUITLESS_MISS_LIMIT` fruitless probes instead of
            // learning. Two clauses of that floor are mirrored here:
            //
            //  * an environment record is admitted even though its first field
            //    is an engine marker (`«this»` for the global record, `«outer»`
            //    for a lexical one). `Interpreter::env_record` is the one
            //    authoritative test — identity with the live `global_env`
            //    first, because the primary global record's first field is a
            //    seeded builtin `Function`, not `«this»`;
            //  * a **delete-derived** resting descriptor (`shape-…`, which is
            //    what the engine's own park holder delete leaves on the global
            //    record, `backend::baseline::PLAIN_SHAPE_NAME`) is an ordinary
            //    shape and is admitted for a live environment record only.
            //
            // Both are name/marker filters, not new semantics: the slot still
            // comes from the immutable shape's own field list, and the hit
            // path re-guards the exact shape id, the object flags, the
            // per-object descriptor and both side tables on every store.
            let name_ok = shape.name == "Object" || shape.name.starts_with("shape+");
            let marker_first =
                shape.field_names.first().is_some_and(|f| f.starts_with('«'));
            let live_env = (!name_ok || marker_first) && self.env_record(o, shape);
            let resting_env = !name_ok && live_env && shape.name.starts_with("shape-");
            if shape.flags != 0
                || !(name_ok || resting_env)
                || (!live_env && marker_first)
            {
                return false;
            }
            match crate::vm::ops_objects::cached_own_field_slot(&self.heap, shape, key) {
                Some(s) => Some((h.shape_id, s)),
                None => return false,
            }
        };
        match plan {
            Some((shape_id, s)) => {
                let entry = crate::ic::vm_ic::OwnDataSiteEntry::new(owner, shape_id, s, key);
                match self.ic_sites.get_mut(fid as usize).and_then(|f| f.as_mut()) {
                    Some(fic) => match fic.slots.get_mut(site) {
                        Some(slot) => slot.learn_for_key(entry, key),
                        None => false,
                    },
                    None => false,
                }
            }
            None => false,
        }
    }

    /// Shared generic [[Get]] dispatch for `GetProp` and `GetPropConst`.
    /// Both feed the already-resolved receiver `o` and key `k` here, so the
    /// Proxy check, string-receiver canonical-index normalization, prototype
    /// walk, accessor dispatch and ICs are byte-for-byte identical regardless
    /// of whether the key came from a register or the constant pool.
    fn get_prop_dispatch(
        &mut self, module: &BytecodeModule, dst: Reg, o: Value, k: Value, pc: Pc,
    ) -> Result<(), String> {
        if self.vm_is_proxy(&o){
            let strict=self.cur_strict();
            let outcome=self.vm_proxy_opcode(module,"Reflect.get",vec![o,k],strict)?;
            match outcome{
                crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{
                    self.set_reg_step(dst,v, pc)?;
                }
                crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
            }
            return Ok(());
        }

        // Intrinsic-static fast lane: the own DATA properties of a native
        // function/namespace value (`Number.isInteger`, `Date.now`,
        // `Array.isArray`, …) live in a canonical heap sidecar, and the
        // general read of one of them re-formats the intrinsic @@species key,
        // probes two maps and materializes a `PropertyDescriptor` object just
        // to test ownership before walking the sidecar. `builtin_static_own_data`
        // asks the exact query both canonical entry points start with and
        // answers only its hit; every other shape (accessor, expando, patched,
        // deleted, Proxy, non-BuiltinMethod) declines to the unchanged path
        // below.
        if let Some(v) = self.builtin_static_own_data(&o, &k) {
            self.set_reg_step(dst, v, pc)?;
            return Ok(());
        }

        // Dense element read (`array[index]`, which the lowerer emits as
        // `GetProp`, not `GetElem`). The generic walk reaches the very same
        // backing-store read, but only after building the decimal key string
        // (`prop_key_name` — one `String` allocation per element read) to probe
        // an array's named-property sidecar that a dense array does not have.
        // This is the read twin of the `vm_try_dense_array_append` proof that
        // `set_prop_dispatch` runs for writes; every other receiver/key shape
        // declines and keeps the canonical path byte for byte.
        if let Some(v) = self.vm_try_dense_array_read(&o, &k) {
            self.set_reg_step(dst, v, pc)?;
            return Ok(());
        }

        // TypedArray element read (`view[index]`): the typed-array twin of the
        // dense-array lane above. A `%TypedArray%` view allocates its shape
        // with flags 0, so the dense lane declines every view and the generic
        // walk reaches `ta_prop`, which derives the live view length and then
        // the element from two separate buffer resolutions. `ta_fast_get_index`
        // is the total Tier-0 reader the native element lane already calls: it
        // answers `Ok(None)` unless the receiver is a canonical view AND the
        // key is a canonical numeric index, so every named key, Symbol, object
        // key and non-view receiver keeps the unchanged path below.
        //
        // Exactness: for a canonical view and a canonical numeric index the
        // IntegerIndexed exotic [[Get]] IS IntegerIndexedElementGet - the
        // prototype chain is never consulted, and an out-of-range, detached or
        // invalid index reads `undefined`, which is what `ta_fast_get_index`
        // answers (it rejects `-0`, `1.5`, `NaN`, `+-Infinity`, `2**32`). An
        // accessor can never exist at a canonical numeric index on a view: the
        // IntegerIndexed [[DefineOwnProperty]] refuses accessor descriptors, so
        // there is no indexed getter to skip.
        if ta_read_lane_enabled() {
            if let Value::Object(o) = &o {
                match self.ta_fast_get_index(*o, &k) {
                    Ok(Some(v)) => {
                        self.set_reg_step(dst, v, pc)?;
                        return Ok(());
                    }
                    Ok(None) => {}
                    // A real view whose backing bytes cannot be decoded: the
                    // canonical reader reports this same TypeError.
                    Err(e) => return Err(e),
                }
            }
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
        let already_checked_own_data =
            matches!((&o,&k),(Value::Object(_),Value::String(_)));
        let fetched = self.vm_get_until_proxy_prechecked(
            o.clone(),&k,o.clone(),already_checked_own_data
        );
        let fetched = match fetched {
            Ok(fetched) => fetched,
            // node parity: reading a module-namespace export whose binding is
            // still uninitialised is a ReferenceError that NAMES the export —
            // `Cannot access 'x' before initialization`, the same kind and
            // wording an ordinary lexical TDZ read uses. The namespace read
            // funnel reports it with an internal wording, which must never be
            // observable from guest code, so it is rewritten here: this is the
            // one funnel every property read (`GetProp`, `GetElem`,
            // `GetPropConst`) passes through, and the requested key — node's
            // export name — is in hand.
            Err(e) => return Err(match e.as_str() {
                "ReferenceError: module binding is uninitialized" => {
                    let name = crate::vm::helpers::prop_key(&k)
                        .map(|key| crate::vm::helpers::prop_key_name(&key))
                        .unwrap_or_default();
                    format!("ReferenceError: Cannot access '{name}' before initialization")
                }
                _ => e,
            }),
        };
        let outcome=match fetched{
            Ok(v)=>v,
            Err(p)=>{
                let strict=self.cur_strict();
                match self.vm_proxy_opcode(module,"Reflect.get",vec![Value::Object(p),k,o],strict)?{
                    crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg_step(dst,v, pc)?;}
                    crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                    crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                }
                return Ok(());
            }
        };
        match outcome {
            crate::vm::ops_classes::PropOutcome::Value(v) => {
                self.set_reg_step(dst, v, pc)?;
            }
            crate::vm::ops_classes::PropOutcome::Getter(f, recv) => {
                match self.call_function_value(module,f,recv,Vec::new())?{
                    crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg_step(dst,v, pc)?;}
                    crate::vm::ops_async::BuiltinOutcome::Pushed=>{}
                    crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                }
                // Pushed: pop_return writes dst and advances.
            }
        }
        Ok(())
    }

    /// Guarded dense element read for `array[index]`.
    ///
    /// `Some(v)` is returned ONLY when the canonical walk would answer exactly
    /// `v` out of the array's own backing store, and the whole guard set is
    /// read from one heap resolution:
    ///
    /// * an ordinary Array (shape `FLAG_ARRAY` — TypedArray views allocate
    ///   their shapes with flags 0, so the two families are disjoint),
    /// * no `PROXY_INSTANCE` (a Proxy has no backing store to read),
    /// * no `ARRAY_LENGTH_OVERRIDE` (a logical length can hide elements),
    /// * no `ARRAY_NAMED_PROPERTIES` sidecar — the bit `array_named_property`
    ///   itself tests first, so skipping the name probe is exact,
    /// * no indexed-descriptor sidecar (a `«get»<i>` accessor would have to run),
    /// * an in-range, non-hole (`TdzSentinel`) slot: a hole or an out-of-range
    ///   index falls through to the prototype chain, so both DECLINE.
    ///
    /// Everything else — strings, plain objects, `arguments`, sparse arrays,
    /// typed arrays, negative/fractional/non-numeric keys, Proxies — returns
    /// `None` and keeps the generic path unchanged.
    fn vm_try_dense_array_read(&self, arr: &Value, key: &Value) -> Option<Value> {
        let Value::Object(o) = arr else { return None };
        // ToPropertyKey canonicalises an integral Number to its decimal array
        // index, including -0 -> "0"; anything else keeps the generic path.
        let index = match key {
            Value::Int(i) => *i as i64,
            Value::Float(f) | Value::Number(f)
                if *f >= 0.0 && *f < 2147483648.0 && f.fract() == 0.0 => *f as i64,
            _ => return None,
        };
        if index < 0 {
            return None;
        }
        // Inline the `heap_get` bounds check: that helper's `Result<_, String>`
        // error path would force this hot call site to carry drop glue and a
        // landing pad for a value it never produces (the same reason
        // `try_fast_ordinary_own_load_name` inlines it).
        if o.0 >= self.heap.object_count() {
            return None;
        }
        let h = self.heap.get(*o);
        if h.flags
            & (crate::runtime::object::PROXY_INSTANCE
                | crate::runtime::object::ARRAY_LENGTH_OVERRIDE
                | crate::runtime::object::ARRAY_NAMED_PROPERTIES)
            != 0
            || crate::runtime::object::has_indexed_descriptors(h)
        {
            return None;
        }
        if self.heap.get_shape(h.shape_id)?.flags & crate::vm::helpers::FLAG_ARRAY == 0 {
            return None;
        }
        match h.fields.get(index as usize) {
            // Hole / out of range: the prototype chain may still answer.
            None | Some(Value::TdzSentinel) => None,
            Some(v) => Some(v.clone()),
        }
    }

    /// Shared generic [[Set]] dispatch for `SetProp` and `SetPropConst`.
    /// Both feed the already-resolved receiver `o`, key `k` and value `v`
    /// here, so the dense-array append proof, Proxy / array-length checks,
    /// setter dispatch and shape transitions are byte-for-byte identical.
    fn set_prop_dispatch(
        &mut self, module: &BytecodeModule, dst: Reg, o: Value, k: Value, v: Value, pc: Pc,
    ) -> Result<(), String> {
        // Computed member assignments `array[index] = v` lower to
        // SetProp, not SetElem. Apply the SAME guarded ordinary-array
        // append proof here before generic [[Set]] dispatch. An
        // inherited indexed setter, exotic prototype, descriptor,
        // non-writable length, or sparse write takes the slow path.
        if self.vm_try_dense_array_append(&o,&k,&v)? {
            self.set_reg_step(dst,Value::Bool(true), pc)?;
            return Ok(());
        }
        if self.vm_is_proxy(&o) || self.vm_needs_array_length_conversion(&o,&k,&v){
            let strict=self.cur_strict();
            let outcome=self.vm_proxy_opcode(module,"Reflect.set",vec![o,k,v],strict)?;
            match outcome{
                crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{
                    self.set_reg_step(dst,v, pc)?;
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
                    crate::vm::ops_async::BuiltinOutcome::Direct(v)=>{self.set_reg_step(dst,v, pc)?;}
                    crate::vm::ops_async::BuiltinOutcome::Pushed=>{},
                    crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                }
                return Ok(());
            }
        };
        match outcome {
            crate::vm::ops_classes::SetOutcome::Done(ok) => {
                self.set_reg_step(dst, Value::Bool(ok), pc)?;
            }
            crate::vm::ops_classes::SetOutcome::Setter(f, recv, val) => {
                match self.call_function_value(module,f,recv,vec![val])?{
                    crate::vm::ops_async::BuiltinOutcome::Direct(_)=>{self.set_reg_step(dst,Value::Bool(true), pc)?;}
                    crate::vm::ops_async::BuiltinOutcome::Pushed=>{}
                    crate::vm::ops_async::BuiltinOutcome::Raise(v)=>self.unwind(module,v)?,
                }
                // Pushed: pop_return writes Bool(true) to dst.
            }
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
            // A frame parked at an `Instr::Dispose` is running a dispose
            // method: an exception escaping it is a DISPOSAL error, not a
            // propagating one. Merge it into the scope's accumulator and
            // continue with the next resource (spec DisposeResources disposes
            // every resource, and this must happen before the handler lookup
            // below — the scope's own finally-shaped handler covers the
            // disposal block).
            if let Some(err) = self.parked_dispose_err(module) {
                self.merge_dispose_error(err, v.clone())?;
                let pc = self.frames.last().ok_or("empty frame stack")?.pc;
                self.step(pc);
                return Ok(());
            }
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
            // Iterator helper callbacks may call arbitrary guest code that
            // pushes verified VM frames. An abrupt callback completion must
            // close the source iterator (but an abrupt source.next/value
            // completion must NOT close it). Preserve the original throw
            // if the close method itself throws, per IteratorClose(throw).
            let iterator_work=self.frames.last().and_then(|f|
                f.pending_collection.last()).is_some_and(|c|
                    matches!(c,CollectionCallback::IteratorWork(_)));
            if iterator_work {
                let Some(CollectionCallback::IteratorWork(mut w))=self.frames.last_mut()
                    .and_then(|f|f.pending_collection.pop())else{unreachable!()};
                if let Some(Value::Object(helper))=&w.helper{
                    if let Ok(h)=crate::vm::helpers::heap_get_mut(&mut self.heap,*helper){
                        if h.fields.len()>5{h.fields[5]=Value::Number(2.);}
                    }
                }
                if let Some(original)=w.pending_throw.take(){
                    // Closing the iterator itself failed. Preserve the
                    // original thrown value, not the close-method failure.
                    v=original;
                }else if matches!(w.phase,4|30|31|32|40|41|42|43|101|102|105|106|108|109|121|122|124|125|127|128){
                    w.pending_throw=Some(v.clone());
                    w.returning=true;
                    w.phase=20;
                    match self.vm_iterator_drive(module,w,None){
                        Ok(BuiltinOutcome::Pushed)=>return Ok(()),
                        Ok(BuiltinOutcome::Raise(reason))=>v=reason,
                        Ok(BuiltinOutcome::Direct(_))=>return Err("invalid IteratorClose throw completion".into()),
                        Err(e)=>{
                            if crate::vm::helpers::js_exception(&e).is_none(){return Err(e);}
                        }
                    }
                }
                // A nested chain of lazy helper returns may park multiple
                // IteratorWork records on *one* caller frame. Processing only
                // the top record then clearing pending_collection leaves
                // outer helpers stuck in their running state forever. Keep
                // unwinding each outer helper before consulting catch blocks
                // or discarding the frame, preserving the original throw.
                continue;
            }

            // Map.groupBy closes its IteratorRecord when a guest grouping
            // callback throws. IteratorStepValue errors are propagated without
            // closing the offending source.
            let group_parked=self.frames.last().and_then(|f|
                f.pending_collection.last()).is_some_and(|c|
                    matches!(c,CollectionCallback::GroupBy(_)));
            if group_parked {
                let Some(CollectionCallback::GroupBy(state))=self.frames.last_mut()
                    .and_then(|f|f.pending_collection.pop())else{unreachable!()};
                if let Some(original)=state.pending_throw.clone(){
                    v=original;
                }else if (9..=79).contains(&state.phase){
                    match self.vm_group_by_begin_close(module,state,v.clone()){
                        Ok(BuiltinOutcome::Pushed)=>return Ok(()),
                        Ok(BuiltinOutcome::Raise(reason))=>v=reason,
                        Ok(BuiltinOutcome::Direct(_))=>return Err("invalid Map.groupBy abrupt completion".into()),
                        Err(e)=>{
                            if crate::vm::helpers::js_exception(&e).is_none(){return Err(e);}
                        }
                    }
                }
            }

            // Constructor adder or entry field getters must close an open
            // iterator on abrupt completion. IteratorStepValue errors do not.
            let ctor_parked=self.frames.last().and_then(|f|
                f.pending_collection.last()).is_some_and(|c|
                    matches!(c,CollectionCallback::CollectionCtor(_)));
            if ctor_parked {
                let Some(CollectionCallback::CollectionCtor(state))=
                    self.frames.last_mut().and_then(|f|f.pending_collection.pop())else{unreachable!()};
                if let Some(original)=state.pending_throw.clone(){
                    v=original;
                }else if matches!(state.phase,11|12|13|21|22|24|25|27|28){
                    match self.vm_collection_ctor_begin_close(module,state,v.clone()){
                        Ok(BuiltinOutcome::Pushed)=>return Ok(()),
                        Ok(BuiltinOutcome::Raise(reason))=>v=reason,
                        Ok(BuiltinOutcome::Direct(_))=>
                            return Err("invalid collection constructor close completion".into()),
                        Err(e)=>{
                            if crate::vm::helpers::js_exception(&e).is_none(){return Err(e);}
                        }
                    }
                }
                continue;
            }

            // A parked Iterator.zip / Iterator.zipKeyed callback preserves
            // canonical roots and performs IteratorClose in reverse
            // acquisition order. A close failure cannot replace an
            // already-pending throw completion.
            let zip_parked=self.frames.last().and_then(|f|
                f.pending_collection.last()).is_some_and(|c|
                    matches!(c,CollectionCallback::Zip(_)));
            if zip_parked {
                let Some(CollectionCallback::Zip(z))=self.frames.last_mut()
                    .and_then(|f|f.pending_collection.pop())else{unreachable!()};
                match self.vm_zip_begin_close_on_throw(module,z,v.clone()){
                    Ok(BuiltinOutcome::Pushed)=>return Ok(()),
                    Ok(BuiltinOutcome::Raise(reason))=>v=reason,
                    Ok(BuiltinOutcome::Direct(_))=>return Err("invalid zip abrupt completion".into()),
                    Err(e)=>{
                        if crate::vm::helpers::js_exception(&e).is_none(){return Err(e);}
                    }
                }
            }

            // ImportCall converts failures during Proxy ownKeys, descriptor
            // enumeration, and attribute Get into rejection of its Promise.
            // Keep independent outer Reflect continuations below the import
            // marker alive (for example a reentrant caller's callback).
            if let Some(index)=self.frames.last().and_then(|f|
                f.pending_reflect.iter().rposition(|s|matches!(s,
                    crate::vm::ops_async::ReflectContinuation::ImportAttrsKeys{..}
                    |crate::vm::ops_async::ReflectContinuation::ImportAttrsValue{..})))
            {
                self.frames.last_mut().ok_or("missing import frame")?
                    .pending_reflect.truncate(index);
                let promise=self.make_rejected_promise(v)?;
                return self.finish_call(module,promise);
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
            // A `with` binding consultation parks a stack-global entry for the
            // one guest call it waits for (a Proxy `has`/`get` trap, a getter,
            // an `@@unscopables` accessor). When that call throws, the entry can
            // never be resumed — but its recorded depth (`frames.len()` once
            // that callee returns) becomes true again the moment the handler
            // pops back to the parked frame, so the NEXT unrelated call's return
            // would consume it and settle a lookup that no longer exists. That
            // turned a caught guest `RangeError` from an `@@unscopables` getter
            // into a hard host exit on the following Proxy `with` read
            // (measured). Drop every entry whose callee is being unwound;
            // entries parked by frames BELOW this one are still live because
            // their callee is still on the stack.
            if !self.pending_with_unscopables.is_empty() {
                let depth = self.frames.len();
                self.pending_with_unscopables.retain(|e| e.0 < depth);
            }
            if discard_close_error {
                let pc = self.frames.last().ok_or("missing iterator close caller")?.pc;
                self.step(pc);
                return Ok(());
            }

            let plan = {
                // `plan_unwind` only reads the handler table, so borrow it in
                // place: a clone here allocated a fresh `Vec<Handler>` on
                // every propagated throw. The borrow is released before the
                // `last_mut()` frame update below.
                let f = self.frames.last().ok_or_else(|| self.uncaught_err(&v))?;
                exceptions::plan_unwind(&f.handlers, f.pc, Completion::Throw)
            };
            if let Some(plan) = plan {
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
            let mut popped = self.frames.pop().ok_or("empty frame stack")?;
            self.sync_pending();
            // A ShadowRealm `evaluate` frame completed abruptly: the spec wraps
            // every non-parse abrupt completion from the other realm into a
            // TypeError associated with the CALLER's realm. Parse failures never
            // reach here (they are raised by the compile step).
            if let Some(crate::vm::ops_shadowrealm::ShadowRealmPending::Evaluate { .. }) =
                self.sr_take_unwound()
            {
                v = self.sr_unwind_convert(v)?;
            }
            // A callee (depth >= 2) tail-handoff sub-run stops here: the frame
            // that threw is gone, the stack is back at the caller's depth, and
            // the thrown value is captured as a `Value` (not a rendered
            // `String`) so the caller's own `try`/`catch` still sees it. Placed
            // after the ShadowRealm conversion above so the captured value is
            // the converted one. This MUST stop here — continuing the loop would
            // let `plan_unwind` jump the *native* caller frame's PC, which is
            // exactly the double-apply this primitive exists to avoid — so a
            // non-plain frame stops without a value and the entry fails closed
            // to `BaselineTail::Engine`. Inert (`None`) on every run that never
            // armed a sub-run.
            if self.baseline_stop_depth.is_some_and(|d| self.frames.len()==d){
                let plain = self.subrun_stop_is_plain(&popped);
                self.recycle_guest_buffers(&mut popped);
                if plain { self.baseline_stop_result=Some(Err(v)); }
                return Ok(());
            }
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
                // An async callback throws into its async Promise, which
                // must be ASSIMILATED through the custom capability resolve.
                // It is not a synchronous exception for capability reject.
                if let Some(RetPromise::TryGuest {promise:cap,resolve,..})=&popped.ret_promise{
                    let outcome=self.vm_guest_promise_try_settle(module,
                        cap.clone(),resolve.clone(),promise)?;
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
            if matches!(&popped.ret_promise,Some(RetPromise::StackUse { .. } | RetPromise::AsyncStackUse { .. })) {
                // A getter error remains the original throw completion.
                continue;
            }
            if let Some(RetPromise::StackDispose(stack)) = &popped.ret_promise {
                let outcome=self.vm_disposable_next(module,stack.clone(),Some(v))?;
                return self.finish_combinator_call(module,outcome);
            }
            if let Some(RetPromise::Try(target)) = &popped.ret_promise {
                let outcome=self.vm_promise_try_finish(target.clone(),Err(v))?;
                return self.finish_combinator_call(module,outcome);
            }
            if let Some(RetPromise::TryGuest {promise,reject,..})=&popped.ret_promise{
                let outcome=self.vm_guest_promise_try_settle(module,
                    promise.clone(),reject.clone(),v)?;
                return self.finish_combinator_call(module,outcome);
            }
            if let Some(RetPromise::Executor(cell)) = &popped.ret_promise {
                let promise = self.vm_finish_promise_executor(cell.clone(), Some(v))?;
                return self.finish_call(module, promise);
            }
            if let Some(RetPromise::SuperPromiseExecutor{cell,instance})=&popped.ret_promise{
                self.vm_finish_promise_executor(cell.clone(),Some(v))?;
                self.vm_super_promise_bind(instance.clone())?;
                return self.finish_call(module,instance.clone());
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
    /// - any other object renders as `"Error: uncaught exception {fields: [..]}"`
    ///   naming its own field names (mirroring the reference interpreter's
    ///   `inspect`), so the audit shows what was thrown instead of a bare
    ///   diagnostic;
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
                    _ => kind.into(),
                };
                let msg = match self.error_field(*o, "message") {
                    Some(Value::String(s)) => s,
                    Some(Value::Undefined) | None => String::new().into(),
                    Some(other) => format!("{other:?}").into(),
                };
                // The colon is ALWAYS present, even for an empty message:
                // the host harness (eshost) classifies a failure by type
                // from a `name: msg` regex, so `new TypeError()` must render
                // `TypeError: ` and not a bare `TypeError`. The reference
                // interpreter's `uncaught_err` formats the same way.
                return format!("{name}: {msg}");
            }
            // An object whose prototype chain carries a string `name` is an
            // error the shape-name walk could not classify — the harness's
            // own `Test262Error` (whose prototype is `Object.create(
            // Error.prototype)`, so no `<Kind>Prototype` shape name exists)
            // and user subclasses built the same way. Render it as
            // `name: message` exactly like a recognised error object so the
            // host harness can still classify the failure by type. Only the
            // FORMAT of the diagnostic changes — never which value is
            // thrown, and never whether a program errors.
            if let Some(Value::String(name)) = self.error_field(*o, "name") {
                let msg = match self.error_field(*o, "message") {
                    Some(Value::String(s)) => s,
                    Some(Value::Undefined) | None => String::new().into(),
                    Some(other) => format!("{other:?}").into(),
                };
                return format!("{name}: {msg}");
            }
            // Nothing on the chain names the value. Before falling back to
            // the bare diagnostic, recover what the object itself can say: a
            // verified global constructor gives the type (`TypeError`), and an
            // own or inherited `message` gives the assertion text. The audit
            // harness turns this string into the test's failure message, so a
            // bare `Error: uncaught exception` hides the whole diagnostic.
            // FORMAT only: which value is thrown, and whether a program
            // errors, are unchanged.
            if let Some(kind) = self.uncaught_global_constructor() {
                let msg = match self.error_field(*o, "message") {
                    Some(Value::String(s)) => s,
                    Some(Value::Undefined) | None => String::new().into(),
                    Some(other) => format!("{other:?}").into(),
                };
                return format!("{kind}: {msg}");
            }
            if let Some(Value::String(msg)) = self.error_field(*o, "message") {
                return format!("Error: uncaught exception: {msg}");
            }
            // No name/message anywhere on the chain: the thrown value is a
            // plain object (or one carrying only unrelated fields). Surface
            // its own field names so the audit shows what was actually thrown
            // instead of a bare diagnostic. FORMAT only — which value is
            // thrown, and whether the program errors, are unchanged.
            // Names alone still hide the assertion: the harness turns this
            // string into the test's failure message, so `{fields: [actual,
            // expected]}` says nothing about why. Render each field's value
            // too, bounded (8 fields, 32 chars per value) and primitive-only
            // so a cyclic or huge thrown graph cannot blow up the diagnostic.
            // FORMAT only - which value is thrown, and whether a program
            // errors, are unchanged.
            let fields = crate::vm::helpers::heap_get(&self.heap, *o).ok()
                .and_then(|h| self.heap.get_shape(h.shape_id).map(|s| {
                    s.field_names.iter().zip(h.fields.iter()).take(8).map(|(n, v)| {
                        let shown = match v {
                            Value::Int(i) => i.to_string(),
                            Value::Float(f) => f.to_string(),
                            Value::Bool(b) => b.to_string(),
                            Value::Null => "null".to_string(),
                            Value::Undefined => "undefined".to_string(),
                            Value::String(s) => {
                                let t = format!("{s}");
                                let t: String = t.chars().take(32).collect();
                                format!("\"{t}\"")
                            }
                            Value::Object(_) => "<object>".to_string(),
                            _ => "<value>".to_string(),
                        };
                        format!("{n}: {shown}")
                    }).collect::<Vec<_>>().join(", ")
                }))
                .unwrap_or_default();
            return format!("Error: uncaught exception {{fields: [{}]}}", fields);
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

    // ------------------------------------------------------------------
    // Explicit resource management (`using` / `await using`)
    // ------------------------------------------------------------------

    /// The disposal-error accumulator register of the `Instr::Dispose` the
    /// top frame is parked at, if any. A frame's PC sits on a `Dispose`
    /// instruction only while that instruction's dispose-method call is in
    /// flight (the PC advances as soon as the call settles), so this is an
    /// exact test for "the top frame is waiting on a dispose method".
    fn parked_dispose_err(&self, module: &BytecodeModule) -> Option<Reg> {
        let f = self.frames.last()?;
        let func = module.functions.get(f.func as usize)?;
        match func.instr_at(f.pc) {
            Some(Instr::Dispose { err, .. }) => Some(*err),
            _ => None,
        }
    }

    /// `using_bind rrecv, rmethod, rsrc` — `AddDisposableResource` for one
    /// declarator. `rsrc` holds the evaluated initializer; the receiver and
    /// the resolved dispose method are written to `rrecv`/`rmethod` (both
    /// `undefined` when the initializer records nothing, which `dispose`
    /// skips). A non-Object initializer, or a missing/non-callable
    /// `@@dispose`, is a TypeError (spec CreateDisposableResource).
    fn vm_using_bind(
        &mut self,
        module: &BytecodeModule,
        recv: Reg,
        method: Reg,
        src: Value,
    ) -> Result<(), String> {
        use crate::vm::ops_async::BuiltinOutcome;
        if matches!(src, Value::Undefined | Value::Null) {
            // A null/undefined initializer records nothing (spec
            // AddDisposableResource step 1a) but the binding still exists.
            self.set_reg(recv, Value::Undefined)?;
            self.set_reg(method, Value::Undefined)?;
            return Ok(());
        }
        if !self.using_resource_is_object(&src) {
            return Err("TypeError: `using` declaration value must be an object or null/undefined".into());
        }
        let dispose_sym = Value::Symbol(
            crate::runtime::symbol::well_known_symbol("dispose")
                .ok_or("internal: missing @@dispose well-known symbol")?,
        );
        // Ordinary [[Get]]: accessors and Proxy traps must run. `GetProp`'s
        // own dispatch is reused by fetching through the same helper the
        // opcode uses, so a parked getter resumes into `method`.
        let outcome = match self.vm_get_until_proxy(src.clone(), &dispose_sym, src.clone())? {
            Ok(v) => v,
            Err(p) => {
                let strict = self.cur_strict();
                match self.vm_proxy_opcode(module, "Reflect.get", vec![Value::Object(p), dispose_sym, src.clone()], strict)? {
                    BuiltinOutcome::Direct(v) => {
                        return self.finish_using_bind(recv, method, src, v);
                    }
                    BuiltinOutcome::Pushed => return Ok(()),
                    BuiltinOutcome::Raise(v) => {
                        self.unwind(module, v)?;
                        return Ok(());
                    }
                }
            }
        };
        match outcome {
            crate::vm::ops_classes::PropOutcome::Value(v) => {
                self.finish_using_bind(recv, method, src, v)
            }
            crate::vm::ops_classes::PropOutcome::Getter(f, r) => {
                match self.call_function_value(module, f, r, Vec::new())? {
                    BuiltinOutcome::Direct(v) => self.finish_using_bind(recv, method, src, v),
                    // Parked: the getter's result is the dispose method.
                    // `finish_call`'s `UsingBind` arm completes the binding.
                    BuiltinOutcome::Pushed => Ok(()),
                    BuiltinOutcome::Raise(v) => {
                        self.unwind(module, v)?;
                        Ok(())
                    }
                }
            }
        }
    }

    /// True when `v` may carry a `@@dispose` method: an ordinary object, a
    /// Proxy, an array, or any other callable-bearing heap value. Primitives
    /// (numbers, strings, booleans, symbols, bigints) are refused.
    fn using_resource_is_object(&self, v: &Value) -> bool {
        matches!(
            v,
            Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. }
        )
    }

    /// Validate the fetched `@@dispose` method and publish the record.
    fn finish_using_bind(
        &mut self,
        recv: Reg,
        method: Reg,
        src: Value,
        m: Value,
    ) -> Result<(), String> {
        if matches!(m, Value::Undefined | Value::Null) || !self.reflect_callable(&m) {
            return Err("TypeError: Symbol.dispose is not callable".into());
        }
        self.set_reg(recv, src)?;
        self.set_reg(method, m)?;
        Ok(())
    }

    /// `dispose rrecv, rmethod, rerr` — dispose ONE recorded resource. The
    /// method is called with the receiver as `this` and no arguments; a
    /// throw merges into `rerr` and disposal CONTINUES (spec
    /// DisposeResources disposes every resource).
    fn vm_dispose_one(
        &mut self,
        module: &BytecodeModule,
        recv: Reg,
        method: Reg,
        err: Reg,
    ) -> Result<(), String> {
        use crate::vm::ops_async::BuiltinOutcome;
        let m = self.get_reg(method)?;
        if matches!(m, Value::Undefined | Value::Null) {
            return Ok(()); // null/undefined initializer recorded nothing
        }
        let r = self.get_reg(recv)?;
        match self.call_function_value(module, m, r, Vec::new())? {
            BuiltinOutcome::Direct(_) => Ok(()),
            // Parked: the method's result is discarded; a throw escaping it
            // is merged by `unwind`'s dispose check.
            BuiltinOutcome::Pushed => Ok(()),
            BuiltinOutcome::Raise(v) => {
                self.merge_dispose_error(err, v)?;
                Ok(())
            }
        }
    }

    /// Fold a disposal error into the scope's accumulator: the first error
    /// becomes the accumulator's value outright, later ones wrap it in a
    /// `SuppressedError { error, suppressed }` (spec DisposeResources). The
    /// accumulator is pre-seeded on the EXCEPTIONAL path by `dispose_seed`
    /// with the in-flight throw value, so a disposal error there suppresses
    /// it; on the normal path it starts empty and the disposal error simply
    /// becomes the scope's completion (reference `dispose_env`: only a throw
    /// completion is suppressed, any other completion is replaced).
    pub(crate) fn merge_dispose_error(&mut self, err: Reg, v: Value) -> Result<(), String> {
        let cur = self.get_reg(err)?;
        let merged = if matches!(cur, Value::Undefined) {
            v
        } else {
            self.make_suppressed_error(v, cur)?
        };
        self.set_reg(err, merged);
        Ok(())
    }

    /// Build a `SuppressedError` instance (`error` / `suppressed`, both
    /// non-enumerable, matching the reference interpreter).
    pub(crate) fn make_suppressed_error(&mut self, error: Value, suppressed: Value) -> Result<Value, String> {
        let keys = vec!["error".to_string(), "suppressed".to_string()];
        let vals = vec![error, suppressed];
        let shape = self
            .heap
            .create_shape("SuppressedError".into(), keys.clone(), Vec::new(), 0, crate::ir::types::ElemKind::PackedObject);
        let o = self.heap.allocate(shape, vals.len());
        self.heap.get_mut(o).fields = vals;
        let p = self.builtin_proto_for("SuppressedError");
        crate::vm::helpers::set_proto_link(self.heap.get_mut(o), Some(p));
        for k in keys {
            self.property_attrs.insert((o.0, k), (true, false, true));
        }
        Ok(Value::Object(o))
    }

    /// `dispose_end rerr` — finish the scope's disposal. With an accumulated
    /// error it is raised as a fresh throw: on the exceptional path the
    /// handler block's trailing `Throw` is skipped, so the merged error (not
    /// the original in-flight value) propagates outward; on the normal path
    /// there is no suspended completion to resume, so the disposal error
    /// becomes the block's completion. With no error the trailing `Throw`
    /// (exceptional path) or the exit jump (normal path) proceeds as usual.
    fn vm_dispose_end(&mut self, module: &BytecodeModule, err: Reg) -> Result<(), String> {
        let e = self.get_reg(err)?;
        if matches!(e, Value::Undefined) {
            return Ok(());
        }
        self.unwind(module, e)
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

    /// The `dst` register of the call instruction the current frame is parked
    /// at, when that instruction delivers its result to a register. A builtin
    /// that must park an observable ToPrimitive (`Number(obj)`) uses this to
    /// resume through the very same instruction dispatch every other parked
    /// callback uses, so the finished value lands in the call's own `dst`.
    /// Anything else (a builtin invoked from inside another builtin, a
    /// Reflect.apply, …) is refused rather than guessed.
    pub(crate) fn parked_call_dst(&self, module: &BytecodeModule) -> Result<Reg, String> {
        let f = self.frames.last().ok_or("missing call frame")?;
        let func = module
            .functions
            .get(f.func as usize)
            .ok_or("call frame func out of range")?;
        match func.instr_at(f.pc) {
            Some(Instr::Call { dst, .. })
            | Some(Instr::CallThis { dst, .. })
            | Some(Instr::CallMethod { dst, .. })
            | Some(Instr::CallMethodConst { dst, .. })
            | Some(Instr::CallSpread { dst, .. })
            | Some(Instr::CallThisSpread { dst, .. }) => Ok(*dst),
            _ => Err("not parked at a result-producing call".into()),
        }
    }

    #[inline]
    pub(crate) fn vm_bigint_bin(&mut self,op:crate::runtime::bigint::Binary,x:&Value,y:&Value)->Result<Option<Value>,String>{
        crate::vm::ops_bigint::binary(self,op,x,y)
    }

    pub(crate) fn vm_make_bigint(&mut self,digits:String)->Value{
        crate::vm::ops_bigint::make_bigint(self,digits)
    }

    pub fn format_completion(&self,v:&Value)->String {
        fn show(heap:&Heap,v:&Value,depth:usize,nested:bool)->String{
            match v {
                Value::Undefined|Value::TdzSentinel=>"undefined".into(),
                Value::Null=>"null".into(),
                Value::Bool(b)=>b.to_string(),
                Value::Int(i)=>i.to_string(),
                Value::Float(n)|Value::Number(n)=>crate::backend::x86_64::format_f64_v8(*n),
                Value::String(s)=>if nested{format!("'{s}'")}else{s.to_string()},
                Value::Utf16String(u)=>String::from_utf16_lossy(u),
                Value::Closure{..}=>"[Function (anonymous)]".into(),
                Value::BuiltinMethod{method,..}=>crate::vm::helpers::builtin_method_source(method),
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
                        // Internal slots (`«state»`, `«value»`, `«reactions»`,
                        // `«queue»`, closure `fid`/`env`, …) are never guest
                        // properties and must never be rendered: a completion
                        // dump that printed them leaked a Promise's whole
                        // internal state to stdout.
                        let fields=shape.field_names.iter().zip(&obj.fields)
                            .filter(|(k,_)|!k.starts_with('«'))
                            .map(|(k,f)|format!("{k}: {}",show(heap,f,depth+1,true))).collect::<Vec<_>>();
                        if fields.is_empty(){return "{}".into();}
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
        if self.call_fast_on && self.fast_plain_return_applies(module) {
            return self.fast_plain_return(module, v);
        }
        self.completion_transfer(module, Completion::Return, Some(v), None)
    }

    /// Does the ORDINARY return completion apply, i.e. is the top frame's
    /// `Ret` one that the canonical `completion_transfer` → `pop_return` chain
    /// drives to the trailing `finish_call(v)` arm *without touching `v`*?
    ///
    /// Every test below is the negation of one branch in that chain, read
    /// from the same frame fields it reads:
    ///
    /// * `handlers.is_empty()` — `plan_unwind` cannot cover the return PC, so
    ///   no finally block runs and the completion takes its final action now
    ///   (`plan_unwind` is asked with `Completion::Return` and answers `None`
    ///   for an empty table).
    /// * `pending_stack` — the returning frame has either no slot yet (the
    ///   stack is padded lazily; `sync_pending` pads with `None`, which is the
    ///   same "no suspended completion") or a present slot that is empty.
    ///   A `Some` slot means this frame is running a covering finally block,
    ///   which already forces a non-empty handler table.
    /// * `ctor_class`/`ctor_this` — `false` skips the derived-constructor and
    ///   base-constructor return-value substitution.
    /// * `ret_promise` — `None` skips all thirteen promise/collection/import
    ///   continuations, including the trailing reaction catch-all.
    /// * `is_super_ctor_call` — `false` skips the `BindThisValue` arm.
    /// * `is_gen_resume`/`gen_start`/`gen_obj` — `false`/`None` means this is
    ///   not a parked generator body, so the suspension arms are unreachable.
    /// * `deferred_eval_depth` — empty skips the parked-namespace-GET exit.
    /// * `ret_is_plain` — the body has neither the `«gen»` nor the `«async»`
    ///   marker, so `pop_return`'s generator/async block leaves `v` alone.
    ///
    /// With all of them false the chain is exactly: pop the frame, keep
    /// `pending_stack` parallel, run `finish_call(v)`, recycle the frame's
    /// empty buffers — which is what [`Self::fast_plain_return`] does.
    #[inline]
    fn fast_plain_return_applies(&mut self, module: &BytecodeModule) -> bool {
        // A callee tail-handoff sub-run must observe the *parked* frame's
        // return through `pop_return`'s stop hook, which this fast path
        // bypasses by calling `finish_call` directly. The hook fires only
        // when the stack is back at the caller-requested depth, i.e. when the
        // returning frame is at `stop_depth + 1`; a return from a frame
        // nested *inside* the parked one pops to a depth strictly greater
        // than `stop_depth`, so the hook would be a no-op for it and the
        // canonical chain is exactly what this fast path performs. Disarming
        // the fast path for the whole sub-run sent every nested call through
        // the full `plan_unwind` chain — measured 27 % on a 2 M-call getter
        // loop handed off at depth 2. Never armed outside a sub-run, so the
        // hot path is unchanged; `<=` is the fail-closed form.
        if self
            .baseline_stop_depth
            .is_some_and(|d| self.frames.len() <= d + 1)
        {
            return false;
        }
        let fid = match self.frames.last() {
            Some(f) => {
                if !f.handlers.is_empty()
                    || f.ctor_class.is_some()
                    || f.ctor_this.is_some()
                    || f.ret_promise.is_some()
                    || f.is_super_ctor_call
                    || f.is_gen_resume
                    || f.gen_start
                    || f.gen_obj.is_some()
                {
                    return false;
                }
                f.func
            }
            None => return false,
        };
        // `pending_stack` is kept *at most* one slot per frame and padded
        // lazily, so a shorter stack means this frame has no suspended
        // completion (what `sync_pending` would pad it with).
        let frames = self.frames.len();
        let pending = self.pending_stack.len();
        if pending > frames
            || (pending == frames && self.pending_stack.last().is_some_and(|slot| slot.is_some()))
            || !self.deferred_eval_depth.is_empty()
        {
            return false;
        }
        self.ret_is_plain(module, fid)
    }

    /// `true` when function `fid` of `module` is neither a generator nor an
    /// async function: the exact predicate `pop_return` derives from
    /// `call_flags_for` before it decides whether a return value is adopted
    /// into a Generator/Promise. Misses re-derive it through the SAME
    /// `call_flags_for` lookup, so the memo cannot disagree with the general
    /// path. A `fid` the arena does not know is `true`: `pop_return` skips its
    /// generator/async block in that case too, leaving `v` unchanged.
    #[inline]
    fn ret_is_plain(&mut self, module: &BytecodeModule, fid: u32) -> bool {
        let mid = module as *const BytecodeModule as usize;
        // The memo is trusted only while `call_flags_for`'s own per-arena
        // table is live for this same arena: a miss re-derives through that
        // table, so the memo can never outlive the ground truth it encodes
        // (fail-closed — a mismatch only costs the lookup).
        if self.ret_plain_mod == mid && self.ret_plain_fid == fid && self.call_flags_mod == mid {
            return self.ret_plain;
        }
        let plain = match module.functions.get(fid as usize) {
            Some(_) => {
                let flags = self.call_flags_for(fid as usize);
                !flags.is_gen && !flags.is_async
            }
            None => true,
        };
        self.ret_plain_mod = mid;
        self.ret_plain_fid = fid;
        self.ret_plain = plain;
        plain
    }

    /// The ordinary return completion, fast-forwarded: the same four steps the
    /// canonical chain performs once every branch in
    /// [`Self::fast_plain_return_applies`] has been ruled out — pop, truncate
    /// `pending_stack` to the caller's depth, deliver `v` through
    /// `finish_call` (which owns every call-site continuation: getter-chained
    /// method calls, iterator protocol, Reflect/collection/ShadowRealm
    /// continuations, promise reactions), then recycle the completed frame's
    /// empty register/argument buffers. Same order as `pop_return`, so buffer
    /// reuse and the "recycle only after the frame is no longer visible to
    /// callbacks" rule are unchanged.
    fn fast_plain_return(&mut self, module: &BytecodeModule, v: Value) -> Result<(), String> {
        // Recycle the returning frame's pooled buffers and drop it IN PLACE
        // (`Vec::truncate`) instead of `pop()`-ing the whole 712-byte frame
        // into a stack temporary (and the former `Option::take` moving it a
        // second time) just to hand its two empty buffers back to the pool.
        // Buffers are taken BEFORE the truncate so the frame's drop glue sees
        // empty `Vec`s; clearing them drops exactly the `Value`s the
        // standalone `recycle_guest_buffers` would, so the GC root census and
        // object lifetimes are unchanged. The frame is off the stack before
        // `finish_call`, exactly as `pop()` left it.
        self.recycle_top_frame_and_pop();
        // The exact bookkeeping `pop_return` performs, with the documented
        // invariant ("`pending_stack` runs parallel to `frames`") restored the
        // same lazy way `sync_pending` always restores it. In steady state the
        // popped frame carried no slot and the stack is already the caller's
        // depth, so this is two integer compares and neither a push nor a
        // truncate.
        self.sync_pending();
        #[cfg(test)]
        {
            self.fast_return_hits += 1;
        }
        self.finish_call(module, v)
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
        // `plan_unwind`/`innermost_finally` only read the handler table, so
        // borrow it in place: the previous `f.handlers.clone()` allocated a
        // fresh Vec on every return/break/continue (the hottest completion in
        // a call-heavy profile). All three reads of the top frame (function
        // index, PC, handler-table plan) are folded into ONE resolution; the
        // borrows are released before the `&mut self` frame updates below.
        let (func_idx, pc, fe) = {
            let f = self.frames.last().ok_or("empty frame stack")?;
            let plan = exceptions::plan_unwind(&f.handlers, f.pc, completion);
            let fe = match plan {
                Some(plan) => module
                    .functions
                    .get(f.func as usize)
                    .and_then(|func| innermost_finally(func, &f.handlers, &plan)),
                None => None,
            };
            (f.func, f.pc, fe)
        };
        if let Some((fe_pc, resume_pc)) = fe {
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
        // A top-level deferred module finished while its caller is parked
        // inside namespace [[Get]]/[[HasProperty]]. Do not deliver its return
        // into the caller's property-operation registers or move the PC.
        // The outer operation resumes after the nested VM loop checkpoint.
        if self.deferred_eval_depth.last().is_some_and(|limit|
            self.frames.len()==*limit){
            if let Some(mut finished)=popped.take(){self.recycle_guest_buffers(&mut finished);}
            return Ok(());
        }
        // A callee (depth >= 2) tail-handoff sub-run stops the moment the stack
        // is back at the depth its caller asked for: capture the returned value
        // and stop BEFORE `finish_call`, which would read the *native* caller's
        // `frame.pc` and `step()` it — applying this completion a second time.
        // The capture is only taken for a plain frame; any other shape stops
        // the sub-run without a value and the entry fails closed to
        // `BaselineTail::Engine` (never to a guessed value). Inert (`None`) on
        // every run that never armed a sub-run.
        if self.baseline_stop_depth.is_some_and(|d| self.frames.len()==d){
            let plain = match popped.as_ref() {
                Some(f) => self.subrun_stop_is_plain(f),
                None => false,
            };
            if let Some(mut finished)=popped.take(){self.recycle_guest_buffers(&mut finished);}
            if plain { self.baseline_stop_result=Some(Ok(v)); }
            return Ok(());
        }
        // A frame pushed by `SuperCall` marks its caller super-initialized.
        let was_super_call = popped.as_ref().map(|f| f.is_super_ctor_call).unwrap_or(false);
        // ES [[Construct]]: derived constructors may return an object, or
        // undefined after binding this. A different primitive is a TypeError,
        // whether or not super() ran. BigInt heap refs remain primitives.
        let object_result=self.reflect_object(&v);
        if let Some(f) = &popped {
            if let Some(Value::Object(co)) = &f.ctor_class {
                let derived=matches!(crate::vm::helpers::heap_get(&self.heap,*co)
                    .ok().and_then(|h|h.fields.get(2).cloned()),
                    Some(sv) if !matches!(sv,Value::Undefined|Value::Null));
                if derived && !object_result {
                    if !matches!(v,Value::Undefined){
                        return Err("TypeError: Derived constructors may only return object or undefined".into());
                    }
                    if !f.super_initialized{
                        return Err("ReferenceError: Must call super constructor in derived class before returning from derived constructor".into());
                    }
                }
            }
        }
        // An ordinary base constructor ignores primitive returns.
        let mut v = match &popped {
            Some(f) if f.ctor_this.is_some() && !object_result => f.ctor_this.clone().unwrap(),
            _ => v,
        };
        // For a Promise super-executor, the callback return value is not
        // the result of super(). Settle its real Promise cell before the
        // superclass this-binding and substitute the derived instance.
        // Ordinary returns carry no `RetPromise`: test the discriminant
        // before cloning so the common path pays one compare instead of a
        // full `Option<RetPromise>` clone (a real call in the profile).
        if matches!(
            popped.as_ref().and_then(|f| f.ret_promise.as_ref()),
            Some(RetPromise::SuperPromiseExecutor { .. })
        ) {
            if let Some(RetPromise::SuperPromiseExecutor{cell,instance})=
                popped.as_mut().and_then(|f|f.ret_promise.take()){
                self.vm_finish_promise_executor(cell,None)?;
                v=instance;
            }
        }
        // BindThisValue uses the actual object returned by Construct,
        // not necessarily the initially allocated instance. In particular
        // a superclass may return an exotic object (e.g. a namespace).
        if was_super_call {
            // The super-call frame's direct caller is normally the derived
            // constructor itself. When `super()` runs inside an ARROW
            // lexically nested in that constructor (ES: the arrow has no own
            // `this`, so the call binds the enclosing constructor's
            // receiver), the direct caller is the arrow frame and the
            // binding must land on the nearest enclosing constructor frame.
            let mut target: Option<usize> = None;
            for (i, f) in self.frames.iter().enumerate().rev() {
                if f.ctor_class.is_some() {
                    target = Some(i);
                    break;
                }
            }
            if let Some(i) = target {
                let caller = &mut self.frames[i];
                caller.super_initialized = true;
                caller.this_val = v.clone();
                caller.ctor_this = Some(v.clone());
                let env_obj = match caller.env.as_ref() {
                    Some(Value::Object(e)) => Some(*e),
                    _ => None,
                };
                if let Some(env) = env_obj {
                    if let Some(slot) = self
                        .heap
                        .get_shape(crate::vm::helpers::heap_get(&self.heap, env)?.shape_id)
                        .and_then(|shape| shape.field_names.iter().position(|n| n == "«this»"))
                    {
                        heap_get_mut(&mut self.heap, env)?.fields[slot] = v.clone();
                    }
                }
            }
        }
        // Ordinary returns carry no `RetPromise`: test the discriminant
        // before cloning so the common path pays one compare instead of a
        // full `Option<RetPromise>` clone (a real call in the profile).
        if matches!(
            popped.as_ref().and_then(|f| f.ret_promise.as_ref()),
            Some(RetPromise::AsyncResume(_))
        ) {
            if let Some(RetPromise::AsyncResume(target)) =
                popped.as_mut().and_then(|f| f.ret_promise.take())
            {
                return self.vm_resolve_async_return(target, v);
            }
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
            // The generator/async markers live in the function NAME and were
            // re-scanned as two substring searches on every return. The
            // per-fid `CallFlags` cache already holds exactly these two
            // predicates (same name markers, same arena guard), so read them
            // from there: one Vec index instead of two `str::contains` walks
            // over the name. The `module.functions` lookup is kept as the
            // out-of-range guard the original path had.
            if module.functions.get(f.func as usize).is_some() {
                let flags = self.call_flags_for(f.func as usize);
                if flags.is_gen && flags.is_async {
                    let gen = f.gen_obj.clone().ok_or("async generator returned before parking")?;
                    return self.async_gen_finish_request(&gen, false, v, true);
                } else if flags.is_gen {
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
                } else if flags.is_async {
                    v = self.vm_adopt_promise_result(v)?;
                }
            }
        }
        // ONE discriminant dispatch for the whole `RetPromise` continuation
        // family. The former chain re-tested — and, at every step, re-cloned —
        // the same `Option<RetPromise>` thirteen times on every return, while
        // an ordinary return carries none. Taking the value out of the frame
        // that is about to be recycled removes both the repeated tests and the
        // clones; the arms, their bodies and their relative order are
        // unchanged, and the trailing catch-all keeps the previous
        // "anything else is a promise reaction" behaviour exactly.
        if let Some(rp) = popped.as_mut().and_then(|f| f.ret_promise.take()) {
            match rp {
                RetPromise::AsyncStackUse{stack,resource,stage} => {
                    let outcome=self.vm_async_stack_resume_use(module,stack,resource,stage,v)?;
                    return self.finish_combinator_call(module,outcome);
                }
                RetPromise::StackUse{stack,resource} => {
                    let outcome=self.vm_disposable_accept_use(stack,resource,v)?;
                    return self.finish_combinator_call(module,outcome);
                }
                RetPromise::StackDispose(stack) => {
                    let outcome=self.vm_disposable_next(module,stack,None)?;
                    return self.finish_combinator_call(module,outcome);
                }
                RetPromise::Try(target) => {
                    let outcome=self.vm_promise_try_finish(target,Ok(v))?;
                    return self.finish_combinator_call(module,outcome);
                }
                RetPromise::TryGuest {promise,resolve,..} => {
                    let outcome=self.vm_guest_promise_try_settle(module,promise,resolve,v)?;
                    return self.finish_combinator_call(module,outcome);
                }
                RetPromise::AwaitConstructor(original) => {
                    return match self.vm_await_after_constructor(original,v)? {
                        Some(source)=>self.finish_call(module,source),
                        None=>Ok(()),
                    };
                }
                RetPromise::AsyncFromSyncConstructor(original) => {
                    let outcome=self.async_from_sync_after_constructor(original,v)?;
                    return self.finish_combinator_call(module,outcome);
                }
                RetPromise::ThenGetter { target, receiver, restore, deliver } => {
                    self.vm_finish_then_get(target, receiver, restore, v)?;
                    return match deliver {
                        Some(result) => self.finish_call(module, result),
                        None => Ok(()),
                    };
                }
                RetPromise::ImportSpecifier{owner,args,stage,after_getter} => {
                    let outcome=if after_getter{
                        self.module_import_specifier_method(module,owner,args,stage,v)?
                    }else{
                        self.module_import_specifier_result(module,owner,args,stage,v)?
                    };
                    return match outcome{
                        crate::vm::ops_async::BuiltinOutcome::Direct(result)=>self.finish_call(module,result),
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>Ok(()),
                        crate::vm::ops_async::BuiltinOutcome::Raise(reason)=>{
                            let promise=self.make_rejected_promise(reason)?;
                            self.finish_call(module,promise)
                        }
                    };
                }
                RetPromise::ImportOptionsGetter { owner, spec } => {
                    let id=crate::vm::modules::ModuleId(if owner == -1{u32::MAX}
                        else{u32::try_from(owner).map_err(|_|"invalid import owner id")?});
                    return match self.module_dispatch_import_after_with(module,id,spec,v)?{
                        crate::vm::ops_async::BuiltinOutcome::Direct(result)=>self.finish_call(module,result),
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>Ok(()),
                        crate::vm::ops_async::BuiltinOutcome::Raise(reason)=>{
                            let promise=self.make_rejected_promise(reason)?;
                            self.finish_call(module,promise)
                        }
                    };
                }
                RetPromise::ImportAttributeGetter {owner,spec,attrs,keys,next} => {
                    let result=if !matches!(v,Value::String(_)|Value::Utf16String(_)){
                        let reason=self.vm_make_error("TypeError","import attribute values must be strings")?;
                        crate::vm::ops_async::BuiltinOutcome::Direct(self.make_rejected_promise(reason)?)
                    }else{
                        self.module_dispatch_import_attribute_values(module,owner,spec,attrs,keys,next)?
                    };
                    return match result{
                        crate::vm::ops_async::BuiltinOutcome::Direct(promise)=>self.finish_call(module,promise),
                        crate::vm::ops_async::BuiltinOutcome::Pushed=>Ok(()),
                        crate::vm::ops_async::BuiltinOutcome::Raise(reason)=>{
                            let promise=self.make_rejected_promise(reason)?;
                            self.finish_call(module,promise)
                        }
                    };
                }
                RetPromise::Combinator { cell, stage } => {
                    let outcome=self.vm_combine_resume(module,cell,stage,v)?;
                    return self.finish_combinator_call(module,outcome);
                }
                // A reaction frame pushed by Promise.then/catch/finally: its
                // return value becomes the promise delivered to the call site.
                rp => { v = self.vm_finish_promise_reaction(rp, v)?; }
            }
        }
        // A pending chained method call (getter → callee) lives on the caller
        // frame; take it before borrowing the frame again below.
        let outcome = self.finish_call(module, v);
        // Reuse capacity ONLY after the fully completed ordinary frame is no
        // longer visible to callbacks/continuations. Suspended generators,
        // async frames and unwind snapshots never take this return path.
        if let Some(mut completed) = popped {
            self.recycle_guest_buffers(&mut completed);
        }
        outcome
    }

    /// Recycle ONLY empty-capacity storage, never a live Value. Clear first
    /// so GC root census, moving compaction and object lifetimes are unchanged.
    #[inline]
    pub fn recycle_guest_buffers(&mut self, completed: &mut Frame) {
        const MAX_SLOTS: usize = 4096;
        const MAX_SPARES: usize = 8;
        if completed.regs.capacity() <= MAX_SLOTS
            && self.reusable_guest_regs.len() < MAX_SPARES
        {
            let mut regs = std::mem::take(&mut completed.regs);
            regs.clear();
            self.reusable_guest_regs.push(regs);
        }
        if completed.args.capacity() <= MAX_SLOTS
            && self.reusable_guest_args.len() < MAX_SPARES
        {
            let mut args = std::mem::take(&mut completed.args);
            args.clear();
            self.reusable_guest_args.push(args);
        }
    }

    /// Recycle the top frame's empty-capacity storage and drop that frame IN
    /// PLACE, avoiding the full-`Frame` moves `Vec::pop` performs.
    ///
    /// `frames.pop()` copies the whole 712-byte `Frame` out to a stack
    /// temporary; the plain-return lane used that copy ONLY to call
    /// `recycle_guest_buffers`, so the copy (and the second one an
    /// `Option::take` added) was pure overhead. Here the two pooled buffers
    /// are taken straight out of the top frame and `truncate` runs the
    /// remaining drop glue at the frame's location, with no move. The
    /// capacity/spare limits and the clear-before-pool order are exactly
    /// `recycle_guest_buffers`', so the recycled buffers and the `Value`s
    /// dropped are identical.
    #[inline]
    fn recycle_top_frame_and_pop(&mut self) {
        const MAX_SLOTS: usize = 4096;
        const MAX_SPARES: usize = 8;
        let Some(idx) = self.frames.len().checked_sub(1) else {
            return;
        };
        // Eligibility is decided with released (temporary) borrows so the
        // `&mut self.frames` and `&mut self.reusable_*` accesses never overlap.
        let take_regs = self.frames[idx].regs.capacity() <= MAX_SLOTS
            && self.reusable_guest_regs.len() < MAX_SPARES;
        let take_args = self.frames[idx].args.capacity() <= MAX_SLOTS
            && self.reusable_guest_args.len() < MAX_SPARES;
        if take_regs {
            let mut regs = std::mem::take(&mut self.frames[idx].regs);
            regs.clear();
            self.reusable_guest_regs.push(regs);
        }
        if take_args {
            let mut args = std::mem::take(&mut self.frames[idx].args);
            args.clear();
            self.reusable_guest_args.push(args);
        }
        self.frames.truncate(idx);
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
    #[inline(always)]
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
        if module.functions.get(frame.func as usize).is_some_and(|f|crate::vm::ops_async::is_generator_name(&f.name)){
            let candidate=if let Some(f)=frame.self_closure.clone(){self.vm_get_prop(f,Value::String("prototype".into()))?}else{Value::Undefined};
            let is_async=module.functions.get(frame.func as usize).is_some_and(|f|crate::vm::ops_async::is_async_name(&f.name));
            let proto=match candidate {Value::Object(o)=>o,_=>self.builtin_proto_for(if is_async{"AsyncGenerator"}else{"Generator"})};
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
            Some(RetPromise::StackDispose(stack)) => {
                let outcome=self.vm_disposable_next(module,stack,None)?;
                self.finish_combinator_call(module,outcome)
            }
            Some(RetPromise::AsyncStackUse{stack,resource,stage}) => {
                let outcome=self.vm_async_stack_resume_use(module,stack,resource,stage,target)?;
                self.finish_combinator_call(module,outcome)
            }
            Some(RetPromise::StackUse{stack,resource}) => {
                let outcome=self.vm_disposable_accept_use(stack,resource,target)?;
                self.finish_combinator_call(module,outcome)
            }
            Some(RetPromise::Try(promise)) => {
                let outcome=self.vm_promise_try_finish(promise,Ok(target))?;
                self.finish_combinator_call(module,outcome)
            }
            Some(RetPromise::TryGuest{promise,resolve,..})=>{
                let outcome=self.vm_guest_promise_try_settle(module,promise,resolve,target)?;
                self.finish_combinator_call(module,outcome)
            }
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
            self.set_reg_step(dst, value, pc)?;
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
                        let home=self.vm_current_guest_realm();
                        let v = match if home==0 {self.vm_make_error(kind,msg)}
                            else {self.vm_make_error_for_realm(home,kind,msg)} {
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
    /// Generator-resume frame budget (see `MAX_BUILTIN_REENTRY`'s sibling
    /// `prepare_register_frame` guard).
    ///
    /// The four resume paths below install the parked body frame directly
    /// instead of going through `prepare_register_frame`, so a chain of
    /// generators that each `next()` the previous one grew `frames` without
    /// ever consulting the 8000-frame budget — the Rust stack died first
    /// (measured SIGABRT at ~28 000 levels; the guest-call guard is only in
    /// `ops_calls`). Consult the same budget here so such a chain ends in the
    /// ordinary catchable `RangeError` with the same text the guest-call
    /// guard uses.
    ///
    /// Every call site runs this **before** the parked frame is taken out of
    /// `suspended_gens`, so a refused resume leaves the generator exactly as
    /// it parked (a retry after the stack unwinds still works).
    fn gen_resume_budget(&self) -> Result<(), String> {
        if self.frames.len() >= 8000 {
            return Err("RangeError: Maximum call stack size exceeded".into());
        }
        Ok(())
    }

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
        self.gen_resume_budget()?;
        let mut s = self
            .suspended_gens
            .remove(&id)
            .ok_or("suspended generator vanished")?;
        // A delegated `yield*` parks on its compiler-owned selector: refresh it
        // to "next" and step over the marker so the delegation head calls the
        // inner `next` again (spec §15.5.1 step 5.a). Without this the kind
        // register would keep a stale throw/return from an earlier resume.
        let module = self
            .module
            .clone()
            .ok_or_else(|| "interpreter: no module installed".to_string())?;
        let delegate = self.gen_delegate_selector(&s, &module);
        if let Some(dst) = delegate {
            *s.frame
                .regs
                .get_mut(dst as usize)
                .ok_or("invalid delegation selector")? = Value::Int(0);
            s.frame.pc.offset += 1;
        }
        // The "start" sentinel means the body has not run yet: `next(v)` binds
        // nothing (spec §25.2 `GeneratorStart`).
        if s.yield_dst != GEN_START {
            if let Some(r) = s.frame.regs.get_mut(s.yield_dst as usize) {
                *r = value;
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

    /// The compiler-owned resume selector a delegated `yield*` emits immediately
    /// after its `Yield` (`lower_yield_star`). When the parked frame's next
    /// instruction is that selector, an abrupt completion is delivered as DATA
    /// (1 = throw, 2 = return) rather than being unwound, so the delegation
    /// head can ask the inner iterator for `throw`/`return` (spec §15.5.1
    /// steps 5.b and 5.c). A plain `yield` keeps the unwind path.
    fn gen_delegate_selector(&self, s: &SuspendedGen, module: &BytecodeModule) -> Option<Reg> {
        if s.yield_dst == GEN_START {
            return None;
        }
        match module
            .functions
            .get(s.frame.func as usize)
            .and_then(|f| f.instr_at(s.frame.pc))
        {
            Some(Instr::GetEnv { dst, name }) if matches!(
                s.frame.regs.get(*name as usize),
                Some(Value::String(k)) if k == "«delegate-resume-kind»"
            ) => Some(*dst),
            _ => None,
        }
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
        self.gen_resume_budget()?;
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
        let module = self
            .module
            .clone()
            .ok_or_else(|| "interpreter: no module installed".to_string())?;
        // A delegated `yield*` receives the throw as data: the selector is
        // armed with kind 1 and the body keeps running so the delegation head
        // can call the inner iterator's `throw` method (spec §15.5.1 5.b).
        let delegate = self.gen_delegate_selector(&s, &module);
        if let Some(dst) = delegate {
            *s.frame
                .regs
                .get_mut(dst as usize)
                .ok_or("invalid delegation selector")? = Value::Int(1);
            s.frame.pc.offset += 1;
            *s.frame
                .regs
                .get_mut(s.yield_dst as usize)
                .ok_or("invalid generator yield destination")? = e.clone();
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
        let mut r = if delegate.is_some() {
            Ok(())
        } else {
            self.unwind(&module, e)
        };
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
        self.gen_resume_budget()?;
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
        let module = self
            .module
            .clone()
            .ok_or_else(|| "interpreter: no module installed".to_string())?;
        // A delegated `yield*` receives the return as data: the selector is
        // armed with kind 2 and the body keeps running so the delegation head
        // can call the inner iterator's `return` method (spec §15.5.1 5.c).
        let delegate = self.gen_delegate_selector(&s, &module);
        if let Some(dst) = delegate {
            *s.frame
                .regs
                .get_mut(dst as usize)
                .ok_or("invalid delegation selector")? = Value::Int(2);
            s.frame.pc.offset += 1;
            *s.frame
                .regs
                .get_mut(s.yield_dst as usize)
                .ok_or("invalid generator yield destination")? = v.clone();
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
        // A return completion at the parked `Yield`: run covering finally
        // blocks (suspended via `pending_stack`), then complete the body.
        let mut r = if delegate.is_some() {
            Ok(())
        } else {
            self.completion_transfer(&module, Completion::Return, Some(v), None)
        };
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
        Ok((*q,state.to_string()))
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
            [Value::String(kind),value,target] => Ok(Some((kind.to_string(),value.clone(),target.clone()))),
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
        self.gen_resume_budget()?;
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

    /// Which instruction parked a `with` + `@@unscopables` check, and the
    /// destination register it writes. Read back from the caller frame
    /// rather than stored on the pending entry, so both parking sites share
    /// one resume path.
    pub(crate) fn with_pending_site(
        &self,
        module: &BytecodeModule,
    ) -> Result<(Reg, bool), String> {
        let f = self
            .frames
            .last()
            .ok_or("with unscopables resume without a caller frame")?;
        let func = module
            .functions
            .get(f.func as usize)
            .ok_or("with unscopables resume: caller func out of range")?;
        match func.instr_at(f.pc) {
            // A dynamic-scope lookup: the register receives the lookup's
            // RESULT (the binding's value, or a ReferenceError).
            Some(Instr::GetEnvStrict { dst, .. }) | Some(Instr::GetEnv { dst, .. }) => {
                Ok((*dst, true))
            }
            // The lowerer's presence check for a register local inside a
            // `with` body: the register receives a Bool.
            Some(Instr::Call { dst, .. }) => Ok((*dst, false)),
            // Everything below is an engine invariant, not a guest-level
            // error: an entry whose parked call was unwound and whose depth
            // happens to match again must never end the process, so the text
            // is kind-prefixed and therefore catchable.
            other => Err(format!(
                "TypeError: internal with-statement resume at an unexpected instruction: {other:?}"
            )),
        }
    }

    /// The parked `SetEnvStrict` write site: its `src` register carries the
    /// value the write stores. `None` when the parked instruction is not a
    /// write (a read lookup, or the lowerer's presence builtin) — those
    /// settle through `with_pending_site` instead.
    pub(crate) fn with_pending_write_site(
        &self,
        module: &BytecodeModule,
    ) -> Result<Option<Value>, String> {
        let f = self
            .frames
            .last()
            .ok_or("with unscopables resume without a caller frame")?;
        let func = module
            .functions
            .get(f.func as usize)
            .ok_or("with unscopables resume: caller func out of range")?;
        Ok(match func.instr_at(f.pc) {
            Some(Instr::SetEnvStrict { src, .. }) => Some(self.get_reg(*src)?),
            _ => None,
        })
    }

    /// True when the instruction that parked a `with` consultation is the
    /// SLOPPY `Instr::GetEnv` — the only parked site whose miss answers
    /// `undefined` instead of raising ReferenceError (`typeof x`, an
    /// undeclared global read). `GetEnvStrict` keeps ReferenceError, the
    /// `«with-allows-binding»` call answers presence only, and the
    /// `SetEnvStrict` write site has no result register.
    fn with_parked_site_is_sloppy(&self, module: &BytecodeModule) -> bool {
        let Some(f) = self.frames.last() else {
            return false;
        };
        module
            .functions
            .get(f.func as usize)
            .and_then(|func| func.instr_at(f.pc))
            .is_some_and(|i| matches!(i, Instr::GetEnv { .. }))
    }

    /// True when the top frame has nothing parked that `finish_call` would
    /// have to resume before delivering a callee's return value. Every test is
    /// a field read, and an ordinary call in ordinary code satisfies all of
    /// them, so the hot path below can deliver the value directly.
    #[inline]
    fn no_parked_continuation(&self) -> bool {
        let Some(caller) = self.frames.last() else { return false };
        caller.pending_collection.is_empty()
            && caller.pending_reflect.is_empty()
            && caller.pending_mcall.is_none()
            && caller.pending_iter_proto.is_none()
            && self.shadowrealm_pending.is_empty()
            && self
                .pending_with_unscopables
                .last()
                .map_or(true, |e| e.0 != self.frames.len())
    }

    /// The destination register of a call site whose return value is simply
    /// stored into `dst` and whose PC advances by one — the arm set below
    /// that is byte-for-byte identical for every listed opcode. `None` when
    /// the caller's continuation needs its own handling.
    #[inline]
    fn plain_return_dst(module: &BytecodeModule, func: u32, pc: Pc) -> Option<Reg> {
        match module.functions.get(func as usize)?.instr_at(pc)? {
            Instr::Call { dst, .. }
            | Instr::CallThis { dst, .. }
            | Instr::New { dst, .. }
            | Instr::GetProp { dst, .. }
            | Instr::GetPropConst { dst, .. }
            | Instr::GetElem { dst, .. }
            | Instr::SuperCall { dst, .. }
            | Instr::SuperMethodCall { dst, .. }
            | Instr::CallSpread { dst, .. }
            | Instr::CallThisSpread { dst, .. }
            | Instr::NewSpread { dst, .. }
            | Instr::GetEnvStrict { dst, .. }
            | Instr::GetEnv { dst, .. }
            | Instr::HasProp { dst, .. }
            | Instr::DelProp { dst, .. }
            | Instr::Eval { dst, .. }
            | Instr::Lt { dst, .. }
            | Instr::Le { dst, .. }
            | Instr::Gt { dst, .. }
            | Instr::Ge { dst, .. }
            | Instr::Add { dst, .. }
            | Instr::Sub { dst, .. }
            | Instr::Mul { dst, .. }
            | Instr::Div { dst, .. }
            | Instr::Mod { dst, .. }
            | Instr::Neg { dst, .. }
            | Instr::BitNot { dst, .. }
            | Instr::BitAnd { dst, .. }
            | Instr::BitOr { dst, .. }
            | Instr::BitXor { dst, .. }
            | Instr::Shl { dst, .. }
            | Instr::Shr { dst, .. }
            | Instr::UShr { dst, .. }
            | Instr::Pow { dst, .. }
            | Instr::ToNumber { dst, .. }
            | Instr::ToNumeric { dst, .. }
            | Instr::Eq { dst, .. }
            | Instr::Ne { dst, .. } => Some(*dst),
            _ => None,
        }
    }

    /// ["plain_return_dst"] memoised on the module-arena identity, the caller
    /// function index and the packed call-site PC. `plain_return_dst` reads
    /// only the immutable bytecode, so (arena, func, pc) determines its answer
    /// exactly; a stale key (a swapped module arena) simply misses and
    /// re-derives. This skips the `functions`/`blocks`/`instrs` chain plus the
    /// opcode match on every return to a repeated call site.
    #[inline]
    fn plain_return_dst_cached(
        &mut self,
        module: &BytecodeModule,
        func: u32,
        pc: Pc,
    ) -> Option<Reg> {
        if !self.callmemo_on {
            return Self::plain_return_dst(module, func, pc);
        }
        let mid = module as *const BytecodeModule as usize;
        let key = pc.to_u64();
        if let Some((m, f, p, d)) = self.ret_dst_memo {
            if m == mid && f == func && p == key {
                return d;
            }
        }
        let d = Self::plain_return_dst(module, func, pc);
        self.ret_dst_memo = Some((mid, func, key, d));
        d
    }

    fn finish_call(&mut self, module: &BytecodeModule, v: Value) -> Result<(), String> {
        use crate::vm::ops_async::BuiltinOutcome;
        let mut v=v;
        // Hot path: nothing parked on the caller and a plain `dst <- value`
        // continuation. The general body below performs the same checks one
        // by one (two `Vec::pop`s, two `Option::take`s, the ShadowRealm
        // cleanup scan and the with-unscopables test) before reaching the
        // identical `regs[dst] = v; step` arm, so this is a pure fast-forward
        // of the same semantics, not an alternative one.
        if self.no_parked_continuation() {
            // ONE frame resolution: the fast-forward needs the caller's PC and
            // its call-site destination. The destination is a pure function of
            // the caller's (arena, func, PC), so `plain_return_dst_cached`
            // memoises the instruction decode on the repeated call sites a
            // call-heavy loop touches.
            let site = self.frames.last().map(|f| (f.func, f.pc));
            let dst = site.and_then(|(func, ret_pc)| {
                self.plain_return_dst_cached(module, func, ret_pc)
                    .map(|dst| (dst, ret_pc))
            });
            if let Some((dst, ret_pc)) = dst {
                let stored = match self.frames.last_mut() {
                    Some(caller) => match caller.regs.get_mut(dst as usize) {
                        Some(slot) => {
                            Self::store_value(slot, v);
                            true
                        }
                        None => false,
                    },
                    None => false,
                };
                if !stored {
                    return Err("call dst out of range".into());
                }
                self.step(ret_pc);
                return Ok(());
            }
        }
        // A collection callback can itself call Reflect.get on a Proxy,
        // and that internal method can suspend twice: first to read the
        // Proxy handler's `get` trap, then to invoke it. On this nested path
        // the Reflect continuation is INSIDE the SetAlgebra continuation.
        // Resolve the innermost Reflect frame before delivering its value
        // to GetSetRecord; otherwise the trap *method* is mistaken for the
        // value of `.size` and ToNumber incorrectly throws on NaN.
        // Ordinary collection callbacks and standalone Reflect operations
        // preserve their existing dispatch order and optimized paths.
        if self.frames.last().is_some_and(|f|
            matches!(f.pending_collection.last(),
                Some(crate::vm::ops_classes::CollectionCallback::SetAlgebra(_)
                    | crate::vm::ops_classes::CollectionCallback::ArrayIterStep(_)
                    | crate::vm::ops_classes::CollectionCallback::GroupBy(_)
                    // The Array mutation lanes issue their indexed
                    // HasProperty/Get/Set/Delete as `Reflect.*` internal
                    // methods, so an inner Reflect continuation (a Proxy trap,
                    // a forwarded accessor, an object-valued `length` or a
                    // Proxy comparator) settles BEFORE the mutator resumes.
                    | crate::vm::ops_classes::CollectionCallback::ArrayMutation(_)
                    | crate::vm::ops_classes::CollectionCallback::ArraySort(_)
                    | crate::vm::ops_classes::CollectionCallback::ArrayCopyWithin(_)))
            && !f.pending_reflect.is_empty()) {
            while let Some(state)=self.frames.last_mut().and_then(|f|f.pending_reflect.pop()) {
                match self.resume_reflect(module,state,v)? {
                    crate::vm::ops_async::BuiltinOutcome::Direct(result)=>v=result,
                    crate::vm::ops_async::BuiltinOutcome::Pushed=>return Ok(()),
                    crate::vm::ops_async::BuiltinOutcome::Raise(reason)=>return self.unwind(module,reason),
                }
            }
        }
        // Complete the outer collection callback after its inner observable
        // operations have settled.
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
        // A parked ShadowRealm continuation on the frame that just received a
        // value: post-process it (GetWrappedValue / CopyNameAndLength /
        // ToString(specifier)) before the ordinary call-site delivery below.
        // Same pattern as pending_collection / pending_reflect above.
        if let Some(kind) = self.sr_take_pending() {
            match self.sr_resume(module, kind, v.clone())? {
                crate::vm::ops_async::BuiltinOutcome::Direct(result) => v = result,
                crate::vm::ops_async::BuiltinOutcome::Pushed => return Ok(()),
                crate::vm::ops_async::BuiltinOutcome::Raise(reason) => {
                    return self.unwind(module, reason)
                }
            }
        }
        // A `with` + `@@unscopables` check (or the getter that produced the
        // binding's value) just returned: settle the parked lookup. The
        // parked instruction's PC: the caller frame is parked AT it, so the
        // resumed check must advance past it exactly like the generic return
        // path below does.
        let with_ret_pc = self.frames.last().map(|f| f.pc);
        let with_parked = self
            .pending_with_unscopables
            .last()
            .map_or(false, |e| e.0 == self.frames.len());
        if with_parked {
            // A SLOPPY `GetEnv` site (`typeof x`, an undeclared global read)
            // answers `undefined` when no environment carries the name, while
            // `GetEnvStrict` raises ReferenceError. The resume path reads the
            // parked instruction only for its destination register, so it can
            // only raise the strict form; convert that one case back here.
            let sloppy = self.with_parked_site_is_sloppy(module);
            match self.resume_with_unscopables(module, v.clone(), with_ret_pc) {
                Ok(true) => return Ok(()),
                Ok(false) => {}
                Err(e) => {
                    let undefined_miss = e.starts_with("ReferenceError: ")
                        && e.ends_with(" is not defined");
                    if !(sloppy && undefined_miss) {
                        return Err(e);
                    }
                    // `resume_with_unscopables` already popped the entry and
                    // performed the outer walk, so the site is exactly where
                    // the `NotFound` arm of `Instr::GetEnv` leaves it.
                    if let Some(f) = self.frames.last() {
                        let dst = match module
                            .functions
                            .get(f.func as usize)
                            .and_then(|func| func.instr_at(f.pc))
                        {
                            Some(Instr::GetEnv { dst, .. }) => *dst,
                            _ => return Err(e),
                        };
                        self.set_reg(dst, Value::Undefined)?;
                        if let Some(pc) = with_ret_pc {
                            self.step(pc);
                        }
                        return Ok(());
                    }
                    return Err(e);
                }
            }
        }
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
                    Some(Instr::CallMethod { .. } | Instr::CallMethodSpread { .. } | Instr::CallMethodConst { .. }) => {
                        match pending_mcall {
                            Some((pdst, this_v, argv)) => {
                                self.exec_call(module, ret_pc, pdst, v, this_v, argv)?;
                            }
                            None => {
                                let dst = match func.instr_at(ret_pc) {
                                    Some(Instr::CallMethod { dst, .. })
                                    | Some(Instr::CallMethodSpread { dst, .. })
                                    | Some(Instr::CallMethodConst { dst, .. }) => *dst,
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
                    | Some(Instr::GetPropConst { dst, .. })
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
                    // A rooted relational ToPrimitive callback completed.
                    // Reflect has already converted operands and produced the
                    // comparison result; never repeat the observable coercion.
                    Some(Instr::Lt{dst,..}|Instr::Le{dst,..}|Instr::Gt{dst,..}|Instr::Ge{dst,..})=>{
                        let dst=*dst;
                        caller.regs.get_mut(dst as usize).ok_or("relational dst out of range")?;
                        caller.regs[dst as usize]=v;
                        self.step(ret_pc);
                    }
                    // `to_prop_key` on an object ran ToPrimitive. A primitive
                    // result is canonicalized into dst; an object result
                    // continues the chain (@@toPrimitive → toString → valueOf)
                    // or is a TypeError once every stage is exhausted. When the
                    // method was reached through a GETTER, `pending_mcall`
                    // carries the getter's return value as the method
                    // candidate (ES GetMethod = Get + IsCallable).
                    Some(Instr::ToPropKey { dst, .. }) => {
                        let dst = *dst;
                        let pushed = match pending_mcall {
                            Some((_, receiver, argv)) => {
                                self.tpk_use_method(module, dst, receiver, v, argv)?
                            }
                            None => self.finish_to_prop_key(module, dst, v)?,
                        };
                        if !pushed {
                            self.step(ret_pc);
                        }
                    }
                    // A parked ToPrimitive for an arithmetic / comparison
                    // opcode finished (`coerce.rs`): the coercion chain ran
                    // to completion and `v` is the op's own result, so it
                    // goes straight to dst without repeating any observable
                    // callback.
                    Some(Instr::Add { dst, .. }
                    | Instr::Sub { dst, .. }
                    | Instr::Mul { dst, .. }
                    | Instr::Div { dst, .. }
                    | Instr::Mod { dst, .. }
                    | Instr::Neg { dst, .. }
                    | Instr::BitNot { dst, .. }
                    | Instr::BitAnd { dst, .. }
                    | Instr::BitOr { dst, .. }
                    | Instr::BitXor { dst, .. }
                    | Instr::Shl { dst, .. }
                    | Instr::Shr { dst, .. }
                    | Instr::UShr { dst, .. }
                    | Instr::Pow { dst, .. }
                    | Instr::ToNumber { dst, .. }
                    | Instr::ToNumeric { dst, .. }
                    | Instr::Eq { dst, .. }
                    | Instr::Ne { dst, .. }) => {
                        let dst = *dst;
                        caller.regs.get_mut(dst as usize).ok_or("coerce dst out of range")?;
                        caller.regs[dst as usize] = v;
                        self.step(ret_pc);
                    }
                    // `set_prop` on an accessor invokes the setter; the op's
                    // result is the success Bool, not the setter's return.
                    Some(Instr::SetProp { dst, .. })
                    | Some(Instr::SetPropConst { dst, .. }) => {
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
                    // `instanceof` whose @@hasInstance handler (or the getter
                    // that produced it) was a guest call: the handler's return
                    // value is coerced, not stored raw (ES §13.5.2 step 4a).
                    Some(Instr::InstanceOf { dst, .. }) => {
                        let dst = *dst;
                        // A parked `prototype` getter: its result is the
                        // prototype to walk for, not the answer itself.
                        // Discard entries whose caller frame is gone (an
                        // unwind swallowed the getter) before matching.
                        while self.pending_iop.last().map_or(false, |e| e.0 != self.frames.len()) {
                            self.pending_iop.pop();
                        }
                        if let Some((_, _, l_v, _)) = self.pending_iop.pop() {
                            let target = self.vm_instanceof_prototype_value(v)?;
                            let answer = match &l_v {
                                Value::Object(inst) => self.vm_instanceof_walk(*inst, target)?,
                                _ => false,
                            };
                            self.set_reg(dst, Value::Bool(answer))?;
                            self.step(ret_pc);
                            return Ok(());
                        }
                        let handler_args = pending_mcall.map(|(_, this_v, argv)| (this_v, argv));
                        let answer = match handler_args {
                            // A getter produced the handler: dispatch it now.
                            Some((this_v, argv)) => {
                                if !self.vm_value_is_callable(&v) {
                                    return Err("TypeError: @@hasInstance is not callable".to_string());
                                }
                                match self.call_function_value(module, v, this_v, argv)? {
                                    BuiltinOutcome::Direct(res) => {
                                        crate::vm::helpers::to_boolean_heap(&self.heap, &res)
                                    }
                                    BuiltinOutcome::Pushed => return Ok(()),
                                    BuiltinOutcome::Raise(reason) => {
                                        self.unwind(module, reason)?;
                                        return Ok(());
                                    }
                                }
                            }
                            // The handler itself returned.
                            None => crate::vm::helpers::to_boolean_heap(&self.heap, &v),
                        };
                        self.set_reg(dst, Value::Bool(answer))?;
                        self.step(ret_pc);
                    }
                    // `set_env_strict` on a with-object setter invokes the
                    // setter; the write itself already happened, so the
                    // setter's return value is discarded.
                    Some(Instr::SetEnvStrict { .. }) => {
                        self.step(ret_pc);
                    }
                    // `using_bind` whose `@@dispose` was an accessor: the
                    // getter's result is the dispose method to validate.
                    Some(Instr::UsingBind { recv, method, src }) => {
                        let (recv, method, src) = (*recv, *method, *src);
                        let s = self.get_reg(src)?;
                        self.finish_using_bind(recv, method, s, v)?;
                        self.step(ret_pc);
                    }
                    // `dispose` whose method was a guest call: the result is
                    // discarded (spec Dispose ignores it).
                    Some(Instr::Dispose { .. }) => {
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
        // `clone_value` is the same clone with the trivial variants inlined:
        // `Value::clone` is outlined, so every scalar register read paid a
        // call plus an sret copy for a value that is a plain bit copy.
        f.regs
            .get(r as usize)
            .map(crate::vm::ops_objects::clone_value)
            .ok_or_else(|| Self::reg_oob(r))
    }

    /// Borrowed register read for opcodes that only *inspect* the operand
    /// (predicates, coercions, key/property names). Avoids the `Value` clone
    /// and its `Drop` that `get_reg` performs on every dispatch step; the
    /// borrow is released before any `&mut self` register write, so NLL ends
    /// it at the last read. Out-of-range and empty-frame cases keep the exact
    /// same hard `Err` as `get_reg` — no check is weakened.
    #[inline(always)]
    pub(crate) fn get_reg_ref(&self, r: Reg) -> Result<&Value, String> {
        let f = self.frames.last().ok_or("empty frame stack")?;
        f.regs.get(r as usize).ok_or_else(|| Self::reg_oob(r))
    }

    #[inline(always)]
    pub(crate) fn set_reg(&mut self, r: Reg, v: Value) -> Result<(), String> {
        let f = self.frames.last_mut().ok_or("empty frame stack")?;
        let slot = f.regs.get_mut(r as usize).ok_or_else(|| Self::reg_oob(r))?;
        Self::store_value(slot, v);
        Ok(())
    }

    /// `set_reg` + `step` fused. The dispatch loop ends almost every opcode
    /// with exactly this pair, and each half re-resolved `frames.last_mut()`
    /// (a length load, a bounds check and a pointer computation); one fused
    /// update does it once. Semantics are identical: the register write and
    /// the PC advance both still go through the same bounds-checked slots and
    /// the same `Pc::new(block, offset + 1)` fall-through rule.
    #[inline(always)]
    pub(crate) fn set_reg_step(&mut self, r: Reg, v: Value, pc: Pc) -> Result<(), String> {
        let f = self.frames.last_mut().ok_or("empty frame stack")?;
        let slot = f.regs.get_mut(r as usize).ok_or_else(|| Self::reg_oob(r))?;
        Self::store_value(slot, v);
        f.pc = Pc::new(pc.block, pc.offset + 1);
        Ok(())
    }

    /// Does `v` own a Rust allocation (an `Arc` or a `String`/`Box`)?
    ///
    /// Exactly the variants `ops_objects::clone_value` treats as non-trivial:
    /// every other `Value` is a plain scalar or an arena index (`Object`,
    /// `Symbol`, `Closure`), whose `Drop` is a no-op. `Value` has no manual
    /// `Drop` impl, so this discrimination is the whole of its drop glue.
    #[inline(always)]
    fn value_owns_allocation(v: &Value) -> bool {
        matches!(
            v,
            Value::String(_) | Value::Utf16String(_) | Value::BuiltinMethod { .. }
        )
    }

    /// Overwrite a register slot with `v` without paying the outlined
    /// `drop_glue::<Value>` call when the value being replaced owns nothing.
    ///
    /// The slot holds the same bytes either way; the only difference is that a
    /// replaced scalar (the overwhelmingly common case in a numeric or
    /// call-heavy loop) no longer costs an outlined call that reads one
    /// discriminant and returns. A replaced `String`/`Utf16String`/
    /// `BuiltinMethod` still runs its real `Drop`, so nothing leaks.
    #[inline(always)]
    fn store_value(slot: &mut Value, v: Value) {
        let old = std::mem::replace(slot, v);
        if Self::value_owns_allocation(&old) {
            drop(old);
        } else {
            // Provably a no-op drop: the replaced value owns no allocation.
            std::mem::forget(old);
        }
    }

    /// Advance to the next instruction; if the current block is exhausted,
    /// fall through to the next block in layout order.
    #[inline(always)]
    pub(crate) fn step(&mut self, pc: Pc) {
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
        // Borrowed operands: the comparison only reads them.
        let r = {
            let x = self.get_reg_ref(a)?;
            let y = self.get_reg_ref(b)?;
            self.vm_compare_primitive_values(op, x, y)?
        };
        self.set_reg(dst, Value::Bool(r))?;
        let pc=self.frames.last().ok_or("empty frame stack")?.pc;
        self.step(pc);
        Ok(())
    }

    /// Shared primitive comparison implementation used by both optimized
    /// immediate opcodes and the resumed ES ToPrimitive slow path.
    /// Shared primitive comparison implementation used by both optimized
    /// dispatch arms and the generic `cmp` helper.
    ///
    /// Takes `&self` (not `&mut self`): every operation it performs —
    /// `bigint_digits`, `to_prim_wrapper`, the pure `compare` — only reads
    /// the heap. That lets the hot comparison opcodes borrow both register
    /// operands in place instead of cloning two `Value`s per dispatch step.
    pub(crate) fn vm_compare_primitive_values(&self,op:CmpOp,x:&Value,y:&Value)->Result<bool,String>{
        // `bigint_digits` is also this VM's "is a BigInt primitive" test: a
        // BigInt box is an `Object` in the value model but a BigInt in ES.
        let dx=crate::vm::helpers::bigint_digits(&self.heap,x);
        let dy=crate::vm::helpers::bigint_digits(&self.heap,y);
        // ES §7.2.15 IsLooselyEqual steps 8–12 (and §7.2.13 step 2 for the
        // relational operators): when exactly ONE operand is an Object it is
        // converted with ToPrimitive and the comparison retried. Step 1
        // (`Type(x) is Type(y) and both are Objects` → IsStrictlyEqual) is
        // what makes the "exactly one" restriction mandatory — unwrapping both
        // sides would turn `Object(1n) == Object(1n)` (node: `false`,
        // identity) into `true`.
        //
        // The unwrap MUST use the heap: the heap-free `helpers::abstract_eq`
        // adapter reads the legacy wrapper registry and, for a BigInt wrapper,
        // answers the inner BigInt box — itself an `Object` here — so it falls
        // into its own still-an-object identity arm and `Object(1n) == 1` came
        // out `false` (node: `true`). A wrapper the heap does not know keeps
        // its previous answer: an ordinary object operand never reaches this
        // function (the opcode routes it through `vm::coerce`'s re-entrant
        // ToPrimitive), and a function's ToPrimitive is its own source text,
        // which no comparison here consumes.
        let x_is_obj=dx.is_none()&&self.reflect_object(x);
        let y_is_obj=dy.is_none()&&self.reflect_object(y);
        // `===`/`!==` never convert (§7.2.16 IsStrictlyEqual), so the unwrap
        // is limited to the converting operators: `Object(1n) === 1n` must stay
        // `false` (a wrapper and a BigInt are different types).
        let unwrap=x_is_obj!=y_is_obj
            &&!matches!(op,CmpOp::StrictEq|CmpOp::StrictNe);
        let xu=if unwrap&&x_is_obj{crate::vm::helpers::wrapper_prim(Some(&self.heap),x)}else{None};
        let yu=if unwrap&&y_is_obj{crate::vm::helpers::wrapper_prim(Some(&self.heap),y)}else{None};
        let (x,y)=(xu.as_ref().unwrap_or(x),yu.as_ref().unwrap_or(y));
        // The wrapped primitive can itself be a BigInt box, so the digits test
        // is re-run on the unwrapped operand. Without that, `Object(1n) == 1`
        // would hand the box to the heap-free `compare`/`abstract_eq`, whose
        // BigInt answer is an `Object` there and compares by identity (`false`).
        let dx=if unwrap&&x_is_obj{crate::vm::helpers::bigint_digits(&self.heap,x)}else{dx};
        let dy=if unwrap&&y_is_obj{crate::vm::helpers::bigint_digits(&self.heap,y)}else{dy};
        let r=match (dx,dy){
            (Some(a),Some(b))=>{
                match op{
                    CmpOp::Eq|CmpOp::StrictEq=>a==b,
                    CmpOp::Ne|CmpOp::StrictNe=>a!=b,
                    _=>{
                        crate::vm::ops_bigint::relational_digits(op,a,b)?
                    }
                }
            },
            (Some(_),None)|(None,Some(_)) if matches!(op,CmpOp::StrictEq|CmpOp::StrictNe)=>matches!(op,CmpOp::StrictNe),
            (Some(d),None)|(None,Some(d))=>{
                use std::cmp::Ordering::*;
                let left=dx.is_some();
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
            _=>compare(op,x,y)?,
        };
        Ok(r)
    }

    /// Initialize standard JavaScript builtins on the global environment object.
    /// This mirrors the reference interpreter's global scope initialization.
    fn init_standard_builtins(&mut self, global_env: Value) -> Result<(), String> {
        let Value::Object(genv) = global_env else {
            return Err("init_standard_builtins: global_env must be an object".into());
        };

        // Helper to set a builtin method on the global env
        let set_builtin = |interp: &mut Interpreter, name: &str, method: &str| -> Result<(), String> {
            interp.property_attrs.insert((genv.0,name.into()),(true,false,true));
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
            ("Iterator", "Iterator"),
            ("DisposableStack", "DisposableStack"),
            ("AsyncDisposableStack", "AsyncDisposableStack"),
            ("Map", "Map"),
            ("Set", "Set"),
            ("WeakMap", "WeakMap"),
            ("WeakSet", "WeakSet"),
            ("WeakRef", "WeakRef"),
            ("FinalizationRegistry", "FinalizationRegistry"),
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
        // Iterator is an intrinsic global constructor, not only an
        // identifier synthesized by the bytecode lowerer. Give the global
        // object a normal own data property with the standard attributes.
        self.property_attrs.insert((genv.0,"Iterator".into()),(true,false,true));

        // A real Test262 host agent object backed by OS threads and one VM
        // per agent. The default HOST prelude may retain it across `$262`
        // redeclaration; no AST fallback or emulated callback success.
        let host=self.vm_new_object()?;
        let agents=self.vm_new_object()?;
        for name in ["start","broadcast","getReport","receiveBroadcast","report",
                     "sleep","monotonicNow","leaving"] {
            let method=Value::BuiltinMethod{receiver:Box::new(Value::Null),
                method:format!("$262.agent.{name}")};
            self.vm_set_prop(agents.clone(),Value::String(name.into()),method)?;
        }
        self.vm_set_prop(host.clone(),Value::String("agent".into()),agents)?;
        self.vm_set_prop(global_env.clone(),Value::String("$262".into()),host)?;

        // Host globals (`console`, `queueMicrotask`) are installed at the END
        // of this function, after `set_value` exists — see the
        // "Host globals (node's host object surface)" block there.

        // ECMA-402 Intl namespace is a real non-callable object.
        self.vm_install_intl_global(global_env.clone())?;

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
        self.property_attrs.insert((genv.0,"Reflect".into()),(true,false,true));
        // Atomics is a materialized, non-callable global namespace.
        // Methods use the register VM and never call the AST interpreter.
        let Value::Object(atomics)=self.vm_new_object()? else{unreachable!()};
        for key in ["add","and","compareExchange","exchange","isLockFree",
                    "load","notify","or","pause","store","sub","wait",
                    "waitAsync","xor"] {
            self.shape_transition_add(atomics,key,
                Value::BuiltinMethod{receiver:Box::new(Value::Null),
                    method:format!("Atomics.{key}")})?;
            self.property_attrs.insert((atomics.0,key.into()),(true,false,true));
        }
        let symbol=format!("@@symbol:{}",
            crate::runtime::symbol::well_known_symbol("toStringTag").unwrap());
        self.shape_transition_add(atomics,&symbol,Value::String("Atomics".into()))?;
        self.property_attrs.insert((atomics.0,symbol),(false,false,true));
        set_value(self,"Atomics",Value::Object(atomics))?;
        self.property_attrs.insert((genv.0,"Atomics".into()),(true,false,true));
        // Math and JSON use the same ordinary namespace representation as
        // Reflect. Keep existing native implementations and descriptors.
        for (name,methods,constants) in [
            ("Math",&["abs","acos","acosh","asin","asinh","atan","atanh","atan2","cbrt","ceil","clz32","cos","cosh","exp","expm1","floor","fround","f16round","hypot","imul","log","log1p","log2","log10","max","min","pow","random","round","sign","sin","sinh","sqrt","tan","tanh","trunc","sumPrecise"][..],&["E","LN10","LN2","LOG10E","LOG2E","PI","SQRT1_2","SQRT2"][..]),
            ("JSON",&["parse","stringify","rawJSON","isRawJSON"][..],&[][..]),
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
            self.property_attrs.insert((genv.0,name.into()),(true,false,true));
        }


        // ShadowRealm (ES proposal): a real per-realm constructor object installed as
        // an ordinary global property, so `typeof ShadowRealm` is "function",
        // its own name/length/prototype descriptors are observable, and
        // `isConstructor(ShadowRealm)` answers true. Every other realm gets its
        // own through `realms::vm_materialize_realm_intrinsics`.
        let sr_ctor = self.sr_materialize()?;
        set_value(self, "ShadowRealm", Value::Object(sr_ctor))?;
        self.property_attrs
            .insert((genv.0, "ShadowRealm".into()), (true, false, true));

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
        self.property_attrs.insert((genv.0,"globalThis".into()),(true,false,true));
        set_value(self, "this", global_env)?;

        // --- Host globals (node's host object surface) ---
        //
        // Installed LAST, through the same `set_value`/`set_builtin` helpers as
        // every other global, so a prelude that already bound one of these
        // names is UPDATED in place (never duplicated):
        //
        //   * `console` — a namespace object holding exactly the Console
        //     members the VM implements: `log`/`info`/`debug` write to stdout
        //     and `warn`/`error` to stderr, each argument rendered by the same
        //     node-inspect renderer `print` uses
        //     (`ops_async::call_builtin`). node's `console` global is
        //     {writable, NON-enumerable, configurable} while its members are
        //     enumerable; the `property_attrs` rows below record exactly that
        //     (the tuple is (writable, enumerable, configurable)).
        //   * `queueMicrotask` — `HostEnqueuePromiseJob` on the VM's own
        //     promise job FIFO (`ops_async::call_builtin`), enumerable like
        //     node's.
        //
        // DECLINED, deliberately (documented in
        // /tmp/opencode/writer-hostenv/STATUS.md): `setTimeout`,
        // `clearTimeout`, `setInterval`, `clearInterval` and `setImmediate`
        // need a real event loop over wall-clock time (node also keeps the
        // process alive for a live interval), and `structuredClone` needs
        // node's exactly-specified clone graph. A timer that fires out of
        // order or a clone that shares a reference is a WRONG ANSWER, so those
        // names stay `undefined` rather than being approximated. The rest of
        // node's Console members (`dir`, `table`, `group*`, `time*`, `count*`,
        // `trace`, `assert`, `clear`) are likewise left undefined instead of
        // half-implemented.
        //
        // `print` stays a bare host binding and is NOT installed on
        // globalThis: node has no `print` at all, so `typeof globalThis.print`
        // is `"undefined"` there, and matching node's global object is what
        // keeps `Object.keys(globalThis)` comparable.
        let console_obj = self.vm_new_object()?;
        let Value::Object(co) = console_obj else { unreachable!() };
        for name in ["log", "info", "debug", "warn", "error"] {
            self.shape_transition_add(
                co,
                name,
                Value::BuiltinMethod {
                    receiver: Box::new(Value::Null),
                    method: format!("console.{name}"),
                },
            )?;
            self.property_attrs
                .insert((co.0, name.into()), (true, true, true));
        }
        // node's `console[Symbol.toStringTag]` is "console"
        // ({writable:false, enumerable:false, configurable:true}), which is
        // what makes `Object.prototype.toString.call(console)` answer
        // "[object console]".
        let console_tag = format!(
            "@@symbol:{}",
            crate::runtime::symbol::well_known_symbol("toStringTag").unwrap()
        );
        self.shape_transition_add(co, &console_tag, Value::String("console".into()))?;
        self.property_attrs
            .insert((co.0, console_tag), (false, false, true));
        set_value(self, "console", Value::Object(co))?;
        self.property_attrs
            .insert((genv.0, "console".into()), (true, false, true));
        set_builtin(self, "queueMicrotask", "queueMicrotask")?;
        self.property_attrs
            .insert((genv.0, "queueMicrotask".into()), (true, true, true));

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

/// Kill switch for the typed-array element-read lane in
/// `Interpreter::get_prop_dispatch`.
///
/// Default ON. `JX_TA_READ_LANE=0` sends every `view[index]` read back to the
/// generic walk, so ONE artifact can be A/B-ed against itself: both arms answer
/// the same value by construction (see the lane comment), and the measured
/// delta is exactly the cost of the two buffer resolutions the lane removes.
#[inline]
fn ta_read_lane_enabled() -> bool {
    static LANE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LANE.get_or_init(|| {
        std::env::var_os("JX_TA_READ_LANE").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

/// Diagnostic kill switch for the decoded epoch's pure scalar lanes
/// (`CheckBase`, primitive `ToPropKey`, scalar `ToNumeric`, dense element
/// `GetProp`).
///
/// Default ON. `JX_VM_EPOCH_LANES=0` routes those four opcodes back to the
/// canonical delegated path, so ONE artifact can be A/B'd against itself: the
/// two arms differ only in a predictable register test, and the measured
/// delta is exactly the cost of the extra dispatches the lanes remove.
/// Resolved once per epoch entry, never per instruction.
#[inline]
fn epoch_lanes_enabled() -> bool {
    static LANES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LANES.get_or_init(|| {
        std::env::var_os("JX_VM_EPOCH_LANES").as_deref()
            != Some(std::ffi::OsStr::new("0"))
    })
}

/// Diagnostic kill switch for the decoded epoch's two pair fusions
/// (`ToNumeric` + scalar-binary follower, and comparison + `Jcc`).
///
/// Default ON. `JX_VM_PAIRS=0` runs every one of those instructions through its
/// own dispatch, exactly as the pre-fusion epoch did, so ONE artifact can be
/// A/B'd against itself: the two arms differ only in a predictable register
/// test, and the measured delta is exactly the cost of the dispatches the
/// fusion removes. The opcode census is identical in both arms (a fused
/// follower is counted in the dispatch that consumes it), so `JX_VM_OPCOUNTS`
/// output is byte-identical either way — the fusion changes how many
/// decode-and-dispatch rounds an instruction stream costs, never what runs.
/// Resolved once per epoch entry, never per instruction.
#[inline]
fn epoch_pairs_enabled() -> bool {
    static PAIRS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PAIRS.get_or_init(|| {
        std::env::var_os("JX_VM_PAIRS").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

/// Diagnostic kill switch for the decoded epoch's dense-read triple fusion
/// (`CheckBase` + primitive `ToPropKey` + dense `GetProp`, the `a[i]` idiom).
///
/// Default ON. `JX_VM_EPOCH_TRIPLE=0` runs those three opcodes through their
/// own dispatches exactly as before, so ONE artifact can be A/B'd against
/// itself: the two arms differ only in a predictable register test, and the
/// measured delta is exactly the cost of the two dispatches the fusion
/// removes. The opcode census is identical in both arms (a fused follower is
/// counted in the dispatch that consumes it), so `JX_VM_OPCOUNTS` output is
/// byte-identical either way — the fusion changes how many decode-and-dispatch
/// rounds an instruction stream costs, never what runs. Resolved once per epoch
/// entry, never per instruction.
#[inline]
fn epoch_triple_enabled() -> bool {
    static TRIPLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRIPLE.get_or_init(|| {
        std::env::var_os("JX_VM_EPOCH_TRIPLE").as_deref()
            != Some(std::ffi::OsStr::new("0"))
    })
}

/// Diagnostic kill switch for the plain-return call-path lane.
///
/// Default ON. `JX_VM_CALLFAST=0` routes every `Ret` through the canonical
/// `completion_transfer` → `pop_return` chain, so ONE artifact can be A/B'd
/// against itself: the two arms differ only in the plain-frame predicate of
/// [`Interpreter::fast_plain_return_applies`], and the measured delta is
/// exactly the cost of that chain on the ordinary return path.
/// Resolved once, never per instruction.
#[inline]
fn call_fast_enabled() -> bool {
    static CALLFAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CALLFAST.get_or_init(|| {
        std::env::var_os("JX_VM_CALLFAST").as_deref()
            != Some(std::ffi::OsStr::new("0"))
    })
}

/// Register-call memoisation enabled (default ON). `JX_VM_CALLMEMO=0`
/// re-derives `plain_return_dst` and the plain-closure shape classification
/// on every call, so ONE artifact A/Bs against itself. Resolved once.
#[inline]
fn callmemo_enabled() -> bool {
    static CALLMEMO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CALLMEMO.get_or_init(|| {
        std::env::var_os("JX_VM_CALLMEMO").as_deref()
            != Some(std::ffi::OsStr::new("0"))
    })
}

/// ToBoolean for every value shape whose answer needs no heap access, or
/// `None` for the shapes that do.
///
/// `helpers::to_boolean_heap` answers exactly `coercion::to_boolean` for every
/// non-`Object` value — its `BigInt` probe (`bigint_digits`) returns `None`
/// for anything that is not a `Value::Object` — and `to_boolean`'s only extra
/// step is the `$262.IsHTMLDDA` case, which matches only a
/// `Value::BuiltinMethod`. So for the primitive shapes below this table is
/// literally the canonical function, and the `Object` / `Symbol` / `Closure` /
/// `BuiltinMethod` / `TdzSentinel` shapes keep the canonical helper. It never
/// throws and never touches the heap.
#[inline(always)]
fn scalar_truth(v: &Value) -> Option<bool> {
    let truth = match v {
        Value::Bool(b) => Some(*b),
        Value::Int(i) => Some(*i != 0),
        Value::Float(f) | Value::Number(f) => Some(*f != 0.0 && !f.is_nan()),
        Value::Undefined | Value::Null => Some(false),
        Value::String(s) => Some(!s.is_empty()),
        Value::Utf16String(u) => Some(!u.is_empty()),
        Value::Object(_) | Value::Symbol(_) | Value::Closure { .. }
        | Value::BuiltinMethod { .. } | Value::TdzSentinel => None,
    };
    #[cfg(test)]
    if truth.is_some() {
        note_lane2_hit();
    }
    truth
}

/// The property key that is already canonical, or `None`.
///
/// `property_key::primitive_key` is the identity for `String` and `Int`, and
/// `helpers::to_prop_key` only rewrites a `Symbol` (and rejects
/// `Utf16String`) on top of it — so for these two shapes the canonical
/// `ToPropKey` answer is exactly this value, and the pair of outlined helper
/// calls it elides can neither allocate nor throw. Every other shape
/// declines to the unchanged canonical path.
#[inline(always)]
fn canonical_prop_key(v: &Value) -> Option<Value> {
    match v {
        v @ (Value::Int(_) | Value::String(_)) => {
            #[cfg(test)]
            note_lane2_hit();
            Some(crate::vm::ops_objects::clone_value(v))
        }
        _ => None,
    }
}

/// Test-only reachability proof for the `JX_VM_EPOCH_LANES2` lanes: a lane
/// that silently never fires would make an A/B comparison vacuous. Counted
/// per thread (each test runs on its own), and compiled out of every
/// non-test build, so the release hot path carries no counter at all.
#[cfg(test)]
thread_local! {
    static LANE2_HITS: std::cell::Cell<u64> = std::cell::Cell::new(0);
}

thread_local! {
    /// Direct-mapped slot cache for the decoded epoch's global-env own-data
    /// read: `(object id, shape id, slot)`. See
    /// [`Interpreter::epoch_global_env_own_data_read`].
    static GLOBAL_ENV_SLOT: std::cell::RefCell<[(u64, u32, u32); 16]> =
        std::cell::RefCell::new([(u64::MAX, u32::MAX, 0); 16]);
}

#[inline]
fn global_env_slot_index(obj: usize, name: &str) -> usize {
    let mut h = (obj as u32) ^ 0x811c_9dc5;
    for &b in name.as_bytes() {
        h = (h ^ b as u32).wrapping_mul(0x0100_0193);
    }
    (h as usize) & 15
}

#[cfg(test)]
#[inline(always)]
fn note_lane2_hit() {
    LANE2_HITS.with(|c| c.set(c.get() + 1));
}

/// Lane hits observed on THIS thread (tests only).
#[cfg(test)]
pub(crate) fn lane2_hits() -> u64 {
    LANE2_HITS.with(|c| c.get())
}

/// Exact-`Int32` leaf of `num_binop` for a pair of `Value::Int` operands.
///
/// Bit-identical to `vm::helpers::num_binop`'s `(Int, Int)` arm — same
/// `int_or_float` widening, the same `Mul`/`Mod` negative-zero rules, and
/// the same `y == 0` `Div`/`Mod` cases (`x as f64 / 0.0`, `NaN`) — which the
/// differential test `int_lane_matches_num_binop` pins against the canonical
/// helper over the i32 corner set. It is never reached for any other operand
/// shape, so no ToPrimitive, BigInt, string, allocation or throwing path is
/// reachable from it, and the canonical arm's error set is unchanged.
#[inline]
fn int_num_binop(op: NumOp, x: i32, y: i32) -> Value {
    #[cfg(test)]
    note_lane2_hit();
    #[inline(always)]
    fn widen(i: i64) -> Value {
        if i >= i32::MIN as i64 && i <= i32::MAX as i64 {
            Value::Int(i as i32)
        } else {
            Value::Float(i as f64)
        }
    }
    // Widen to i64 first: every i32 product/sum/difference is exact there, so
    // the `wrapping_*` the canonical helper uses can never wrap differently.
    let (x, y) = (x as i64, y as i64);
    match op {
        NumOp::Add => widen(x + y),
        NumOp::Sub => widen(x - y),
        NumOp::Mul if (x == 0 && y < 0) || (y == 0 && x < 0) => Value::Float(-0.0),
        NumOp::Mul => widen(x * y),
        NumOp::Div if y == 0 => Value::Float(x as f64 / 0.0),
        NumOp::Div => Value::Float(x as f64 / y as f64),
        NumOp::Mod if y == 0 => Value::Float(f64::NAN),
        NumOp::Mod => {
            let rem = x % y;
            if rem == 0 && x < 0 {
                Value::Float(-0.0)
            } else {
                widen(rem)
            }
        }
    }
}

/// The scalar-numeric operand set the generic arithmetic arm admits.
/// Identical predicate to the one inside `fused_numeric_binop_step`.
#[inline]
fn scalar_num(v: &Value) -> Option<Value> {
    match v {
        Value::Int(x) => Some(Value::Int(*x)),
        Value::Float(x) => Some(Value::Float(*x)),
        Value::Number(x) => Some(Value::Number(*x)),
        _ => None,
    }
}

/// The exact-Int32 result of a bitwise or comparison opcode on two `Int`
/// operands. Bit-identical to the canonical arms: `bit_binop`'s integer
/// results (`vm/helpers.rs`) and `fused_int_binop_step`'s comparison
/// closures. `UShr` keeps the unsigned widening rule — a result above
/// `i32::MAX` is stored as a `Float`, never wrapped.
#[inline]
fn int_fast_binop(op: Opcode, x: i32, y: i32) -> Value {
    match op {
        Opcode::BitAnd => Value::Int(x & y),
        Opcode::BitOr => Value::Int(x | y),
        Opcode::BitXor => Value::Int(x ^ y),
        Opcode::Shl => Value::Int(x.wrapping_shl(y as u32)),
        Opcode::Shr => Value::Int(x.wrapping_shr(y as u32)),
        Opcode::UShr => {
            let unsigned = (x as u32).wrapping_shr(y as u32);
            if unsigned <= i32::MAX as u32 {
                Value::Int(unsigned as i32)
            } else {
                Value::Float(unsigned as f64)
            }
        }
        Opcode::Lt => Value::Bool(x < y),
        Opcode::Le => Value::Bool(x <= y),
        Opcode::Gt => Value::Bool(x > y),
        Opcode::Ge => Value::Bool(x >= y),
        Opcode::Eq => Value::Bool(x == y),
        Opcode::Ne => Value::Bool(x != y),
        Opcode::StrictEq => Value::Bool(x == y),
        Opcode::StrictNe => Value::Bool(x != y),
        _ => Value::Undefined,
    }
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

    #[test]
    fn running_generator_is_a_moving_gc_root() {
        let mut vm=Interpreter::new();
        let shape=vm.object_shape();
        for _ in 0..3000 {vm.heap.allocate(shape,1);}
        let active=vm.heap.allocate(shape,1);
        vm.heap.get_mut(active).fields[0]=Value::Int(8123);
        vm.gen_run=Some(active.0);
        assert!(!vm.frames.iter().any(|f| f.gc_roots().contains(&active)));
        let stats=vm.collect_garbage(&[]);
        assert!(stats.compacted,"the live generator must actually move");
        let moved=ObjectRef(vm.gen_run.expect("active generator was lost"));
        assert_ne!(moved,active);
        assert_eq!(vm.heap.get(moved).fields[0],Value::Int(8123));
    }
}

#[cfg(test)]
mod agent3_template_site_gc_tests {
    use super::*;

    #[test]
    fn template_cooked_and_raw_are_traced_and_remapped_through_compaction() {
        let mut vm=Interpreter::new();
        let shape=vm.object_shape();
        // Create unrooted predecessors so moving collection cannot pass just
        // by preserving every identity without actually relocating objects.
        for _ in 0..3000 { vm.heap.allocate(shape,1); }
        let cooked=vm.vm_array_from_values(vec![Value::String("hello".into())])
            .expect("cooked literal");
        let raw=vm.vm_array_from_values(vec![Value::String("h\\\\ello".into())])
            .expect("raw literal");
        let original=vm.vm_template_get_object(vec![
            Value::String("site-1".into()),cooked,raw
        ]).expect("make tagged template object");
        let Value::Object(before)=&original else{panic!("template object must be an array")};
        let before=*before;
        assert_eq!(vm.template_registry.get("site-1"),Some(&original));
        assert_eq!(vm.vm_object_integrity(original.clone(),"isFrozen").unwrap(),Value::Bool(true));

        let stats=vm.collect_garbage(&[]);
        assert!(stats.compacted,"collection must genuinely compact");
        let after=vm.template_registry.get("site-1")
            .cloned().expect("template registry must preserve owner");
        let Value::Object(moved)=after.clone() else{panic!("cached object must remain on heap")};
        assert_ne!(before,moved,"template object must relocate during compaction");
        assert_eq!(vm.vm_get_prop(after.clone(),Value::String("0".into())).unwrap(),
                   Value::String("hello".into()));
        let raw_after=vm.vm_get_prop(after.clone(),Value::String("raw".into()))
            .expect("relocated .raw property must still exist");
        assert_eq!(vm.vm_get_prop(raw_after.clone(),Value::String("0".into())).unwrap(),
                   Value::String("h\\\\ello".into()));
        assert_eq!(vm.vm_object_integrity(raw_after,"isFrozen").unwrap(),Value::Bool(true));
        assert_eq!(vm.vm_object_integrity(after.clone(),"isFrozen").unwrap(),Value::Bool(true));

        // New literal arrays are discarded when the source site has already
        // been cached. This proves a stable spec GetTemplateObject identity.
        let new_cooked=vm.vm_array_from_values(vec![Value::String("wrong".into())]).unwrap();
        let new_raw=vm.vm_array_from_values(vec![Value::String("wrong raw".into())]).unwrap();
        let another=vm.vm_template_get_object(vec![
            Value::String("site-1".into()),new_cooked,new_raw
        ]).unwrap();
        assert_eq!(after,another);
    }
}

#[cfg(test)]
mod callmach_fast_tests {
    use super::*;

    /// Parse + lower + verify one program, so the tests below run against the
    /// real bytecode arena the driver builds.
    fn module(src: &str) -> BytecodeModule {
        let prog = crate::frontend::parse(src).expect("parse");
        let lowered =
            crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&prog).expect("lower");
        crate::vm::verify_module(&lowered.module).expect("verify");
        lowered.module
    }

    /// The plain-return predicate must agree with the generator/async markers
    /// `call_flags_for` reads, for EVERY function of a program that contains
    /// both kinds — and it must keep agreeing when the one-entry memo is
    /// thrashed by alternating function ids (the memo is keyed, so a stale
    /// answer is impossible).
    #[test]
    fn ret_is_plain_agrees_with_call_flags_for_every_function() {
        // The arena MUST be installed on the interpreter: `call_flags_for`
        // derives the generator/async flags from `self.module` (its own cache
        // key and its own name-marker lookup), while `ret_is_plain` takes the
        // arena it is handed. With `self.module == None` every function looked
        // ordinary to BOTH sides, so this test compared `true` with `true` for
        // every function and never touched a generator — the vacuous agreement
        // this version pins down instead.
        let m = Rc::new(module(
            "function plain(a){return a+1;} \
             function* gen(){yield 1;} \
             async function asy(){return 2;} \
             const arrow = x => x*2; \
             class K { m(){return 3;} } \
             plain(1); [...gen()].length; asy(); arrow(2); new K().m();",
        ));
        let mut vm = Interpreter::new();
        vm.module = Some(Rc::clone(&m));
        let mut plain = 0;
        let mut special = 0;
        for _ in 0..3 {
            for (i, f) in m.functions.iter().enumerate() {
                let flags = vm.call_flags_for(i);
                let want = !flags.is_gen && !flags.is_async;
                assert_eq!(
                    vm.ret_is_plain(m.as_ref(), i as u32),
                    want,
                    "function {i} ({}) classified wrongly",
                    f.name
                );
                if want {
                    plain += 1;
                } else {
                    special += 1;
                }
            }
        }
        assert!(plain > 0, "program must contain an ordinary body");
        assert!(special > 0, "program must contain a generator/async body");
        // The markers must be seen through the SOURCE-visible kinds, not by
        // accident: `gen` is a generator and `asy` an async function.
        let marked = |needle: &str| {
            m.functions.iter().any(|f| f.name.contains(needle))
        };
        assert!(marked("«gen»"), "the generator's name marker is missing");
        assert!(marked("«async»"), "the async function's name marker is missing");
    }

    /// Running the same program with the lane ON and OFF must give the same
    /// result and leave the same frame/pending-stack state: the lane keeps
    /// `pending_stack` parallel to `frames` exactly like `sync_pending` does.
    ///
    /// It also proves the lane is REACHABLE — `push` never pads
    /// `pending_stack` (padding is lazy), so a predicate that demanded
    /// one-slot-per-frame equality would silently never fire; the hit counter
    /// pins that it does fire, and that the canonical arm fires it zero times.
    #[test]
    fn both_arms_run_identically_and_leave_lockstep_state() {
        let m = module(
            "function f(n){ if(n===0) return 0; return 1+f(n-1); } \
             function tidy(n){ try { return f(n); } finally { } } \
             function* g(n){ yield n; return n+1; } \
             var s=0; for(var i=0;i<20;i++){ s+=tidy(i); const it=g(i); s+=it.next().value; } s;",
        );
        let mut results = Vec::new();
        for fast in [true, false] {
            let mut vm = Interpreter::new();
            vm.call_fast_on = fast;
            let value = vm.run(&m).expect("run");
            assert!(vm.frames.is_empty(), "frame stack must be empty after the run");
            assert!(
                vm.pending_stack.is_empty(),
                "suspended-completion stack must be empty after the run (fast={fast})"
            );
            if fast {
                assert!(
                    vm.fast_return_hits > 40,
                    "the plain-return lane never fired ({} hits): the predicate is \
                     unreachable, so the lane is a silent no-op",
                    vm.fast_return_hits
                );
            } else {
                assert_eq!(vm.fast_return_hits, 0, "the canonical arm took the lane");
            }
            results.push(format!("{value:?}"));
        }
        assert_eq!(results[0], results[1], "the two arms disagreed");
    }
}

#[cfg(test)]
mod dispatch2_lane_tests {
    use super::*;

    /// Parse + lower + verify one program, so the tests below run against the
    /// real bytecode arena the driver builds (same harness as
    /// `callmach_fast_tests`).
    fn module(src: &str) -> BytecodeModule {
        let prog = crate::frontend::parse(src).expect("parse");
        let lowered =
            crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&prog).expect("lower");
        crate::vm::verify_module(&lowered.module).expect("verify");
        lowered.module
    }

    /// Canonical textual form of a value, so `-0` and `0`, and `NaN` and
    /// `NaN`, compare the way the spec does rather than the way `PartialEq`
    /// does (`Float(-0.0) == Float(0.0)` and `NaN != NaN`).
    fn canon(v: &Value) -> String {
        match v {
            Value::Float(f) if f.is_nan() => "float:nan".to_string(),
            Value::Float(f) if *f == 0.0 => {
                format!("float:zero(sign_negative={})", f.is_sign_negative())
            }
            other => format!("{other:?}"),
        }
    }

    /// The exact-`Int32` lane must answer exactly what the canonical helper
    /// answers for EVERY i32 corner pair and every operator — including the
    /// `Div`/`Mod` zero cases and the two negative-zero rules that `PartialEq`
    /// cannot see.
    #[test]
    fn int_lane_matches_num_binop() {
        let corners = [
            i32::MIN,
            i32::MIN + 1,
            -65536,
            -1000,
            -7,
            -3,
            -2,
            -1,
            0,
            1,
            2,
            3,
            7,
            1000,
            65536,
            i32::MAX - 1,
            i32::MAX,
        ];
        let mut checked = 0usize;
        for &x in &corners {
            for &y in &corners {
                for op in [
                    crate::vm::helpers::NumOp::Add,
                    crate::vm::helpers::NumOp::Sub,
                    crate::vm::helpers::NumOp::Mul,
                    crate::vm::helpers::NumOp::Div,
                    crate::vm::helpers::NumOp::Mod,
                ] {
                    let want = crate::vm::helpers::num_binop(op, Value::Int(x), Value::Int(y))
                        .expect("the (Int, Int) arm never throws");
                    let got = int_num_binop(op, x, y);
                    assert_eq!(
                        canon(&got),
                        canon(&want),
                        "int lane disagreed with num_binop for {op:?}({x}, {y})"
                    );
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, corners.len() * corners.len() * 5);
        // The two rules a value-equality assertion would hide.
        assert!(matches!(int_num_binop(crate::vm::helpers::NumOp::Mul, 0, -5),
                         Value::Float(f) if f == 0.0 && f.is_sign_negative()));
        assert!(matches!(int_num_binop(crate::vm::helpers::NumOp::Mod, -4, 2),
                         Value::Float(f) if f == 0.0 && f.is_sign_negative()));
        assert!(matches!(int_num_binop(crate::vm::helpers::NumOp::Div, 1, 0),
                         Value::Float(f) if f == f64::INFINITY));
    }

    /// The scalar truth lane must equal the canonical heap-aware ToBoolean on
    /// every shape it admits, and must decline exactly the shapes that can need
    /// the heap (`Object`/`Symbol`/`Closure`/`BuiltinMethod`) or the HTMLDDA
    /// test.
    #[test]
    fn truth_lane_matches_to_boolean_heap() {
        let vm = Interpreter::new();
        for v in [
            Value::Bool(true),
            Value::Bool(false),
            Value::Int(0),
            Value::Int(1),
            Value::Int(-1),
            Value::Int(i32::MIN),
            Value::Float(0.0),
            Value::Float(-0.0),
            Value::Float(f64::NAN),
            Value::Float(2.5),
            Value::Number(0.0),
            Value::Number(-1.5),
            Value::Null,
            Value::Undefined,
            Value::String("".into()),
            Value::String("x".into()),
            Value::Utf16String(vec![0x41u16].into()),
            Value::Utf16String(Vec::new().into()),
        ] {
            let want = crate::vm::helpers::to_boolean_heap(&vm.heap, &v);
            assert_eq!(
                scalar_truth(&v),
                Some(want),
                "truth lane disagreed with to_boolean_heap for {v:?}"
            );
        }
        // Declined shapes: the lane must leave them to the canonical helper.
        for v in [Value::TdzSentinel, Value::Symbol(2)] {
            assert!(
                scalar_truth(&v).is_none(),
                "truth lane admitted a shape it must decline: {v:?}"
            );
        }
    }

    /// The property-key lane must equal the canonical `ToPropKey` on the two
    /// admitted shapes and decline everything else (notably `Symbol`, which
    /// the canonical helper rewrites, and `Utf16String`, which it rejects).
    #[test]
    fn key_lane_matches_to_prop_key() {
        for v in [
            Value::Int(0),
            Value::Int(-7),
            Value::Int(i32::MAX),
            Value::String("".into()),
            Value::String("length".into()),
            Value::String("0".into()),
            Value::Symbol(3),
            Value::Bool(true),
            Value::Null,
            Value::Undefined,
            Value::Float(1.5),
            Value::Float(2.0),
        ] {
            let want = crate::vm::helpers::to_prop_key(v.clone());
            match canonical_prop_key(&v) {
                Some(got) => {
                    let want = want.expect("the admitted shapes never throw");
                    assert_eq!(canon(&got), canon(&want), "key lane disagreed for {v:?}");
                }
                None => assert!(
                    !matches!(v, Value::Int(_) | Value::String(_)),
                    "key lane declined a shape it claims to admit: {v:?}"
                ),
            }
        }
    }

    /// The whole point: running the SAME program with `JX_VM_EPOCH_LANES2` on
    /// and off must produce the same answer (or the same error text), and the
    /// lane must actually fire on the on arm and never on the off arm — a
    /// lane that silently never fires would make the A/B vacuous.
    #[test]
    fn both_arms_agree_and_the_lane_fires() {
        let m = module(
            // Int arithmetic (all five ops), Int/Bool ToBoolean through `if`,
            // Int and String property keys through `o[k]` and `a[i]`, and the
            // negative-zero / division-by-zero edges the lane re-derives.
            "function f(){ \
               var o = { 0: 'zero', 1: 'one', x: 'ex' }; \
               var a = [10, 20, 30]; \
               var s = 0, str = ''; \
               for (var i = 0; i < 6; i++) { s = (s + i) % 7; str += o[i % 3]; } \
               for (var j = 0; j < 3; j++) { s += a[j]; } \
               var k = 'x'; str += o[k]; \
               if (s) { str += 'T'; } else { str += 'F'; } \
               if (0) { str += 'Y'; } else { str += 'N'; } \
               var z = 0 * -1; if (1 / z === -Infinity) { str += 'Z'; } \
               var d = 1 / 0; if (d === Infinity) { str += 'I'; } \
               var n = 5 % 0; if (n !== n) { str += 'Q'; } \
               return str + ':' + s; \
             } \
             f();",
        );
        let mut arms = Vec::new();
        for fast in [true, false] {
            let before = lane2_hits();
            let mut vm = Interpreter::new();
            vm.epoch_lanes2 = fast;
            let result = vm.run(&m);
            let after = lane2_hits();
            assert!(vm.frames.is_empty(), "frame stack must be empty after the run");
            if fast {
                assert!(
                    after > before,
                    "the lanes2 arm never fired ({} hits): the A/B would be vacuous",
                    after - before
                );
            } else {
                assert_eq!(
                    after, before,
                    "the canonical arm took a lanes2 lane ({} hits)",
                    after - before
                );
            }
            arms.push(match result {
                Ok(v) => canon(&v),
                Err(e) => format!("Err({e})"),
            });
        }
        assert_eq!(arms[0], arms[1], "the two arms disagreed");
        assert!(arms[0].contains("zero"), "unexpected result: {}", arms[0]);
    }

    /// Epoch purity: the lanes must never be able to see a stale decode. The
    /// program below mutates a live object, throws and catches, and runs a
    /// `Proxy` read — every one of which must leave the result identical to
    /// the canonical arm, because the lanes decline anything but a pure
    /// scalar/proven-own-data shape.
    #[test]
    fn exotic_shapes_decline_identically() {
        let m = module(
            "function f(){ \
               var hits = 0; \
               var target = { p: 1, q: 2 }; \
               var p = new Proxy(target, { get: function (t, k) { hits++; return t[k]; } }); \
               var s = 0; \
               for (var i = 0; i < 4; i++) { s += p.p; } \
               try { null.x; } catch (e) { s += 1; } \
               var key = { toString: function () { return 'p'; } }; \
               s += p[key]; \
               return s + ':' + hits; \
             } \
             f();",
        );
        let mut arms = Vec::new();
        for fast in [true, false] {
            let mut vm = Interpreter::new();
            vm.epoch_lanes2 = fast;
            arms.push(match vm.run(&m) {
                Ok(v) => canon(&v),
                Err(e) => format!("Err({e})"),
            });
        }
        assert_eq!(arms[0], arms[1], "the two arms disagreed on exotic shapes");
    }
}

/// The bounded callee tail-handoff primitive
/// ([`Interpreter::resume_baseline_tail_to`]): a sub-run that starts at a
/// parked nested frame, runs it to completion on the VM, and stops with the
/// caller's frame back on top, reporting the callee's completion.
///
/// These tests build the exact state a depth-`>= 2` park leaves behind — a
/// caller frame and the parked callee frame on top of it — and drive the
/// primitive directly, so they pin the primitive's contract without needing
/// Tier-1 native code (whose trigger is a separate change).
#[cfg(test)]
mod deepframe_subrun_tests {
    use super::*;

    /// Parse + lower + verify one program, so the tests run against the real
    /// bytecode arena the driver builds.
    fn module(src: &str) -> BytecodeModule {
        let prog = crate::frontend::parse(src).expect("parse");
        let lowered = crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&prog)
            .expect("lower");
        crate::vm::verify_module(&lowered.module).expect("verify");
        lowered.module
    }

    /// A frame shaped exactly like the ones `run_verified_module` /
    /// `prepare_call` push, placed at `pc` with no suspension state.
    fn frame_for(m: &BytecodeModule, func: u32, pc: Pc) -> Frame {
        let f = &m.functions[func as usize];
        Frame {
            func,
            regs: vec![Value::Undefined; f.register_count as usize],
            pc,
            handlers: f.handlers.clone(),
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

    /// The display name of a bytecode function: its `«meta:…;»` prefix decoded
    /// away, then any leading `«…»` marker (`«gen»`, `«async»`,
    /// `«home-method»`, `«arrow»`, class-member, mapped-args).
    ///
    /// `BytecodeFunction::name` is NOT the guest-visible name: the lowerer
    /// stamps that metadata prefix onto every real function (it carries the
    /// closure's `name`/`length`/strictness and the marker set), so an exact
    /// `f.name == "g"` compare could never match a lowered `g` — which is why
    /// this module used to panic with `no function named g` on every run and
    /// its six assertions never executed.
    fn display_name(name: &str) -> &str {
        let mut n = name;
        if let Some((_, _, _, plen)) = crate::vm::helpers::decode_fn_meta(n) {
            n = &n[plen..];
        }
        while let Some(rest) = n.strip_prefix('«') {
            match rest.find('»') {
                Some(i) => n = &rest[i + '»'.len_utf8()..],
                None => break,
            }
        }
        n
    }

    fn callee_fid(m: &BytecodeModule, name: &str) -> u32 {
        m.functions
            .iter()
            .position(|f| display_name(&f.name) == name)
            .unwrap_or_else(|| {
                panic!(
                    "no function named {name}; module functions are {:?}",
                    m.functions.iter().map(|f| f.name.as_str()).collect::<Vec<_>>()
                )
            }) as u32
    }

    /// Install the arena and the caller frames below the parked callee frame,
    /// which sits at its own PC 0 (the parked operation has not run). `callers`
    /// names the caller chain from the outermost frame inwards; the parked
    /// callee is pushed on top of it.
    fn arm(
        vm: &mut Interpreter,
        m: &BytecodeModule,
        callers: &[&str],
        callee: &str,
    ) -> (Rc<BytecodeModule>, Pc) {
        let rc = Rc::new(m.clone());
        vm.module = Some(Rc::clone(&rc));
        for name in callers {
            let fid = if *name == "«entry»" {
                rc.entry
            } else {
                callee_fid(m, *name)
            };
            vm.frames.push(frame_for(&rc, fid, Pc::new(0, 0)));
        }
        let fid = callee_fid(m, callee);
        vm.frames.push(frame_for(&rc, fid, Pc::new(0, 0)));
        (rc, Pc::new(0, 0))
    }

    /// Depth 2: the callee's `return` is captured and the sub-run stops with
    /// the caller's frame back on top — the caller's PC is never written and
    /// `finish_call` never runs (which is what would double-apply it).
    #[test]
    fn subrun_stops_at_the_caller_depth_and_captures_the_return() {
        let m = module("function g(){ return 41+1; } g();");
        let mut vm = Interpreter::new();
        let (rc, pc) = arm(&mut vm, &m, &["«entry»"], "g");
        assert_eq!(vm.frames.len(), 2, "one caller frame + the parked callee");
        let caller_pc_before = vm.frames[0].pc;
        let out = vm
            .resume_baseline_tail_to(Rc::clone(&rc), pc, 1)
            .expect("the primitive must accept a well-formed depth-2 park");
        assert_eq!(
            out,
            BaselineTail::Frame(Ok(Value::Int(42))),
            "the callee's completion must be captured, not delivered"
        );
        assert_eq!(vm.frames.len(), 1, "the caller frame must still be live");
        assert_eq!(
            vm.frames[0].pc, caller_pc_before,
            "the caller's PC must never be written by a callee handoff"
        );
        assert!(
            vm.baseline_stop_depth.is_none(),
            "the stop depth must be cleared on every exit"
        );
        assert!(
            vm.baseline_stop_result.is_none(),
            "the capture must be taken exactly once"
        );
    }

    /// A *nested* return inside a callee sub-run must keep the plain-return
    /// fast path. The stop hook can only fire for the parked frame (the one at
    /// `stop_depth + 1`); a return from a frame deeper than that pops to a
    /// depth strictly above `stop_depth`, so the hook is a no-op for it and
    /// the canonical chain is exactly what the fast path performs. Disarming
    /// the fast path for the whole sub-run sent every nested return through
    /// the full `plan_unwind` chain.
    #[test]
    fn a_nested_return_in_a_subrun_keeps_the_plain_return_fast_path() {
        let m = module(
            "function h(x){ return x + 1; } \
             function g(){ var s = 0; for (var i = 0; i < 10; i++) { s = h(s); } return s; } \
             g();",
        );
        let mut vm = Interpreter::new();
        // A real depth-2 park of `g` carries the closure environment `g` was
        // created with: the script's global environment, which binds `h`. The
        // fixture has to reproduce that chain. With no environment installed
        // the nested `h(s)` reads `undefined`, the call raises, and the sub-run
        // stops on that throw instead of on a return, so the fast path this
        // test is about is never exercised.
        vm.run(&m).expect("install the script global environment");
        let env = vm.global_env.clone();
        let (rc, pc) = arm(&mut vm, &m, &["«entry»"], "g");
        vm.frames.last_mut().expect("parked frame").env = env;
        let hits_before = vm.fast_return_hits;
        let out = vm
            .resume_baseline_tail_to(Rc::clone(&rc), pc, 1)
            .expect("the primitive must accept a well-formed depth-2 park");
        assert_eq!(
            out,
            BaselineTail::Frame(Ok(Value::Int(10))),
            "ten nested returns then one capture"
        );
        assert_eq!(vm.frames.len(), 1, "the caller frame must still be live");
        assert!(
            vm.fast_return_hits > hits_before,
            "a nested return inside the sub-run must keep the plain-return fast \
             path (hits {} vs before {})",
            vm.fast_return_hits,
            hits_before
        );
        assert!(vm.baseline_stop_depth.is_none(), "cleared on exit");
        assert!(vm.baseline_stop_result.is_none(), "captured exactly once");
    }

    /// The fixture contract the test above depends on: a parked callee frame
    /// resolves free names through the script environment, exactly as a real
    /// park does (`env_head` falls back to `global_env` for a frame whose
    /// closure captured no environment). Without that chain the call to `h`
    /// cannot resolve at all, so a sub-run test that nests a call would
    /// silently measure a thrown completion instead of a return.
    #[test]
    fn a_parked_frame_resolves_free_names_through_the_script_environment() {
        let m = module("function h(x){ return x + 1; } function g(){ return h(41); } g();");
        let mut vm = Interpreter::new();
        vm.run(&m).expect("install the script global environment");
        let env = vm.global_env.clone();
        let (rc, pc) = arm(&mut vm, &m, &["«entry»"], "g");
        vm.frames.last_mut().expect("parked frame").env = env;
        let out = vm
            .resume_baseline_tail_to(Rc::clone(&rc), pc, 1)
            .expect("the primitive must accept a well-formed depth-2 park");
        assert_eq!(
            out,
            BaselineTail::Frame(Ok(Value::Int(42))),
            "the parked frame must call the script-level `h`, not throw"
        );
        assert_eq!(vm.frames.len(), 1, "the caller frame must still be live");
    }

    /// A thrown completion is captured as a `Value` (not a rendered string) so
    /// the caller's own `try`/`catch` still sees the original thrown value.
    #[test]
    fn subrun_captures_a_thrown_completion_as_a_value() {
        let m = module("function g(){ throw 7; } g();");
        let mut vm = Interpreter::new();
        let (rc, pc) = arm(&mut vm, &m, &["«entry»"], "g");
        let out = vm
            .resume_baseline_tail_to(Rc::clone(&rc), pc, 1)
            .expect("the primitive must accept a well-formed depth-2 park");
        assert_eq!(
            out,
            BaselineTail::Frame(Err(Value::Int(7))),
            "a throw must be captured as the thrown value"
        );
        assert_eq!(vm.frames.len(), 1);
        assert!(vm.baseline_stop_depth.is_none());
        assert!(vm.baseline_stop_result.is_none());
    }

    /// Depth 3 behaves identically with `stop_depth = 2`: the mechanism is
    /// depth-uniform, not a depth-2 special case.
    #[test]
    fn subrun_is_depth_uniform() {
        let m = module("function f(){ return g(); } function g(){ return 41+1; } f();");
        let mut vm = Interpreter::new();
        let (rc, pc) = arm(&mut vm, &m, &["«entry»", "f"], "g");
        assert_eq!(vm.frames.len(), 3, "<main> + f + the parked callee");
        let out = vm
            .resume_baseline_tail_to(Rc::clone(&rc), pc, 2)
            .expect("the primitive must accept a well-formed depth-3 park");
        assert_eq!(out, BaselineTail::Frame(Ok(Value::Int(42))));
        assert_eq!(vm.frames.len(), 2, "only the callee frame is consumed");
    }

    /// Fail-closed precondition: a stop depth that does not describe the live
    /// stack is refused BEFORE anything runs, and leaves the stack untouched.
    #[test]
    fn subrun_refuses_a_stop_depth_that_does_not_match_the_stack() {
        let m = module("function g(){ return 41+1; } g();");
        let mut vm = Interpreter::new();
        let (rc, pc) = arm(&mut vm, &m, &["«entry»"], "g");
        for wrong in [0usize, 2, 5] {
            assert!(
                vm.resume_baseline_tail_to(Rc::clone(&rc), pc, wrong).is_none(),
                "stop depth {wrong} does not describe a 2-frame stack"
            );
            assert_eq!(vm.frames.len(), 2, "a refusal must run nothing");
            assert!(vm.baseline_stop_depth.is_none());
            assert!(vm.baseline_stop_result.is_none());
        }
    }

    /// The historical bottom-frame entry point is unchanged: `stop_depth == 0`
    /// still runs the single parked frame to the end of its activation.
    #[test]
    fn legacy_entry_point_is_unchanged_at_depth_one() {
        let m = module("function g(){ return 41+1; } g();");
        let mut vm = Interpreter::new();
        let rc = Rc::new(m.clone());
        vm.module = Some(Rc::clone(&rc));
        vm.frames.push(frame_for(&rc, rc.entry, Pc::new(0, 0)));
        let out = vm
            .resume_baseline_tail(Rc::clone(&rc), Pc::new(0, 0))
            .expect("the entry tail must be accepted");
        assert!(out.is_ok(), "the activation must complete normally: {out:?}");
        assert!(vm.frames.is_empty(), "the activation is over");
        assert!(vm.baseline_stop_depth.is_none());
        assert!(vm.baseline_stop_result.is_none());
    }

    /// REGRESSION for the latent epoch hang: once the capture hook has recorded
    /// the callee's completion and the stack is back at the stop depth, the
    /// frame on top is the CALLER — a native Tier-1 frame whose `pc` the native
    /// code does not maintain. `decoded_epoch` must YIELD there exactly like
    /// `exec_inner` does; without that yield it dispatched the caller's stale
    /// op and re-entered the callee forever.
    ///
    /// The state is constructed directly (no native tier needed): two frames,
    /// then pop the callee so only the caller remains at the armed depth.
    #[test]
    fn epoch_yields_at_the_armed_stop_depth_instead_of_running_the_caller() {
        let m = module("function g(){ return 41+1; } g();");
        let mut vm = Interpreter::new();
        let (rc, _pc) = arm(&mut vm, &m, &["«entry»"], "g");
        // The capture already happened: the callee frame is gone and the
        // caller is on top, at the depth the sub-run armed.
        vm.frames.pop();
        assert_eq!(vm.frames.len(), 1);
        vm.baseline_stop_depth = Some(1);
        let pc_before = vm.frames[0].pc;
        vm.decoded_epoch(&rc)
            .expect("the epoch must yield, never fail, at the stop depth");
        assert_eq!(vm.frames.len(), 1, "the epoch must not pop the caller");
        assert_eq!(
            vm.frames[0].pc, pc_before,
            "the epoch must not execute a caller opcode after the capture"
        );
        assert!(
            vm.baseline_stop_depth.is_some(),
            "the stop depth belongs to the enclosing sub-run"
        );
        vm.baseline_stop_depth = None;
    }

    /// A callee whose body is 100 STRAIGHT-LINE operations and no loop — the
    /// shape that hung: the epoch dispatches all 100, the `return` captures,
    /// and the epoch must stop instead of running the caller. Completing (and
    /// answering 5050) is the proof; the value also proves every operation ran
    /// exactly once, so a premature stop or a re-executed op cannot pass.
    #[test]
    fn a_straight_line_callee_with_a_hundred_ops_completes_at_the_stop_depth() {
        let mut src = String::from("function g(){ var s = 0;");
        for i in 1..=100 {
            src.push_str(&format!(" s = s + {i};"));
        }
        src.push_str(" return s; } g();");
        let m = module(&src);
        let mut vm = Interpreter::new();
        let (rc, pc) = arm(&mut vm, &m, &["«entry»"], "g");
        let caller_pc_before = vm.frames[0].pc;
        let out = vm
            .resume_baseline_tail_to(Rc::clone(&rc), pc, 1)
            .expect("the primitive must accept a well-formed depth-2 park");
        assert_eq!(
            out,
            BaselineTail::Frame(Ok(Value::Int(5050))),
            "100 straight-line operations then a return must be captured once"
        );
        assert_eq!(vm.frames.len(), 1, "the caller frame must still be live");
        assert_eq!(
            vm.frames[0].pc, caller_pc_before,
            "the caller's PC must never be written by a callee handoff"
        );
        assert!(vm.baseline_stop_depth.is_none(), "cleared on exit");
        assert!(vm.baseline_stop_result.is_none(), "captured exactly once");
    }

    /// The no-op proof: an interpreter that never arms a sub-run behaves
    /// exactly as before — the hooks are `false` for every frame shape and no
    /// capture state is ever created.
    #[test]
    fn unarmed_interpreter_never_stops_and_leaves_no_capture_state() {
        let m = module(
            "function g(n){ var s = 0; try { if (n > 3) { throw 1; } s = n + 1; } \
             catch (e) { s = e + 40; } finally { s = s + 0; } return s; } \
             g(1); g(9);",
        );
        let mut vm = Interpreter::new();
        assert!(vm.baseline_stop_depth.is_none(), "default is unarmed");
        assert!(vm.baseline_stop_result.is_none(), "default is unarmed");
        let first = vm.run(&m).expect("unarmed run must complete");
        assert!(vm.frames.is_empty());
        assert!(vm.baseline_stop_depth.is_none());
        assert!(vm.baseline_stop_result.is_none());
        // Same program, fresh interpreter: identical completion (deterministic,
        // no state leaks between runs).
        let mut again = Interpreter::new();
        assert_eq!(again.run(&m).expect("second unarmed run"), first);
    }
}

// Root VM owns agent shutdown, including waking shared-memory waiters. Worker
// VMs must never shut down their parent's host during their own Drop.
impl Drop for Interpreter {
    fn drop(&mut self){
        for w in self.atomics_async_waiters.drain(..){w.backing.remove_waiter(w.id);}
        if self.agent_id.is_none(){
            if let Some(host)=&self.agent_host{host.shutdown();}
        }
    }
}
