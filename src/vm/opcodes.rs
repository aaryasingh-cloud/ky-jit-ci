// JX-VM Opcode Definitions — Phase 1.2 (AGENTS.md §9 Agent 3)
//
// Register bytecode instruction set for the JX-VM generic path, per
// spec/bytecode-semantics.md §1 and FINAL.md §3.1–3.2.
//
// Every opcode carries a written contract (spec §0) with these fields:
//   Operands | Result | Effects | Exceptions | Allocation | Reentrancy |
//   Suspension | Memory effects | Debugger mapping
// The contract is documented per family below and per variant in doc comments.
// Semantic authority: each opcode's runtime behavior is defined by exactly one
// canonical semantic helper (FINAL.md §3.3); the interpreter in
// `vm/interpreter.rs` implements those helpers for the core families now, and
// `vm/helpers.rs` (Phase 1.3/2) will hold the full canonical set shared by
// bytecode, IC misses, native generic calls and differential tests.
//
// Phase 1 skeleton scope: Values, Conversion (to_boolean), Arithmetic +
// comparison/equality, Control flow, Functions/calls, Exceptions. Objects,
// arrays, modules, async, buffers land in Phase 2 (spec §1.4–§1.11).

use serde::{Deserialize, Serialize};

/// A register index into the frame's register file.
pub type Reg = u32;
/// An index into the function's constant/literal pool.
pub type ConstIdx = u32;
/// A basic-block id (index into `BytecodeFunction::blocks`).
pub type BlockId = u32;
/// A function id (index into `BytecodeModule::functions`).
pub type FuncIdx = u32;

/// Opcode family (spec §1). Used by the verifier for marker/handler checks and
/// by tooling to map opcodes to conformance suites (spec §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Family {
    Values,
    Conversion,
    Arithmetic,
    Control,
    Functions,
    Exceptions,
    Objects,
    Arrays,
    Strings,
}

/// The unit opcode tag. Full operand structure lives in [`Instr`]; this enum is
/// the compact tag used in encodings, marker checks and dispatch tables.
///
/// `repr(u8)` pins the discriminant width and, because the variants are
/// declared without explicit discriminants, guarantees the dense `0..N` range
/// that `op as usize` relies on for the opcode census table and the
/// predecoded dispatch jump table (`vm/bytecode.rs::DecodedInstr`). It does
/// not change serde/bincode encoding, which tags variants by index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Opcode {
    // --- 1.1 Values ---
    Const,
    Mov,
    Undef,
    Null,
    Bool,
    Str,
    /// `tdz rd` — define `rd` as the TDZ sentinel (uninitialized `let`/`const`
    /// binding; pc_ssa.md §5.3 erratum C entry definition).
    Tdz,
    /// `check_tdz rd, rs` — if `rs` holds the TDZ sentinel, throw
    /// `ReferenceError` (exceptional path, erratum E); else `rd = rs`.
    CheckTDZ,
    // --- 1.2 Conversion ---
    ToBoolean,
    /// `to_number rd, rs` — ToNumber(rs) as a number value (Int stays Int;
    /// everything else becomes Float). Strings parse per §7.1.4 (trim, hex/
    /// octal/binary, Infinity, else f64 parse, else NaN); Symbol and objects
    /// without a supported ToPrimitive are a TypeError (clean Err). Used by
    /// `++`/`--`, unary `+`, and the bitwise/shift/pow ops.
    ToNumber,
    /// `type_of rd, rs` — `typeof rs` as a string ("undefined"/"boolean"/
    /// "number"/"string"/"symbol"/"object"/"function"). Never allocates, no
    /// reentrancy; throws ReferenceError if `rs` is the TDZ sentinel (typeof
    /// of an uninitialized let/const binding throws, per spec).
    TypeOf,
    /// `ref_error rd, rname` — reading an undeclared variable: a
    /// `ReferenceError` abrupt completion through the handler table (exactly
    /// like `CheckTDZ`), with message "ReferenceError: <name> is not
    /// defined". `rd` is never written (the op always throws).
    RefError,
    // --- 1.3 Arithmetic / comparison / equality ---
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Neg,
    Not,
    /// Bitwise / shift / exponentiation (ToInt32/ToUint32 semantics, §13.5–13.7).
    BitNot,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    UShr,
    Pow,
    Eq,
    Ne,
    StrictEq,
    StrictNe,
    Lt,
    Le,
    Gt,
    Ge,
    // --- 1.7 Control flow ---
    Jmp,
    Jcc,
    Ret,
    LoopPoll,
    /// `break L` — abrupt break completion transferring to block `L` (the
    /// label is resolved to a block by the lowerer; the VM only sees the
    /// target). Runs covering finally blocks first (spec §1.8).
    Break,
    /// `continue L` — abrupt continue completion transferring to block `L`.
    Continue,
    // --- 1.6 Functions / calls ---
    Closure,
    Call,
    /// `call_this rd, rf, rt, args[]` — call `rf` with `this` = `rt` (the
    /// method value was already fetched, so no [[Get]] happens here). Used
    /// by the for-of head, which fetches `next` once at GetIterator time
    /// (spec IteratorRecord; test262 for-of/iterator-next-reference.js).
    CallThis,
    // --- 1.8 Exceptions ---
    Throw,
    Catch,
    // --- 1.4 Objects (Phase 2) ---
    NewObject,
    GetProp,
    SetProp,
    /// `define_field ro, rk, rv` — add an own private field (`#x`) to `ro`
    /// under the internal «…»-marked key `rk` (spec PrivateFieldAdd /
    /// DefineField). Unlike `set_prop` this NEVER brand-checks: it is emitted
    /// only by a class's own field initializers, which run on the freshly
    /// constructed `this` and are the one place a private field comes into
    /// existence. A brand check lives on the read/write side instead
    /// (`get_prop`/`set_prop` with a private key throw a TypeError when the
    /// receiver does not carry it). No result operand; may allocate (shape
    /// transition); may throw (null/undefined receiver).
    DefineField,
    DelProp,
    HasProp,
    GetProto,
    SetProto,
    // --- 1.5 Arrays (Phase 2) ---
    NewArray,
    GetElem,
    SetElem,
    ArrayLength,
    ArrayPush,
    // --- 1.6 Functions / calls, extended (Phase 2) ---
    CallMethod,
    New,
    GetThis,
    /// `make_arguments rd` — build the `arguments` array object from the
    /// frame's call arguments (bound at entry of non-arrow function bodies
    /// that mention `arguments`).
    MakeArguments,
    /// `get_self_closure rd` — the closure value the current frame was called
    /// through (named-function self-reference / recursion), or undefined in
    /// `<main>`. Never throws, no allocation.
    GetSelfClosure,
    ClosureEnv,
    GetEnv,
    SetEnv,
    // --- strings: length / index / slice helpers (Phase 2; concat is `Add`) ---
    StrLen,
    StrCharAt,
    StrSlice,
    // --- 1.8 Exceptions, extended (Phase 2) ---
    IteratorClose,
    // --- iteration / enumeration (for-of / for-in, Phase C) ---
    /// `get_iterator rd, ro` — GetIterator: `ro` must be iterable. Arrays get
    /// a live array iterator, strings a string iterator, generator objects
    /// are their own iterator; any other object is asked for
    /// `obj[Symbol.iterator]()` (a call — may push a callee frame, in which
    /// case `rd` is written when that frame returns). Anything else is a
    /// TypeError. Alloc: yes; reentrancy: yes; exceptions: TypeError.
    GetIterator,
    /// `iterator_done rd, rres` — `rres` is the object returned by an
    /// iterator's `next()`; TypeError if it is not an object; else
    /// `rd = ToBoolean(rres.done)`. Reentrancy: yes (getter on `done`).
    IteratorDone,
    /// `enum_keys rd, ro` — for-in key collection: the own enumerable string
    /// keys of `ro` and its prototype chain (own first, each key once), as a
    /// fresh array of strings. Arrays also enumerate their element indices;
    /// a string primitive enumerates its indices; null/undefined and other
    /// primitives enumerate nothing. Never throws, no reentrancy. Alloc: yes.
    EnumKeys,
    /// `set_global_env renv` — install `renv` (must be an object) as the
    /// interpreter's global environment: the fallback env for GetEnv/SetEnv
    /// in frames with no closure env (i.e. `<main>`). Emitted once at the
    /// top of `<main>` right after the global env object is allocated.
    SetGlobalEnv,
    /// `get_global_env rd` — `rd` = the interpreter's global environment
    /// object (installed by `set_global_env`). Used to capture the env for
    /// closures created inside function bodies. Never throws when the
    /// global env exists (the lowerer only emits this after `<main>` ran
    /// `set_global_env`).
    GetGlobalEnv,
    // --- 1.9 Suspension (generators / async, Phase C8) ---
    /// `yield rd, rv` — record `rv` on the current frame's generator yield
    /// queue; `rd = undefined` (the eager model matches the reference
    /// interpreter: the whole generator body runs at call time and the
    /// resulting generator object replays the queue on `next()`).
    Yield,
    /// `yield* rd, rv` — flatten `rv` (array/string/other) onto the yield
    /// queue; `rd = undefined`.
    YieldStar,
    /// `await rd, rv` — unwrap a fulfilled Promise's value, else pass `rv`
    /// through unchanged.
    Await,
    /// `gen_param_bound` — marker at the end of a generator function's
    /// parameter prologue (spec §25.2 + §10.2.3: `g(...)` performs
    /// FunctionDeclarationInstantiation — destructuring, defaults, TDZ,
    /// RequireObjectCoercible — BEFORE the Generator object exists, and only
    /// then parks the body). The interpreter parks a just-called sync
    /// generator here instead of at pc 0, so a prologue that throws (e.g.
    /// array destructuring after `delete Array.prototype[Symbol.iterator]`)
    /// raises at the call site, exactly like node. A generator without
    /// destructuring/default params emits it as the body's first
    /// instruction, which preserves the park-at-start behavior. No
    /// operands, no effects, no allocation; a no-op when executed (a resume
    /// starts just past it).
    GenParamBound,
    // --- classes (Phase C extension; mirror src/reference eval_class) ---
    /// `new_class rd, rs` — allocate the class object (shape `"Class"`,
    /// fields `["«ctor»", "prototype", "«super»"]`; the lowerer then defines
    /// the non-writable `name`/`length`/`prototype` properties), after
    /// validating `rs` as the superclass: `undefined` → TypeError, `null` →
    /// no superclass, anything not constructible (Class object / closure /
    /// constructible builtin) → TypeError. The `«super»` field gets `rs`
    /// (null normalized to undefined); when `rs` is itself a Class object the
    /// class object's prototype is linked to it (static inheritance).
    /// Alloc: yes; may throw: TypeError.
    NewClass,
    /// `super_proto rd, rs` — the prototype for a class's `prototype`
    /// object: a Class object's `prototype` field, a constructible builtin's
    /// cached `X.prototype` object, else Null. Result: Object or Null.
    /// Never throws.
    SuperProto,
    /// `instance_of rd, rl, rr` — HasInstance (ES §13.10.2), mirroring the
    /// reference interpreter: non-callable RHS → TypeError; non-object LHS →
    /// false; Class RHS → walk LHS proto chain for the class's `prototype`;
    /// builtin RHS → shape checks (Array/Promise/Map/Set/typed arrays/…);
    /// otherwise walk for the RHS's `prototype` property.
    InstanceOf,
    /// `super_call rd, rargs` — inside a derived class constructor: run the
    /// superclass constructor against the current frame's `this` with the
    /// arguments from the array `rargs`; marks the frame super-initialized.
    /// May push a callee frame (then `rd` is written on its return, exactly
    /// like `Call`). May throw: any.
    SuperCall,
    /// `super_method_call rd, rkey, rargs` — `super.m(...args)` inside a
    /// class member: look up `m` on the superclass prototype (the «super»
    /// class's `prototype`, resolved through the class env) and call it with
    /// `this` = the current frame's `this` and the arguments from the array
    /// `rargs`. May push a callee frame (like `Call`).
    SuperMethodCall,
    /// `to_prop_key rd, rs` — ToPropertyKey: strings pass through, numbers
    /// canonicalize (js_number_key), bools/symbols stringify; objects are a
    /// clean Err (ToPrimitive not supported here). May throw: TypeError.
    ToPropKey,
    CheckBase,
    /// `rest_args rd, skip` — `rd` = fresh array of the call arguments from
    /// index `skip` on (rest parameter binding). Alloc: yes.
    RestArgs,
    /// `get_cur_env rd` — `rd` = the current frame's closure env, or the
    /// global env when the frame has none. Never throws.
    GetCurEnv,
    /// `push_env renv` — set the current frame's closure env to `renv` (must
    /// be an object). Used at function entry when the body captures locals
    /// into a fresh heap env (whose `«outer»` links the previous env).
    PushEnv,
    /// `enum_own_keys rd, ro` — own enumerable string keys of `ro` as a fresh
    /// array (object-literal spread source). Alloc: yes.
    EnumOwnKeys,
    /// `call_spread rd, rcallee, rargs` — call with the arguments taken from
    /// the array `rargs` (call-spread `f(...args)`). Like `Call`.
    CallSpread,
    /// `call_method_spread rd, ro, rk, rargs` — like `CallMethod` with the
    /// arguments from the array `rargs`.
    CallMethodSpread,
    /// `new_spread rd, rctor, rargs` — like `New` with the arguments from
    /// the array `rargs`.
    NewSpread,
    // --- dynamic scope (`with`) and runtime compilation (eval/Function) ---
    /// `push_with_env ro` — `with (o) …`: push a fresh object environment
    /// whose `«with»` slot holds `o` and whose `«outer»` links the current
    /// env, and make it the frame's current env. Name lookups (GetEnv /
    /// GetEnvStrict / SetEnv) consult the `«with»` object with HasProperty
    /// semantics (own + prototype chain, accessors fire) before following
    /// `«outer»`. `o` must be object-coercible: null/undefined → TypeError
    /// abrupt completion; primitives are looked up directly (string
    /// length/indices, …). Alloc: yes; may throw: TypeError.
    PushWithEnv,
    /// `pop_env` — leave the innermost `with` environment, restoring the env
    /// saved by the matching `push_with_env`. No result, no effects.
    PopEnv,
    /// `get_env_strict rd, rname` — like `get_env`, but when no env in the
    /// chain (and no builtin global) carries `rname`, produce a
    /// `ReferenceError` abrupt completion instead of `undefined`. Used for
    /// name reads inside a `with` body, where the name may resolve to a
    /// property of the with-object. May call (getter on the with-object):
    /// then `rd` is written on the callee frame's return, like `GetProp`.
    GetEnvStrict,
    /// `dyn_delete rd, rname` — `delete <identifier>` inside a `with` body:
    /// if a `«with»` env in the chain has the property, delete it there
    /// (result = DelProp's Bool); else a declared binding → false; else
    /// true (sloppy). May call (proxy/deleteProperty); may throw.
    DynDelete,
    /// `set_env_strict rname, rs` — like `set_env`, but consults `«with»`
    /// environments first: when a `«with»` object in the chain HasProperty
    /// `rname`, the write goes to that object (setter fires, like SetProp);
    /// otherwise the walk continues through `«outer»` exactly like
    /// `set_env` (own-field match, else the outermost env). Used for
    /// writes to free names inside a `with` body. May call (setter on the
    /// with-object); may throw.
    SetEnvStrict,
    /// `eval rd, rs` — direct `eval(rs)`: non-string `rs` → `rd = rs`;
    /// string → compile the source at runtime (parse → lower → verify,
    /// cached), merge its functions into the running module, and push a
    /// frame for it whose env is the CALLER's current env and whose `this`
    /// is the caller's `this` (direct-eval scope). `rd` is written when
    /// that frame returns, like `Call`. May allocate/call/throw: any.
    Eval,
    /// `new_array_holes rd, rlen` — like `new_array`, but the `rlen` slots
    /// are HOLES (the internal hole marker), not `undefined` elements:
    /// `i in a` is false for a hole, for-in skips it, reads yield
    /// `undefined`. Used for array literals with elisions (`[1, , 3]`).
    NewArrayHoles,
    /// Invoke an already resolved function/receiver with a runtime argument array.
    CallThisSpread,
    /// ToNumeric for update expressions; preserve BigInt, unlike ToNumber.
    ToNumeric,
    /// Increment/decrement a numeric value without changing its numeric kind.
    NumericStep,
    /// `using_bind rrecv, rmethod, rsrc` — `AddDisposableResource` for one
    /// `using x = …` declarator: `rsrc` is the evaluated initializer. A
    /// null/undefined initializer records nothing (`rrecv`/`rmethod` become
    /// `undefined`, which `dispose` skips). Any other non-Object is a
    /// TypeError; `@@dispose` is fetched with ordinary [[Get]] (so getters
    /// and Proxy traps run), and a missing/non-callable method is a
    /// TypeError. The binding itself is written by the surrounding lowering.
    UsingBind,
    /// `dispose rrecv, rmethod, rerr` — dispose ONE recorded resource: call
    /// `rmethod` with `this` = `rrecv` and no arguments (spec
    /// `DisposeResources`). An `undefined` method records nothing (a
    /// null/undefined `using` initializer). A throw MERGES into `rerr`
    /// (`SuppressedError { error, suppressed }`, where `suppressed` is the
    /// value `dispose_seed` put there — the in-flight throw on the
    /// exceptional path, or an earlier disposal error) and disposal CONTINUES
    /// with the next resource — every resource is disposed, exactly like the
    /// reference interpreter's `dispose_env`.
    Dispose,
    /// `dispose_seed rerr, rsrc` — first instruction of a disposal scope's
    /// EXCEPTIONAL path (right after its entry `Catch`): when the completion
    /// the handler is running is a THROW, seed the scope's error accumulator
    /// with `rsrc` (the caught value) so the first disposal error suppresses
    /// it (`SuppressedError { error, suppressed }`, spec `DisposeResources`).
    /// A return/break/continue completion leaves the accumulator empty: per
    /// the reference `dispose_env`, only a throw completion is suppressed —
    /// any other completion is REPLACED by the disposal error. The kind is
    /// read once, before any dispose method can run guest code (a nested
    /// handler inside a dispose method would otherwise clobber it).
    DisposeSeed,
    /// `dispose_end rerr` — finish the scope's disposal. With an accumulated
    /// error: when the frame has a suspended completion (the exceptional path
    /// of the scope's finally-shaped handler) it is REPLACED by a throw of
    /// the error, keeping the block's resume PC so the trailing `Throw`
    /// rethrows the merged error instead of the original value; otherwise
    /// (the normal path) the error is raised.
    DisposeEnd,
    /// `get_env_ref rd, rname` — the ENVIRONMENT OBJECT that owns the binding
    /// `rname` in the frame's environment chain, or `undefined` when no
    /// environment owns it. `with` wrappers never own a plain binding slot, so
    /// the walk skips straight past them (a name a `with`-object binds is
    /// resolved on the lowering's own with-path, which never emits this).
    /// This materialises the Reference of an identifier assignment target:
    /// ES PutValue writes the binding the Reference was created against, even
    /// when a more local binding appears while the right-hand side runs (a
    /// direct `eval("var x = …")` — test262 S11.13.2_A6.*_T*). No allocation,
    /// no guest code.
    GetEnvRef,
    /// `set_env_ref renv, rname, rs` — SetMutableBinding on the environment
    /// object `renv`, with the same immutable-binding / TDZ checks
    /// `set_env` performs. When `renv` is not an object (no environment owned
    /// the name when the reference was materialised) the write falls back to
    /// the ordinary env-chain walk, byte-for-byte like `set_env` — so a
    /// sloppy implicit global is still created.
    SetEnvRef,
    /// Object literal __proto__ field initializer (not ordinary [[Set]]).
    /// Only object or null values change the prototype; other primitives
    /// are ignored, unlike Object.setPrototypeOf/SetProto.
    SetLiteralProto,
    /// `get_prop_const rd, ro, K` — property read with a compile-time string
    /// key taken directly from the constant pool (index K), instead of a
    /// register holding a `Str`. Emitted by the lowerer only for a
    /// non-computed string-literal member key (`o.foo`), so the interpreter
    /// resolves the key once from the pool and never re-materializes a `Str`
    /// register per execution. Semantics are byte-for-byte `GetProp`: the
    /// SAME property path runs (own-data fast lane, prototype walk,
    /// accessors, Proxy traps, ICs, shape transitions). Only the key SOURCE
    /// differs.
    GetPropConst,
    /// `set_prop_const rd, ro, K, rv` — property write with a compile-time
    /// string key from the constant pool (index K). The `SetProp` twin of
    /// `GetPropConst`: identical [[Set]] semantics, key resolved once from
    /// the pool with no per-execution `Str`.
    SetPropConst,
    /// `call_method_const rd, ro, K, args[]` — the `CallMethod` twin of
    /// `GetPropConst`/`SetPropConst`: the method key is a compile-time
    /// string literal taken directly from the constant pool (index K)
    /// instead of a register holding a `Str`. Emitted by the lowerer only
    /// for a non-computed string-literal method key (`o.m(…)`), so the
    /// interpreter resolves the key ONCE from the pool and never
    /// re-materializes a `Str` register per execution. Semantics are
    /// byte-for-byte `CallMethod`: the SAME call path runs ([[Get]] on the
    /// receiver, accessor/getter chaining, Proxy traps, builtin receiver
    /// substitution, exceptions, spread). Only the key SOURCE differs.
    CallMethodConst,
}

impl Opcode {
    pub fn family(self) -> Family {
        match self {
            Opcode::Const | Opcode::Mov | Opcode::Undef | Opcode::Null | Opcode::Bool | Opcode::Str
            | Opcode::Tdz | Opcode::CheckTDZ => {
                Family::Values
            }
            Opcode::ToBoolean | Opcode::ToNumber | Opcode::ToNumeric | Opcode::TypeOf => Family::Conversion,
            Opcode::NumericStep => Family::Arithmetic,
            Opcode::RefError => Family::Exceptions,
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div | Opcode::Mod | Opcode::Neg
            | Opcode::Not | Opcode::Eq | Opcode::Ne | Opcode::StrictEq | Opcode::StrictNe
            | Opcode::Lt | Opcode::Le | Opcode::Gt | Opcode::Ge | Opcode::BitNot
            | Opcode::BitAnd | Opcode::BitOr | Opcode::BitXor | Opcode::Shl | Opcode::Shr
            | Opcode::UShr | Opcode::Pow => Family::Arithmetic,
            Opcode::Jmp | Opcode::Jcc | Opcode::Ret | Opcode::LoopPoll
            | Opcode::Break | Opcode::Continue => Family::Control,
            Opcode::Closure | Opcode::Call | Opcode::CallThis => Family::Functions,
            Opcode::Throw | Opcode::Catch => Family::Exceptions,
            Opcode::NewObject | Opcode::GetProp | Opcode::SetProp | Opcode::DefineField
            | Opcode::DelProp | Opcode::HasProp | Opcode::GetProto | Opcode::SetProto
            | Opcode::SetLiteralProto | Opcode::GetPropConst | Opcode::SetPropConst => {
                Family::Objects
            }
            Opcode::NewArray | Opcode::GetElem | Opcode::SetElem | Opcode::ArrayLength
            | Opcode::ArrayPush => Family::Arrays,
            Opcode::CallMethod | Opcode::New | Opcode::GetThis | Opcode::GetSelfClosure
            | Opcode::ClosureEnv | Opcode::GetEnv | Opcode::SetEnv | Opcode::MakeArguments
            | Opcode::GetEnvRef | Opcode::SetEnvRef | Opcode::CallMethodConst => Family::Functions,
            Opcode::StrLen | Opcode::StrCharAt | Opcode::StrSlice => Family::Strings,
            Opcode::IteratorClose => Family::Exceptions,
            Opcode::GetIterator | Opcode::IteratorDone => Family::Arrays,
            Opcode::EnumKeys | Opcode::SetGlobalEnv | Opcode::GetGlobalEnv => Family::Objects,
            // Suspension ops belong to the function family (they only appear
            // inside generator/async function bodies).
            Opcode::Yield | Opcode::YieldStar | Opcode::Await | Opcode::GenParamBound => {
                Family::Functions
            }
            Opcode::NewClass | Opcode::SuperProto | Opcode::InstanceOf
            | Opcode::ToPropKey | Opcode::CheckBase | Opcode::EnumOwnKeys => Family::Objects,
            Opcode::SuperCall | Opcode::SuperMethodCall | Opcode::RestArgs
            | Opcode::GetCurEnv | Opcode::PushEnv | Opcode::CallSpread | Opcode::CallThisSpread
            | Opcode::CallMethodSpread | Opcode::NewSpread => Family::Functions,
            Opcode::PushWithEnv | Opcode::PopEnv | Opcode::GetEnvStrict
            | Opcode::DynDelete | Opcode::SetEnvStrict => Family::Objects,
            Opcode::Eval => Family::Functions,
            Opcode::NewArrayHoles => Family::Arrays,
            // `using` disposal is a cleanup path, like `IteratorClose`.
            Opcode::UsingBind | Opcode::Dispose | Opcode::DisposeSeed | Opcode::DisposeEnd => Family::Exceptions,
        }
    }

    /// May this op allocate on the heap (GC safepoint)? spec §1: `str`,
    /// `closure`, `call` (callee may allocate), `add` (string concat). Phase 2:
    /// object/array allocation, shape transitions, growth, closure objects,
    /// method/new calls, getter paths and string results also allocate.
    pub fn may_allocate(self) -> bool {
        matches!(
            self,
            Opcode::Str
                | Opcode::Closure
                | Opcode::Call
                | Opcode::CallThis
                | Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div | Opcode::Mod
                | Opcode::Neg | Opcode::BitNot | Opcode::BitAnd | Opcode::BitOr | Opcode::BitXor
                | Opcode::Shl | Opcode::Shr | Opcode::Pow | Opcode::NumericStep
                | Opcode::NewObject
                | Opcode::NewArray
                | Opcode::ArrayPush
                | Opcode::SetElem
                | Opcode::SetProp
                | Opcode::GetPropConst
                | Opcode::SetPropConst
                | Opcode::DefineField
                | Opcode::DelProp
                | Opcode::ClosureEnv
                | Opcode::CallMethod
                | Opcode::New
                | Opcode::GetProp
                | Opcode::StrCharAt
                | Opcode::StrSlice
                | Opcode::IteratorClose
                | Opcode::GetIterator
                | Opcode::EnumKeys
                | Opcode::NewClass
                | Opcode::SuperProto
                | Opcode::InstanceOf
                | Opcode::RestArgs
                | Opcode::EnumOwnKeys
                | Opcode::CallSpread | Opcode::CallThisSpread
                | Opcode::CallMethodSpread
                | Opcode::NewSpread
                | Opcode::SuperMethodCall
                | Opcode::PushWithEnv
                | Opcode::Eval
                | Opcode::NewArrayHoles
                | Opcode::UsingBind | Opcode::Dispose
                | Opcode::CallMethodConst
        )
    }

    /// May this op run user/host code (reentrancy)?
    pub fn may_call(self) -> bool {
        matches!(
            self,
            Opcode::Call
                | Opcode::CallThis
                | Opcode::CallMethod
                | Opcode::New
                | Opcode::GetProp
                | Opcode::SetProp
                | Opcode::GetPropConst
                | Opcode::SetPropConst
                | Opcode::DelProp
                | Opcode::HasProp
                | Opcode::GetProto
                | Opcode::SetProto
                | Opcode::SetLiteralProto
                | Opcode::IteratorClose
                | Opcode::GetIterator
                | Opcode::IteratorDone
                | Opcode::InstanceOf
                | Opcode::SuperCall
                | Opcode::CallSpread | Opcode::CallThisSpread
                | Opcode::CallMethodSpread
                | Opcode::NewSpread
                | Opcode::SuperMethodCall
                | Opcode::GetEnvStrict
                | Opcode::DynDelete
                | Opcode::SetEnvStrict
                | Opcode::Eval
                | Opcode::UsingBind | Opcode::Dispose
                | Opcode::CallMethodConst
        )
    }

    /// May this op throw a JS exception? (Structural verifier does not require
    /// handler coverage of throwing ops yet — that is semantic and lands with
    /// the Phase 4 verifier; handlers are checked for well-formedness here.)
    pub fn may_throw(self) -> bool {
        match self {
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div | Opcode::Mod | Opcode::Neg
            | Opcode::BitNot | Opcode::BitAnd | Opcode::BitOr | Opcode::BitXor | Opcode::Shl
            | Opcode::Shr | Opcode::UShr | Opcode::Pow | Opcode::ToNumber | Opcode::ToNumeric | Opcode::NumericStep
            | Opcode::Call | Opcode::CallThis | Opcode::Throw | Opcode::CheckTDZ
            | Opcode::TypeOf
            | Opcode::RefError => true,
            Opcode::GetProp | Opcode::SetProp | Opcode::GetPropConst | Opcode::SetPropConst
            | Opcode::DefineField | Opcode::DelProp
            | Opcode::HasProp | Opcode::GetProto | Opcode::SetProto | Opcode::SetLiteralProto | Opcode::NewArray
            | Opcode::GetElem
            | Opcode::SetElem | Opcode::ArrayPush | Opcode::CallMethod | Opcode::CallMethodConst | Opcode::New
            | Opcode::IteratorClose | Opcode::GetEnv | Opcode::SetEnv | Opcode::StrSlice
            | Opcode::GetEnvRef | Opcode::SetEnvRef => true,
            Opcode::GetIterator | Opcode::IteratorDone | Opcode::SetGlobalEnv => true,
            // `yield`/`yield*` outside a generator body is a runtime error
            // (the lowerer refuses it earlier, but the interpreter checks too).
            Opcode::Yield | Opcode::YieldStar => true,
            Opcode::NewClass | Opcode::InstanceOf | Opcode::ToPropKey | Opcode::CheckBase
            | Opcode::SuperCall | Opcode::SuperMethodCall | Opcode::CallSpread | Opcode::CallThisSpread
            | Opcode::CallMethodSpread | Opcode::NewSpread | Opcode::PushEnv => true,
            Opcode::PushWithEnv | Opcode::GetEnvStrict | Opcode::DynDelete
            | Opcode::SetEnvStrict | Opcode::Eval
            | Opcode::UsingBind | Opcode::Dispose | Opcode::DisposeSeed
                | Opcode::DisposeEnd => true,
            _ => false,
        }
    }

    /// May this op suspend the frame (await/yield in callee)? spec §1.6: `call`
    /// suspends if the callee is async/generator.
    pub fn may_suspend(self) -> bool {
        matches!(
            self,
            Opcode::Call | Opcode::CallThis | Opcode::CallMethod | Opcode::CallMethodConst | Opcode::New | Opcode::SuperCall
                | Opcode::SuperMethodCall | Opcode::CallSpread | Opcode::CallThisSpread | Opcode::CallMethodSpread
                | Opcode::NewSpread | Opcode::Eval | Opcode::Dispose
        )
    }

    /// Is this op an explicit safepoint marker (loop back-edge / OSR point)?
    pub fn is_safepoint(self) -> bool {
        matches!(self, Opcode::LoopPoll)
    }

    /// Does this op end a basic block (no fallthrough)? `LoopPoll` is a
    /// back-edge terminator: it unconditionally transfers to `target` (a
    /// safepoint / OSR poll point), so it ends its block like `Jmp`.
    pub fn is_terminator(self) -> bool {
        matches!(
            self,
            Opcode::Jmp | Opcode::Jcc | Opcode::Ret | Opcode::Throw | Opcode::LoopPoll
            | Opcode::Break | Opcode::Continue
        )
    }
}

/// One bytecode instruction: opcode + explicit operand registers/constants.
///
/// Contract fields per variant (spec §0), abbreviated:
/// - `Const dst, K` — operands: pool idx K; result: dst = K; effects/exceptions:
///   none; alloc: no; reentrancy/suspension: no; memory: none; debugger: src map.
/// - `Mov dst, src` — dst = src; all fields none.
/// - `Undef/Null dst` — primitive; none.
/// - `Bool dst, b` — primitive; none.
/// - `Str dst, K` — string value; alloc: **yes** (heap); rest none.
/// - `ToBoolean dst, src` — ToBoolean never throws (spec §1.2); no alloc, no
///   reentrancy; memory: reads operand.
/// - `Add dst, a, b` — `+` semantics: string concat (alloc) or numeric/BigInt;
///   exceptions: TypeError (BigInt+Number); reentrancy: yes (ToPrimitive on
///   objects); suspension: no; memory: reads operands.
/// - `Sub/Mul/Div/Mod dst, a, b` — numeric; exceptions: TypeError, RangeError
///   (BigInt div by 0); reentrancy: yes; alloc: yes (BigInt).
/// - `Neg dst, a` — unary minus; as arithmetic.
/// - `Not dst, a` — `!a` via ToBoolean; never throws; no reentrancy.
/// - `Eq/Ne/StrictEq/StrictNe/Lt/Le/Gt/Ge dst, a, b` — result Boolean; abstract
///   equality may call user code (reentrancy: yes) but does not throw; memory:
///   reads operands.
/// - `Jmp L` — unconditional branch to block L; no effects.
/// - `Jcc cond, L` — branch to L if ToBoolean(cond), else fall through to the
///   next block; no effects.
/// - `Ret val` — abrupt return completion with value; no effects.
/// - `LoopPoll L` — safepoint marker on a back edge to L; alloc: safepoint;
///   debugger: loop OSR point.
/// - `Closure dst, fid` — closure object over function fid; alloc: **yes**;
///   rest none.
/// - `Call dst, callee, args[]` — full user code; exceptions: any; alloc: yes;
///   reentrancy: yes; suspension: yes (async callee); memory: arbitrary;
///   debugger: src map + call IC slot.
/// - `Throw val` — abrupt throw completion; propagates to handler or caller.
/// - `Catch dst` — handler-entry op: binds the pending exception to dst and
///   clears pending state; frame write only.
/// - `Tdz dst` — define `dst` as the TDZ sentinel (the uninitialized
///   `let`/`const` binding marker, pc_ssa.md §5.3 erratum C). Operands: none;
///   result: dst = TDZSentinel; effects/exceptions/alloc/reentrancy/
///   suspension: none; memory: frame write only. The sentinel is never a
///   normal JS value — see `CheckTDZ`.
/// - `CheckTDZ dst, src` — pc_ssa.md §5.3 erratum E: if `src` holds the TDZ
///   sentinel, produce a `ReferenceError` abrupt completion through the
///   exceptional path (handler table, exactly like `Throw`); otherwise
///   `dst = src`. Operands: src; result: dst; exceptions: ReferenceError;
///   alloc: no; reentrancy: no; suspension: no; memory: reads src, writes dst.
///   `dst` must differ from `src` (verifier-enforced): the checked result must
///   not itself be the sentinel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Instr {
    Const { dst: Reg, k: ConstIdx },
    Mov { dst: Reg, src: Reg },
    Undef { dst: Reg },
    Null { dst: Reg },
    Bool { dst: Reg, val: bool },
    Str { dst: Reg, k: ConstIdx },
    Tdz { dst: Reg },
    CheckTDZ { dst: Reg, src: Reg },
    ToBoolean { dst: Reg, src: Reg },
    /// `to_number rd, rs` — see `Opcode::ToNumber`.
    ToNumber { dst: Reg, src: Reg },
    /// `type_of rd, rs` — see `Opcode::TypeOf`.
    TypeOf { dst: Reg, src: Reg },
    /// `ref_error rd, rname` — see `Opcode::RefError`.
    RefError { dst: Reg, name: Reg },
    Add { dst: Reg, a: Reg, b: Reg },
    Sub { dst: Reg, a: Reg, b: Reg },
    Mul { dst: Reg, a: Reg, b: Reg },
    Div { dst: Reg, a: Reg, b: Reg },
    Mod { dst: Reg, a: Reg, b: Reg },
    Neg { dst: Reg, a: Reg },
    Not { dst: Reg, a: Reg },
    /// `bit_not rd, ra` — `~ra` (ToInt32 then complement). See Opcode::BitNot.
    BitNot { dst: Reg, a: Reg },
    /// Bitwise / shift / pow ops (ToInt32/ToUint32 semantics) — see the
    /// `Opcode::BitAnd`…`Opcode::Pow` family.
    BitAnd { dst: Reg, a: Reg, b: Reg },
    BitOr { dst: Reg, a: Reg, b: Reg },
    BitXor { dst: Reg, a: Reg, b: Reg },
    Shl { dst: Reg, a: Reg, b: Reg },
    Shr { dst: Reg, a: Reg, b: Reg },
    UShr { dst: Reg, a: Reg, b: Reg },
    Pow { dst: Reg, a: Reg, b: Reg },
    Eq { dst: Reg, a: Reg, b: Reg },
    Ne { dst: Reg, a: Reg, b: Reg },
    StrictEq { dst: Reg, a: Reg, b: Reg },
    StrictNe { dst: Reg, a: Reg, b: Reg },
    Lt { dst: Reg, a: Reg, b: Reg },
    Le { dst: Reg, a: Reg, b: Reg },
    Gt { dst: Reg, a: Reg, b: Reg },
    Ge { dst: Reg, a: Reg, b: Reg },
    Jmp { target: BlockId },
    /// Jump to `target` if ToBoolean(cond); otherwise fall through to the
    /// next block in layout order.
    Jcc { cond: Reg, target: BlockId },
    Ret { val: Reg },
    LoopPoll { target: BlockId },
    Closure { dst: Reg, fid: FuncIdx },
    Call { dst: Reg, callee: Reg, args: Vec<Reg> },
    /// `call_this rd, rf, rt, args[]` — call the already-fetched method `rf`
    /// with `this` = `rt` (no [[Get]]): the for-of head fetches `next` once
    /// at GetIterator time, per spec IteratorRecord.
    CallThis { dst: Reg, callee: Reg, this: Reg, args: Vec<Reg> },
    Throw { val: Reg },
    Catch { dst: Reg },
    // --- 1.4 Objects (Phase 2) ---
    /// `new_object rd` — ordinary object, empty shape, null proto. Alloc: yes.
    NewObject { dst: Reg },
    /// `get_prop rd, ro, rk` — property read incl. prototype chain. May call
    /// (getter) and allocate; exceptions: any (user code).
    GetProp { dst: Reg, obj: Reg, key: Reg },
    /// `set_prop rd, ro, rk, rv` — property write (own, with shape transition);
    /// result: Bool (strict-mode success). May call (setter) / allocate.
    SetProp { dst: Reg, obj: Reg, key: Reg, val: Reg },
    /// `get_prop_const rd, ro, K` — `GetProp` with the key taken from the
    /// constant pool (index K) instead of a `Str` register. Emitted only for
    /// a non-computed string-literal member key (`o.foo`), so the VM resolves
    /// the key once from the pool and never re-materializes a `Str` per
    /// execution. Runs the SAME property path as `GetProp` (own-data fast
    /// lane, prototype walk, accessors, Proxy, ICs, shape transitions); only
    /// the key source differs. `K` must index a `Constant::Str`/`Utf16`.
    GetPropConst { dst: Reg, obj: Reg, key: ConstIdx },
    /// `set_prop_const rd, ro, K, rv` — `SetProp` with the key from the
    /// constant pool (index K). The `SetProp` twin of `GetPropConst`:
    /// identical [[Set]] semantics, key resolved once from the pool.
    SetPropConst { dst: Reg, obj: Reg, key: ConstIdx, val: Reg },
    /// `define_field ro, rk, rv` — add an own private field (see
    /// `Opcode::DefineField`): the class-field-initializer write, which
    /// installs the field instead of brand-checking it. No result operand.
    DefineField { obj: Reg, key: Reg, val: Reg },
    /// `del_prop rd, ro, rk` — delete own property; result Bool. May call.
    DelProp { dst: Reg, obj: Reg, key: Reg },
    /// `has_prop rd, ro, rk` — `key in obj` incl. prototype chain; result Bool.
    HasProp { dst: Reg, obj: Reg, key: Reg },
    /// `get_proto rd, ro` — [[GetPrototypeOf]]; result Object or Null. May call.
    GetProto { dst: Reg, obj: Reg },
    /// `set_proto ro, rp` — [[SetPrototypeOf]]; no result. May call; TypeError.
    SetProto { obj: Reg, proto: Reg },
    /// §13.2.5.5 PropertyDefinitionEvaluation of __proto__: value.
    /// Unlike computed ["__proto__"], this never creates an own field.
    SetLiteralProto { obj: Reg, proto: Reg },
    // --- 1.5 Arrays (Phase 2) ---
    /// `new_array rd, rlen` — Array with `len` holes; RangeError if invalid.
    NewArray { dst: Reg, len: Reg },
    /// `get_elem rd, ra, ri` — element read; holes/OOB → undefined. May call.
    GetElem { dst: Reg, arr: Reg, idx: Reg },
    /// `set_elem ra, ri, rv` — element write; may grow the backing store.
    SetElem { arr: Reg, idx: Reg, val: Reg },
    /// `array_length rd, ra` — length (never negative). Never throws.
    ArrayLength { dst: Reg, arr: Reg },
    /// `array_push rd, ra, rv` — append; rd = new length. Alloc: yes.
    ArrayPush { dst: Reg, arr: Reg, val: Reg },
    // --- 1.6 Functions / calls, extended (Phase 2) ---
    /// `call_method rd, ro, rk, args[]` — callee = GetProp(ro, rk), this = ro.
    CallMethod { dst: Reg, obj: Reg, key: Reg, args: Vec<Reg> },
    /// `new rd, rf, args[]` — construct: this = fresh object; if the ctor
    /// returns an object that is the result, else the fresh object.
    New { dst: Reg, ctor: Reg, args: Vec<Reg> },
    /// `get_this rd` — the frame's `this` binding. Never throws.
    GetThis { dst: Reg },
    /// `make_arguments rd` — see `Opcode::MakeArguments`. Alloc: yes.
    MakeArguments { dst: Reg },
    /// `get_self_closure rd` — see `Opcode::GetSelfClosure`.
    GetSelfClosure { dst: Reg },
    /// `closure_env rd, fid, renv` — closure object capturing env object renv.
    /// Alloc: yes.
    ClosureEnv { dst: Reg, fid: FuncIdx, env: Reg },
    /// `get_env rd, rname` — read captured binding `rname` (a string) from the
    /// frame's closure environment. ReferenceError if unbound.
    GetEnv { dst: Reg, name: Reg },
    /// `set_env rname, rs` — write captured binding in the frame's environment.
    SetEnv { name: Reg, src: Reg },
    // --- strings (Phase 2) ---
    /// `str_len rd, rs` — UTF-16 code-unit length. Never throws, no alloc.
    StrLen { dst: Reg, src: Reg },
    /// `str_char_at rd, rs, ri` — 1-char string at index, "" if OOB. Alloc: yes.
    StrCharAt { dst: Reg, src: Reg, idx: Reg },
    /// `str_slice rd, rs, ri_start, ri_end` — substring from start to end.
    /// Alloc: yes (result string). May throw TypeError on non-string receiver.
    StrSlice { dst: Reg, src: Reg, start: Reg, end: Reg },
    // --- 1.8 Exceptions, extended (Phase 2) ---
    /// `iterator_close riter, rthrowing[, rdone]` — call the iterator's
    /// `return` method if present (for-of / destructuring abrupt completion).
    /// When `rdone` is present and holds a true value the iterator already
    /// reported [[Done]], so the close is skipped entirely (spec
    /// IteratorDestructuringAssignmentEvaluation step 5). May call/throw.
    IteratorClose {
        iter: Reg,
        throwing: Reg,
        done: Option<Reg>,
    },
    // --- iteration / enumeration (for-of / for-in, Phase C) ---
    /// `get_iterator rd, ro` — see `Opcode::GetIterator`. May push a callee
    /// frame (the `obj[Symbol.iterator]()` call); when it does, `rd` is
    /// written by the return path, exactly like `Call`.
    GetIterator { dst: Reg, obj: Reg },
    /// `iterator_done rd, rres` — see `Opcode::IteratorDone`.
    IteratorDone { dst: Reg, res: Reg },
    /// `enum_keys rd, ro` — see `Opcode::EnumKeys`.
    EnumKeys { dst: Reg, obj: Reg },
    /// `set_global_env renv` — see `Opcode::SetGlobalEnv`.
    SetGlobalEnv { env: Reg },
    /// `get_global_env rd` — see `Opcode::GetGlobalEnv`.
    GetGlobalEnv { dst: Reg },
    // --- 1.7 Control flow, abrupt completions (Phase C8) ---
    /// `break L` — abrupt break completion; runs covering finally blocks
    /// (inner-to-outer) then transfers to block `L`. No value, no effects
    /// beyond the finally runs; the label was resolved to `L` by the lowerer.
    Break { target: BlockId },
    /// `continue L` — abrupt continue completion; same finally semantics as
    /// `break`, then transfers to block `L` (the loop's continue point).
    Continue { target: BlockId },
    // --- 1.9 Suspension (Phase C8) ---
    /// `yield rd, rv` — push `rv` onto the current frame's yield queue,
    /// `rd = undefined`. Only legal inside a generator function body (the
    /// lowerer enforces it; the interpreter double-checks and returns Err).
    /// No heap allocation (the queue is frame-local), no reentrancy.
    Yield { dst: Reg, val: Reg },
    /// `yield* rd, rv` — flatten `rv` (array elements / string chars / the
    /// single value otherwise) onto the yield queue, `rd = undefined`.
    YieldStar { dst: Reg, val: Reg },
    /// `await rd, rv` — if `rv` is a fulfilled Promise object, `rd` is its
    /// value; otherwise `rd = rv`. Never throws, no allocation.
    Await { dst: Reg, val: Reg },
    /// `gen_param_bound` — see `Opcode::GenParamBound`: the end of a
    /// generator's parameter prologue, where a just-called sync generator
    /// parks. No operands; no effects; a no-op when executed.
    GenParamBound,
    // --- classes (Phase C extension) ---
    /// `new_class rd, rs` — see `Opcode::NewClass`.
    NewClass { dst: Reg, super_: Reg },
    /// `super_proto rd, rs` — see `Opcode::SuperProto`.
    SuperProto { dst: Reg, super_: Reg },
    /// `instance_of rd, rl, rr` — see `Opcode::InstanceOf`.
    InstanceOf { dst: Reg, lhs: Reg, rhs: Reg },
    /// `super_call rd, rargs` — see `Opcode::SuperCall`.
    SuperCall { dst: Reg, args: Reg },
    /// `super_method_call rd, rkey, rargs` — see `Opcode::SuperMethodCall`.
    /// `home` is `Some` only for a `static` member body, where the lowering
    /// has already computed `GetProto(class)` (the static member's
    /// `[[HomeObject]]`); `None` derives the instance rule
    /// `GetProto(class.prototype)` at runtime, as before.
    SuperMethodCall { dst: Reg, key: Reg, args: Reg, home: Option<Reg> },
    /// `to_prop_key rd, rs` — see `Opcode::ToPropKey`.
    ToPropKey { dst: Reg, src: Reg },
    /// `check_base ro` — RequireObjectCoercible on `ro`: a `null`/`undefined`
    /// receiver is a TypeError, anything else falls through. Emitted BEFORE a
    /// computed member key's `ToPropKey` so the receiver is validated first:
    /// node/V8 report `Cannot read properties of null` for `null[{toString(){
    /// throw …}}]` and never run the key's `toString` (ES
    /// EvaluatePropertyAccessWithExpressionKey evaluates the base reference
    /// before the key, and the property access itself rejects a nullish
    /// receiver). No destination, no allocation; may throw TypeError.
    CheckBase { obj: Reg },
    /// `rest_args rd, skip` — see `Opcode::RestArgs`.
    RestArgs { dst: Reg, skip: u32 },
    /// `get_cur_env rd` — see `Opcode::GetCurEnv`.
    GetCurEnv { dst: Reg },
    /// `push_env renv` — see `Opcode::PushEnv`.
    PushEnv { env: Reg },
    /// `enum_own_keys rd, ro` — see `Opcode::EnumOwnKeys`.
    EnumOwnKeys { dst: Reg, obj: Reg },
    /// `call_spread rd, rcallee, rargs` — see `Opcode::CallSpread`.
    CallSpread { dst: Reg, callee: Reg, args: Reg },
    /// `call_method_spread rd, ro, rk, rargs` — see `Opcode::CallMethodSpread`.
    CallMethodSpread { dst: Reg, obj: Reg, key: Reg, args: Reg },
    /// `new_spread rd, rctor, rargs` — see `Opcode::NewSpread`.
    NewSpread { dst: Reg, ctor: Reg, args: Reg },
    /// `push_with_env ro` — see `Opcode::PushWithEnv`.
    PushWithEnv { obj: Reg },
    /// `pop_env` — see `Opcode::PopEnv`.
    PopEnv,
    /// `get_env_strict rd, rname` — see `Opcode::GetEnvStrict`.
    GetEnvStrict { dst: Reg, name: Reg },
    /// `dyn_delete rd, rname` — see `Opcode::DynDelete`.
    DynDelete { dst: Reg, name: Reg },
    /// `set_env_strict rname, rs` — see `Opcode::SetEnvStrict`.
    SetEnvStrict { name: Reg, src: Reg },
    /// `eval rd, rs` — see `Opcode::Eval`.
    Eval { dst: Reg, src: Reg },
    /// `new_array_holes rd, rlen` — see `Opcode::NewArrayHoles`.
    NewArrayHoles { dst: Reg, len: Reg },
    CallThisSpread { dst: Reg, callee: Reg, this: Reg, args: Reg },
    ToNumeric { dst: Reg, src: Reg },
    NumericStep { dst: Reg, src: Reg, inc: bool },
    /// `using_bind rrecv, rmethod, rsrc` — see `Opcode::UsingBind`.
    UsingBind { recv: Reg, method: Reg, src: Reg },
    /// `dispose rrecv, rmethod, rerr` — see `Opcode::Dispose`.
    Dispose { recv: Reg, method: Reg, err: Reg },
    /// `dispose_seed rerr, rsrc` — see `Opcode::DisposeSeed`.
    DisposeSeed { err: Reg, src: Reg },
    /// `dispose_end rerr` — see `Opcode::DisposeEnd`.
    DisposeEnd { err: Reg },
    /// `get_env_ref rd, rname` — see `Opcode::GetEnvRef`.
    GetEnvRef { dst: Reg, name: Reg },
    /// `set_env_ref renv, rname, rs` — see `Opcode::SetEnvRef`.
    SetEnvRef { env: Reg, name: Reg, src: Reg },
    /// `call_method_const rd, ro, K, args[]` — see `Opcode::CallMethodConst`.
    /// The `CallMethod` twin of `GetPropConst`: the method key is the
    /// constant-pool string at index `K`, resolved once per execution
    /// instead of through a `Str` register. Every other field (receiver,
    /// argument list, result register, effects, exceptions, suspension) is
    /// identical to `CallMethod`.
    CallMethodConst { dst: Reg, obj: Reg, method: ConstIdx, args: Vec<Reg> },
}

impl Instr {
    pub fn opcode(&self) -> Opcode {
        match self {
            Instr::Const { .. } => Opcode::Const,
            Instr::Mov { .. } => Opcode::Mov,
            Instr::Undef { .. } => Opcode::Undef,
            Instr::Null { .. } => Opcode::Null,
            Instr::Bool { .. } => Opcode::Bool,
            Instr::Str { .. } => Opcode::Str,
            Instr::Tdz { .. } => Opcode::Tdz,
            Instr::CheckTDZ { .. } => Opcode::CheckTDZ,
            Instr::ToBoolean { .. } => Opcode::ToBoolean,
            Instr::ToNumber { .. } => Opcode::ToNumber,
            Instr::ToNumeric { .. } => Opcode::ToNumeric,
            Instr::NumericStep { .. } => Opcode::NumericStep,
            Instr::TypeOf { .. } => Opcode::TypeOf,
            Instr::RefError { .. } => Opcode::RefError,
            Instr::Add { .. } => Opcode::Add,
            Instr::Sub { .. } => Opcode::Sub,
            Instr::Mul { .. } => Opcode::Mul,
            Instr::Div { .. } => Opcode::Div,
            Instr::Mod { .. } => Opcode::Mod,
            Instr::Neg { .. } => Opcode::Neg,
            Instr::Not { .. } => Opcode::Not,
            Instr::BitNot { .. } => Opcode::BitNot,
            Instr::BitAnd { .. } => Opcode::BitAnd,
            Instr::BitOr { .. } => Opcode::BitOr,
            Instr::BitXor { .. } => Opcode::BitXor,
            Instr::Shl { .. } => Opcode::Shl,
            Instr::Shr { .. } => Opcode::Shr,
            Instr::UShr { .. } => Opcode::UShr,
            Instr::Pow { .. } => Opcode::Pow,
            Instr::Eq { .. } => Opcode::Eq,
            Instr::Ne { .. } => Opcode::Ne,
            Instr::StrictEq { .. } => Opcode::StrictEq,
            Instr::StrictNe { .. } => Opcode::StrictNe,
            Instr::Lt { .. } => Opcode::Lt,
            Instr::Le { .. } => Opcode::Le,
            Instr::Gt { .. } => Opcode::Gt,
            Instr::Ge { .. } => Opcode::Ge,
            Instr::Jmp { .. } => Opcode::Jmp,
            Instr::Jcc { .. } => Opcode::Jcc,
            Instr::Ret { .. } => Opcode::Ret,
            Instr::LoopPoll { .. } => Opcode::LoopPoll,
            Instr::Closure { .. } => Opcode::Closure,
            Instr::Call { .. } => Opcode::Call,
            Instr::CallThis { .. } => Opcode::CallThis,
            Instr::Throw { .. } => Opcode::Throw,
            Instr::Catch { .. } => Opcode::Catch,
            Instr::NewObject { .. } => Opcode::NewObject,
            Instr::GetProp { .. } => Opcode::GetProp,
            Instr::SetProp { .. } => Opcode::SetProp,
            Instr::GetPropConst { .. } => Opcode::GetPropConst,
            Instr::SetPropConst { .. } => Opcode::SetPropConst,
            Instr::DefineField { .. } => Opcode::DefineField,
            Instr::DelProp { .. } => Opcode::DelProp,
            Instr::HasProp { .. } => Opcode::HasProp,
            Instr::GetProto { .. } => Opcode::GetProto,
            Instr::SetProto { .. } => Opcode::SetProto,
            Instr::SetLiteralProto { .. } => Opcode::SetLiteralProto,
            Instr::NewArray { .. } => Opcode::NewArray,
            Instr::GetElem { .. } => Opcode::GetElem,
            Instr::SetElem { .. } => Opcode::SetElem,
            Instr::ArrayLength { .. } => Opcode::ArrayLength,
            Instr::ArrayPush { .. } => Opcode::ArrayPush,
            Instr::CallMethod { .. } => Opcode::CallMethod,
            Instr::New { .. } => Opcode::New,
            Instr::GetThis { .. } => Opcode::GetThis,
            Instr::MakeArguments { .. } => Opcode::MakeArguments,
            Instr::GetSelfClosure { .. } => Opcode::GetSelfClosure,
            Instr::ClosureEnv { .. } => Opcode::ClosureEnv,
            Instr::GetEnv { .. } => Opcode::GetEnv,
            Instr::SetEnv { .. } => Opcode::SetEnv,
            Instr::StrLen { .. } => Opcode::StrLen,
            Instr::StrCharAt { .. } => Opcode::StrCharAt,
            Instr::StrSlice { .. } => Opcode::StrSlice,
            Instr::IteratorClose { .. } => Opcode::IteratorClose,
            Instr::GetIterator { .. } => Opcode::GetIterator,
            Instr::IteratorDone { .. } => Opcode::IteratorDone,
            Instr::EnumKeys { .. } => Opcode::EnumKeys,
            Instr::SetGlobalEnv { .. } => Opcode::SetGlobalEnv,
            Instr::GetGlobalEnv { .. } => Opcode::GetGlobalEnv,
            Instr::Break { .. } => Opcode::Break,
            Instr::Continue { .. } => Opcode::Continue,
            Instr::Yield { .. } => Opcode::Yield,
            Instr::YieldStar { .. } => Opcode::YieldStar,
            Instr::Await { .. } => Opcode::Await,
            Instr::GenParamBound => Opcode::GenParamBound,
            Instr::NewClass { .. } => Opcode::NewClass,
            Instr::SuperProto { .. } => Opcode::SuperProto,
            Instr::InstanceOf { .. } => Opcode::InstanceOf,
            Instr::SuperCall { .. } => Opcode::SuperCall,
            Instr::SuperMethodCall { .. } => Opcode::SuperMethodCall,
            Instr::ToPropKey { .. } => Opcode::ToPropKey,
            Instr::CheckBase { .. } => Opcode::CheckBase,
            Instr::RestArgs { .. } => Opcode::RestArgs,
            Instr::GetCurEnv { .. } => Opcode::GetCurEnv,
            Instr::PushEnv { .. } => Opcode::PushEnv,
            Instr::EnumOwnKeys { .. } => Opcode::EnumOwnKeys,
            Instr::CallSpread { .. } => Opcode::CallSpread,
            Instr::CallThisSpread { .. } => Opcode::CallThisSpread,
            Instr::CallMethodSpread { .. } => Opcode::CallMethodSpread,
            Instr::CallMethodConst { .. } => Opcode::CallMethodConst,
            Instr::NewSpread { .. } => Opcode::NewSpread,
            Instr::PushWithEnv { .. } => Opcode::PushWithEnv,
            Instr::PopEnv => Opcode::PopEnv,
            Instr::GetEnvStrict { .. } => Opcode::GetEnvStrict,
            Instr::DynDelete { .. } => Opcode::DynDelete,
            Instr::SetEnvStrict { .. } => Opcode::SetEnvStrict,
            Instr::Eval { .. } => Opcode::Eval,
            Instr::NewArrayHoles { .. } => Opcode::NewArrayHoles,
            Instr::UsingBind { .. } => Opcode::UsingBind,
            Instr::Dispose { .. } => Opcode::Dispose,
            Instr::DisposeSeed { .. } => Opcode::DisposeSeed,
            Instr::DisposeEnd { .. } => Opcode::DisposeEnd,
            Instr::GetEnvRef { .. } => Opcode::GetEnvRef,
            Instr::SetEnvRef { .. } => Opcode::SetEnvRef,
        }
    }

    /// Registers written by this instruction.
    pub fn defs(&self) -> Vec<Reg> {
        match self {
            Instr::Const { dst, .. }
            | Instr::Mov { dst, .. }
            | Instr::Undef { dst }
            | Instr::Null { dst }
            | Instr::Bool { dst, .. }
            | Instr::Str { dst, .. }
            | Instr::Tdz { dst }
            | Instr::CheckTDZ { dst, .. }
            | Instr::ToBoolean { dst, .. }
            | Instr::ToNumber { dst, .. }
            | Instr::ToNumeric { dst, .. }
            | Instr::NumericStep { dst, .. }
            | Instr::TypeOf { dst, .. }
            | Instr::RefError { dst, .. }
            | Instr::Add { dst, .. }
            | Instr::Sub { dst, .. }
            | Instr::Mul { dst, .. }
            | Instr::Div { dst, .. }
            | Instr::Mod { dst, .. }
            | Instr::Neg { dst, .. }
            | Instr::Not { dst, .. }
            | Instr::BitNot { dst, .. }
            | Instr::BitAnd { dst, .. }
            | Instr::BitOr { dst, .. }
            | Instr::BitXor { dst, .. }
            | Instr::Shl { dst, .. }
            | Instr::Shr { dst, .. }
            | Instr::UShr { dst, .. }
            | Instr::Pow { dst, .. }
            | Instr::Eq { dst, .. }
            | Instr::Ne { dst, .. }
            | Instr::StrictEq { dst, .. }
            | Instr::StrictNe { dst, .. }
            | Instr::Lt { dst, .. }
            | Instr::Le { dst, .. }
            | Instr::Gt { dst, .. }
            | Instr::Ge { dst, .. }
            | Instr::Closure { dst, .. }
            | Instr::Call { dst, .. }
            | Instr::CallThis { dst, .. }
            | Instr::Catch { dst } => vec![*dst],
            Instr::NewObject { dst }
            | Instr::GetProp { dst, .. }
            | Instr::SetProp { dst, .. }
            | Instr::GetPropConst { dst, .. }
            | Instr::SetPropConst { dst, .. }
            | Instr::DelProp { dst, .. }
            | Instr::HasProp { dst, .. }
            | Instr::GetProto { dst, .. }
            | Instr::NewArray { dst, .. }
            | Instr::GetElem { dst, .. }
            | Instr::ArrayLength { dst, .. }
            | Instr::ArrayPush { dst, .. }
            | Instr::CallMethod { dst, .. }
            | Instr::CallMethodConst { dst, .. }
            | Instr::New { dst, .. }
            | Instr::GetThis { dst }
            | Instr::MakeArguments { dst }
            | Instr::GetSelfClosure { dst }
            | Instr::ClosureEnv { dst, .. }
            | Instr::GetEnv { dst, .. }
            | Instr::GetEnvRef { dst, .. }
            | Instr::StrLen { dst, .. }
            | Instr::StrCharAt { dst, .. }
            | Instr::StrSlice { dst, .. }
            | Instr::IteratorDone { dst, .. }
            | Instr::EnumKeys { dst, .. }
            | Instr::GetGlobalEnv { dst }
            | Instr::GetIterator { dst, .. }
            | Instr::Yield { dst, .. }
            | Instr::YieldStar { dst, .. }
            | Instr::Await { dst, .. }
            | Instr::NewClass { dst, .. }
            | Instr::SuperProto { dst, .. }
            | Instr::InstanceOf { dst, .. }
            | Instr::SuperCall { dst, .. }
            | Instr::SuperMethodCall { dst, .. }
            | Instr::ToPropKey { dst, .. }
            | Instr::RestArgs { dst, .. }
            | Instr::GetCurEnv { dst }
            | Instr::EnumOwnKeys { dst, .. }
            | Instr::CallSpread { dst, .. }
            | Instr::CallThisSpread { dst, .. }
            | Instr::CallMethodSpread { dst, .. }
            | Instr::NewSpread { dst, .. }
            | Instr::GetEnvStrict { dst, .. }
            | Instr::DynDelete { dst, .. }
            | Instr::Eval { dst, .. }
            | Instr::NewArrayHoles { dst, .. } => vec![*dst],
            Instr::UsingBind { recv, method, .. } => vec![*recv, *method],
            Instr::DisposeSeed { err, .. } => vec![*err],
            Instr::SetProto { .. } | Instr::SetLiteralProto { .. } | Instr::SetElem { .. } | Instr::SetEnv { .. }
            | Instr::IteratorClose { .. } | Instr::SetGlobalEnv { .. }
            | Instr::PushEnv { .. } | Instr::PopEnv | Instr::PushWithEnv { .. }
            | Instr::SetEnvStrict { .. } | Instr::GenParamBound
            | Instr::CheckBase { .. } | Instr::DefineField { .. }
            | Instr::Dispose { .. } | Instr::DisposeEnd { .. }
            | Instr::SetEnvRef { .. } => vec![],
            // `define_field` writes a heap field, not a register.
            Instr::DefineField { .. } => vec![],
            Instr::Jmp { .. } | Instr::Jcc { .. } | Instr::Ret { .. } | Instr::LoopPoll { .. }
            | Instr::Throw { .. } | Instr::Break { .. } | Instr::Continue { .. } => vec![],
        }
    }

    /// Registers read by this instruction.
    pub fn uses(&self) -> Vec<Reg> {
        match self {
            Instr::Mov { src, .. } => vec![*src],
            Instr::CheckTDZ { src, .. } => vec![*src],
            Instr::ToBoolean { src, .. } | Instr::ToNumber { src, .. } | Instr::ToNumeric { src, .. } | Instr::NumericStep { src, .. } | Instr::Neg { a: src, .. }
            | Instr::Not { a: src, .. } | Instr::BitNot { a: src, .. } | Instr::TypeOf { src, .. } => {
                vec![*src]
            }
            Instr::RefError { name, .. } => vec![*name],
            Instr::Add { a, b, .. }
            | Instr::Sub { a, b, .. }
            | Instr::Mul { a, b, .. }
            | Instr::Div { a, b, .. }
            | Instr::Mod { a, b, .. }
            | Instr::BitAnd { a, b, .. }
            | Instr::BitOr { a, b, .. }
            | Instr::BitXor { a, b, .. }
            | Instr::Shl { a, b, .. }
            | Instr::Shr { a, b, .. }
            | Instr::UShr { a, b, .. }
            | Instr::Pow { a, b, .. }
            | Instr::Eq { a, b, .. }
            | Instr::Ne { a, b, .. }
            | Instr::StrictEq { a, b, .. }
            | Instr::StrictNe { a, b, .. }
            | Instr::Lt { a, b, .. }
            | Instr::Le { a, b, .. }
            | Instr::Gt { a, b, .. }
            | Instr::Ge { a, b, .. } => vec![*a, *b],
            Instr::Jcc { cond, .. } => vec![*cond],
            Instr::Ret { val } | Instr::Throw { val } => vec![*val],
            Instr::UsingBind { src, .. } => vec![*src],
            Instr::Dispose { recv, method, err, .. } => vec![*recv, *method, *err],
            Instr::DisposeSeed { src, .. } => vec![*src],
            Instr::DisposeEnd { err, .. } => vec![*err],
            Instr::Call { callee, args, .. } => {
                let mut v = vec![*callee];
                v.extend_from_slice(args);
                v
            }
            Instr::CallThis { callee, this, args, .. } => {
                let mut v = vec![*callee, *this];
                v.extend_from_slice(args);
                v
            }
            Instr::GetProp { obj, key, .. } | Instr::DelProp { obj, key, .. }
            | Instr::HasProp { obj, key, .. } => vec![*obj, *key],
            Instr::GetPropConst { obj, .. } => vec![*obj],
            Instr::SetProp { obj, key, val, .. } => vec![*obj, *key, *val],
            Instr::SetPropConst { obj, val, .. } => vec![*obj, *val],
            Instr::DefineField { obj, key, val } => vec![*obj, *key, *val],
            Instr::GetProto { obj, .. } => vec![*obj],
            Instr::SetProto { obj, proto } | Instr::SetLiteralProto { obj, proto } => vec![*obj, *proto],
            Instr::NewArray { len, .. } => vec![*len],
            Instr::GetElem { arr, idx, .. } => vec![*arr, *idx],
            Instr::SetElem { arr, idx, val } => vec![*arr, *idx, *val],
            Instr::ArrayLength { arr, .. } => vec![*arr],
            Instr::ArrayPush { arr, val, .. } => vec![*arr, *val],
            Instr::CallMethod { obj, key, args, .. } => {
                let mut v = vec![*obj, *key];
                v.extend_from_slice(args);
                v
            }
            // The key comes from the constant pool, so only the receiver and
            // the argument registers are read (mirrors `GetPropConst`).
            Instr::CallMethodConst { obj, args, .. } => {
                let mut v = vec![*obj];
                v.extend_from_slice(args);
                v
            }
            Instr::New { ctor, args, .. } => {
                let mut v = vec![*ctor];
                v.extend_from_slice(args);
                v
            }
            Instr::ClosureEnv { env, .. } => vec![*env],
            Instr::GetEnv { name, .. } => vec![*name],
            Instr::SetEnv { name, src } => vec![*name, *src],
            Instr::GetEnvRef { name, .. } => vec![*name],
            Instr::SetEnvRef { env, name, src } => vec![*env, *name, *src],
            Instr::StrLen { src, .. } => vec![*src],
            Instr::StrCharAt { src, idx, .. } => vec![*src, *idx],
            Instr::StrSlice { src, start, end, .. } => vec![*src, *start, *end],
            Instr::IteratorClose { iter, throwing, done } => {
                let mut v = vec![*iter, *throwing];
                v.extend(done);
                v
            }
            Instr::GetIterator { obj, .. } => vec![*obj],
            Instr::IteratorDone { res, .. } => vec![*res],
            Instr::EnumKeys { obj, .. } => vec![*obj],
            Instr::SetGlobalEnv { env } => vec![*env],
            Instr::Yield { val, .. } | Instr::YieldStar { val, .. } | Instr::Await { val, .. } => vec![*val],
            Instr::NewClass { super_, .. } | Instr::SuperProto { super_, .. } => vec![*super_],
            Instr::InstanceOf { lhs, rhs, .. } => vec![*lhs, *rhs],
            Instr::SuperCall { args, .. } => vec![*args],
            Instr::SuperMethodCall { key, args, home, .. } => {
                let mut v = vec![*key, *args];
                if let Some(h) = home {
                    v.push(*h);
                }
                v
            }
            Instr::ToPropKey { src, .. } => vec![*src],
            Instr::CheckBase { obj } => vec![*obj],
            Instr::PushEnv { env } => vec![*env],
            Instr::EnumOwnKeys { obj, .. } => vec![*obj],
            Instr::CallSpread { callee, args, .. } => vec![*callee, *args],
            Instr::CallThisSpread { callee,this,args,.. } => vec![*callee,*this,*args],
            Instr::CallMethodSpread { obj, key, args, .. } => vec![*obj, *key, *args],
            Instr::NewSpread { ctor, args, .. } => vec![*ctor, *args],
            Instr::PushWithEnv { obj } => vec![*obj],
            Instr::GetEnvStrict { name, .. } | Instr::DynDelete { name, .. } => vec![*name],
            Instr::SetEnvStrict { name, src } => vec![*name, *src],
            Instr::Eval { src, .. } => vec![*src],
            Instr::NewArrayHoles { len, .. } => vec![*len],
            Instr::Const { .. } | Instr::Undef { .. } | Instr::Null { .. } | Instr::Bool { .. }
            | Instr::Str { .. } | Instr::Tdz { .. } | Instr::Jmp { .. } | Instr::LoopPoll { .. }
            | Instr::Closure { .. } | Instr::NewObject { .. } | Instr::GetThis { .. }
            | Instr::MakeArguments { .. }
            | Instr::GetSelfClosure { .. } | Instr::GetGlobalEnv { .. }
            | Instr::RestArgs { .. } | Instr::GetCurEnv { .. }
            | Instr::Catch { .. } | Instr::Break { .. } | Instr::Continue { .. }
            | Instr::PopEnv | Instr::GenParamBound => vec![],
        }
    }

    /// Block targets of this instruction (branch targets; Jcc's fallthrough is
    /// implicit = next block in layout order).
    pub fn branch_targets(&self) -> Vec<BlockId> {
        match self {
            Instr::Jmp { target } | Instr::Jcc { target, .. } | Instr::LoopPoll { target }
            | Instr::Break { target } | Instr::Continue { target } => vec![*target],
            _ => vec![],
        }
    }

    /// Retarget this instruction's single result register to `new`.
    ///
    /// Used by the lowerer's copy coalescer: when an instruction that computes
    /// a temporary `v` is immediately followed by `Mov r, v` and `v` is dead
    /// afterwards, the producer can write `r` directly and the `Mov`
    /// disappears. This is a register-allocation cleanup only — no opcode
    /// changes meaning, no effect/exception/safepoint contract changes, and
    /// the value written is identical.
    ///
    /// Returns `false` (leaving the instruction untouched) for every
    /// instruction whose `dst` is not a plain output: `CheckTDZ` requires
    /// `dst != src` (erratum E), `Catch` binds a handler slot at a fixed
    /// position, and the terminator/branch forms have no result at all.
    pub fn retarget_dst(&mut self, new: Reg) -> bool {
        match self {
            Instr::Const { dst, .. }
            | Instr::Mov { dst, .. }
            | Instr::Undef { dst }
            | Instr::Null { dst }
            | Instr::Bool { dst, .. }
            | Instr::Str { dst, .. }
            | Instr::ToBoolean { dst, .. }
            | Instr::ToNumber { dst, .. }
            | Instr::ToNumeric { dst, .. }
            | Instr::NumericStep { dst, .. }
            | Instr::TypeOf { dst, .. }
            | Instr::Add { dst, .. }
            | Instr::Sub { dst, .. }
            | Instr::Mul { dst, .. }
            | Instr::Div { dst, .. }
            | Instr::Mod { dst, .. }
            | Instr::Neg { dst, .. }
            | Instr::Not { dst, .. }
            | Instr::BitNot { dst, .. }
            | Instr::BitAnd { dst, .. }
            | Instr::BitOr { dst, .. }
            | Instr::BitXor { dst, .. }
            | Instr::Shl { dst, .. }
            | Instr::Shr { dst, .. }
            | Instr::UShr { dst, .. }
            | Instr::Pow { dst, .. }
            | Instr::Eq { dst, .. }
            | Instr::Ne { dst, .. }
            | Instr::StrictEq { dst, .. }
            | Instr::StrictNe { dst, .. }
            | Instr::Lt { dst, .. }
            | Instr::Le { dst, .. }
            | Instr::Gt { dst, .. }
            | Instr::Ge { dst, .. }
            | Instr::GetProp { dst, .. }
            | Instr::GetPropConst { dst, .. }
            | Instr::GetElem { dst, .. }
            | Instr::ArrayLength { dst, .. }
            | Instr::StrLen { dst, .. }
            | Instr::NewObject { dst }
            | Instr::GetEnv { dst, .. }
            | Instr::GetEnvStrict { dst, .. }
            | Instr::HasProp { dst, .. } => {
                *dst = new;
                true
            }
            _ => false,
        }
    }
}
