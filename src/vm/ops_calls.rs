// JX-VM Call Operations — Phase 2 (spec/bytecode-semantics.md §1.6)
//
// Closures: `Closure` (Phase 1) is a bare function index; `ClosureEnv` wraps a
// function id + captured environment object in a heap closure object
// (FLAG_CLOSURE, fields [fid, env]). `Call` binds this=undefined,
// `CallMethod` binds this=receiver, `New` binds this=fresh object and applies
// the constructor-return rule. Captured bindings are read/written with
// GetEnv/SetEnv through the frame's environment object.
//
// M2 Core Built-ins (AGENTS.md §2.1): Function.prototype.call/apply, Reflect.apply
// using shared guard recipes from vm_ic.rs (GuardCallable, GuardCallTarget).

use crate::reference::interpreter::{ObjectRef, Value};
use crate::vm::bytecode::BytecodeModule;
use crate::vm::Instr;
use crate::vm::helpers::{heap_get, heap_get_mut, prop_key, PropKey, FLAG_CLOSURE, FLAG_ARRAY};
use crate::vm::interpreter::{Frame, Interpreter};
use crate::vm::bytecode::Pc;

/// A String callee as node spells it inside `<callee> is not a function`.
///
/// node prints the **source text** of a non-literal callee (`f`, `o.a`, `a[0]`)
/// but the *value* of a literal one, and it normalises every string-literal
/// spelling to double quotes with **no escaping** — measured on v22.24.0:
/// `"s"()`, `'s'()` and `` `s`() `` all report `"s" is not a function`;
/// `'a"b'()` reports `"a"b" is not a function`; `'a\nb'()` embeds the raw
/// newline; `'a\u00e9'()` embeds the raw `é`. This reproduces that exactly.
/// The register bytecode carries a register, not a source slice, so a
/// non-literal callee is printed by its value too (see `callee_text`).
fn quote_callee_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    out.push_str(s);
    out.push('"');
    out
}

// Cached lexical binding metadata. A shape's field names are immutable:
// the (heap owner, shape id, exact name) triple identifies both its slot and
// the compiler-owned const/function-name marker fields. This replaces the
// full field-list scan on repeated SetMutableBinding operations. The small
// direct-mapped cache never owns guest Values, GC handles, or raw pointers.
struct EnvBindSlotEntry {
    owner: u64,
    shape_id: u32,
    name: String,
    slot: Option<usize>,
    is_const: bool,
    is_fnro: bool,
}
thread_local! {
    static ENV_BIND_SLOTS: std::cell::RefCell<Vec<Option<EnvBindSlotEntry>>> =
        std::cell::RefCell::new(std::iter::repeat_with(|| None).take(256).collect());
}
/// The generic lexical-TDZ message `env_lookup` raises for a slot holding the
/// sentinel. Only its prefix is matched; the label varies per binding.
const LEXICAL_TDZ_ERROR: &str = "ReferenceError: Cannot access '";
/// ES 8.1.1.3.4: reading `this` in a derived constructor before `super()`
/// completes. node's wording names both the access and the return.
const THIS_TDZ_ERROR: &str = "ReferenceError: Must call super constructor in derived class before accessing 'this' or returning from derived constructor";
#[inline]
fn env_bind_meta(
    heap: &crate::reference::interpreter::Heap,
    shape: &crate::runtime::value::Shape,
    name: &str,
) -> Option<(usize, bool, bool)> {
    let owner = heap.owner_id();
    let bytes = name.as_bytes();
    let bucket = ((owner as usize).wrapping_mul(0x9e3779b1)
        ^ (shape.id as usize).wrapping_mul(0x85ebca6b)
        ^ (name.len().wrapping_mul(0xc2b2ae35))
        ^ (bytes.first().copied().unwrap_or(0) as usize).wrapping_mul(0x27d4eb2f)
        ^ (bytes.last().copied().unwrap_or(0) as usize).wrapping_mul(0x165667b1)) & 255;
    ENV_BIND_SLOTS.with(|cell| {
        let mut cache = cell.borrow_mut();
        if let Some(hit) = &cache[bucket] {
            if hit.owner == owner && hit.shape_id == shape.id && hit.name == name {
                return hit.slot.map(|slot| (slot, hit.is_const, hit.is_fnro));
            }
        }
        let mut slot = None;
        let mut is_const = false;
        let mut is_fnro = false;
        for (i, f) in shape.field_names.iter().enumerate() {
            if f == name {
                slot = Some(i);
            } else if f.strip_prefix("«const»") == Some(name) {
                is_const = true;
            } else if f.strip_prefix("«fnro»") == Some(name) {
                is_fnro = true;
            }
        }
        cache[bucket] = Some(EnvBindSlotEntry {
            owner, shape_id: shape.id, name: name.to_owned(),
            slot, is_const, is_fnro,
        });
        slot.map(|slot| (slot, is_const, is_fnro))
    })
}

/// The bound-function marker test (`«target»`/`«this»`/`«args»`) on a shape
/// the caller has ALREADY fetched.
///
/// [`crate::vm::helpers::has_bound_function_fields`] answers the same question
/// from an object handle, which costs a second header probe plus a second
/// shape fetch on a call path that has just resolved both for the
/// `FLAG_CLOSURE` bit. Same predicate: all three marker names must be present,
/// in any order.
#[inline]
fn bound_marker_shape(shape: &crate::runtime::value::Shape) -> bool {
    let (mut target, mut this, mut args) = (false, false, false);
    for f in &shape.field_names {
        match f.as_str() {
            "«target»" => target = true,
            "«this»" => this = true,
            "«args»" => args = true,
            _ => {}
        }
        if target && this && args {
            return true;
        }
    }
    false
}

/// The compiler-private companion slots an env object carries next to a
/// binding. Both prefixes are 7 UTF-8 bytes (`«`/`»` are two-byte sequences).
const CONST_MARKER_PREFIX: &str = "«const»";
const FNRO_MARKER_PREFIX: &str = "«fnro»";

/// `JX_BIND_MARKER_LEGACY=1` restores the pre-2026-12-27 body of
/// [`Interpreter::set_binding_in_env`]'s two immutability probes — the
/// `format!("«const»{n}")` / `format!("«fnro»{n}")` allocations and the linear
/// `field_names` scan for the function-name marker. The A/B arm exists so ONE
/// artifact measures its own delta: both arms answer the same question from the
/// same immutable shape and differ only in how many bytes they touch, so the
/// difference is exactly the cost of the allocation plus the scan.
///
/// Read once into a relaxed atomic, like `field_hashes_on` — this predicate is
/// reached on every SetMutableBinding.
#[inline]
fn bind_marker_legacy() -> bool {
    // Sentinel for "not read from the environment yet": `1` = legacy arm on,
    // `0` = off.
    const UNSET: u8 = 2;
    static FLAG: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(UNSET);
    let v = FLAG.load(std::sync::atomic::Ordering::Relaxed);
    if v != UNSET {
        return v == 1;
    }
    let on = std::env::var_os("JX_BIND_MARKER_LEGACY").as_deref()
        == Some(std::ffi::OsStr::new("1"));
    FLAG.store(if on { 1 } else { 0 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// Own slot of the marker field `«prefix»<name>` in `shape`, assembled in place.
///
/// Exactly what `shape.field_names.iter().position(|f| f == &format!("{prefix}{name}"))`
/// answers — the prefix and the guest name are the only bytes `format!` would
/// have written — so the lookup costs one stack buffer and no allocation, and is
/// O(1) once the shape's own index exists ([`crate::runtime::value::Shape::field_slot`],
/// which is defined to return the FIRST occurrence, byte-exact, exactly like
/// `position()`).
///
/// Why `field_slot` and not the cached `cached_own_field_slot`: the two differ
/// only for a dense index shape (`index_shape_count` answers by canonical
/// index), and a `«`-prefixed key is never a canonical index, so for every key
/// this function builds they agree. `field_slot` skips the TLS probe on top.
///
/// FAIL-CLOSED: a name that does not fit the stack buffer takes the allocating
/// path, so the answer is always the `format!` one — a long name can never be
/// mistaken for "no marker".
#[inline]
fn shape_marker_field_slot(
    shape: &crate::runtime::value::Shape,
    prefix: &str,
    name: &str,
) -> Option<usize> {
    // Longest prefix plus the longest name the stack buffer holds.
    const CAP: usize = 7 + 40;
    let nb = name.as_bytes();
    let pb = prefix.as_bytes();
    if pb.len() + nb.len() > CAP {
        return shape.field_slot(&format!("{prefix}{name}"));
    }
    let mut buf = [0u8; CAP];
    buf[..pb.len()].copy_from_slice(pb);
    buf[pb.len()..pb.len() + nb.len()].copy_from_slice(nb);
    // SAFETY: a valid UTF-8 prefix concatenated with a `&str` is valid UTF-8.
    let key = unsafe { std::str::from_utf8_unchecked(&buf[..pb.len() + nb.len()]) };
    shape.field_slot(key)
}

/// Decoder specialized for the strictness bit. Identical metadata validation
/// to helpers::decode_fn_meta, but avoids allocating its unused display name
/// on every guest function invocation.
#[inline]
fn guest_fn_is_strict(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("«meta:") else { return false; };
    let Some((display_len, rest)) = rest.split_once(':') else { return false; };
    let Ok(display_len) = display_len.parse::<usize>() else { return false; };
    let Some(tail) = rest.get(display_len..).and_then(|r|r.strip_prefix(':')) else { return false; };
    let Some((nums, rest)) = tail.split_once(';') else { return false; };
    let (num, strict) = nums.split_once(':').unwrap_or((nums,"0"));
    rest.starts_with('»') && num.parse::<u32>().is_ok() && strict == "1"
}

/// Outcome of a dynamic env-chain lookup (`get_env` / `get_env_strict`).
pub enum EnvGet {
    /// The name resolved to this value.
    Value(Value),
    /// A getter/setter on a `with`-object was invoked: a callee frame was
    /// pushed and the op's `dst` is written when it returns (like `Call`).
    Pushed,
    /// No env in the chain and no builtin global carries the name.
    NotFound,
}

/// Non-observable examination of a single lexical environment for an
/// ordinary name read. Own data bindings can be returned immediately;
/// with-wrappers retain their exact HasProperty/@@unscopables path.
enum EnvChainProbe {
    With(Value),
    /// An own DATA slot on an eligible record: the value and the slot it was
    /// read from.
    Own(Value, usize),
    /// The object was positively identified as an eligible environment record
    /// and carries no own binding for the name. Every caller treats this
    /// exactly like `Other`; the distinction lets the environment-read memo
    /// prove that the record does not shadow an outer binding.
    AbsentRecord,
    Other,
}

// ---------------------------------------------------------------------------
// Environment-read memo
//
// A `GetEnv` walks the `«outer»` chain and, on every hop, resolves the
// record's shape, its compiler-private with marker and the requested own
// slot. In a loop that walk repeats identically on every iteration and it
// dominates outer/global binding reads. This memo caches the RESOLVED PATH —
// never a value:
//
//   (heap owner, start record handle, exact name) -> [record handles+shape ids], slot
//
// A hit is served only after re-validating the path:
//   * every handle is still in range and still carries the recorded shape id.
//     Shapes are interned and immutable, so an unchanged shape proves the
//     record's binding list (the absence of a `«with»` marker, the name ->
//     slot mapping, and the absence of a shadowing binding in an intermediate
//     record) is unchanged;
//   * every intermediate record still links to the next record on the path
//     through its own `«outer»` field;
//   * the final record still has the recorded slot in range.
// A miss, a stale entry or any failed check falls through to the canonical
// walk, so the memo can never answer a lookup the walk would not. Entries
// hold no guest Values and no raw pointers, so GC roots, moving compaction
// and object lifetimes are unchanged.
const ENV_MEMO_NAME_INLINE: usize = 23;
const ENV_MEMO_BUCKETS: usize = 256;
const ENV_MEMO_CHAIN: usize = 4;

#[derive(Clone, Copy)]
struct EnvReadEntry {
    heap_id: u64,
    /// `Heap::relocation_epoch` when the entry was built. A compaction
    /// renumbers every handle, so the entry is dropped rather than trusted.
    epoch: u64,
    /// Handle of the record the lookup started from (the frame env head, or
    /// the outer record a `with`-resume continued from).
    head: usize,
    name_len: u8,
    chain_len: u8,
    /// Slot of the resolved binding in the last record of the path.
    slot: usize,
    name: [u8; ENV_MEMO_NAME_INLINE],
    /// Record handles from the start record to the resolving record.
    objs: [usize; ENV_MEMO_CHAIN],
    /// Immutable shape id of each record on the path.
    shapes: [u32; ENV_MEMO_CHAIN],
}

thread_local! {
    static ENV_READS: [std::cell::Cell<Option<EnvReadEntry>>; ENV_MEMO_BUCKETS] =
        const { [const { std::cell::Cell::new(None) }; ENV_MEMO_BUCKETS] };
}

#[inline]
fn env_read_bucket(heap_id: u64, head: usize, n: &[u8]) -> usize {
    let first = n.first().copied().unwrap_or(0) as usize;
    let last = n.last().copied().unwrap_or(0) as usize;
    (head.wrapping_mul(0x9e37_79b1)
        ^ (heap_id as usize).wrapping_mul(0xd6e8_feb9)
        ^ first.wrapping_mul(0x85eb_ca6b)
        ^ last.wrapping_mul(0xc2b2_ae35)
        ^ n.len().wrapping_mul(0x27d4_eb2f))
        & (ENV_MEMO_BUCKETS - 1)
}

/// Kill switch for the shape-keyed environment-read memo.
///
/// Default ON. `JX_ENV_SHAPE_MEMO=0` restores the identity-keyed memo and the
/// canonical walk for every read, so ONE artifact A/Bs the memo against itself
/// on the same program: both arms answer every lookup identically, and the
/// measured delta is exactly the walk this memo removes.
#[inline]
fn env_shape_memo_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("JX_ENV_SHAPE_MEMO").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

// ---------------------------------------------------------------------------
// Shape-keyed single-hop environment-read memo
//
// The identity-keyed memo above answers a read that starts from the SAME
// record. A callee that is re-entered with a FRESH environment record on every
// call — a closure created and called inside a loop — has a different head
// handle every iteration, so that memo always misses and each read pays the
// whole canonical walk plus a memo store.
//
// The head's SHAPE does not change, and an interned shape fixes everything the
// first hop of the walk resolves: the field list (so the name -> slot mapping),
// the record kind (`«outer»`-first), and the absence of a `«with»` marker.
// This memo caches exactly that:
//
//   (heap owner, exact name) -> (head shape id, slot)
//
// A hit is served only after re-proving every guard the canonical first hop
// proves, against the LIVE object: the recorded shape id, no Proxy instance,
// the approved record shape (flags, name), `«outer»` first, no `«with»` marker,
// and the recorded slot still naming the requested name. Only then does the
// slot's value (which is read fresh, never cached) answer the lookup — so a
// hit can never disagree with the walk. Entries hold no guest Values and no
// raw pointers; a miss, a stale entry, a retired descriptor or any failed
// guard falls through to the unchanged walk.
const ENV_SHAPE_MEMO_BUCKETS: usize = 512;

#[derive(Clone, Copy)]
struct EnvShapeRead {
    heap_id: u64,
    /// `Heap::relocation_epoch` when the entry was built.
    epoch: u64,
    /// Immutable shape id of the record the read started from.
    shape: u32,
    name_len: u8,
    /// Slot of the resolved binding in that shape.
    slot: u32,
    name: [u8; ENV_MEMO_NAME_INLINE],
}

thread_local! {
    static ENV_SHAPE_READS: [std::cell::Cell<Option<EnvShapeRead>>; ENV_SHAPE_MEMO_BUCKETS] =
        const { [const { std::cell::Cell::new(None) }; ENV_SHAPE_MEMO_BUCKETS] };
}

/// Bucket of the shape-keyed memo. Keyed on the heap and the exact name only:
/// the shape is VALIDATED on every hit, so a bucket shared by several shapes
/// can only cost a miss, never a wrong answer.
#[inline]
fn env_shape_bucket(heap_id: u64, n: &[u8]) -> usize {
    let first = n.first().copied().unwrap_or(0) as usize;
    let last = n.last().copied().unwrap_or(0) as usize;
    ((heap_id as usize).wrapping_mul(0xd6e8_feb9)
        ^ first.wrapping_mul(0x85eb_ca6b)
        ^ last.wrapping_mul(0xc2b2_ae35)
        ^ n.len().wrapping_mul(0x27d4_eb2f))
        & (ENV_SHAPE_MEMO_BUCKETS - 1)
}

/// Outcome of a dynamic env-chain write (`set_env`).
pub enum EnvSet {
    Done,
    /// A setter on a `with`-object was invoked: a callee frame was pushed
    /// (the op has no result register; the return path just advances).
    Pushed,
    /// An accessor that decides whether the `with`-object binds the name
    /// (its `@@unscopables` map, the per-name flag, or a Proxy `has` trap)
    /// is running: the write is parked and resumes through
    /// `resume_with_unscopables` when that accessor returns.
    PendingWith,
}

/// Outcome of consulting a `with`-object for a binding name (the `«with»`
/// wrapper's HasBinding: HasProperty, then `@@unscopables`).
pub(crate) enum WithBinding {
    /// The name is bound and this is its value.
    Bound(Value),
    /// The name is present and `@@unscopables` allows it, but its value was
    /// not read — the `«with-allows-binding»` builtin answers presence only
    /// (its caller reads the value itself with a plain `GetProp`).
    Allowed,
    /// The with-object lacks the name, or `@@unscopables` blocks it: the env
    /// walk continues outward.
    Blocked,
    /// An accessor was invoked to decide: a callee frame was pushed and the
    /// check resumes through `resume_with_unscopables` when it returns.
    Pushed,
}

/// Outcome of the raw HasProperty step of a with-environment's HasBinding.
/// A Proxy with-object answers through its `has` trap, which is a guest
/// call — so the answer can be deferred (`Pushed`).
enum HasStep {
    Yes,
    No,
    Pushed,
}

/// Which step of a `with`-environment's binding consultation is currently
/// running as a guest call. Every step can invoke guest code — a Proxy
/// trap, or an accessor — so the consultation parks and resumes at whichever
/// step produced the value being settled.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum WithStage {
    /// HasProperty on the with-object (a Proxy `has` trap).
    Has,
    /// Reading the with-object's `@@unscopables` map.
    Unscopables,
    /// Reading the per-name flag inside that map.
    Flag,
    /// Reading the binding's value (GetBindingValue step 4).
    Value,
    /// Storing the binding (SetMutableBinding step 4).
    Write,
    /// Deleting the binding (DeleteBinding step 3, `[[Delete]]` on the
    /// with-object).
    Delete,
}

/// Walk context of a pending `with` binding consultation. Carried on
/// `Interpreter::pending_with_unscopables` while a guest call that the
/// consultation needs runs, so the consultation can be completed when that
/// call returns.
#[derive(Clone)]
pub(crate) struct WithUnscopablesPending {
    /// The with-object being consulted.
    pub with_val: Value,
    /// The binding name being resolved.
    pub name: Value,
    /// The env object the walk continues from when the name is blocked.
    pub outer: Option<Value>,
    /// The step whose guest call is running.
    pub stage: WithStage,
}

/// What a settled step of a `with` consultation still has to do.
enum WithSettle {
    /// The parked site is complete. A read produced the value in `0`; a
    /// write, or a presence-only answer, produced none.
    Done(Option<Value>),
    /// The with-object does not bind the name: the env walk continues
    /// outward from the wrapper's `«outer»`.
    Blocked,
    /// Another guest call was pushed; the site stays parked.
    Pushed,
}

/// A property read that may need a guest call (a Proxy `get` trap, or an
/// accessor) before it has a value.
enum PropStep {
    Value(Value),
    Pushed,
}

/// A property store that may need a guest call (a Proxy `set` trap, or a
/// setter) before it is complete.
enum SetStep {
    Done,
    Pushed,
}

/// A `[[Delete]]` that may need a guest call (a Proxy `deleteProperty`
/// trap) before it has an answer. `Done` carries the trap's own result, which
/// IS the answer the parked `delete` site stores.
enum DelStep {
    Done(Value),
    Pushed,
}

/// Per-function call-path flags, cached on the interpreter.
///
/// `prepare_call_full` parses the strictness bit out of the function name's
/// `«meta:…;»` marker and `try_inline_numeric_leaf` / the generator check
/// scan the name for markers — on EVERY call. Both are pure functions of
/// the (module arena, function id) pair, so they are computed once.
#[derive(Clone, Copy)]
pub struct CallFlags {
    /// The callee is strict: a primitive `this` is not boxed.
    pub strict: bool,
    /// The callee is a generator: a plain call parks before any body code.
    pub is_gen: bool,
    /// The callee is async: never inlined as a numeric leaf.
    pub is_async: bool,
    /// The verified numeric-leaf shape of the body, when it has one. Pure
    /// function of the immutable bytecode, so a call that is NOT a leaf pays
    /// one cache read instead of re-matching the whole body.
    pub leaf: Option<NumericLeaf>,
}

/// A verified three-op numeric leaf — `Const(k)`, one numeric binop, `Ret` —
/// that the VM fuses into its `Call` instruction instead of pushing a frame.
#[derive(Clone, Copy, Debug)]
pub struct NumericLeaf {
    /// The numeric operator of the fused binop.
    pub op: crate::vm::helpers::NumOp,
    /// The constant operand, reconstructed exactly as `Constant::to_value`
    /// builds it: an in-range `Int` stays `Value::Int`, anything else widens
    /// to `Value::Float`.
    pub kint: i64,
    pub kfloat: f64,
    pub is_float: bool,
    /// True when the constant is the LEFT operand of the binop.
    pub const_left: bool,
}

/// The fused numeric-leaf shape of `f`, if its body is exactly
/// `Const(k); <numeric binop>; Ret` with one Alloc marker. This is every
/// body-shape guard `Interpreter::try_inline_numeric_leaf` applies; that
/// function keeps the dynamic preconditions (GC clear, depth, primitive
/// argument, no parked continuation) and re-checks nothing static.
fn numeric_leaf_of(
    f: &crate::vm::bytecode::BytecodeFunction,
    is_gen: bool,
    is_async: bool,
) -> Option<NumericLeaf> {
    if f.register_count > 8
        || f.param_count != 1
        || !f.handlers.is_empty()
        || !(1..=2).contains(&f.blocks.len())
        || is_gen
        || is_async
    {
        return None;
    }
    let [Instr::Const { dst: kdst, k }, instr, Instr::Ret { val }] = f.blocks[0].instrs.as_slice()
    else {
        return None;
    };
    if *kdst == 0 {
        return None;
    }
    if f.blocks.len() == 2
        && !matches!(
            f.blocks[1].instrs.as_slice(),
            [Instr::Undef { .. }, Instr::Ret { .. }]
        )
    {
        return None;
    }
    let (dst, a, b, op) = match instr {
        Instr::Add { dst, a, b } => (*dst, *a, *b, crate::vm::helpers::NumOp::Add),
        Instr::Sub { dst, a, b } => (*dst, *a, *b, crate::vm::helpers::NumOp::Sub),
        Instr::Mul { dst, a, b } => (*dst, *a, *b, crate::vm::helpers::NumOp::Mul),
        Instr::Div { dst, a, b } => (*dst, *a, *b, crate::vm::helpers::NumOp::Div),
        Instr::Mod { dst, a, b } => (*dst, *a, *b, crate::vm::helpers::NumOp::Mod),
        _ => return None,
    };
    if *val != dst || !((a == 0 && b == *kdst) || (a == *kdst && b == 0)) {
        return None;
    }
    if f.markers.len() != 1
        || !matches!(
            f.markers[0].kind,
            crate::vm::bytecode::MarkerKind::Alloc
        )
        || f.markers[0].pc != Pc::new(0, 1)
    {
        return None;
    }
    let (kint, kfloat, is_float) = match f.constants.get(*k as usize)? {
        crate::vm::bytecode::Constant::Int(i) => {
            if *i >= i32::MIN as i64 && *i <= i32::MAX as i64 {
                (*i, 0.0, false)
            } else {
                (0, *i as f64, true)
            }
        }
        crate::vm::bytecode::Constant::Float(x) => (0, *x, true),
        _ => return None,
    };
    Some(NumericLeaf {
        op,
        kint,
        kfloat,
        is_float,
        const_left: a == *kdst,
    })
}

/// The fused numeric-leaf binary operation, specialised to the operand set the
/// fused path admits: `Value::Int` / `Value::Float` / `Value::Number` on both
/// sides.
///
/// This is [`crate::vm::helpers::num_binop`] restricted to that set. Two
/// differences, both pure cost and neither semantic:
///
/// * the `Int`×`Int` arm is reproduced VERBATIM (same `i64` widening, same
///   `wrapping_*`, same `-0.0` rules for `*`, `/`, `%`, same narrowing), so
///   integer overflow still widens to `Float` exactly as before;
/// * the mixed arm skips `as_f64`'s wrapper/ToNumber ladder: for these three
///   variants `primitive_to_number` maps `Int(i) => i as f64` and
///   `Float(n) | Number(n) => n`, and no other rung of that ladder can apply.
///   `None` is returned for any other variant, so a caller that ever widened
///   its operand test falls back to the canonical `num_binop` instead of
///   guessing — the fused path can never run on an operand it has not proved
///   numeric.
///
/// `tests/leaf_inline.rs` pins every arm against `num_binop` (overflow
/// widening, `-0`, `NaN`, division and modulo by zero).
#[inline(always)]
pub(crate) fn leaf_binop(op: crate::vm::helpers::NumOp, a: &Value, b: &Value) -> Option<Value> {
    use crate::vm::helpers::NumOp;
    if let (Value::Int(x), Value::Int(y)) = (a, b) {
        let (x, y) = (*x as i64, *y as i64);
        return Some(match op {
            NumOp::Add => leaf_int_or_float(x.wrapping_add(y)),
            NumOp::Sub => leaf_int_or_float(x.wrapping_sub(y)),
            NumOp::Mul if (x == 0 && y < 0) || (y == 0 && x < 0) => Value::Float(-0.0),
            NumOp::Mul => leaf_int_or_float(x.wrapping_mul(y)),
            // JS `/` always produces a double (1/2 === 0.5, never 0).
            NumOp::Div if y == 0 => Value::Float(x as f64 / 0.0),
            NumOp::Div => Value::Float(x as f64 / y as f64),
            NumOp::Mod if y == 0 => Value::Float(f64::NAN),
            NumOp::Mod => {
                let rem = x.wrapping_rem(y);
                if rem == 0 && x < 0 {
                    Value::Float(-0.0)
                } else {
                    leaf_int_or_float(rem)
                }
            }
        });
    }
    let x = leaf_scalar_f64(a)?;
    let y = leaf_scalar_f64(b)?;
    Some(Value::Float(match op {
        NumOp::Add => x + y,
        NumOp::Sub => x - y,
        NumOp::Mul => x * y,
        NumOp::Div => x / y,
        NumOp::Mod => x % y,
    }))
}

/// `ToNumber` for the three numeric `Value` variants, exactly as
/// `runtime::coercion::primitive_to_number` defines them (`Int(i) => i as f64`,
/// `Float(n) | Number(n) => n`). `None` for everything else.
#[inline(always)]
fn leaf_scalar_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Int(i) => Some(*i as f64),
        Value::Float(n) | Value::Number(n) => Some(*n),
        _ => None,
    }
}

/// [`crate::vm::helpers::int_or_float`], inlined: an exact `i32` stays
/// `Value::Int`, anything outside the `i32` range widens to `Value::Float`.
/// A local copy so the fused leaf does not pay a cross-codegen-unit call per
/// arithmetic op; `tests/leaf_inline.rs` pins it against the canonical
/// function, so the two cannot drift unnoticed.
#[inline(always)]
fn leaf_int_or_float(i: i64) -> Value {
    if i >= i32::MIN as i64 && i <= i32::MAX as i64 {
        Value::Int(i as i32)
    } else {
        Value::Float(i as f64)
    }
}

/// [`crate::vm::ops_objects::clone_value`], but writing the clone DIRECTLY
/// into the caller-supplied destination slot instead of returning it by value.
///
/// `clone_value` returns a `Value` (32 bytes), so every use in a register-fill
/// loop materialised the clone in a stack temporary and then copied it into the
/// register slot — for the non-owning variants that is two stores to the
/// temporary followed by two loads and two stores to the frame, all of it pure
/// register-file bookkeeping. Writing through the destination pointer emits
/// two loads and two stores with no temporary at all.
///
/// The discrimination is exactly `clone_value`'s: only the variants that own a
/// heap allocation (`String`, `Utf16String`, `BuiltinMethod` — the latter owns
/// a boxed receiver and a `String` method name) are really cloned, so the
/// source register keeps its payload and each owner's refcount is still
/// incremented exactly once. Every other variant owns nothing, so a bitwise
/// copy IS the clone and the source is left completely untouched.
///
/// # Safety
/// `dst` must point at an owned, initialised-or-uninitialised `Value` slot the
/// caller is allowed to overwrite (in the register-fill loops it is spare
/// capacity that is published only after every slot is written, so the slot is
/// uninitialised and must not be dropped first). The caller must not drop
/// `src`'s payload while `dst` is live; the owners are refcounted, so this is
/// the ordinary `Clone` contract.
#[inline(always)]
unsafe fn write_clone_value(dst: *mut Value, src: &Value) {
    match src {
        Value::String(_) | Value::Utf16String(_) | Value::BuiltinMethod { .. } => {
            dst.write(src.clone());
        }
        other => std::ptr::copy_nonoverlapping(other as *const Value, dst, 1),
    }
}

/// Diagnostic kill switch for the specialised register-call lane
/// ([`Interpreter::prepare_register_call`]).
///
/// Default ON. `JX_CALLMACH2=0` routes the register lane through the generic
/// `prepare_guest_frame`, so ONE artifact A/Bs against itself: the two arms
/// differ only in that frame-push body, and the measured delta is exactly the
/// cost of the generic lane's extra parameters, dead `new`/`super` branches,
/// whole-`CallFlags` cache copy and outlined `Value::clone` of the sloppy
/// receiver. Resolved once, never per call.
#[inline]
fn callmach2_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("JX_CALLMACH2").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

/// Kill switch for the generic-lane argument MOVE (the
/// `sources == None` body of `prepare_guest_frame`).
///
/// Default ON. `JX_CALLMACH3=0` restores the clone loop, so ONE artifact A/Bs
/// against itself. A callee that cannot observe its argument list (no
/// `RestArgs`/`MakeArguments`, i.e. `keep == false`) never reads `frame.args`,
/// so the values the caller already owns move straight into the parameter
/// registers instead of being cloned a second time.
#[inline]
fn callmach3_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("JX_CALLMACH3").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

/// Kill switch for the argument-VECTOR call lane
/// ([`Interpreter::prepare_value_frame`]).
///
/// Default ON. Every plain call whose arguments arrive as an already-built
/// `Vec<Value>` — a spread call (`f(...a)`), `Function.prototype.call`/
/// `apply`, `Reflect.apply`, `%Array.prototype%.map` and friends — was pushed
/// through the generic `prepare_guest_frame`, whose signature carries the
/// `new`/`super()` plumbing (`ctor_this`, `ctor_class`, `is_super_ctor_call`,
/// `sources`) that a plain call can never use. `JX_CALLMACH4=0` routes those
/// calls back through the generic body, so ONE artifact A/Bs the two bodies
/// that must answer identically.
#[inline]
fn callmach4_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("JX_CALLMACH4").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

/// Kill switch for the single-layer bound-call assembly
/// ([`Interpreter::single_bound_layer`]).
///
/// Default ON. `JX_BOUND_FAST=0` routes a bound callee back through
/// `unwrap_bound` + the recursive `prepare_call_full`, so ONE artifact A/Bs
/// against itself: the two arms differ only in how the `«target»`/`«this»`/
/// `«args»` record and the argument vector are read, and the measured delta is
/// exactly the cost of the two extra allocations and four `Value` clones the
/// iterative unwrap performs per call. Resolved once, never per call.
#[inline]
fn bound_fast_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("JX_BOUND_FAST").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

/// Kill switch for the `arguments`-record construction arm and the
/// `@@symbol:<id>` key memo.
///
/// Default ON: the record's field vector is built at its exact capacity and
/// handed to `Heap::allocate_fields`, and the iterator key comes from a
/// process-wide memo. `JX_ARGSFAST=0` selects the former path instead — the
/// pooled `Heap::allocate` buffer filled in place, and the iterator key
/// re-derived with `format!` per record — so ONE artifact A/Bs the two
/// construction shapes of the SAME record.
#[inline]
fn argsfast_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("JX_ARGSFAST").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

/// Diagnostic kill switch for the global-environment own-data read fast path
/// ([`Interpreter::env_lookup_from`]).
///
/// Default ON. `JX_ENVFAST=0` routes every environment read through the
/// canonical walk, so ONE artifact A/Bs against itself: the two arms differ
/// only in that one short-circuit, and the measured delta is exactly its cost.
/// Resolved once, never per read.
#[inline]
fn envfast_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("JX_ENVFAST").as_deref() != Some(std::ffi::OsStr::new("0")))
}

/// Diagnostic kill switch for the single-resolution plain-record env read
/// ([`Interpreter::tier1_plain_env_read`]).
///
/// Default ON. `JX_ENVREAD_HOIST=0` restores the pre-2026-12-25 body, which
/// re-derived the record's heap object, its shape and its record-ness — and
/// re-ran the two environment sidecar probes — that the same function's own
/// guards had already resolved one screen above. The two arms differ only in
/// that duplicated proof, so ONE artifact A/Bs against itself and the measured
/// delta is exactly its cost. Resolved once, never per read.
#[inline]
fn envread_hoist_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("JX_ENVREAD_HOIST").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

/// The small-shape half of the env-record probe: `(with slot, own slot)` for
/// `name` in ONE exact, non-allocating scan of a `<= 8` field shape, or `None`
/// when the shape is too large to scan and the callers must use the slot cache
/// instead.
///
/// First duplicate wins, exactly as `Shape::field_slot` and
/// `field_names.iter().position()` do, so a scan answer and a
/// `cached_own_field_slot` answer are interchangeable.
#[inline(always)]
fn env_shape_scan(
    shape: &crate::runtime::value::Shape,
    name: &Value,
) -> Option<(Option<usize>, Option<usize>)> {
    if shape.field_names.len() > 8 {
        return None;
    }
    let requested = match name {
        Value::String(s) => Some(s.as_str()),
        _ => None,
    };
    let mut with_slot = None;
    let mut own_slot = None;
    for (slot, field) in shape.field_names.iter().enumerate() {
        // Match the existing position() helper: first duplicate wins.
        if with_slot.is_none() && field == "«with»" {
            with_slot = Some(slot);
        }
        if own_slot.is_none()
            && requested.is_some_and(|n| crate::vm::ops_objects::inline_str_eq(field, n))
        {
            own_slot = Some(slot);
        }
        if with_slot.is_some() && (requested.is_none() || own_slot.is_some()) {
            break;
        }
    }
    Some((with_slot, own_slot))
}

/// One environment record shape's with-marker and own-binding answer, resolved
/// ONCE per chain hop and handed to every consumer of that hop.
///
/// Both env probes need the same two slots — the compiler-private `«with»`
/// marker (which has priority over any binding) and the requested own binding —
/// and the probe used to re-resolve them after its caller already had. The
/// split between the two representations keeps the large-shape case lazy: the
/// own slot is never asked of the slot cache once a with marker exists.
#[derive(Clone, Copy)]
struct EnvShapeSlots {
    /// Slot of the `«with»` marker, when the shape carries one.
    with_slot: Option<usize>,
    /// Slot of the requested name, when the shape owns it. Authoritative only
    /// when `scanned` is set.
    own_slot: Option<usize>,
    /// The shape was small enough for [`env_shape_scan`], so `own_slot` is the
    /// answer and the slot cache must not be asked.
    scanned: bool,
}

/// Resolve [`EnvShapeSlots`] for `(shape, name)` — one exact scan for a small
/// shape, the slot cache for a large one (with-marker first, own binding on
/// demand).
#[inline(always)]
fn env_shape_slots(
    heap: &crate::reference::interpreter::Heap,
    shape: &crate::runtime::value::Shape,
    name: &Value,
) -> EnvShapeSlots {
    match env_shape_scan(shape, name) {
        Some((with_slot, own_slot)) => EnvShapeSlots { with_slot, own_slot, scanned: true },
        None => EnvShapeSlots {
            with_slot: crate::vm::ops_objects::cached_own_field_slot(heap, shape, "«with»"),
            own_slot: None,
            scanned: false,
        },
    }
}

/// How many frame pushes took the specialised register lane. Test builds only:
/// it exists so a unit test can prove the lane is REACHABLE (a lane that never
/// fires would make the A/B a silent no-op), and costs nothing in a release
/// build.
#[cfg(test)]
pub(crate) static REGISTER_LANE_HITS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// How many frame pushes took the specialised argument-vector lane. Test
/// builds only, for the same reason as [`REGISTER_LANE_HITS`].
#[cfg(test)]
pub(crate) static VALUE_LANE_HITS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

impl Interpreter {
    /// The cached numeric-leaf shape of `fid` — the fused call path's ONLY
    /// read of the call-flag cache. Inlined so the caller's use of just this
    /// field lets the rest of `CallFlags` die in registers instead of being
    /// copied out of the cache on every call.
    #[inline]
    pub(crate) fn leaf_of(&mut self, fid: usize) -> Option<NumericLeaf> {
        self.call_flags_for(fid).leaf
    }

    /// Cached call flags for `fid`, computed on first use.
    #[inline]
    pub(crate) fn call_flags_for(&mut self, fid: usize) -> CallFlags {
        let mod_id = self
            .module
            .as_ref()
            .map(|m| std::rc::Rc::as_ptr(m) as usize)
            .unwrap_or(0);
        if self.call_flags_mod != mod_id {
            self.call_flags.clear();
            self.call_flags_mod = mod_id;
        }
        if self.call_flags.len() <= fid {
            self.call_flags.resize(fid + 1, None);
        }
        if let Some(f) = self.call_flags[fid] {
            return f;
        }
        let name = self
            .module
            .as_ref()
            .and_then(|m| m.functions.get(fid))
            .map(|f| f.name.as_str())
            .unwrap_or("");
        let (is_gen, is_async) = (
            crate::vm::ops_async::is_generator_name(name),
            crate::vm::ops_async::is_async_name(name),
        );
        let leaf = match self.module.as_ref().and_then(|m| m.functions.get(fid)) {
            Some(func) => numeric_leaf_of(func, is_gen, is_async),
            None => None,
        };
        let flags = CallFlags {
            strict: guest_fn_is_strict(name),
            is_gen,
            is_async,
            leaf,
        };
        self.call_flags[fid] = Some(flags);
        flags
    }
}

/// Per-function closure construction data, cached on the interpreter.
///
/// Every field is a pure function of the bytecode function's name marker
/// (`«meta:…;»`), which is immutable for a given (module arena, function
/// id) pair. Caching it removes, from every closure creation, the repeated
/// name-marker parsing, the display-name `String` clone and the realm
/// scan. Object references are never cached (compaction may move them).
#[derive(Clone)]
pub struct ClosureMeta {
    /// `name` property value (`""` for an anonymous function expression).
    ///
    /// Held as the shared string the `name` property itself carries, so the
    /// per-creation `Value::String(...)` is one refcount bump instead of a
    /// fresh heap `String` copy plus a fresh `SharedString` box. A JS string is
    /// an immutable value: sharing the buffer is not observable.
    pub disp: crate::runtime::shared_string::SharedString,
    /// `length` property value.
    pub len: i32,
    /// Strict functions install `caller`/`callee` poison accessors.
    pub strict: bool,
    /// The `«noproto»` marker: no `prototype` property (arrows, methods).
    pub no_proto_marker: bool,
    /// Generator marker.
    pub is_gen: bool,
    /// Async marker.
    pub is_async: bool,
    /// Shape of a closure object carrying `fid`, `env`, `name`, `length`.
    /// Learned on the first creation; `None` until then.
    pub shape4: Option<u32>,
    /// Shapes of the `prototype` half of function creation (the finished
    /// function object and the fresh prototype object). Learned on the second
    /// creation; `None` until then.
    pub proto_fast: Option<ProtoFast>,
}

/// The two shapes the `prototype` half of `FunctionInitialize` needs, learned
/// once per bytecode function.
///
/// `vm_closure_env` used to build this half through two generic
/// `set_prop_object` calls, each of which allocates the key `String`, runs the
/// full OrdinaryDefineOwnProperty admission and drives a shape transition.
/// Measured on a 100 k-iteration closure loop (`--tier=vm-only`), the half
/// costs 2.5 us of the 4.9 us each creation spends: the function object is
/// allocated, the prototype object is allocated, and both fields are defined
/// generically. A shape is immutable and interned by its field-name list, so
/// the fully-shaped object can be allocated directly and the two fields
/// written in place; the descriptors that
/// `OrdinaryDefineOwnProperty` would have recorded are the `property_attrs`
/// entries this function already inserts by hand for the other four fields.
///
/// Both shapes are learned from an object the generic path just built, so the
/// fast path can only ever reproduce what that path produced. Object
/// references are never cached (compaction may move them).
#[derive(Clone, Copy)]
pub struct ProtoFast {
    /// Shape of the finished function object: `fid`, `env`, `name`, `length`
    /// (plus `arguments`/`caller` for a sloppy ordinary function) and
    /// `prototype`.
    pub fn_shape: u32,
    /// Field count of `fn_shape` (`fields.len()` must match it).
    pub fn_fields: usize,
    /// Slot of `prototype` in `fn_shape`.
    pub fn_proto_slot: usize,
    /// Shape of the fresh `prototype` object: one `«m»constructor` field.
    pub proto_shape: u32,
    /// Field count of `proto_shape`.
    pub proto_fields: usize,
    /// Slot of `«m»constructor` in `proto_shape`.
    pub ctor_slot: usize,
}

/// Kill switch for the learned `prototype`-half fast path.
///
/// Default ON. `JX_CLOSURE_FAST=0` builds every function object's `prototype`
/// half through the generic `set_prop_object` calls, so ONE artifact can be
/// A/B-ed against itself: both arms produce the same shape (interned by field
/// list) and the same descriptors, and the measured delta is exactly the cost
/// of the two generic definitions the fast path removes.
#[inline]
fn closure_fast_enabled() -> bool {
    static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FAST.get_or_init(|| {
        std::env::var_os("JX_CLOSURE_FAST").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

/// Kill switch for the single-borrow fast path in [`Interpreter::vm_closure_env`]
/// (`JX_CLOSURE_1BORROW=0`).
///
/// Default ON. The sequenced body touches the heap five times per creation
/// (fill fields, link `[[Prototype]]`, write the `constructor` slot, write the
/// `prototype` slot) because each write is expressed as its own
/// `heap_get_mut`. Resolving every `[[Prototype]]` for the pair up front lets
/// the same state be produced with one mutable access per object. Both arms
/// publish byte-identical shapes, fields, links and descriptor rows, so the
/// measured delta is exactly the redundant heap accesses.
#[inline]
fn closure_oneborrow_enabled() -> bool {
    static ONE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONE.get_or_init(|| {
        std::env::var_os("JX_CLOSURE_1BORROW").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

impl Interpreter {
    /// Cached closure metadata for `fid`, computed on first use.
    pub(crate) fn closure_meta_for(&mut self, fid: u32) -> ClosureMeta {
        // The arena identity guards the cache: `run`/`run_next_verified`
        // may install a different module, and function ids are only
        // meaningful within the arena they were lowered for.
        let mod_id = self
            .module
            .as_ref()
            .map(|m| std::rc::Rc::as_ptr(m) as usize)
            .unwrap_or(0);
        if self.closure_meta_mod != mod_id {
            self.closure_meta.clear();
            self.closure_meta_mod = mod_id;
        }
        let idx = fid as usize;
        if self.closure_meta.len() <= idx {
            self.closure_meta.resize(idx + 1, None);
        }
        if let Some(m) = &self.closure_meta[idx] {
            return m.clone();
        }
        let fname = self
            .module
            .as_ref()
            .and_then(|m| m.functions.get(idx))
            .map(|f| f.name.clone())
            .unwrap_or_default();
        let (disp, len, strict) = match self.module.as_ref().and_then(|m| m.functions.get(idx)) {
            Some(f) => match crate::vm::helpers::decode_fn_meta(&f.name) {
                Some((d, l, s, _)) => (d, l, s),
                None => (
                    crate::vm::helpers::display_fn_name(&f.name).to_string(),
                    f.param_count,
                    false,
                ),
            },
            None => (String::new(), 0, false),
        };
        let meta = ClosureMeta {
            disp: disp.into(),
            len: len as i32,
            strict,
            no_proto_marker: crate::vm::helpers::has_no_proto_marker(&fname),
            is_gen: crate::vm::helpers::has_gen_marker(&fname),
            is_async: crate::vm::helpers::has_async_marker(&fname),
            shape4: None,
            proto_fast: None,
        };
        self.closure_meta[idx] = Some(meta.clone());
        meta
}
}

/// The `arguments` iterator-symbol property key: `@@symbol:<id>`.
///
/// A pure function of the interpreter's own [`crate::vm::ops_iter::SYMBOL_ITERATOR`]
/// constant, so it names the same field — and the same shape — on every
/// `arguments` object the engine ever builds.
fn arguments_iter_key() -> String {
    if argsfast_enabled() {
        static KEY: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        return KEY
            .get_or_init(|| format!("@@symbol:{}", crate::vm::ops_iter::SYMBOL_ITERATOR))
            .clone();
    }
    format!("@@symbol:{}", crate::vm::ops_iter::SYMBOL_ITERATOR)
}

/// Cached `Arguments` construction plan for one (heap, arity, mapped) triple.
///
/// The shape is a pure function of the field-name list
/// `["0", …, "<argc-1>", "length", {"callee" | "«get»callee", "«set»callee"},
/// "@@symbol:<id>"]` (plus `dynamic_field_type` for every slot), and
/// [`crate::runtime::value::Heap::create_shape`] *interns* on exactly that
/// content — it returns the id of an existing descriptor whenever name, field
/// names, field types, flags and element kind are all equal. So asking for the
/// same shape again can only return the id this entry already holds: caching
/// it skips rebuilding the name list (an `argc+3`-long `Vec<String>` plus one
/// heap `String` per key, per call) without changing which shape is used.
///
/// Two more members are likewise identical for every record of that shape —
/// its `[[Prototype]]` and its `length` value — so they are resolved with the
/// shape instead of once per call. The record itself, its argument values, its
/// `callee` slot and its descriptor rows are still rebuilt on every call.
///
/// An entry is used only when it names the SAME heap instance
/// ([`crate::runtime::value::Heap::owner_id`] — a process-unique counter, and
/// compaction *moves* the immutable shape table while preserving those ids)
/// **and** the id still resolves to a live shape in that heap. Either check
/// failing is a plain miss: the canonical construction below runs unchanged.
#[derive(Clone)]
struct ArgsShapeEntry {
    owner: u64,
    argc: u32,
    mapped: bool,
    shape: u32,
    parent: ObjectRef,
    length: Value,
}

/// Direct-mapped `Arguments`-plan cache. Bounded and tiny: a program has a
/// handful of distinct arities, and an entry is only ever a repeat of work the
/// canonical path would redo identically.
const ARGS_SHAPE_SLOTS: usize = 16;
thread_local! {
    static ARGS_SHAPES: std::cell::RefCell<Vec<ArgsShapeEntry>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

impl Interpreter {
    /// The cached plan for `(argc, mapped)` on the current heap, or `None`
    /// when this heap/arity/mapping pair has not been built yet.
    fn arguments_plan_cached(&self, argc: usize, mapped: bool) -> Option<ArgsShapeEntry> {
        let owner = self.heap.owner_id();
        let hit = ARGS_SHAPES.with(|c| {
            c.borrow()
                .iter()
                .find(|e| e.owner == owner && e.argc == argc as u32 && e.mapped == mapped)
                .map(|e| ArgsShapeEntry {
                    owner: e.owner,
                    argc: e.argc,
                    mapped: e.mapped,
                    shape: e.shape,
                    parent: e.parent,
                    length: e.length.clone(),
                })
        })?;
        // Prove the id is a live shape of THIS heap before trusting it; a
        // retired/absent descriptor is a miss, never a guess.
        self.heap.get_shape(hit.shape).is_some().then_some(hit)
    }

    /// Record the plan the canonical construction just built.
    fn arguments_plan_store(&self, plan: ArgsShapeEntry) {
        let owner = plan.owner;
        ARGS_SHAPES.with(|c| {
            let mut v = c.borrow_mut();
            // Another interpreter's heap can be the previous owner on this
            // thread: its ids mean nothing here, so they are dropped.
            v.retain(|e| e.owner == owner);
            if v.len() < ARGS_SHAPE_SLOTS {
                v.push(plan);
            }
        });
    }

    /// Create the canonical Arguments exotic, with an optional parameter map.
    ///
    /// Allocations per call are the point of this function's shape: an
    /// `arguments` object costs one heap object plus its property-attribute
    /// rows, and everything else it needs — the `Vec<String>` field-name list,
    /// one heap `String` per key, the field-type vector, the shape-intern
    /// search, the `[[Prototype]]` and the `length` value — is a pure function
    /// of `(argc, mapped)` and is therefore built once per (heap, arity,
    /// mapping) instead of once per call ([`ArgsShapeEntry`]). The object
    /// itself, its field values, its `callee` slot and its attribute rows are
    /// rebuilt on every call exactly as before, so two `arguments` objects
    /// from two calls are as distinct, and as identically shaped, as they ever
    /// were.
    pub(crate) fn vm_make_arguments(&mut self, params: Option<&[String]>) -> Result<Value, String> {
        let f = self.frames.last().ok_or("missing arguments frame")?;
        let argc = f.args.len();
        let map = if let Some(params) = params {
            let Some(Value::Object(env)) = f.env.as_ref() else { return Err("TypeError: internal mapped-arguments state is incomplete".into()); };
            let env = *env;
            let names = crate::runtime::object::mapped_argument_names(params.iter().map(String::as_str).enumerate(), argc);
            for name in names.values() {
                // Borrowed key: the former `Value::String(name.clone().into())`
                // built a heap `String` AND a `SharedString` box per mapped
                // parameter merely to ask a yes/no question.
                if !self.env_owns_slot_str(env, name.as_str()) { return Err("TypeError: internal mapped-arguments binding is missing".into()); }
            }
            Some(crate::runtime::value::MappedArguments { env, names })
        } else { None };
        let mapped = map.is_some();
        // Exact field count in shape order: the supplied argument values, then
        // `length`, then one `callee` slot (mapped) or the get/set poison pair
        // (unmapped), then the iterator-symbol slot.
        let nfields = argc + if mapped { 3 } else { 4 };
        let plan = match self.arguments_plan_cached(argc, mapped) {
            Some(plan) => plan,
            None => {
                let mut keys: Vec<String> = (0..argc).map(|i| i.to_string()).collect();
                keys.push("length".into());
                if mapped {
                    keys.push("callee".into());
                } else {
                    keys.push("«get»callee".into());
                    keys.push("«set»callee".into());
                }
                keys.push(arguments_iter_key());
                let shape = self.heap.create_shape(
                    "Arguments".into(),
                    keys,
                    vec![crate::vm::helpers::dynamic_field_type(); nfields],
                    0,
                    crate::vm::helpers::object_elem_kind(),
                );
                let plan = ArgsShapeEntry {
                    owner: self.heap.owner_id(),
                    argc: argc as u32,
                    mapped,
                    shape,
                    parent: self.object_prototype(),
                    length: crate::vm::helpers::int_or_float(argc as i64),
                };
                self.arguments_plan_store(plan.clone());
                plan
            }
        };
        let thrower = if mapped { None } else { Some(self.throw_type_error_fn()) };
        // `@@symbol:<id>` holds `%ArrayProto.values%`. It is the only field
        // whose value owns heap cells (a boxed receiver and its method name),
        // so it is built once per call and moved into the record: a clone of a
        // cached copy allocates exactly the same two cells.
        let iterator = Value::BuiltinMethod {
            receiver: Box::new(Value::Null),
            method: "ArrayProto.values".into(),
        };
        // `JX_ARGSFAST=0` restores the pooled in-place body below. The two arms
        // build the SAME record — same shape, same fields in the same order,
        // same values — so ONE artifact A/Bs the allocation shape of the object
        // and nothing else.
        //
        // MEASURED (2027-01-02, 3e5 calls of `f(1,2,3)`, artifact 2413225d):
        // the exact-capacity vector this arm builds is ~4 % faster than the
        // pooled `Heap::allocate` body, because the recycle pool hands out
        // buffers PARKED FOR A DIFFERENT ARITY (`capacity >= nfields`), so every
        // record of a small-arity shape pins a wider buffer than it can use and
        // the sweep has more bytes to walk. The field count is exact here, so
        // the vector never grows and never over-reserves.
        let o = if argsfast_enabled() {
            let mut fields: Vec<Value> = Vec::with_capacity(nfields);
            {
                let f = self.frames.last().ok_or("missing arguments frame")?;
                fields.extend_from_slice(&f.args);
            }
            fields.push(plan.length.clone());
            match thrower {
                // The poison pair is two fields over ONE cached value, so the
                // second copy MOVES into the record. Cloning it a second time
                // bought nothing: it allocated another `Box<Value>` plus its
                // method `String` per call, and both were dropped again at the
                // next collection.
                Some(thrower) => {
                    fields.push(thrower.clone());
                    fields.push(thrower);
                }
                None => {
                    let f = self.frames.last().ok_or("missing arguments frame")?;
                    // Only a mapped `arguments` owns the real self-closure (a
                    // cheap handle copy); the unmapped arm installs the poison
                    // thrower instead, so no self-closure is cloned on that path.
                    fields.push(f.self_closure.clone().unwrap_or(Value::Undefined));
                }
            }
            fields.push(iterator);
            // Fail closed rather than hand the allocator a record whose field
            // count disagrees with the shape: exactly `nfields`, in shape order.
            if fields.len() != nfields { return Err("TypeError: internal arguments record field count mismatch".into()); }
            self.heap.allocate_fields(plan.shape, fields)
        } else {
            let o = self.heap.allocate(plan.shape, nfields);
            let f = self.frames.last().ok_or("missing arguments frame")?;
            let h = heap_get_mut(&mut self.heap, o)?;
            // Fail closed rather than index past the buffer the allocator just
            // handed us: exactly `nfields` slots, in shape order.
            if h.fields.len() != nfields { return Err("TypeError: internal arguments record field count mismatch".into()); }
            for (slot, value) in h.fields.iter_mut().take(argc).zip(f.args.iter()) {
                *slot = value.clone();
            }
            h.fields[argc] = plan.length.clone();
            match thrower {
                Some(thrower) => {
                    h.fields[argc + 1] = thrower.clone();
                    h.fields[argc + 2] = thrower;
                }
                None => {
                    h.fields[argc + 1] = f.self_closure.clone().unwrap_or(Value::Undefined);
                }
            }
            h.fields[nfields - 1] = iterator;
            o
        };
        crate::vm::helpers::set_proto_link(heap_get_mut(&mut self.heap, o)?, Some(plan.parent));
        for k in ["length".to_string(), arguments_iter_key()] { self.property_attrs.insert((o.0, k), (true, false, true)); }
        self.property_attrs.insert((o.0, "callee".into()), if mapped {(true,false,true)} else {(false,false,false)});
        if let Some(map) = map { self.heap.set_arguments_map(o, map); }
        Ok(Value::Object(o))
    }

    /// The shared closure-object shape (fields ["fid", "env"]).
    pub fn closure_shape(&mut self) -> u32 {
        if let Some(id) = self.closure_shape_id {
            return id;
        }
        let id = self.heap.create_shape(
            "Closure".into(),
            vec!["fid".into(), "env".into()],
            vec![crate::vm::helpers::dynamic_field_type(); 2],
            FLAG_CLOSURE,
            crate::vm::helpers::object_elem_kind(),
        );
        self.closure_shape_id = Some(id);
        id
    }

    /// The %ThrowTypeError% function object: the intrinsic poison pill the
    /// restricted function properties (`caller`/`callee` of a strict
    /// function, and of a strict function's unmapped `arguments`) install
    /// as both getter and setter. Calling it — or merely reading the
    /// property — is a TypeError (ES RestrictedFunctionProperties).
    pub fn throw_type_error_fn(&mut self) -> Value {
        if let Some(v) = self.throw_type_error.clone() {
            return v;
        }
        let v = Value::BuiltinMethod {
            receiver: Box::new(Value::Null),
            method: "ThrowTypeError".into(),
        };
        self.throw_type_error = Some(v.clone());
        v
    }

    /// Does the %ThrowTypeError% poison pill apply to `recv`?
    ///
    /// ES RestrictedFunctionProperties installs the pill as the get/set of
    /// `caller`/`callee` on strict function objects, on a strict function's
    /// unmapped `arguments`, and on %Function.prototype% itself. It also
    /// applies to every non-ordinary function (arrow, method/accessor,
    /// generator, async) and to %ThrowTypeError%/bound/class functions, which
    /// all inherit the poison accessors from %Function.prototype%. A sloppy
    /// ordinary function never reaches the inherited poison for these names:
    /// it owns Annex B `arguments`/`caller` data properties (value null,
    /// installed by `vm_closure_env`), so only that one shape answers false.
    pub fn restricted_property_applies(&self, recv: &Value) -> bool {
        let Value::Object(o) = recv else { return true };
        // Borrowed name: the predicate only ever compares it, so the former
        // `shape_name_of` built and dropped one heap `String` per probe on the
        // `caller`/`callee` path.
        if matches!(crate::vm::helpers::shape_name_ref(&self.heap, *o),
            Some("FunctionPrototype") | Some("Arguments")) {
            return true;
        }
        // A closure carries its function id in the own `fid` field. The
        // object HEADER's flags are not maintained across shape
        // transitions, so read the brand off the shape (`obj_flags`).
        let is_closure = crate::vm::helpers::obj_flags(&self.heap, *o)
            .map(|f| f & crate::vm::helpers::FLAG_CLOSURE != 0)
            .unwrap_or(false);
        if !is_closure {
            return true;
        }
        let Ok(h) = crate::vm::helpers::heap_get(&self.heap, *o) else { return true };
        let fid = match h.fields.first() {
            Some(Value::Int(i)) => *i as u32,
            Some(Value::Float(f)) => *f as u32,
            _ => return true,
        };
        let Some(fname) = self
            .module
            .as_ref()
            .and_then(|m| m.functions.get(fid as usize))
            .map(|f| f.name.as_str())
        else {
            return true;
        };
        let strict = crate::vm::helpers::decode_fn_meta(fname)
            .map(|(_, _, strict, _)| strict)
            .unwrap_or(true);
        strict
            || crate::vm::helpers::has_no_proto_marker(fname)
            || crate::vm::helpers::has_gen_marker(fname)
            || crate::vm::helpers::has_async_marker(fname)
    }

    /// Spec IsConstructor for a VM function, including bound functions and
    /// Proxy wrappers. A generator owns an observable `.prototype` property
    /// but is NOT constructible; the old shape-only probe incorrectly
    /// treated its field as a [[Construct]] internal method.
    ///
    /// This is only called on `new`/Reflect.construct, not on calls or hot
    /// property access. It reads immutable bytecode function kind metadata
    /// without invoking getters, callbacks, or the AST interpreter.
    pub(crate) fn vm_is_constructor_exact(&self, value:&Value)->bool {
        use crate::vm::helpers::{has_bound_function_fields,heap_get,is_closure};
        let mut current=value.clone();
        for _ in 0..64 {
            if let Value::Object(o)=&current {
                // Proxy [[Construct]] is fixed by the target's constructor
                // capability; consulting the target directly does not call
                // guest traps. A revoked proxy rejects construction.
                if self.vm_is_proxy(&current) {
                    let Ok(h)=heap_get(&self.heap,*o) else{return false};
                    if !self.reflect_object(h.fields.get(1).unwrap_or(&Value::Null)){
                        return false;
                    }
                    current=h.fields.first().cloned().unwrap_or(Value::Null);
                    continue;
                }
                if has_bound_function_fields(&self.heap,*o) {
                    let Ok(h)=heap_get(&self.heap,*o) else{return false};
                    current=h.fields.first().cloned().unwrap_or(Value::Null);
                    continue;
                }
                if is_closure(&self.heap,*o) {
                    if !crate::vm::ops_classes::is_constructible_value(&self.heap,&current){
                        return false;
                    }
                    let Ok(h)=heap_get(&self.heap,*o) else{return false};
                    let fid=match h.fields.first(){
                        Some(Value::Int(i)) if *i>=0=>*i as usize,
                        Some(Value::Float(f)) if f.is_finite()&&*f>=0.0&&f.fract()==0.0=>*f as usize,
                        _=>return false,
                    };
                    return self.module.as_ref().and_then(|m|m.functions.get(fid))
                        .is_some_and(|f|!crate::vm::ops_async::is_generator_name(&f.name)
                            && !crate::vm::ops_async::is_async_name(&f.name));
                }
            }
            if let Value::Closure{func,..}=&current {
                return self.module.as_ref().and_then(|m|m.functions.get(*func))
                    .is_some_and(|f|!crate::vm::ops_async::is_generator_name(&f.name)
                        && !crate::vm::ops_async::is_async_name(&f.name));
            }
            return crate::vm::ops_classes::is_constructible_value(&self.heap,&current);
        }
        false
    }

    /// ES 27.3.4.3: the own `constructor` property of
    /// %GeneratorFunction.prototype.prototype% (our
    /// `builtin_proto_for("Generator")`) is %GeneratorFunction.prototype%
    /// itself — an OBJECT, not the %GeneratorFunction% constructor function.
    /// Keep that invariant true for the shared intrinsic once, before any guest
    /// can observe it: a later guest redefinition must never be clobbered by
    /// another generator-function closure.
    fn patch_generator_proto_ctor(&mut self, parent: ObjectRef) -> Result<(), String> {
        let gen = self.builtin_proto_for("Generator");
        let marker = "«fnlen:genproto-ctor-patched»".to_string();
        if self.property_attrs.get(&(gen.0, marker.clone())).is_none() {
            let slot = heap_get(&self.heap, gen).ok().and_then(|h| {
                let sid = h.shape_id;
                self.heap
                    .get_shape(sid)
                    .and_then(|sh| sh.field_names.iter().position(|f| f == "constructor"))
            });
            if let Some(idx) = slot {
                let current = heap_get(&self.heap, gen)
                    .ok()
                    .and_then(|h| h.fields.get(idx).cloned());
                if matches!(&current, Some(Value::BuiltinMethod{method,..}) if method=="GeneratorFunction") {
                    heap_get_mut(&mut self.heap, gen)?.fields[idx] = Value::Object(parent);
                }
                self.property_attrs.insert((gen.0, marker), (false,false,false));
            }
        }
        Ok(())
    }

    /// Single-borrow `vm_closure_env` fast path for a bytecode function whose
    /// finished object pair is already known ([`ProtoFast`]).
    ///
    /// Both objects are allocated first, then each is written by exactly ONE
    /// mutable heap access: the function object's `fid`/`env`/`name`/`length`
    /// (plus `arguments`/`caller` for a sloppy ordinary function) fields, its
    /// `[[Prototype]]` and its `prototype` slot in one borrow; the prototype
    /// object's `constructor` slot and its own `[[Prototype]]` in another.
    ///
    /// Every `[[Prototype]]` is resolved before a borrow is taken, in the same
    /// order the sequenced body resolves it (the `%Function.prototype%` link is
    /// computed first and then overridden for async/generator functions), so
    /// the two routes end on the same parent and cannot diverge. Shapes, field
    /// counts, descriptor rows and the realm side effects are the sequenced
    /// body's, unchanged.
    fn vm_closure_env_shaped(
        &mut self,
        fid: u32,
        env: Value,
        meta: &ClosureMeta,
        pf: ProtoFast,
        sloppy_ordinary: bool,
    ) -> Result<Value, String> {
        let is_gen = meta.is_gen;
        let is_async = meta.is_async;
        let function_home = self.vm_function_home_realm(fid);
        let fn_parent = if function_home == 0 {
            self.builtin_proto_for("Function")
        } else {
            self.vm_realm_prototype(function_home, "Function")?
        };
        let obj_parent = if !is_gen {
            if is_async {
                self.builtin_proto_for("AsyncFunction")
            } else {
                fn_parent
            }
        } else if is_async {
            self.builtin_proto_for("AsyncGeneratorFunction")
        } else {
            let parent = self.builtin_proto_for("GeneratorFunction");
            self.patch_generator_proto_ctor(parent)?;
            parent
        };
        let no_proto = (meta.no_proto_marker && !is_gen) || (is_async && !is_gen);
        let proto_parent = if no_proto {
            None
        } else if is_gen && is_async {
            Some(self.builtin_proto_for("AsyncGenerator"))
        } else if is_gen {
            Some(self.builtin_proto_for("Generator"))
        } else if function_home != 0 {
            Some(self.vm_realm_prototype(function_home, "Object")?)
        } else {
            None
        };
        let obj = self.heap.allocate(pf.fn_shape, pf.fn_fields);
        let proto_obj = if no_proto {
            None
        } else {
            Some(self.heap.allocate(pf.proto_shape, pf.proto_fields))
        };
        {
            let h = heap_get_mut(&mut self.heap, obj)?;
            h.fields[0] = if fid <= i32::MAX as u32 {
                Value::Int(fid as i32)
            } else {
                Value::Float(fid as f64)
            };
            h.fields[1] = env;
            h.fields[2] = Value::String(meta.disp.clone());
            h.fields[3] = Value::Int(meta.len);
            if sloppy_ordinary {
                h.fields[4] = Value::Null;
                h.fields[5] = Value::Null;
            }
            crate::vm::helpers::set_proto_link(h, Some(obj_parent));
            if let Some(p) = proto_obj {
                h.fields[pf.fn_proto_slot] = Value::Object(p);
            }
        }
        if let Some(p) = proto_obj {
            let h = heap_get_mut(&mut self.heap, p)?;
            if !is_gen {
                h.fields[pf.ctor_slot] = Value::Object(obj);
            }
            if let Some(parent) = proto_parent {
                crate::vm::helpers::set_proto_link(h, Some(parent));
            }
        }
        self.property_attrs
            .insert((obj.0, "name".to_string()), (false, false, true));
        self.property_attrs
            .insert((obj.0, "length".to_string()), (false, false, true));
        if sloppy_ordinary {
            self.property_attrs
                .insert((obj.0, "arguments".to_string()), (false, false, false));
            self.property_attrs
                .insert((obj.0, "caller".to_string()), (false, false, false));
        }
        if let Some(p) = proto_obj {
            if !is_gen {
                self.property_attrs
                    .insert((p.0, "constructor".into()), (true, false, true));
            }
            self.property_attrs
                .insert((obj.0, "prototype".into()), (true, false, false));
        }
        Ok(Value::Object(obj))
    }

    /// (must be an object). Alloc: yes.
    /// `closure_env rd, fid, renv`: build a closure object capturing `env`
    /// (must be an object). Alloc: yes.
    pub fn vm_closure_env(&mut self, fid: u32, env: Value) -> Result<Value, String> {
        if !matches!(env, Value::Object(_)) {
            return Err(format!(
                "TypeError: internal closure environment is not an object (got {})",
                crate::vm::helpers::render(&env)
            ));
        }
        let meta = self.closure_meta_for(fid);
        let is_gen = meta.is_gen;
        let is_async = meta.is_async;
        // Annex B B.3.2: only a NON-STRICT ORDINARY function object gets own
        // `arguments`/`caller` data properties (both null, non-writable,
        // non-enumerable, non-configurable). Strict functions, arrows,
        // methods/accessors, classes, generators, async functions and bound
        // functions do not; they inherit %Function.prototype%'s poison
        // accessors instead. `no_proto_marker` identifies arrows and method
        // definitions here (generators keep their prototype, so they are
        // excluded explicitly above).
        let sloppy_ordinary =
            !meta.strict && !meta.no_proto_marker && !is_gen && !is_async;
        // Fast path: once the fully-shaped object is known, allocate it
        // directly and fill every field, skipping the shape transitions and
        // generic property writes `name`/`length` (and, for sloppy ordinary
        // functions, `arguments`/`caller`) would otherwise cost on EVERY
        // closure creation.
        let shape4 = meta.shape4;
        let pfast = if closure_fast_enabled() { meta.proto_fast } else { None };
        if let (true, Some(pf)) = (closure_oneborrow_enabled(), pfast) {
            return self.vm_closure_env_shaped(fid, env, &meta, pf, sloppy_ordinary);
        }
        let obj = match pfast {
            Some(pf) => self.heap.allocate(pf.fn_shape, pf.fn_fields),
            None => match shape4 {
                Some(s) => {
                    let nfields = self
                        .heap
                        .get_shape(s)
                        .map(|sh| sh.field_names.len())
                        .unwrap_or(if sloppy_ordinary { 6 } else { 4 });
                    self.heap.allocate(s, nfields)
                }
                None => {
                    let s = self.closure_shape();
                    self.heap.allocate(s, 2)
                }
            },
        };
        {
            let h = heap_get_mut(&mut self.heap, obj)?;
            h.fields[0] = if fid <= i32::MAX as u32 {
                Value::Int(fid as i32)
            } else {
                Value::Float(fid as f64)
            };
            h.fields[1] = env;
            if shape4.is_some() || pfast.is_some() {
                // The shared `name` string: one refcount bump, no heap
                // `String` copy and no second `SharedString` box per creation.
                h.fields[2] = Value::String(meta.disp.clone());
                h.fields[3] = Value::Int(meta.len);
                if sloppy_ordinary {
                    h.fields[4] = Value::Null;
                    h.fields[5] = Value::Null;
                }
            }
        }
        // [[Realm]] is determined at bytecode function creation, not call site.
        let function_home=self.vm_function_home_realm(fid);
        let proto=if function_home==0 {self.builtin_proto_for("Function")}
            else {self.vm_realm_prototype(function_home,"Function")?};
        crate::vm::helpers::set_proto_link(crate::vm::helpers::heap_get_mut(&mut self.heap, obj)?, Some(proto));
        // ECMAScript: an ordinary function gets a `prototype` property at
        // creation — a fresh object whose `constructor` points back — so
        // `F.prototype.x = …` and `new F()` (instance proto = F.prototype)
        // work. Arrow functions and method definitions (name marker
        // «noproto») do not get one.
        // ES FunctionInitialize / MakeConstructor: an ASYNC function is not
        // constructible and gets NO `prototype` property at all, while a
        // generator (and an async generator) does get one — but its
        // `prototype` object carries no own `constructor` (the generator
        // prototype is created by OrdinaryObjectCreate(%Generator%),
        // %AsyncGenerator%), so `Object.getOwnPropertyNames(g.prototype)`
        // is empty (node).
        let no_proto = (meta.no_proto_marker && !is_gen) || (is_async && !is_gen);
        if is_async && !is_gen {
            // ES AsyncFunctionStart: every async function has
            // [[Prototype]] = %AsyncFunction.prototype%, not the ordinary
            // Function prototype. This is observable through nested proxies
            // and inherited Symbol.toStringTag/constructor properties.
            let parent=self.builtin_proto_for("AsyncFunction");
            crate::vm::helpers::set_proto_link(heap_get_mut(&mut self.heap,obj)?,Some(parent));
        }
        if is_gen {
            if is_async {
                let parent=self.builtin_proto_for("AsyncGeneratorFunction");
                crate::vm::helpers::set_proto_link(heap_get_mut(&mut self.heap,obj)?,Some(parent));
            } else {
                // ES 25.2.1.1: a generator function object's [[Prototype]] is
                // %GeneratorFunction.prototype%, so
                // `Object.getPrototypeOf(function*(){}).constructor` is the
                // GeneratorFunction constructor (node), not Function.
                let parent=self.builtin_proto_for("GeneratorFunction");
                crate::vm::helpers::set_proto_link(heap_get_mut(&mut self.heap,obj)?,Some(parent));
                // ES 27.3.4.3: the own `constructor` property of
                // %GeneratorFunction.prototype.prototype% (our
                // `builtin_proto_for("Generator")`) is
                // %GeneratorFunction.prototype% itself — an OBJECT, not the
                // %GeneratorFunction% constructor function. Keep that
                // invariant true for the shared intrinsic here, once, before
                // any guest can observe it: a later guest redefinition must
                // never be clobbered by another generator-function closure.
                self.patch_generator_proto_ctor(parent)?;
            }
        }
        // Function `name` / `length` properties (ECMAScript
        // FunctionInitialize): the lowerer encodes them in the function
        // name's «meta:…;» marker; fall back to the stripped name and the
        // raw parameter count when no marker is present.
        // An anonymous function expression has NO name of its own, and
        // NamedEvaluation only applies to an identifier target (`var f = …`,
        // `f = …`) — never to a member target (`o.fn = function(){}`), whose
        // `name` is the empty string (node). The lowerer's `«anon»`
        // placeholder must never reach the property.
        if shape4.is_none() {
            // The lowerer's `«anon»` placeholder never reaches the property.
            // Computing this inside the miss branch keeps the hot path
            // (shape already known) to the single refcount bump above.
            let disp: crate::runtime::shared_string::SharedString =
                if meta.disp.as_str() == "«anon»" {
                    crate::runtime::shared_string::SharedString::from("")
                } else {
                    meta.disp.clone()
                };
            let name_v = Value::String(disp);
            self.set_prop_object(obj, &PropKey::Name("name".to_string()), name_v)?;
            let len_v = Value::Int(meta.len);
            self.set_prop_object(obj, &PropKey::Name("length".to_string()), len_v)?;
            if sloppy_ordinary {
                // Annex B B.3.2.2/B.3.2.3 own data properties. They are
                // created before `prototype`, matching node's own-key order
                // `length,name,arguments,caller,prototype`.
                self.set_prop_object(
                    obj,
                    &PropKey::Name("arguments".to_string()),
                    Value::Null,
                )?;
                self.set_prop_object(
                    obj,
                    &PropKey::Name("caller".to_string()),
                    Value::Null,
                )?;
            }
            // Learn the fully-shaped object for every later creation of
            // this same function.
            let learned = heap_get(&self.heap, obj)?.shape_id;
            if let Some(slot) = self.closure_meta.get_mut(fid as usize).and_then(|e| e.as_mut()) {
                slot.shape4 = Some(learned);
            }
        }
        // FunctionInitialize: `name`/`length` are non-writable,
        // non-enumerable, configurable (verifyProperty checks all three).
        self.property_attrs.insert((obj.0, "name".to_string()), (false, false, true));
        self.property_attrs
            .insert((obj.0, "length".to_string()), (false, false, true));
        if sloppy_ordinary {
            // Annex B: null data properties, non-writable, non-enumerable,
            // non-configurable (node 22 exact descriptor).
            self.property_attrs
                .insert((obj.0, "arguments".to_string()), (false, false, false));
            self.property_attrs
                .insert((obj.0, "caller".to_string()), (false, false, false));
        }
        // Strict and non-ordinary function objects inherit restricted
        // caller/arguments accessors from %Function.prototype%. Never
        // install own poison properties on function instances.
        let mut learned_proto: Option<ObjectRef> = None;
        if !no_proto {
            let proto = match pfast {
                // Directly shaped: one allocation and one field write instead
                // of an object plus a generic property definition.
                Some(pf) => {
                    let p = self.heap.allocate(pf.proto_shape, pf.proto_fields);
                    if !is_gen {
                        if let Ok(h) = heap_get_mut(&mut self.heap, p) {
                            h.fields[pf.ctor_slot] = Value::Object(obj);
                        }
                        self.property_attrs
                            .insert((p.0, "constructor".into()), (true, false, true));
                    }
                    Value::Object(p)
                }
                None => self.vm_new_object()?,
            };
            if let Value::Object(p) = proto {
                if function_home!=0 {
                    let parent=self.vm_realm_prototype(function_home,"Object")?;
                    crate::vm::helpers::set_proto_link(heap_get_mut(&mut self.heap,p)?,Some(parent));
                }
                // `prototype.constructor` is non-enumerable (ES
                // FunctionInitialize → DefinePropertyOrThrow with
                // {writable: true, enumerable: false, configurable: true}),
                // so it carries the `«m»` marker. A generator's prototype
                // object has NO own `constructor` (MakeConstructor is not
                // applied to generators).
                if is_gen && is_async {
                    let parent=self.builtin_proto_for("AsyncGenerator");
                    crate::vm::helpers::set_proto_link(heap_get_mut(&mut self.heap,p)?,Some(parent));
                }
                if is_gen && !is_async {
                    // ES 25.2.3.1: a generator function's `prototype` object
                    // inherits from %Generator.prototype%.
                    let parent=self.builtin_proto_for("Generator");
                    crate::vm::helpers::set_proto_link(heap_get_mut(&mut self.heap,p)?,Some(parent));
                }
                if !is_gen && pfast.is_none() {
                    self.set_prop_object(
                        p,
                        &PropKey::Name("«m»constructor".to_string()),
                        Value::Object(obj),
                    )?;
                    self.property_attrs.insert((p.0,"constructor".into()),(true,false,true));
                }
                if pfast.is_none() {
                    learned_proto = Some(p);
                }
            }
            match pfast {
                Some(pf) => {
                    if let Ok(h) = heap_get_mut(&mut self.heap, obj) {
                        h.fields[pf.fn_proto_slot] = proto;
                    }
                }
                None => {
                    self.set_prop_object(
                        obj,
                        &PropKey::Name("prototype".to_string()),
                        proto,
                    )?;
                }
            }
            // MakeConstructor / GeneratorFunctionCreate install a real,
            // writable, non-enumerable, non-configurable prototype.
            self.property_attrs.insert((obj.0, "prototype".into()), (true,false,false));
            // Learn the two shapes from the object pair the generic path just
            // built, so a later creation reproduces them exactly.
            if pfast.is_none() {
                if let Some(p) = learned_proto {
                    let fn_shape = heap_get(&self.heap, obj).ok().map(|h| h.shape_id);
                    let proto_shape = heap_get(&self.heap, p).ok().map(|h| h.shape_id);
                    let fn_names = match fn_shape {
                        Some(id) => self.heap.get_shape(id).map(|sh| sh.field_names.clone()),
                        None => None,
                    };
                    let proto_names = match proto_shape {
                        Some(id) => self.heap.get_shape(id).map(|sh| sh.field_names.clone()),
                        None => None,
                    };
                    if let (Some(fn_shape), Some(proto_shape), Some(fn_names), Some(proto_names)) =
                        (fn_shape, proto_shape, fn_names, proto_names)
                    {
                        let fn_proto_slot =
                            fn_names.iter().position(|f| f == "prototype");
                        // set_prop_object strips the non-enumerable marker
                        // from the stored field name, so the slot is found
                        // under the bare name.
                        let ctor_slot = proto_names
                            .iter()
                            .position(|f| f == "constructor" || f == "«m»constructor");
                        if let (Some(fn_proto_slot), Some(ctor_slot)) =
                            (fn_proto_slot, ctor_slot)
                        {
                            if let Some(slot) = self
                                .closure_meta
                                .get_mut(fid as usize)
                                .and_then(|e| e.as_mut())
                            {
                                slot.proto_fast = Some(ProtoFast {
                                    fn_shape,
                                    fn_fields: fn_names.len(),
                                    fn_proto_slot,
                                    proto_shape,
                                    proto_fields: proto_names.len(),
                                    ctor_slot,
                                });
                            }
                        }
                    }
                }
            }
        }
        Ok(Value::Object(obj))
    }

    /// `get_this rd`: the current frame's `this` binding. In the bottom
    /// (`<main>`) frame, `this` is the global environment object (globalThis).
    ///
    /// ES 8.1.1.3.4 `GetThisBinding`: a DERIVED constructor's `this` binding is
    /// uninitialised until `super()` completes, and reading it before then is a
    /// ReferenceError. A base constructor's binding is created at entry
    /// (`OrdinaryCreateFromConstructor`), so it is always readable. The frame
    /// records the derived-ness in `ctor_class` (the class object's `«super»`
    /// slot is `undefined` exactly when there is no heritage clause) and the
    /// initialisation state in `super_initialized`, so both halves of the rule
    /// are already available here without a new frame field.
    ///
    /// Two reads of the receiver are part of the VM's own prologue rather than
    /// a guest `GetThisBinding`, and must keep working: the lexical-receiver
    /// seeding read that copies `this` into the function environment's `«this»`
    /// slot (which a nested arrow later reads through the environment chain).
    /// It is recognised from the bytecode shape (see
    /// `this_read_seeds_lexical_slot`). The seeding read hands out the TDZ
    /// sentinel instead of the receiver, so an arrow that runs before
    /// `super()` raises the same ReferenceError through the ordinary
    /// lexical-TDZ path, and an arrow that runs after it reads the bound
    /// receiver (`mark_super_initialized` / `pop_return` overwrite the same
    /// slot).
    ///
    /// Instance field initialisers need NO exemption: the lowerer emits them at
    /// the `super()` call site (ES 2022 InitializeInstanceElements), so a
    /// derived constructor's `super_initialized` is already true when they
    /// read the receiver. EVERY read between function entry and `super()` is
    /// therefore a guest access and throws — the plain read `var t = this`,
    /// the dot write `this.x = 1`, the computed write `this[k()] = 1`, the
    /// compound forms `this.x += 1` / `this.x++` / `this.x ||= 1`, the private
    /// write `this.#p = 1`, a computed class key, a parameter default, a
    /// nested arrow's or direct eval's `this` alike.
    pub fn vm_get_this(&self) -> Result<Value, String> {
        let f = self.frames.last().ok_or("empty frame stack")?;
        if self.frames.len() == 1 && self.active_promise_job.is_none() && f.self_closure.is_none() {
            let module_body = self.module.as_ref().and_then(|m| m.functions.get(f.func as usize))
                .is_some_and(|bf| crate::vm::helpers::display_fn_name(&bf.name) == "«module-body»");
            if !module_body {
                if let Some(g) = self.vm_global_for_realm(self.vm_current_guest_realm()) { return Ok(g); }
            }
        }
        if self.derived_ctor_this_is_pending(f) {
            // The VM's own prologue performs exactly ONE receiver read before
            // `super()`: the lexical `«this»` seeding read at function entry
            // (see `this_read_seeds_lexical_slot`). It hands out the TDZ
            // sentinel, so an arrow reading the slot before `super()` throws,
            // and the same arrow reading it after `super()` sees the bound
            // receiver. Everything else is a guest `GetThisBinding` (ES
            // 8.1.1.3.4) and throws.
            if !self.this_read_seeds_lexical_slot(f) {
                return Err(THIS_TDZ_ERROR.to_string());
            }
            return Ok(Value::TdzSentinel);
        }
        Ok(f.this_val.clone())
    }

    /// Is `f` a derived constructor whose `super()` has not completed yet?
    /// Exactly the state in which `this` is uninitialised.
    fn derived_ctor_this_is_pending(&self, f: &Frame) -> bool {
        if f.super_initialized {
            return false;
        }
        // Only constructor frames carry a class link; every other frame
        // (plain function, method, arrow, eval body) owns no `this` TDZ.
        let Some(Value::Object(co)) = f.ctor_class.as_ref() else {
            return false;
        };
        // `vm_new_class` stores the superclass in the class object's `«super»`
        // slot; `undefined` means "no heritage clause" (a base constructor).
        // A heap miss is treated as base: refusing to read `this` on evidence
        // we cannot confirm would be a false throw.
        matches!(
            heap_get(&self.heap, *co).ok().and_then(|h| h.fields.get(2).cloned()),
            Some(sv) if !matches!(sv, Value::Undefined | Value::Null)
        )
    }

    /// Is the `GetThis` currently executing the constructor prologue's
    /// lexical-receiver seeding read?
    ///
    /// The VM's own prologue copies the frame receiver into the function
    /// environment's `«this»` slot once, at function entry: a nested arrow has
    /// no `this` binding of its own (ES 8.3.3/8.3.4), so it reads the lexical
    /// receiver through the environment chain (`GetEnv «this»`, the arrow's
    /// `super()` receiver, and direct eval inside an arrow all resolve that
    /// slot). The read is recognised exactly, from the instruction at the
    /// frame's PC:
    ///
    /// * a `GetThis`, immediately followed by
    /// * a `SetProp` that stores that read's destination
    /// * into the frame's CURRENT environment object (the `PushEnv` that
    ///   installed it is the instruction right in front of this pair)
    /// * under the key `«this»` — a name no guest source can write, so a body
    ///   statement can never pose as the read.
    ///
    /// Everything else a derived constructor executes between entry and
    /// `super()` is a guest receiver access and throws (see `vm_get_this`).
    /// Notably NO store-through scan is involved: an instance field
    /// initialiser's receiver read also lowers to `GetThis` followed by a
    /// `SetProp` through that same register, byte-for-byte the shape of a body
    /// `this.x += 1` / `this.x++` / `this.x ||= 1` / `this.#p = 1` — which is
    /// why a store-through test could never tell them apart. It does not need
    /// to: the lowerer emits initialisers at the `super()` call site, so a
    /// field-initialiser read never runs while `super_initialized` is false.
    fn this_read_seeds_lexical_slot(&self, f: &Frame) -> bool {
        let Some(module) = self.module.as_ref() else {
            return false;
        };
        let Some(bf) = module.functions.get(f.func as usize) else {
            return false;
        };
        let Some(instrs) = bf.blocks.get(f.pc.block as usize).map(|b| &b.instrs) else {
            return false;
        };
        let Some(Instr::GetThis { dst }) = instrs.get(f.pc.offset as usize) else {
            return false;
        };
        // The prologue emits the seeding `SetProp` directly behind its
        // `GetThis`, in the same (entry) block.
        let Some(Instr::SetProp { obj, key, val, .. }) =
            instrs.get(f.pc.offset as usize + 1)
        else {
            return false;
        };
        val == dst
            && matches!(f.regs.get(*key as usize), Some(Value::String(s)) if s == "«this»")
            // The store lands on the function environment the prologue just
            // installed, never on an ordinary guest object: a computed-key
            // write into an object that merely holds the string key is not
            // the seeding read.
            && matches!(
                (f.env.as_ref(), f.regs.get(*obj as usize)),
                (Some(Value::Object(env)), Some(Value::Object(reg))) if *reg == *env
            )
    }

    /// `get_self_closure rd`: the closure value the current frame was called
    /// through (for named function self-reference), or undefined in `<main>`.
    pub fn vm_get_self_closure(&self) -> Result<Value, String> {
        let f = self.frames.last().ok_or("empty frame stack")?;
        Ok(f.self_closure.clone().unwrap_or(Value::Undefined))
    }
    /// If `o` is a `with`-environment wrapper (created by `push_with_env`),
    /// return the with-object stored in its `«with»` slot.
    fn with_slot(&self, o: ObjectRef) -> Result<Option<Value>, String> {
        let h = heap_get(&self.heap, o)?;
        let shape = self.heap.get_shape(h.shape_id);
        if let Some(s) = shape {
            // Most lexical environments do not have a with slot. The
            // existing heap/shape/key-guarded cache remembers that *own*
            // absence without skipping any outer-env or Proxy semantics.
            // Lowerer-created with wrappers always place this marker at
            // index zero. Avoid a TLS cache probe on that overwhelmingly
            // common valid wrapper shape. Retain the guarded general search
            // for unusual layouts and internally added markers.
            let idx = if s.field_names.first().is_some_and(|f| f == "«with»") {
                Some(0)
            } else {
                crate::vm::ops_objects::cached_own_field_slot(&self.heap, s, "«with»")
            };
            if let Some(idx) = idx {
                return Ok(h.fields.get(idx).cloned());
            }
        }
        Ok(None)
    }

    /// The `«outer»` link of an env object (None when absent/not an object).
    fn outer_of(&self, o: ObjectRef) -> Result<Option<Value>, String> {
        // The shape and the field belong to the same immutable heap snapshot.
        // Reuse the validated object instead of resolving its handle a second
        // time on every lexical-environment chain hop.
        let h = heap_get(&self.heap, o)?;
        let outer = self
            .heap
            .get_shape(h.shape_id)
            .and_then(|s| {
                // Ordinary lexical records store their immutable parent at
                // field zero. Still support with/global and unusual shapes
                // through the same full-key guarded fallback.
                if s.field_names.first().is_some_and(|f| f == "«outer»") {
                    Some(0)
                } else {
                    crate::vm::ops_objects::cached_own_field_slot(&self.heap, s, "«outer»")
                }
            })
            .and_then(|idx| h.fields.get(idx))
            .map(crate::vm::ops_objects::clone_value);
        Ok(match outer {
            Some(Value::Object(_)) => outer,
            _ => None,
        })
    }

    /// HasProperty semantics for a `with`-object, which may be a primitive
    /// (string wrapper: "length" and indices; other primitives: nothing).
    /// WITHOUT the `@@unscopables` consultation — the raw ES HasProperty
    /// step of a with-environment's HasBinding.
    fn with_has_own_prop(&mut self, with_val: &Value, name: &Value) -> Result<bool, String> {
        match with_val {
            Value::Object(_) => self.vm_has_prop(with_val.clone(), name.clone()),
            Value::String(s) => {
                let n = s.encode_utf16().count();
                Ok(match prop_key(name)? {
                    PropKey::Name(k) if k == "length" => true,
                    PropKey::Index(i) if i >= 0 && (i as usize) < n => true,
                    _ => false,
                })
            }
            _ => Ok(false),
        }
    }

    /// HasProperty + `@@unscopables` for a `with`-object. Used by the
    /// non-resumable callers (`vm_set_env`, `vm_dyn_delete`, and the
    /// module-less `GetEnv` walk): an accessor for `@@unscopables` is a
    /// clean refusal there, never an unsound guess.
    fn with_has_prop(&mut self, with_val: &Value, name: &Value) -> Result<bool, String> {
        match with_val {
            Value::Object(_) => {
                if !self.with_has_own_prop(with_val, name)? {
                    return Ok(false);
                }
                self.with_allows_binding(with_val, name)
            }
            other => self.with_has_own_prop(other, name),
        }
    }

    /// Read `key` off a `with`-object in a RESUMABLE context. A Proxy
    /// answers through its `get` trap, which is a guest call; an accessor on
    /// an ordinary object is dispatched the same way. Everything else is
    /// answered synchronously.
    fn with_get_step(
        &mut self,
        module: &BytecodeModule,
        obj: &Value,
        key: Value,
    ) -> Result<PropStep, String> {
        if self.vm_is_proxy(obj) {
            let strict = self.cur_strict();
            return match self.vm_proxy_opcode(
                module,
                "Reflect.get",
                vec![obj.clone(), key, obj.clone()],
                strict,
            )? {
                crate::vm::ops_async::BuiltinOutcome::Direct(v) => Ok(PropStep::Value(v)),
                crate::vm::ops_async::BuiltinOutcome::Pushed => Ok(PropStep::Pushed),
                crate::vm::ops_async::BuiltinOutcome::Raise(v) => {
                    // The trap threw: `unwind` transfers control to a handler
                    // (or propagates the error), so no value is produced.
                    self.unwind(module, v)?;
                    Ok(PropStep::Value(Value::Undefined))
                }
            };
        }
        match self.vm_get_prop_or_accessor(obj.clone(), key)? {
            crate::vm::ops_classes::PropOutcome::Value(v) => Ok(PropStep::Value(v)),
            crate::vm::ops_classes::PropOutcome::Getter(f, recv) => {
                self.prepare_call(module, f, recv, None, Vec::new())?;
                Ok(PropStep::Pushed)
            }
        }
    }

    /// Store `val` on a `with`-object in a RESUMABLE context (SetMutableBinding
    /// step 4). A Proxy answers through its `set` trap; a setter on an
    /// ordinary object is dispatched the same way.
    fn with_set_step(
        &mut self,
        module: &BytecodeModule,
        obj: &Value,
        key: Value,
        val: Value,
    ) -> Result<SetStep, String> {
        if self.vm_is_proxy(obj) {
            let strict = self.cur_strict();
            return match self.vm_proxy_opcode(
                module,
                "Reflect.set",
                vec![obj.clone(), key, val, obj.clone()],
                strict,
            )? {
                crate::vm::ops_async::BuiltinOutcome::Direct(_) => Ok(SetStep::Done),
                crate::vm::ops_async::BuiltinOutcome::Pushed => Ok(SetStep::Pushed),
                crate::vm::ops_async::BuiltinOutcome::Raise(v) => {
                    self.unwind(module, v)?;
                    Ok(SetStep::Done)
                }
            };
        }
        match self.vm_set_prop_or_accessor(obj.clone(), key, val)? {
            crate::vm::ops_classes::SetOutcome::Done(_) => Ok(SetStep::Done),
            crate::vm::ops_classes::SetOutcome::Setter(f, recv, v) => {
                self.prepare_call(module, f, recv, None, vec![v])?;
                Ok(SetStep::Pushed)
            }
        }
    }

    /// Park a `with` consultation at `stage` and answer `Pushed`. The caller
    /// has already pushed the guest frame the consultation waits for, so the
    /// entry's depth is that frame's caller.
    fn with_park(
        &mut self,
        with_val: Value,
        name: Value,
        outer: Option<Value>,
        stage: WithStage,
    ) -> WithBinding {
        let depth = self.frames.len().saturating_sub(1);
        self.pending_with_unscopables.push((
            depth,
            WithUnscopablesPending {
                with_val,
                name,
                outer,
                stage,
            },
        ));
        WithBinding::Pushed
    }

    /// The raw HasProperty step of a with-environment's HasBinding, in a
    /// RESUMABLE context. Everything but a Proxy is answered synchronously
    /// (`with_has_own_prop`); a Proxy's `has` trap is a guest call, so it is
    /// dispatched through `vm_proxy_opcode` and the caller parks until it
    /// returns (`HasStep::Pushed`).
    fn with_has_prop_step(
        &mut self,
        module: &BytecodeModule,
        with_val: &Value,
        name: &Value,
    ) -> Result<HasStep, String> {
        if self.vm_is_proxy(with_val) {
            let strict = self.cur_strict();
            return match self.vm_proxy_opcode(
                module,
                "Reflect.has",
                vec![with_val.clone(), name.clone()],
                strict,
            )? {
                crate::vm::ops_async::BuiltinOutcome::Direct(v) => {
                    Ok(if crate::vm::helpers::to_boolean_heap(&self.heap, &v) {
                        HasStep::Yes
                    } else {
                        HasStep::No
                    })
                }
                crate::vm::ops_async::BuiltinOutcome::Pushed => Ok(HasStep::Pushed),
                crate::vm::ops_async::BuiltinOutcome::Raise(v) => {
                    // The trap threw: `unwind` transfers control to a handler
                    // (or propagates the error), so no answer is produced.
                    self.unwind(module, v)?;
                    Ok(HasStep::No)
                }
            };
        }
        Ok(if self.with_has_own_prop(with_val, name)? {
            HasStep::Yes
        } else {
            HasStep::No
        })
    }

    /// Consult a `with`-object for `name` in a RESUMABLE context (the
    /// `GetEnvStrict` walk, the `«with-allows-binding»` builtin and the
    /// `SetEnvStrict` write path, all of which park in a caller frame):
    /// HasProperty first, then `@@unscopables`. A guest call at either step
    /// is invoked as an ordinary call and the check resumes through
    /// `resume_with_unscopables` when it returns — the call's side effects (a
    /// getter that deletes the binding, as in test262
    /// `with/get-mutable-binding-binding-deleted-in-get-unscopables`) are
    /// therefore observed in the right order.
    ///
    /// `read_value` selects what an allowed binding yields: its value (the
    /// `GetEnvStrict` walk) or mere presence (the builtin, whose caller
    /// reads the value itself with a plain `GetProp`).
    fn with_binding_step(
        &mut self,
        module: &BytecodeModule,
        pending: WithUnscopablesPending,
        read_value: bool,
    ) -> Result<WithBinding, String> {
        // HasBinding step 3: HasProperty on the with-object. A Proxy's
        // `has` trap is a guest call, so it parks here and resumes through
        // `resume_with_unscopables` with `stage = Has`.
        match self.with_has_prop_step(module, &pending.with_val, &pending.name)? {
            HasStep::No => return Ok(WithBinding::Blocked),
            HasStep::Pushed => {
                return Ok(self.with_park(
                    pending.with_val,
                    pending.name,
                    pending.outer,
                    WithStage::Has,
                ))
            }
            HasStep::Yes => {}
        }
        self.with_unscopables_consult(module, pending, read_value)
    }

    /// HasBinding steps 4-7: read the with-object's `@@unscopables` map and,
    /// when it carries a truthy per-name flag, block the binding. Reached
    /// directly when HasProperty already answered synchronously, and on
    /// resume when a Proxy `has` trap returned.
    fn with_unscopables_consult(
        &mut self,
        module: &BytecodeModule,
        pending: WithUnscopablesPending,
        read_value: bool,
    ) -> Result<WithBinding, String> {
        let symbol = Value::Symbol(
            crate::runtime::symbol::well_known_symbol("unscopables")
                .ok_or("missing @@unscopables well-known symbol")?,
        );
        let with_val = pending.with_val.clone();
        match self.with_get_step(module, &with_val, symbol)? {
            PropStep::Value(map) => self.with_unscopables_flag(module, pending, map, read_value),
            PropStep::Pushed => Ok(self.with_park(
                pending.with_val,
                pending.name,
                pending.outer,
                WithStage::Unscopables,
            )),
        }
    }

    /// `unscopables` is the value the with-object's `@@unscopables` property
    /// produced: only an Object carries a per-name flag, and only a truthy
    /// flag blocks the binding (ES WithEnvironment HasBinding step 5).
    fn with_unscopables_flag(
        &mut self,
        module: &BytecodeModule,
        pending: WithUnscopablesPending,
        unscopables: Value,
        read_value: bool,
    ) -> Result<WithBinding, String> {
        if !matches!(
            unscopables,
            Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. }
        ) || crate::vm::helpers::bigint_digits(&self.heap, &unscopables).is_some()
        {
            // No map (or a primitive that cannot carry properties): bound.
            return self.with_binding_allowed(module, pending, read_value);
        }
        match self.with_get_step(module, &unscopables, pending.name.clone())? {
            PropStep::Value(flag) => {
                if crate::vm::helpers::to_boolean_heap(&self.heap, &flag) {
                    Ok(WithBinding::Blocked)
                } else {
                    self.with_binding_allowed(module, pending, read_value)
                }
            }
            PropStep::Pushed => Ok(self.with_park(
                pending.with_val,
                pending.name,
                pending.outer,
                WithStage::Flag,
            )),
        }
    }

    /// The `@@unscopables` check passed. With `read_value`, the binding's
    /// value is read (an accessor on the with-object, or a Proxy `get` trap,
    /// is dispatched as a guest call); without it, only presence is reported.
    fn with_binding_allowed(
        &mut self,
        module: &BytecodeModule,
        pending: WithUnscopablesPending,
        read_value: bool,
    ) -> Result<WithBinding, String> {
        if !read_value {
            return Ok(WithBinding::Allowed);
        }
        let with_val = pending.with_val.clone();
        match self.with_get_step(module, &with_val, pending.name.clone())? {
            PropStep::Value(v) => Ok(WithBinding::Bound(v)),
            PropStep::Pushed => Ok(self.with_park(
                pending.with_val,
                pending.name,
                pending.outer,
                WithStage::Value,
            )),
        }
    }

    /// The parked `delete <name>` site: its destination register receives the
    /// `[[Delete]]` result. `None` when the parked instruction is not a
    /// `DynDelete` — a read lookup, the lowerer's presence builtin, or the
    /// `SetEnvStrict` write, which the other two site helpers settle.
    fn with_pending_delete_site(&self, module: &BytecodeModule) -> Option<crate::vm::opcodes::Reg> {
        let f = self.frames.last()?;
        let func = module.functions.get(f.func as usize)?;
        match func.instr_at(f.pc) {
            Some(Instr::DynDelete { dst, .. }) => Some(*dst),
            _ => None,
        }
    }

    /// HasBinding steps 3-7 for a `delete` of a name that resolves through a
    /// Proxy with-object: `with_binding_step` without the value read
    /// (DeleteBinding consults the binding, it never reads its value), so an
    /// allowed binding settles at `WithStage::Delete` instead of `Value`.
    fn with_delete_binding_step(
        &mut self,
        module: &BytecodeModule,
        pending: WithUnscopablesPending,
    ) -> Result<WithBinding, String> {
        match self.with_has_prop_step(module, &pending.with_val, &pending.name)? {
            HasStep::No => Ok(WithBinding::Blocked),
            HasStep::Pushed => Ok(self.with_park(
                pending.with_val,
                pending.name,
                pending.outer,
                WithStage::Has,
            )),
            HasStep::Yes => self.with_unscopables_consult(module, pending, false),
        }
    }

    /// Resume a pending `with` binding consultation after the guest call it
    /// parked for returned `v`. Settles the lookup whose destination register
    /// the parked instruction carries: that register receives the lookup's
    /// RESULT (the binding's value, or a ReferenceError when the name turns
    /// out to be unbound), never the guest call's return value. Returns `true`
    /// when an entry was pending and has now been settled — or when settling
    /// it needed yet another guest call, which was pushed.
    pub(crate) fn resume_with_unscopables(
        &mut self,
        module: &BytecodeModule,
        v: Value,
        ret_pc: Option<Pc>,
    ) -> Result<bool, String> {
        // Entries whose caller frame unwound (the guest call threw and a
        // handler caught it) can never be resumed — drop them first.
        while self
            .pending_with_unscopables
            .last()
            .map_or(false, |e| e.0 != self.frames.len())
        {
            self.pending_with_unscopables.pop();
        }
        let Some((_, pending)) = self.pending_with_unscopables.pop() else {
            return Ok(false);
        };
        // A parked WRITE (`SetEnvStrict` inside a `with` body) has no result
        // register: the parked instruction's `src` register carries the value
        // to store, and the walk continues outward from the wrapper's
        // `«outer»` when the with-object turns out not to bind the name.
        let write_val = self.with_pending_write_site(module)?;
        // A parked `delete <name>` (`DynDelete` inside a `with` body) has a
        // result register but neither a value to store nor a value to read:
        // the site's answer is the `[[Delete]]` result, a Bool.
        let delete_dst = self.with_pending_delete_site(module);
        let (dst, read_value) = if write_val.is_some() {
            (0, false)
        } else if let Some(dst) = delete_dst {
            (dst, false)
        } else {
            self.with_pending_site(module)?
        };
        let delete = delete_dst.is_some();
        let name = pending.name.clone();
        let outer = pending.outer.clone();
        match self.with_settle(module, pending, v, write_val.clone(), read_value, delete)? {
            WithSettle::Done(found) => {
                if let Some(val) = found {
                    self.set_reg(dst, val)?;
                } else if write_val.is_none() && !read_value && !delete {
                    // Presence-only site: the builtin answers `true`.
                    self.set_reg(dst, Value::Bool(true))?;
                }
                if let Some(pc) = ret_pc {
                    self.step(pc);
                }
                Ok(true)
            }
            WithSettle::Blocked => {
                if delete {
                    // The with-object does not bind the name (or blocked it
                    // with `@@unscopables`): continue the delete walk outward
                    // from the wrapper's `«outer»`, exactly where the
                    // synchronous path leaves it.
                    match self.vm_dyn_delete_from(name, outer)? {
                        EnvGet::Value(val) => {
                            self.set_reg(dst, val)?;
                            if let Some(pc) = ret_pc {
                                self.step(pc);
                            }
                        }
                        // A sloppy `delete undeclared` answers `true`.
                        EnvGet::NotFound => {
                            self.set_reg(dst, Value::Bool(true))?;
                            if let Some(pc) = ret_pc {
                                self.step(pc);
                            }
                        }
                        EnvGet::Pushed => {}
                    }
                    return Ok(true);
                }
                if let Some(write_val) = write_val {
                    // The with-object does not bind the name: continue the
                    // write walk outward, exactly where the synchronous path
                    // would have.
                    match self.vm_set_env_walk(
                        module,
                        name,
                        write_val,
                        self.cur_strict(),
                        outer,
                    )? {
                        EnvSet::Done => {
                            if let Some(pc) = ret_pc {
                                self.step(pc);
                            }
                        }
                        // A setter further out pushed a callee frame; the
                        // return path advances past the parked instruction.
                        EnvSet::PendingWith | EnvSet::Pushed => {}
                    }
                    return Ok(true);
                }
                if read_value {
                    // Blocked (or the with-object lost the name while the
                    // guest call ran): continue the walk outward from the
                    // wrapper's outer env.
                    let label = match &name {
                        Value::String(s) => s.clone(),
                        other => crate::vm::helpers::render(other).into(),
                    };
                    match self.env_lookup_from(Some(module), Some(dst), name, true, outer)? {
                        EnvGet::Value(val) => {
                            self.set_reg(dst, val)?;
                            if let Some(pc) = ret_pc {
                                self.step(pc);
                            }
                        }
                        EnvGet::NotFound => {
                            return Err(format!("ReferenceError: {label} is not defined"));
                        }
                        EnvGet::Pushed => {}
                    }
                } else {
                    // Presence-only site: this with-object does not carry
                    // the binding; the lowerer's own loop tries the next one.
                    self.set_reg(dst, Value::Bool(false))?;
                    if let Some(pc) = ret_pc {
                        self.step(pc);
                    }
                }
                Ok(true)
            }
            WithSettle::Pushed => Ok(true),
        }
    }

    /// Advance a parked `with` consultation by one step now that the guest
    /// call it waited for returned `v`. `write` is the value a parked
    /// `SetEnvStrict` stores (`None` for a read or presence-only site),
    /// `read_value` says whether an allowed binding must produce its value
    /// (a `GetEnvStrict` read) or mere presence (the lowerer's builtin), and
    /// `delete` says the site is a `delete <name>`, whose answer is the
    /// `[[Delete]]` result.
    fn with_settle(
        &mut self,
        module: &BytecodeModule,
        mut pending: WithUnscopablesPending,
        v: Value,
        write: Option<Value>,
        read_value: bool,
        delete: bool,
    ) -> Result<WithSettle, String> {
        // Cloned up front: the step helpers below take `pending` by value, and
        // a settled WRITE still needs the with-object and the name to store.
        let (with_val, wname) = (pending.with_val.clone(), pending.name.clone());
        let outcome = match pending.stage {
            WithStage::Has => {
                // `v` is the HasProperty answer.
                if !crate::vm::helpers::to_boolean_heap(&self.heap, &v) {
                    return Ok(WithSettle::Blocked);
                }
                pending.stage = WithStage::Unscopables;
                self.with_unscopables_consult(module, pending, read_value)?
            }
            WithStage::Unscopables => {
                // `v` is the `@@unscopables` map.
                self.with_unscopables_flag(module, pending, v, read_value)?
            }
            WithStage::Flag => {
                // `v` is the per-name flag.
                if crate::vm::helpers::to_boolean_heap(&self.heap, &v) {
                    return Ok(WithSettle::Blocked);
                }
                self.with_binding_allowed(module, pending, read_value)?
            }
            WithStage::Value => {
                // `v` is the binding's value.
                return Ok(WithSettle::Done(Some(v)));
            }
            WithStage::Write => {
                // The store completed.
                return Ok(WithSettle::Done(None));
            }
            WithStage::Delete => {
                // `v` is the `[[Delete]]` result: the parked `delete` site's
                // answer.
                return Ok(WithSettle::Done(Some(v)));
            }
        };
        let settled = match outcome {
            WithBinding::Bound(val) => WithSettle::Done(Some(val)),
            WithBinding::Allowed => WithSettle::Done(None),
            WithBinding::Blocked => WithSettle::Blocked,
            WithBinding::Pushed => WithSettle::Pushed,
        };
        // A parked WRITE that has now been found to bind the name performs its
        // store (SetMutableBinding step 4) — that store is itself a guest call
        // for a Proxy with-object, so it parks once more at `WithStage::Write`.
        // A parked DELETE whose binding is allowed performs `[[Delete]]` the
        // same way (DeleteBinding step 2, parking at `WithStage::Delete`).
        match (write, delete, settled) {
            (Some(val), _, WithSettle::Done(None)) => self
                .with_write_store(module, &with_val, wname, val)
                .map(|step| match step {
                    SetStep::Done => WithSettle::Done(None),
                    SetStep::Pushed => WithSettle::Pushed,
                }),
            (None, true, WithSettle::Done(None)) => {
                self.with_delete_store(module, &with_val, wname)
            }
            (_, _, settled) => Ok(settled),
        }
    }

    /// Perform the `[[Delete]]` half of a `with` delete once the with-object
    /// has been found to bind the name. The site stays parked at
    /// `WithStage::Delete` while the Proxy's `deleteProperty` trap runs, so the
    /// resume recognises a completed delete by its stage alone and stores the
    /// trap's own Bool as the `delete` site's answer.
    fn with_delete_store(
        &mut self,
        module: &BytecodeModule,
        with_val: &Value,
        name: Value,
    ) -> Result<WithSettle, String> {
        self.pending_with_unscopables.push((
            self.frames.len(),
            WithUnscopablesPending {
                with_val: with_val.clone(),
                name: name.clone(),
                outer: None,
                stage: WithStage::Delete,
            },
        ));
        let step = self.with_del_step(module, with_val, name)?;
        match step {
            DelStep::Done(v) => {
                self.pending_with_unscopables.pop();
                Ok(WithSettle::Done(Some(v)))
            }
            DelStep::Pushed => Ok(WithSettle::Pushed),
        }
    }

    /// `[[Delete]]` on a Proxy with-object: the `deleteProperty` trap is a
    /// guest call, so it is dispatched exactly as `Instr::DelProp` dispatches
    /// it (`Reflect.deleteProperty` with the current strictness, which turns a
    /// `false` trap result into a TypeError under strict syntax) and its
    /// answer is the trap's own Bool.
    fn with_del_step(
        &mut self,
        module: &BytecodeModule,
        with_val: &Value,
        name: Value,
    ) -> Result<DelStep, String> {
        let strict = self.cur_strict();
        match self.vm_proxy_opcode(
            module,
            "Reflect.deleteProperty",
            vec![with_val.clone(), name],
            strict,
        )? {
            crate::vm::ops_async::BuiltinOutcome::Direct(v) => Ok(DelStep::Done(v)),
            crate::vm::ops_async::BuiltinOutcome::Pushed => Ok(DelStep::Pushed),
            crate::vm::ops_async::BuiltinOutcome::Raise(v) => {
                // The trap threw: `unwind` transfers control to a handler (or
                // propagates the error), so no answer is produced.
                self.unwind(module, v)?;
                Ok(DelStep::Done(Value::Bool(true)))
            }
        }
    }

    /// Perform the store half of a `with` write once the with-object has been
    /// found to bind the name. The site stays parked at `WithStage::Write`
    /// while the store's guest call (a Proxy `set` trap, or a setter) runs, so
    /// the resume can recognise a completed store by its stage alone.
    fn with_write_store(
        &mut self,
        module: &BytecodeModule,
        with_val: &Value,
        name: Value,
        val: Value,
    ) -> Result<SetStep, String> {
        self.pending_with_unscopables.push((
            self.frames.len(),
            WithUnscopablesPending {
                with_val: with_val.clone(),
                name: name.clone(),
                outer: None,
                stage: WithStage::Write,
            },
        ));
        let step = self.with_set_step(module, with_val, name, val)?;
        if matches!(step, SetStep::Done) {
            self.pending_with_unscopables.pop();
        }
        Ok(step)
    }

    /// Resumable form of `with_allows_binding` for the
    /// `«with-allows-binding»` builtin. The lowerer emits that builtin for a
    /// register local read inside a `with` body (`lower_var_in_with`), where
    /// the answer is a Bool in the call's destination register and the value
    /// itself is read afterwards with a plain `GetProp` — so this reports
    /// PRESENCE only, never the value. A guest call for `@@unscopables` (or
    /// for the per-name flag, or a Proxy trap) is invoked as an ordinary
    /// call and the check resumes through `resume_with_unscopables`.
    pub(crate) fn with_allows_binding_step(
        &mut self,
        module: &BytecodeModule,
        with_val: &Value,
        name: &Value,
    ) -> Result<WithBinding, String> {
        if !matches!(with_val, Value::Object(_)) {
            // A primitive with-object carries no `@@unscopables`: whatever
            // HasProperty found is bound (the caller already checked it).
            return Ok(WithBinding::Allowed);
        }
        // HasBinding steps 4-7 ONLY. The lowerer's `emit_with_has_binding`
        // emits a proxy-aware `HasProp` immediately before this builtin and
        // calls it only when that answered true, so re-running HasProperty
        // here would invoke a Proxy `has` trap twice for one lookup (node
        // calls it once).
        let pending = WithUnscopablesPending {
            with_val: with_val.clone(),
            name: name.clone(),
            // Presence-only: the walk never continues outward from here, so
            // the outer env is not needed.
            outer: None,
            stage: WithStage::Unscopables,
        };
        self.with_unscopables_consult(module, pending, false)
    }


    pub(crate) fn with_allows_binding(&mut self,with_val:&Value,name:&Value)->Result<bool,String>{
        if !matches!(with_val,Value::Object(_)){return Ok(true);}
                use crate::vm::ops_classes::PropOutcome;
                let symbol=Value::Symbol(crate::runtime::symbol::well_known_symbol("unscopables").unwrap());
                let blocked=match self.vm_get_prop_or_accessor(with_val.clone(),symbol)? {
                    PropOutcome::Value(v)=>v,
                    PropOutcome::Getter(..)=>return Err(
                        "TypeError: @@unscopables accessor on a with-object requires a continuation".into()),
                };
                if matches!(&blocked,Value::Object(_)|Value::Closure{..}|Value::BuiltinMethod{..})
                    && crate::vm::helpers::bigint_digits(&self.heap,&blocked).is_none() {
                    let flag=match self.vm_get_prop_or_accessor(blocked,name.clone())?{
                        PropOutcome::Value(v)=>v,
                        PropOutcome::Getter(..)=>return Err(
                            "TypeError: @@unscopables flag accessor requires a continuation".into()),
                    };
                    if crate::vm::helpers::to_boolean_heap(&self.heap,&flag){return Ok(false);}
                }
                Ok(true)
    }

    /// Serve a repeated env-chain read from the memo when the whole validated
    /// record path is still intact. `None` means "run the canonical walk".
    #[inline]
    fn env_memo_read(&self, head: ObjectRef, name: &str) -> Option<Value> {
        let bytes = name.as_bytes();
        if bytes.len() > ENV_MEMO_NAME_INLINE {
            return None;
        }
        let owner = self.heap.owner_id();
        let epoch = self.heap.relocation_epoch();
        let bucket = env_read_bucket(owner, head.0, bytes);
        let entry = ENV_READS.with(|e| e[bucket].get())?;
        if entry.heap_id != owner
            || entry.epoch != epoch
            || entry.head != head.0
            || entry.name_len as usize != bytes.len()
            || &entry.name[..bytes.len()] != bytes
        {
            return None;
        }
        let count = self.heap.object_count();
        let chain_len = entry.chain_len as usize;
        if chain_len == 0 || chain_len > ENV_MEMO_CHAIN {
            return None;
        }
        for i in 0..chain_len {
            let o = entry.objs[i];
            if o as usize >= count {
                return None;
            }
            // An index walk, not a reference: since physical migration a
            // collected object keeps its semantic index while its GC handle is
            // released, so `get`'s `expect` would be a crash. A released slot is
            // simply "the path is gone" — run the canonical walk.
            let h = self.heap.try_get(ObjectRef(o))?;
            if h.shape_id != entry.shapes[i] {
                return None;
            }
            // Every intermediate record must still link to the next record on
            // the validated path through its own `«outer»` field.
            if i + 1 < chain_len {
                match h.fields.first() {
                    Some(Value::Object(next)) if next.0 == entry.objs[i + 1] => {}
                    _ => return None,
                }
            }
        }
        let h = self.heap.try_get(ObjectRef(entry.objs[chain_len - 1]))?;
        let slot = entry.slot as usize;
        if slot >= h.fields.len() {
            return None;
        }
        Some(crate::vm::ops_objects::clone_value(&h.fields[slot]))
    }

    /// Serve a single-hop read of `name` from `head` when `head` is a lexical
    /// environment record whose interned shape already resolved `name` to a
    /// plain own data slot.
    ///
    /// Every guard the canonical first hop applies is re-proved here against
    /// the live object and its (immutable) descriptor, so a hit answers
    /// exactly what that hop answers. See [`EnvShapeRead`].
    #[inline]
    fn env_shape_memo_read(&self, head: ObjectRef, name: &str) -> Option<Value> {
        let bytes = name.as_bytes();
        if bytes.is_empty() || bytes.len() > ENV_MEMO_NAME_INLINE {
            return None;
        }
        let bucket = env_shape_bucket(self.heap.owner_id(), bytes);
        let entry = ENV_SHAPE_READS.with(|e| e[bucket].get())?;
        if entry.heap_id != self.heap.owner_id()
            || entry.epoch != self.heap.relocation_epoch()
            || entry.name_len as usize != bytes.len()
            || &entry.name[..bytes.len()] != bytes
        {
            return None;
        }
        let h = self.heap.try_get(head)?;
        if h.shape_id != entry.shape
            || h.flags & crate::runtime::object::PROXY_INSTANCE != 0
        {
            return None;
        }
        let shape = self.heap.get_shape(h.shape_id)?;
        // The same admission the canonical hop applies: an approved record
        // shape (no exotic flags, the record shape names), positively
        // identified as a lexical record (`«outer»` first), with no
        // compiler-private `«with»` marker, and this name's own slot.
        if shape.flags != 0
            || !(shape.name == "Object" || shape.name.starts_with("shape+"))
            || shape.field_names.first().map(|f| f.as_str()) != Some("«outer»")
        {
            return None;
        }
        let slot = entry.slot as usize;
        if shape.field_names.get(slot).map(|f| f.as_str()) != Some(name)
            || shape.field_names.iter().any(|f| f == "«with»")
        {
            return None;
        }
        Some(crate::vm::ops_objects::clone_value(h.fields.get(slot)?))
    }

    /// Record a shape-keyed single-hop read. The entry stores no value: the
    /// read path re-reads the slot and re-validates every guard.
    #[inline]
    fn env_shape_memo_store(&self, head: ObjectRef, name: &str, slot: usize) {
        let bytes = name.as_bytes();
        if bytes.is_empty()
            || bytes.len() > ENV_MEMO_NAME_INLINE
            || slot > u32::MAX as usize
        {
            return;
        }
        let Ok(h) = heap_get(&self.heap, head) else { return };
        let mut entry = EnvShapeRead {
            heap_id: self.heap.owner_id(),
            epoch: self.heap.relocation_epoch(),
            shape: h.shape_id,
            name_len: bytes.len() as u8,
            slot: slot as u32,
            name: [0; ENV_MEMO_NAME_INLINE],
        };
        entry.name[..bytes.len()].copy_from_slice(bytes);
        let bucket = env_shape_bucket(entry.heap_id, bytes);
        ENV_SHAPE_READS.with(|e| e[bucket].set(Some(entry)));
    }

    /// Record a resolved env-chain read. Only paths whose every hop was a
    /// positively identified lexical record (field zero is the `«outer»`
    /// link) are memoized.
    #[inline]
    fn env_memo_store(
        &self,
        head: ObjectRef,
        name: &str,
        objs: &[usize],
        shapes: &[u32],
        slot: usize,
    ) {
        let bytes = name.as_bytes();
        if bytes.len() > ENV_MEMO_NAME_INLINE
            || objs.is_empty()
            || objs.len() > ENV_MEMO_CHAIN
            || objs.len() != shapes.len()
        {
            return;
        }
        // Intermediates are read through `fields[0]` on the hit path, so a
        // record whose first field is not the `«outer»` link (the global
        // object record, or an exotic shape) is never memoized.
        for &o in &objs[..objs.len() - 1] {
            // Index walk: a released slot (physical migration keeps the
            // semantic index) is a path we must not memoize, not a crash.
            let Some(h) = self.heap.try_get(ObjectRef(o)) else { return };
            match self.heap.get_shape(h.shape_id) {
                Some(s) if s.field_names.first().is_some_and(|f| f == "«outer»") => {}
                _ => return,
            }
        }
        let owner = self.heap.owner_id();
        let bucket = env_read_bucket(owner, head.0, bytes);
        let mut entry = EnvReadEntry {
            heap_id: owner,
            epoch: self.heap.relocation_epoch(),
            head: head.0,
            name_len: bytes.len() as u8,
            chain_len: objs.len() as u8,
            slot,
            name: [0; ENV_MEMO_NAME_INLINE],
            objs: [0; ENV_MEMO_CHAIN],
            shapes: [0; ENV_MEMO_CHAIN],
        };
        entry.name[..bytes.len()].copy_from_slice(bytes);
        entry.objs[..objs.len()].copy_from_slice(objs);
        entry.shapes[..shapes.len()].copy_from_slice(shapes);
        ENV_READS.with(|e| e[bucket].set(Some(entry)));
    }

    /// The frame's current env chain head: the frame env if set, else the
    /// global env (installed by `set_global_env` at the top of `<main>`).
    ///
    /// Every `GetEnv`/`SetEnv` starts here, so the two shapes it can take are
    /// resolved without re-deriving what the answer already is:
    ///
    /// * a frame that HAS an env answers with that handle — the canonical
    ///   clone, no realm resolution at all;
    /// * a frame with NO env needs the realm's global, and with a single realm
    ///   installed `vm_global_for_realm(0)` *is* `global_env` (it is literally
    ///   `self.global_env.clone()`), so the frame read, the realm scan and the
    ///   lookup collapse into that one clone. A second realm takes the general
    ///   path, where the scan can actually pick a different global.
    fn env_head(&self) -> Result<Option<Value>, String> {
        let f = self.frames.last().ok_or("empty frame stack")?;
        if let Some(env) = f.env.as_ref() {
            return Ok(Some(crate::vm::ops_objects::clone_value(env)));
        }
        if self.realms.len() <= 1 {
            return Ok(self.global_env.as_ref().map(crate::vm::ops_objects::clone_value));
        }
        Ok(self.vm_global_for_realm(self.vm_current_guest_realm()))
    }

    /// Does the env object `o` carry an OWN binding named `name`? Env objects
    /// hold their bindings as ordinary fields (see `new_env_object`), so the
    /// shape's field list answers existence independently of the stored
    /// value — a binding whose value is `undefined` still exists.
    fn env_owns_slot(&self, o: ObjectRef, name: &Value) -> bool {
        match name {
            Value::String(s) => self.env_owns_slot_str(o, s.as_str()),
            _ => false,
        }
    }

    /// [`Self::env_owns_slot`] on a borrowed name: the predicate only ever
    /// needs the characters, so a caller that already holds them (a mapped
    /// `arguments` parameter name) does not have to materialize a
    /// `Value::String` — one heap `String` plus one `SharedString` box — to ask
    /// the question.
    fn env_owns_slot_str(&self, o: ObjectRef, s: &str) -> bool {
        let h = match heap_get(&self.heap, o) {
            Ok(h) => h,
            Err(_) => return false,
        };
        match self.heap.get_shape(h.shape_id) {
            Some(sh) => {
                if crate::vm::ops_objects::cached_own_field_slot(&self.heap, sh, s).is_some(){
                    return true;
                }
                // The global object is an Object Environment Record. An own
                // accessor property is a binding, even though its underlying
                // heap shape uses separate «get»/«set» storage. A plain data
                // field is deliberately checked FIRST. Internal class and
                // lexical records retain their old field-only semantics.
                if self.global_env.as_ref()!=Some(&Value::Object(o)) {
                    return false;
                }
                if !self.property_attrs.contains_key(&crate::vm::fast_hash::attr_key(o.0,s)) {
                    return false;
                }
                let get=format!("«get»{s}");
                let set=format!("«set»{s}");
                crate::vm::ops_objects::cached_own_field_slot(&self.heap,sh,&get).is_some()
                    || crate::vm::ops_objects::cached_own_field_slot(&self.heap,sh,&set).is_some()
            },
            None => false,
        }
    }

    /// [`Self::env_owns_slot_str`] on a compiler-private marker key
    /// `«prefix»<s>`, assembled in place instead of as an owned `String` plus a
    /// `Value::String` box.
    ///
    /// Same three branches in the same order, so the answer is identical: the
    /// prefixed own DATA slot first (via [`shape_marker_field_slot`], which
    /// returns what `cached_own_field_slot` returns for any `«`-prefixed key),
    /// then — only for the global record — the accessor fallback behind the same
    /// `property_attrs` entry. That tail is reached only when guest code has
    /// itself defined the private marker key as a property, so it keeps the
    /// `format!`s rather than growing the stack buffer: a marker of a marker is
    /// on no hot path.
    fn env_owns_prefixed_slot(&self, o: ObjectRef, prefix: &str, s: &str) -> bool {
        let h = match heap_get(&self.heap, o) {
            Ok(h) => h,
            Err(_) => return false,
        };
        let sh = match self.heap.get_shape(h.shape_id) {
            Some(sh) => sh,
            None => return false,
        };
        if shape_marker_field_slot(sh, prefix, s).is_some() {
            return true;
        }
        if self.global_env.as_ref()!=Some(&Value::Object(o)) {
            return false;
        }
        let key = format!("{prefix}{s}");
        if !self.property_attrs.contains_key(&crate::vm::fast_hash::attr_key(o.0, &key)) {
            return false;
        }
        let get = format!("«get»{key}");
        let set = format!("«set»{key}");
        crate::vm::ops_objects::cached_own_field_slot(&self.heap, sh, &get).is_some()
            || crate::vm::ops_objects::cached_own_field_slot(&self.heap, sh, &set).is_some()
    }

    #[inline]
    pub(crate) fn env_is_record(&self, o: ObjectRef, shape: &crate::runtime::value::Shape) -> bool {
        match shape.field_names.first() {
            // A lowerer-built lexical environment.
            Some(f) if f == "«outer»" => true,
            // The global environment record (first field `«this»`).
            Some(f) if f == "«this»" => matches!(self.global_env, Some(Value::Object(g)) if g == o),
            _ => false,
        }
    }

    /// Single heap/shape resolution for a lexical binding read, replacing the
    /// former with_slot -> env_plain_slot -> heap_get triple probe.
    ///
    /// Examine the compiler-private with marker FIRST, including malformed
    /// non-leading marker placements. Only a plain own DATA slot in a known
    /// lexical/global record can bypass the generic property-resolution walk.
    /// A module alias, Proxy, exotic wrapper, and every other miss retain the
    /// existing observable path unchanged.
    #[inline]
    fn env_chain_probe(
        &self,
        o: ObjectRef,
        name: &Value,
        linked_modules: bool,
    ) -> Result<EnvChainProbe, String> {
        let h = heap_get(&self.heap, o)?;
        let Some(shape) = self.heap.get_shape(h.shape_id) else {
            return Ok(EnvChainProbe::Other);
        };
        let is_record = self.env_is_record(o, shape);
        let slots = env_shape_slots(&self.heap, shape, name);
        Ok(self.env_chain_probe_resolved(name, h, shape, is_record, linked_modules, slots))
    }

    /// Everything [`Self::env_chain_probe`] does *after* the record's heap
    /// object, shape and `(with, own)` slot answer are resolved — entered with
    /// all of them already in hand.
    ///
    /// INVARIANT (the caller's contract, true by construction): `h` is the live
    /// heap object for the record, `shape` is the descriptor of `h.shape_id`,
    /// `is_record` is `self.env_is_record(record, shape)` and `slots` is
    /// [`env_shape_slots`] for `(shape, name)`. Every one of them is `&`-derived
    /// from the same `&self` and no guest code can run between the caller's read
    /// and this call, so none can be stale: resolving them a second time — what
    /// the pre-2026-12-25 caller did — cannot produce a different answer.
    #[inline(always)]
    fn env_chain_probe_resolved(
        &self,
        name: &Value,
        h: &crate::runtime::value::HeapObject,
        shape: &crate::runtime::value::Shape,
        is_record: bool,
        linked_modules: bool,
        slots: EnvShapeSlots,
    ) -> EnvChainProbe {
        // Preserve with priority, including malformed records with a
        // non-leading with marker.
        if let Some(slot) = slots.with_slot {
            if let Some(with_val) = h.fields.get(slot) {
                return EnvChainProbe::With(crate::vm::ops_objects::clone_value(with_val));
            }
        }
        if linked_modules || h.flags & crate::runtime::object::PROXY_INSTANCE != 0
            || shape.flags != 0
            || !(shape.name == "Object" || shape.name.starts_with("shape+"))
            || !is_record
        {
            return EnvChainProbe::Other;
        }
        // The `BufferTable` and mapped-arguments sidecar probes that used to
        // run here are PROVABLY absent once the shape is known to be named
        // "Object"/"shape+*". A buffer entry is created only by
        // `vm_alloc_buffer_max`, whose every call site passes one of the two
        // backing-store constructor names, and a mapped-arguments entry only
        // by `vm_make_arguments`, which allocates its object with the
        // "Arguments" shape. Neither name passes the test above, so an object
        // that reaches this point can never carry either sidecar — exactly the
        // argument `try_fast_ordinary_own_load_name` already relies on. Two
        // hash probes per environment hop disappear.
        if let Value::String(n) = name {
            let own_slot = if slots.scanned {
                slots.own_slot
            } else {
                crate::vm::ops_objects::cached_own_field_slot(&self.heap, shape, n)
            };
            if let Some(slot) = own_slot {
                return EnvChainProbe::Own(
                    h.fields.get(slot).map(crate::vm::ops_objects::clone_value)
                        .unwrap_or(Value::Undefined),
                    slot,
                );
            }
            // Positively identified record with no own binding for `name`:
            // the memo may cache that absence as part of a validated path.
            return EnvChainProbe::AbsentRecord;
        }
        EnvChainProbe::Other
    }

    /// Probe a read through plain declarative records before any guest effects.
    ///
    /// One resolution of the record per hop: the guards below, the with-marker
    /// scan and the binding lookup all read the same immutable `(heap object,
    /// shape)` pair, and [`Self::env_chain_probe_resolved`] is entered with that
    /// pair already in hand instead of resolving it again. The invariants that
    /// license dropping the second proof and the two environment sidecar probes
    /// are stated at their removal sites. `JX_ENVREAD_HOIST=0` restores the
    /// duplicated-proof body for an in-artifact A/B.
    pub(crate) fn tier1_plain_env_read(&self, name: &Value) -> Option<Value> {
        if !envread_hoist_on() {
            return self.tier1_plain_env_read_dup_proof(name);
        }
        let Value::String(key) = name else { return None };
        if key.starts_with('«') || self.has_linked_module_envs() || self.realms.len() > 1 {
            return None;
        }
        let mut current = self.env_head().ok()?;
        for _ in 0..16 {
            let Some(Value::Object(object)) = current else { return None };
            let h = heap_get(&self.heap, object).ok()?;
            let shape = self.heap.get_shape(h.shape_id)?;
            let global = matches!(self.global_env, Some(Value::Object(g)) if g == object);
            // `env_is_record` is derived ONCE here and handed to the probe
            // below, which used to re-derive it from the same shape.
            let record = self.env_is_record(object, shape);
            if h.flags != 0 || shape.flags != 0 || (!record && !global) {
                return None;
            }
            // The `BufferTable` and mapped-arguments sidecar probes are
            // PROVABLY absent on every object that can reach this point, so
            // their two hash probes per hop are dead — the argument recorded
            // in `env_chain_probe_resolved`, tightened to the objects this loop
            // can actually hold:
            //
            //   * reaching here means `record || global`. A buffer entry is
            //     created only by `vm_alloc_buffer_max` (and its
            //     `reference/interpreter` twin), each of which allocates with
            //     `create_shape(name, vec![])` — an EMPTY field list. A shape
            //     with no fields cannot satisfy `env_is_record` (first field
            //     `«outer»`/`«this»`), and such an object cannot be the live
            //     `global_env` record either, so it is rejected just above.
            //   * a mapped-arguments entry is created only by
            //     `vm_make_arguments`, whose object carries the `"Arguments"`
            //     shape: first field a parameter index or `"length"`. That
            //     fails `env_is_record` for the same reason and is not
            //     `global_env`; every other `set_arguments_map` call either
            //     moves an existing map during compaction or lives in a test.
            //
            // Both maps are therefore constant-false here, so answering them
            // could only ever have returned "absent". A record that is neither
            // a plain record nor the global never gets this far and keeps the
            // full check. (The tables are not swept when an object dies, so a
            // recycled object index could in principle still carry a stale
            // entry; that case is value-preserving too — the old guard made
            // this read decline to the canonical walk, and the walk answers
            // the same own slot of the same record.)
            let slots = env_shape_slots(&self.heap, shape, name);
            if slots.with_slot.is_some() {
                return None;
            }
            if crate::vm::ops_objects::shape_has_accessor_marker(&self.heap, shape, key) {
                return None;
            }
            // Removing Tier-1's transfer holder can leave a deletion
            // shape. Only the live global may use that shape as a binding
            // record, and only for the own data slot already guarded above.
            if global && shape.name == "shape-baseline-frame" && key != "__proto__" {
                let slot = crate::vm::ops_objects::cached_own_field_slot(&self.heap, shape, key)?;
                let value = h.fields.get(slot)?;
                return (!matches!(value, Value::TdzSentinel))
                    .then(|| crate::vm::ops_objects::clone_value(value));
            }
            match self.env_chain_probe_resolved(name, h, shape, record, false, slots) {
                EnvChainProbe::Own(value, _) if !matches!(value, Value::TdzSentinel) => return Some(value),
                EnvChainProbe::Own(..) | EnvChainProbe::With(_) => return None,
                EnvChainProbe::Other | EnvChainProbe::AbsentRecord if global => return self.try_fast_ordinary_own_load_name(object, key)
                    .filter(|v| !matches!(v, Value::TdzSentinel)),
                EnvChainProbe::Other | EnvChainProbe::AbsentRecord => current = self.outer_of(object).ok()?,
            }
        }
        None
    }

    /// [`Self::tier1_plain_env_read`] before 2026-12-25: it proved the record's
    /// heap object, shape and record-ness, and ran both environment sidecar
    /// probes, and then handed the same record to `env_chain_probe`, which
    /// proved all three again. Kept verbatim behind `JX_ENVREAD_HOIST=0` so one
    /// artifact can A/B the duplication against itself; it is the same
    /// fail-closed path, only slower.
    fn tier1_plain_env_read_dup_proof(&self, name: &Value) -> Option<Value> {
        let Value::String(key) = name else { return None };
        if key.starts_with('«') || self.has_linked_module_envs() || self.realms.len() > 1 {
            return None;
        }
        let mut current = self.env_head().ok()?;
        for _ in 0..16 {
            let Some(Value::Object(object)) = current else { return None };
            let h = heap_get(&self.heap, object).ok()?;
            let shape = self.heap.get_shape(h.shape_id)?;
            let global = matches!(self.global_env, Some(Value::Object(g)) if g == object);
            if h.flags != 0 || shape.flags != 0
                || (!self.env_is_record(object, shape) && !global)
                || self.buffers.get(object.0).is_some()
                || self.heap.arguments_map(object).is_some()
                || crate::vm::ops_objects::cached_own_field_slot(&self.heap, shape, "«with»").is_some()
                || crate::vm::ops_objects::shape_has_accessor_marker(&self.heap, shape, key)
            {
                return None;
            }
            // Removing Tier-1's transfer holder can leave a deletion
            // shape. Only the live global may use that shape as a binding
            // record, and only for the own data slot already guarded above.
            if global && shape.name == "shape-baseline-frame" && key != "__proto__" {
                let slot = crate::vm::ops_objects::cached_own_field_slot(&self.heap, shape, key)?;
                let value = h.fields.get(slot)?;
                return (!matches!(value, Value::TdzSentinel))
                    .then(|| crate::vm::ops_objects::clone_value(value));
            }
            match self.env_chain_probe(object, name, false).ok()? {
                EnvChainProbe::Own(value, _) if !matches!(value, Value::TdzSentinel) => return Some(value),
                EnvChainProbe::Own(..) | EnvChainProbe::With(_) => return None,
                EnvChainProbe::Other | EnvChainProbe::AbsentRecord if global => return self.try_fast_ordinary_own_load_name(object, key)
                    .filter(|v| !matches!(v, Value::TdzSentinel)),
                EnvChainProbe::Other | EnvChainProbe::AbsentRecord => current = self.outer_of(object).ok()?,
            }
        }
        None
    }

    /// Fast `SetMutableBinding` on a plain lexical environment.
    ///
    /// Resolves the binding slot together with the two immutability marker
    /// slots (`«const»<name>` for a global const/class, `«fnro»<name>` for a
    /// named function expression's own name) in ONE pass over the shape's
    /// field list — the general path builds a `format!`-allocated marker
    /// String for each of them and scans separately — then performs the TDZ
    /// guard and the in-place store directly.
    ///
    /// Returns `None` when `o` is not a plain environment or does not own
    /// `name`, leaving the general walk in charge. Callers must ensure no
    /// linked module environment is in play.
    fn env_plain_bind(
        &mut self,
        o: ObjectRef,
        name: &str,
        val: &Value,
    ) -> Option<Result<EnvSet, String>> {
        let (slot, is_const, is_fnro, is_tdz) = {
            let h = heap_get(&self.heap, o).ok()?;
            if h.flags & crate::runtime::object::PROXY_INSTANCE != 0 {
                return None;
            }
            let shape = self.heap.get_shape(h.shape_id)?;
            if shape.flags != 0 {
                return None;
            }
            if !(shape.name == "Object" || shape.name.starts_with("shape+")) {
                return None;
            }
            // Only environment records (see `env_is_record`).
            if !self.env_is_record(o, shape) {
                return None;
            }
            // The general walk gives with-environments priority even if an
            // unusual compiler-owned marker is not at position zero.
            if crate::vm::ops_objects::cached_own_field_slot(&self.heap, shape, "«with»").is_some() {
                return None;
            }
            if self.buffers.get(o.0).is_some() || self.heap.arguments_map(o).is_some() {
                return None;
            }
            let (slot, is_const, is_fnro) = env_bind_meta(&self.heap, shape, name)?;
            // Only the TDZ discriminant is inspected. Cloning an owned String,
            // Utf16String or builtin receiver here allocated on ordinary
            // writes, even though the previous value is immediately dropped.
            let is_tdz = matches!(h.fields.get(slot), Some(Value::TdzSentinel));
            (slot, is_const, is_fnro, is_tdz)
        };
        // Keep the original TDZ-before-const error ordering.
        if is_tdz {
            return Some(Err(format!("«tdz-write»{name}")));
        }
        if is_const {
            return Some(Err(format!("«const-write»{name}")));
        }
        if is_fnro {
            return Some(if self.cur_strict() {
                Err(format!("«const-write»{name}"))
            } else {
                Ok(EnvSet::Done)
            });
        }
        // The global environment record can carry non-writable descriptors
        // (`undefined`, `NaN`, `Infinity`, redefined builtins). Rather than
        // reproducing the generic path's exact TypeError, decline and let it
        // answer — a lexical environment never carries such attributes.
        let is_global = matches!(self.global_env, Some(Value::Object(g)) if g == o);
        if is_global
            && self
                .property_attrs
                .get(&crate::vm::fast_hash::attr_key(o.0, name))
                .is_some_and(|a| !a.0)
        {
            return None;
        }
        let _ = heap_get_mut(&mut self.heap, o).map(|h| h.fields[slot] = val.clone());
        Some(Ok(EnvSet::Done))
    }

    /// Read an OWN field of an env object by name (None when the object has
    /// no such field). Unlike `vm_get_env` this is a raw field read: no chain
    /// walk, no with-object consultation, no builtin fallback — exactly what
    /// a compiler-published marker (`«privnames»`) needs.
    fn env_own_field(&self, o: ObjectRef, name: &str) -> Option<Value> {
        let h = heap_get(&self.heap, o).ok()?;
        let idx = crate::vm::ops_objects::cached_own_field_slot(
            &self.heap,
            self.heap.get_shape(h.shape_id)?,
            name,
        )?;
        h.fields.get(idx).cloned()
    }

    /// The private names visible to a direct eval at the current frame (ES
    /// AllPrivateNamesValid). The lowering publishes each class's declared
    /// names on its class env as a U+0001-separated `«privnames»` string, so
    /// the union over the caller's env chain is exactly the set the parser
    /// must accept — an eval inside a class member may legally reference the
    /// enclosing classes' private names. Innermost class first, duplicates
    /// removed; the walk is bounded so a malformed chain cannot loop.
    pub(crate) fn vm_eval_private_names(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut cur = match self.env_head() {
            Ok(Some(v)) => v,
            _ => return out,
        };
        for _ in 0..256 {
            let Value::Object(o) = cur else { break };
            if let Some(Value::String(s)) = self.env_own_field(o, "«privnames»") {
                for n in s.split('\u{1}') {
                    if !n.is_empty() && !out.iter().any(|e| e == n) {
                        out.push(n.to_string());
                    }
                }
            }
            match self.outer_of(o) {
                Ok(Some(next)) => cur = next,
                _ => break,
            }
        }
        out
    }

    /// Core env-chain walk shared by `get_env`/`get_env_strict`. When the
    /// walk meets a `with`-wrapper it consults the with-object with
    /// HasProperty semantics (so a property whose value is `undefined`
    /// still binds, matching `with`); accessors on the with-object are
    /// dispatched (pushing a callee frame) when `module` is given. A normal
    /// env binds a name when the slot exists — including a slot whose value
    /// is `undefined` (the global `undefined` binding, a captured `var x;`).
    /// At the end of the chain, builtin globals answer; otherwise `NotFound`.
    fn env_lookup(
        &mut self,
        module: Option<&BytecodeModule>,
        name: Value,
        _strict: bool,
    ) -> Result<EnvGet, String> {
        let env = self.env_head()?;
        self.env_lookup_from(module, None, name, _strict, env)
    }

    /// The canonical walk's plain per-hop fetch, with one short-circuit: when
    /// the hop IS the primary global environment record, its own data binding
    /// is read by [`Self::env_global_own_data_read`] instead of the general
    /// property read. The walk's control flow, ordering and every other hop
    /// are untouched — a name the record does not own, a TDZ slot, an own
    /// accessor descriptor, a Proxy, an exotic or unadmitted shape and a
    /// foreign realm all fall through to exactly the call this hop always
    /// made.
    #[inline]
    fn env_plain_hop_read(&mut self, o: ObjectRef, name: &Value) -> Result<Value, String> {
        if envfast_on() {
            if let (Value::String(n), Some(Value::Object(g))) = (name, &self.global_env) {
                if o == *g {
                    if let Some(v) = self.env_global_own_data_read(*g, n.as_str()) {
                        return Ok(v);
                    }
                }
            }
        }
        self.vm_get_prop_ref(&Value::Object(o), name)
    }

    /// An own DATA binding of the primary global environment record, read
    /// without walking the chain to it.
    ///
    /// Answers exactly what the canonical walk answers when the frame's env
    /// head IS that record: the value of its own data slot for `name`, or
    /// `None` (keep the walk) for every shape the walk could answer
    /// differently.
    ///
    /// The load itself is [`Interpreter::try_fast_ordinary_own_load_name`] —
    /// the engine's ONE definition of an ordinary own data load (C2/F5), the
    /// same predicate the interpreter's `GetProp` path, `tier1_plain_env_read`
    /// and the Tier-1 lane already trust. It refuses `«`-prefixed names,
    /// Proxy objects, engine-marker/exotic shapes and any object that is
    /// neither a plainly ordinary shape nor a positively identified
    /// environment record, so a hit is always a plain own data slot. Two
    /// things it does not decide are settled here, both failing closed:
    ///
    /// * an uninitialised lexical binding (`TdzSentinel`) is a
    ///   `ReferenceError`, raised by the canonical walk — never a value;
    /// * an own accessor descriptor (`«get»`/`«set»` marker row) must run its
    ///   getter through the resumable property path, so it keeps the walk.
    ///   The marker scan only runs when the canonical accessor block's own
    ///   two-level gate has already admitted the name (a `property_attrs`
    ///   row exists) — the same traffic that block pays, so this can never
    ///   cost more than the path it short-circuits.
    #[inline]
    fn env_global_own_data_read(&self, g: ObjectRef, name: &str) -> Option<Value> {
        let v = self.try_fast_ordinary_own_load_name(g, name)?;
        if matches!(v, Value::TdzSentinel) {
            return None;
        }
        if self
            .property_attrs
            .contains_key(&crate::vm::fast_hash::attr_key(g.0, name))
        {
            let shape_id = crate::vm::helpers::heap_get(&self.heap, g).ok()?.shape_id;
            let shape = self.heap.get_shape(shape_id)?;
            if crate::vm::ops_objects::shape_has_accessor_marker(&self.heap, shape, name) {
                return None;
            }
        }
        Some(v)
    }

    /// The env-chain walk, starting at `env`. `dst` is the destination
    /// register of the `GetEnvStrict` that started the lookup; it is carried
    /// on the pending `@@unscopables` stack when a with-object's unscopables
    /// map is an accessor, so the resumed check can complete the lookup.
    /// `None` marks a non-resumable context (a plain `GetEnv`), where an
    /// accessor is a clean refusal rather than a pushed frame.
    fn env_lookup_from(
        &mut self,
        module: Option<&BytecodeModule>,
        dst: Option<crate::vm::opcodes::Reg>,
        name: Value,
        _strict: bool,
        mut env: Option<Value>,
    ) -> Result<EnvGet, String> {
        let mut hops = 0usize;
        if matches!(&name,Value::String(s) if matches!(s.as_str(),
            "«dynamic-import»"|"«dynamic-import-source»")){
            // Resolve lexical module ownership, ignoring with-object
            // properties and ordinary global property lookups.
            while let Some(Value::Object(o))=env{
                hops+=1;if hops>256{return Err("RangeError: dynamic import environment chain is too deep".into());}
                if self.env_owns_slot(o,&name){
                    return Ok(EnvGet::Value(self.vm_get_prop_ref(&Value::Object(o),&name)?));
                }
                env=self.outer_of(o)?;
            }
            let source=matches!(&name,Value::String(s) if s=="«dynamic-import-source»");
            return Ok(self.script_import_binding_phase(source).map(EnvGet::Value)
                .unwrap_or(EnvGet::NotFound));
        }
        // Loop-invariant: whether any module environment is linked cannot
        // change while the chain is walked, so it is resolved ONCE here
        // instead of on every hop.
        let linked_modules = self.has_linked_module_envs();
        // Global-environment own-data read: when the walk's head IS the
        // primary global environment record there is no hop to make. Reading
        // that one record's own data slot through the ordinary-own-load
        // predicate answers what the walk answers, without the walk's
        // per-hop shape/with-marker probes, the accessor gate, the
        // prototype walk behind `vm_get_prop_ref` and the memo round trip —
        // and a global binding read is what every call to a top-level
        // function spends its callee resolution on. Fail-closed on all four
        // sides: linked module envs (an «import» alias resolves first in the
        // canonical walk), a non-global head (a lexical record or a
        // with-wrapper owns HasProperty/@@unscopables priority), a
        // `«`-prefixed compiler-private name, and the predicate's own
        // refusals all keep the canonical walk below unchanged.
        if !linked_modules {
            if let (Value::String(n), Some(Value::Object(g))) = (&name, &self.global_env) {
                if matches!(&env, Some(Value::Object(o)) if o == g) && envfast_on() {
                    if let Some(v) = self.env_global_own_data_read(*g, n.as_str()) {
                        return Ok(EnvGet::Value(v));
                    }
                }
            }
        }
        // Memo probe: answer a repeated read of the same binding from the same
        // starting record without re-walking (and re-resolving) the chain. A
        // hit re-validates every record's immutable shape id, so it can only
        // ever answer what the canonical walk below answers.
        let head_obj = match &env {
            Some(Value::Object(h)) => Some(*h),
            _ => None,
        };
        if !linked_modules {
            if let (Value::String(n), Some(head)) = (&name, head_obj) {
                // The shape-keyed memo answers a repeat read whose start
                // record is a DIFFERENT object of the same interned shape —
                // every call of a closure made in a loop. It subsumes the
                // identity-keyed read for a single hop, so it is asked first.
                let shape_hit = if env_shape_memo_on() {
                    self.env_shape_memo_read(head, n.as_str())
                } else {
                    None
                };
                if let Some(v) = shape_hit {
                    if !matches!(v, Value::TdzSentinel) {
                        return Ok(EnvGet::Value(v));
                    }
                } else if let Some(v) = self.env_memo_read(head, n.as_str()) {
                    if !matches!(v, Value::TdzSentinel) {
                        return Ok(EnvGet::Value(v));
                    }
                }
            }
        }
        // Records proven to be eligible lexical records that do NOT carry the
        // name, innermost first, for the memo store below.
        let mut memo_objs = [0usize; ENV_MEMO_CHAIN];
        let mut memo_shapes = [0u32; ENV_MEMO_CHAIN];
        let mut memo_len = 0usize;
        let mut memo_ok = !linked_modules && matches!(&name, Value::String(_));
        while let Some(Value::Object(o)) = env {
            hops += 1;
            if hops > 256 {
                break; // cycle guard
            }
            // One validated heap/shape read answers both the compiler-private
            // with marker and a directly-bound lexical name. This avoids
            // re-resolving the same GC handle two additional times per hit.
            let with_val = match self.env_chain_probe(o, &name, linked_modules)? {
                EnvChainProbe::With(with_val) => {
                    memo_ok = false;
                    Some(with_val)
                }
                EnvChainProbe::Own(v, slot) => {
                    if matches!(v, Value::TdzSentinel) {
                        let label = match &name {
                            Value::String(s) => s.as_str(),
                            _ => "",
                        };
                        return Err(format!(
                            "ReferenceError: Cannot access '{label}' before initialization"
                        ));
                    }
                    // The global object environment record is not a lexical
                    // record (its first field is the private `this` slot, not
                    // the `outer` link), so this memo can never answer it: a
                    // global read must not pay for a store every later read
                    // would reject. One Value compare, no heap probe.
                    if hops == 1
                        && env_shape_memo_on()
                        && self.global_env.as_ref() != Some(&Value::Object(o))
                    {
                        if let (Value::String(n), Some(head)) = (&name, head_obj) {
                            if head.0 == o.0 {
                                self.env_shape_memo_store(head, n.as_str(), slot);
                            }
                        }
                    }
                    if memo_ok && memo_len < ENV_MEMO_CHAIN {
                        if let (Value::String(n), Some(head)) = (&name, head_obj) {
                            // The probe above proved `o` is a live handle.
                            memo_objs[memo_len] = o.0;
                            memo_shapes[memo_len] = self.heap.get(o).shape_id;
                            memo_len += 1;
                            self.env_memo_store(
                                head,
                                n.as_str(),
                                &memo_objs[..memo_len],
                                &memo_shapes[..memo_len],
                                slot,
                            );
                        }
                    }
                    return Ok(EnvGet::Value(v));
                }
                EnvChainProbe::AbsentRecord => {
                    if memo_ok && memo_len < ENV_MEMO_CHAIN {
                        memo_objs[memo_len] = o.0;
                        memo_shapes[memo_len] = self.heap.get(o).shape_id;
                        memo_len += 1;
                    } else {
                        memo_ok = false;
                    }
                    None
                }
                EnvChainProbe::Other => {
                    memo_ok = false;
                    None
                }
            };
            if let Some(with_val) = with_val {
                if let (Some(m), Some(dst)) = (module, dst) {
                    // Resumable context: `@@unscopables` may be an accessor.
                    let pending = WithUnscopablesPending {
                        with_val: with_val.clone(),
                        name: name.clone(),
                        outer: self.outer_of(o)?,
                        stage: WithStage::Has,
                    };
                    match self.with_binding_step(m, pending, true)? {
                        WithBinding::Bound(v) => return Ok(EnvGet::Value(v)),
                        WithBinding::Blocked => {}
                        // `read_value` is set here, so presence-only is
                        // unreachable: refuse rather than guess. Prefixed so a
                        // future reachability change is a catchable TypeError
                        // rather than a host exit.
                        WithBinding::Allowed => {
                            return Err(
                                "TypeError: internal with-statement lookup is incomplete".into()
                            )
                        }
                        WithBinding::Pushed => return Ok(EnvGet::Pushed),
                    }
                } else if self.with_has_prop(&with_val, &name)? {
                    if let Some(m) = module {
                        match self.vm_get_prop_or_accessor(with_val.clone(), name.clone())? {
                            crate::vm::ops_classes::PropOutcome::Value(v) => {
                                return Ok(EnvGet::Value(v))
                            }
                            crate::vm::ops_classes::PropOutcome::Getter(f, recv) => {
                                self.prepare_call(m, f, recv, None, Vec::new())?;
                                return Ok(EnvGet::Pushed);
                            }
                        }
                    } else {
                        let v = self.vm_get_prop(with_val, name.clone())?;
                        return Ok(EnvGet::Value(v));
                    }
                }
                env = self.outer_of(o)?;
                continue;
            }
            // [[HasBinding]] on a global Object Environment Record must
            // recognize an own accessor descriptor. Its GetValue can execute
            // arbitrary guest JS, so the real getter runs through the normal
            // resumable VM continuation. The former raw vm_get_prop treated
            // the «get» slot as missing and raised ReferenceError before
            // invoking user code (compound-assignment PutValue tests).
            if let Value::String(n)=&name {
                if self.global_env.as_ref()==Some(&Value::Object(o)) &&
                    self.property_attrs.contains_key(&crate::vm::fast_hash::attr_key(o.0,n)) {
                    let (has_data,has_accessors)={
                        let obj=heap_get(&self.heap,o)?;
                        let sh=self.heap.get_shape(obj.shape_id)
                            .ok_or("missing global environment shape")?;
                        let data=crate::vm::ops_objects::cached_own_field_slot(&self.heap,sh,n).is_some();
                        // The two `format!("«get»{n}")` / `format!("«set»{n}")`
                        // marker Strings this used to build allocated on every
                        // environment hop that reached the global record; the
                        // helper assembles the same keys in a stack buffer.
                        let accessors=crate::vm::ops_objects::shape_has_accessor_marker(&self.heap,sh,n);
                        (data,accessors)
                    };
                    if !has_data && has_accessors {
                        if let Some(m)=module {
                            match self.vm_get_prop_or_accessor(Value::Object(o),name.clone())? {
                                crate::vm::ops_classes::PropOutcome::Value(v)=>return Ok(EnvGet::Value(v)),
                                crate::vm::ops_classes::PropOutcome::Getter(f,recv)=>{
                                    self.prepare_call(m,f,recv,None,Vec::new())?;
                                    return Ok(EnvGet::Pushed);
                                }
                            }
                        }
                        // Non-resumable compiler lookup cannot invoke a guest
                        // getter. Never execute it synchronously or guess a
                        // value; the caller must choose GetEnvStrict.
                        return Err("TypeError: global accessor binding requires a continuation".into());
                    }
                }
            }
            let v = if linked_modules {
                if let Value::String(n)=&name {
                    let marker=Value::String(format!("«import»{n}").into());
                    if self.env_owns_slot(o,&marker){
                        let alias=self.vm_get_prop(Value::Object(o),marker)?;
                        let Value::Object(a)=alias else{return Err("TypeError: internal import alias is invalid".into());};
                        let h=heap_get(&self.heap,a)?;
                        let [target,Value::String(binding)]=h.fields.as_slice()
                        else{return Err("TypeError: internal import binding record is invalid".into());};
                        let target=target.clone();let key=Value::String(binding.clone().into());
                        if !matches!(&target,Value::Object(t) if self.env_owns_slot(*t,&key)){
                            return Err("ReferenceError: missing module export binding".into());
                        }
                        // Resolve only the target's OWN declaration slot,
                        // never an outer/global fallback.
                        self.vm_get_prop(target,key)?
                    }else{self.vm_get_prop_ref(&Value::Object(o),&name)?}
                }else{self.vm_get_prop_ref(&Value::Object(o),&name)?}
            }else{self.env_plain_hop_read(o,&name)?};
            if matches!(v, Value::TdzSentinel) {
                // The slot exists but holds the TDZ sentinel: an
                // uninitialized `let`/`const` binding (env objects never
                // hold array holes, so the sentinel here is always a TDZ
                // marker). Reading it is a ReferenceError abrupt
                // completion (ES GetValue on an uninitialized lexical
                // binding), never a value — leaking the sentinel would let
                // it reach user code as a bogus value.
                let label = match &name {
                    Value::String(s) => s.clone(),
                    other => crate::vm::helpers::render(other).into(),
                };
                return Err(format!(
                    "ReferenceError: Cannot access '{label}' before initialization"
                ));
            }
            // A slot that EXISTS is a binding even when it holds
            // `undefined`: the global `undefined` binding (seeded by
            // `init_standard_builtins`) and any `var x;` captured by a
            // closure both live in an env object with that value. Reading
            // the value as "not found" made those reads raise
            // ReferenceError (every test262 harness program reads
            // `undefined`). Only a genuine miss continues the walk.
            if !matches!(v, Value::Undefined) || self.env_owns_slot(o, &name) {
                return Ok(EnvGet::Value(v));
            }
            env = self.outer_of(o)?;
        }
        match env {
            Some(other) => Err(format!(
                "TypeError: internal closure environment is not an object (got {})",
                crate::vm::helpers::render(&other)
            )),
            None => {
                // Builtin globals live behind the env object: a name no env
                // carries falls back to the builtin value (a declared
                // `var String = ...` shadows it, because the env wins first).
                if let Value::String(n) = &name {
                    // The real, mutable Atomics global is an object; it cannot
                    // be represented by the legacy callable-builtin fallback.
                    // Some Script lexical records do not link the physical
                    // global object. Read its canonical own property instead,
                    // respecting overrides and deletions. Foreign realms must
                    // use their own global record, never the primary realm.
                    if n == "Atomics" && self.vm_current_guest_realm() == 0 {
                        if let Some(Value::Object(global)) = self.global_env.clone() {
                            if self.env_owns_slot(global, &name) {
                                return Ok(EnvGet::Value(self.vm_get_prop(
                                    Value::Object(global), name.clone())?));
                            }
                        }
                    }
                    if let Some(b) = crate::vm::helpers::builtin_global(n) {
                        return Ok(EnvGet::Value(b));
                    }
                }
                Ok(EnvGet::NotFound)
            }
        }
    }

    /// `get_env rd, rname`: read a binding from the frame's closure env,
    /// walking the `«outer»` chain (class envs, captured-local envs and
    /// `with`-wrappers link to their enclosing env there) before falling
    /// back to builtin globals. With-aware: a `with`-object in the chain is
    /// consulted with HasProperty semantics (plain read — no accessor
    /// dispatch on this non-pushing path).
    pub fn vm_get_env(&mut self, name: Value) -> Result<Value, String> {
        // Compiler-owned async-iteration helpers. These names cannot be
        // source identifiers and do not consult guest environment bindings.
        if let Value::String(key) = &name {
            match key.as_str() {
                "«asyncIterator-symbol»" => return Ok(Value::Symbol(crate::runtime::symbol::well_known_symbol("asyncIterator").unwrap())),
                "«require-iterator-object»" | "«async-from-sync-value»" | "«with-allows-binding»" | "«super-get»" | "«super-set»" | "«await-using-bind»" | "«await-using-fallback»" | "«await-using-invoke»" | "«await-using-merge»" => return Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:key.to_string()}),
                "«async-close-kind»" | "«async-close-target»" => return Ok(self.async_close_context(key)),
                _ => {}
            }
        }
        // The lowering of an unshadowed `new TypeError(...)` uses a
        // compiler-private constructor marker.  That marker is not a guest
        // identifier, so ordinary environment lookup cannot find the home
        // realm constructor.  In foreign guest frames, resolve Error-family
        // markers to their home native constructor instead of the primary
        // realm's builtin fallback.  Error call/construct are equivalent.
        if let Value::String(s)=&name {
            if let Some(base)=s.strip_prefix("«new:").and_then(|v|v.strip_suffix('»')) {
                let home=self.vm_current_guest_realm();
                if home!=0 && crate::vm::helpers::is_error_ctor(base){
                    return Ok(Value::BuiltinMethod{
                        receiver:Box::new(Value::Null),
                        method:crate::vm::realms::realm_builtin_name(home,base),
                    });
                }
            }
        }
        // Pure compiler sentinel, handled before ordinary guest env lookup.
        // Preserve the current dynamic-import/super resolution logic.
        if matches!(&name,Value::String(s) if s=="«template.ToString»"){
            return Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateToString".into()});
        }
        if matches!(&name,Value::String(s) if s=="«template.GetObject»"){
            return Ok(Value::BuiltinMethod{receiver:Box::new(Value::Null),method:"TemplateGetObject".into()});
        }
        // Compiler-only lexical meta-property. Resolve before ordinary
        // with/property lookup: new.target cannot be shadowed by a property.
        if matches!(&name, Value::String(s) if s == "«new.target»") {
            return self.vm_get_new_target();
        }
        // A derived constructor's lexical `«this»` slot carries the TDZ
        // sentinel until `super()` completes (see `vm_get_this`): a nested
        // arrow reading it before then reports the constructor rule rather
        // than the generic lexical-TDZ wording node also uses.
        let lexical_this = matches!(&name, Value::String(s) if s == "«this»");
        match self.env_lookup(None, name, false) {
            Ok(EnvGet::Value(v)) => Ok(v),
            // unreachable: module=None never pushes
            Ok(EnvGet::Pushed) => Ok(Value::Undefined),
            Ok(EnvGet::NotFound) => Ok(Value::Undefined),
            Err(e) => Err(if lexical_this && e.starts_with(LEXICAL_TDZ_ERROR) {
                THIS_TDZ_ERROR.to_string()
            } else {
                e
            }),
        }
    }

    /// Resolve the constructor target for the current ordinary function,
    /// or the captured target for an arrow. No opcode or frame ABI changes:
    /// ordinary constructor frames already retain their target and super
    /// frames retain the call-chain relationship.
    pub(crate) fn vm_eval_new_target(&self) -> Result<Option<Value>, String> {
        let frame = self.frames.last().ok_or("empty frame stack")?;
        let name = self.module.as_ref().and_then(|m|m.functions.get(frame.func as usize)).map(|f|f.name.as_str()).unwrap_or("");
        if matches!(crate::vm::helpers::display_fn_name(name), "<main>" | "«module-body»") { return Ok(None); }
        if crate::vm::helpers::display_fn_name(name) == "«eval-body»" { return Ok(frame.new_target_override.clone()); }
        if crate::vm::helpers::has_arrow_marker(name) {
            let mut env = frame.env.clone();
            for _ in 0..256 {
                let Some(Value::Object(o)) = env else { break; };
                let h = heap_get(&self.heap,o)?;
                if let Some(i) = self.heap.get_shape(h.shape_id).and_then(|s|s.field_names.iter().position(|n|n=="«new.target»")) {
                    return Ok(h.fields.get(i).cloned());
                }
                env = self.outer_of(o)?;
            }
            return Ok(None);
        }
        self.vm_get_new_target().map(Some)
    }

    fn vm_get_new_target(&self) -> Result<Value, String> {
        let frame = self.frames.last().ok_or("empty frame stack")?;
        if let Some(v) = &frame.new_target_override { return Ok(v.clone()); }
        let is_arrow = self.module.as_ref()
            .and_then(|m| m.functions.get(frame.func as usize))
            .is_some_and(|f| crate::vm::helpers::has_arrow_marker(&f.name));
        if is_arrow {
            let mut env = frame.env.clone();
            for _ in 0..256 {
                let Some(Value::Object(o)) = env else { break; };
                let h = heap_get(&self.heap, o)?;
                if let Some(i) = self.heap.get_shape(h.shape_id)
                    .and_then(|shape| shape.field_names.iter().position(|n| n == "«new.target»"))
                {
                    return h.fields.get(i).cloned().ok_or("new.target binding slot missing".into());
                }
                env = self.outer_of(o)?;
            }
            return Ok(Value::Undefined);
        }
        for f in self.frames.iter().rev() {
            if f.is_super_ctor_call {
                continue;
            }
            return Ok(if f.ctor_this.is_some() {
                f.new_target_override.clone().or_else(|| f.ctor_class.clone()).or_else(|| f.self_closure.clone()).unwrap_or(Value::Undefined)
            } else {
                Value::Undefined
            });
        }
        Ok(Value::Undefined)
    }

    /// `get_env`/`get_env_strict` with accessor dispatch on `with`-objects:
    /// returns `Pushed` when a getter frame was pushed (the op's dst is
    /// written on its return). `strict` selects ReferenceError vs undefined
    /// for names no env carries (handled by the caller via `NotFound`).
    /// Dynamic-scope-aware env lookup for `GetEnvStrict`. `dst` is the
    /// instruction's destination register: it is carried on the pending
    /// `@@unscopables` stack when a with-object's unscopables map is an
    /// accessor, so the resumed check can complete this lookup.
    pub fn vm_get_env_dyn(
        &mut self,
        module: &BytecodeModule,
        dst: crate::vm::opcodes::Reg,
        name: Value,
        strict: bool,
    ) -> Result<EnvGet, String> {
        let env = self.env_head()?;
        self.env_lookup_from(Some(module), Some(dst), name, strict, env)
    }

    /// `set_env rname, rs`: write a binding into the env that already holds
    /// it (walking the `«outer»` chain; a `with`-wrapper in the chain is
    /// consulted with HasProperty semantics and its setters fire); when no
    /// env holds it, write to the outermost env (the global env) so the
    /// binding becomes global. Writing a TDZ-sentinel binding returns the
    /// `«tdz-write»` marker, which the handler unwinds as ReferenceError.
    pub fn vm_set_env(
        &mut self,
        module: &BytecodeModule,
        name: Value,
        val: Value,
    ) -> Result<EnvSet, String> {
        self.vm_set_env_checked(module, name, val, false)
    }

    /// Resolve the variable environment for sloppy EvalDeclarationInstantiation.
    /// Lexical records may intervene, but the first function variable record
    /// (or global record) is the declaration target, never an outer function.
    fn eval_var_environment(&mut self, names: &[String]) -> Result<ObjectRef, String> {
        let mut env = self.env_head()?;
        let mut target = None;
        for _ in 0..256 {
            let Some(Value::Object(o)) = env else { break; };
            if self.with_slot(o)?.is_none() {
                for n in names {
                    if self.env_owns_slot(o, &Value::String(format!("«lex»{n}").into())) {
                        return Err("SyntaxError: eval var conflicts with lexical declaration".into());
                    }
                }
            }
            target = Some(o);
            if self.env_owns_slot(o, &Value::String("«var-env»".into())) { return Ok(o); }
            env = self.outer_of(o)?;
        }
        target.ok_or_else(|| "missing eval variable environment".into())
    }

    /// Strict dynamic assignment must resolve an existing binding. Ordinary
    /// declaration initialization retains the existing SetEnv behavior.
    pub(crate) fn vm_set_env_checked(
        &mut self, module: &BytecodeModule, name: Value, val: Value, require_binding: bool,
    ) -> Result<EnvSet, String> {
        // A write to an immutable binding (`const` / class): the lowerer marks
        // the name with `«cw»` and never performs the real write, so the VM
        // turns it into the spec's TypeError (ES PutValue on an immutable
        // binding — node: "Assignment to constant variable."). Checked before
        // any env walk, so a `with`-object property of the same name (which
        // the lowerer handles on its own path) is never reached here.
        if let Value::String(s) = &name {
            if s=="«module-instantiated»" {
                self.module_instantiation_boundary()?;
                return Ok(EnvSet::Done);
            }
            if s=="«publish-module-env»" {
                self.publish_module_env(val)?;
                return Ok(EnvSet::Done);
            }
            if let Some(payload)=s.strip_prefix("«global-script-lex»"){
                let (names,immutable):(Vec<String>,Vec<String>)=
                    serde_json::from_str(payload)
                    .or_else(|_|serde_json::from_str::<Vec<String>>(payload).map(|n|(n,Vec::new())))
                    .map_err(|_|"invalid global lexical declaration metadata")?;
                let Some(Value::Object(lex))=self.env_head()? else {
                    return Err("TypeError: internal Script global environment is missing".into());
                };
                let Some(Value::Object(global))=self.outer_of(lex)? else {
                    return Err("TypeError: internal Script object environment is missing".into());
                };
                // Declarative bindings are NOT own properties of globalThis.
                // Preflight every declaration before touching either record.
                for name in &names{
                    if self.env_owns_slot(lex,&Value::String(format!("«lex»{name}").into()))
                        || self.env_owns_slot(lex,&Value::String(name.clone().into())){
                        return Err(format!("SyntaxError: Identifier '{name}' has already been declared"));
                    }
                    if self.env_owns_slot(global,&Value::String(name.clone().into()))
                        && self.property_attrs.get(&crate::vm::fast_hash::attr_key(global.0, &name)).is_some_and(|a|!a.2){
                        return Err(format!("SyntaxError: Identifier '{name}' conflicts with global property"));
                    }
                }
                for name in names{
                    let marker=Value::String(format!("«lex»{name}").into());
                    if !self.vm_set_prop(Value::Object(lex),marker,Value::Bool(true))?{
                        return Err("TypeError: cannot create global lexical metadata".into());
                    }
                    let key=Value::String(name.clone().into());
                    if !self.vm_set_prop(Value::Object(lex),key,Value::TdzSentinel)?{
                        return Err("TypeError: cannot create global lexical binding".into());
                    }
                    if immutable.contains(&name){
                        let marker=Value::String(format!("«const»{name}").into());
                        if !self.vm_set_prop(Value::Object(lex),marker,Value::Bool(true))?{
                            return Err("TypeError: cannot register immutable global lexical".into());
                        }
                    }
                    self.property_attrs.insert((lex.0,name),(true,false,false));
                }
                return Ok(EnvSet::Done);
            }
            if let Some(payload)=s.strip_prefix("«script-vars-bulk»") {
                let names:Vec<String>=serde_json::from_str(payload)
                    .map_err(|e|format!("invalid Script var declaration metadata: {e}"))?;
                let Some(Value::Object(global))=self.global_env.clone() else{
                    return Err("TypeError: internal Script global environment is missing".into());
                };
                let (old_name,mut fields,mut types,flags,kind,existing)={
                    let h=heap_get(&self.heap,global)?;
                    let sh=self.heap.get_shape(h.shape_id)
                        .ok_or("missing Script global shape")?;
                    (sh.name.clone(),sh.field_names.clone(),sh.field_types.clone(),
                     crate::vm::helpers::obj_flags(&self.heap,global)?,sh.elem_kind,
                     sh.field_names.iter().cloned().collect::<std::collections::HashSet<_>>())
                };
                let mut missing=Vec::new();
                let mut new_values=Vec::new();
                for n in names {
                    if existing.contains(&n){continue;}
                    // CreateGlobalVarBinding initializes ONLY missing OWN
                    // global bindings with undefined. It must not invoke
                    // inherited getters or read another binding's value.
                    // Existing own global properties were filtered above and
                    // keep their original values and descriptors untouched.
                    new_values.push(Value::Undefined);
                    fields.push(n.clone());
                    types.push(crate::vm::helpers::dynamic_field_type());
                    missing.push(n);
                }
                if !missing.is_empty(){
                    if !crate::runtime::object::is_extensible(heap_get(&self.heap,global)?) {
                        return Err("TypeError: cannot declare Script vars on non-extensible global".into());
                    }
                    let new_id=self.heap.create_shape(old_name,fields,types,flags,kind);
                    let h=heap_get_mut(&mut self.heap,global)?;
                    h.shape_id=new_id;
                    h.fields.extend(new_values);
                    for n in missing {
                        self.property_attrs.insert((global.0,n),(true,true,false));
                    }
                }
                return Ok(EnvSet::Done);
            }
            if let Some(real) = s.strip_prefix("«script-var»") {
                let Some(Value::Object(o)) = self.global_env.clone()
            else { return Err("TypeError: internal script global environment is missing".into()); };
                let key = Value::String(real.to_owned().into());
                if !self.env_owns_slot(o, &key) {
                    if !self.vm_set_prop(Value::Object(o), key, val)? { return Err("TypeError: cannot declare script variable".into()); }
                    self.property_attrs.insert((o.0, real.to_owned()), (true, true, false));
                }
                return Ok(EnvSet::Done);
            }
            if let Some(payload) = s.strip_prefix("«eval-vars»") {
                // Accept old cached declaration lists as well as the new
                // list containing function names for descriptor preflight.
                let (names, functions): (Vec<String>, Vec<String>) = serde_json::from_str(payload)
                    .or_else(|_| serde_json::from_str::<Vec<String>>(payload).map(|n|(n,Vec::new())))
                    .map_err(|_| "invalid eval declaration metadata")?;
                let o = self.eval_var_environment(&names)?;
                let global = self.global_env.as_ref() == Some(&Value::Object(o));
                if global {
                    // CanDeclareGlobalFunction/Var: check every declaration
                    // before any property is created or replaced.
                    let extensible = crate::runtime::object::is_extensible(heap_get(&self.heap,o)?);
                    for n in &names {
                        let desc = self.vm_object_get_own_property_descriptor(Value::Object(o), Value::String(n.clone().into()))?;
                        let missing = matches!(desc, Value::Undefined);
                        let allowed = if missing { extensible } else if functions.contains(n) {
                            let configurable = self.vm_get_prop(desc.clone(),Value::String("configurable".into()))?;
                            let writable = self.vm_get_prop(desc.clone(),Value::String("writable".into()))?;
                            let enumerable = self.vm_get_prop(desc,Value::String("enumerable".into()))?;
                            matches!(configurable,Value::Bool(true)) || (matches!(writable,Value::Bool(true)) && matches!(enumerable,Value::Bool(true)))
                        } else { true };
                        if !allowed { return Err("TypeError: cannot declare global eval binding".into()); }
                    }
                }
                for n in names {
                    let key = Value::String(n.clone().into());
                    if global {
                        let desc = self.vm_object_get_own_property_descriptor(Value::Object(o),key.clone())?;
                        if matches!(desc,Value::Undefined) {
                            let d = crate::runtime::object::PropertyDesc { value:Some(Value::Undefined),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default() };
                            if self.vm_apply_normalized_descriptor(o,&n,&d)? != Some(true) { return Err("TypeError: cannot create eval global binding".into()); }
                        }
                    } else if !self.env_owns_slot(o, &key) {
                        if !self.vm_set_prop(Value::Object(o), key, Value::Undefined)? {
                            return Err("TypeError: cannot create eval variable binding".into());
                        }
                        // Only newly created eval bindings are deletable.
                        // Ordinary parameter/captured-var slots retain their
                        // original non-deletable environment semantics.
                        self.property_attrs.insert((o.0, n), (true, true, true));
                    }
                }
                return Ok(EnvSet::Done);
            }
            if let Some(real) = s.strip_prefix("«eval-block-fn»") {
                // Annex B declaration-time update, not a global function
                // declaration. An existing configurable non-enumerable
                // global data property must STAY non-enumerable: ordinary
                // SetMutableBinding changes its value, not attributes.
                let o = self.eval_var_environment(&[real.to_owned()])?;
                let _ = self.vm_set_prop(Value::Object(o), Value::String(real.to_owned().into()), val)?;
                return Ok(EnvSet::Done);
            }
            if let Some(real) = s.strip_prefix("«eval-fn»") {
                let o = self.eval_var_environment(&[real.to_owned()])?;
                if self.global_env.as_ref() == Some(&Value::Object(o)) {
                    let desc = self.vm_object_get_own_property_descriptor(Value::Object(o), Value::String(real.into()))?;
                    let configurable = matches!(desc,Value::Undefined) || matches!(self.vm_get_prop(desc,Value::String("configurable".into()))?,Value::Bool(true));
                    let d = if configurable { crate::runtime::object::PropertyDesc { value:Some(val),writable:Some(true),enumerable:Some(true),configurable:Some(true),..Default::default() } }
                        else { crate::runtime::object::PropertyDesc { value:Some(val),..Default::default() } };
                    if self.vm_apply_normalized_descriptor(o,real,&d)? != Some(true) { return Err("TypeError: cannot initialize eval global function".into()); }
                } else if !self.vm_set_prop(Value::Object(o), Value::String(real.to_owned().into()), val)? {
                    return Err("TypeError: cannot initialize eval function binding".into());
                }
                return Ok(EnvSet::Done);
            }
            if let Some(real) = s.strip_prefix("«cw»") {
                return Err(format!("«const-write»{real}"));
            }
        }
        // A write to a named function expression's own name: that binding is
        // immutable (ES CreateImmutableBinding in funcEnv), so strict code
        // throws the same TypeError as a `const` write while sloppy code
        // silently ignores it (node). The lowerer marks the name `«fnro»` and
        // never performs the real write. Checked before any env walk, so a
        // `with`-object property of the same name is never reached here.
        if let Value::String(s) = &name {
            if let Some(real) = s.strip_prefix("«fnro»") {
                return if self.cur_strict() {
                    Err(format!("«const-write»{real}"))
                } else {
                    Ok(EnvSet::Done)
                };
            }
        }
        self.vm_set_env_walk(module, name, val, require_binding, self.env_head()?)
    }

    /// The env-chain walk of `vm_set_env_checked`, starting at `env`.
    /// Split out of the caller so a `with`-object whose HasBinding decision
    /// parked (an `@@unscopables` / per-name-flag accessor, or a Proxy
    /// `has` trap) can resume the walk outward from that wrapper's
    /// `«outer»` — exactly where the synchronous path would have continued.
    fn vm_set_env_walk(
        &mut self,
        module: &BytecodeModule,
        name: Value,
        val: Value,
        require_binding: bool,
        env: Option<Value>,
    ) -> Result<EnvSet, String> {
        let mut env = env;
        let mut outermost: Option<Value> = None;
        let mut hops = 0usize;
        while let Some(Value::Object(o)) = env {
            hops += 1;
            if hops > 256 {
                break;
            }
            // On a proven compiler-owned lexical record, take the guarded
            // direct write BEFORE probing for a with-wrapper. The direct
            // helper explicitly rejects any `«with»` own marker and keeps
            // TDZ, immutable binding, and descriptor ordering unchanged.
            if !self.has_linked_module_envs() {
                if let Value::String(ns) = &name {
                    if let Some(r) = self.env_plain_bind(o, ns, &val) {
                        return r;
                    }
                }
            }
            if let Some(with_val) = self.with_slot(o)? {
                // PutValue on a with-environment: HasBinding (HasProperty,
                // then `@@unscopables`) decides whether this with-object
                // receives the write. Both steps can run guest accessors,
                // so the decision is made in the resumable
                // `with_binding_step` — the same machinery the read path
                // uses — and a parked decision resumes the walk outward
                // from this wrapper's `«outer»`.
                let pending = WithUnscopablesPending {
                    with_val: with_val.clone(),
                    name: name.clone(),
                    outer: self.outer_of(o)?,
                    stage: WithStage::Has,
                };
                match self.with_binding_step(module, pending, false)? {
                    WithBinding::Allowed | WithBinding::Bound(_) => {
                        // The store itself may be a guest call (a Proxy `set`
                        // trap, or a setter), so it parks at
                        // `WithStage::Write` and the resume reads the value
                        // back out of the parked `SetEnvStrict`'s `src`.
                        match self.with_write_store(module, &with_val, name, val)? {
                            SetStep::Done => return Ok(EnvSet::Done),
                            SetStep::Pushed => return Ok(EnvSet::PendingWith),
                        }
                    }
                    // Not bound here: keep walking outward.
                    WithBinding::Blocked => {}
                    // An accessor is running; the write is parked.
                    WithBinding::Pushed => return Ok(EnvSet::PendingWith),
                }
                outermost = Some(Value::Object(o));
                env = self.outer_of(o)?;
                continue;
            }
            // Own-field probe for this hop. A linear rescan of the record's
            // field names made every write that MISSES at this hop cost
            // O(fields): a nested closure writing an outer binding walks each
            // intermediate activation record, so a 2000-name intermediate
            // record paid 2000 string compares per write per hop (measured
            // 2.71 s vs 0.16 s for 300 k writes through a 2000- vs 2-name
            // record). `cached_own_field_slot` is the same exact-name probe the
            // rest of the env paths already use (`env_plain_bind`,
            // `env_owns_slot_str`, `env_own_field`): a hash-gated scan for
            // narrow shapes and a TLS-cached index for wide ones, so the answer
            // is identical and the cost is O(1) amortized.
            let has = {
                let h = heap_get(&self.heap, o)?;
                match &name {
                    Value::String(n) => self
                        .heap
                        .get_shape(h.shape_id)
                        .and_then(|s| {
                            crate::vm::ops_objects::cached_own_field_slot(
                                &self.heap,
                                s,
                                n.as_str(),
                            )
                        })
                        .is_some(),
                    _ => false,
                }
            };
            if has {
                return self.set_binding_in_env(o, name, val);
            }
            outermost = Some(Value::Object(o));
            env = self.outer_of(o)?;
        }
        if require_binding {
            if let Value::String(n) = &name {
                if crate::vm::helpers::builtin_global(n).is_none() {
                    return Err(format!("ReferenceError: {n} is not defined"));
                }
            }
        }
        match outermost.or(env) {
            Some(Value::Object(o)) => {
                self.vm_set_prop(Value::Object(o), name, val).map(|_| ())?;
                Ok(EnvSet::Done)
            }
            Some(other) => Err(format!(
                "TypeError: internal closure environment is not an object (got {})",
                crate::vm::helpers::render(&other)
            )),
            None => Err(format!(
                "ReferenceError: {} is not defined",
                crate::vm::helpers::render(&name)
            )),
        }
    }

    /// SetMutableBinding on the environment object `o`, which must already
    /// own the binding. This is the tail of the `vm_set_env_checked` walk,
    /// factored out so `vm_set_env_ref` can perform the very same checks on
    /// an environment that was resolved EARLIER (a materialised Reference).
    fn set_binding_in_env(
        &mut self,
        o: ObjectRef,
        name: Value,
        val: Value,
    ) -> Result<EnvSet, String> {
        // A materialised strict global reference still points at its
        // original Object Environment Record after a getter has deleted the
        // property. SetMutableBinding must NOT recreate a strict binding:
        // HasProperty now fails and PutValue raises ReferenceError. Sloppy
        // writes are allowed to recreate the ordinary own property.
        if self.cur_strict() && self.global_env.as_ref()==Some(&Value::Object(o))
            && !self.env_owns_slot(o,&name) {
            let label=match &name { Value::String(s)=>s.clone(), other=>crate::vm::helpers::render(other).into() };
            return Err(format!("ReferenceError: {label} is not defined"));
        }
        // TDZ guard FIRST: writing an uninitialized let/const binding is a
        // ReferenceError (ECMAScript PutValue on a lexical binding), and an
        // uninitialized binding is never an "assignment to constant" — the
        // spec's abrupt completion for it names the binding, not the
        // immutability. The marker carries the binding's name so the handler
        // emits node's exact message ("Cannot access 'x' before
        // initialization"), exactly as `vm_get_env` does for a read.
        let old = self.vm_get_prop(Value::Object(o), name.clone())?;
        if matches!(old, Value::TdzSentinel) {
            let label = match &name {
                Value::String(s) => s.clone(),
                other => crate::vm::helpers::render(other).into(),
            };
            return Err(format!("«tdz-write»{label}"));
        }
        // A global const/class is immutable even in sloppy Script
        // code. Unlike named function-expression self names, writing
        // it always throws, regardless of the caller's strictness.
        if let Value::String(n)=&name {
            if self.env_owns_prefixed_slot(o,CONST_MARKER_PREFIX,n.as_str()){
                return Err(format!("«const-write»{n}"));
            }
        }
        // An immutable binding: the env object carries a companion
        // `«fnro»<name>` marker slot next to the binding itself (a
        // named function expression's own name, ES funcEnv). Strict
        // code throws the same TypeError as a `const` write; sloppy
        // code silently ignores it (node).
        //
        // The marker is a compiler-private `«`-prefixed own field, so the
        // question is answered from the shape's own slot index in O(1) instead
        // of scanning every field name of the record — which on the global
        // lexical record means every `var` ever declared (measured: the scan
        // was 97.6 % of this function's self time and the whole slope of a
        // global write in the field count).
        let immutable = match &name {
            Value::String(n) => {
                if bind_marker_legacy() {
                    let marker = format!("«fnro»{n}");
                    let h = heap_get(&self.heap, o)?;
                    self.heap
                        .get_shape(h.shape_id)
                        .map(|s| s.field_names.iter().any(|f| f == &marker))
                        .unwrap_or(false)
                } else {
                    let h = heap_get(&self.heap, o)?;
                    self.heap
                        .get_shape(h.shape_id)
                        .map(|s| {
                            shape_marker_field_slot(s, FNRO_MARKER_PREFIX, n.as_str()).is_some()
                        })
                        .unwrap_or(false)
                }
            }
            _ => false,
        };
        if immutable {
            let real = match &name {
                Value::String(n) => n.clone(),
                _ => String::new().into(),
            };
            return if self.cur_strict() {
                Err(format!("«const-write»{real}"))
            } else {
                Ok(EnvSet::Done)
            };
        }
        self.vm_set_prop(Value::Object(o), name, val).map(|_| ())?;
        Ok(EnvSet::Done)
    }

    /// `get_env_ref rd, rname` — the environment OBJECT that owns the binding
    /// `rname`, or `undefined` when no environment in the frame's chain owns
    /// it. `with` wrappers are skipped: they never carry a plain binding slot
    /// (the with-object's properties live on the with-object, and the lowering
    /// resolves a name a `with` binds on its own with-path), so a walk that
    /// meets one continues outward — which is exactly where PutValue on a
    /// with-environment writes when the with-object does not bind the name.
    pub fn vm_env_ref(&mut self, name: Value) -> Result<Value, String> {
        let mut env = self.env_head()?;
        let mut hops = 0usize;
        while let Some(Value::Object(o)) = env {
            hops += 1;
            if hops > 256 {
                break; // cycle guard, mirrors env_lookup_from
            }
            if self.env_owns_slot(o, &name) {
                return Ok(Value::Object(o));
            }
            env = self.outer_of(o)?;
        }
        Ok(Value::Undefined)
    }

    /// `set_env_ref renv, rname, rs` — SetMutableBinding on the environment
    /// object `renv` (the one `get_env_ref` materialised for this reference).
    /// A non-object `renv` means no environment owned the name when the
    /// reference was created, so the write falls back to the ordinary
    /// env-chain walk — byte-for-byte the `set_env` behaviour, which is what
    /// creates a sloppy implicit global.
    pub fn vm_set_env_ref(
        &mut self,
        module: &BytecodeModule,
        env: Value,
        name: Value,
        val: Value,
    ) -> Result<EnvSet, String> {
        match env {
            Value::Object(o) => self.set_binding_in_env(o, name, val),
            _ => self.vm_set_env_checked(module, name, val, false),
        }
    }

    /// `push_with_env ro`: build the `with`-environment wrapper (a fresh
    /// object whose `«with»` slot holds the with-object and whose `«outer»`
    /// links the current env), save the current env on the frame's env
    /// stack, and make the wrapper the frame's current env. The with-object
    /// itself is stored as-is (primitives are looked up directly).
    pub fn vm_push_with_env(&mut self, obj: Value) -> Result<(), String> {
        let shape = self.object_shape();
        let w = self.heap.allocate(shape, 0);
        self.shape_transition_add(w, "«with»", obj)?;
        let outer = self.env_head()?.unwrap_or(Value::Null);
        self.shape_transition_add(w, "«outer»", outer)?;
        let f = self.frames.last_mut().ok_or("empty frame stack")?;
        f.env_stack.push(f.env.clone());
        f.env = Some(Value::Object(w));
        Ok(())
    }

    /// `pop_env`: restore the env saved by the matching `push_with_env`.
    pub fn vm_pop_env(&mut self) -> Result<(), String> {
        let f = self.frames.last_mut().ok_or("empty frame stack")?;
        if let Some(saved) = f.env_stack.pop() {
            f.env = saved;
        }
        Ok(())
    }

    /// `dyn_delete rname`: `delete <identifier>` inside a `with` body. A
    /// `with`-object in the chain that has the property gets it deleted
    /// (result = DelProp's Bool); a declared binding elsewhere in the chain
    /// -> false (non-configurable); builtin globals -> true except the
    /// non-configurable NaN/Infinity; otherwise NotFound (sloppy true).
    pub fn vm_dyn_delete(&mut self, name: Value) -> Result<EnvGet, String> {
        let env = self.env_head()?;
        self.vm_dyn_delete_from(name, env)
    }

    /// The walk of [`Self::vm_dyn_delete`] from an explicit environment
    /// (the resume path continues it from the wrapper's `«outer»` once the
    /// with-object it parked on turned out not to bind the name).
    ///
    /// A PROXY with-object is a guest-call consult: its `has` trap decides
    /// whether the walk stops here, and its `deleteProperty` trap is the
    /// delete itself. Both are dispatched and the site parks (stage `Has`,
    /// then `Delete`), so this returns `EnvGet::Pushed` instead of guessing.
    /// Every other with-object is answered synchronously, exactly as before.
    pub(crate) fn vm_dyn_delete_from(
        &mut self,
        name: Value,
        mut env: Option<Value>,
    ) -> Result<EnvGet, String> {
        let mut hops = 0usize;
        while let Some(Value::Object(o)) = env {
            hops += 1;
            if hops > 256 {
                break;
            }
            if let Some(with_val) = self.with_slot(o)? {
                if self.vm_is_proxy(&with_val) {
                    let module = match self.module.clone() {
                        Some(m) => m,
                        // No module means no bytecode for a trap to run in:
                        // refusing is the only answer that is never wrong.
                        None => {
                            return Err(
                                "TypeError: deleting a name through a Proxy with-object requires a module"
                                    .into(),
                            )
                        }
                    };
                    let pending = WithUnscopablesPending {
                        with_val: with_val.clone(),
                        name: name.clone(),
                        outer: self.outer_of(o)?,
                        stage: WithStage::Has,
                    };
                    match self.with_delete_binding_step(&module, pending)? {
                        // The binding lives on this with-object: `[[Delete]]`.
                        WithBinding::Bound(_) | WithBinding::Allowed => {
                            return Ok(match self
                                .with_delete_store(&module, &with_val, name)?
                            {
                                WithSettle::Done(Some(v)) => EnvGet::Value(v),
                                // A trap threw and control left the site.
                                WithSettle::Done(None) => EnvGet::Value(Value::Bool(true)),
                                WithSettle::Pushed => EnvGet::Pushed,
                                WithSettle::Blocked => EnvGet::Value(Value::Bool(false)),
                            })
                        }
                        // Parked on a `has` trap / `@@unscopables` consult; the
                        // resume settles the delete and walks outward.
                        WithBinding::Pushed => return Ok(EnvGet::Pushed),
                        WithBinding::Blocked => {
                            env = self.outer_of(o)?;
                            continue;
                        }
                    }
                }
                if self.with_has_prop(&with_val, &name)? {
                    let ok = self.vm_del_prop(with_val, name)?;
                    return Ok(EnvGet::Value(Value::Bool(ok)));
                }
                env = self.outer_of(o)?;
                continue;
            }
            // Own-field probe for this hop. A linear rescan of the record's
            // field names made every write that MISSES at this hop cost
            // O(fields): a nested closure writing an outer binding walks each
            // intermediate activation record, so a 2000-name intermediate
            // record paid 2000 string compares per write per hop (measured
            // 2.71 s vs 0.16 s for 300 k writes through a 2000- vs 2-name
            // record). `cached_own_field_slot` is the same exact-name probe the
            // rest of the env paths already use (`env_plain_bind`,
            // `env_owns_slot_str`, `env_own_field`): a hash-gated scan for
            // narrow shapes and a TLS-cached index for wide ones, so the answer
            // is identical and the cost is O(1) amortized.
            let has = {
                let h = heap_get(&self.heap, o)?;
                match &name {
                    Value::String(n) => self
                        .heap
                        .get_shape(h.shape_id)
                        .and_then(|s| {
                            crate::vm::ops_objects::cached_own_field_slot(
                                &self.heap,
                                s,
                                n.as_str(),
                            )
                        })
                        .is_some(),
                    _ => false,
                }
            };
            if has {
                if let Value::String(n) = &name {
                    let lexical = self.env_owns_slot(o, &Value::String(format!("«lex»{n}").into()));
                    let global = self.global_env.as_ref() == Some(&Value::Object(o));
                    let deletable = self.property_attrs.get(&crate::vm::fast_hash::attr_key(o.0, &n)).map(|a|a.2).unwrap_or(global);
                    if !lexical && deletable {
                        let ok = self.vm_del_prop(Value::Object(o), name)?;
                        return Ok(EnvGet::Value(Value::Bool(ok)));
                    }
                }
                return Ok(EnvGet::Value(Value::Bool(false)));
            }
            env = self.outer_of(o)?;
        }
        match env {
            Some(other) => Err(format!(
                "TypeError: internal closure environment is not an object (got {})",
                crate::vm::helpers::render(&other)
            )),
            None => {
                if let Value::String(n) = &name {
                    if crate::vm::helpers::builtin_global(n).is_some() {
                        // NaN/Infinity are non-configurable global properties.
                        let ok = !matches!(n.as_str(), "NaN" | "Infinity" | "undefined");
                        return Ok(EnvGet::Value(Value::Bool(ok)));
                    }
                }
                Ok(EnvGet::NotFound)
            }
        }
    }

    /// The callee text in node's `<callee> is not a function`.
    ///
    /// node builds this from the **source text** of the callee expression
    /// (`f()`, `o.a()`, `a[0]()`), which the register bytecode does not carry:
    /// a `Call`/`CallThis` operand is a register, not a source slice. The
    /// closest sound substitute is the callee's own ToString form — with a
    /// String **quoted**, which is exactly how node spells the common
    /// string-literal callee (`"s" is not a function`) and, unlike
    /// `helpers::render`'s bare `s`, cannot be mistaken for a variable name.
    /// An object/array callee keeps its rendered `[object Object]`; node prints
    /// that callee's source text, which is not recoverable here.
    fn callee_text(&self, v: &Value) -> String {
        match v {
            Value::String(s) => quote_callee_string(s.as_str()),
            Value::Utf16String(units) => {
                quote_callee_string(&String::from_utf16_lossy(units))
            }
            Value::Symbol(id) => self.symbol_text(*id),
            _ => crate::vm::helpers::render(v),
        }
    }

    /// Resolve a callee value to (fid, env) and push a call frame.
    /// `ctor_this`, when set (New), is the fresh `this` object used as the
    /// result when the constructor returns a non-object.
    pub fn prepare_call(
        &mut self,
        module: &BytecodeModule,
        callee: Value,
        this_val: Value,
        ctor_this: Option<Value>,
        args: Vec<Value>,
    ) -> Result<(), String> {
        self.prepare_call_full(module, callee, this_val, ctor_this, args, None, false)
    }

    /// Full call-frame push: also records all call arguments (for `RestArgs`)
    /// and, for class constructors, the class object + super-call marker.
    pub fn prepare_call_full(
        &mut self,
        module: &BytecodeModule,
        callee: Value,
        this_val: Value,
        ctor_this: Option<Value>,
        mut args: Vec<Value>,
        ctor_class: Option<Value>,
        is_super_ctor_call: bool,
    ) -> Result<(), String> {
        let (fid, env) = match &callee {
            Value::Closure { func: fid, .. } => (*fid, None),
            Value::Object(o) => {
                // ONE heap resolution and ONE shape fetch serve the closure
                // test, the fid slot, the captured environment and the
                // bound-function marker. The former code ran `is_closure`,
                // then `heap_get` on the very same object, then a THIRD header
                // probe plus a second shape fetch for the bound marker, and
                // built the corrupt-record diagnostic — `format!` plus
                // `render` — on every call, including the bound ones that
                // never read it.
                let (shape_flags, fid_slot, env_slot, bound_shape) = {
                    let h = match heap_get(&self.heap, *o) {
                        Ok(h) => h,
                        // An out-of-range handle is not callable; keep the
                        // exact original message rather than the range
                        // diagnostic.
                        Err(_) => return Err(format!(
                            "TypeError: {} is not a function",
                            self.callee_text(&callee)
                        )),
                    };
                    let shape = self.heap.get_shape(h.shape_id);
                    let flags = shape.map(|s| s.flags).unwrap_or(0);
                    let bound = shape.is_some_and(bound_marker_shape);
                    let fid = match h.fields.first() {
                        Some(Value::Int(i)) => Some(*i as usize),
                        Some(Value::Float(f)) => Some(*f as usize),
                        _ => None,
                    };
                    // Borrow, don't clone: a captured environment is a plain
                    // handle, so copying the variant out of the field IS the
                    // clone — no discriminant dispatch, no refcount work. Only
                    // an object slot is ever captured, exactly as before.
                    let env = match h.fields.get(1) {
                        Some(Value::Object(e)) => Some(Value::Object(*e)),
                        _ => None,
                    };
                    (flags, fid, env, bound)
                };
                if shape_flags & FLAG_CLOSURE == 0 {
                    return Err(format!(
                        "TypeError: {} is not a function",
                        self.callee_text(&callee)
                    ));
                }
                let fid = match fid_slot {
                    Some(fid) => fid,
                    // Not a `[fid, env]` record. A BoundFunction is a callable
                    // Object whose fields are `[«target», «this», «args»]`:
                    // resolve its chain to the target ONCE and push a single
                    // frame with the pre-stored `this` and the concatenated
                    // bound arguments, instead of rejecting it as a corrupt
                    // closure record. `unwrap_bound` walks the whole chain (a
                    // bind of a bind) and performs the identical this/argument
                    // concatenation the direct-call path uses, so the frame it
                    // yields is single-sourced with `g(...)` dispatch. Only the
                    // plain-call shape is taken here: `new`/`super()` unwrap
                    // the wrapper in their own opcodes before reaching this
                    // function, so a bound callee here is always a call.
                    None => {
                        let is_bound = ctor_this.is_none()
                            && ctor_class.is_none()
                            && !is_super_ctor_call
                            && bound_shape;
                        if !is_bound {
                            // Cold: the diagnostic re-reads the record it
                            // names, so a call that is not a bound function
                            // pays nothing for a message it never builds.
                            let held = heap_get(&self.heap, *o)
                                .ok()
                                .and_then(|h| h.fields.first().cloned())
                                .unwrap_or(Value::Undefined);
                            return Err(format!(
                                "TypeError: internal closure record is corrupt (fid slot holds {})",
                                crate::vm::helpers::render(&held)
                            ));
                        }
                        // ONE bound layer, read in place: the record's
                        // `«target»`/`«this»` and its bound-argument array are
                        // borrowed where they live, and the concatenation is
                        // built once at its final capacity. `unwrap_bound`
                        // clones the whole three-slot record, then the
                        // bound-argument array, then reallocs the
                        // concatenation: three allocations and four `Value`
                        // clones per call, every one of them dropped again on
                        // the same path. A chained bind still takes
                        // `unwrap_bound`, whose iterative walk and depth cap
                        // answer a deep chain without recursion.
                        if bound_fast_enabled() {
                            if let Some((target, bound_this)) =
                                self.single_bound_layer(*o, &mut args)?
                            {
                                return self.prepare_call_full(
                                    module, target, bound_this, None, args, None, false,
                                );
                            }
                        }
                        let (target, bound_this, bound_args) =
                            self.unwrap_bound(callee.clone(), this_val, args)?;
                        return self.prepare_call_full(
                            module, target, bound_this, None, bound_args, None, false,
                        );
                    }
                };
                (fid, env_slot)
            }
            other => {
                return Err(format!(
                    "TypeError: {} is not a function",
                    self.callee_text(other)
                ));
            }
        };
        // A plain call (no `new`, no `super()`, no caller register list) is the
        // argument-vector lane's whole domain; everything else keeps the
        // generic body.
        if callmach4_enabled()
            && ctor_this.is_none()
            && ctor_class.is_none()
            && !is_super_ctor_call
        {
            return self.prepare_value_frame(module, callee, this_val, args, fid, env, None);
        }
        self.prepare_guest_frame(module, callee, this_val, ctor_this, args, ctor_class, is_super_ctor_call, fid, env, None, None)
    }

    /// The first layer of a bound chain, read in place.
    ///
    /// Answers what `unwrap_bound` answers for a single layer — the target and
    /// the receiver to bind, with the bound arguments prepended to `args` — but
    /// reads the three internal slots where they live instead of cloning the
    /// whole record out of the heap and concatenating a second vector onto it.
    /// `args` keeps its identity: the bound prefix is written into one vector
    /// built at its final capacity, and an empty prefix (or none at all) costs
    /// no allocation.
    ///
    /// `None` when the target is itself a bound function: that is a chain, and
    /// `unwrap_bound` walks every layer iteratively under its depth cap. A
    /// recursive unwrap would answer a 50 000-deep chain with a Rust stack
    /// overflow instead of the documented `RangeError`.
    fn single_bound_layer(
        &self,
        o: ObjectRef,
        args: &mut Vec<Value>,
    ) -> Result<Option<(Value, Value)>, String> {
        let h = heap_get(&self.heap, o)?;
        let (target, bound_this) = match (h.fields.first(), h.fields.get(1)) {
            (Some(t), Some(b)) => (t.clone(), b.clone()),
            _ => return Ok(None),
        };
        if let Value::Object(t) = &target {
            if crate::vm::helpers::is_bound_function_object(&self.heap, *t) {
                return Ok(None);
            }
        }
        if let Some(Value::Object(a)) = h.fields.get(2) {
            let ah = heap_get(&self.heap, *a)?;
            if !ah.fields.is_empty() {
                let mut combined = Vec::with_capacity(ah.fields.len() + args.len());
                combined.extend_from_slice(&ah.fields);
                combined.append(args);
                *args = combined;
            }
        }
        Ok(Some((target, bound_this)))
    }

    /// Whether a verified function needs its original argument values retained.
    pub(crate) fn frame_needs_arguments(func: &crate::vm::BytecodeFunction) -> bool {
        func.blocks.iter().flat_map(|b| &b.instrs).any(|i|
            matches!(i, Instr::RestArgs { .. } | Instr::MakeArguments { .. }))
    }

    /// The register lane's frame push. `#[inline]` because the body is only a
    /// flag test and a call: without it every guest call pays a wrapper
    /// prologue/epilogue for the dispatch alone.
    #[inline]
    pub(crate) fn prepare_register_call(
        &mut self, module: &BytecodeModule, callee: Value, this_val: Value,
        fid: usize, env: Option<Value>, sources: &[crate::vm::opcodes::Reg],
        keep_arguments: Option<bool>,
    ) -> Result<(), String> {
        // The register lane is the ONLY call shape on the native-helper path
        // (`jx_bl_register_call`) and the VM's own `Call`/`CallThis` lane: its
        // arguments are caller register indices, so no argument `Vec` is ever
        // built or cloned. It has its own body because the generic
        // `prepare_guest_frame` also serves `new`, `super()`, `call`/`apply`
        // and builtin dispatch, and that generic signature costs the hot lane
        // four `Option`/`Vec` parameters plus the dead `new`/`super` branches —
        // the whole callee-independent prologue of a 712-byte `Frame` push.
        if callmach2_enabled() {
            return self.prepare_register_frame(module, callee, this_val, fid, env, sources, keep_arguments);
        }
        self.prepare_guest_frame(module, callee, this_val, None, Vec::new(), None, false, fid, env, Some(sources), keep_arguments)
    }

    /// The two call flags this lane consumes, read straight out of the per-`fid`
    /// cache. A hit is one module-identity compare and two indexed byte loads;
    /// the generic lane copies the whole 32-byte `CallFlags` record (including
    /// the numeric-leaf shape it never reads) out of the cache on every call.
    #[inline]
    fn call_bits(&mut self, fid: usize) -> (bool, bool) {
        let mod_id = self
            .module
            .as_ref()
            .map(|m| std::rc::Rc::as_ptr(m) as usize)
            .unwrap_or(0);
        if self.call_flags_mod == mod_id {
            if let Some(Some(f)) = self.call_flags.get(fid) {
                return (f.strict, f.is_gen);
            }
        }
        let f = self.call_flags_for(fid);
        (f.strict, f.is_gen)
    }

    /// Does the callee body observe its argument list (`RestArgs` /
    /// `MakeArguments`)? Answered once per `(module, fid)` from the shared
    /// retention cache `frame_retains_args` maintains, so neither the generic
    /// nor the argument-vector lane rescans the callee body per call. A caller
    /// that already knows the answer passes it in.
    ///
    /// The cache HIT is inlined into the frame-push lanes: it is one pointer
    /// compare and one indexed byte load, while an outlined helper's call,
    /// prologue and epilogue cost more than the probe they wrap (the same
    /// trade `call_bits`' hit path makes). A miss, a fresh arena or an
    /// unanswered `fid` still runs the whole resolution, so the answer — and
    /// the body rescan behind it — is unchanged.
    #[inline(always)]
    fn arg_retention_for(
        &mut self,
        module: &BytecodeModule,
        fid: usize,
        callee_fn: &crate::vm::BytecodeFunction,
        keep_arguments: Option<bool>,
    ) -> bool {
        if let Some(keep) = keep_arguments {
            return keep;
        }
        if self.arg_retention_mod == module as *const BytecodeModule as usize {
            if let Some(&known) = self.arg_retention.get(fid) {
                if known != 0 {
                    return known == 1;
                }
            }
        }
        self.arg_retention_resolve(module, fid, callee_fn)
    }

    /// The cache-miss half of [`Self::arg_retention_for`]: validate the arena,
    /// grow the table, and — for an unanswered `fid` — scan the callee body
    /// once and record the verdict.
    fn arg_retention_resolve(
        &mut self,
        module: &BytecodeModule,
        fid: usize,
        callee_fn: &crate::vm::BytecodeFunction,
    ) -> bool {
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
                let needs = Self::frame_needs_arguments(callee_fn);
                self.arg_retention[fid] = if needs { 1 } else { 2 };
                needs
            }
        }
    }

    /// Argument-vector frame push — the specialised body behind
    /// [`Self::prepare_call_full`]'s plain-call path (spread calls, `call`/
    /// `apply`, `Reflect.apply`, builtin callbacks).
    ///
    /// Answers EXACTLY what `prepare_guest_frame(.., ctor_this: None, args,
    /// ctor_class: None, is_super_ctor_call: false, .., sources: None, keep)`
    /// answers: same depth limit and diagnostic, same strict/sloppy receiver
    /// binding, same register-file contents, same argument-retention rule, same
    /// handler table, same frame fields. The differences are only work this
    /// call shape cannot need:
    ///
    /// * no `Option`-wrapped `ctor_this`/`ctor_class`/`sources` plumbing and no
    ///   `new`/`super()`/`new.target` branches;
    /// * only the two call flags this lane reads are loaded from the cache;
    /// * the callee's `BytecodeFunction` is resolved by the caller and lent
    ///   here, instead of being looked up a second time;
    /// * an argument list the callee cannot observe is MOVED into the
    ///   parameter registers (no clone) and the surplus is dropped once.
    ///
    /// `JX_CALLMACH4=0` restores the generic body for an in-artifact A/B.
    fn prepare_value_frame(
        &mut self,
        module: &BytecodeModule,
        callee: Value,
        this_val: Value,
        mut args: Vec<Value>,
        fid: usize,
        env: Option<Value>,
        keep_arguments: Option<bool>,
    ) -> Result<(), String> {
        // Same depth limit and diagnostic as the generic lane.
        if self.frames.len() >= 8000 {
            return Err("RangeError: Maximum call stack size exceeded".into());
        }
        let callee_fn = module
            .functions
            .get(fid)
            .ok_or_else(|| format!("closure target {fid} out of range"))?;
        let (strict, is_gen) = self.call_bits(fid);
        // Sloppy receiver binding: byte-for-byte the generic lane's three
        // cases (strict keeps the receiver; undefined/null become the global
        // object; a primitive is boxed), including the `None` fallback that
        // keeps the receiver exactly as passed when no global is installed.
        let this_val = if strict {
            this_val
        } else if matches!(&this_val, Value::Undefined | Value::Null) {
            let resolved = if self.realms.len() <= 1 {
                self.global_env.as_ref().map(crate::vm::ops_objects::clone_value)
            } else {
                self.vm_global_for_realm(self.vm_function_home_realm(fid as u32))
            };
            match resolved {
                Some(global) => global,
                None => this_val,
            }
        } else if matches!(
            &this_val,
            Value::Int(_)
                | Value::Float(_)
                | Value::Number(_)
                | Value::String(_)
                | Value::Bool(_)
                | Value::Symbol(_)
        ) {
            self.vm_wrap_primitive(this_val)?
        } else {
            this_val
        };
        let count = callee_fn.register_count as usize;
        let nparams = count.min(callee_fn.param_count as usize);
        let given = args.len().min(nparams);
        let keep = self.arg_retention_for(module, fid, callee_fn, keep_arguments);
        let mut regs = self.reusable_guest_regs.pop().unwrap_or_default();
        regs.clear();
        regs.reserve(count);
        // SAFETY: `clear()` set the length to 0 and `reserve(count)`
        // guaranteed capacity for `count` more elements, so `0..count` is
        // owned, uninitialised capacity. Every slot in that range is written
        // exactly once below (the supplied arguments first, then the
        // `Undefined` tail) and `set_len` publishes the file only after every
        // write, so no `Value` is ever observed uninitialised, dropped twice
        // or leaked. `Value::clone` aborts rather than unwinding on allocation
        // failure, so a panic cannot leave the length short of the written
        // prefix. Nothing here runs guest code, allocates on the VM heap or
        // moves a GC root.
        unsafe {
            let base = regs.as_mut_ptr();
            if keep {
                // The callee reads `frame.args`, so the vector the caller
                // built moves into the frame verbatim and each parameter is
                // cloned into its register slot.
                for (i, arg) in args.iter().take(given).enumerate() {
                    write_clone_value(base.add(i), arg);
                }
            } else {
                // Unobservable argument list: the surplus beyond the parameter
                // range is dropped here as dead roots and the parameter prefix
                // MOVES into the register slots as ONE bulk copy. A per-element
                // `drain` loop pays a length compare, an iterator step and a
                // drop-glue edge for every argument to move the same bytes.
                //
                // SAFETY: `given` is `args.len().min(nparams)` so it never
                // exceeds the live elements, `base` owns `count >= given`
                // slots, and `set_len(0)` forgets the moved-out prefix so
                // neither side drops it twice. The emptied vector keeps its
                // buffer in `frame.args`, so the return path can still recycle
                // it for the next `collect_args`.
                args.truncate(given);
                std::ptr::copy_nonoverlapping(args.as_ptr(), base, given);
                args.set_len(0);
            }
            let tail = base.add(given);
            for i in 0..count - given {
                tail.add(i).write(Value::Undefined);
            }
            regs.set_len(count);
        }
        // Hoisted out of the frame literal so the borrow of `callee_fn` (which
        // may alias `self.module`) is dead before the frame stack is touched.
        let handlers = if callee_fn.handlers.is_empty() {
            Vec::new()
        } else {
            callee_fn.handlers.clone()
        };
        // In-place frame write, exactly as the generic lane performs it.
        //
        // SAFETY: `reserve(1)` is the only fallible step and it aborts (never
        // unwinds) on allocation failure; every field initialiser in the
        // literal is infallible, so the slot is completely written before
        // `set_len` publishes it.
        self.frames.reserve(1);
        let depth = self.frames.len();
        unsafe {
            std::ptr::write(
                self.frames.as_mut_ptr().add(depth),
                Frame {
                    func: fid as u32,
                    regs,
                    pc: Pc::new(0, 0),
                    handlers,
                    pending: None,
                    this_val,
                    env,
                    // This lane is never a `new`/`super()` construction: the
                    // caller passes neither a fresh `this` nor a class object.
                    ctor_this: None,
                    self_closure: Some(callee),
                    yields: Vec::new(),
                    args,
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
                    // A plain sync-generator call runs no body code (spec
                    // §25.2): the exec loop parks this frame at once and hands
                    // the Generator object to the call site.
                    gen_start: is_gen,
                },
            );
            self.frames.set_len(depth + 1);
        }
        #[cfg(test)]
        VALUE_LANE_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Register-source frame push — the specialised body behind
    /// [`Self::prepare_register_call`].
    ///
    /// Answers EXACTLY what `prepare_guest_frame(.., None, Vec::new(), None,
    /// false, .., Some(sources), keep)` answers: same depth limit, same
    /// `closure target` diagnostic, same strict/sloppy receiver binding, same
    /// register-file contents (supplied arguments in the leading parameter
    /// slots, `Undefined` in the tail), same argument-list retention rule,
    /// same handler table, same frame fields. The differences are only work
    /// this call shape cannot need:
    ///
    /// * no `args: Vec<Value>` parameter (a `new`/`call`/`apply` argument
    ///   vector) — the arguments are read from the caller's register file;
    /// * no `ctor_this`/`ctor_class`/`is_super_ctor_call` plumbing, so the
    ///   derived-constructor and `new.target` branches do not exist here;
    /// * only the two call flags this lane reads are loaded from the cache;
    /// * the caller's register slice is resolved once and read through a raw
    ///   pointer, so a call with `n` arguments performs `n` range checks
    ///   against one already-loaded length instead of `n` `Vec::get`s.
    ///
    /// `JX_CALLMACH2=0` restores the generic body for an in-artifact A/B.
    fn prepare_register_frame(
        &mut self, module: &BytecodeModule, callee: Value, this_val: Value,
        fid: usize, env: Option<Value>, sources: &[crate::vm::opcodes::Reg],
        keep_arguments: Option<bool>,
    ) -> Result<(), String> {
        // Same depth limit and diagnostic as the generic lane.
        if self.frames.len() >= 8000 {
            return Err("RangeError: Maximum call stack size exceeded".into());
        }
        let callee_fn = module
            .functions
            .get(fid)
            .ok_or_else(|| format!("closure target {fid} out of range"))?;
        let (strict, is_gen) = self.call_bits(fid);
        // Sloppy receiver binding: byte-for-byte the generic lane's three
        // cases (strict keeps the receiver; undefined/null become the global
        // object; a primitive is boxed), including the `None` fallback that
        // keeps the receiver exactly as passed when no global is installed.
        let this_val = if strict {
            this_val
        } else if matches!(&this_val, Value::Undefined | Value::Null) {
            let resolved = if self.realms.len() <= 1 {
                // `clone_value` is the canonical clone; for the global object
                // it is a handle copy, so the outlined `Value::clone` call the
                // `Option<Value>::clone` form performs disappears.
                self.global_env.as_ref().map(crate::vm::ops_objects::clone_value)
            } else {
                self.vm_global_for_realm(self.vm_function_home_realm(fid as u32))
            };
            match resolved {
                Some(global) => global,
                None => this_val,
            }
        } else if matches!(
            &this_val,
            Value::Int(_)
                | Value::Float(_)
                | Value::Number(_)
                | Value::String(_)
                | Value::Bool(_)
                | Value::Symbol(_)
        ) {
            self.vm_wrap_primitive(this_val)?
        } else {
            this_val
        };
        let count = callee_fn.register_count as usize;
        let nparams = count.min(callee_fn.param_count as usize);
        // Only the arguments actually supplied fill parameter slots; the rest
        // of the parameter range stays `Undefined`, exactly as the generic
        // lane's `args.len().min(nparams)` does for its (empty) vector.
        let given = sources.len().min(nparams);
        // Argument-list retention is a pure function of the callee body: the
        // caller supplies the cached bit, and a caller without one (a test, a
        // future call site) gets the same body scan the generic lane runs.
        let keep = keep_arguments.unwrap_or_else(|| Self::frame_needs_arguments(callee_fn));
        let mut regs = self.reusable_guest_regs.pop().unwrap_or_default();
        regs.clear();
        regs.reserve(count);
        let mut args = if keep {
            self.reusable_guest_args.pop().unwrap_or_default()
        } else {
            Vec::new()
        };
        {
            let caller = self.frames.last().ok_or("missing register caller")?;
            let caller_regs = caller.regs.as_slice();
            let caller_len = caller_regs.len();
            let caller_base = caller_regs.as_ptr();
            // SAFETY: `regs.clear()` set its length to 0 and `reserve(count)`
            // guaranteed capacity for `count` more elements, so `0..count` is
            // owned, uninitialised capacity; `args.reserve(sources.len())`
            // does the same for the retained argument list. Every slot written
            // below lies inside that capacity (the register index is checked
            // against the caller's length first), each is written exactly once,
            // and `set_len` publishes a buffer only after all of its slots are
            // written, so no `Value` is ever observed uninitialised, dropped
            // twice, or leaked. `Value::clone` aborts rather than unwinding on
            // allocation failure, so a panic cannot leave a length short of the
            // written prefix. Nothing here runs guest code, allocates on the VM
            // heap or moves a GC root, so `self.frames` cannot move underneath
            // `caller`.
            unsafe {
                let base = regs.as_mut_ptr();
                let args_len = args.len();
                let args_base = if keep {
                    args.reserve(sources.len());
                    args.as_mut_ptr()
                } else {
                    std::ptr::null_mut::<Value>()
                };
                for (i, &src) in sources.iter().enumerate() {
                    // Every source is range-checked, including those beyond the
                    // parameter range, so a malformed operand list is rejected
                    // exactly as the generic lane's per-iteration `get` does.
                    let idx = src as usize;
                    if idx >= caller_len {
                        return Err("TypeError: internal call argument register is invalid".into());
                    }
                    let value = &*caller_base.add(idx);
                    if i < given {
                        write_clone_value(base.add(i), value);
                    }
                    if keep {
                        write_clone_value(args_base.add(args_len + i), value);
                    }
                }
                if keep {
                    args.set_len(args_len + sources.len());
                }
                // The Undefined tail is written straight into the capacity
                // `reserve` already guaranteed (one tag store per slot: the
                // payload of a unit variant is not part of the value).
                let tail = base.add(given);
                for i in 0..count - given {
                    tail.add(i).write(Value::Undefined);
                }
                regs.set_len(count);
            }
        }
        // Hoisted out of the frame literal so the borrow of `callee_fn` (which
        // may alias `self.module`) is dead before the frame stack is touched.
        let handlers = if callee_fn.handlers.is_empty() {
            Vec::new()
        } else {
            callee_fn.handlers.clone()
        };
        // In-place frame write, exactly as the generic lane performs it.
        //
        // SAFETY: `reserve(1)` is the only fallible step and it aborts (never
        // unwinds) on allocation failure; every field initialiser in the
        // literal is infallible, so the slot is completely written before
        // `set_len` publishes it.
        self.frames.reserve(1);
        let depth = self.frames.len();
        unsafe {
            std::ptr::write(
                self.frames.as_mut_ptr().add(depth),
                Frame {
                    func: fid as u32,
                    regs,
                    pc: Pc::new(0, 0),
                    handlers,
                    pending: None,
                    this_val,
                    env,
                    // This lane is never a `new`/`super()` construction: the
                    // caller passes neither a fresh `this` nor a class object.
                    ctor_this: None,
                    self_closure: Some(callee),
                    yields: Vec::new(),
                    args,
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
                    // A plain sync-generator call runs no body code (spec
                    // §25.2): the exec loop parks this frame at once and hands
                    // the Generator object to the call site.
                    gen_start: is_gen,
                },
            );
            self.frames.set_len(depth + 1);
        }
        #[cfg(test)]
        REGISTER_LANE_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    fn prepare_guest_frame(
        &mut self, module: &BytecodeModule, callee: Value, this_val: Value,
        ctor_this: Option<Value>, mut args: Vec<Value>, ctor_class: Option<Value>,
        is_super_ctor_call: bool, fid: usize, env: Option<Value>,
        sources: Option<&[crate::vm::opcodes::Reg]>, keep_arguments: Option<bool>,
    ) -> Result<(), String> {
        // Call-depth limit (mirrors the reference interpreter's 8000): deep
        // non-tail recursion ends in a clean RangeError, never an unbounded
        // frame Vec (which would OOM the process).
        if self.frames.len() >= 8000 {
            return Err("RangeError: Maximum call stack size exceeded".into());
        }
        let callee_fn = module
            .functions
            .get(fid)
            .ok_or_else(|| format!("closure target {fid} out of range"))?;
        // Sloppy-mode receiver (ES: a sloppy function called with a primitive
        // `this` gets it boxed into the corresponding wrapper object, and
        // undefined/null become the global object). Strict callees — the
        // strictness bit is encoded in the function name's «meta:…;» marker —
        // keep the receiver exactly as passed.
        // One `call_flags_for` lookup serves both the strictness test and the
        // generator-park decision below; the cache is keyed on the module
        // arena pointer, so it stays valid for the whole call. The hit path
        // is inlined here: the outlined call plus its prologue cost more
        // than the two loads and a compare it performs, and this runs on
        // EVERY call. Measured on Richards-50k (min-of-5, interleaved,
        // 0.005 B run-to-run spread): inlining is worth −1.0 % retired
        // instructions. A miss (or a stale module pointer) still goes
        // through the full derivation, which also grows the cache.
        let flags = {
            let mod_id = self
                .module
                .as_ref()
                .map(|m| std::rc::Rc::as_ptr(m) as usize)
                .unwrap_or(0);
            if self.call_flags_mod == mod_id {
                self.call_flags.get(fid).copied().flatten()
            } else {
                None
            }
        };
        let flags = match flags {
            Some(f) => f,
            None => self.call_flags_for(fid),
        };
        // Sloppy receiver binding. The branches below are the exact same
        // three cases, in the same order, with the same results as the
        // former `match &this_val { … this_val.clone() … }`; the ONLY
        // difference is ownership. That form cloned the receiver and then
        // dropped it again (one outlined `Value::clone` plus one
        // `drop_glue::<Value>` call per sloppy call on the undefined/null
        // path, which is every plain call in sloppy code — the hottest
        // receiver case there is). Testing the discriminant by reference and
        // then MOVING the value does the same work with neither clone nor
        // drop: the value is handed to the callee frame (or to the wrapper)
        // exactly once, so every register keeps its original payload and the
        // GC root set is unchanged — the frame's `this_val` slot is a root
        // either way.
        let this_val = if flags.strict {
            this_val
        } else if matches!(&this_val, Value::Undefined | Value::Null) {
            // With no foreign realm, every guest function's home
            // realm is zero. Avoid the per-call scan through realm
            // ownership metadata and fetch the same canonical
            // primary global directly. Any multi-realm interpreter
            // retains the exact original resolution algorithm.
            let resolved = if self.realms.len() <= 1 {
                self.global_env.clone()
            } else {
                self.vm_global_for_realm(self.vm_function_home_realm(fid as u32))
            };
            match resolved {
                Some(global) => global,
                // No global object installed: keep the receiver exactly as
                // passed, which is what `unwrap_or(this_val.clone())` did.
                None => this_val,
            }
        } else if matches!(
            &this_val,
            Value::Int(_)
                | Value::Float(_)
                | Value::Number(_)
                | Value::String(_)
                | Value::Bool(_)
                | Value::Symbol(_)
        ) {
            self.vm_wrap_primitive(this_val)?
        } else {
            this_val
        };
        let count = callee_fn.register_count as usize;
        let mut regs = self.reusable_guest_regs.pop().unwrap_or_default();
        regs.clear();
        // Fill every register slot exactly once: the leading parameter
        // slots take the call arguments, the tail is Undefined. The
        // former resize()+clone-loop pair wrote each parameter slot
        // twice (Undefined, then the cloned argument) and ran the
        // generic `Vec::extend_with` fill across the whole register
        // file on every call.
        regs.reserve(count);
        let nparams = count.min(callee_fn.param_count as usize);
        // Only the arguments actually supplied fill parameter slots; a call
        // with fewer arguments than the callee declares leaves the rest
        // Undefined, exactly as `Vec::resize`'s padding did.
        let given = args.len().min(nparams);
        // The former `push` loop re-loaded the Vec's length, capacity and
        // buffer pointer from memory on every slot and re-materialised the
        // 32-byte `Undefined` constant into a stack slot inside the loop,
        // costing ~17 instructions per register. Writing straight into the
        // capacity `reserve` already guaranteed removes the per-slot
        // capacity test and the length spill, so the tail collapses to one
        // 32-byte store per slot.
        //
        // SAFETY: `clear()` set the length to 0 and `reserve(count)`
        // guaranteed capacity for `count` more elements, so `0..count` is
        // owned, uninitialised capacity. Every slot in that range is
        // written exactly once below (the supplied arguments first, then
        // the Undefined tail) and `set_len` publishes the file only after
        // all writes, so no `Value` is ever observed uninitialised and no
        // previously-live `Value` is dropped twice. `Value::clone` aborts
        // rather than unwinding on allocation failure, so a panic cannot
        // leave the length short of the written prefix.
        if let Some(sources) = sources {
            let caller = self.frames.last().ok_or("missing register caller")?;
            let keep = keep_arguments.unwrap_or_else(|| Self::frame_needs_arguments(callee_fn));
            if keep { args = self.reusable_guest_args.pop().unwrap_or_default(); }
            // `given` reproduces the old `i < nparams` test exactly: only the
            // first `nparams` sources occupy parameter slots, the remainder
            // are argument-list only. Every source is still range-checked
            // against the caller's register file, so a malformed operand
            // list is rejected exactly as the per-iteration `get` did.
            let given = sources.len().min(nparams);
            // Reserve the argument list ONCE and write it through the same
            // raw-pointer form as the register file: `push` re-loaded the
            // length, capacity and buffer pointer on every argument and
            // materialised each clone in a stack temporary first. The writes
            // append after whatever the pooled buffer already held (it is
            // empty) and `set_len` publishes them only after every slot is
            // written, so the `push` contract is preserved exactly.
            let args_base = if keep {
                args.reserve(sources.len());
                args.as_mut_ptr()
            } else {
                std::ptr::null_mut::<Value>()
            };
            let mut args_len = if keep { args.len() } else { 0 };
            unsafe {
                let base = regs.as_mut_ptr();
                for (i, &src) in sources.iter().enumerate() {
                    let value = caller.regs.get(src as usize).ok_or("invalid call argument register")?;
                    if i < given { write_clone_value(base.add(i), value); }
                    if keep {
                        write_clone_value(args_base.add(args_len), value);
                        args_len += 1;
                    }
                }
                if keep { args.set_len(args_len); }
                // The Undefined tail is written straight into the capacity
                // `reserve` already guaranteed, so the former `push` loop's
                // per-slot length/capacity reload and the `resize` call's
                // second pass over the same slots both disappear.
                let tail = base.add(given);
                for i in 0..count - given {
                    tail.add(i).write(Value::Undefined);
                }
                regs.set_len(count);
            }
        } else {
            // A callee that cannot observe its argument list (no
            // `RestArgs`/`MakeArguments`) never reads `frame.args`, so the
            // values the caller already handed us by value move straight into
            // the parameter registers and the surplus arguments beyond the
            // parameter range are dropped here as dead roots. A callee that
            // does read them (`keep`) keeps the exact clone loop and the
            // retained argument vector. `JX_CALLMACH3=0` restores the clone
            // loop everywhere for an in-artifact A/B.
            // Reuse the interpreter's per-(module, fid) retention cache that
            // `frame_retains_args` maintains for the register lane, so the
            // generic lane does not rescan the callee body on every call.
            let keep = self.arg_retention_for(module, fid, callee_fn, keep_arguments);
            if callmach3_enabled() && !keep {
                unsafe {
                    let base = regs.as_mut_ptr();
                    // `drain(..given)` MOVES the parameter prefix into the
                    // register slots; the surplus arguments beyond the
                    // parameter range are unobservable to this callee, so
                    // `clear` drops them. The emptied vector keeps its buffer
                    // in `frame.args`, so the return path can still recycle it
                    // for the next `collect_args`.
                    for (i, v) in args.drain(..given).enumerate() {
                        base.add(i).write(v);
                    }
                    args.clear();
                    let tail = base.add(given);
                    for i in 0..count - given {
                        tail.add(i).write(Value::Undefined);
                    }
                    regs.set_len(count);
                }
            } else {
                unsafe {
                    let base = regs.as_mut_ptr();
                    for (i, arg) in args.iter().take(given).enumerate() {
                        // Direct clone into the register slot: `Value::clone` is
                        // outlined, and the `clone_value` form materialised each
                        // clone in a stack temporary that was then copied into
                        // the slot. `write_clone_value` writes the slot once.
                        write_clone_value(base.add(i), arg);
                    }
                    let tail = base.add(given);
                    for i in 0..count - given {
                        tail.add(i).write(Value::Undefined);
                    }
                    regs.set_len(count);
                }
            }
        }
        let is_gen_call = ctor_this.is_none()
            && !is_super_ctor_call
            && flags.is_gen;
        // Hoisted out of the frame literal so the borrow of `callee_fn`
        // (which may alias `self.module`) is dead before the frame stack is
        // touched again below.
        let handlers = if callee_fn.handlers.is_empty() {
            Vec::new()
        } else {
            callee_fn.handlers.clone()
        };
        // In-place frame write. The former code built the whole `Frame` in a
        // stack temporary and let `Vec::push` memcpy it into the frame
        // stack, so every call wrote its entire frame twice. Writing the
        // literal straight into the spare capacity removes that copy.
        //
        // SAFETY: `reserve(1)` is the only fallible step and it aborts
        // (never unwinds) on allocation failure; every field initialiser in
        // the literal is infallible (`Vec::new`, `Option::None`, plain
        // moves, and `Value::clone`, which aborts rather than unwinds). So
        // the slot is completely written before `set_len` publishes it, no
        // `Value` is ever observed uninitialised, and a panic cannot leave
        // the length short of the written prefix. Nothing between the two
        // statements can run guest code, allocate on the VM heap, or move a
        // GC root, so the frame stack cannot be reallocated underneath the
        // raw pointer.
        self.frames.reserve(1);
        let depth = self.frames.len();
        unsafe {
            std::ptr::write(
                self.frames.as_mut_ptr().add(depth),
                Frame {
                    func: fid as u32,
                    regs,
                    pc: Pc::new(0, 0),
                    handlers,
                    pending: None,
                    this_val,
                    env,
                    ctor_this,
                    self_closure: Some(callee),
                    yields: Vec::new(),
                    args,
                    ctor_class,
                    new_target_override:None,
                    super_initialized: false,
                    is_super_ctor_call,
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
                    // A plain sync-generator call runs no body code (spec §25.2):
                    // the exec loop parks this frame at once and hands the Generator
                    // object to the call site.
                    gen_start: is_gen_call,
                },
            );
            self.frames.set_len(depth + 1);
        }
        Ok(())
    }

    /// `Function.prototype.call(thisArg, ...args)` — calls the function with a given `this` and arguments.
    /// Guard recipe: GuardCallable → PrepareArgs → DirectCall.
    pub fn vm_function_call(
        &mut self,
        module: &BytecodeModule,
        callee: Value,
        this_arg: Value,
        args: Vec<Value>,
    ) -> Result<(), String> {
        // Validate that callee is callable
        match &callee {
            Value::Closure { .. } | Value::Object(_) => {}
            _ => return Err(format!(
                "TypeError: Function.prototype.call was called on {}, which is not a function",
                crate::vm::helpers::render(&callee)
            )),
        }
        self.prepare_call(module, callee, this_arg, None, args)
    }

    /// `Function.prototype.apply(thisArg, argsArray)` — calls the function with a given `this` and arguments from an array.
    /// Guard recipe: GuardCallable → PrepareArgsFromArray → DirectCall.
    pub fn vm_function_apply(
        &mut self,
        module: &BytecodeModule,
        callee: Value,
        this_arg: Value,
        args_array: Value,
    ) -> Result<(), String> {
        // Validate that callee is callable
        match &callee {
            Value::Closure { .. } | Value::Object(_) => {}
            _ => return Err(format!(
                "TypeError: Function.prototype.apply was called on {}, which is not a function",
                crate::vm::helpers::render(&callee)
            )),
        }
        // Extract arguments from array
        let args = match &args_array {
            Value::Object(o) => {
                // ONE heap resolution serves the array test and the field
                // copy: the former code ran `obj_flags` (a range check, a
                // header load and a shape load) and then `heap_get` on the
                // same object, paying for two lookups of one header.
                let h = heap_get(&self.heap, *o)?;
                let shape_flags = self
                    .heap
                    .get_shape(h.shape_id)
                    .map(|s| s.flags)
                    .unwrap_or(0);
                if shape_flags & FLAG_ARRAY == 0 {
                    return Err("TypeError: Function.prototype.apply: arguments must be an array".into());
                }
                h.fields.clone()
            }
            Value::Null | Value::Undefined => Vec::new(),
            _ => return Err("TypeError: Function.prototype.apply: arguments must be an array or null/undefined".into()),
        };
        self.prepare_call(module, callee, this_arg, None, args)
    }

    /// `Reflect.apply(target, thisArg, argsArray)` — calls a target function with arguments from an array.
    /// Guard recipe: GuardCallable → PrepareArgsFromArray → DirectCall.
    pub fn vm_reflect_apply(
        &mut self,
        module: &BytecodeModule,
        target: Value,
        this_arg: Value,
        args_array: Value,
    ) -> Result<(), String> {
        // Validate that target is callable
        match &target {
            Value::Closure { .. } | Value::Object(_) => {}
            _ => return Err(format!(
                "TypeError: Reflect.apply was called on {}, which is not a function",
                crate::vm::helpers::render(&target)
            )),
        }
        // Extract arguments from array
        let args = match &args_array {
            Value::Object(o) => {
                // ONE heap resolution serves the array test and the field
                // copy (see `vm_function_apply`).
                let h = heap_get(&self.heap, *o)?;
                let shape_flags = self
                    .heap
                    .get_shape(h.shape_id)
                    .map(|s| s.flags)
                    .unwrap_or(0);
                if shape_flags & FLAG_ARRAY == 0 {
                    return Err("TypeError: Reflect.apply: arguments must be an array".into());
                }
                h.fields.clone()
            }
            Value::Null | Value::Undefined => Vec::new(),
            _ => return Err("TypeError: Reflect.apply: arguments must be an array or null/undefined".into()),
        };
        self.prepare_call(module, target, this_arg, None, args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::interpreter::Value;
    use crate::vm::interpreter::Interpreter;
    use crate::vm::bytecode::{BytecodeModule, BytecodeFunction, Block, Pc, Constant};
    use crate::vm::opcodes::{Instr, Reg, BlockId, FuncIdx};

    fn make_interpreter() -> Interpreter {
        Interpreter::new()
    }

    fn make_test_module() -> BytecodeModule {
        let func = BytecodeFunction {
            name: "test_fn".into(),
            param_count: 2,
            register_count: 3,
            constants: vec![],
            blocks: vec![Block {
                instrs: vec![
                    Instr::Mov { dst: 2, src: 0 }, // return first arg (this)
                    Instr::Ret { val: 2 },
                ],
            }],
            handlers: vec![],
            markers: vec![],
            src_map: vec![],
        };
        BytecodeModule {
            version: crate::vm::bytecode::BYTECODE_VERSION,
            functions: vec![func],
            entry: 0,
        }
    }

    #[test]
    fn test_function_call_apply() {
        let mut vm = make_interpreter();
        let module = make_test_module();
        
        // Create a closure
        let obj_shape = vm.object_shape();
        let env_obj = vm.heap.allocate(obj_shape, 0);
        let closure = vm.vm_closure_env(0, Value::Object(env_obj)).unwrap();
        
        // Test call
        let result = vm.vm_function_call(&module, closure.clone(), Value::Int(42), vec![Value::Int(1), Value::Int(2)]);
        assert!(result.is_ok());
        
        // Test apply with array
        let array_shape = vm.array_shape();
        let args_arr = vm.heap.allocate(array_shape, 2);
        {
            let h = vm.heap.get_mut(args_arr);
            h.fields[0] = Value::Int(10);
            h.fields[1] = Value::Int(20);
        }
        let result = vm.vm_function_apply(&module, closure, Value::Int(99), Value::Object(args_arr));
        assert!(result.is_ok());
    }

    #[test]
    fn test_reflect_apply() {
        let mut vm = make_interpreter();
        let module = make_test_module();
        
        // Create a closure
        let obj_shape = vm.object_shape();
        let env_obj = vm.heap.allocate(obj_shape, 0);
        let closure = vm.vm_closure_env(0, Value::Object(env_obj)).unwrap();
        
        // Test Reflect.apply with array
        let array_shape = vm.array_shape();
        let args_arr = vm.heap.allocate(array_shape, 2);
        {
            let h = vm.heap.get_mut(args_arr);
            h.fields[0] = Value::Int(100);
            h.fields[1] = Value::Int(200);
        }
        let result = vm.vm_reflect_apply(&module, closure, Value::Int(999), Value::Object(args_arr));
        assert!(result.is_ok());
        
        // Test Reflect.apply with null args
        let obj_shape2 = vm.object_shape();
        let env_obj2 = vm.heap.allocate(obj_shape2, 0);
        let closure2 = vm.vm_closure_env(0, Value::Object(env_obj2)).unwrap();
        let result = vm.vm_reflect_apply(&module, closure2, Value::Undefined, Value::Null);
        assert!(result.is_ok());
    }

    /// Bit-exact, variant-exact `Value` equality for numeric results: `NaN`
    /// must compare equal to `NaN` (same bits) and `-0.0` must NOT compare
    /// equal to `0.0`, so a fused result that flipped a sign or a variant is
    /// reported instead of being hidden by `PartialEq`.
    fn bitwise_same(a: &Value, b: &Value) -> bool {        match (a, b) {
            (Value::Int(x), Value::Int(y)) => x == y,
            (Value::Float(x), Value::Float(y)) => x.to_bits() == y.to_bits(),
            (Value::Number(x), Value::Number(y)) => x.to_bits() == y.to_bits(),
            _ => false,
        }
    }

    /// Every numeric operand shape the fused leaf can see: the `i32` ends and
    /// the values around the widening boundary, plus the `f64` specials.
    fn numeric_operands() -> Vec<Value> {
        let ints = [
            i32::MIN,
            i32::MIN + 1,
            -1_000_000,
            -1,
            0,
            1,
            2,
            3,
            7,
            10,
            1000,
            715_827_883,
            i32::MAX - 1,
            i32::MAX,
        ];
        let floats = [
            -0.0,
            0.0,
            -0.5,
            0.5,
            -1.5,
            1.5,
            2.0,
            3.0,
            -2.5,
            1e308,
            -1e308,
            2147483647.5,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let mut v: Vec<Value> = ints.iter().map(|i| Value::Int(*i)).collect();
        v.extend(floats.iter().map(|f| Value::Float(*f)));
        v.extend(floats.iter().map(|f| Value::Number(*f)));
        v
    }

    /// The fused leaf's arithmetic must be `helpers::num_binop` restricted to
    /// the numeric operand set — same result, same variant, same bits — for
    /// every operator and every operand pair. This is the independent check
    /// that licenses the fused call to skip `num_binop` entirely: a divergence
    /// here would mean a fused call answering differently from the canonical
    /// call for the same input.
    #[test]
    fn leaf_binop_agrees_with_num_binop_on_every_numeric_operand() {
        use crate::vm::helpers::{num_binop, NumOp};
        let ops = [NumOp::Add, NumOp::Sub, NumOp::Mul, NumOp::Div, NumOp::Mod];
        let operands = numeric_operands();
        let mut checked = 0usize;
        for op in ops {
            for a in &operands {
                for b in &operands {
                    let want = num_binop(op, a.clone(), b.clone())
                        .expect("numeric operands never raise in num_binop");
                    let got = leaf_binop(op, a, b)
                        .expect("leaf_binop admits Int/Float/Number");
                    assert!(
                        bitwise_same(&want, &got),
                        "{op:?}({a:?}, {b:?}): num_binop = {want:?}, leaf_binop = {got:?}"
                    );
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 5 * operands.len() * operands.len());
    }

    /// …and it must refuse everything else, in either operand position, so the
    /// fused path can only ever run on an operand it has proved numeric. A
    /// `Some` here would mean the fused call silently converted a value the
    /// canonical call handles with ToPrimitive / a BigInt TypeError / a
    /// throwing conversion.
    #[test]
    fn leaf_binop_refuses_every_non_numeric_operand() {
        use crate::vm::helpers::NumOp;
        let numeric = [Value::Int(1), Value::Float(1.0), Value::Number(1.0)];
        let others = [
            Value::Undefined,
            Value::Null,
            Value::Bool(true),
            Value::Bool(false),
            Value::Symbol(1),
            Value::TdzSentinel,
            Value::Closure { func: 0, env: 0 },
        ];
        for op in [NumOp::Add, NumOp::Sub, NumOp::Mul, NumOp::Div, NumOp::Mod] {
            for n in &numeric {
                for o in &others {
                    assert!(
                        leaf_binop(op, n, o).is_none(),
                        "{op:?}({n:?}, {o:?}) must not fuse"
                    );
                    assert!(
                        leaf_binop(op, o, n).is_none(),
                        "{op:?}({o:?}, {n:?}) must not fuse"
                    );
                }
            }
        }
    }

    // ---------------------------------------------------------------------
    // Register-file fill / recycle contract.
    //
    // The call path writes each callee register slot EXACTLY once (the
    // supplied parameters first, then the Undefined tail) and publishes the
    // length only afterwards, so the pooled buffer can be re-used across
    // calls without a per-slot drop-then-refill. These tests pin the two
    // facts that make that sound: `write_clone_value` IS `clone_value`, and
    // the published register file holds exactly the parameters followed by
    // Undefined.
    // ---------------------------------------------------------------------

    /// Every `Value` variant the register fill can see, including the three
    /// that own a heap allocation.
    fn recyclable_values() -> Vec<Value> {
        vec![
            Value::Undefined,
            Value::Null,
            Value::Bool(true),
            Value::Int(-7),
            Value::Float(1.5),
            Value::Number(2.5),
            Value::String("hello".into()),
            Value::Utf16String(vec![0xd83d, 0xde00].into()),
            Value::Object(crate::reference::interpreter::ObjectRef(3)),
            Value::Symbol(99),
            Value::Closure { func: 1, env: 2 },
            Value::BuiltinMethod {
                receiver: Box::new(Value::Int(1)),
                method: "ArrayProto.push".into(),
            },
            Value::TdzSentinel,
        ]
    }

    /// The direct slot write must produce exactly what `clone_value` returns,
    /// leave the source untouched, and (for the owning variants) hand the
    /// destination its own reference — so dropping the destination cannot
    /// disturb the source register.
    #[test]
    fn write_clone_value_agrees_with_clone_value_for_every_variant() {
        for v in recyclable_values() {
            let expected = crate::vm::ops_objects::clone_value(&v);
            let mut slot = std::mem::MaybeUninit::<Value>::uninit();
            unsafe { write_clone_value(slot.as_mut_ptr(), &v) };
            let written = unsafe { slot.assume_init() };
            assert_eq!(written, expected, "slot write must equal clone_value");
            assert_eq!(v, expected, "the source must be left untouched");
            // Independent ownership: dropping the written copy first must
            // leave the source fully usable.
            drop(written);
            assert_eq!(v, expected);
        }
    }

    fn closure_for(vm: &mut Interpreter, fid: usize) -> Value {
        let obj_shape = vm.object_shape();
        let env_obj = vm.heap.allocate(obj_shape, 0);
        vm.vm_closure_env(fid as u32, Value::Object(env_obj)).unwrap()
    }

    /// Two guest functions: `f0` and `f1` both take two parameters and use
    /// four registers, so a call leaves two Undefined tail slots.
    fn make_two_fn_module() -> BytecodeModule {
        let func = |name: &str| BytecodeFunction {
            name: name.into(),
            param_count: 2,
            register_count: 4,
            constants: vec![],
            blocks: vec![Block {
                instrs: vec![Instr::Ret { val: 0 }],
            }],
            handlers: vec![],
            markers: vec![],
            src_map: vec![],
        };
        BytecodeModule {
            version: crate::vm::bytecode::BYTECODE_VERSION,
            functions: vec![func("caller_fn"), func("callee_fn")],
            entry: 0,
        }
    }

    /// Push a caller frame (`f0`) whose register file is `[7, 8, 9, …]`.
    fn push_caller(vm: &mut Interpreter, module: &BytecodeModule) {
        let callee = closure_for(vm, 0);
        vm.prepare_call(module, callee, Value::Undefined, None, vec![Value::Int(7), Value::Int(8)])
            .unwrap();
        let f = vm.frames.last_mut().unwrap();
        assert_eq!(f.regs.len(), 4);
        f.regs[2] = Value::Int(9);
    }

    /// Without argument retention the register file is `[params…, Undefined…]`
    /// and the argument list stays empty.
    #[test]
    fn register_call_fills_parameters_then_undefined_tail() {
        let mut vm = make_interpreter();
        let module = make_two_fn_module();
        push_caller(&mut vm, &module);
        let callee = closure_for(&mut vm, 1);
        vm.prepare_register_call(&module, callee, Value::Undefined, 1, None, &[0u32, 1, 2], Some(false))
            .unwrap();
        let f = vm.frames.last().unwrap();
        assert_eq!(f.func, 1);
        assert_eq!(
            f.regs.as_slice(),
            &[Value::Int(7), Value::Int(8), Value::Undefined, Value::Undefined][..],
            "only parameter slots take arguments; the tail is Undefined"
        );
        assert!(f.args.is_empty(), "no argument list was requested");
    }

    /// With argument retention (`arguments` / rest) the FULL argument list is
    /// kept — including the third source that has no parameter slot.
    #[test]
    fn register_call_keeps_the_full_argument_list_when_requested() {
        let mut vm = make_interpreter();
        let module = make_two_fn_module();
        push_caller(&mut vm, &module);
        let callee = closure_for(&mut vm, 1);
        vm.prepare_register_call(&module, callee, Value::Undefined, 1, None, &[0u32, 1, 2], Some(true))
            .unwrap();
        let f = vm.frames.last().unwrap();
        assert_eq!(
            f.regs.as_slice(),
            &[Value::Int(7), Value::Int(8), Value::Undefined, Value::Undefined][..]
        );
        assert_eq!(
            f.args.as_slice(),
            &[Value::Int(7), Value::Int(8), Value::Int(9)][..],
            "the whole argument list must be retained, in order"
        );
    }

    /// Recycled buffers really are re-used: pushing, returning and calling
    /// again must not grow the register file's capacity past the function's
    /// size, and the second call must observe exactly the same register file
    /// (no stale value from the previous callee leaking through).
    #[test]
    fn recycled_register_file_is_reused_and_holds_no_stale_values() {
        let mut vm = make_interpreter();
        let module = make_two_fn_module();
        let mut first_capacity = 0usize;
        for round in 0..3 {
            push_caller(&mut vm, &module);
            let callee = closure_for(&mut vm, 1);
            vm.prepare_register_call(&module, callee, Value::Undefined, 1, None, &[0u32, 1], Some(false))
                .unwrap();
            {
                let f = vm.frames.last().unwrap();
                assert_eq!(
                    f.regs.as_slice(),
                    &[Value::Int(7), Value::Int(8), Value::Undefined, Value::Undefined][..],
                    "round {round}: a recycled buffer must hold no stale value"
                );
                if round == 0 {
                    first_capacity = f.regs.capacity();
                } else {
                    assert_eq!(
                        f.regs.capacity(),
                        first_capacity,
                        "round {round}: the register buffer must be recycled, not reallocated"
                    );
                }
            }
            // Return both frames through the ordinary completion path so the
            // register buffers go back to the pool exactly as a guest `Ret`
            // does.
            let mut callee_frame = vm.frames.pop().unwrap();
            vm.recycle_guest_buffers(&mut callee_frame);
            let mut caller_frame = vm.frames.pop().unwrap();
            vm.recycle_guest_buffers(&mut caller_frame);
        }
    }

    // ---------------------------------------------------------------------
    // `arguments` object construction + closure `name` sharing.
    // ---------------------------------------------------------------------

    /// Two `arguments` objects built from two calls of the SAME arity are two
    /// distinct objects with the SAME shape, layout and values: the
    /// per-(heap, arity, mapping) shape cache may only remove work, never
    /// change the object that is produced.
    #[test]
    fn arguments_objects_of_one_arity_share_one_shape_and_layout() {
        let mut vm = make_interpreter();
        let module = make_two_fn_module();
        let mut seen: Vec<(u32, usize, Vec<String>)> = Vec::new();
        let mut handles: Vec<usize> = Vec::new();
        for round in 0..3 {
            push_caller(&mut vm, &module);
            let callee = closure_for(&mut vm, 1);
            vm.prepare_register_call(&module, callee, Value::Undefined, 1, None, &[0u32, 1, 2], Some(true))
                .unwrap();
            let value = vm.vm_make_arguments(None).unwrap();
            let Value::Object(o) = value else { panic!("arguments must be an object") };
            let (shape_id, fields) = {
                let h = vm.heap.get(o);
                (h.shape_id, h.fields.clone())
            };
            let names = vm
                .heap
                .get_shape(shape_id)
                .map(|s| s.field_names.clone())
                .expect("arguments shape must exist");
            // The argument list is retained in order, then `length`, then the
            // unmapped `callee` poisons, then the iterator key.
            assert_eq!(
                fields[0..3].to_vec(),
                vec![Value::Int(7), Value::Int(8), Value::Int(9)],
                "round {round}: the argument values must be the call's, in order"
            );
            if round == 0 {
                assert_eq!(names[0], "0");
                assert_eq!(names[1], "1");
                assert_eq!(names[2], "2");
                assert_eq!(names[3], "length");
                assert_eq!(names[4], "«get»callee");
                assert_eq!(names[5], "«set»callee");
                assert!(names[6].starts_with("@@symbol:"), "iterator key: {}", names[6]);
            }
            seen.push((shape_id, fields.len(), names));
            handles.push(o.0);
            let _ = vm.frames.pop();
            let _ = vm.frames.pop();
        }
        assert!(
            handles[0] != handles[1] && handles[1] != handles[2],
            "every call must produce its own arguments object, not a shared one"
        );
        for round in 1..seen.len() {
            assert_eq!(
                seen[round], seen[0],
                "round {round}: the cached shape must be identical to the first call's"
            );
        }
    }

    /// A mapped `arguments` (a sloppy callee with parameters) is a DIFFERENT
    /// shape from an unmapped one: the cache is keyed on that distinction, so
    /// the two can never be confused.
    #[test]
    fn mapped_and_unmapped_arguments_have_distinct_shapes() {
        let mut vm = make_interpreter();
        let module = make_two_fn_module();
        push_caller(&mut vm, &module);
        let callee = closure_for(&mut vm, 1);
        vm.prepare_register_call(&module, callee, Value::Undefined, 1, None, &[0u32, 1], Some(true))
            .unwrap();
        let unmapped = match vm.vm_make_arguments(None).unwrap() {
            Value::Object(o) => o,
            _ => panic!("arguments must be an object"),
        };
        let unmapped_shape = vm.heap.get(unmapped).shape_id;

        // A mapped object needs a parameter environment that really owns the
        // parameter name, exactly as the lowerer's sloppy-mode prologue has.
        let env_shape = vm.heap.create_shape(
            "shape+mapped-params".into(),
            vec!["«outer»".to_string(), "a".to_string()],
            vec![crate::vm::helpers::dynamic_field_type(); 2],
            0,
            crate::vm::helpers::object_elem_kind(),
        );
        let env = vm.heap.allocate_fields(env_shape, vec![Value::Null, Value::Int(7)]);
        vm.frames.last_mut().unwrap().env = Some(Value::Object(env));
        let params = vec!["a".to_string()];
        let mapped = match vm.vm_make_arguments(Some(params.as_slice())).unwrap() {
            Value::Object(o) => o,
            _ => panic!("arguments must be an object"),
        };
        let mapped_shape = vm.heap.get(mapped).shape_id;
        assert_ne!(
            unmapped_shape, mapped_shape,
            "a mapped arguments object carries `callee`, an unmapped one carries the poison accessors"
        );
        let names = vm
            .heap
            .get_shape(mapped_shape)
            .map(|s| s.field_names.clone())
            .expect("mapped arguments shape must exist");
        assert!(
            names.iter().any(|n| n == "callee"),
            "mapped arguments must have a `callee` field: {names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "«get»callee"),
            "mapped arguments must NOT carry the poison accessors: {names:?}"
        );
    }

    /// Closure creation hands the `name` property the cached shared string:
    /// two closures of one function are identically shaped and each is a fresh
    /// object, so sharing the string buffer changes no observable value.
    #[test]
    fn closure_creation_reuses_the_cached_name_and_shape() {
        let mut vm = make_interpreter();
        let first = closure_for(&mut vm, 0);
        let second = closure_for(&mut vm, 0);
        let (Value::Object(a), Value::Object(b)) = (&first, &second) else {
            panic!("closures must be objects")
        };
        assert_ne!(a.0, b.0, "each creation must be a fresh object");
        let ha = vm.heap.get(*a).shape_id;
        let hb = vm.heap.get(*b).shape_id;
        assert_eq!(ha, hb, "two closures of one function must share one shape");
        // `closure_meta_for` answers the same `name` string every time.
        let m1 = vm.closure_meta_for(0);
        let m2 = vm.closure_meta_for(0);
        assert_eq!(m1.disp.as_str(), m2.disp.as_str());
    }

    // ---------------------------------------------------------------------
    // Specialised register lane vs the generic frame push.
    //
    // `prepare_register_call` has two bodies (`JX_CALLMACH2`): the specialised
    // `prepare_register_frame` and the generic `prepare_guest_frame`. They are
    // separate functions so the hot lane carries no `new`/`super`/argument-Vec
    // plumbing, which makes it possible for them to DRIFT. This test drives
    // both with the same caller state and operand list and requires every
    // observable frame field to match, so a future edit to one lane cannot
    // silently change what the other pushes.
    // ---------------------------------------------------------------------

    /// Everything about a pushed frame a caller or the GC can observe.
    fn frame_signature(f: &Frame) -> String {
        format!(
            "func={} regs={:?} pc={:?} handlers={:?} pending={:?} this={:?} env={:?} \
             ctor_this={:?} self_closure={:?} yields={:?} args={:?} ctor_class={:?} \
             new_target={:?} super_init={} is_super={} env_stack={:?} tpk={:?}/{:?} \
             mcall={} iter_proto={} coll={} reflect={} iter_close={}/{} promise={} gen={:?} \
             gen_resume={} gen_start={}",
            f.func,
            f.regs,
            f.pc,
            f.handlers,
            f.pending,
            f.this_val,
            f.env,
            f.ctor_this,
            f.self_closure,
            f.yields,
            f.args,
            f.ctor_class,
            f.new_target_override,
            f.super_initialized,
            f.is_super_ctor_call,
            f.env_stack,
            f.tpk_obj,
            f.tpk_stage,
            f.pending_mcall.is_some(),
            f.pending_iter_proto.is_some(),
            f.pending_collection.len(),
            f.pending_reflect.len(),
            f.is_iter_close,
            f.iter_close_throwing,
            f.ret_promise.is_some(),
            f.gen_obj,
            f.is_gen_resume,
            f.gen_start,
        )
    }

    /// Push the callee once through each lane and compare the frames.
    ///
    /// The callee closure is created ONCE and handed to both lanes: it is a
    /// heap handle stored in `self_closure`, so creating a fresh closure per
    /// lane would compare two different handles and the test would fail on an
    /// artifact of its own setup rather than on a lane difference.
    fn compare_lanes(
        vm: &mut Interpreter, module: &BytecodeModule, callee: Value, this_val: Value,
        sources: &[crate::vm::opcodes::Reg], keep: Option<bool>,
    ) -> (String, String) {
        // Lane 1: the specialised body the flag selects by default.
        push_caller(vm, module);
        vm.prepare_register_frame(module, callee.clone(), this_val.clone(), 1, None, sources, keep)
            .expect("specialised lane must push");
        let specialised = frame_signature(vm.frames.last().unwrap());
        let mut f = vm.frames.pop().unwrap();
        vm.recycle_guest_buffers(&mut f);
        // Lane 2: the generic body (`JX_CALLMACH2=0`).
        push_caller(vm, module);
        vm.prepare_guest_frame(module, callee, this_val, None, Vec::new(), None, false, 1, None, Some(sources), keep)
            .expect("generic lane must push");
        let generic = frame_signature(vm.frames.last().unwrap());
        let mut f = vm.frames.pop().unwrap();
        vm.recycle_guest_buffers(&mut f);
        let mut caller_frame = vm.frames.pop().unwrap();
        vm.recycle_guest_buffers(&mut caller_frame);
        (specialised, generic)
    }

    #[test]
    fn specialised_register_lane_pushes_the_same_frame_as_the_generic_lane() {
        let mut vm = make_interpreter();
        let module = make_two_fn_module();
        let receivers = [
            Value::Undefined,
            Value::Null,
            Value::Object(crate::reference::interpreter::ObjectRef(1)),
        ];
        let empty: &[crate::vm::opcodes::Reg] = &[];
        let one: &[crate::vm::opcodes::Reg] = &[0];
        let two: &[crate::vm::opcodes::Reg] = &[0, 1];
        let four: &[crate::vm::opcodes::Reg] = &[0, 1, 2, 3];
        for this_val in receivers {
            for sources in [empty, one, two, four] {
                for keep in [None, Some(false), Some(true)] {
                    let callee = closure_for(&mut vm, 1);
                    let (specialised, generic) =
                        compare_lanes(&mut vm, &module, callee, this_val.clone(), sources, keep);
                    assert_eq!(
                        specialised, generic,
                        "lanes diverged for this={this_val:?} sources={sources:?} keep={keep:?}"
                    );
                }
            }
        }
    }

    /// A primitive receiver is boxed by BOTH lanes (the wrapper is a fresh
    /// heap object, so the handles differ by construction and the comparison
    /// is on the boxed primitive rather than the frame signature).
    #[test]
    fn specialised_register_lane_boxes_a_primitive_receiver_exactly_as_the_generic_lane() {
        let mut vm = make_interpreter();
        let module = make_two_fn_module();
        let mut boxed = Vec::new();
        for lane in 0..2 {
            push_caller(&mut vm, &module);
            let callee = closure_for(&mut vm, 1);
            if lane == 0 {
                vm.prepare_register_frame(&module, callee, Value::Int(5), 1, None, &[0], None)
                    .unwrap();
            } else {
                vm.prepare_guest_frame(&module, callee, Value::Int(5), None, Vec::new(), None, false, 1, None, Some(&[0]), None)
                    .unwrap();
            }
            let this_val = vm.frames.last().unwrap().this_val.clone();
            let mut f = vm.frames.pop().unwrap();
            vm.recycle_guest_buffers(&mut f);
            let mut caller_frame = vm.frames.pop().unwrap();
            vm.recycle_guest_buffers(&mut caller_frame);
            boxed.push(this_val);
        }
        for v in &boxed {
            let Value::Object(o) = v else {
                panic!("a sloppy primitive receiver must be boxed, got {v:?}");
            };
            let h = crate::vm::helpers::heap_get(&vm.heap, *o).unwrap();
            assert_eq!(h.fields.first(), Some(&Value::Int(5)), "boxed primitive must hold 5");
        }
    }

    /// The specialised lane keeps the generic lane's diagnostics: an
    /// out-of-range target and an invalid argument register answer with the
    /// same messages the generic body produces.
    #[test]
    fn specialised_register_lane_keeps_the_generic_diagnostics() {
        let mut vm = make_interpreter();
        let module = make_two_fn_module();
        push_caller(&mut vm, &module);
        let callee = closure_for(&mut vm, 1);
        let e = vm
            .prepare_register_frame(&module, callee.clone(), Value::Undefined, 99, None, &[0], None)
            .unwrap_err();
        assert_eq!(e, "closure target 99 out of range");
        let e = vm
            .prepare_register_frame(&module, callee.clone(), Value::Undefined, 1, None, &[0, 77], None)
            .unwrap_err();
        // The diagnostic text is kind-prefixed: an unprefixed `Err` is a *hard*
        // error in this engine (`js_exception` → None, no handler runs, the
        // driver exits 1), so even an internal register-allocation refusal must
        // reach guest `try/catch` as a catchable TypeError.
        assert_eq!(e, "TypeError: internal call argument register is invalid");
        // The generic lane answers identically for the same inputs.
        let e = vm
            .prepare_guest_frame(&module, callee, Value::Undefined, None, Vec::new(), None, false, 99, None, Some(&[0]), None)
            .unwrap_err();
        assert_eq!(e, "closure target 99 out of range");
    }

    /// The specialised lane must be what the DEFAULT binary runs: an A/B
    /// against a lane that never fires measures nothing. (Under
    /// `JX_CALLMACH2=0` — the opt-out arm — there is nothing to pin.)
    #[test]
    fn the_specialised_register_lane_is_the_default_and_really_fires() {
        if !callmach2_enabled() {
            return;
        }
        let before = REGISTER_LANE_HITS.load(std::sync::atomic::Ordering::Relaxed);
        let mut vm = make_interpreter();
        let module = make_two_fn_module();
        push_caller(&mut vm, &module);
        let callee = closure_for(&mut vm, 1);
        vm.prepare_register_call(&module, callee, Value::Undefined, 1, None, &[0, 1], Some(false))
            .unwrap();
        assert!(
            REGISTER_LANE_HITS.load(std::sync::atomic::Ordering::Relaxed) > before,
            "prepare_register_call must take the specialised lane by default"
        );
        let mut f = vm.frames.pop().unwrap();
        vm.recycle_guest_buffers(&mut f);
        let mut caller_frame = vm.frames.pop().unwrap();
        vm.recycle_guest_buffers(&mut caller_frame);
    }

    // ---------------------------------------------------------------------
    // Specialised argument-vector lane vs the generic frame push.
    //
    // `prepare_value_frame` and `prepare_guest_frame(sources: None, ..)` are
    // separate bodies for the same frame, so they can DRIFT. This drives both
    // with identical state and requires every observable frame field to match.
    // ---------------------------------------------------------------------

    /// Push the callee once through each lane and compare the frames.
    fn compare_value_lanes(
        vm: &mut Interpreter, module: &BytecodeModule, callee: Value, this_val: Value,
        args: Vec<Value>, keep: Option<bool>,
    ) -> (String, String) {
        push_caller(vm, module);
        vm.prepare_value_frame(module, callee.clone(), this_val.clone(), args.clone(), 1, None, keep)
            .expect("argument-vector lane must push");
        let specialised = frame_signature(vm.frames.last().unwrap());
        let mut f = vm.frames.pop().unwrap();
        vm.recycle_guest_buffers(&mut f);
        push_caller(vm, module);
        vm.prepare_guest_frame(module, callee, this_val, None, args, None, false, 1, None, None, keep)
            .expect("generic lane must push");
        let generic = frame_signature(vm.frames.last().unwrap());
        let mut f = vm.frames.pop().unwrap();
        vm.recycle_guest_buffers(&mut f);
        let mut caller_frame = vm.frames.pop().unwrap();
        vm.recycle_guest_buffers(&mut caller_frame);
        (specialised, generic)
    }

    #[test]
    fn value_lane_pushes_the_same_frame_as_the_generic_lane() {
        let mut vm = make_interpreter();
        let module = make_two_fn_module();
        let recv = Value::Object(crate::reference::interpreter::ObjectRef(1));
        let receivers = [Value::Undefined, Value::Null, recv.clone()];
        let arg_sets: [Vec<Value>; 4] = [
            vec![],
            vec![Value::Int(7)],
            vec![Value::Int(7), Value::Int(8)],
            vec![Value::Int(7), Value::Int(8), recv.clone(), Value::Undefined],
        ];
        for this_val in receivers {
            for args in &arg_sets {
                for keep in [None, Some(false), Some(true)] {
                    let callee = closure_for(&mut vm, 1);
                    let (specialised, generic) =
                        compare_value_lanes(&mut vm, &module, callee, this_val.clone(), args.to_vec(), keep);
                    assert_eq!(
                        specialised, generic,
                        "lanes diverged for this={this_val:?} args={args:?} keep={keep:?}"
                    );
                }
            }
        }
    }

    /// The lane keeps the generic body's diagnostics.
    #[test]
    fn value_lane_keeps_the_generic_diagnostics() {
        let mut vm = make_interpreter();
        let module = make_two_fn_module();
        let callee = closure_for(&mut vm, 1);
        let e = vm
            .prepare_value_frame(&module, callee, Value::Undefined, vec![], 99, None, None)
            .unwrap_err();
        assert_eq!(e, "closure target 99 out of range");
    }

    /// The lane must be what the DEFAULT binary runs (`JX_CALLMACH4=0` is the
    /// opt-out arm, where there is nothing to pin).
    #[test]
    fn the_value_lane_is_the_default_and_really_fires() {
        if !callmach4_enabled() {
            return;
        }
        let before = VALUE_LANE_HITS.load(std::sync::atomic::Ordering::Relaxed);
        let mut vm = make_interpreter();
        let module = make_two_fn_module();
        push_caller(&mut vm, &module);
        let callee = closure_for(&mut vm, 1);
        vm.prepare_call(&module, callee, Value::Undefined, None, vec![Value::Int(7), Value::Int(8)])
            .unwrap();
        assert!(
            VALUE_LANE_HITS.load(std::sync::atomic::Ordering::Relaxed) > before,
            "prepare_call must take the argument-vector lane by default"
        );
        let mut f = vm.frames.pop().unwrap();
        vm.recycle_guest_buffers(&mut f);
        let mut caller_frame = vm.frames.pop().unwrap();
        vm.recycle_guest_buffers(&mut caller_frame);
    }

    // -----------------------------------------------------------------
    // Global-environment own-data read (the callee-name read on every call
    // to a top-level function). The fast path is only sound if it answers
    // exactly what the canonical walk answers, so these pin the four ways it
    // must REFUSE (a TDZ binding, a Proxy record, an accessor descriptor, a
    // compiler-private name) as well as the one way it may answer.
    // -----------------------------------------------------------------

    /// A global environment record: `«this»` first (the record marker
    /// `env_is_record` requires), then `data`. The shape name is a
    /// transition-style `shape+…`, exactly the family an own-property
    /// transition on the real global object produces.
    fn global_env_record(vm: &mut Interpreter, extra: &[&str], values: Vec<Value>) -> ObjectRef {
        let mut names = vec!["«this»".to_string(), "data".to_string()];
        names.extend(extra.iter().map(|s| s.to_string()));
        let shape = vm.heap.create_shape(
            "shape+data".into(),
            names,
            vec![crate::vm::helpers::dynamic_field_type(); values.len()],
            0,
            crate::vm::helpers::object_elem_kind(),
        );
        let g = vm.heap.allocate_fields(shape, values);
        vm.global_env = Some(Value::Object(g));
        g
    }

    #[test]
    fn global_env_own_data_read_answers_the_own_binding() {
        let mut vm = Interpreter::new();
        let g = global_env_record(&mut vm, &[], vec![Value::Undefined, Value::Int(41)]);
        assert_eq!(
            vm.env_global_own_data_read(g, "data"),
            Some(Value::Int(41)),
            "an own data binding must be served"
        );
        // The canonical walk reaches the same own slot through its own
        // predicate, so both agree on the value.
        assert_eq!(
            vm.vm_get_prop_ref(&Value::Object(g), &Value::String("data".into()))
                .unwrap(),
            Value::Int(41)
        );
        // A name the record does not bind keeps the walk.
        assert_eq!(vm.env_global_own_data_read(g, "absent"), None);
        // A compiler-private name is never a guest binding.
        assert_eq!(vm.env_global_own_data_read(g, "«this»"), None);
    }

    #[test]
    fn global_env_own_data_read_refuses_an_uninitialised_binding() {
        let mut vm = Interpreter::new();
        let g = global_env_record(&mut vm, &[], vec![Value::Undefined, Value::TdzSentinel]);
        assert_eq!(
            vm.env_global_own_data_read(g, "data"),
            None,
            "a TDZ sentinel is a ReferenceError, never a value"
        );
        // And the canonical walk really does raise it. (`EnvGet` has no
        // `Debug`, so the error is taken by `match`, not `unwrap_err`.)
        let err = match vm.env_lookup_from(
            None,
            None,
            Value::String("data".into()),
            false,
            Some(Value::Object(g)),
        ) {
            Ok(_) => panic!("an uninitialised binding must never answer a value"),
            Err(e) => e,
        };
        assert!(
            err.starts_with("ReferenceError: Cannot access 'data'"),
            "uninitialised read must stay a ReferenceError, got {err}"
        );
    }

    #[test]
    fn global_env_own_data_read_refuses_a_proxy_record() {
        let mut vm = Interpreter::new();
        let g = global_env_record(&mut vm, &[], vec![Value::Undefined, Value::Int(7)]);
        vm.heap.get_mut(g).flags |= crate::runtime::object::PROXY_INSTANCE;
        assert_eq!(
            vm.env_global_own_data_read(g, "data"),
            None,
            "a Proxy record must go through the proxy path"
        );
    }

    #[test]
    fn global_env_own_data_read_refuses_an_accessor_descriptor() {
        let mut vm = Interpreter::new();
        // `data` AND its `«get»data` marker row: the canonical accessor gate
        // admits the name only because a `property_attrs` row exists, and
        // with the row the fast path must keep the walk.
        let g = global_env_record(
            &mut vm,
            &["«get»data"],
            vec![Value::Undefined, Value::Int(5), Value::Int(99)],
        );
        vm.property_attrs.insert((g.0, "data".into()), (true, false, false));
        assert_eq!(
            vm.env_global_own_data_read(g, "data"),
            None,
            "an accessor descriptor must run its getter"
        );
    }

    // -----------------------------------------------------------------
    // 2026-12-25: `env_chain_probe` is split into a resolver plus a resolved
    // tail, and `tier1_plain_env_read` enters the tail with the `(heap object,
    // shape, record-ness, slots)` it already holds instead of making the probe
    // re-derive all four. These two tests pin the two halves of that
    // equivalence; a divergence here is a WRONG BINDING, not a slow path.
    // -----------------------------------------------------------------

    /// An env-shaped object with an arbitrary field list, for the probe tests.
    fn env_record(
        vm: &mut Interpreter,
        shape_name: &str,
        fields: &[&str],
        values: Vec<Value>,
    ) -> ObjectRef {
        let shape = vm.heap.create_shape(
            shape_name.into(),
            fields.iter().map(|f| f.to_string()).collect(),
            vec![crate::vm::helpers::dynamic_field_type(); values.len()],
            0,
            crate::vm::helpers::object_elem_kind(),
        );
        vm.heap.allocate_fields(shape, values)
    }

    /// `EnvChainProbe` carries no `PartialEq`; compare its shape and payload.
    fn probe_tag(p: EnvChainProbe) -> (u8, Option<Value>, usize) {
        match p {
            EnvChainProbe::With(v) => (0, Some(v), usize::MAX),
            EnvChainProbe::Own(v, slot) => (1, Some(v), slot),
            EnvChainProbe::AbsentRecord => (2, None, 0),
            EnvChainProbe::Other => (3, None, 0),
        }
    }

    /// The one-scan answer for a small shape must be the slot cache's answer,
    /// because the caller now uses the scan where it used to probe the cache.
    #[test]
    fn small_shape_scan_agrees_with_the_slot_cache() {
        let mut vm = Interpreter::new();
        let kinds = crate::vm::helpers::object_elem_kind();
        let name = Value::String("x".into());
        let cases: Vec<Vec<&str>> = vec![
            vec!["«outer»", "x"],
            vec!["«outer»", "«with»", "x"],
            // A malformed record: the with marker is not at position zero.
            vec!["«outer»", "x", "«with»"],
            // Duplicate names: first duplicate wins in both representations.
            vec!["«outer»", "x", "x"],
            vec!["a", "b", "c", "d", "e", "f", "g", "h"],
            vec!["«outer»", "a", "b", "c", "d", "e", "f", "«with»"],
        ];
        for fields in cases {
            let id = vm.heap.create_shape(
                "shape+t".into(),
                fields.iter().map(|f| f.to_string()).collect(),
                vec![crate::vm::helpers::dynamic_field_type(); fields.len()],
                0,
                kinds,
            );
            let shape = vm.heap.get_shape(id).expect("shape");
            let (with_slot, own_slot) =
                env_shape_scan(shape, &name).expect("a <= 8 field shape must scan");
            assert_eq!(
                with_slot,
                crate::vm::ops_objects::cached_own_field_slot(&vm.heap, shape, "«with»"),
                "with marker disagrees for {fields:?}"
            );
            assert_eq!(
                own_slot,
                crate::vm::ops_objects::cached_own_field_slot(&vm.heap, shape, "x"),
                "own slot disagrees for {fields:?}"
            );
        }
        // Above the scan threshold the callers fall back to the slot cache.
        let big: Vec<&str> = vec![
            "«outer»", "a", "b", "c", "d", "e", "f", "g", "h", "i", "«with»", "x",
        ];
        let id = vm.heap.create_shape(
            "shape+big".into(),
            big.iter().map(|f| f.to_string()).collect(),
            vec![crate::vm::helpers::dynamic_field_type(); big.len()],
            0,
            kinds,
        );
        let shape = vm.heap.get_shape(id).expect("shape");
        assert!(env_shape_scan(shape, &name).is_none());
        let slots = env_shape_slots(&vm.heap, shape, &name);
        assert!(!slots.scanned);
        assert_eq!(
            slots.with_slot,
            crate::vm::ops_objects::cached_own_field_slot(&vm.heap, shape, "«with»")
        );
    }

    /// The resolved tail, entered with what the caller already resolved, must
    /// answer exactly what the public probe answers when it resolves them
    /// itself — for every admission outcome, not just the answering one.
    #[test]
    fn resolved_env_probe_matches_the_public_probe() {
        let mut vm = Interpreter::new();
        let own = env_record(&mut vm, "shape+x", &["«outer»", "x"], vec![Value::Null, Value::Int(5)]);
        let absent = env_record(&mut vm, "shape+y", &["«outer»", "y"], vec![Value::Null, Value::Int(6)]);
        let with = env_record(
            &mut vm,
            "shape+w",
            &["«outer»", "«with»", "x"],
            vec![Value::Null, Value::Int(9), Value::Int(5)],
        );
        let accessor = env_record(
            &mut vm,
            "shape+a",
            &["«outer»", "x", "«get»x"],
            vec![Value::Null, Value::Int(5), Value::Int(1)],
        );
        let plain = env_record(&mut vm, "Object", &["a", "b"], vec![Value::Int(1), Value::Int(2)]);
        let tdz = env_record(
            &mut vm,
            "shape+tdz",
            &["«outer»", "x"],
            vec![Value::Null, Value::TdzSentinel],
        );
        let big = env_record(
            &mut vm,
            "shape+big",
            &["«outer»", "a", "b", "c", "d", "x", "f", "g", "h", "i", "«with»", "j"],
            vec![Value::Null, Value::Int(0), Value::Int(0), Value::Int(0), Value::Int(0),
                 Value::Int(7), Value::Int(0), Value::Int(0), Value::Int(0), Value::Int(0),
                 Value::Int(11), Value::Int(0)],
        );
        let dup = env_record(&mut vm, "shape+d", &["«outer»", "x", "x"], vec![Value::Null, Value::Int(3), Value::Int(4)]);
        let proxy = env_record(&mut vm, "shape+p", &["«outer»", "x"], vec![Value::Null, Value::Int(5)]);
        vm.heap.get_mut(proxy).flags |= crate::runtime::object::PROXY_INSTANCE;

        let x = Value::String("x".into());
        let cases: Vec<(ObjectRef, Value)> = vec![
            (own, x.clone()),
            (absent, x.clone()),
            (with, x.clone()),
            (accessor, x.clone()),
            (plain, x.clone()),
            (tdz, x.clone()),
            (big, x.clone()),
            (dup, x.clone()),
            (proxy, x.clone()),
            // A non-String name never answers, in either entry point.
            (own, Value::Int(1)),
            (own, Value::String("«this»".into())),
        ];
        for (o, name) in cases {
            let public = vm.env_chain_probe(o, &name, false).unwrap();
            let (h, shape, record, slots) = {
                let h = vm.heap.get(o);
                let shape = vm.heap.get_shape(h.shape_id).expect("shape");
                let record = vm.env_is_record(o, shape);
                let slots = env_shape_slots(&vm.heap, shape, &name);
                (h, shape, record, slots)
            };
            let resolved = vm.env_chain_probe_resolved(&name, h, shape, record, false, slots);
            assert_eq!(
                probe_tag(public),
                probe_tag(resolved),
                "the resolved tail diverged for {:?} on {:?}",
                o.0,
                name
            );
        }
    }
}
