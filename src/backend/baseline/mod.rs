//! Tier-1 baseline native execution (BASELINE R3-R4, `backend/baseline`).
//!
//! A cheap bytecode -> machine-code compiler in the Sparkplug spirit. It
//! exists to answer one question with evidence: *how much of the JX-VM's
//! generic execution cost is dispatch, and how much is semantics?* Tier 1
//! keeps every semantic decision inside the JX-VM and its shared runtime
//! helpers, and removes only the interpreter loop.
//!
//! What it does:
//!
//!  * lowers a **verified** `BytecodeFunction` linearly to x86-64 machine
//!    code (no PC-SSA, no SPP, no LLVM);
//!  * runs on the **same frame object** the interpreter uses, so the GC root
//!    census, the call-depth limit and `prepare_call`'s `this`/environment
//!    binding are the VM's own, not a re-implementation;
//!  * inlines the scalar fast paths (`Int`/`Float` arithmetic, comparisons,
//!    branches, constants, moves) behind runtime guards on the live value;
//!  * lowers **every** other operation — including every opcode the emitter
//!    does not know — to a call into the shared runtime. An unknown opcode
//!    is never a refusal: `jx_bl_vm_op` executes exactly that one operation
//!    on the JX-VM with the frame's exact register state and writes the
//!    result back, so execution continues natively at the next instruction.
//!    Nothing is replayed from function entry.
//!  * polls the collector at every helper call that can allocate. Because
//!    the frame is a live `Interpreter::frames` entry, the precise stack map
//!    is the register file itself.
//!
//! Tier 1 is **off by default**. `JX_BASELINE_NATIVE=1` opts in; with the
//! flag unset nothing in this module runs and behaviour is byte-identical to
//! the VM-only path.

/// `JX_BL_DEBUG`-gated diagnostic — the **only** way this module prints.
///
/// Hard constraint #2 ("no stray `println!`/`eprintln!` in `src/`") is
/// enforced by `tests/constraint_hygiene.rs` and
/// `tiers::t1_speculative::tests::test_no_ungated_eprintln`, which require
/// every print to sit under an env-var check. Routing every trace through this
/// macro keeps that gate in one audited place, so a diagnostic site cannot
/// print by accident and the flag stays the single switch.
///
/// The flag is the one [`baseline_debug_enabled`] caches (`JX_BL_DEBUG`). The
/// cached check runs first, so with the flag unset the environment is not read
/// again and the arguments are not evaluated: printing is off by default and
/// costs a cached `bool` load. Defined before `mod emitter;` so the emitter
/// (a child module) sees it through textual macro scope.
macro_rules! bl_trace {
    ($($arg:tt)*) => {{
        if $crate::backend::baseline::baseline_debug_enabled()
            && std::env::var_os("JX_BL_DEBUG").is_some()
        {
            eprintln!($($arg)*);
        }
    }};
}

/// Environment switch for the `[[SourceText]]` probe (`JX_BL_SRC_PROBE=1`).
///
/// Diagnostic only (`JX_BL_DEBUG=1` must also be set, like every other
/// `bl_trace!` site). At the first few runtime-handler parks it prints, for
/// the module the interpreter is *running* and for the module this unit was
/// compiled from, each function's id, name, `vm::fn_source::fn_fingerprint`
/// and whether the interpreter's retained-text table answers for it.
///
/// It exists because a park is the one place the tier swaps the interpreter's
/// `module` (a clone of the arena plus one synthetic body), and a
/// `Function.prototype.toString` answered from inside the swap must still find
/// the same retained text the JX-VM finds. Set the flag to read the table
/// state; nothing is printed otherwise.
pub const SRC_PROBE_ENV: &str = "JX_BL_SRC_PROBE";

/// Is the `[[SourceText]]` probe on? (See [`SRC_PROBE_ENV`].)
pub fn src_probe_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os(SRC_PROBE_ENV).is_some())
}

/// Print the retained-text table against both modules (see [`SRC_PROBE_ENV`]).
fn src_probe(interp: &Interpreter, unit_module: &BytecodeModule, pc: Pc, instr: &Instr) {
    const MAX: usize = 10;
    bl_trace!(
        "SRC park={} pc={pc:?} table_entries={} unit_len={} entry={}",
        C_VM_OP_CALLS.value(),
        interp.eval_cache.fn_source_count(),
        unit_module.functions.len(),
        unit_module.entry
    );
    src_probe_matrix(interp, unit_module, "unit", MAX);
    let live: &[BytecodeFunction] = match interp.module.as_ref() {
        Some(m) => &m.functions,
        None => &[],
    };
    if !std::ptr::eq(live.as_ptr(), unit_module.functions.as_ptr()) {
        if let Some(m) = interp.module.as_ref() {
            src_probe_matrix(interp, m, "live", MAX);
        }
    }
    // The receiver of a method call: which callable the parked operation is
    // about to ask for a [[SourceText]], and which fid it names.
    let reg = match instr {
        Instr::CallMethodConst { obj, .. } => Some(*obj),
        Instr::CallThis { callee, .. } => Some(*callee),
        _ => None,
    };
    if let Some(r) = reg {
        if let Some(v) = interp.frames.last().and_then(|f| f.regs.get(r as usize)) {
            bl_trace!(
                "SRC receiver reg={r} value={v:?} closure_fid={:?}",
                closure_fid(interp, v)
            );
            if let Some(fid) = closure_fid(interp, v) {
                let f = unit_module.functions.get(fid);
                bl_trace!(
                    "SRC receiver fid={fid} unit_func={:?} text={:?}",
                    f.map(|f| f.name.as_str()),
                    f.and_then(|f| interp.eval_cache.fn_source(fid as u32, f))
                        .as_deref()
                );
            }
        }
    }
}

/// One module's worth of the `[[SourceText]]` probe: per function id, the
/// structural fingerprint the table validates against, the shape facts that
/// fingerprint covers, and — for every *other* function id — whether an entry
/// answers. A cross-fid hit names the exact function an entry was registered
/// for, which is what pins a mis-registered or mis-anchored table.
fn src_probe_matrix(interp: &Interpreter, module: &BytecodeModule, label: &str, max: usize) {
    use crate::vm::fn_source::fn_fingerprint;
    for (i, f) in module.functions.iter().enumerate().take(max) {
        let mut hits: Vec<String> = Vec::new();
        for j in 0..module.functions.len().min(max) {
            if let Some(t) = interp.eval_cache.fn_source(j as u32, f) {
                hits.push(format!("{j}={t:?}"));
            }
        }
        bl_trace!(
            "SRC {label} fid={i} name={} fp={:016x} regs={} blocks={:?} consts={} hits=[{}]",
            f.name,
            fn_fingerprint(f),
            f.register_count,
            f.blocks.iter().map(|b| b.instrs.len()).collect::<Vec<_>>(),
            f.constants.len(),
            hits.join(" ")
        );
    }
}

pub mod emitter;
pub mod frame;

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use self::emitter::{
    compile_function, CompiledFunction, HelperAddrs, IcEntry, KEY_REG_NONE, SITE_NONE,
};
pub use self::emitter::ValueLayout;
use self::frame::{
    pack_pc, NativeCtx, CTX_OFF_CONSTS, CTX_OFF_ENTRIES, CTX_OFF_ENTRIES_LEN, CTX_OFF_FRAME,
    CTX_OFF_INTERP, CTX_OFF_MODULE, CTX_OFF_REGS, CTX_OFF_REGS_LEN, CTX_OFF_RESULT, CTX_OFF_STATUS,
    CTX_OFF_THROWN, CTX_OFF_UNIT, CTX_OFF_UNWIND_TARGET, ST_COMPLETED, ST_DECLINE, ST_OK,
    ST_THROWN,
};
use crate::runtime::value::{CanonicalRoot, Heap, ObjectRef, Value};
use crate::vm::{BytecodeFunction, BytecodeModule, Constant, Instr, Opcode, Pc};
use crate::vm::{BlockId, Handler, MarkerKind};
use crate::vm::exceptions::{self, Completion, UnwindPlan};
use crate::vm::helpers::{
    gc_maybe_collect, heap_get, heap_get_mut, is_private_key, wrapper_prim, BitOp, CmpOp, NumOp,
    FLAG_ARRAY,
};
use crate::vm::interpreter::{BaselineTail, Frame, Interpreter, VerifiedBaselineOperation};
use crate::vm::verify::verify_module;

/// Environment flag that enables Tier-1 native execution.
pub const ENV_FLAG: &str = "JX_BASELINE_NATIVE";

// Debug configuration is fixed on first use. Avoid a process environment
// lookup on every guest call and runtime operation.
#[inline]
pub(super) fn baseline_debug_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("JX_BL_DEBUG").is_some())
}

/// Environment switch for **unbounded** per-park diagnostics (see
/// [`park_trace_this_park`]).
///
/// * unset — **default**: `JX_BL_DEBUG=1` keeps the per-park trace *bounded*
///   (the first [`PARK_TRACE_HEAD`] parks in full, then one sample per
///   [`PARK_TRACE_EVERY`] parks);
/// * `1` — unbounded, one trace per park (only sane on a program with few
///   parks);
/// * `0` — no per-park trace at all, while the one-shot diagnostics stay on.
pub const PARK_TRACE_FULL_ENV: &str = "JX_BL_DEBUG_PARKS";

/// How many parks print their trace in full in the bounded (default) form.
const PARK_TRACE_HEAD: u64 = 4;

/// One sampled park every this many in the bounded (default) form.
const PARK_TRACE_EVERY: u64 = 65_536;

/// May **this park** print its diagnostics?
///
/// `JX_BL_DEBUG=1` opens the diagnostic sites, but a park-dominated program
/// pays one park per delegated bytecode operation (`bench/strings.js`:
/// 5 016 187 parks). Printing every park — the transfer line, the re-entry
/// line and the whole register file, which renders guest strings verbatim —
/// wrote **35 GB of stderr in 250 s** (~7 KB per park) and was itself the
/// reason a debug run could not finish.
///
/// So the per-park form is **aggregated** by default: the first
/// [`PARK_TRACE_HEAD`] parks print in full, then one park in every
/// [`PARK_TRACE_EVERY`] does — each sampled line carrying the running park
/// total ([`C_VM_OP_CALLS`]), which is the aggregate a per-park trace was only
/// ever used to reconstruct. `JX_BL_DEBUG_PARKS=1` restores the unbounded
/// form; `JX_BL_DEBUG_PARKS=0` silences the per-park sites while keeping the
/// one-shot ones.
///
/// Cost with `JX_BL_DEBUG` unset: one cached `bool` load and a not-taken
/// branch — off the measured park path (a park is 18–40 µs).
#[inline]
pub(super) fn park_trace_this_park() -> bool {
    if !baseline_debug_enabled() {
        return false;
    }
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    // 0 = silent, 1 = bounded/aggregated, 2 = every park.
    let level = *LEVEL.get_or_init(|| per_trace_level());
    match level {
        0 => false,
        2 => true,
        _ => {
            static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            bounded_sample(&SEEN)
        }
    }
}

/// May **this native call** print its diagnostic?
///
/// The call-path one-liners (`DBG jx_bl_call`, `DBG closure_fid`) fire once per
/// call — which a park-dominated workload makes millions of times, on exactly
/// the same hot path. They share the park trace's bounded/aggregated policy but
/// keep their own sample counter, so one decision is still taken per park.
#[inline]
pub(super) fn call_trace_this_call() -> bool {
    if !baseline_debug_enabled() {
        return false;
    }
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *LEVEL.get_or_init(per_trace_level) {
        0 => false,
        2 => true,
        _ => {
            static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            bounded_sample(&SEEN)
        }
    }
}

/// The shared bounded/aggregated sampling rule: the first
/// [`PARK_TRACE_HEAD`] events, then one in every [`PARK_TRACE_EVERY`].
#[inline]
fn bounded_sample(seen: &std::sync::atomic::AtomicU64) -> bool {
    let n = seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    n < PARK_TRACE_HEAD || n % PARK_TRACE_EVERY == 0
}

/// 0 = no per-event trace, 1 = bounded/aggregated, 2 = every event.
fn per_trace_level() -> u8 {
    match std::env::var_os(PARK_TRACE_FULL_ENV) {
        None => 1,
        Some(v) => {
            let s = v.to_string_lossy();
            if s == "0"
                || s.eq_ignore_ascii_case("false")
                || s.eq_ignore_ascii_case("off")
                || s.eq_ignore_ascii_case("no")
            {
                0
            } else {
                2
            }
        }
    }
}

// Opt-in sampling wrappers are installed at compilation only. Times are
// inclusive of nested helpers and guest execution, and are sampled wall time.
const HELPER_CATEGORIES: usize = 11;
thread_local! {
    static HELPER_SAMPLE_SEQUENCE: Cell<u64> = const { Cell::new(0) };
    // Each active sample records the time spent in its immediate children.
    static HELPER_SAMPLE_STACK: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}
static HELPER_SAMPLE_COUNTS: [std::sync::atomic::AtomicU64; HELPER_CATEGORIES] =
    [const { std::sync::atomic::AtomicU64::new(0) }; HELPER_CATEGORIES];
static HELPER_SAMPLE_NANOS: [std::sync::atomic::AtomicU64; HELPER_CATEGORIES] =
    [const { std::sync::atomic::AtomicU64::new(0) }; HELPER_CATEGORIES];
static HELPER_EXCLUSIVE_NANOS: [std::sync::atomic::AtomicU64; HELPER_CATEGORIES] =
    [const { std::sync::atomic::AtomicU64::new(0) }; HELPER_CATEGORIES];

struct HelperSample<const CATEGORY: usize>(Option<std::time::Instant>);
impl<const CATEGORY: usize> HelperSample<CATEGORY> {
    #[inline]
    fn begin() -> Self {
        let nested = HELPER_SAMPLE_STACK.with(|stack| !stack.borrow().is_empty());
        let sample = nested || HELPER_SAMPLE_SEQUENCE.with(|seq| {
            let n = seq.get().wrapping_add(1);
            seq.set(n);
            let mut z = n.wrapping_add(0x9e3779b97f4a7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            (z ^ (z >> 31)) & 1023 == 0
        });
        if sample {
            HELPER_SAMPLE_STACK.with(|stack| stack.borrow_mut().push(0));
            Self(Some(std::time::Instant::now()))
        } else {
            Self(None)
        }
    }

    #[inline]
    fn nested() -> Self {
        if HELPER_SAMPLE_STACK.with(|stack| !stack.borrow().is_empty()) {
            HELPER_SAMPLE_STACK.with(|stack| stack.borrow_mut().push(0));
            Self(Some(std::time::Instant::now()))
        } else {
            Self(None)
        }
    }
}
impl<const CATEGORY: usize> Drop for HelperSample<CATEGORY> {
    fn drop(&mut self) {
        if let Some(start) = self.0 {
            use std::sync::atomic::Ordering::Relaxed;
            let elapsed = start.elapsed().as_nanos() as u64;
            let children = HELPER_SAMPLE_STACK.with(|stack| {
                let mut stack = stack.borrow_mut();
                let children = stack.pop().unwrap_or(0);
                if let Some(parent) = stack.last_mut() {
                    *parent = parent.saturating_add(elapsed);
                }
                children
            });
            HELPER_SAMPLE_COUNTS[CATEGORY].fetch_add(1, Relaxed);
            HELPER_SAMPLE_NANOS[CATEGORY].fetch_add(elapsed, Relaxed);
            HELPER_EXCLUSIVE_NANOS[CATEGORY].fetch_add(elapsed.saturating_sub(children), Relaxed);
        }
    }
}

/// Inclusive sampled wall time for call, operation, property load, property
/// store and lexical helpers, respectively.
pub fn helper_time_samples() -> [(u64, u64); 5] {
    use std::sync::atomic::Ordering::Relaxed;
    std::array::from_fn(|i| (
        HELPER_SAMPLE_COUNTS[i].load(Relaxed),
        HELPER_SAMPLE_NANOS[i].load(Relaxed),
    ))
}

/// Sample count, inclusive nanoseconds and exclusive nanoseconds. Categories
/// are call, operation, load, store, lexical, method resolution, call
/// preparation, arguments, value copy, frame synchronization and guest execution.
pub fn helper_time_details() -> [(u64, u64, u64); HELPER_CATEGORIES] {
    use std::sync::atomic::Ordering::Relaxed;
    std::array::from_fn(|i| (
        HELPER_SAMPLE_COUNTS[i].load(Relaxed),
        HELPER_SAMPLE_NANOS[i].load(Relaxed),
        HELPER_EXCLUSIVE_NANOS[i].load(Relaxed),
    ))
}


/// The own data field of the global record the shared runtime handler parks the
/// register transfer object in.
///
/// An **engine-internal** `«…»` name, not a guest property name, so that the
/// parked operation's arbitrary guest code cannot see or harden it: the VM's
/// own-key enumeration (`own_string_names`, hence `getOwnPropertyNames`,
/// `Reflect.ownKeys`, `Object.keys`, spread, `JSON.stringify`, `for-in`) skips
/// `«`-prefixed fields, and so does the integrity key walk
/// (`ordinary_integrity_keys`, hence `Object.seal`, `freeze`,
/// `preventExtensions`, `isSealed`, `isFrozen`). That invisibility is what makes
/// `Object.isSealed|isFrozen(globalThis)` answer *correctly* when the predicate
/// itself is evaluated from inside another park (the predicate is a builtin call,
/// so it parks too, and the slot is published while it runs).
///
/// Invisibility is **not** what makes the channel seal-proof — two other rules
/// do (see the channel overview and [`transport_set_cached`]): the removal is
/// unconditional (identity-gated, attributes never consulted), and publishing
/// does not consult `[[Extensible]]`.
///
/// The name is also why every removal must land the record on
/// [`PLAIN_SHAPE_NAME`]: `Shape::name` for the record is derived from this key
/// by the engine's own property delete (`format!("shape-{HOLDER_KEY}")`), and a
/// `shape-…` descriptor outside `is_ordinary_shape`'s admitted family makes the
/// *global-variable* store lane decline — a record left on
/// `shape-«baseline-frame»` cost `vm_op_calls 14010 → 22686 (+62 %)` on property
/// churn. [`canonicalize_plain_shape`] moves the record back onto the admitted
/// descriptor after any removal that would otherwise leave it there.
pub const HOLDER_KEY: &str = "«baseline-frame»";

/// The transfer-object property the synthetic catch-all handler sets to
/// `true` when the parked operation threw, and the property that carries the
/// caught value. `«…»`-prefixed internal names, read back only by
/// [`vm_op_inner`] on the holder object it created itself.
pub const THROWN_MARKER_KEY: &str = "«baseline-thrown»";
/// See [`THROWN_MARKER_KEY`].
pub const THROWN_VALUE_KEY: &str = "«baseline-thrown-val»";

/// The name of the synthetic body a parked operation runs as (see
/// [`build_resume_module`]). A sloppy caller's body carries exactly this name;
/// a strict caller's body carries the same display name wrapped in the
/// lowerer's `«meta:…»` strict marker, so the VM's own `cur_strict` answers for
/// the *parked* function rather than for this stand-in (see
/// [`synthetic_op_name`]).
pub const SYNTHETIC_OP_NAME: &str = "«baseline-op»";

/// The name for the synthetic operation body of `func`.
///
/// `Interpreter::cur_strict` reads the running frame's function name marker
/// (`«meta:{namelen}:{display}:{length}:{strict};»`, stamped by the lowerer on
/// every guest function), and a parked operation runs as the synthetic body —
/// so without the marker every strict-mode rule the VM implements *inside* an
/// operation was answered as the SLOPPY no-op on the native tier. Measured
/// (node 22.24.0 / `--tier=vm-only` / `JX_GRANULAR_FALLBACK=1` per-function
/// native, same program):
///
/// ```text
/// "use strict";
/// var o={}; Object.defineProperty(o,"x",{value:1,writable:false});
/// o.x = 2;                       // node + VM: TypeError, value stays 1
/// ```
///
/// answered `no-throw:1` natively (a silently-ignored sloppy write). The same
/// measurement found the whole strict-mode family broken the same way, and all
/// of it is answered correctly by carrying the caller's strictness:
///
/// * a write to a non-writable own data property (`TypeError`),
/// * an add to a frozen / sealed / `preventExtensions`'d object (`TypeError`),
/// * a write through a getter-only accessor, own or inherited (`TypeError`),
/// * a write shadowing an inherited non-writable data property (`TypeError`),
/// * `delete` of a non-configurable property (`TypeError`),
/// * a write to a function's non-writable `name` (`TypeError`),
/// * a computed-key write, an array element write and an array `length` write
///   on a frozen / read-only target (`TypeError`),
/// * a Proxy `set`/`deleteProperty` trap that answers `false` (`TypeError`).
///
/// The VM's own `[[Set]]`/`[[Delete]]`/proxy paths raise the exact error once
/// the frame reports strict, and the synthetic catch-all handler hands that
/// thrown value to the native dispatch. Everything that already agreed with
/// node — the sloppy no-ops, `Reflect.set`/`Reflect.deleteProperty` returning
/// `false`, a strict `const` write, `arguments.callee`, a strict direct `eval`
/// — is unchanged (the JS-level battery that measured both sides is recorded in
/// `STATUS.md`; the unit test below pins the name the body is given).
///
/// A sloppy caller keeps the bare [`SYNTHETIC_OP_NAME`], so the sloppy lane —
/// and with it every successful store — is byte-identical.
fn synthetic_op_name(func: &BytecodeFunction) -> String {
    let strict = crate::vm::helpers::decode_fn_meta(&func.name)
        .map(|(_, _, strict, _)| strict)
        .unwrap_or(false);
    if strict {
        crate::vm::helpers::encode_fn_meta(SYNTHETIC_OP_NAME, 0, true)
    } else {
        SYNTHETIC_OP_NAME.to_string()
    }
}

/// The GC-poll allocation budget (see [`CompiledUnit::gc_budget`]). The
/// safepoint runs its real `gc_maybe_collect` once per this many poll sites;
/// the collector's own `collection_due` remains the true allocation budget,
/// so this only amortises the per-site call, it never skips a due collection
/// by more than this many sites.
pub const GC_POLL_BUDGET: u64 = 64;

/// True when Tier-1 native execution is enabled for this process.
pub fn is_enabled() -> bool {
    std::env::var_os(ENV_FLAG).is_some()
}

// ---------------------------------------------------------------------------
// Native admission: the whole-pipeline cost model (BASELINE F7)
// ---------------------------------------------------------------------------
//
// ## Why this exists
//
// Tier-1 does not lower every bytecode operation to machine code. The
// operations it has no lane for are *delegated* to the JX-VM through the
// runtime-handler **park** (`vm_op_inner`): take the frames out of the
// interpreter, pin every object slot of the parked frame, allocate a transfer
// object with one field per register, clone every register into it, publish it
// as an own property of the global record, run the one operation on the JX-VM,
// write the registers back, unpin, and delete the slot. Measured on the
// property-churn workload that round trip is **77–88 µs per delegated
// operation**, versus about **0.9 µs** for the same operation executed straight
// through the VM's own dispatch (the operation is expensive *in* the VM too —
// it is a shape transition plus a descriptor-table mutation).
//
// So a body that delegates a noticeable share of its operations to the VM runs
// **12–15× slower** natively than it would as verified bytecode: the park does
// not merely fail to speed the operation up, it multiplies its cost by an order
// of magnitude. The fix is not a faster park (that is a separate lane); it is
// **not admitting a park-dominated body to native at all**, which is exactly
// the "whole-pipeline cost" admission rule BASELINE F7 asks for. Declining is
// *fail-closed*: the verified bytecode VM is the correctness floor, so a
// declined body can never produce a different answer — it just runs on the VM,
// which for this class of body is the faster path.
//
// ## What it counts
//
// For each function: the instructions the emitter has **no native lowering**
// for — they reach its catch-all arm `_ => emit_vm_op`, which is one park per
// execution — against every instruction in the body. Those opcodes are
// enumerated in [`parks_on_the_vm`]; every other opcode has a native lowering
// (an inline lane, a guarded lane whose *decline* is not statically known, or a
// shared-runtime-handler call that answers in place without a park).
//
// Counting is **loop-weighted** (`LOOP_WEIGHT`): every block covered by a
// backward branch is weighted ×8, so a delegated operation inside a hot loop
// counts like the hot operation it is. A stray `delete` in a cold prologue does
// not dominate the estimate; a `delete` in the loop body does.
//
// ## The threshold
//
// `N` operations of which `P` park, in VM-op units (1 VM op = 1.0, a native
// non-park op ≈ 0.3–0.5, a park = 13–90 VM ops):
//
//   native ≈ 0.4·(N−P) + 13·P   vs   vm ≈ N
//
// so native loses as soon as `P/N` exceeds roughly **1–4 %**. The default
// threshold is [`ADMISSION_SHARE_PERMILLE`] = **50 ‰ (5 %)**, above the
// break-even point on purpose: declining costs at most the (small) margin
// between the two paths on a body near break-even, while admitting a
// park-dominated body costs 12–15×. `JX_NATIVE_ADMISSION_SHARE` overrides it
// for measurement, and `JX_NATIVE_ADMISSION_COST=0` restores the pre-existing
// always-admit behaviour byte for byte (the A/B arm).

/// Environment override for the native admission cost model.
///
/// * unset, `1`, `true`, `on`, `yes` — **default**: the cost model runs;
/// * `0`, `false`, `off`, `no` — the pre-existing behaviour byte for byte:
///   every function the emitter can lower is admitted natively.
pub const ADMISSION_COST_ENV: &str = "JX_NATIVE_ADMISSION_COST";

/// Permille override of the admission threshold (diagnostic; see
/// [`ADMISSION_SHARE_PERMILLE`]).
pub const ADMISSION_SHARE_ENV: &str = "JX_NATIVE_ADMISSION_SHARE";

/// Default park-share threshold, in permille of the loop-weighted operations.
/// 50 ‰ = 5 % — above the measured 1–4 % break-even, so the model errs toward
/// the JX-VM (which is always correct) rather than toward a 12–15× park cost.
pub const ADMISSION_SHARE_PERMILLE: u32 = 50;

/// Environment switch for the **runtime park latch** (see
/// [`CompiledUnit::note_park`]).
///
/// * unset / true-ish — **default**: a body whose parks become a real fraction
///   of its calls is demoted to the verified bytecode VM (one-way latch);
/// * `0` / false-ish — the latch never fires (pure park-per-operation
///   behaviour, which is what the park-cost diagnostics measure).
pub const DEMOTE_ENV: &str = "JX_NATIVE_DEMOTE";

/// Parks a body may pay before the latch considers demoting it.
pub const DEMOTE_PARKS: u32 = 64;

/// The latch demotes only when `parks * DEMOTE_RATE >= calls`: a body called a
/// million times that parks a hundred times keeps its native code, while a body
/// that parks on a few percent of its calls (already a loss — a park is 20–80×
/// a native call) is demoted. See [`should_demote`].
pub const DEMOTE_RATE: u64 = 32;

/// Environment override of [`DEMOTE_PARKS`] (diagnostic).
pub const DEMOTE_PARKS_ENV: &str = "JX_NATIVE_DEMOTE_PARKS";

/// True when the runtime park latch runs (see [`DEMOTE_ENV`]).
pub fn demote_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var_os(DEMOTE_ENV) {
        None => true,
        Some(v) => {
            let s = v.to_string_lossy();
            !(s == "0"
                || s.eq_ignore_ascii_case("false")
                || s.eq_ignore_ascii_case("off")
                || s.eq_ignore_ascii_case("no"))
        }
    })
}

/// The park budget before the latch may fire (see [`DEMOTE_PARKS`]).
pub fn demote_parks() -> u32 {
    static BUDGET: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var_os(DEMOTE_PARKS_ENV)
            .and_then(|v| v.to_string_lossy().trim().parse::<u32>().ok())
            .unwrap_or(DEMOTE_PARKS)
    })
}

/// The demote policy, as a pure function of the counters the latch keeps.
///
/// `parks` is the body's lifetime park count, `calls` its native entries. The
/// absolute floor keeps a single cold site from demoting a body, and the rate
/// keeps a hot native-good body (millions of calls, a handful of parks) native:
/// a park costs 77–88 µs, a native call a fraction of a microsecond and a VM
/// call ~4 µs, so demoting pays off once a few percent of the calls park.
pub fn should_demote(parks: u32, calls: u32, budget: u32) -> bool {
    parks >= budget && u64::from(parks) * DEMOTE_RATE >= u64::from(calls).max(1)
}

/// Is the bottom-frame tail handoff enabled? (See [`TAIL_HANDOFF_ENV`].)
pub fn tail_handoff_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var_os(TAIL_HANDOFF_ENV) {
        None => true,
        Some(v) => {
            let s = v.to_string_lossy();
            !(s == "0"
                || s.eq_ignore_ascii_case("false")
                || s.eq_ignore_ascii_case("off")
                || s.eq_ignore_ascii_case("no"))
        }
    })
}

/// The park budget before the tail handoff may fire (see
/// [`TAIL_HANDOFF_PARKS`]).
pub fn tail_handoff_parks() -> u32 {
    static BUDGET: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var_os(TAIL_HANDOFF_PARKS_ENV)
            .and_then(|v| v.to_string_lossy().trim().parse::<u32>().ok())
            .unwrap_or(TAIL_HANDOFF_PARKS)
    })
}

/// The tail-handoff policy, as a pure function of the counters the park keeps.
///
/// `parks` is the bottom body's own park count and `helper_calls` the native
/// operations the process has performed. A park costs 20–80× the operation it
/// delegates (a helper call is a fraction of a microsecond, a park 25–44 µs),
/// so a body whose parks are even a small fraction of its native work is
/// already losing to the VM — the same rate rule [`should_demote`] applies to a
/// callee's parks-per-call, here applied to parks-per-native-operation.
///
/// The two counters deliberately come from different scopes, and replacing the
/// process-wide denominator with a per-body one is a **regression, not a fix**
/// (refuted by measurement — see [`TAIL_HANDOFF_PARKS`]): early in a run the
/// only body that has executed *is* the bottom frame, so a body-local ratio is
/// numerically the same and flips `bench/richards.js`'s thin-shell `main`
/// (8 parks, ≤ 160 own operations) exactly like strings' — costing richards
/// 1.5–2.8×. The coupling is what lets a park-heavy program cross the rate at
/// all (1 813 parks / 28 208 native operations in strings) while a body that
/// parks 66 times across 1.29 G native operations never does (richards).
pub fn should_hand_off_tail(parks: u32, helper_calls: u64, budget: u32) -> bool {
    parks >= budget && u64::from(parks) * DEMOTE_RATE >= helper_calls
}

/// Environment switch for the **primitive-String `length` load lane** (see
/// [`jx_bl_str_length`]).
///
/// * unset / true-ish — **default**: a property-load site whose key is the
///   constant `"length"` answers a `Value::String` receiver natively instead of
///   parking the frame on the JX-VM;
/// * `0` / false-ish — the site keeps its pre-change code exactly (the park),
///   so one binary can A/B the lane (`JX_BL_STR_LENGTH=0`).
pub const STR_LENGTH_ENV: &str = "JX_BL_STR_LENGTH";

/// Is the primitive-String `length` lane enabled? (See [`STR_LENGTH_ENV`].)
pub fn str_length_lane_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var_os(STR_LENGTH_ENV) {
        None => true,
        Some(v) => {
            let s = v.to_string_lossy();
            !(s == "0"
                || s.eq_ignore_ascii_case("false")
                || s.eq_ignore_ascii_case("off")
                || s.eq_ignore_ascii_case("no"))
        }
    })
}

/// A body must also carry at least this many *weighted* delegated operations
/// before the share alone may decline it, so a two-instruction helper with one
/// `delete` is not judged on a single site.
pub const ADMISSION_MIN_PARKS: u64 = 8;

/// Environment switch for the **bottom-frame tail handoff** (see
/// [`tail_handoff`]).
///
/// * unset / true-ish — **default**: a single-activation program whose bottom
///   frame has parked enough times that the parks dominate its work hands the
///   *rest* of that frame to the JX-VM once, instead of paying one park per
///   delegated operation for the whole program;
/// * `0` / false-ish — the historical per-operation park, byte for byte, so one
///   binary can A/B the change (`JX_BL_TAIL_HANDOFF=0`).
pub const TAIL_HANDOFF_ENV: &str = "JX_BL_TAIL_HANDOFF";

/// Parks a bottom frame pays before the tail handoff may fire.
///
/// The same budget the demote latch uses for a *callee*
/// ([`DEMOTE_PARKS`]): a park costs 20–80× the native operation it delegates,
/// so a body that has already paid this many has measurably lost to the VM,
/// while a body that parks a handful of times keeps its native code.
///
/// **Measured boundary — do not lower this floor** (2026-12-24, on the
/// `-full` artifact of `f3da7cb1`, kernels exact). The handoff decides *which
/// engine runs the remaining work*, and the only place a whole-program
/// (depth-1) flip can be decided is the bottom frame's own parks. On every
/// measured program those happen in the shared benchmark preamble: the bottom
/// frame of `bench/strings.js` fires at `parks=16, helpers=176` and the bottom
/// frame of `bench/richards.js` at `parks=32, helpers=227`, **at the same PC**
/// (`block 0, offset 161..173`); at `parks=8` both report the identical
/// `parks=8 helpers=160 pc={block:0, offset:173}` event. Below 32 the two are
/// therefore indistinguishable — the park events are byte for byte the same —
/// yet the flip gains ~20 % on strings (its native string code is *slower* than
/// the JX-VM: a `charCodeAt` loop over a global string measured 21.4 s native
/// vs 11.0 s on `--tier=vm-only`) and costs 1.5–2.8× on richards
/// (`3.60 s -> 5.38 s` at 8, 2.7× in one window) and on numeric code
/// (a 5 M-iteration `i & 7` loop: `1.27 s -> 3.53 s`). A per-body ratio cannot
/// separate them either: at that instant the body's own counters *are* the
/// process counters (it is the only body that has run), so
/// `parks * DEMOTE_RATE >= own_calls` fires on richards exactly as it does on
/// strings.
///
/// The gate can also only move *whole bodies*, and strings' entire park budget
/// (1 813 parks on the full run) is 66 ms of a 12.9 s run — 0.5 %. No value of
/// this floor can recover its 20 %: that cost is steady-state native execution
/// of string operations, i.e. a lane/codegen question, not an admission one.
/// The floor's measured job is the one it does today — flipping only bodies
/// that park on a real share of their work (`micro/json.js`: handoff 2.12 s vs
/// 3.40 s with the handoff disabled; `micro/regex.js`: 3.68 s vs 7.56 s).
pub const TAIL_HANDOFF_PARKS: u32 = DEMOTE_PARKS;

/// Environment override of [`TAIL_HANDOFF_PARKS`] (diagnostic / A/B).
pub const TAIL_HANDOFF_PARKS_ENV: &str = "JX_BL_TAIL_PARKS";

/// Weight of a block covered by a backward branch (a loop body) relative to
/// straight-line code. Chosen so a delegated operation inside a hot loop
/// outweighs a handful of cold instructions around it, without pretending to
/// be a profile.
const LOOP_WEIGHT: u64 = 8;

/// True when the cost model runs (see [`ADMISSION_COST_ENV`]).
pub fn admission_cost_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var_os(ADMISSION_COST_ENV) {
        None => true,
        Some(v) => {
            let s = v.to_string_lossy();
            !(s == "0"
                || s.eq_ignore_ascii_case("false")
                || s.eq_ignore_ascii_case("off")
                || s.eq_ignore_ascii_case("no"))
        }
    })
}

/// The park-share threshold in permille (see [`ADMISSION_SHARE_PERMILLE`]).
pub fn admission_share_permille() -> u32 {
    static THRESHOLD: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        std::env::var_os(ADMISSION_SHARE_ENV)
            .and_then(|v| v.to_string_lossy().trim().parse::<u32>().ok())
            .filter(|p| *p <= 1000)
            .unwrap_or(ADMISSION_SHARE_PERMILLE)
    })
}

/// Does Tier-1 have **no** native lowering for `op`?
///
/// Every opcode listed here reaches the emitter's catch-all arm and therefore
/// performs exactly one runtime-handler park (`jx_bl_vm_op` → `vm_op_inner`)
/// per execution. Two deliberate exclusions keep the set exact rather than
/// conservative:
///
/// * `Yield`/`YieldStar`/`Await`/`GenParamBound`/`Eval` — a body containing one
///   is refused by the emitter's own admission before emission, so it never
///   parks;
/// * `CallMethodConst` — lowered to the native call lane
///   (`jx_bl_register_call`) whenever `JX_BL_REGISTER_CALLS` is on, which is
///   the default. Its `CallMethod` (register-key) twin has no lane and is
///   listed.
pub fn parks_on_the_vm(op: Opcode) -> bool {
    use Opcode::*;
    matches!(
        op,
        // objects: property add (field definition), delete, `in`, prototype ops
        DefineField
            | DelProp
            | HasProp
            | GetProto
            | SetProto
            | SetLiteralProto
            // indirect call (a method key held in a register, not the pool)
            | CallMethod
            // iteration / enumeration
            | IteratorClose
            | GetIterator
            | IteratorDone
            | EnumKeys
            | EnumOwnKeys
            // classes
            | NewClass
            | SuperProto
            | InstanceOf
            | SuperCall
            | SuperMethodCall
            // spread calls
            | CallSpread
            | CallMethodSpread
            | CallThisSpread
            | NewSpread
            // anything the emitter does not know, and the remaining families
            | RefError
            | Pow
            | PushWithEnv
            | UsingBind
            | Dispose
            | DisposeSeed
            | DisposeEnd
    )
}

/// One function's admission estimate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmissionEstimate {
    /// The function's own name (for the trace line).
    pub name: String,
    /// Loop-weighted instruction count of the whole body.
    pub weighted_ops: u64,
    /// Loop-weighted count of instructions that park on the JX-VM.
    pub weighted_parks: u64,
    /// `weighted_parks / weighted_ops`, in permille.
    pub share_permille: u32,
    /// Blocks covered by a backward branch (the loop-weighted region).
    pub loop_blocks: u32,
    /// The body constructs a `%TypedArray%`/buffer (see
    /// [`constructs_typed_array`]) — reported for the trace line only; a typed
    /// element operation is *not* charged as a park (the element lanes answer
    /// it natively).
    pub typed_arrays: bool,
}

impl AdmissionEstimate {
    /// Would native execution of this body be slower than its verified bytecode?
    ///
    /// See the module section above for the cost model and the threshold.
    pub fn park_dominated(&self, share_permille: u32) -> bool {
        self.weighted_ops > 0
            && self.weighted_parks >= ADMISSION_MIN_PARKS
            && self.share_permille >= share_permille
    }
}

/// Typed-array / buffer constructors. This table exists so the admission cost
/// model can *recognise* a body that builds a typed array (the constructor is
/// the only static signal: the element opcodes are the same for a dense
/// `Array` and a `%TypedArray%` view).
///
/// It deliberately no longer charges an element operation on such a receiver as
/// a park: the baseline's typed-array element lanes answer `ta[i]` and
/// `ta[i] = v` natively (`load_element`'s typed lane, and `jx_bl_array_op`'s
/// `SetElem` typed lane), so a typed element access is a native operation and
/// charging it would decline to the JX-VM exactly the bodies those lanes make
/// native-good.
const TYPED_ARRAY_CTORS: &[&str] = &[
    "Float64Array",
    "Float32Array",
    "Float16Array",
    "Int8Array",
    "Uint8Array",
    "Uint8ClampedArray",
    "Int16Array",
    "Uint16Array",
    "Int32Array",
    "Uint32Array",
    "BigInt64Array",
    "BigUint64Array",
    "DataView",
    "ArrayBuffer",
    "SharedArrayBuffer",
];

/// Does this body construct a typed array / buffer?
///
/// Element access is one opcode (`GetElem`/`SetElem`) whether the receiver is a
/// dense `Array` (dense element lane) or a `%TypedArray%` view (typed element
/// lane), so the opcode alone cannot tell them apart. The constructor can: a
/// body that builds a `Float64Array`/`DataView`/… is a body whose element
/// operations are typed ones. The name is resolved through the register that
/// holds it — a `Str` literal, a `Mov` of one, a `GetPropConst` of a global (the
/// `Float64Array` global), or the `Str` register a `GetEnv`/`GetEnvStrict`
/// names.
fn constructs_typed_array(func: &BytecodeFunction) -> bool {
    let mut names: Vec<Option<usize>> = vec![None; func.register_count as usize + 1];
    let mut found = false;
    let lookup = |k: usize| -> bool {
        let Some(Constant::Str(s)) = func.constants.get(k) else {
            return false;
        };
        // Three spellings name the constructor: the bare name, the
        // engine-mangled `«new:X»` marker a bare builtin-global callee lowers
        // to (`new_builtin_marker`), and the tail of a qualified or
        // module-scoped mirror name. The marker is unwrapped explicitly: it
        // ends in `»`, so a plain suffix test can never see it.
        let name = s.as_str();
        let marker = name
            .strip_prefix("«new:")
            .and_then(|rest| rest.strip_suffix('»'));
        TYPED_ARRAY_CTORS
            .iter()
            .any(|n| name == *n || marker == Some(*n) || name.ends_with(*n))
    };
    for block in &func.blocks {
        for i in &block.instrs {
            match i {
                Instr::Str { dst, k } | Instr::Const { dst, k } => {
                    if let Some(slot) = names.get_mut(*dst as usize) {
                        *slot = Some(*k as usize);
                    }
                }
                Instr::Mov { dst, src } => {
                    let v = names.get(*src as usize).copied().flatten();
                    if let Some(slot) = names.get_mut(*dst as usize) {
                        *slot = v;
                    }
                }
                Instr::GetPropConst { dst, key, .. } => {
                    if let Some(slot) = names.get_mut(*dst as usize) {
                        *slot = Some(*key as usize);
                    }
                }
                Instr::GetEnv { dst, name } | Instr::GetEnvStrict { dst, name } => {
                    let v = names.get(*name as usize).copied().flatten();
                    if let Some(slot) = names.get_mut(*dst as usize) {
                        *slot = v;
                    }
                }
                Instr::New { ctor, .. } | Instr::NewSpread { ctor, .. } => {
                    if let Some(k) = names.get(*ctor as usize).copied().flatten() {
                        if lookup(k) {
                            found = true;
                        }
                    }
                }
                // `new Float64Array(n)` is *not* a `New`: a bare builtin-global
                // callee lowers to the generic call path with a `«new:X»` marker
                // name (`new_builtin_marker`), so the constructor is a `Call`
                // whose callee register holds `«new:Float64Array»`. The suffix
                // match in `lookup` is what recognises it.
                Instr::Call { callee, .. } | Instr::CallSpread { callee, .. } => {
                    if let Some(k) = names.get(*callee as usize).copied().flatten() {
                        if lookup(k) {
                            found = true;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    found
}

/// `part/whole` in permille (0 when `whole` is 0).
fn permille(part: u64, whole: u64) -> u32 {
    if whole == 0 {
        0
    } else {
        ((part as u128 * 1000) / whole as u128) as u32
    }
}

/// Estimate one function's delegated-operation share (see the module section).
pub fn estimate_function(func: &BytecodeFunction) -> AdmissionEstimate {
    let n = func.blocks.len();
    let typed = constructs_typed_array(func);
    // Loop weighting: a backward branch `b -> t` (a `LoopPoll`/`Jmp`/`Jcc` whose
    // target is at or before the block it terminates) makes `t..=b` a loop
    // region. Weight, never a product, so nested loops do not compound.
    let mut weight = vec![1u64; n];
    let mut loop_blocks = 0u32;
    for (b, block) in func.blocks.iter().enumerate() {
        let mut region: Option<usize> = None;
        for i in &block.instrs {
            let target = match i {
                Instr::LoopPoll { target }
                | Instr::Jmp { target }
                | Instr::Jcc { target, .. } => Some(*target as usize),
                _ => None,
            };
            if let Some(t) = target {
                // A backward branch: `t` is at or before the block that
                // terminates (a self edge `t == b` is a one-block loop).
                if t <= b && region.map_or(true, |r| t < r) {
                    region = Some(t);
                }
            }
        }
        if let Some(t) = region {
            for w in weight.iter_mut().take(b + 1).skip(t) {
                *w = (*w).max(LOOP_WEIGHT);
            }
        }
    }
    for w in weight.iter() {
        if *w > 1 {
            loop_blocks += 1;
        }
    }
    let mut weighted_ops = 0u64;
    let mut weighted_parks = 0u64;
    // The loop region on its own: a body's cold prologue (the engine's own
    // `«meta»` scaffolding can be hundreds of instructions) must not dilute the
    // ratio of the code that actually runs per iteration.
    let mut loop_ops = 0u64;
    let mut loop_parks = 0u64;
    for (b, block) in func.blocks.iter().enumerate() {
        let w = weight[b];
        for i in &block.instrs {
            // A typed-array element operation is a native operation now (the
            // element lanes answer it), so it is not charged here: only the
            // operations the emitter has no lane for count as parks.
            let park = parks_on_the_vm(i.opcode());
            weighted_ops += w;
            if w > 1 {
                loop_ops += w;
            }
            if park {
                weighted_parks += w;
                if w > 1 {
                    loop_parks += w;
                }
            }
        }
    }
    // The hot ratio decides when there is a loop; otherwise the whole body's.
    let share_permille = permille(weighted_parks, weighted_ops).max(permille(loop_parks, loop_ops));
    AdmissionEstimate {
        name: func.name.clone(),
        weighted_ops,
        weighted_parks,
        share_permille,
        loop_blocks,
        typed_arrays: typed,
    }
}

/// Should this module be **refused native admission** and run as verified
/// bytecode on the JX-VM instead?
///
/// `None` — admit native: no function is park-dominated (or the cost model is
/// off via [`ADMISSION_COST_ENV`]). `Some(estimate)` — decline the whole
/// program, naming the first park-dominated function found. Declining the whole
/// program (rather than compiling the other functions and leaving this one to
/// the VM at call time) is deliberate: the entry function cannot be handed back
/// to the VM mid-run (`finish_native`'s `ST_DECLINE` is only sound before any
/// observable effect), so the driver must decide *before* compiling.
///
/// The rule is fail-closed in every direction: the answer a declined program
/// produces is the JX-VM's, which is the engine's correctness floor.
pub fn decline_to_vm(module: &BytecodeModule) -> Option<AdmissionEstimate> {
    if !admission_cost_enabled() {
        return None;
    }
    let threshold = admission_share_permille();
    let mut worst: Option<AdmissionEstimate> = None;
    for f in &module.functions {
        let est = estimate_function(f);
        if !est.park_dominated(threshold) {
            continue;
        }
        let better = worst
            .as_ref()
            .map_or(true, |w| est.share_permille > w.share_permille);
        if better {
            worst = Some(est);
        }
    }
    worst
}

// ---------------------------------------------------------------------------
// Counters (diagnostic only, per thread — no lock on a hot path)
// ---------------------------------------------------------------------------

/// One diagnostic counter.
///
/// These counters **decide nothing**: they are read only by [`BaselineStats`],
/// [`lexical_counts`], [`native_lexical_counts`], [`direct_lexical_counts`],
/// [`register_call_counts`], [`demoted_functions`] and [`tail_handoffs`], and
/// always on the thread that ran the program. The emitted code bumps them
/// 16–21 times per hot loop iteration — four on the native-call path alone
/// (`jx_bl_call`, the register-call push, its fused-method subset, the native
/// entry) and **three for every lexical read** — so the bump has to be a plain
/// increment. `fetch_add` on a process-wide `static` is a `lock incq`: a full
/// barrier worth ~20–25 cycles, measured as 15–17 % of the `method_call` and
/// `richards` workloads.
///
/// The counter therefore lives in a thread-local cell addressed by a
/// compile-time slot, while `static C_X: Counter = Counter(slot)` keeps every
/// `bump(&C_X)` call site — the emitter's included — unchanged. A reader is
/// always the thread that did the counting, so a single-threaded run reports
/// exactly what the atomic form reported, and two interpreters on two threads
/// now report their own counts instead of a racy shared total. Nothing here is
/// shared between threads, so the plain increment cannot race: the alternative
/// (a non-atomic increment of a `static`) would be a data race the moment two
/// threads compile a unit — which the library test suite does.
#[derive(Clone, Copy)]
pub(super) struct Counter(usize);

/// Number of distinct counters — one thread-local cell each. A new counter
/// needs the next slot here; slots are never reused.
const COUNTER_SLOTS: usize = 30;

thread_local! {
    // Const-initialised: the access is a direct thread-local load, with no
    // lazy-initialisation check on the hot path (the same form the sampling
    // counters above use).
    static COUNTER_CELLS: [Cell<u64>; COUNTER_SLOTS] = [const { Cell::new(0) }; COUNTER_SLOTS];
}

impl Counter {
    /// Add one (a plain load/add/store on a thread-local cell).
    #[inline]
    pub(super) fn add_one(&self) {
        let slot = self.0;
        COUNTER_CELLS.with(|cells| {
            let cell = &cells[slot];
            cell.set(cell.get().wrapping_add(1));
        });
    }

    /// This counter's value for the calling thread.
    #[inline]
    pub(super) fn value(&self) -> u64 {
        let slot = self.0;
        COUNTER_CELLS.with(|cells| cells[slot].get())
    }
}

macro_rules! counters {
    ($($name:ident = $slot:expr),* $(,)?) => {
        $(
            #[allow(non_upper_case_globals)]
            pub(super) static $name: Counter = Counter($slot);
        )*
    };
}

counters!(
    C_HELPER_CALLS = 0,
    C_VM_OP_CALLS = 1,
    C_NATIVE_CALLS = 2,
    C_GC_POLLS = 3,
    C_GC_COLLECTIONS = 4,
    C_GUARD_MISSES = 5,
    C_BAILOUTS = 6,
    C_DECLINES = 7,
    C_IC_HITS = 8,
    // Bodies the runtime park latch demoted to the JX-VM (`note_park`).
    C_DEMOTED = 9,
    // Single-activation programs whose remaining execution was handed to the
    // JX-VM in one step (see `tail_handoff`).
    C_TAIL_HANDOFFS = 10,
    C_LEX_READ = 11,
    C_LEX_HIT = 12,
    C_LEX_FALLBACK = 13,
    // Lexical reads the VM's own plain-record memo had to hand to the VM
    // operation (including every TDZ read, whose ReferenceError the VM
    // operation raises with the VM's exact message).
    C_LEX_FALLBACK_STRICT = 14,
    // Successful *native direct* lexical reads, counted separately from
    // `lexical_counts` (the VM's ordinary lexical cache hits) so Tier-1's
    // direct-hit evidence never contaminates VM statistics.
    C_LEX_NATIVE_HIT = 15,
    C_LEX_NATIVE_STRICT = 16,
    C_LEX_NATIVE_ENV = 17,
    // Native abrupt-completion dispatches (throw/catch/finally transfers).
    C_THROWS = 18,
    C_FINALLY_RESUMES = 19,
    C_DIRECT_STRICT = 20,
    C_DIRECT_ENV = 21,
    C_DIRECT_MISS = 22,
    C_REGISTER_CALLS = 23,
    C_REGISTER_METHODS = 24,
    // Primitive-String `length` loads answered by the native lane
    // (`jx_bl_str_length`) instead of a park.
    C_STR_LENGTH_HITS = 25,
    // `%TypedArray%` element reads/writes answered by the element lanes
    // (`load_element`'s typed lane and `jx_bl_array_op`'s SetElem typed lane)
    // instead of a park. One bump per answered element access.
    C_TA_ELEM_HITS = 26,
    // Callee (depth >= 2) tail handoffs: a parked **callee** frame whose
    // remaining execution the JX-VM ran to completion, its completion
    // delivered at the caller's own `call_inner` (`callee_handoff`). Separate
    // from `C_TAIL_HANDOFFS` (the bottom-frame, depth-1 form) so the evidence
    // says which form fired.
    C_CALLEE_HANDOFFS = 27,
    // A callee sub-run that stopped at the right depth but delivered no
    // completion (the interpreter's frame-shape predicate refused to capture a
    // non-plain frame). Unreachable by construction — the trigger refuses the
    // same shapes first — so a non-zero value is a bug signal, not a fallback.
    C_HANDOFF_ENGINE = 28,
    // A depth handoff the *interpreter* refused before anything ran (a
    // re-checked precondition). Counted so a **storm** is observable: the
    // number of sub-runs entered (`C_CALLEE_HANDOFFS`) plus this one, against
    // the park count, is the stop census the depth gate is judged on
    // (`bench/strings.js`: 3 handoffs / 1 813 parks, i.e. one stop per 604
    // parks — not one per park).
    C_HANDOFF_REFUSED = 29,
);

/// How many `%TypedArray%` element accesses the native element lanes answered
/// (reads through `load_element`, writes through `jx_bl_array_op`) instead of
/// parking the frame on the JX-VM. The lanes exist to remove a park per
/// element, and a park answers the same value, so this counter — not the
/// answer — is what proves a lane engaged.
pub fn typed_array_element_hits() -> u64 {
    C_TA_ELEM_HITS.value()
}

/// How many programs the bottom-frame tail handoff transferred to the JX-VM.
pub fn tail_handoffs() -> u64 {
    C_TAIL_HANDOFFS.value()
}

/// How many **callee** (depth >= 2) tail handoffs ran: a parked callee frame
/// whose remaining execution the JX-VM completed, delivered at the caller's
/// `call_inner` (see [`tail_handoff`]).
pub fn callee_handoffs() -> u64 {
    C_CALLEE_HANDOFFS.value()
}

/// How many callee sub-runs failed closed (`CalleeHandoff::Engine`). Never
/// expected to be non-zero: the trigger refuses every frame shape the
/// interpreter's capture predicate would refuse.
pub fn handoff_engine_failures() -> u64 {
    C_HANDOFF_ENGINE.value()
}

/// How many depth handoffs the interpreter refused before running anything
/// (the historical per-operation park then applies). Read with
/// [`callee_handoffs`], this is the **stop census**: sub-runs entered versus
/// parks paid. `bench/strings.js` measures 3 handoffs against 1 813 parks, so
/// the depth gate fires once per ~604 parks — not once per park.
pub fn handoff_refusals() -> u64 {
    C_HANDOFF_REFUSED.value()
}

/// How many bodies the runtime park latch has demoted in this process.
pub fn demoted_functions() -> u64 {
    C_DEMOTED.value()
}

/// The native direct-hit counter triple plus the memo/fallback totals, for
/// the evidence report: (direct hits, strict direct, ordinary direct).
pub fn native_lexical_counts() -> (u64, u64, u64) {
    (
        C_LEX_NATIVE_HIT.value(),
        C_LEX_NATIVE_STRICT.value(),
        C_LEX_NATIVE_ENV.value(),
    )
}

/// Successful emitted strict and ordinary reads, then slow continuations.
/// Unlike lexical_counts, these exclude generic-handler hits.
pub fn direct_lexical_counts() -> (u64, u64, u64) {
    (
        C_DIRECT_STRICT.value(),
        C_DIRECT_ENV.value(),
        C_DIRECT_MISS.value(),
    )
}

/// All strict reads (successful, cached subset, fallback).
pub fn lexical_counts() -> (u64, u64, u64) {
    (
        C_LEX_READ.value(),
        C_LEX_HIT.value(),
        C_LEX_FALLBACK.value(),
    )
}

/// Add one to a diagnostic counter (see [`Counter`]).
///
/// Kept as a free function with this exact signature because the emitter calls
/// it from its hot helpers; the body is one thread-local load/add/store.
#[inline]
pub(super) fn bump(c: &Counter) {
    c.add_one();
}

/// Observable Tier-1 counters, for the evidence report.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BaselineStats {
    /// Functions lowered to machine code.
    pub functions_compiled: u32,
    /// Functions the emitter refused (shape it cannot lower soundly).
    pub functions_declined: u32,
    /// Total machine-code bytes installed.
    pub code_bytes: usize,
    /// Wall time spent compiling + installing, in nanoseconds.
    pub compile_nanos: u64,
    /// `jx_bl_op` invocations (runtime-helper lowering).
    pub helper_calls: u64,
    /// `jx_bl_vm_op` invocations (operation executed on the JX-VM).
    pub vm_op_calls: u64,
    /// Native-to-native calls taken.
    pub native_calls: u64,
    /// GC safepoint polls.
    pub gc_polls: u64,
    /// Collections that actually ran at a Tier-1 safepoint.
    pub gc_collections: u64,
    /// Guard misses that transferred to the shared runtime handler.
    pub guard_misses: u64,
    /// Functions that transferred their whole body to the JX-VM.
    pub bailouts: u64,
    /// Guarded property operations the inline cache answered directly (no
    /// shared-handler dispatch, no name resolution, no park).
    pub ic_hits: u64,
    /// Lexical reads the *native direct* lane answered from a learned
    /// scope-chain entry. Deliberately separate from the VM's own ordinary
    /// lexical cache hits (`lexical_counts`), which stays VM-only.
    pub native_lex_hits: u64,
}

fn snapshot_counters() -> (u64, u64, u64, u64, u64, u64, u64, u64) {
    (
        C_HELPER_CALLS.value(),
        C_VM_OP_CALLS.value(),
        C_NATIVE_CALLS.value(),
        C_GC_POLLS.value(),
        C_GC_COLLECTIONS.value(),
        C_GUARD_MISSES.value(),
        C_BAILOUTS.value(),
        C_IC_HITS.value(),
    )
}

// ---------------------------------------------------------------------------
// Value representation discovery
// ---------------------------------------------------------------------------

/// Read the raw bytes of a `Value` (read-only inspection; never a write).
fn value_bytes(v: &Value) -> [u8; 64] {
    let size = std::mem::size_of::<Value>();
    debug_assert!(size <= 64);
    let mut out = [0u8; 64];
    // SAFETY: `out` is zeroed and at least `size` bytes long; reading the
    // bytes of a live `Value` is always sound.
    unsafe {
        std::ptr::copy_nonoverlapping(
            v as *const Value as *const u8,
            out.as_mut_ptr(),
            size.min(64),
        );
    }
    out
}

fn word0(v: &Value) -> u64 {
    u64::from_le_bytes(value_bytes(v)[0..8].try_into().unwrap())
}

fn word1(v: &Value) -> u64 {
    u64::from_le_bytes(value_bytes(v)[8..16].try_into().unwrap())
}

/// Discover the `Value` representation the emitter relies on.
///
/// The emitter's inline fast paths read a discriminant word and a scalar
/// payload out of a `Value`. Rust does not specify enum layout, so the
/// constants are *measured* from real values here and re-measured on every
/// compile: if anything disagrees with what the lowering assumes, Tier 1
/// declines and the JX-VM runs instead. A wrong answer is never an option,
/// and neither is a silently mis-encoded fast path.
pub fn discover_value_layout() -> Option<ValueLayout> {
    let size = std::mem::size_of::<Value>();
    if size != 32 {
        return None;
    }
    let layout = ValueLayout {
        size,
        tag_undefined: word0(&Value::Undefined),
        tag_null: word0(&Value::Null),
        tag_bool: word0(&Value::Bool(true)),
        tag_int: word0(&Value::Int(0)),
        tag_float: word0(&Value::Float(0.0)),
        tag_number: word0(&Value::Number(0.0)),
        tag_string: word0(&Value::String(String::new().into())),
        tag_utf16: word0(&Value::Utf16String(Vec::new().into())),
        tag_object: word0(&Value::Object(ObjectRef(0))),
        tag_symbol: word0(&Value::Symbol(0)),
        tag_closure: word0(&Value::Closure { func: 0, env: 0 }),
        tag_builtin: word0(&Value::BuiltinMethod {
            receiver: Box::new(Value::Undefined),
            method: String::new(),
        }),
        tag_tdz: word0(&Value::TdzSentinel),
        payload_off: 8,
        untagged_builtin: false,
        own_and: 0,
        own_mask: 0,
        copy_mask: 0,
    };
    // The tags must be pairwise distinct, or a guard could admit the wrong
    // variant.
    let tags = [
        layout.tag_undefined,
        layout.tag_null,
        layout.tag_bool,
        layout.tag_int,
        layout.tag_float,
        layout.tag_number,
        layout.tag_string,
        layout.tag_utf16,
        layout.tag_object,
        layout.tag_symbol,
        layout.tag_closure,
        layout.tag_builtin,
        layout.tag_tdz,
    ];
    for (i, t) in tags.iter().enumerate() {
        if tags[..i].contains(t) {
            return None;
        }
    }
    // The scalar payloads must sit at offset 8 with the widths the lowering
    // assumes: `Int` in the low 32 bits (upper half zero), `Float` as the
    // IEEE-754 bit pattern, `Bool` as 0/1, `Closure` as (func, env).
    if word1(&Value::Int(0x1234_5678)) != 0x1234_5678 {
        return None;
    }
    if word1(&Value::Int(-3)) != 0xffff_fffd {
        return None;
    }
    if word1(&Value::Float(1.5)) != 1.5f64.to_bits() {
        return None;
    }
    // The mixed-numeric lanes read a `Number` operand's double straight out
    // of the payload word, so its layout must be the same one the `Float`
    // probe just proved. If it ever is not, Tier 1 refuses the module and
    // the JX-VM runs it — a wrong value here would be a wrong answer.
    if word1(&Value::Number(1.5)) != 1.5f64.to_bits() {
        return None;
    }
    if word1(&Value::Bool(true)) != 1 || word1(&Value::Bool(false)) != 0 {
        return None;
    }
    let closure = Value::Closure {
        func: 0x1111,
        env: 0x2222,
    };
    let b = value_bytes(&closure);
    if u64::from_le_bytes(b[8..16].try_into().unwrap()) != 0x1111
        || u64::from_le_bytes(b[16..24].try_into().unwrap()) != 0x2222
    {
        return None;
    }
    // --- `BuiltinMethod`'s discriminant word ------------------------------
    // Rust lays this enum out with the discriminant in a niche, and for
    // `BuiltinMethod` the first word is **not** a tag: it is the method
    // `String`'s capacity, so it varies with the value. The ownership guards
    // bucket on that word, so a `BuiltinMethod` whose capacity lands in a
    // non-owning bucket would be *bitwise* copied by `emit_reg_copy` — two
    // owners for one `Box`/`String`, and a double free when the frame's
    // register file is dropped.
    //
    // Probe it: two method strings of different lengths must give different
    // first words. When they do, every real tag must have bit 63 set (so the
    // emitter can recognise a `BuiltinMethod` inline as "high bit clear",
    // which is provable: a `String`'s capacity is bounded by `isize::MAX`)
    // and the probed capacities must have bit 63 clear. Anything else and
    // Tier 1 refuses the module rather than guess — the JX-VM runs it.
    let bm_short = Value::BuiltinMethod {
        receiver: Box::new(Value::Undefined),
        method: String::new(),
    };
    let bm_long = Value::BuiltinMethod {
        receiver: Box::new(Value::Undefined),
        method: "x".repeat(64),
    };
    let untagged_builtin = word0(&bm_short) != word0(&bm_long);
    if untagged_builtin {
        const HIGH: u64 = 0x8000_0000_0000_0000;
        let stable = [
            layout.tag_undefined,
            layout.tag_null,
            layout.tag_bool,
            layout.tag_int,
            layout.tag_float,
            layout.tag_number,
            layout.tag_string,
            layout.tag_utf16,
            layout.tag_object,
            layout.tag_symbol,
            layout.tag_closure,
            layout.tag_tdz,
        ];
        if stable.iter().any(|t| *t & HIGH == 0) {
            return None;
        }
        if word0(&bm_short) & HIGH != 0 || word0(&bm_long) & HIGH != 0 {
            return None;
        }
    }
    // --- ownership ------------------------------------------------------
    // `Value` is a Rust enum: `String`, `Utf16String` and `BuiltinMethod`
    // own heap buffers. A register slot therefore owns its occupant, and the
    // emitter must release before overwriting and clone before copying.
    // The guard is one `and` + one `bt` against a tag bucket, which needs a
    // low-bit mask that maps every tag below 64.
    let owning = [
        layout.tag_string,
        layout.tag_utf16,
        layout.tag_builtin,
    ];
    let all = [
        layout.tag_undefined,
        layout.tag_null,
        layout.tag_bool,
        layout.tag_int,
        layout.tag_float,
        layout.tag_number,
        layout.tag_string,
        layout.tag_utf16,
        layout.tag_object,
        layout.tag_symbol,
        layout.tag_closure,
        layout.tag_builtin,
        layout.tag_tdz,
    ];
    let (own_and, own_mask, copy_mask) = ownership_mask(&all, &owning)?;
    Some(ValueLayout {
        untagged_builtin,
        own_and,
        own_mask,
        copy_mask,
        ..layout
    })
}

/// Find a low-bit mask that maps every variant tag to a bucket below 64,
/// plus the two ownership bit masks under that bucketing.
///
/// The emitted guards are `and eax, own_and; bt r13, rax` (release) and
/// `and eax, own_and; bt r14, rax` (copy), so a bucket must be a valid `bt`
/// index. Two masks are needed because the two guards fail differently:
///
///  * `own_mask` — buckets whose **every** tag owns heap memory. The release
///    guard uses it; a miss leaks a value but can never alias one.
///  * `copy_mask` — buckets that **any** owning tag lands in. The copy guard
///    uses it; a miss would give two owners one buffer.
///
/// A bucket holding both an owning and a non-owning variant (this layout
/// puts `Undefined` and `BuiltinMethod` in the same bucket) is therefore in
/// `copy_mask` but not `own_mask`: the common `Undefined` case stays
/// call-free while the rare owning case is still cloned.
///
/// Returns `None` when no such mask exists: the emitter then refuses the
/// module rather than guess, and the JX-VM runs it (never a wrong answer).
fn ownership_mask(all: &[u64; 13], owning: &[u64; 3]) -> Option<(u32, u64, u64)> {
    // Prefer the widest mask: more distinguishing bits means fewer
    // collisions, hence fewer spurious guard hits.
    for bits in (1u32..=32).rev() {
        let m: u32 = if bits == 32 { u32::MAX } else { (1u32 << bits) - 1 };
        let bucket = |t: u64| -> Option<u64> {
            let b = t & (m as u64);
            if b < 64 {
                Some(b)
            } else {
                None
            }
        };
        let mut buckets = Vec::with_capacity(all.len());
        let mut ok = true;
        for t in all {
            match bucket(*t) {
                Some(b) => buckets.push((b, owning.contains(t))),
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        let mut any = 0u64;
        let mut all_own = 0u64;
        for (b, is_own) in &buckets {
            if *is_own {
                any |= 1u64 << b;
                // A bucket is "definitely owning" only when every tag that
                // lands in it owns heap memory.
                if buckets
                    .iter()
                    .all(|(b2, own2)| b2 != b || *own2)
                {
                    all_own |= 1u64 << b;
                }
            }
        }
        return Some((m, all_own, any));
    }
    None
}

// ---------------------------------------------------------------------------
// Executable code mapping
// ---------------------------------------------------------------------------

/// An `mmap`ed read-execute region holding one unit's machine code.
struct CodeMapping {
    ptr: *mut u8,
    len: usize,
}

impl CodeMapping {
    fn install(code: &[u8]) -> Option<CodeMapping> {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let page = if page == 0 { 4096 } else { page };
        let len = (code.len() + page - 1) / page * page;
        let len = len.max(page);
        // Map read+write, copy, then flip to read+execute (W^X: the code is
        // never writable and executable at the same time).
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return None;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), ptr as *mut u8, code.len());
            if libc::mprotect(ptr, len, libc::PROT_READ | libc::PROT_EXEC) != 0 {
                libc::munmap(ptr, len);
                return None;
            }
        }
        Some(CodeMapping {
            ptr: ptr as *mut u8,
            len,
        })
    }

    fn base(&self) -> usize {
        self.ptr as usize
    }
}

impl Drop for CodeMapping {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

// ---------------------------------------------------------------------------
// CompiledUnit
// ---------------------------------------------------------------------------

// Set JX_BL_FRAME_POLICY_CACHE=0 to measure the uncached frame policy.
fn argument_retention(module: &BytecodeModule) -> Vec<bool> {
    if std::env::var_os("JX_BL_FRAME_POLICY_CACHE").as_deref() == Some(std::ffi::OsStr::new("0")) {
        return Vec::new();
    }
    module.functions.iter().map(Interpreter::frame_needs_arguments).collect()
}

/// One compiled module: every function's machine code, the native-entry
/// table, and the runtime-handler state (synthetic resume modules).
// A bounded cache for inherited method loads. Entries contain only shape and
// slot identifiers, never GC-managed references.
#[derive(Clone, Copy)]
struct InheritedMethodEntry {
    heap: u64,
    fid: u32,
    name: u32,
    receiver_shape: u32,
    holder_shape: u32,
    slot: usize,
}

const METHOD_CACHE_SIZE: usize = 64;

/// One proven-absence record for the guarded store lane's writability probe.
///
/// "At attribute-table state `(table_id, epoch)`, object `obj` had **no**
/// attribute row for the site's constant key `key_src`." This is the exact
/// tuple the per-site [`IcEntry`]'s `neg_*` fields carry, reused here because a
/// single per-shape entry can only name **one** object, while a store site
/// commonly writes the same field of many same-shape objects (an array of
/// records, a loop over four counters). With the proof living in the
/// shape-keyed entry, every store to a *different* object of the same shape
/// re-probed the table; keyed on the object, all of them hit.
///
/// Exactness is the entry proof's: object indices are append-only in the heap
/// arena except across a moving collection, which re-keys the attribute table
/// and advances its epoch, so a recycled index cannot match a stale record; a
/// descriptor write bumps the epoch; the sweep-only `retain_live` can only
/// remove rows, which cannot falsify an absence.
#[derive(Clone, Copy)]
struct AttrNegProof {
    obj: u64,
    key_src: u64,
    table_id: u64,
    epoch: u64,
}

/// Direct-mapped size of the object-keyed absence cache. A collision only
/// forces the unchanged `AttrTable` probe (fail-closed), never a wrong answer.
const ATTR_NEG_SLOTS: usize = 256;

/// Bucket of `(object, key)` in the object-keyed absence cache. Mixing the key
/// in keeps two sites that store different fields of the same object from
/// evicting each other's proof.
#[inline]
fn attr_neg_bucket(obj: u64, key_src: u64) -> usize {
    let h = obj.wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ key_src.wrapping_mul(0x85eb_ca6b)
        ^ key_src.rotate_left(17).wrapping_mul(0x27d4_eb2f);
    ((h >> 32) as usize) & (ATTR_NEG_SLOTS - 1)
}

/// Longest prototype chain an inherited-**load** site memorizes.
///
/// A `d.value` read whose answer lives four prototypes up re-walks the chain on
/// every execution: per hop it re-derives the ordinary-shape admission, the
/// accessor/`«m»`/builtin-method facts and the own-field slot, and it clones
/// the value. The site IC below memorizes the *shape ids of the live holders*
/// instead, so a hit is one `heap_get` plus one shape-id compare per hop and a
/// single live field read — the same proof `cached_inherited_method` already
/// makes for calls, extended to data loads.
///
/// The bound is a clean decline: a deeper chain (which no real program has) is
/// answered by the unchanged walk, so nothing is lost but the cache.
const INHERIT_LOAD_MAX_HOPS: usize = 6;

/// Direct-mapped buckets for the inherited-load site IC.
const INHERIT_LOAD_IC_SIZE: usize = 512;

/// How an inherited-load site's memorized chain terminates.
#[derive(Clone, Copy, PartialEq, Eq)]
enum InheritTerminal {
    /// The key is an own **data** field of the holder at `hop` (index into
    /// `hops`), at `slot`. The value is re-read live on every hit.
    Hit { hop: u8, slot: u32 },
    /// Every hop in the chain was admissible and none owned the key, and no
    /// builtin property for it was deleted anywhere on the chain — the answer
    /// the VM's walk returns is `undefined`.
    ProvenMiss,
}

/// One memorized inherited-data resolution for one `(function, site)`.
///
/// It stores **only immutable identifiers** — a heap owner id, the site's key
/// immediate, the receiver's shape id and the shape ids of the holders the walk
/// passed through — never a JS value, handle or native address. A moving
/// collection therefore cannot make an entry refer to another object, and the
/// whole entry is re-proved against the live chain before it is used.
///
/// Why a shape id re-proves the entire admission: shapes are immutable and
/// their ids are never reused (`create_shape` hands them out densely, a
/// transition interns a *new* shape), so for a fixed key the answers to every
/// question the walk asked — is this holder ordinary, does it carry a `«get»`
/// /`«set»` pair or a `«m»` private method, does it own the key and at which
/// slot, would `builtin_method_for` synthesize it — are functions of the shape
/// id alone. Adding, deleting, redefining or freezing a property on either the
/// receiver or a holder transitions that object to a new shape id, which is
/// exactly how prototype mutation invalidates the entry.
#[derive(Clone, Copy)]
struct InheritLoadEntry {
    heap: u64,
    /// `key_src` the site bakes into its helper call. A site that memorizes an
    /// entry is a constant-key site (`SITE_NONE` dynamic-key sites never learn),
    /// so this is fixed per site; comparing it re-proves the key without
    /// touching the name.
    key_src: u64,
    fid: u32,
    site: u32,
    receiver_shape: u32,
    /// `hops[..n_hops]` are the shape ids of the live holders, hop 0 being the
    /// receiver's direct prototype.
    n_hops: u8,
    terminal: InheritTerminal,
    hops: [u32; INHERIT_LOAD_MAX_HOPS],
}

pub struct CompiledUnit {
    /// The module the emitted code was lowered from. Every `NativeCtx` on a
    /// native stack points here, and `func_index_of` identifies a function by
    /// pointer identity within it, so it is never replaced at run time.
    module: Rc<BytecodeModule>,
    /// The *arena* the runtime handler builds its resume modules from. It is
    /// the same module until a dynamic `eval` / `Function` constructor merges
    /// runtime-compiled functions into the interpreter's arena, after which it
    /// is the grown module (whose compiled prefix is identical).
    arena: Rc<BytecodeModule>,
    /// Per-function argument retention policy derived from this module.
    argument_retention: Vec<bool>,
    /// The module as compiled, before any realm-bootstrap patch. A decline
    /// re-runs the program from here, so it must be the self-contained
    /// original (its prologue installs its own environment).
    original: Rc<BytecodeModule>,
    layout: ValueLayout,
    funcs: Vec<Option<CompiledFunction>>,
    /// `fid -> native entry address`; `0` means "not Tier-1 compiled".
    entries: Vec<usize>,
    code: CodeMapping,
    /// `(fid, packed pc) -> merged module` for the shared runtime handler.
    resume_cache: RefCell<HashMap<(u32, u64), VerifiedBaselineOperation>>,
    /// Whether `arena`'s function table has been verified once for the resume
    /// path. The base functions are byte-identical in every resume module, so
    /// they are verified once per arena and reused for every fallback PC; only
    /// the synthetic body is re-verified per PC (see
    /// [`VerifiedBaselineOperation::verify_synthetic`]). Reset when the arena
    /// grows (a dynamic `eval` / `Function` merge), which also clears
    /// `resume_cache`.
    base_verified: Cell<bool>,
    /// Allocation-poll budget: the GC safepoint (`jx_bl_gc_poll`) is a call
    /// before every allocating helper, so firing it on *every* such helper is
    /// itself a large per-operation cost once the guarded lanes hit. This
    /// shared counter is decremented at each poll site and the real
    /// `gc_maybe_collect` (whose own `collection_due` is the true allocation
    /// budget) only runs when it is exhausted, then the counter is reset. It
    /// lives on the unit — not the per-call `NativeCtx` — so a deep native
    /// recursion still polls (each frame gets a fresh `NativeCtx`, which would
    /// otherwise reset a per-frame budget and defer collection for the whole
    /// recursion).
    gc_budget: Cell<u64>,
    stats: BaselineStats,
    method_cache: [Cell<Option<InheritedMethodEntry>>; METHOD_CACHE_SIZE],
    method_cache_enabled: bool,
    /// Object-keyed proven-absence cache for the guarded store lane's
    /// writability probe (see [`AttrNegProof`]). One direct-mapped bucket per
    /// `(object, key)`, so a store site over many same-shape objects answers
    /// each of them without touching the attribute table.
    attr_neg: [Cell<Option<AttrNegProof>>; ATTR_NEG_SLOTS],
    /// `JX_BL_ATTR_NEG=0` turns the object-keyed absence cache off, so one
    /// binary can A/B it against the per-shape entry proof alone.
    attr_neg_enabled: bool,
    /// The inherited-**load** site IC: one memorized prototype chain per
    /// `(function, site)`. Bumped in the same places as `method_cache` (a
    /// rebuild lowers new code, so old site numbers mean something else).
    inherit_ics: [Cell<Option<InheritLoadEntry>>; INHERIT_LOAD_IC_SIZE],
    /// `inherit_ics`' fingerprints, so a probe that cannot match pays one
    /// 8-byte compare instead of copying a 64-byte entry.
    inherit_tags: [Cell<u64>; INHERIT_LOAD_IC_SIZE],
    /// `JX_INHERIT_LOAD_IC=0` turns the lane off, so one binary can A/B it.
    inherit_ic_enabled: bool,
    /// `JX_BL_LANE_IC=0` turns the widened guarded-site IC off (one way, no
    /// negative-descriptor proof in the entry), so one binary can A/B the
    /// widened lane-IC work: four ways per site (`emitter::IC_WAYS`) and the
    /// per-shape entry's `neg_*` absence proof. The object-keyed absence
    /// cache is gated separately by `JX_BL_ATTR_NEG`; everything else about
    /// the lanes is identical in both arms.
    lane_ic_enabled: bool,
    /// `JX_BL_PUSH_CONST=0` makes [`array_method_lane`] recompute the
    /// `"push"` name check through [`key_name`] instead of the precomputed
    /// [`build_push_mask`] table, so one binary can A/B the mask.
    push_const_enabled: bool,
    /// `push_mask[fid][k]` is true iff constant `k` of function `fid` is the
    /// string `"push"`: the exact predicate the fused `CallMethodConst`
    /// lane needs, answered with two indexed loads instead of a name lookup.
    /// Rebuilt with `funcs` in [`CompiledUnit::rebuild`].
    push_mask: Vec<Vec<bool>>,
    /// Bumped whenever [`CompiledUnit::rebuild`] replaces the function table,
    /// which moves every per-function site table. A context that cached the
    /// base pointer validates it against this before dereferencing.
    site_gen: Cell<u32>,
    /// The guarded property lanes' per-(heap, shape, name) resolution cache.
    lane_cache: RefCell<LaneCache>,
    /// The native frames' suspended abrupt completions, parallel to
    /// `Interpreter::frames` (one entry per Tier-1 frame).
    ///
    /// This is the Tier-1 mirror of the VM's private `pending_stack`: a
    /// `return`/`break`/`continue` that runs covering *finally* blocks
    /// suspends its completion here (kind + the finally block's resume PC +
    /// the break/continue target) until that block's trailing rethrow
    /// resumes it. Only the *kind* lives here — the value the completion
    /// carries is the handler block's catch register (a live frame register,
    /// and therefore a precise GC root) and `Frame::pending`, exactly as the
    /// VM carries it.
    pub pending_native: RefCell<Vec<NativePending>>,
    /// Per-function runtime park count and native-entry count — the input to
    /// the demote latch ([`Self::note_park`]). `Cell`s because the park helper
    /// reaches the unit through a raw pointer the emitted code also uses, so
    /// counting must not need a second `&mut`.
    park_calls: Vec<Cell<u32>>,
    native_entries: Vec<Cell<u32>>,
    /// The one-way demote latch, per function id. A latched body keeps its
    /// machine code installed (no unmapping, no dangling entry address) but
    /// every *call* to it takes the JX-VM — exactly the path a function the
    /// emitter refused already takes.
    demoted: Vec<Cell<bool>>,
    /// Whether the runtime latch may fire. **Off until the driver asks for it**
    /// ([`Self::enable_demote_latch`]): the library API keeps its documented
    /// per-function native behaviour for an embedder (and for the evidence
    /// suite, which measures exactly that); the admission policy belongs to the
    /// `jx` driver, which enables it and honours `JX_NATIVE_DEMOTE`.
    demote_latch: Cell<bool>,
    /// Set by [`tail_handoff`] when the JX-VM ran the bottom frame's remaining
    /// execution: the activation is over and its frame is **already unwound**,
    /// so [`CompiledUnit::finish_native`] must not pop it again. Carries the
    /// outcome so the completion (or the exact error) reaches the caller
    /// unchanged — the handoff never re-renders a value the VM produced.
    tail: RefCell<Option<TailHandoff>>,
    /// Set by [`tail_handoff`] when the JX-VM ran a parked **callee** frame
    /// (depth >= 2) to completion: a one-shot completion that the caller's
    /// `call_inner` takes (and delivers at its own call site) instead of
    /// reading `sub.result` / popping the frame the VM already popped.
    ///
    /// One-shot by construction: it is written in the callee's activation and
    /// taken in the `call_inner` that entered it, before that activation can
    /// report anything else, so two activations can never have one outstanding
    /// at the same time (a sub-run is pure VM — the interpreter never calls a
    /// Tier-1 entry — so a handoff cannot nest).
    callee_handoff: RefCell<Option<CalleeHandoff>>,
}

/// The completion of a callee (depth >= 2) tail handoff (see [`tail_handoff`]).
///
/// Delivered at the caller's `call_inner`, exactly where a natively-executed
/// callee's `sub.result` / `sub.thrown` would have been delivered.
enum CalleeHandoff {
    /// The VM returned this value from the callee.
    Returned(Value),
    /// The callee threw this exact value (not a rendered string, so the
    /// caller's own `try`/`catch` sees the original).
    Thrown(Value),
    /// The sub-run stopped but captured nothing. Unreachable by construction;
    /// delivered as a thrown error rather than a guessed value.
    Engine(String),
}

/// The result of a bottom-frame tail handoff (see [`tail_handoff`]).
struct TailHandoff {
    /// The VM's own completion for the frame, or the error it reported.
    outcome: Result<Value, String>,
    /// Did the VM unwind the parked frame? (A hard internal error can leave it
    /// in place; then the frame is still owned by the caller.)
    frame_unwound: bool,
}

impl CompiledUnit {
    /// Compile every function of a **verified** module.
    ///
    /// Unverified bytecode is rejected here and by the driver; a function
    /// whose shape the emitter cannot lower soundly is left to the JX-VM
    /// (its entry stays `0` and calls to it take the runtime path).
    pub fn compile(module: &BytecodeModule) -> Result<CompiledUnit, String> {
        let (layout, funcs, entries, code, stats) = Self::build_parts(module)?;
        let push_mask = build_push_mask(&funcs);
        let compiled = Rc::new(module.clone());
        Ok(CompiledUnit {
            module: Rc::clone(&compiled),
            arena: compiled,
            argument_retention: argument_retention(module),
            original: Rc::new(module.clone()),
            layout,
            funcs,
            entries,
            code,
            resume_cache: RefCell::new(HashMap::new()),
            base_verified: Cell::new(false),
            gc_budget: Cell::new(GC_POLL_BUDGET),
            stats,
            method_cache: std::array::from_fn(|_| Cell::new(None)),
            method_cache_enabled: std::env::var_os("JX_BL_METHOD_CACHE").as_deref()
                != Some(std::ffi::OsStr::new("0")),
            attr_neg: std::array::from_fn(|_| Cell::new(None)),
            attr_neg_enabled: std::env::var_os("JX_BL_ATTR_NEG").as_deref()
                != Some(std::ffi::OsStr::new("0")),
            inherit_ics: std::array::from_fn(|_| Cell::new(None)),
            inherit_tags: std::array::from_fn(|_| Cell::new(0)),
            inherit_ic_enabled: std::env::var_os("JX_INHERIT_LOAD_IC").as_deref()
                != Some(std::ffi::OsStr::new("0")),
            lane_ic_enabled: std::env::var_os("JX_BL_LANE_IC").as_deref()
                != Some(std::ffi::OsStr::new("0")),
            push_const_enabled: std::env::var_os("JX_BL_PUSH_CONST").as_deref()
                != Some(std::ffi::OsStr::new("0")),
            push_mask,
            site_gen: Cell::new(0),
            lane_cache: RefCell::new(LaneCache::new()),
            pending_native: RefCell::new(Vec::new()),
            park_calls: vec![Cell::new(0); module.functions.len()],
            native_entries: vec![Cell::new(0); module.functions.len()],
            demoted: vec![Cell::new(false); module.functions.len()],
            demote_latch: Cell::new(false),
            tail: RefCell::new(None),
            callee_handoff: RefCell::new(None),
        })
    }

    /// Let the runtime park latch fire for this unit (the `jx` driver's
    /// admission policy, gated by `JX_NATIVE_DEMOTE`).
    ///
    /// Off by default on purpose: `CompiledUnit` is a library type, and an
    /// embedder that compiles a module expects every function it can lower to
    /// run natively — the latch is a *policy* about whole-pipeline cost, which
    /// only the driver that owns the workload can decide to apply.
    pub fn enable_demote_latch(&mut self) {
        self.demote_latch.set(true);
    }

    /// Is the runtime park latch enabled for this unit?
    pub fn demote_latch_enabled(&self) -> bool {
        self.demote_latch.get()
    }

    /// Turn the widened guarded-site IC on or off (default on; the
    /// `JX_BL_LANE_IC=0` environment variable is the command-line spelling).
    ///
    /// Off is the pre-change lane, byte for byte: one way per site and no
    /// negative-descriptor proof. It exists so a single artifact can A/B the
    /// change, and so a test can prove the two arms answer identically.
    pub fn set_lane_ic_enabled(&mut self, on: bool) {
        self.lane_ic_enabled = on;
    }

    /// Is the widened guarded-site IC enabled for this unit?
    pub fn lane_ic_is_enabled(&self) -> bool {
        self.lane_ic_enabled
    }

    /// Rebuild this unit against a different (patched) module.
    ///
    /// The realm bootstrap rewrites the entry prologue so the native body
    /// *adopts* the environment the VM installed instead of building a
    /// second, builtin-less one. The machine code must therefore be lowered
    /// from the patched module, not from the original.
    fn rebuild(&mut self, module: Rc<BytecodeModule>) -> Result<(), String> {
        let (layout, funcs, entries, code, stats) = Self::build_parts(&module)?;
        self.argument_retention = argument_retention(&module);
        self.arena = Rc::clone(&module);
        self.module = module;
        self.layout = layout;
        self.funcs = funcs;
        self.push_mask = build_push_mask(&self.funcs);
        self.entries = entries;
        self.code = code;
        self.stats = stats;
        // Every per-function site table moved: a native context that cached a
        // base pointer must re-derive it (see `NativeCtx::site_table_ptr`).
        self.site_gen.set(self.site_gen.get().wrapping_add(1));
        for entry in &self.method_cache { entry.set(None); }
        for entry in &self.attr_neg { entry.set(None); }
        for entry in &self.inherit_ics { entry.set(None); }
        for tag in &self.inherit_tags { tag.set(0); }
        self.resume_cache.borrow_mut().clear();
        self.base_verified.set(false);
        self.pending_native.borrow_mut().clear();
        // A rebuild installs new entries; the latch's counters and its verdicts
        // describe the *previous* body, so they restart with it.
        let nfuncs = self.module.functions.len();
        self.park_calls = vec![Cell::new(0); nfuncs];
        self.native_entries = vec![Cell::new(0); nfuncs];
        self.demoted = vec![Cell::new(false); nfuncs];
        Ok(())
    }

    /// Count one park of native function `fid`, and latch it off once its parks
    /// are a real fraction of its calls (see [`should_demote`]).
    ///
    /// This is the **runtime** half of native admission. The static estimate
    /// ([`estimate_function`]) can only see operations the emitter has *no* lane
    /// for; a body whose operations all *have* lanes but whose lanes decline at
    /// run time — a typed-array element access, a string method call, a
    /// descriptor-exotic property — parks just as expensively and is invisible
    /// to it. This counter measures the real thing, so it does not need to know
    /// which op declined.
    ///
    /// The action is a one-way latch, and it is fail-closed in the strongest
    /// sense: a latched body is executed by the JX-VM, the engine's correctness
    /// floor, through the same path a function the emitter refused already
    /// takes. Its machine code stays mapped (so no entry address ever dangles)
    /// and its current activations keep running natively; only *calls* are
    /// redirected.
    fn note_park(&self, fid: usize) {
        if !self.demote_latch.get() || !demote_enabled() {
            return;
        }
        let Some(parks) = self.park_calls.get(fid) else { return };
        let n = parks.get().saturating_add(1);
        parks.set(n);
        if n < demote_parks() || self.is_demoted(fid) {
            return;
        }
        let calls = self.native_entries.get(fid).map_or(0, |c| c.get());
        if !should_demote(n, calls, demote_parks()) {
            return;
        }
        if let Some(d) = self.demoted.get(fid) {
            d.set(true);
            bump(&C_DEMOTED);
            bl_trace!("DBG demote fid={fid} parks={n} calls={calls}");
        }
    }

    /// Count one native entry into `fid` (the denominator of the latch's rate).
    fn note_native_call(&self, fid: usize) {
        if let Some(c) = self.native_entries.get(fid) {
            c.set(c.get().saturating_add(1));
        }
    }

    /// Has this body been latched off to the JX-VM?
    fn is_demoted(&self, fid: usize) -> bool {
        self.demoted.get(fid).is_some_and(|d| d.get())
    }

    /// Verify, lower and install every function of `module`.
    fn build_parts(
        module: &BytecodeModule,
    ) -> Result<
        (
            ValueLayout,
            Vec<Option<CompiledFunction>>,
            Vec<usize>,
            CodeMapping,
            BaselineStats,
        ),
        String,
    > {
        verify_module(module).map_err(|e| format!("bytecode verify failed: {e:?}"))?;
        let layout = discover_value_layout()
            .ok_or_else(|| "Tier-1: unsupported Value representation".to_string())?;
        let started = std::time::Instant::now();
        let direct_methods = std::env::var_os("JX_BL_REGISTER_CALLS").as_deref()
            != Some(std::ffi::OsStr::new("0"));
        let profile_helpers = std::env::var_os("JX_BL_PROFILE_HELPERS").is_some();
        let helpers = HelperAddrs {
            op: if profile_helpers { sampled_op as usize } else { jx_bl_op as usize },
            op_nolane: if profile_helpers { sampled_op_nolane as usize } else { jx_bl_op_nolane as usize },
            vm_op: jx_bl_vm_op as usize,
            gc_poll: jx_bl_gc_poll as usize,
            direct_methods,
            call: if profile_helpers { if direct_methods { sampled_register_call as usize } else { sampled_call as usize } } else if direct_methods { jx_bl_register_call as usize } else { jx_bl_call as usize },
            to_bool: jx_bl_to_bool as usize,
            release: jx_bl_release as usize,
            mov: jx_bl_mov as usize,
            const_clone: jx_bl_const as usize,
            ret: jx_bl_ret as usize,
            prop_load: if profile_helpers { sampled_prop_load as usize } else { jx_bl_prop_load as usize },
            str_length: jx_bl_str_length as usize,
            lexical_read: (std::env::var_os("JX_BL_LEXICAL").as_deref()
                != Some(std::ffi::OsStr::new("0")))
                .then_some(if profile_helpers { sampled_lexical as usize } else { jx_bl_lexical_read as usize }),
            // The guarded direct native read, with the exact VM operation as
            // its fallback. Off with the same flag: `JX_BL_LEXICAL=0` keeps
            // the generic-handler path, so behaviour is byte-identical.
            lex_read: (std::env::var_os("JX_BL_LEXICAL").as_deref()
                != Some(std::ffi::OsStr::new("0")))
                .then_some(if profile_helpers { sampled_lex_read as usize } else { emitter::jx_bl_lex_read as usize }),
            prop_store: if profile_helpers { sampled_prop_store as usize } else { jx_bl_prop_store as usize },
            alloc: jx_bl_alloc as usize,
            array_op: jx_bl_array_op as usize,
            unwind: jx_bl_unwind as usize,
            finally_resume: jx_bl_finally_resume as usize,
            catch: jx_bl_catch as usize,
        };
        let mut funcs: Vec<Option<CompiledFunction>> = Vec::with_capacity(module.functions.len());
        let mut compiled = 0u32;
        let mut declined = 0u32;
        for f in &module.functions {
            let __t0 = std::time::Instant::now();
            let r = compile_function(f, &layout, &helpers);
            let __dt = __t0.elapsed();
            if __dt.as_millis() >= 20 {
                bl_trace!(
                    "DBG slow-func name={} blocks={} regs={} handlers={} {}ms ok={}",
                    f.name,
                    f.blocks.len(),
                    f.register_count,
                    f.handlers.len(),
                    __dt.as_millis(),
                    r.is_some()
                );
            }
            match r {
                Some(c) => {
                    compiled += 1;
                    funcs.push(Some(c));
                }
                None => {
                    declined += 1;
                    funcs.push(None);
                }
            }
        }
        // Lay every function's code out end to end in one mapping.
        let mut total = 0usize;
        for f in funcs.iter().flatten() {
            total += f.code.len();
        }
        let mut blob = Vec::with_capacity(total);
        let mut entries = vec![0usize; module.functions.len()];
        for (i, f) in funcs.iter_mut().enumerate() {
            if let Some(f) = f {
                let at = blob.len();
                blob.extend_from_slice(&f.code);
                entries[i] = 0; // patched after the mapping exists
                f.entry = at;
            }
        }
        let code = CodeMapping::install(&blob)
            .ok_or_else(|| "Tier-1: cannot map executable memory".to_string())?;
        let base = code.base();
        for (i, e) in entries.iter_mut().enumerate() {
            if let Some(f) = &funcs[i] {
                *e = base + f.entry;
            }
        }
        let stats = BaselineStats {
            functions_compiled: compiled,
            functions_declined: declined,
            code_bytes: blob.len(),
            compile_nanos: started.elapsed().as_nanos() as u64,
            helper_calls: 0,
            vm_op_calls: 0,
            native_calls: 0,
            gc_polls: 0,
            gc_collections: 0,
            guard_misses: 0,
            bailouts: 0,
            ic_hits: 0,
            native_lex_hits: 0,
        };
        Ok((layout, funcs, entries, code, stats))
    }

    /// The native entry for `fid`, if it is Tier-1 compiled.
    pub fn entry_of(&self, fid: usize) -> Option<usize> {
        self.entries.get(fid).copied().filter(|e| *e != 0)
    }


    /// The bytecode PC a native code address belongs to (diagnostics and
    /// the "native execution really happened" evidence).
    pub fn pc_of_address(&self, fid: usize, addr: usize) -> Option<Pc> {
        let f = self.funcs.get(fid)?.as_ref()?;
        let base = self.code.base();
        if addr < base {
            return None;
        }
        let off = addr - base;
        if off < f.entry || off >= f.entry + f.code.len() {
            return None;
        }
        let rel = off - f.entry;
        // The last entry at or before `rel`.
        let mut best = None;
        for (at, pc) in &f.pc_map {
            if *at <= rel {
                best = Some(*pc);
            } else {
                break;
            }
        }
        best
    }

    /// The machine-code length of a compiled function (diagnostics).
    pub fn code_len(&self, fid: usize) -> usize {
        self.funcs
            .get(fid)
            .and_then(|f| f.as_ref())
            .map(|f| f.code.len())
            .unwrap_or(0)
    }

    /// The `(code offset, bytecode pc)` map of a compiled function.
    pub fn pc_map_of(&self, fid: usize) -> Vec<(usize, Pc)> {
        self.funcs
            .get(fid)
            .and_then(|f| f.as_ref())
            .map(|f| f.pc_map.clone())
            .unwrap_or_default()
    }

    /// Compilation evidence.
    pub fn stats(&self) -> BaselineStats {
        let (helper, vm_op, native, polls, collections, guards, bailouts, ic_hits) =
            snapshot_counters();
        let (native_lex_hits, _, _) = native_lexical_counts();
        BaselineStats {
            helper_calls: helper,
            vm_op_calls: vm_op,
            native_calls: native,
            gc_polls: polls,
            gc_collections: collections,
            guard_misses: guards,
            bailouts,
            ic_hits,
            native_lex_hits,
            ..self.stats
        }
    }

    // ---- drivers -------------------------------------------------------

    /// Run one function of the module through Tier 1 with `args`.
    ///
    /// The interpreter must be quiet (no live frames): Tier-1 frames are
    /// pushed with `prepare_call`, exactly as the VM pushes them.
    pub fn run_function(
        &mut self,
        interp: &mut Interpreter,
        fid: u32,
        args: Vec<Value>,
    ) -> Result<Value, String> {
        verify_module(&self.module).map_err(|e| format!("bytecode verify failed: {e:?}"))?;
        if interp.frames.is_empty() == false {
            return Err("Tier-1: interpreter must be frame-free".into());
        }
        if interp.module.is_none() {
            interp.module = Some(Rc::clone(&self.module));
        }
        self.arena = interp
            .module
            .as_ref()
            .map(Rc::clone)
            .unwrap_or_else(|| Rc::clone(&self.module));
        let Some(entry) = self.entry_of(fid as usize) else {
            // Not Tier-1 compiled: the JX-VM runs it (never a refusal).
            return interp.run(&self.module);
        };
        let func = self
            .module
            .functions
            .get(fid as usize)
            .ok_or_else(|| format!("Tier-1: function {fid} out of range"))?;
        if func.param_count as usize != args.len() {
            return Err(format!(
                "Tier-1: function {fid} takes {} params, got {}",
                func.param_count,
                args.len()
            ));
        }
        let callee = Value::Closure {
            func: fid as usize,
            env: 0,
        };
        interp.prepare_call(&self.module, callee, Value::Undefined, None, args)?;
        self.pending_native.borrow_mut().push(NativePending::default());
        let (status, result, thrown, unobserved) = self.call_native(interp, entry);
        self.finish_native(interp, status, result, thrown, fid, unobserved)
    }

    /// Run the module's entry function (a whole program) through Tier 1.
    ///
    /// A script's `<main>` installs the global environment (and with it the
    /// standard builtins) in its first two instructions. Tier-1 needs a
    /// global environment *before* it can hand a frame to the shared runtime
    /// handler, so the driver performs that installation once through the
    /// VM and then lets the native body adopt the very same environment
    /// object: the program's own `SetGlobalEnv` becomes a no-op instead of
    /// building a second, builtin-less realm.
    pub fn run_program(&mut self, interp: &mut Interpreter) -> Result<Value, String> {
        verify_module(&self.module).map_err(|e| format!("bytecode verify failed: {e:?}"))?;
        if !interp.frames.is_empty() {
            return Err("Tier-1: interpreter must be frame-free".into());
        }
        // `[[SourceText]]` probe, before the realm bootstrap runs (see
        // `SRC_PROBE_ENV`): the state the driver's registration left behind.
        if baseline_debug_enabled() && src_probe_enabled() {
            src_probe_matrix(interp, &self.original, "orig", 10);
            src_probe_matrix(interp, &self.module, "pre", 10);
        }
        let entry_fid = self.module.entry;
        let mut module: Rc<BytecodeModule> = Rc::clone(&self.module);
        // The driver installs the `[[SourceText]]` table (ES §20.2.4.6) before
        // any tier runs, validated against *this* module's function ids. Take
        // it as it stands, so it can be republished after the realm bootstrap
        // below — see [`Self::snapshot_fn_sources`].
        let fn_sources = self.snapshot_fn_sources(interp);
        if interp.global_env.is_none() {
            if let Some(patched) = self.bootstrap_global_env(interp, entry_fid)? {
                // The native body must be lowered from the *patched* module:
                // its prologue adopts the installed environment instead of
                // building a second, builtin-less one. Rebuilding here (once
                // per program) keeps `compile` free of interpreter state.
                self.rebuild(Rc::clone(&patched))?;
                module = patched;
            }
        }
        // The bootstrap installed the realm through its own arena; the
        // program's arena (patched or not) is what the native body and every
        // later runtime-handler resume must run against. `arena` is reset
        // here because a unit can outlive a run: a dynamic `eval` in an
        // earlier run leaves it pointing at that run's grown module.
        self.arena = Rc::clone(&module);
        interp.module = Some(Rc::clone(&module));
        // Republish the table against the module this activation really runs
        // (the bootstrap's module swap is over). Without this the native tier
        // answers a DIFFERENT `Function.prototype.toString` text than the
        // JX-VM for a function whose id collides with a module the bootstrap
        // installed — measured: the second function of a module lost its
        // source text on the native tier only, so `(class A{ m(){} })`
        // answered `function A() { [native code] }` where the JX-VM (and
        // node v22.24.0) answer `class A{ m(){} }`. Every text is read back
        // through the module the driver registered it for, so nothing is
        // re-derived or invented: a function with no retained text keeps
        // none, and the call is skipped entirely when the table is empty.
        if let Some(texts) = fn_sources {
            interp.eval_cache.set_fn_sources(&texts, &module.functions);
        }
        let Some(entry) = self.entry_of(entry_fid as usize) else {
            return interp.run(&module);
        };
        let callee = Value::Closure {
            func: entry_fid as usize,
            env: 0,
        };
        interp.prepare_call(&module, callee, Value::Undefined, None, Vec::new())?;
        self.pending_native.borrow_mut().push(NativePending::default());
        let (status, result, thrown, unobserved) = self.call_native(interp, entry);
        self.finish_native(interp, status, result, thrown, entry_fid, unobserved)
    }

    /// The interpreter's `[[SourceText]]` table, read back through the module
    /// this unit was compiled from.
    ///
    /// `None` (and the whole `None` return) means "nothing retained": a
    /// function the front end could not attribute, a synthesized harness stub,
    /// `<main>`, or an interpreter with no table at all. The snapshot is taken
    /// **before** the realm bootstrap runs, so it observes exactly the entries
    /// the driver installed — reading each text back with the very function the
    /// table validated it against, which is what keeps the snapshot fail-closed:
    /// a text is carried over only where the table already answered it for that
    /// exact function, and nothing is ever re-derived or guessed.
    fn snapshot_fn_sources(&self, interp: &Interpreter) -> Option<Vec<Option<Rc<str>>>> {
        if interp.eval_cache.fn_source_count() == 0 {
            return None;
        }
        Some(
            (0..self.module.functions.len())
                .map(|i| {
                    interp
                        .eval_cache
                        .fn_source(i as u32, &self.module.functions[i])
                })
                .collect(),
        )
    }

    /// Install the global environment through the VM, and — the first time,
    /// when the entry prologue still builds its own — return the module the
    /// native body should run instead (with the prologue patched to adopt
    /// the installed one).
    ///
    /// The realm installation happens on **every** call: a unit is reusable
    /// across interpreters, and each fresh one needs its own realm before
    /// the shared runtime handler can park a frame. Only the prologue patch
    /// is once-only, because after it the prologue already adopts.
    fn bootstrap_global_env(
        &self,
        interp: &mut Interpreter,
        entry_fid: u32,
    ) -> Result<Option<Rc<BytecodeModule>>, String> {
        let entry = self
            .module
            .functions
            .get(entry_fid as usize)
            .ok_or_else(|| format!("Tier-1: entry function {entry_fid} out of range"))?;
        // Recognise the `<main>` prologue: NewObject{genv}; SetGlobalEnv{genv}.
        // Once patched, the first instruction is `GetGlobalEnv` instead, so
        // this is false on every later call and only the patch is skipped.
        let first = entry.blocks.first();
        let adopts = match (
            first.and_then(|b| b.instrs.first()),
            first.and_then(|b| b.instrs.get(1)),
        ) {
            (Some(Instr::NewObject { dst: g }), Some(Instr::SetGlobalEnv { env: e })) => g == e,
            _ => false,
        };
        // A one-function module that performs the installation and hands the
        // environment object back, so the native body can adopt it.
        let mut boot = BytecodeFunction {
            name: "«baseline-bootstrap»".into(),
            param_count: 0,
            register_count: 3,
            constants: vec![Constant::Str("«baseline-genv»".into())],
            blocks: Vec::new(),
            handlers: Vec::new(),
            markers: Vec::new(),
            src_map: Vec::new(),
        };
        let block = crate::vm::Block {
            instrs: vec![
                Instr::NewObject { dst: 0 },
                Instr::SetGlobalEnv { env: 0 },
                Instr::NewObject { dst: 1 },
                Instr::SetPropConst {
                    dst: 2,
                    obj: 1,
                    key: 0,
                    val: 0,
                },
                Instr::Ret { val: 1 },
            ],
        };
        boot.blocks.push(block);
        // Markers are derived from the opcode contract, exactly as the
        // verifier requires (never hand-written).
        for (off, i) in boot.blocks[0].instrs.iter().enumerate() {
            let op = i.opcode();
            let at = Pc::new(0, off as u32);
            if op.may_allocate() {
                boot.markers.push(crate::vm::Marker {
                    pc: at,
                    kind: crate::vm::MarkerKind::Alloc,
                });
            }
            if op.may_call() {
                boot.markers.push(crate::vm::Marker {
                    pc: at,
                    kind: crate::vm::MarkerKind::Call,
                });
            }
            if op.is_safepoint() {
                boot.markers.push(crate::vm::Marker {
                    pc: at,
                    kind: crate::vm::MarkerKind::Safepoint,
                });
            }
        }
        let boot_module = BytecodeModule {
            version: self.module.version,
            functions: vec![boot],
            entry: 0,
        };
        verify_module(&boot_module).map_err(|e| format!("Tier-1 bootstrap verify: {e:?}"))?;
        let holder = interp.run(&boot_module).map_err(|e| format!("Tier-1 bootstrap run: {e}"))?;
        let Value::Object(holder) = holder else {
            return Err("Tier-1 bootstrap did not produce the environment holder".into());
        };
        let genv = match heap_get(&interp.heap, holder)?.fields.first() {
            Some(Value::Object(o)) => *o,
            _ => return Err("Tier-1 bootstrap holder lost the environment".into()),
        };
        // Already patched (a later `run_program` on the same unit): the realm
        // is installed and the prologue already adopts it.
        if !adopts {
            return Ok(None);
        }
        // Patch the entry prologue: the native body adopts the installed
        // environment instead of building a second one.
        let genv_reg = match &entry.blocks[0].instrs[0] {
            Instr::NewObject { dst } => *dst,
            _ => return Ok(None),
        };
        let mut patched = (*self.module).clone();
        let entry_mut = &mut patched.functions[entry_fid as usize];
        let block0 = &mut entry_mut.blocks[0];
        block0.instrs[0] = Instr::GetGlobalEnv { dst: genv_reg };
        block0.instrs[1] = Instr::Mov {
            dst: genv_reg,
            src: genv_reg,
        };
        // Keep the environment reachable from the global environment itself
        // so a later GC cannot collect it while native code runs.
        let _ = genv;
        // The markers are part of the verified contract: they are derived
        // from the opcode, so rewriting the prologue invalidates them.
        //
        // The patch rewrites ONLY the prologue's first two instructions, so
        // every other PC is unchanged — and with it every marker the source
        // lowerer derived. That matters most for the handler markers: a
        // finally block and a catch block that rethrows have the *same*
        // instruction shape (`Catch` + `Throw` of the catch register), so
        // `CatchHandler` versus `FinallyResume` is the lowerer's intent and
        // cannot be recovered from the instruction stream. Recompute the
        // opcode-derived markers for the patched body and keep the rest.
        let prologue_end = crate::vm::Pc::new(0, 2);
        let kept: Vec<crate::vm::Marker> = entry_mut
            .markers
            .iter()
            .filter(|m| {
                !matches!(
                    m.kind,
                    crate::vm::MarkerKind::Alloc
                        | crate::vm::MarkerKind::Call
                        | crate::vm::MarkerKind::Safepoint
                ) && !(m.pc < prologue_end)
            })
            .cloned()
            .collect();
        entry_mut.markers.clear();
        for (bi, b) in entry_mut.blocks.iter().enumerate() {
            for (oi, i) in b.instrs.iter().enumerate() {
                let op = i.opcode();
                let at = crate::vm::Pc::new(bi as u32, oi as u32);
                if op.may_allocate() {
                    entry_mut.markers.push(crate::vm::Marker {
                        pc: at,
                        kind: crate::vm::MarkerKind::Alloc,
                    });
                }
                if op.may_call() {
                    entry_mut.markers.push(crate::vm::Marker {
                        pc: at,
                        kind: crate::vm::MarkerKind::Call,
                    });
                }
                if op.is_safepoint() {
                    entry_mut.markers.push(crate::vm::Marker {
                        pc: at,
                        kind: crate::vm::MarkerKind::Safepoint,
                    });
                }
            }
        }
        entry_mut.markers.extend(kept);
        Ok(Some(Rc::new(patched)))
    }

    /// Enter native code for `entry` with the top frame as its frame. Returns
    /// the status, the completion value, the thrown value, and whether the
    /// activation is still *unobservable* (no runtime handler ran, so a
    /// decline can still be answered by the VM without replaying effects).
    pub fn call_native(
        &mut self,
        interp: &mut Interpreter,
        entry: usize,
    ) -> (i64, Value, Value, bool) {
        // A script's entry prologue builds its own global environment. Doing
        // that inside the native body would install a realm WITHOUT the
        // standard builtins — the VM's own `SetGlobalEnv` initialises them,
        // the runtime handler only records the object — and every later
        // builtin read would answer `undefined`, which is a wrong answer,
        // not a decline. Install the realm the way [`Self::run_program`]
        // does — through the VM, with the prologue patched to adopt it —
        // before entering, so every entry path runs the same program.
        //
        // The bootstrap's VM run needs an idle frame stack, so the caller's
        // frame is parked out of it and restored immediately afterwards:
        // popping and re-pushing a `Vec` element does not move it (the
        // buffer is retained), so the frame pointer taken below is valid.
        let mut entry = entry;
        if interp.global_env.is_none() && !interp.frames.is_empty() {
            let parked = interp.frames.pop();
            let saved_module = interp.module.take();
            // The bootstrap runs a one-function module through the JX-VM, so
            // the interpreter's `[[SourceText]]` table must be republished
            // against this program's module afterwards (see
            // [`Self::snapshot_fn_sources`] and `run_program`).
            let fn_sources = self.snapshot_fn_sources(interp);
            let boot = self.bootstrap_global_env(interp, self.module.entry);
            if let Some(m) = saved_module {
                interp.module = Some(m);
            }
            if let Some(f) = parked {
                interp.frames.push(f);
            }
            match boot {
                Ok(Some(patched)) => {
                    // The native body must be lowered from the patched
                    // module, and the running arena is the patched one.
                    interp.module = Some(Rc::clone(&patched));
                    if self.rebuild(patched).is_err() {
                        return (ST_DECLINE, Value::Undefined, Value::Undefined, true);
                    }
                    // The rebuild invalidates the caller's entry address.
                    let fid = match interp.frames.last() {
                        Some(f) => f.func as usize,
                        None => return (ST_DECLINE, Value::Undefined, Value::Undefined, true),
                    };
                    match self.entries.get(fid) {
                        Some(&e) if e != 0 => entry = e,
                        _ => return (ST_DECLINE, Value::Undefined, Value::Undefined, true),
                    }
                }
                Ok(None) => {}
                Err(_) => return (ST_DECLINE, Value::Undefined, Value::Undefined, true),
            }
            if let Some(texts) = fn_sources {
                interp
                    .eval_cache
                    .set_fn_sources(&texts, &self.module.functions);
            }
        }
        // Take the frame pointer first: the raw pointer outlives the borrow,
        // and the context needs a second (raw) borrow of the interpreter.
        let frame: *mut Frame = match interp.frames.last_mut() {
            Some(f) => f as *mut Frame,
            None => return (ST_DECLINE, Value::Undefined, Value::Undefined, true),
        };
        let consts = self
            .funcs
            .iter()
            .flatten()
            .find(|f| f.entry + self.code.base() == entry)
            .map(|f| f.consts.as_ptr())
            .unwrap_or(std::ptr::null());
        let handlers_before = snapshot_counters().0 + snapshot_counters().1;
        // A handoff outcome is consumed by exactly one `finish_native`; drop any
        // stale one before native code can run, so a previous run can never
        // answer for this one. A callee handoff belongs to a `call_inner`, so a
        // leftover at a program boundary is the same class of staleness.
        *self.tail.borrow_mut() = None;
        *self.callee_handoff.borrow_mut() = None;
        let mut ctx = unsafe {
            NativeCtx::new(
                interp as *mut Interpreter,
                Rc::as_ptr(&self.module),
                frame,
                consts,
                self.entries.as_ptr(),
                self.entries.len(),
                self as *mut CompiledUnit,
            )
        };
        let f: extern "C" fn(*mut NativeCtx) -> i64 = unsafe { std::mem::transmute(entry) };
        let status = f(&mut ctx as *mut NativeCtx);
        // Move the payloads out (a `ptr::read` would leave the originals to
        // be dropped again when the context goes out of scope).
        let result = std::mem::replace(&mut ctx.result, Value::Undefined);
        let thrown = std::mem::replace(&mut ctx.thrown, Value::Undefined);
        let handlers_after = snapshot_counters().0 + snapshot_counters().1;
        let unobserved = handlers_after == handlers_before;
        (status, result, thrown, unobserved)
    }

    /// Pop the native frame and turn its completion into a result.
    pub fn finish_native(
        &mut self,
        interp: &mut Interpreter,
        status: i64,
        result: Value,
        thrown: Value,
        fid: u32,
        unobserved: bool,
    ) -> Result<Value, String> {
        self.pending_native.borrow_mut().pop();
        // A callee handoff is consumed by the `call_inner` that entered the
        // activation, so one reaching a *finish* (a program boundary) means the
        // delivery was skipped — never silently ignore it.
        debug_assert!(
            self.callee_handoff.borrow().is_none(),
            "a callee tail handoff reached finish_native undelivered"
        );
        // The bottom-frame tail handoff ran the rest of this activation on the
        // JX-VM itself (see [`tail_handoff`]): the frame — and, for an abrupt
        // completion, the whole frame stack — is already unwound, and the
        // completion is the VM's own, so it is returned verbatim rather than
        // re-derived from `status`.
        // Take the outcome out first: the borrow ends here, so the completion
        // below (which runs the VM's job checkpoint) cannot alias it.
        let tail = self.tail.borrow_mut().take();
        if let Some(tail) = tail {
            if !tail.frame_unwound {
                interp.frames.pop().ok_or("Tier-1: frame vanished")?;
            }
            return match tail.outcome {
                Ok(v) => {
                    // Same checkpoint the VM's own top-level `exec` runs: the
                    // handed-off program has completed and the frame stack is
                    // quiet. Parked operations (and the handoff) suppress it,
                    // so this is where a queued reaction runs.
                    interp.drain_microtasks_at_script_end()?;
                    Ok(v)
                }
                Err(e) => Err(e),
            };
        }
        interp.frames.pop().ok_or("Tier-1: frame vanished")?;
        match status {
            ST_OK | ST_COMPLETED => {
                // The synchronous program/job this native body ran has
                // completed and the frame stack is quiet, so THIS is the
                // promise-job checkpoint: exactly the point where the VM's own
                // top-level `exec` drains `promise_jobs`. Parked operations run
                // with that checkpoint suppressed (a reaction must not run
                // between two statements of the same script), so without this
                // call a queued microtask would never run at all. A no-op when
                // the queue is empty or a frame is still live.
                interp.drain_microtasks_at_script_end()?;
                Ok(result)
            }
            ST_THROWN => Err(render_uncaught(interp, &thrown)),
            ST_DECLINE => {
                // Tier-1 could not continue. This is only sound when nothing
                // observable has happened yet, so the program is re-run from
                // its verified bytecode on a fresh interpreter: the same
                // answer the VM alone would have produced.
                bump(&C_DECLINES);
                if !unobserved || interp.printed {
                    return Err("Tier-1 declined after observable work".into());
                }
                let mut fresh = Interpreter::new();
                fresh.run(&self.original)
            }
            other => Err(format!("Tier-1: unknown native status {other} (function {fid})")),
        }
    }

    /// The merged module that resumes `func` at `pc` for one operation.
    fn resume_module(&self, func: &BytecodeFunction, pc: Pc, has_env: bool) -> Result<VerifiedBaselineOperation, String> {
        let key = (
            func_index_of(&self.module, func),
            pack_pc(pc.block, pc.offset) | ((has_env as u64) << 63),
        );
        if let Some(m) = self.resume_cache.borrow().get(&key) {
            return Ok(m.clone());
        }
        // Verify the base arena exactly once and reuse its already-verified
        // functions for every fallback PC of this module. The resume module is
        // a byte-identical clone of `arena.functions` plus one appended
        // synthetic body, so re-verifying the whole base table per distinct PC
        // was the fixed per-PC cost that made `addition/bigint-arithmetic`
        // exceed 10 s under `JX_GRANULAR_FALLBACK=1` (74 % of the time was in
        // `verify_function`, with only 0.24 % in the clone). A base that does
        // not verify declines here (fail-closed); the cache only ever holds a
        // module whose base was verified and whose synthetic body is verified
        // by `verify_synthetic`.
        if !self.base_verified.get() {
            verify_module(&self.arena)
                .map_err(|e| format!("Tier-1: base module verify failed: {e:?}"))?;
            self.base_verified.set(true);
        }
        let module = build_resume_module(&self.arena, func, pc, has_env)
            .ok_or("Tier-1: cannot build the runtime-handler module")?;
        let merged = VerifiedBaselineOperation::verify_synthetic(module)?;
        self.resume_cache
            .borrow_mut()
            .insert(key, merged.clone());
        Ok(merged)
    }

    /// The materialized constant pool of a compiled function.
    fn consts_ptr(&self, fid: usize) -> *const Value {
        match self.funcs.get(fid).and_then(|f| f.as_ref()) {
            Some(f) => f.consts.as_ptr(),
            None => std::ptr::null(),
        }
    }

    /// The guarded-property site table of `fid`: a pointer to its first entry,
    /// the number of **sites** it holds (each site is [`emitter::IC_WAYS`]
    /// entries), and the generation the pointer was derived at.
    ///
    /// A native context caches this triple so a property operation does not
    /// walk `funcs[fid]` → the `Option` → the `Vec` header on every hit. The
    /// pointer is into the function's own `ics` allocation, which is never
    /// resized after compilation (only replaced wholesale by
    /// [`CompiledUnit::rebuild`], which is exactly what [`Self::site_gen`]
    /// tracks).
    pub(crate) fn site_table(&self, fid: usize) -> (*mut emitter::IcEntry, u32, u32) {
        let gen = self.site_gen.get();
        match self.funcs.get(fid).and_then(|f| f.as_ref()) {
            Some(f) if !f.ics.is_empty() => (
                f.ics[0].as_ptr(),
                (f.ics.len() / emitter::IC_WAYS) as u32,
                gen,
            ),
            _ => (std::ptr::null_mut(), 0, gen),
        }
    }

    /// The generation of the current function table (see [`Self::site_table`]).
    pub(crate) fn site_generation(&self) -> u32 {
        self.site_gen.get()
    }
}

/// Index of `func` inside `module` (identity by pointer is not available for
/// a borrowed struct, so match on the name + shape, which the lowerer keeps
/// unique per function).
fn func_index_of(module: &BytecodeModule, func: &BytecodeFunction) -> u32 {
    module
        .functions
        .iter()
        .position(|f| std::ptr::eq(f, func))
        .map(|i| i as u32)
        .unwrap_or(u32::MAX)
}

/// Render an uncaught exception the way the VM's own entry point does.
fn render_uncaught(interp: &Interpreter, v: &Value) -> String {
    interp.uncaught_err(v)
}

// ---------------------------------------------------------------------------
// Native exception dispatch (BASELINE R8)
//
// The VM's handler table is the source of truth: a Tier-1 frame carries the
// very same `Frame::handlers` the interpreter's `unwind` consults (it is
// cloned from the function by `prepare_call` and never mutated), so the
// native dispatch below runs the *same* selection rule on the *same* table
// — `exceptions::plan_unwind` is called directly, not reimplemented.
//
// What is replicated (the VM's helpers are private to `vm::interpreter`) is
// the finally/catch *classification* of a handler block, from the marker
// protocol the lowerer always emits: a handler whose block carries a
// `FinallyResume { handler }` marker is a finally; one whose block starts
// with a `Catch` carrying a `CatchHandler` marker is a catch. A function
// with any handler that is neither is not admitted to Tier 1 at all (the
// emitter declines it), so the structural fallback the VM keeps for
// hand-built bytecode is never needed here.
// ---------------------------------------------------------------------------

/// A suspended abrupt completion on one Tier-1 frame: the kind, the resume
/// PC of the finally block it is waiting on (never a valid PC for a throw,
/// which cannot be resumed), and the break/continue target block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NativePending {
    /// 0 = none, 1 = return, 2 = break, 3 = continue, 4 = throw.
    pub kind: u8,
    /// Packed PC of the finally block's trailing rethrow.
    pub resume_pc: u64,
    /// Break/continue target block (0 when not applicable).
    pub target: u32,
}

const NP_NONE: u8 = 0;
const NP_RETURN: u8 = 1;
const NP_BREAK: u8 = 2;
const NP_CONTINUE: u8 = 3;
const NP_THROW: u8 = 4;

/// A resume PC that no `FinallyResume` marker can name (a throw entry is
/// never resumable, exactly like the VM's `resume_pc: None`).
const NP_NO_RESUME: u64 = u64::MAX;

/// `val_reg` sentinel: the completion's value is `ctx.thrown`.
const VAL_CTX_THROWN: u32 = u32::MAX;
/// `val_reg` sentinel: the completion carries no value (break/continue).
const VAL_NONE: u32 = u32::MAX - 1;

/// The `FinallyResume` marker PC of the handler block `handler_block`, if
/// the lowerer annotated it (the VM's `explicit_finally_resume`).
pub fn finally_resume_pc(func: &BytecodeFunction, handler_block: BlockId) -> Option<Pc> {
    let h = Pc::new(handler_block, 0);
    func.markers.iter().find_map(|m| match m.kind {
        MarkerKind::FinallyResume { handler } if handler == h => Some(m.pc),
        _ => None,
    })
}

/// Is `h` a *finally* handler (its block runs a cleanup and rethrows) rather
/// than a catch? Marker protocol only — see the section comment.
pub fn is_finally_handler(func: &BytecodeFunction, h: &Handler) -> bool {
    if finally_resume_pc(func, h.handler.block).is_some() {
        return true;
    }
    if func
        .markers
        .iter()
        .any(|m| m.pc == h.handler && m.kind == MarkerKind::CatchHandler)
    {
        return false;
    }
    // Unannotated: not classifiable. The emitter declines such functions, so
    // this arm is unreachable for admitted bytecode.
    false
}

/// The innermost *finally* block among the plan's covering handlers, with
/// the PC of that block's trailing rethrow — the VM's `innermost_finally`,
/// marker protocol only.
pub fn innermost_finally_pc(
    func: &BytecodeFunction,
    handlers: &[Handler],
    plan: &UnwindPlan,
) -> Option<(Pc, Option<Pc>)> {
    let mut candidates: Vec<Pc> = Vec::with_capacity(plan.finally_pcs.len() + 1);
    candidates.push(plan.target_pc);
    candidates.extend_from_slice(&plan.finally_pcs);
    for cand in candidates {
        let Some(h) = handlers.iter().find(|h| h.handler == cand) else {
            continue;
        };
        if !is_finally_handler(func, h) {
            continue;
        }
        let resume_pc = finally_resume_pc(func, cand.block);
        return Some((cand, resume_pc));
    }
    None
}

/// Pad or truncate the unit's suspended-completion stack to the live frame
/// count (the VM's `sync_pending` discipline: frames are pushed by
/// `prepare_call`, which cannot touch this state).
unsafe fn pending_sync(ctx: &mut NativeCtx) {
    let n = (*ctx.interp).frames.len();
    let mut v = (*ctx.unit).pending_native.borrow_mut();
    if v.len() < n {
        v.resize(n, NativePending::default());
    } else if v.len() > n {
        v.truncate(n);
    }
}

/// Record the top frame's suspended completion.
unsafe fn pending_set(ctx: &mut NativeCtx, kind: u8, resume_pc: u64, target: u32) {
    pending_sync(ctx);
    if let Some(slot) = (*ctx.unit).pending_native.borrow_mut().last_mut() {
        *slot = NativePending { kind, resume_pc, target };
    }
}

/// Clear the top frame's suspended completion (a completion that took its
/// final action, exactly like the VM's `completion_transfer`).
unsafe fn pending_clear(ctx: &mut NativeCtx) {
    pending_sync(ctx);
    if let Some(slot) = (*ctx.unit).pending_native.borrow_mut().last_mut() {
        *slot = NativePending::default();
    }
}

/// Take the top frame's suspended completion when `pc` is its resume point.
unsafe fn pending_take_at(ctx: &mut NativeCtx, pc: Pc) -> Option<NativePending> {
    pending_sync(ctx);
    let mut v = (*ctx.unit).pending_native.borrow_mut();
    let hit = matches!(v.last(), Some(p) if p.kind != NP_NONE && p.kind != NP_THROW
        && p.resume_pc == pc.to_u64());
    if hit {
        let taken = v.last().copied();
        if let Some(slot) = v.last_mut() {
            *slot = NativePending::default();
        }
        taken
    } else {
        None
    }
}

/// The unified abrupt-completion protocol, native.
///
/// `kind`: 0 = throw, 1 = return, 2 = break, 3 = continue.
/// `val_reg`: a register holding the completion's value, [`VAL_CTX_THROWN`]
/// (`ctx.thrown`), or [`VAL_NONE`] (no value).
/// `target`: the break/continue target block.
///
/// Returns [`ST_OK`] with `ctx.unwind_target` set to the block control
/// transferred to, [`ST_COMPLETED`] (a return that took its final action),
/// [`ST_THROWN`] (an exception leaving the frame) or [`ST_DECLINE`].
unsafe fn unwind_inner(
    ctx: &mut NativeCtx,
    pc: Pc,
    kind: u32,
    val_reg: u32,
    target: u32,
) -> i64 {
    let interp = &mut *ctx.interp;
    let module = &*ctx.module;
    let Some(func) = module.functions.get((*ctx.frame).func as usize) else {
        return ST_DECLINE;
    };
    let handlers = &func.handlers;
    let completion = match kind {
        1 => Completion::Return,
        2 => Completion::Break,
        3 => Completion::Continue,
        _ => Completion::Throw,
    };
    let value: Option<Value> = match val_reg {
        VAL_CTX_THROWN => Some(ctx.thrown.clone()),
        VAL_NONE => None,
        r => match ctx.reg(r) {
            Some(v) => Some(v),
            None => return ST_DECLINE,
        },
    };
    let Some(plan) = exceptions::plan_unwind(handlers, pc, completion) else {
        // No covering handler: the completion takes its final action now.
        return match completion {
            Completion::Throw => {
                if let Some(v) = value {
                    ctx.thrown = v;
                }
                ST_THROWN
            }
            Completion::Return => {
                ctx.result = value.unwrap_or(Value::Undefined);
                ST_COMPLETED
            }
            Completion::Break | Completion::Continue => {
                pending_clear(ctx);
                ctx.unwind_target = target;
                ST_OK
            }
            Completion::Normal => ST_DECLINE,
        };
    };
    match completion {
        Completion::Throw => {
            // The VM's `unwind`: transfer to the innermost covering handler
            // (a catch block, or a finally's exceptional path), binding the
            // pending exception for its entry `Catch`.
            let frame = &mut *ctx.frame;
            frame.pc = plan.target_pc;
            frame.pending = Some(value.unwrap_or(Value::Undefined));
            drop(frame);
            pending_set(ctx, NP_THROW, NP_NO_RESUME, 0);
            ctx.unwind_target = plan.target_pc.block;
            ST_OK
        }
        _ => {
            // Return/break/continue run covering *finally* blocks
            // inner-to-outer and never a catch: enter the innermost finally
            // and suspend the completion there.
            if let Some((fe_pc, resume_pc)) = innermost_finally_pc(func, handlers, &plan) {
                let np_kind = match completion {
                    Completion::Return => NP_RETURN,
                    Completion::Break => NP_BREAK,
                    Completion::Continue => NP_CONTINUE,
                    _ => NP_NONE,
                };
                let frame = &mut *ctx.frame;
                frame.pc = fe_pc;
                frame.pending = Some(value.clone().unwrap_or(Value::Undefined));
                drop(frame);
                pending_set(
                    ctx,
                    np_kind,
                    resume_pc.map(|p| p.to_u64()).unwrap_or(NP_NO_RESUME),
                    target,
                );
                ctx.unwind_target = fe_pc.block;
                return ST_OK;
            }
            match completion {
                Completion::Return => {
                    ctx.result = value.unwrap_or(Value::Undefined);
                    ST_COMPLETED
                }
                _ => {
                    pending_clear(ctx);
                    ctx.unwind_target = target;
                    ST_OK
                }
            }
        }
    }
}

/// `jx_bl_unwind(ctx, pc, kind, val_reg, target)` — the abrupt-completion
/// protocol of [`unwind_inner`], for the emitter's `Throw`/`Ret`/
/// `Break`/`Continue` lowering and for a throw arriving from a callee.
unsafe extern "C" fn jx_bl_unwind(
    ctx: *mut NativeCtx,
    pc: u64,
    kind: u64,
    val_reg: u64,
    target: u64,
) -> i64 {
    let ctx = &mut *ctx;
    bump(&C_THROWS);
    unwind_inner(ctx, Pc::from_u64(pc), kind as u32, val_reg as u32, target as u32)
}

/// `jx_bl_finally_resume(ctx, pc, val_reg)` — the trailing rethrow of a
/// finally block. If a suspended completion is waiting on exactly this PC
/// it is resumed (the VM's `Throw` arm); otherwise this is a fresh throw of
/// `regs[val_reg]`.
unsafe extern "C" fn jx_bl_finally_resume(ctx: *mut NativeCtx, pc: u64, val_reg: u64) -> i64 {
    let ctx = &mut *ctx;
    let pc = Pc::from_u64(pc);
    let val = val_reg as u32;
    bump(&C_FINALLY_RESUMES);
    match pending_take_at(ctx, pc) {
        Some(p) if p.kind == NP_RETURN => unwind_inner(ctx, pc, 1, val, 0),
        Some(p) if p.kind == NP_BREAK => unwind_inner(ctx, pc, 2, VAL_NONE, p.target),
        Some(p) if p.kind == NP_CONTINUE => unwind_inner(ctx, pc, 3, VAL_NONE, p.target),
        // A throw entry is never resumable, and no suspended completion is a
        // fresh throw of the register the rethrow names (the handler's catch
        // register, which holds the value the entry `Catch` bound).
        _ => unwind_inner(ctx, pc, 0, val, 0),
    }
}

/// `jx_bl_catch(ctx, dst)` — handler-entry op: bind the pending exception to
/// `dst` and clear it (the VM's `Instr::Catch`).
unsafe extern "C" fn jx_bl_catch(ctx: *mut NativeCtx, dst: u64) -> i64 {
    let ctx = &mut *ctx;
    let frame = &mut *ctx.frame;
    let Some(v) = frame.pending.take() else {
        return ST_DECLINE;
    };
    if !ctx.set_reg(dst as u32, v) {
        return ST_DECLINE;
    }
    ST_OK
}

/// Build the module that performs exactly one bytecode operation on the VM.
///
/// The synthetic function restores the frame's register file (and its
/// closure environment) from a transfer object, executes the single
/// instruction at `pc`, and returns its result. Because it runs as the
/// module's entry function, the VM's own call, coercion, accessor and
/// exception machinery applies — including operations that push callee
/// frames, which is exactly what a linear native body cannot do.
fn build_resume_module(
    base: &BytecodeModule,
    func: &BytecodeFunction,
    pc: Pc,
    has_env: bool,
) -> Option<Rc<BytecodeModule>> {
    let instr = func.instr_at(pc)?;
    let n = func.register_count as usize;
    // The registers the copied operation can name, or `None` for "every
    // register" (see [`op_reads`]).
    let restored: Option<Vec<Reg>> = op_reads(instr).map(|regs| {
        let mut r: Vec<Reg> = regs
            .into_iter()
            .filter(|x| (*x as usize) < n)
            .collect();
        r.sort_unstable();
        r.dedup();
        r
    });

    // Constants: the original pool, then the transfer keys.
    let mut constants = func.constants.clone();
    let holder_key = {
        constants.push(Constant::Str(HOLDER_KEY.into()));
        (constants.len() - 1) as ConstIdx
    };
    let reg_list: Vec<Reg> = match &restored {
        Some(r) => r.clone(),
        None => (0..n as Reg).collect(),
    };
    let mut key_idx: Vec<Option<ConstIdx>> = vec![None; n];
    for r in &reg_list {
        constants.push(Constant::Str(r.to_string()));
        key_idx[*r as usize] = Some((constants.len() - 1) as ConstIdx);
    }
    let env_key = if has_env {
        constants.push(Constant::Str("baseline-env".into()));
        Some((constants.len() - 1) as ConstIdx)
    } else {
        None
    };
    // The catch-all protocol keys: a marker the handler block writes into the
    // transfer object, and the slot that carries the caught value. Both are
    // `«…»`-prefixed internal names, read back only by `vm_op_inner` on the
    // holder object it created itself.
    let thrown_key = {
        constants.push(Constant::Str(THROWN_MARKER_KEY.into()));
        (constants.len() - 1) as ConstIdx
    };
    let thrown_val_key = {
        constants.push(Constant::Str(THROWN_VALUE_KEY.into()));
        (constants.len() - 1) as ConstIdx
    };
    let ktrue = {
        constants.push(Constant::Bool(true));
        (constants.len() - 1) as ConstIdx
    };

    // Register layout of the synthetic body: 0..n-1 mirror the original
    // frame; n the global environment; n+1 the transfer object; n+2 the
    // restored closure environment; n+3.. the catch-all handler block's
    // (caught value, global env, holder, true, two scratch).
    let rt = n as Reg;
    let rh = (n + 1) as Reg;
    let renv = (n + 2) as Reg;
    let ct = (n + 3) as Reg;
    let cg = (n + 4) as Reg;
    let ch = (n + 5) as Reg;
    let cv = (n + 6) as Reg;
    let c1 = (n + 7) as Reg;
    let c2 = (n + 8) as Reg;
    let reg_count = (n + 9) as Reg;

    let mut instrs: Vec<Instr> = Vec::with_capacity(n + 6);
    // global env -> transfer object -> register file. Both hops read an ordinary
    // own data property under a plain name, which is the only shape the VM's
    // property fast path answers (and the reason [`HOLDER_KEY`] must stay plain:
    // the record's own shape names are derived from it).
    instrs.push(Instr::GetGlobalEnv { dst: rt });
    instrs.push(Instr::GetPropConst {
        dst: rh,
        obj: rt,
        key: holder_key,
    });
    // Restore the parked frame's registers that the copied operation can
    // name. Restoring *all* of them made the synthetic body — and its
    // verification — scale with the frame's register count, so a
    // 6777-register top-level frame paid ~170 ms for every *distinct*
    // operation that fell back to the runtime handler (measured on
    // `left-shift/S11.7.1_A4_T4` and `addition/bigint-arithmetic`, whose
    // top-level frames carry thousands of registers). `op_reads` is a
    // deliberately conservative over-approximation and answers `None` for
    // every shape it does not enumerate, which keeps the full restore.
    for r in &reg_list {
        instrs.push(Instr::GetPropConst {
            dst: *r,
            obj: rh,
            key: key_idx[*r as usize].expect("restored register key"),
        });
    }
    if let Some(k) = env_key {
        // Restore the frame's closure environment so an environment-reading
        // operation resolves exactly as the native frame would have.
        instrs.push(Instr::GetPropConst {
            dst: renv,
            obj: rh,
            key: k,
        });
        instrs.push(Instr::PushEnv { env: renv });
    }
    // The destination register of the operation, when it has one.
    let dst = instruction_dst(instr);
    // The copied operation, verbatim: it references the module's own
    // functions, and the merged arena below keeps every base function at its
    // original index (only the synthetic body is appended).
    let op_off = instrs.len();
    instrs.push(instr.clone());
    match dst {
        Some(d) => instrs.push(Instr::Ret { val: d }),
        None => {
            instrs.push(Instr::Undef { dst: rt });
            instrs.push(Instr::Ret { val: rt });
        }
    }

    // The catch-all handler block: a JS exception thrown by the operation is
    // caught here, recorded on the transfer object, and returned as the
    // body's value — so the *exact* thrown `Value` (identity included)
    // reaches the native dispatch instead of the VM's rendered error string.
    // The native frame's own handler table is never consulted for this
    // synthetic frame: it has none, and the emitter re-raises the value at
    // the parked frame's PC through its own dispatch.
    let catch_off = instrs.len();
    instrs.push(Instr::Catch { dst: ct });
    instrs.push(Instr::GetGlobalEnv { dst: cg });
    instrs.push(Instr::GetPropConst {
        dst: ch,
        obj: cg,
        key: holder_key,
    });
    instrs.push(Instr::Const { dst: cv, k: ktrue });
    instrs.push(Instr::SetPropConst {
        dst: c1,
        obj: ch,
        key: thrown_key,
        val: cv,
    });
    instrs.push(Instr::SetPropConst {
        dst: c2,
        obj: ch,
        key: thrown_val_key,
        val: ct,
    });
    instrs.push(Instr::Ret { val: ct });

    let mut markers = Vec::new();
    for (off, i) in instrs.iter().enumerate() {
        let op_code = i.opcode();
        // Block 0 holds the body; block 1 is the catch-all handler block.
        let at = if off < catch_off {
            Pc::new(0, off as u32)
        } else {
            Pc::new(1, (off - catch_off) as u32)
        };
        if op_code.may_allocate() {
            markers.push(crate::vm::Marker {
                pc: at,
                kind: crate::vm::MarkerKind::Alloc,
            });
        }
        if op_code.may_call() {
            markers.push(crate::vm::Marker {
                pc: at,
                kind: crate::vm::MarkerKind::Call,
            });
        }
        if op_code.is_safepoint() {
            markers.push(crate::vm::Marker {
                pc: at,
                kind: crate::vm::MarkerKind::Safepoint,
            });
        }
    }
    // The handler-entry marker, exactly as the source lowerer annotates a
    // catch block (the verifier requires it to sit on the handler's `Catch`).
    markers.push(crate::vm::Marker {
        pc: Pc::new(1, 0),
        kind: crate::vm::MarkerKind::CatchHandler,
    });
    let handlers = vec![Handler {
        start: Pc::new(0, op_off as u32),
        end: Pc::new(0, (op_off + 1) as u32),
        handler: Pc::new(1, 0),
        catch_reg: ct,
    }];

    let synthetic = BytecodeFunction {
        // The parked operation runs as this body, so it carries the *caller's*
        // strictness (see [`synthetic_op_name`]): a strict write to a
        // non-writable / non-extensible / getter-only property, a strict
        // `delete` of a non-configurable one and a strict `const` write must
        // raise the VM's own `TypeError`, not the sloppy no-op.
        name: synthetic_op_name(func),
        param_count: 0,
        register_count: reg_count,
        constants,
        // Two blocks: the body (register restore + the operation + its
        // result) and the catch-all handler block, which must start with its
        // `Catch` (the verifier's handler-entry rule).
        blocks: vec![
            crate::vm::Block {
                instrs: instrs[..catch_off].to_vec(),
            },
            crate::vm::Block {
                instrs: instrs[catch_off..].to_vec(),
            },
        ],
        handlers,
        markers,
        src_map: Vec::new(),
    };
    // Append the synthetic body to a copy of the module's own arena. Base
    // function ids are preserved exactly, so a `Closure` operand inside the
    // copied operation still names the same function.
    let mut functions = base.functions.clone();
    functions.push(synthetic);
    let merged = BytecodeModule {
        version: base.version,
        functions,
        entry: base.functions.len() as u32,
    };
    Some(Rc::new(merged))
}

/// The registers a runtime-handler operation can name, or `None` when this
/// module does not enumerate that instruction's shape.
///
/// The resume body restores the parked frame's registers from the transfer
/// object before running the copied instruction. Every `Reg` field of the
/// variant is listed — including `dst`, which is an over-approximation — so a
/// listed shape can never under-provide a register the interpreter reads.
/// Anything not listed returns `None`, which makes `build_resume_module`
/// restore *every* register: the pre-existing, unconditionally sound
/// behaviour. Adding a variant here is therefore a pure performance decision,
/// never a semantic one.
fn op_reads(i: &Instr) -> Option<Vec<Reg>> {
    use Instr::*;
    let mut v: Vec<Reg> = Vec::with_capacity(6);
    match i {
        Call { dst, callee, args } => {
            v.push(*dst);
            v.push(*callee);
            v.extend_from_slice(args);
        }
        CallThis { dst, callee, this, args } => {
            v.push(*dst);
            v.push(*callee);
            v.push(*this);
            v.extend_from_slice(args);
        }
        New { dst, ctor, args } => {
            v.push(*dst);
            v.push(*ctor);
            v.extend_from_slice(args);
        }
        CallMethodConst { dst, obj, args, .. } => {
            v.push(*dst);
            v.push(*obj);
            v.extend_from_slice(args);
        }
        GetProp { dst, obj, key } => {
            v.push(*dst);
            v.push(*obj);
            v.push(*key);
        }
        SetProp { dst, obj, key, val } => {
            v.push(*dst);
            v.push(*obj);
            v.push(*key);
            v.push(*val);
        }
        GetPropConst { dst, obj, .. } => {
            v.push(*dst);
            v.push(*obj);
        }
        SetPropConst { dst, obj, val, .. } => {
            v.push(*dst);
            v.push(*obj);
            v.push(*val);
        }
        DefineField { obj, key, val } => {
            v.push(*obj);
            v.push(*key);
            v.push(*val);
        }
        DelProp { dst, obj, key } | HasProp { dst, obj, key } => {
            v.push(*dst);
            v.push(*obj);
            v.push(*key);
        }
        GetElem { dst, arr, idx } => {
            v.push(*dst);
            v.push(*arr);
            v.push(*idx);
        }
        SetElem { arr, idx, val } => {
            v.push(*arr);
            v.push(*idx);
            v.push(*val);
        }
        GetEnv { dst, name } | GetEnvStrict { dst, name } => {
            v.push(*dst);
            v.push(*name);
        }
        GetIterator { dst, obj } => {
            v.push(*dst);
            v.push(*obj);
        }
        IteratorDone { dst, res } => {
            v.push(*dst);
            v.push(*res);
        }
        ToPropKey { dst, src } => {
            v.push(*dst);
            v.push(*src);
        }
        _ => return None,
    }
    Some(v)
}

/// The destination register an instruction writes, if any.
fn instruction_dst(i: &Instr) -> Option<Reg> {
    use Instr::*;
    Some(match i {
        Const { dst, .. }
        | Mov { dst, .. }
        | Undef { dst }
        | Null { dst }
        | Bool { dst, .. }
        | Str { dst, .. }
        | Tdz { dst }
        | CheckTDZ { dst, .. }
        | ToBoolean { dst, .. }
        | ToNumber { dst, .. }
        | TypeOf { dst, .. }
        | Add { dst, .. }
        | Sub { dst, .. }
        | Mul { dst, .. }
        | Div { dst, .. }
        | Mod { dst, .. }
        | Neg { dst, .. }
        | Not { dst, .. }
        | BitNot { dst, .. }
        | BitAnd { dst, .. }
        | BitOr { dst, .. }
        | BitXor { dst, .. }
        | Shl { dst, .. }
        | Shr { dst, .. }
        | UShr { dst, .. }
        | Pow { dst, .. }
        | Eq { dst, .. }
        | Ne { dst, .. }
        | StrictEq { dst, .. }
        | StrictNe { dst, .. }
        | Lt { dst, .. }
        | Le { dst, .. }
        | Gt { dst, .. }
        | Ge { dst, .. }
        | Closure { dst, .. }
        | Call { dst, .. }
        | CallThis { dst, .. }
        | NewObject { dst }
        | GetProp { dst, .. }
        | SetProp { dst, .. }
        | GetPropConst { dst, .. }
        | SetPropConst { dst, .. }
        | DelProp { dst, .. }
        | HasProp { dst, .. }
        | GetProto { dst, .. }
        | NewArray { dst, .. }
        | GetElem { dst, .. }
        | ArrayLength { dst, .. }
        | ArrayPush { dst, .. }
        | CallMethod { dst, .. }
        | New { dst, .. }
        | GetThis { dst }
        | MakeArguments { dst }
        | GetSelfClosure { dst }
        | ClosureEnv { dst, .. }
        | GetEnv { dst, .. }
        | StrLen { dst, .. }
        | StrCharAt { dst, .. }
        | StrSlice { dst, .. }
        | GetIterator { dst, .. }
        | IteratorDone { dst, .. }
        | EnumKeys { dst, .. }
        | GetGlobalEnv { dst }
        | Yield { dst, .. }
        | YieldStar { dst, .. }
        | Await { dst, .. }
        | NewClass { dst, .. }
        | SuperProto { dst, .. }
        | InstanceOf { dst, .. }
        | SuperCall { dst, .. }
        | SuperMethodCall { dst, .. }
        | ToPropKey { dst, .. }
        | RestArgs { dst, .. }
        | GetCurEnv { dst }
        | EnumOwnKeys { dst, .. }
        | CallSpread { dst, .. }
        | CallMethodSpread { dst, .. }
        | NewSpread { dst, .. }
        | GetEnvStrict { dst, .. }
        | DynDelete { dst, .. }
        | Eval { dst, .. }
        | NewArrayHoles { dst, .. }
        | CallThisSpread { dst, .. }
        | ToNumeric { dst, .. }
        | NumericStep { dst, .. }
        | GetEnvRef { dst, .. }
        | Catch { dst }
        | CallMethodConst { dst, .. } => *dst,
        _ => return None,
    })
}

use crate::vm::{ConstIdx, Reg};
// ---------------------------------------------------------------------------
// Runtime handlers (the `extern "C"` surface the emitted code calls)
// ---------------------------------------------------------------------------

/// `jx_bl_gc_poll(ctx)` — the GC safepoint.
///
/// Called before every helper call that can allocate. The frame is a live
/// `Interpreter::frames` entry, so the collector's own root census
/// (`vm::helpers::gather_vm_roots`) already covers every register of every
/// native frame: the precise stack map of a Tier-1 activation IS its
/// register file, and a moving collection remaps it in place.
///
/// The real `gc_maybe_collect` is gated on the unit's allocation budget: with
/// the guarded lanes hitting, a poll fires on essentially every property op,
/// and an unconditional safepoint there is itself a large fraction of the
/// remaining cost. Decrementing the shared budget and only collecting when it
/// is exhausted keeps the collector's own `collection_due` the sole authority
/// on *when* to collect while removing the per-op call's work.
unsafe extern "C" fn jx_bl_gc_poll(ctx: *mut NativeCtx) -> i64 {
    let ctx = &mut *ctx;
    gc_poll_budget(ctx);
    ST_OK
}

/// The budget-gated safepoint, shared by every Tier-1 helper that can
/// allocate (the property probes clone a field value into a register, the
/// allocator allocates an object). It is the same budget and the same
/// collector call the emitter's own `emit_gc_poll` performs, so a helper
/// that folds the poll in changes nothing about *when* a collection runs.
///
/// The poll must not be taken while a raw reference into the heap is held:
/// a collection moves objects. Every caller therefore polls before it
/// resolves its receiver.
unsafe fn gc_poll_budget(ctx: &mut NativeCtx) {
    let unit = &*ctx.unit;
    let remaining = unit.gc_budget.get().wrapping_sub(1);
    unit.gc_budget.set(remaining);
    if remaining != 0 {
        return;
    }
    unit.gc_budget.set(GC_POLL_BUDGET);
    let interp = &mut *ctx.interp;
    bump(&C_GC_POLLS);
    // A Tier-1 frame may be parked inside a finally block with a suspended
    // abrupt completion, whose value the collector cannot see through the
    // frame census alone (the VM passes the same hidden roots at its own
    // safepoints). Build the identical census only when a collection is
    // actually due — `gc_maybe_collect` decides that before touching it.
    if interp.heap.collection_due() {
        let hidden = interp.gc_hidden_roots();
        if gc_maybe_collect(interp, &hidden).is_some() {
            bump(&C_GC_COLLECTIONS);
        }
    }
}

/// `jx_bl_to_bool(ctx, reg)` — ToBoolean of one register, 0/1 in `rax`.
unsafe extern "C" fn jx_bl_to_bool(ctx: *mut NativeCtx, reg: u64) -> i64 {
    let ctx = &mut *ctx;
    let Some(v) = ctx.reg(reg as u32) else {
        return ST_DECLINE;
    };
    let interp = &*ctx.interp;
    if crate::vm::helpers::to_boolean_heap(&interp.heap, &v) {
        1
    } else {
        0
    }
}

/// `jx_bl_release(ctx, reg)` — drop the current occupant of a register.
///
/// The register file is a `Vec<Value>`: every slot owns its value, exactly
/// as the VM's own `regs[dst] = v` assignment assumes. Overwriting a slot
/// without releasing it leaks; copying an owning value bitwise would give
/// two owners one buffer. The emitter guards this call on the value's tag,
/// so a scalar-only hot loop never reaches it.
unsafe extern "C" fn jx_bl_release(ctx: *mut NativeCtx, reg: u64) -> i64 {
    let ctx = &mut *ctx;
    let r = reg as u32;
    if (r as usize) < ctx.regs_len as usize {
        let slot = ctx.regs.add(r as usize);
        let old = std::ptr::replace(slot, Value::Undefined);
        drop(old);
    }
    ST_OK
}

/// `jx_bl_mov(ctx, dst, src)` — `regs[dst] = regs[src]`, cloning when the
/// source owns heap memory.
unsafe extern "C" fn jx_bl_mov(ctx: *mut NativeCtx, dst: u64, src: u64) -> i64 {
    let ctx = &mut *ctx;
    let Some(v) = ctx.reg(src as u32) else {
        return ST_DECLINE;
    };
    if !ctx.set_reg(dst as u32, v) {
        return ST_DECLINE;
    }
    ST_OK
}

/// `jx_bl_const(ctx, dst, k)` — `regs[dst] = consts[k]`, cloning.
unsafe extern "C" fn jx_bl_const(ctx: *mut NativeCtx, dst: u64, k: u64) -> i64 {
    let ctx = &mut *ctx;
    if ctx.consts.is_null() {
        return ST_DECLINE;
    }
    let v = (*ctx.consts.add(k as usize)).clone();
    if !ctx.set_reg(dst as u32, v) {
        return ST_DECLINE;
    }
    ST_OK
}

/// `jx_bl_ret(ctx, reg)` — complete the activation with `regs[reg]`.
///
/// The value is *moved* out of the register (the slot is left holding
/// `Undefined`), so the frame's register file and `ctx.result` never share
/// an owner.
unsafe extern "C" fn jx_bl_ret(ctx: *mut NativeCtx, reg: u64) -> i64 {
    let ctx = &mut *ctx;
    let r = reg as u32;
    if (r as usize) >= ctx.regs_len as usize {
        return ST_DECLINE;
    }
    let v = std::ptr::replace(ctx.regs.add(r as usize), Value::Undefined);
    ctx.result = v;
    ctx.status = ST_COMPLETED;
    ST_OK
}

// ---------------------------------------------------------------------------
// Guarded property lanes and ordinary-object allocation
// ---------------------------------------------------------------------------

/// `jx_bl_prop_load(ctx, site, obj, dst, key_src)` — the guarded own-data
/// load lane.
///
/// Answers from the site's inline cache when the receiver's shape matches
/// the learned one; otherwise re-learns the slot through the same admission
/// the shared handler uses, or declines. Returns `ST_OK` with the value in
/// `regs[dst]`, or `ST_DECLINE` — never a refusal, never a wrong answer: the
/// caller then performs the VM's exact operation through the shared runtime
/// handler.
unsafe extern "C" fn jx_bl_prop_load(
    ctx: *mut NativeCtx,
    site: u64,
    obj: u64,
    dst: u64,
    key_src: u64,
) -> i64 {
    let ctx = &mut *ctx;
    bump(&C_HELPER_CALLS);
    prop_load_inner(ctx, site as u32, obj as u32, dst as u32, key_src)
}

/// `jx_bl_str_length(ctx, obj, dst, key_src)` — the primitive-String `length`
/// load lane.
///
/// `s.length` on a primitive String is the hottest delegated read in the
/// measured string/JSON workloads (40 of `micro/json.js`'s 45 parks per
/// iteration, 12 of `micro/strings.js`'s 41): the guarded own-data lane needs a
/// `Value::Object` receiver, so a *primitive* receiver never reaches it and the
/// whole operation parks. The answer itself is a pure function of the string —
/// the String exotic object's own non-writable `length` data property is the
/// code-unit count, and it shadows anything on the prototype — so it is
/// answered here, exactly like the VM's own lane for this (receiver, key) pair
/// (`Interpreter::vm_get_prop_ref`).
///
/// Fail-closed: only a **constant** key that is exactly `"length"` (never a
/// dynamic key — no observable key coercion may be skipped) and only a
/// well-formed `Value::String` receiver (the same variant the VM's lane
/// admits; an ill-formed `Utf16String` keeps the observable algorithm) are
/// answered. Anything else returns [`STR_LENGTH_NOT_HANDLED`], which the
/// emitted code turns into the unchanged per-operation park.
unsafe extern "C" fn jx_bl_str_length(ctx: *mut NativeCtx, obj: u64, dst: u64, key_src: u64) -> i64 {
    let ctx = &mut *ctx;
    // A constant key only: the high half of `key_src` names a register when the
    // key is dynamic, and a dynamic key must go through the VM's own `prop_key`
    // (ToPropertyKey is observable).
    if (key_src >> 32) as u32 != KEY_REG_NONE {
        return STR_LENGTH_NOT_HANDLED;
    }
    match key_name(ctx, key_src) {
        Some("length") => {}
        _ => return STR_LENGTH_NOT_HANDLED,
    }
    let Some(v) = ctx.reg_ref(obj as u32) else {
        return STR_LENGTH_NOT_HANDLED;
    };
    // `len_units()` is the cached UTF-16 code-unit count (O(1) for every
    // storage, including a rope) — the same value the VM's lane returns.
    let n = match v {
        Value::String(s) => s.len_units(),
        _ => return STR_LENGTH_NOT_HANDLED,
    };
    if !ctx.set_reg(dst as u32, Value::Int(n as i32)) {
        return STR_LENGTH_NOT_HANDLED;
    }
    bump(&C_STR_LENGTH_HITS);
    ST_OK
}

/// [`jx_bl_str_length`] declined: the caller takes the unchanged park.
const STR_LENGTH_NOT_HANDLED: i64 = 1;

/// Bound on the prototype hops [`inherited_plain_data`] will walk.
///
/// The walk re-proves every hop on every execution (nothing about a prototype
/// chain — the links, the holders' shapes, their values — is cached), so the
/// only thing this bound changes is how long a *single* read may take: a
/// chain deeper than this declines to the shared handler, which is always a
/// correct answer. 64 hops is far past every real program's depth, and it is
/// what keeps a pathological (or cyclic, which the language forbids but this
/// lane must not trust) chain from turning one operation into an unbounded
/// scan.
const INHERITED_PLAIN_MAX_HOPS: usize = 64;

/// Answer an inherited plain-data load on an ordinary prototype chain,
/// walking as many hops as it takes.
///
/// Called only after the receiver's own load missed. Never cache the
/// prototype or its value by receiver shape: both can change independently.
///
/// A chain of depth N used to park the frame on the JX-VM once per element
/// read, because this lane only ever looked at hop 1. The park is not free:
/// every parked operation writes a transfer object into the global
/// environment and deletes it again, and a delete+re-add of a field on the
/// global record retires and rebuilds reusable shape descriptors — with the
/// VM's own shape table in the loop, a deep-chain read loop was quadratic in
/// the iteration count. Walking the chain here removes the park entirely: the
/// answer is a pure shape lookup per hop, so it is linear in the chain depth
/// and independent of how many times the loop has run.
///
/// Every hop is re-proven, and only an admissible hop is walked:
///  * a plain ordinary object — `h.flags == 0`, an ordinary shape name, and
///    (via `is_plain_ordinary_shape`) no leading `«` marker field, which
///    excludes every exotic family (array, arguments, typed array, string
///    exotic, environment record, class, module namespace, proxy, the
///    runtime handler's own `shape-baseline-frame` transfer holders);
///  * no accessor pair for this key and no `«m»`-prefixed private method, so
///    the hop's answer is a data field rather than a call;
///  * no synthesized builtin method for this key. This is exact rather than
///    conservative: `builtin_method_for` answers `ObjectProto.toString` &
///    friends for an `Object`-shaped hop and `hasOwnProperty` & friends for
///    any `shape+` hop, and the VM serves those as own properties of the
///    holder, so a hop that would synthesize one declines instead of being
///    skipped over to its own prototype.
///
/// A terminal miss is answered `undefined`, which is what the VM's walk
/// returns for a chain of admissible holders with no own data field — but
/// only after `deleted_builtin_props` has been consulted, because a builtin
/// property deleted anywhere on the chain stays deleted instead of being
/// re-synthesized.
fn inherited_plain_data(
    interp: &Interpreter,
    oref: ObjectRef,
    receiver: &crate::runtime::value::HeapObject,
    name: &str,
) -> Option<Value> {
    inherited_plain_data_traced(interp, oref, receiver, name, None)
}

/// The chain an [`inherited_plain_data`] walk actually resolved, for the
/// inherited-load site IC.
///
/// It is written **only** by a walk that is itself admissible, so a trace with
/// a `terminal` exists exactly when the IC may memorize the answer. Nothing
/// here is a value or a reference — only shape ids and the terminal slot, which
/// is what makes the memorized chain re-provable against the live objects.
#[derive(Default)]
struct InheritTrace {
    hops: [u32; INHERIT_LOAD_MAX_HOPS],
    n_hops: u8,
    terminal: Option<InheritTerminal>,
    /// The walk passed through more holders than one entry can memorize: the
    /// answer is still exact, it just is not cached.
    overflowed: bool,
}

impl InheritTrace {
    fn note_hop(&mut self, shape_id: u32) {
        match self.hops.get_mut(self.n_hops as usize) {
            Some(slot) => {
                *slot = shape_id;
                self.n_hops += 1;
            }
            None => self.overflowed = true,
        }
    }
}

/// [`inherited_plain_data`], optionally reporting the chain it resolved.
fn inherited_plain_data_traced(
    interp: &Interpreter,
    oref: ObjectRef,
    receiver: &crate::runtime::value::HeapObject,
    name: &str,
    mut trace: Option<&mut InheritTrace>,
) -> Option<Value> {
    use crate::vm::ops_classes::{slot_matches, METHOD_PREFIX};
    if !name.as_bytes().first()?.is_ascii_alphabetic()
        || matches!(name, "constructor" | "prototype" | "length" | "size")
    {
        return None;
    }
    let ordinary = |h: &crate::runtime::value::HeapObject| {
        let shape = interp.heap.get_shape(h.shape_id)?;
        (h.flags == 0 && is_plain_ordinary_shape(shape)
            && shape.name != "shape-baseline-frame"
            && !shape_field_is_accessor_pair(shape, name)
            && !shape.field_names.iter().any(|f| slot_matches(f, METHOD_PREFIX, name)))
            .then_some(shape)
    };
    let shape = ordinary(receiver)?;
    if crate::vm::ops_objects::cached_own_field_slot(&interp.heap, shape, name).is_some()
        || crate::vm::ops_objects::builtin_method_for(&shape.name, name, &Value::Object(oref)).is_some()
    {
        return None;
    }
    let mut proto = crate::runtime::object::proto_of(receiver)?;
    for _ in 0..INHERITED_PLAIN_MAX_HOPS {
        let holder = heap_get(&interp.heap, proto).ok()?;
        let hop_shape = ordinary(holder)?;
        // Record the hop BEFORE its answer is resolved: a hit's `hop` indexes
        // the holder that owns the field, a `ProvenMiss`'s `n_hops` covers the
        // whole chain, and in both cases every recorded shape id is one the
        // re-proof must find again, in this order, on the live chain.
        if let Some(t) = trace.as_deref_mut() {
            t.note_hop(holder.shape_id);
        }
        // The hop's own data field answers first, exactly as the VM's walk
        // resolves a hop (`[[GetOwnProperty]]` before any synthesized
        // builtin). A `«get»`/`«set»` pair or a `«m»` method for this key was
        // already rejected by `ordinary`, so a hit here is a plain data read.
        match interp.try_fast_ordinary_own_load_name(proto, name) {
            // A TDZ binding is not a value: the VM raises the reference error.
            Some(Value::TdzSentinel) => return None,
            Some(value) => {
                // The memorized answer is the *slot*, never the value: the
                // re-proof reads the holder's field live, so a store through
                // the same chain is visible exactly as it is to the VM.
                if let Some(t) = trace.as_deref_mut() {
                    if !t.overflowed {
                        if let Some(slot) =
                            crate::vm::ops_objects::cached_own_field_slot(&interp.heap, hop_shape, name)
                        {
                            t.terminal = Some(InheritTerminal::Hit {
                                hop: t.n_hops - 1,
                                slot: slot as u32,
                            });
                        }
                    }
                }
                return Some(value);
            }
            None => {}
        }
        // No own field: the hop may still *serve* this key from the
        // synthesized builtin table (`ObjectProto.toString` & friends on an
        // `Object`-shaped hop, `hasOwnProperty` & friends on any `shape+`
        // hop). The VM treats those as the holder's own property, so the walk
        // must decline rather than continue past the holder.
        if crate::vm::ops_objects::builtin_method_for(&hop_shape.name, name, &Value::Object(proto)).is_some() {
            return None;
        }
        proto = match crate::runtime::object::proto_of(holder) {
            Some(next) => next,
            None => {
                // The whole chain was admissible and held no own data field
                // for this key: the VM's answer is `undefined`, unless a
                // builtin property for this key was deleted somewhere on it.
                if interp.chain_has_deleted_prop(oref, name) {
                    return None;
                }
                // Cached as `ProvenMiss` only because the deletion fact above
                // was just checked; the hit path re-checks it, since a delete
                // elsewhere can land between two reads.
                if let Some(t) = trace.as_deref_mut() {
                    if !t.overflowed {
                        t.terminal = Some(InheritTerminal::ProvenMiss);
                    }
                }
                return Some(Value::Undefined);
            }
        };
    }
    None
}

/// The inherited-load IC's bucket for one `(function, site)`.
#[inline]
fn inherit_load_bucket(fid: u32, site: u32) -> usize {
    ((fid as usize).wrapping_mul(31).wrapping_add(site as usize)) & (INHERIT_LOAD_IC_SIZE - 1)
}

/// The fingerprint a bucket's tag must carry for its entry to be a candidate.
///
/// `0` is reserved for "this bucket holds no entry" (the tag is forced odd), the
/// same empty-slot convention the VM's own caches use. A collision costs one
/// entry copy plus the exact comparison, never a wrong answer: the fingerprint
/// only decides whether the full check runs.
#[inline]
fn inherit_load_tag(heap_owner: u64, fid: u32, site: u32, key_src: u64, recv_shape: u32) -> u64 {
    let h = heap_owner.wrapping_mul(0x9e3779b97f4a7c15)
        ^ key_src.wrapping_mul(0xc2b2ae3d27d4eb4f)
        ^ (fid as u64).wrapping_mul(0x165667b19e3779f9)
        ^ (site as u64).wrapping_mul(0x27d4eb2f165667c5)
        ^ (recv_shape as u64).wrapping_mul(0x85ebca77c2b2ae63);
    let h = h ^ (h >> 29);
    h | 1
}

/// The site's memorized entry, when it is this site's, this key's and this
/// receiver shape's.
///
/// Deliberately cheap: one bucket hash, ONE 8-byte tag load and compare, and a
/// 64-byte entry copy only when the fingerprint matches. A mismatch is not a
/// decline — the caller simply walks the chain exactly as before.
#[inline]
fn inherit_load_entry(
    unit: &CompiledUnit,
    fid: u32,
    site: u32,
    key_src: u64,
    heap_owner: u64,
    recv_shape: u32,
) -> Option<InheritLoadEntry> {
    if !unit.inherit_ic_enabled || site == SITE_NONE {
        return None;
    }
    let bucket = inherit_load_bucket(fid, site);
    if unit.inherit_tags[bucket].get() != inherit_load_tag(heap_owner, fid, site, key_src, recv_shape) {
        return None;
    }
    let e = unit.inherit_ics[bucket].get()?;
    (e.heap == heap_owner
        && e.fid == fid
        && e.site == site
        && e.key_src == key_src
        && e.receiver_shape == recv_shape
        && e.n_hops as usize <= INHERIT_LOAD_MAX_HOPS)
        .then_some(e)
}

/// Re-prove a memorized inherited chain against the live objects and answer
/// from it.
///
/// The re-proof is exactly the walk's own admission, compressed to what a shape
/// id cannot change: for the receiver and every hop, the live object's `flags`
/// are still 0 (the proxy/array bits are per object, not per shape) and its
/// shape id is still the memorized one. Everything else the walk asked — the
/// union of `is_plain_ordinary_shape`, the `shape-baseline-frame` exclusion,
/// the `«get»`/`«set»` pair test, the `«m»` private-method test, whether the
/// holder owns the key and at which slot, and whether `builtin_method_for`
/// would synthesize it — is a function of `(shape id, key)`, and shapes are
/// immutable with never-reused ids. A property added, deleted, redefined or
/// frozen on the receiver or on any holder transitions that object to a new
/// shape id, so the memorized chain stops matching and the read falls through
/// to the unchanged walk, which re-learns.
///
/// The value itself is NEVER memorized: a hit re-reads the holder's live field,
/// so a store through the chain is seen exactly as the VM sees it.
fn inherit_load_reprove(
    interp: &Interpreter,
    e: &InheritLoadEntry,
    recv: ObjectRef,
    name: Option<&str>,
) -> Option<Value> {
    let h = heap_get(&interp.heap, recv).ok()?;
    if h.flags != 0 {
        return None;
    }
    let mut cur = crate::runtime::object::proto_of(h)?;
    let n = e.n_hops as usize;
    for i in 0..n {
        let holder = heap_get(&interp.heap, cur).ok()?;
        if holder.flags != 0 || holder.shape_id != e.hops[i] {
            return None;
        }
        match e.terminal {
            InheritTerminal::Hit { hop, slot } if hop as usize == i => {
                let v = holder.fields.get(slot as usize)?;
                // A TDZ binding is not a value: the VM raises the reference
                // error, and so this lane must decline.
                if matches!(v, Value::TdzSentinel) {
                    return None;
                }
                bump(&C_IC_HITS);
                return Some(crate::vm::ops_objects::clone_value(v));
            }
            InheritTerminal::Hit { .. } => {}
            // A memorized miss is answered `undefined` only while the chain
            // still ends here and no builtin property for the key has been
            // deleted since the entry was written.
            InheritTerminal::ProvenMiss if i + 1 == n => {
                if crate::runtime::object::proto_of(holder).is_some() {
                    return None;
                }
                if interp.chain_has_deleted_prop(recv, name?) {
                    return None;
                }
                bump(&C_IC_HITS);
                return Some(Value::Undefined);
            }
            InheritTerminal::ProvenMiss => {}
        }
        cur = crate::runtime::object::proto_of(holder)?;
    }
    None
}

/// Memorize the chain a successful [`inherited_plain_data`] walk resolved.
///
/// Only a walk that reached a terminal state through the full admission is
/// memorized, and only for a constant-key site (a dynamic-key site carries
/// `SITE_NONE`, whose key a shape-keyed entry could not re-prove).
fn learn_inherit_load(
    unit: &CompiledUnit,
    heap_owner: u64,
    fid: u32,
    site: u32,
    key_src: u64,
    recv_shape: u32,
    trace: &InheritTrace,
) {
    if !unit.inherit_ic_enabled || site == SITE_NONE || trace.overflowed {
        return;
    }
    let Some(terminal) = trace.terminal else { return };
    let n = trace.n_hops as usize;
    if n == 0 || n > INHERIT_LOAD_MAX_HOPS {
        return;
    }
    // A `Hit` must name a hop the entry actually stores, or the re-proof would
    // never reach its terminal case.
    if let InheritTerminal::Hit { hop, .. } = terminal {
        if hop as usize >= n {
            return;
        }
    }
    let mut hops = [0u32; INHERIT_LOAD_MAX_HOPS];
    hops[..n].copy_from_slice(&trace.hops[..n]);
    let bucket = inherit_load_bucket(fid, site);
    unit.inherit_ics[bucket].set(Some(InheritLoadEntry {
        heap: heap_owner,
        key_src,
        fid,
        site,
        receiver_shape: recv_shape,
        n_hops: n as u8,
        terminal,
        hops,
    }));
    // The tag is published LAST: a probe that saw the tag is guaranteed a
    // complete entry behind it (both live on the same thread, and the tag was
    // 0 — "no entry" — before this store).
    unit.inherit_tags[bucket].set(inherit_load_tag(heap_owner, fid, site, key_src, recv_shape));
}

unsafe fn prop_load_inner(
    ctx: &mut NativeCtx,
    site: u32,
    obj: u32,
    dst: u32,
    key_src: u64,
) -> i64 {
    // The safepoint runs FIRST: a collection remaps object indices, and the
    // register file is the root set the collector remaps in place. Reading
    // the receiver afterwards therefore yields a live handle, and nothing
    // between here and the field access can allocate — a `Value::String`
    // clone goes to the platform allocator, which this heap's collector
    // does not hook.
    gc_poll_budget(ctx);
    // The receiver, by reference: the lane never needs an owned copy.
    let Some(recv) = ctx.reg_ref(obj) else {
        return ST_DECLINE;
    };
    let Value::Object(oref) = recv else {
        return ST_DECLINE;
    };
    // The owned `ObjectRef` from here on: the register borrow above must end
    // before the interpreter is taken mutably, and every lane below works
    // from this copy.
    let oref = *oref;
    let interp = &mut *ctx.interp;
    // ---- typed-array element lane (numeric key) --------------------------
    // A *numeric* key never reaches the name-keyed lanes below: `key_name`
    // answers only a `String`, so `ta[i]` on a canonical `%TypedArray%` view
    // declined here and parked the whole frame on the JX-VM once per element.
    // The body is the VM's own Tier-0 reader (`Interpreter::ta_fast_get_index`
    // — the same one `vm_get_elem` routes a typed view to), and it re-proves
    // the receiver per access, so it answers exactly what the VM answers:
    // the element for a valid integer index, `undefined` for an out-of-range
    // index, a detached buffer, a missing backing store, or an invalid index
    // form (`1.5`, `NaN`, `±Infinity`).
    //
    // The sign of zero is normalized first: `ToPropertyKey(-0)` is the string
    // `"0"`, so the *number* `-0` is element 0, while the body classifies the
    // raw numeric value and would (correctly, for the string `"-0"`) reject
    // it. `-0` reaches this lane as a `Float`, so this is the only place the
    // distinction has to be made.
    //
    // A string key is skipped: it takes the unchanged `key_name` lanes (the
    // common `o[k]` read pays nothing for this lane), and a Symbol, BigInt or
    // object key declines inside the body.
    if (key_src >> 32) as u32 != KEY_REG_NONE {
        if let Some(k) = ctx.reg_ref((key_src >> 32) as u32) {
            if !matches!(k, Value::String(_) | Value::Utf16String(_)) {
                let key = match k {
                    Value::Float(n) | Value::Number(n) if *n == 0.0 => Value::Float(0.0),
                    other => crate::vm::ops_objects::clone_value(other),
                };
                match interp.ta_fast_get_index(oref, &key) {
                    Ok(Some(v)) => {
                        bump(&C_TA_ELEM_HITS);
                        return if ctx.set_reg(dst, v) { ST_OK } else { ST_DECLINE };
                    }
                    // `Ok(None)` = not a canonical typed-array view; `Err` =
                    // the VM's own undecodable-backing TypeError. Both leave
                    // nothing observed, so the unchanged lanes (and the park)
                    // own the answer.
                    _ => {}
                }
            }
        }
    }
    let Ok(h) = heap_get(&interp.heap, oref) else {
        return ST_DECLINE;
    };
    let shape_id = h.shape_id;
    // ---- inline-cache hit ------------------------------------------------
    // The entry was written only after the full admission below succeeded
    // for this (heap, shape), and shape ids are never reused within a heap,
    // so the match re-proves: an ordinary shape, an own data field at
    // `slot`, no accessor pair, no private/marker key. The proxy bit is the
    // one per-object fact a shape id does not carry, so it is re-checked
    // here — one AND on the header already in hand.
    //
    // The site is an `IC_WAYS`-entry set: one way per receiver shape, so a
    // site that sees two or three shapes keeps answering instead of evicting
    // itself on every execution. A shape that matches a stale way (the object
    // lost the field, or it is a proxy) falls out of the search and re-learns
    // below, exactly as a first execution would.
    if let Some((ep, ways)) = site_ways(ctx, site) {
        let owner = interp.heap.owner_id();
        for i in 0..ways {
            let e = &*ep.add(i);
            if e.heap_id == 0 {
                // Learned entries fill a site's ways from 0 (`ic_learn` shifts
                // everything down and writes way 0), so an empty way ends the
                // populated prefix. A site that has never learned — every
                // inherited read, every decline — therefore pays one compare,
                // exactly as it did with a single way.
                break;
            }
            if e.heap_id != owner || e.shape_id != shape_id {
                continue;
            }
            let slot = e.slot as usize;
            if slot < h.fields.len()
                && h.flags & crate::runtime::object::PROXY_INSTANCE == 0
                && !matches!(h.fields[slot], Value::TdzSentinel)
            {
                let v = crate::vm::ops_objects::clone_value(&h.fields[slot]);
                bump(&C_IC_HITS);
                if !ctx.set_reg(dst, v) {
                    return ST_DECLINE;
                }
                return ST_OK;
            }
            break;
        }
    }
    // ---- inherited-load site IC ------------------------------------------
    // Consulted only after the own-field IC declined for this receiver shape.
    // An entry exists only for a (receiver shape, key) pair the full walk
    // below admitted as "the receiver owns no data field and synthesizes no
    // builtin for this key", so a shape-id match re-proves that the read must
    // continue up the prototype chain — and each hop's re-proof does the rest.
    // Everything the lane cannot key on a shape declines inside the re-proof
    // and falls through to the unchanged walk (fail-closed).
    {
        let fid = (*ctx.frame).func;
        let unit = &*ctx.unit;
        let owner = interp.heap.owner_id();
        if let Some(e) = inherit_load_entry(unit, fid, site, key_src, owner, shape_id) {
            // A memorized miss needs the key's name for the deleted-builtin
            // provenance check; a hit does not (the slot is memorized).
            let name = match e.terminal {
                InheritTerminal::ProvenMiss => key_name(ctx, key_src),
                InheritTerminal::Hit { .. } => None,
            };
            if let Some(v) = inherit_load_reprove(interp, &e, oref, name) {
                if !ctx.set_reg(dst, v) {
                    return ST_DECLINE;
                }
                return ST_OK;
            }
        }
    }
    // An IC hit already proves that this immutable shape was admitted.
    // Resolve the shape only when learning or handling a miss.
    let plain = match interp.heap.get_shape(shape_id) {
        Some(shape) => is_plain_ordinary_shape(shape),
        None => return ST_DECLINE,
    };
    // ---- learn / lane-cache probe ---------------------------------------
    let Some(name) = key_name(ctx, key_src) else {
        return ST_DECLINE;
    };
    let unit = &*ctx.unit;
    if let Some((slot, v)) = fast_own_load_slot(unit, interp, oref, name) {
        // Only a plain ordinary shape is cached: an environment record is
        // admitted by object identity (the global environment), which a
        // shape-keyed entry cannot re-prove.
        if plain && site != SITE_NONE {
            if let Some((ep, ways)) = site_ways(ctx, site) {
                ic_learn(
                    ep,
                    ways,
                    IcEntry {
                        heap_id: interp.heap.owner_id(),
                        shape_id,
                        slot: slot as u32,
                        ..IcEntry::default()
                    },
                );
            }
        }
        if !ctx.set_reg(dst, v) {
            return ST_DECLINE;
        }
        return ST_OK;
    }
    // ---- guarded array-length lane --------------------------------------
    // A plain dense array's `length` is its dense element count with no
    // length override and no named `length` descriptor — exactly what the
    // VM's own `get_prop` returns for this admission (`int_or_float` of
    // `heap.array_length`, which is the dense prefix when the override bit
    // is clear). The own-field lookup above cannot answer it (an array's
    // `length` is not a shape field), so it is answered here instead of
    // parking the frame on the VM. Every per-object fact the VM's read
    // depends on (the `Array` shape, no override, no named properties, no
    // indexed descriptors, not a Proxy) is re-proven on every execution by
    // `is_plain_dense_array`; anything else declines to the shared handler.
    if name == "length" && is_plain_dense_array(&interp.heap, h) {
        let v = crate::vm::helpers::int_or_float(h.fields.len() as i64);
        return if ctx.set_reg(dst, v) { ST_OK } else { ST_DECLINE };
    }
    // ---- guarded Array method-resolution lane ---------------------------
    // `arr.push` read as a method reference resolves to the canonical builtin
    // natively, so the `GetProp "push"` half of `arr.push(x)` — which the
    // lowerer emits whenever the argument is not a literal (`GetProp` +
    // `CallThis`) — does not park. The value is exactly the `BuiltinMethod`
    // the VM's own `get_prop` synthesizes for this pristine receiver.
    if name == "push" {
        if let Some(v) = array_push_method_value(interp, oref) {
            return if ctx.set_reg(dst, v) { ST_OK } else { ST_DECLINE };
        }
    }
    if plain {
        // The walk answers, and reports the chain it resolved so the site IC
        // can memorize it. `set_reg` runs first: the learn writes only shape
        // ids into the unit's own table, and it must not happen for a value the
        // lane then fails to place in the destination register.
        let mut trace = InheritTrace::default();
        if let Some(value) = inherited_plain_data_traced(interp, oref, h, name, Some(&mut trace)) {
            if ctx.set_reg(dst, value) {
                learn_inherit_load(
                    &*ctx.unit,
                    interp.heap.owner_id(),
                    (*ctx.frame).func,
                    site,
                    key_src,
                    shape_id,
                    &trace,
                );
                return ST_OK;
            }
        }
    }
    ST_DECLINE
}

/// `jx_bl_prop_store(ctx, site, obj, dst, val, key_src)` — the guarded
/// own-data store lane. Same contract as [`jx_bl_prop_load`]: the inline
/// cache answers, and anything it declines is performed by the shared
/// runtime handler.
unsafe extern "C" fn jx_bl_prop_store(
    ctx: *mut NativeCtx,
    site: u64,
    obj: u64,
    dst: u64,
    val: u64,
    key_src: u64,
) -> i64 {
    let ctx = &mut *ctx;
    bump(&C_HELPER_CALLS);
    prop_store_inner(ctx, site as u32, obj as u32, dst as u32, val as u32, key_src)
}

unsafe fn prop_store_inner(
    ctx: &mut NativeCtx,
    site: u32,
    obj: u32,
    dst: u32,
    val: u32,
    key_src: u64,
) -> i64 {
    // The safepoint runs FIRST, exactly as in the load lane: the register
    // file is the root set the collector remaps in place, so the receiver
    // read after it is a live handle.
    gc_poll_budget(ctx);
    let Some(recv) = ctx.reg_ref(obj) else {
        return ST_DECLINE;
    };
    let Value::Object(oref) = recv else {
        return ST_DECLINE;
    };
    let oref = *oref;
    let interp = &mut *ctx.interp;
    let Ok(h) = heap_get(&interp.heap, oref) else {
        return ST_DECLINE;
    };
    let shape_id = h.shape_id;
    // ---- inline-cache hit ------------------------------------------------
    // As in the load lane, the entry's (heap, shape) match re-proves every
    // (shape, name) fact the learn path established. The two per-object
    // facts a shape id does not carry stay, exactly as in the VM's own
    // store IC: the proxy/array bits (one AND on the header in hand) and
    // the writability probe, because an ordinary object can carry a
    // non-writable descriptor and a store the spec silently ignores must
    // not be answered as `true`.
    //
    // The writability probe is the one part of the hit path that used to cost
    // a hashbrown lookup plus the key-name materialization on *every* store,
    // for an answer that is "no descriptor row at all" in every ordinary
    // case. The entry's object-keyed negative-descriptor proof answers exactly
    // that without touching the table (see [`IcEntry`]'s `neg_*` fields); any
    // doubt — a different object, a different attribute table instance, any
    // mutation of that table since the answer was observed, or the A/B flag —
    // falls back to the unchanged probe.
    if let Some((ep, ways)) = site_ways(ctx, site) {
        let owner = interp.heap.owner_id();
        let mut hit: Option<usize> = None;
        for i in 0..ways {
            let e = &*ep.add(i);
            if e.heap_id == 0 {
                // A site's ways are a populated prefix (`ic_learn` fills from
                // way 0), so an empty way proves the rest are empty too. A site
                // that never learns — every exclusive decline, every proxy or
                // exotic receiver — therefore pays one compare, exactly as it
                // did with a single way.
                break;
            }
            if e.heap_id == owner && e.shape_id == shape_id {
                hit = Some(i);
                break;
            }
        }
        if let Some(i) = hit {
            let (slot, neg_key, neg_obj, neg_tid, neg_epoch) = {
                let e = &*ep.add(i);
                (e.slot as usize, e.neg_key_src, e.neg_obj, e.neg_table_id, e.neg_epoch)
            };
            if slot < h.fields.len()
                && h.flags & (crate::runtime::object::PROXY_INSTANCE | FLAG_ARRAY) == 0
            {
                // 1. The memorized absence: same object, same key, same
                //    attribute-table state. Every component is re-checked
                //    against live state; `neg_key == key_src` plus the
                //    `KEY_REG_NONE` test also pins the key to the site's
                //    compile-time constant, so no dynamic key can ever be
                //    answered from a memorized absence.
                //
                //    The proof lives in two places. The object-keyed cache
                //    (`attr_neg`) remembers *every* object that has hit this
                //    site — the common store site writes one field of many
                //    same-shape objects, and the per-shape entry below can
                //    name only one of them. It is consulted first, so an
                //    array-of-records store does not re-probe once per
                //    element. When the widened lane IC is on, the entry's
                //    `neg_*` fields are still written and checked too.
                let attrs = &interp.property_attrs;
                let const_key = (key_src >> 32) == (KEY_REG_NONE as u64);
                let neg_bucket = attr_neg_bucket(oref.0 as u64, key_src);
                let cached_absent = const_key
                    && (&*ctx.unit).attr_neg_enabled
                    && match (&*ctx.unit).attr_neg[neg_bucket].get() {
                        Some(p) => {
                            p.obj == oref.0 as u64
                                && p.key_src == key_src
                                && p.table_id == attrs.table_id()
                                && p.epoch == attrs.epoch()
                        }
                        None => false,
                    };
                let proven = cached_absent
                    || ((&*ctx.unit).lane_ic_enabled
                        && neg_key == key_src
                        && const_key
                        && neg_obj == oref.0 as u64
                        && neg_tid == attrs.table_id()
                        && neg_epoch == attrs.epoch());
                // 2. Anything else: the real probe, and — when it proves the
                //    absence — memorize the answer for this object at exactly
                //    the table state it was observed on.
                let writable = if proven {
                    true
                } else {
                    let Some(name) = key_name(ctx, key_src) else {
                        return ST_DECLINE;
                    };
                    let tid = attrs.table_id();
                    let observed = attrs.epoch();
                    let row = attrs
                        .get(&crate::vm::fast_hash::attr_key(oref.0, name))
                        .map(|a| a.0);
                    if row.is_none()
                        && const_key
                        && attrs.table_id() == tid
                        && attrs.epoch() == observed
                    {
                        if (&*ctx.unit).attr_neg_enabled {
                            (&*ctx.unit).attr_neg[neg_bucket].set(Some(AttrNegProof {
                                obj: oref.0 as u64,
                                key_src,
                                table_id: tid,
                                epoch: observed,
                            }));
                        }
                        if (&*ctx.unit).lane_ic_enabled {
                            let e = &mut *ep.add(i);
                            e.neg_key_src = key_src;
                            e.neg_obj = oref.0 as u64;
                            e.neg_table_id = tid;
                            e.neg_epoch = observed;
                        }
                    }
                    row.unwrap_or(true)
                };
                if writable {
                    let v = match ctx.reg_ref(val) {
                        Some(v) => crate::vm::ops_objects::clone_value(v),
                        None => return ST_DECLINE,
                    };
                    // The register keeps its own copy, so the field takes a
                    // clone and the old occupant is dropped — exactly the VM's
                    // `regs[val]` → `fields[slot]` transfer.
                    match heap_get_mut(&mut interp.heap, oref) {
                        Ok(h) => {
                            if slot < h.fields.len() {
                                h.fields[slot] = v;
                            } else {
                                return ST_DECLINE;
                            }
                        }
                        Err(_) => return ST_DECLINE,
                    }
                    bump(&C_IC_HITS);
                    if !ctx.set_reg(dst, Value::Bool(true)) {
                        return ST_DECLINE;
                    }
                    return ST_OK;
                }
            }
            // A stale entry: re-learn below.
        }
    }
    // An IC hit already proves that this immutable shape was admitted.
    // Resolve the shape only when learning or handling a miss.
    let plain = match interp.heap.get_shape(shape_id) {
        Some(shape) => is_plain_ordinary_shape(shape),
        None => return ST_DECLINE,
    };
    // ---- learn / lane-cache probe ---------------------------------------
    let Some(name) = key_name(ctx, key_src) else {
        return ST_DECLINE;
    };
    let unit = &*ctx.unit;
    // `fast_own_store_slot` is the shared handler's own admission (ordinary
    // shape, own data field, no accessor pair, writable descriptor, no
    // private/marker key), so an entry is written only when the VM's guarded
    // lane would have answered.
    if let Some(slot) = fast_own_store_slot(unit, interp, oref, name) {
        if plain && site != SITE_NONE {
            // A learned entry starts with no negative-descriptor proof: the
            // admission above did probe the attribute table (it must, to prove
            // the descriptor writable), but the proof is recorded by the hit
            // path, which is where it can be observed on the exact table state
            // it is memorized under.
            if let Some((ep, ways)) = site_ways(ctx, site) {
                ic_learn(
                    ep,
                    ways,
                    IcEntry {
                        heap_id: interp.heap.owner_id(),
                        shape_id,
                        slot: slot as u32,
                        ..IcEntry::default()
                    },
                );
            }
        }
        let v = match ctx.reg_ref(val) {
            Some(v) => crate::vm::ops_objects::clone_value(v),
            None => return ST_DECLINE,
        };
        match heap_get_mut(&mut interp.heap, oref) {
            Ok(h) => {
                if slot < h.fields.len() {
                    h.fields[slot] = v;
                } else {
                    return ST_DECLINE;
                }
            }
            Err(_) => return ST_DECLINE,
        }
        if !ctx.set_reg(dst, Value::Bool(true)) {
            return ST_DECLINE;
        }
        return ST_OK;
    }
    ST_DECLINE
}

/// `jx_bl_alloc(ctx, dst)` — ordinary-object allocation on the shared heap.
///
/// The VM's own `vm_new_object`, with the budget-gated safepoint folded in
/// (allocation is the operation that needs it), so one call replaces the
/// safepoint-plus-dispatched-operation pair the emitter used to emit.
///
/// The object's canonical identity and its `Object.prototype` link are the
/// heap's, and its GC treatment is the heap's: the frame this activation
/// runs in is a live `Interpreter::frames` entry, so the precise root census
/// already covers every register — the object is a root the moment it lands
/// in `dst`. No write barrier is needed: this heap's collector is precise
/// and enumerates the slots itself.
// ---------------------------------------------------------------------------
// Guarded array lanes
//
// `NewArray`/`NewArrayHoles`/`ArrayLength`/`ArrayPush`/`GetElem`/`SetElem`
// all used to reach the shared runtime handler, which parks the native frame
// and replays the one operation on the JX-VM through a synthetic frame. For
// the array-shaped loops that dominate the numeric kernels (fannkuch redux
// permutes through element reads, element writes and array literals) that
// park is per element, and its cost is not the park: it is the *re-entry*,
// which forces the VM's own slow, un-IC'd path for the operation and grows
// the shape table on every element write. A 9-element literal allocation
// measured ~0.3 ms under Tier 1 versus ~10 µs on the VM.
//
// These lanes answer the same operations directly, with the SAME admission
// the VM's own guarded paths use, and decline — with no effect — to the
// shared handler (which stays exactly as before) whenever any guard cannot
// be proven. Nothing here speculates: every guard is re-checked on every
// execution against the live heap object.
// ---------------------------------------------------------------------------

/// `jx_bl_array_op(ctx, pc)` — the guarded array lanes.
///
/// Returns [`ST_OK`] with the answer already in the destination register, or
/// [`ST_DECLINE`] (never any other status): the caller then performs the
/// operation through [`jx_bl_vm_op`], exactly as it did before this lane
/// existed. A decline therefore requires that the lane be effect-free up to
/// the point it commits — every guard below runs before any mutation.
unsafe extern "C" fn jx_bl_array_op(ctx: *mut NativeCtx, pc: u64) -> i64 {
    let ctx = &mut *ctx;
    let pc = Pc::from_u64(pc);
    let interp = &mut *ctx.interp;
    let module = &*ctx.module;
    let Some(func) = module.functions.get((*ctx.frame).func as usize) else {
        return ST_DECLINE;
    };
    let Some(instr) = func.instr_at(pc) else {
        return ST_DECLINE;
    };
    match instr {
        // ---- allocation / metadata: the VM's own helpers, no park ----------
        // A RangeError (or any other error) is the VM's own report through
        // its opcode, so a failing construction declines and the shared
        // handler raises it.
        Instr::NewArray { dst, len } | Instr::NewArrayHoles { dst, len } => {
            let Some(l) = ctx.reg(*len) else {
                return ST_DECLINE;
            };
            // The VM's own length coercion, exactly: `Int` and integral
            // `Float` (truncating, as `as i64` does); anything else is the
            // VM's TypeError.
            let n = match &l {
                Value::Int(i) => *i as i64,
                Value::Float(f) => *f as i64,
                _ => return ST_DECLINE,
            };
            let r = if matches!(instr, Instr::NewArray { .. }) {
                interp.vm_new_array(n)
            } else {
                interp.vm_new_array_holes(n)
            };
            match r {
                Ok(v) => {
                    if ctx.set_reg(*dst, v) {
                        ST_OK
                    } else {
                        ST_DECLINE
                    }
                }
                Err(_) => ST_DECLINE,
            }
        }
        Instr::ArrayLength { dst, arr } => {
            let Some(a) = ctx.reg(*arr) else {
                return ST_DECLINE;
            };
            match interp.vm_array_length(a) {
                Ok(v) => {
                    if ctx.set_reg(*dst, v) {
                        ST_OK
                    } else {
                        ST_DECLINE
                    }
                }
                Err(_) => ST_DECLINE,
            }
        }
        Instr::ArrayPush { dst, arr, val } => {
            let (Some(a), Some(v)) = (ctx.reg(*arr), ctx.reg(*val)) else {
                return ST_DECLINE;
            };
            match interp.vm_array_push(a, v) {
                Ok(n) => {
                    if ctx.set_reg(*dst, n) {
                        ST_OK
                    } else {
                        ST_DECLINE
                    }
                }
                Err(_) => ST_DECLINE,
            }
        }
        // ---- element read: the VM's own dense-array fast path -------------
        Instr::GetElem { dst, arr, idx } => {
            // The safepoint runs FIRST, exactly as in the property lanes: the
            // register file is the root set the collector remaps in place, so
            // the receiver read after it is a live handle and nothing between
            // the poll and `set_reg` allocates in this heap.
            gc_poll_budget(ctx);
            let (Some(a), Some(i)) = (ctx.reg(*arr), ctx.reg(*idx)) else {
                return ST_DECLINE;
            };
            let (Value::Object(oref), Some(index)) = (a, canonical_dense_index(&i)) else {
                return ST_DECLINE;
            };
            let Ok(h) = heap_get(&interp.heap, oref) else {
                return ST_DECLINE;
            };
            if !is_plain_dense_array(&interp.heap, h) {
                return ST_DECLINE;
            }
            // An own element that is not a hole reads as its stored value and
            // never consults the prototype chain — the same fact the VM's
            // `vm_get_elem` relies on. A hole (or an out-of-bounds index)
            // needs the chain walk, so it declines.
            let Some(v) = h.fields.get(index) else {
                return ST_DECLINE;
            };
            if matches!(v, Value::TdzSentinel) {
                return ST_DECLINE;
            }
            let v = crate::vm::ops_objects::clone_value(v);
            if ctx.set_reg(*dst, v) {
                ST_OK
            } else {
                ST_DECLINE
            }
        }
        // ---- element write: in-bounds, dense, non-hole ---------------------
        Instr::SetElem { arr, idx, val } => {
            gc_poll_budget(ctx);
            let (Some(a), Some(i), Some(v)) = (ctx.reg(*arr), ctx.reg(*idx), ctx.reg(*val))
            else {
                return ST_DECLINE;
            };
            let (Value::Object(oref), index_opt) = (a, canonical_dense_index(&i)) else {
                return ST_DECLINE;
            };
            // One header fetch answers both element-lane admissions (the
            // dense `Array` shape and the `%TypedArray%` view name).
            let Ok(h) = heap_get(&interp.heap, oref) else {
                return ST_DECLINE;
            };
            if !is_plain_dense_array(&interp.heap, h) {
                // ---- typed-array element lane ------------------------------
                // `ta[i] = v` on a canonical `%TypedArray%` view. Before this
                // lane the write parked the whole frame on the JX-VM once per
                // element (~9–18 µs), which is why an in-function typed-array
                // fill loop measured 23.6× the same loop in the VM. The body
                // is the VM's own Tier-0 writer (`Interpreter::ta_fast_set`),
                // i.e. exactly what `vm_set_elem` itself calls for a plain
                // view, so the answer — including the ES
                // IntegerIndexedElementSet order (observable ToNumber/ToBigInt
                // first, view re-resolved, store only for a valid integer
                // index) and the silent no-op for an out-of-range index or a
                // detached buffer — is the VM's answer by construction.
                // `index_opt` is the *canonical* index
                // (`canonical_dense_index`), so `-0` writes element 0 exactly
                // as ToString(-0) == "0" requires, and every non-index form
                // (`1.5`, `NaN`, `±Infinity`, negative, non-numeric) declines
                // to the unchanged park, which is exact and rare. A non-view
                // receiver is refused by the eligibility guard, so a plain
                // object's computed write is still the shared handler's.
                if let Some(index) = index_opt {
                    if interp.ta_fast_elem_eligible(oref) {
                        // An `Err` is raised *before* any store (the value
                        // could not be converted), so declining here leaves
                        // nothing observed and the park re-raises the VM's own
                        // error verbatim.
                        return match interp.ta_fast_set(oref, index, v) {
                            Ok(()) => {
                                bump(&C_TA_ELEM_HITS);
                                ST_OK
                            }
                            Err(_) => ST_DECLINE,
                        };
                    }
                }
                return ST_DECLINE;
            }
            let Some(index) = index_opt else {
                return ST_DECLINE;
            };
            // `vm_set_elem_index`'s own guards for the in-bounds write:
            // extensible, no indexed accessor at this index, and the slot
            // must already exist and not be a hole (a hole write is the
            // VM's own generic path, which this lane does not replay).
            // Nothing else is consulted on the VM's dense path — no
            // attribute probe, no prototype walk — so this lane matches it
            // exactly rather than guessing at extra conditions.
            if index >= h.fields.len()
                || matches!(h.fields[index], Value::TdzSentinel)
                || !crate::runtime::object::is_extensible(h)
                || interp.heap.indexed_accessor(oref, index).is_some()
            {
                return ST_DECLINE;
            }
            let Ok(h) = heap_get_mut(&mut interp.heap, oref) else {
                return ST_DECLINE;
            };
            // The register's value is MOVED into the field (the VM's own
            // store takes the value out of the register's ownership), and
            // the previous occupant is released by the assignment.
            h.fields[index] = v;
            ST_OK
        }
        _ => ST_DECLINE,
    }
}

/// The canonical dense-array index of a value: a non-negative `Int` (or an
/// integral `Float`), matching the forms the VM's own dense paths accept.
/// Everything else (negative, fractional, NaN, non-numeric) declines.
fn canonical_dense_index(v: &Value) -> Option<usize> {
    let i = match v {
        Value::Int(i) if *i >= 0 => *i as usize,
        Value::Float(f) | Value::Number(f) if *f >= 0.0 && f.fract() == 0.0 => *f as usize,
        _ => return None,
    };
    (i < (1usize << 32)).then_some(i)
}

/// Is `h` a plain dense array: the `Array` shape with no named fields, no
/// exotic object bits, no length override, no named-property sidecar and no
/// indexed descriptors — the exact admission `vm_try_dense_array_append`
/// proves before a guarded element write.
fn is_plain_dense_array(heap: &Heap, h: &crate::runtime::value::HeapObject) -> bool {
    let Some(shape) = heap.get_shape(h.shape_id) else {
        return false;
    };
    shape.flags & FLAG_ARRAY != 0
        && shape.name == "Array"
        && shape.field_names.is_empty()
        && h.flags
            & (crate::runtime::object::ARRAY_LENGTH_OVERRIDE
                | crate::runtime::object::ARRAY_NAMED_PROPERTIES
                | crate::runtime::object::PROXY_INSTANCE)
            == 0
        && !crate::runtime::object::has_indexed_descriptors(h)
}

unsafe extern "C" fn jx_bl_alloc(ctx: *mut NativeCtx, dst: u64) -> i64 {
    let ctx = &mut *ctx;
    bump(&C_HELPER_CALLS);
    gc_poll_budget(ctx);
    let interp = &mut *ctx.interp;
    match interp.vm_new_object() {
        Ok(v) => {
            if !ctx.set_reg(dst as u32, v) {
                return ST_DECLINE;
            }
            ST_OK
        }
        // The VM reports the error through its own opcode.
        Err(_) => ST_DECLINE,
    }
}

/// The ways of the site's inline-cache entry: a raw pointer to way 0 of the
/// site's fixed set, and how many ways the lane may consult.
///
/// `SITE_NONE` marks a dynamic-key site, which resolves through the per-unit
/// lane cache instead (its name is not a compile-time constant, so a
/// shape-keyed entry cannot be validated) and therefore never touches a site
/// set.
///
/// The base pointer is the one cached in [`NativeCtx`] — no `funcs[fid]` walk
/// per property operation — and it is validated against the unit's site
/// generation before it is used, so a unit that rebuilt its function table
/// (moving every site table) can never leave a stale pointer behind. The
/// pointer is into the function's own `ics` allocation, which is never
/// resized after compilation and outlives the call, so it stays valid for the
/// whole probe. A raw pointer (rather than a reborrow of the context) keeps
/// the heap references the probe already holds alive across the two probes.
///
/// `JX_BL_LANE_IC=0` narrows the returned set to its first way and disables
/// the negative-descriptor proof, reproducing the pre-`IC_WAYS` lane exactly
/// so one binary can A/B the whole change.
#[inline]
unsafe fn site_ways(ctx: &mut NativeCtx, site: u32) -> Option<(*mut IcEntry, usize)> {
    if site == SITE_NONE {
        return None;
    }
    let (base, len) = ctx.site_table_ptr();
    if base.is_null() || site >= len {
        return None;
    }
    let ways = if (&*ctx.unit).lane_ic_enabled {
        emitter::IC_WAYS
    } else {
        1
    };
    Some((base.add(site as usize * emitter::IC_WAYS), ways))
}

/// Install a freshly learned entry as way 0 of a site's set, keeping the
/// entries already there as ways 1.. (most recent first, the oldest way
/// dropped).
///
/// Insertion order is the replacement policy on purpose: an entry is written
/// only when the site missed, so a stable monomorphic site learns once and a
/// polymorphic site settles into one way per receiver shape. Nothing is
/// reordered on a hit, which keeps the hit path a pure compare-and-branch.
#[inline]
unsafe fn ic_learn(ep: *mut IcEntry, ways: usize, e: IcEntry) {
    let mut i = ways.saturating_sub(1);
    while i > 0 {
        *ep.add(i) = *ep.add(i - 1);
        i -= 1;
    }
    *ep = e;
}

/// The site's property name, borrowed: the constant-pool string for a
/// constant key, or the live string in the key register for a dynamic one.
/// Neither path allocates.
unsafe fn key_name<'a>(ctx: &'a NativeCtx, key_src: u64) -> Option<&'a str> {
    let key_reg = (key_src >> 32) as u32;
    let k = key_src as u32;
    if key_reg == KEY_REG_NONE {
        if ctx.consts.is_null() {
            return None;
        }
        // Defence in depth: the emitter only lowers a constant-key site for
        // an index the verifier already admitted, so this never fires — but
        // an out-of-range read here would be outside the materialized pool.
        let fid = (*ctx.frame).func as usize;
        let module = &*ctx.module;
        let n = module.functions.get(fid).map_or(0, |f| f.constants.len());
        if k as usize >= n {
            return None;
        }
        match &*ctx.consts.add(k as usize) {
            Value::String(s) => Some(s.as_str()),
            _ => None,
        }
    } else {
        match ctx.reg_ref(key_reg)? {
            Value::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// A shape the inline cache may key on: ordinary, and with no `«…» marker
/// field. An environment record's first field is always a marker (`«outer»`
/// for a lexical record, `«this»` for the global record), and the global
/// record is admitted by *object identity* — a fact a shape-keyed entry
/// cannot re-prove — so those shapes are left to the shared handler.
fn is_plain_ordinary_shape(shape: &crate::runtime::value::Shape) -> bool {
    is_ordinary_shape(shape)
        && !shape
            .field_names
            .first()
            .is_some_and(|f| f.starts_with('«'))
}

/// Emitted lexical reads share the interpreter memo. The probe cannot run
/// guest code. Only the cold path may transfer control or park at this PC.
/// This is the full lexical read (chain walk, with-objects, accessors, VM parking).
unsafe extern "C" fn jx_bl_lexical_read(
    ctx: *mut NativeCtx, packed: u64, name: u32, dst: u32, strict: u32,
) -> i64 {
    let ctx = &mut *ctx;
    let pc = Pc::from_u64(packed);
    let interp = &mut *ctx.interp;
    if interp.frames.last().is_some_and(|f| std::ptr::eq(f, ctx.frame)) {
        let value = ctx.reg_ref(name).and_then(|key| interp.tier1_plain_env_read(key));
        if let Some(value) = value {
            if !ctx.set_reg(dst, value) { return ST_DECLINE; }
            bump(&C_HELPER_CALLS);
            if strict != 0 {
                bump(&C_DIRECT_STRICT);
                bump(&C_LEX_READ);
                bump(&C_LEX_HIT);
            } else {
                bump(&C_DIRECT_ENV);
            }
            return ST_OK;
        }
    }
    bump(&C_DIRECT_MISS);
    if strict != 0 { bump(&C_LEX_FALLBACK); }
    vm_op_inner(ctx, pc)

}

/// `jx_bl_op(ctx, pc)` — perform one bytecode operation through the runtime.
///
/// The operation is read from the bytecode at `pc`, so the emitter never has
/// to pack operands. Operations the runtime cannot discharge synchronously
/// (and every opcode the emitter does not implement at all) are handed to
/// [`jx_bl_vm_op`], which executes exactly that one operation on the JX-VM.
unsafe extern "C" fn jx_bl_op(ctx: *mut NativeCtx, pc: u64) -> i64 {
    let ctx = &mut *ctx;
    op_inner(ctx, Pc::from_u64(pc), true)
}

/// `jx_bl_op_nolane(ctx, pc)` — the same shared runtime handler, with the
/// guarded property lanes already spent.
///
/// The emitter's inline property probes run the VM's own guarded lane
/// themselves (the same admission, the same inline cache), so a probe that
/// declines has already established that the lane does not answer. Routing
/// its fallback here instead of through [`jx_bl_op`] performs the operation
/// exactly once — the probe's answer is never recomputed, and never
/// replayed.
unsafe extern "C" fn jx_bl_op_nolane(ctx: *mut NativeCtx, pc: u64) -> i64 {
    let ctx = &mut *ctx;
    op_inner(ctx, Pc::from_u64(pc), false)
}

/// The shared runtime handler. `lane` is false when the caller (an inline
/// property probe) has already run the guarded lane for this operation.
unsafe fn op_inner(ctx: &mut NativeCtx, pc: Pc, lane: bool) -> i64 {
    // The per-unit lane cache; a raw borrow of the owning unit, held only
    // for the duration of a probe (which returns owned data).
    let unit = &*ctx.unit;
    bump(&C_HELPER_CALLS);
    if baseline_debug_enabled() {
        // Report any register whose object reference the heap cannot
        // resolve: that is a stale (un-remapped) root.
        let n = ctx.regs_len as usize;
        for i in 0..n {
            if let Value::Object(o) = &*ctx.regs.add(i) {
                if crate::vm::helpers::heap_get(&(*ctx.interp).heap, *o).is_err() {
                    bl_trace!("DBG stale reg{i} ref={} at pc={pc:?}", o.0);
                    break;
                }
            }
        }
    }
    let interp = &mut *ctx.interp;
    let module = &*ctx.module;
    let Some(func) = module
        .functions
        .get((*ctx.frame).func as usize)
    else {
        return ST_DECLINE;
    };
    let Some(instr) = func.instr_at(pc) else {
        return ST_DECLINE;
    };
    match instr {
        Instr::GetThis { dst } => {
            let v = (*ctx.frame).this_val.clone();
            if baseline_debug_enabled() {
            }
            if !ctx.set_reg(*dst, v) {
                return ST_DECLINE;
            }
            ST_OK
        }
        Instr::GetSelfClosure { dst } => {
            let v = (*ctx.frame).self_closure.clone().unwrap_or(Value::Undefined);
            if !ctx.set_reg(*dst, v) {
                return ST_DECLINE;
            }
            ST_OK
        }
        Instr::GetCurEnv { dst } => {
            // The frame's own environment wins; the global environment is
            // the fallback, exactly as the VM resolves it.
            let v = match &(*ctx.frame).env {
                Some(v) => v.clone(),
                None => match &interp.global_env {
                    Some(v) => v.clone(),
                    None => return ST_DECLINE,
                },
            };
            if !ctx.set_reg(*dst, v) {
                return ST_DECLINE;
            }
            ST_OK
        }
        Instr::GetGlobalEnv { dst } => {
            // The realm's global environment. Handled here rather than
            // through the shared runtime handler so the entry prologue's
            // first instruction does not need a VM round-trip.
            let Some(v) = interp.global_env.clone() else {
                return ST_DECLINE;
            };
            if !ctx.set_reg(*dst, v) {
                return ST_DECLINE;
            }
            ST_OK
        }
        Instr::SetGlobalEnv { env } => {
            // Handled here rather than through the shared runtime handler:
            // this is the instruction that *creates* the global environment,
            // and the handler needs one to park its transfer object. Doing it
            // directly removes that chicken-and-egg from the native body.
            let Some(v) = ctx.reg(*env) else {
                return ST_DECLINE;
            };
            interp.global_env = Some(v);
            ST_OK
        }
        Instr::GetEnv { dst, name } => {
            let Some(n) = ctx.reg(*name) else {
                return ST_DECLINE;
            };
            match interp.vm_get_env(n) {
                Ok(v) => {
                    if !ctx.set_reg(*dst, v) {
                        return ST_DECLINE;
                    }
                    ST_OK
                }
                Err(_) => vm_op_inner(ctx, pc),
            }
        }
        Instr::SetEnv { name, src } => {
            let (Some(n), Some(s)) = (ctx.reg(*name), ctx.reg(*src)) else {
                return ST_DECLINE;
            };
            match interp.vm_set_env(module, n, s) {
                Ok(crate::vm::ops_calls::EnvSet::Done) => ST_OK,
                // Everything else needs the VM's own continuation: a `with`
                // setter (or an @@unscopables check) is reentrant guest code,
                // and a rejected write (a `const` binding, a strict-mode
                // assignment to a non-writable binding) is the VM's own
                // TypeError. Parking the exact operation raises it through
                // this frame's handler table, so the guarded region sees the
                // same error the VM raises — declining instead would abandon
                // the activation after observable work.
                _ => vm_op_inner(ctx, pc),
            }
        }
        Instr::PushEnv { env } => {
            let Some(v) = ctx.reg(*env) else {
                return ST_DECLINE;
            };
            if !matches!(v, Value::Object(_)) {
                // The VM reports the TypeError; let it.
                return vm_op_inner(ctx, pc);
            }
            (*ctx.frame).env = Some(v);
            ST_OK
        }
        Instr::ClosureEnv { dst, fid, env } => {
            let Some(e) = ctx.reg(*env) else {
                return ST_DECLINE;
            };
            match interp.vm_closure_env(*fid, e) {
                Ok(v) => {
                    if !ctx.set_reg(*dst, v) {
                        return ST_DECLINE;
                    }
                    ST_OK
                }
                Err(_) => vm_op_inner(ctx, pc),
            }
        }
        Instr::GetEnvStrict { dst, name } => {
            let Some(n) = ctx.reg(*name) else {
                return ST_DECLINE;
            };
            // A global getter can park a frame. Hand the original PC to
            // the VM before lookup so its continuation runs exactly once.
            if let (Some(Value::Object(global)), Value::String(key)) = (&interp.global_env, &n) {
                if interp.property_attrs.contains_key(&crate::vm::fast_hash::attr_key(global.0, key)) {
                    if let Ok(h) = heap_get(&interp.heap, *global) {
                        if interp.heap.get_shape(h.shape_id).is_some_and(|shape|
                            crate::vm::ops_objects::shape_has_accessor_marker(&interp.heap, shape, key))
                        {
                            return vm_op_inner(ctx, pc);
                        }
                    }
                }
            }
            match interp.vm_get_env_dyn(module, *dst, n, true) {
                // A `with`-object getter parks a guest frame: decline and let
                // the caller fall back (nothing observable has happened yet).
                Ok(crate::vm::ops_calls::EnvGet::Value(v)) => {
                    if !ctx.set_reg(*dst, v) {
                        return ST_DECLINE;
                    }
                    ST_OK
                }
                Ok(crate::vm::ops_calls::EnvGet::Pushed) => ST_DECLINE,
                // NotFound is a ReferenceError: the VM raises it.
                Ok(crate::vm::ops_calls::EnvGet::NotFound) => vm_op_inner(ctx, pc),
                Err(_) => vm_op_inner(ctx, pc),
            }
        }
        Instr::NewObject { dst } => {
            // The emitter's inline allocator (`jx_bl_alloc`) performs this
            // same operation; when it declines, the VM reports the error.
            if !lane {
                return vm_op_inner(ctx, pc);
            }
            match interp.vm_new_object() {
                Ok(v) => {
                    if !ctx.set_reg(*dst, v) {
                        return ST_DECLINE;
                    }
                    ST_OK
                }
                Err(_) => vm_op_inner(ctx, pc),
            }
        }
        Instr::GetProp { dst, obj, key } => {
            let (Some(o), Some(k)) = (ctx.reg(*obj), ctx.reg(*key)) else {
                return ST_DECLINE;
            };
            if lane {
                if let (Value::Object(oref), Value::String(name)) = (&o, &k) {
                    if let Some(v) = fast_own_load(unit, interp, *oref, name) {
                        if !ctx.set_reg(*dst, v) {
                            return ST_DECLINE;
                        }
                        return ST_OK;
                    }
                    // A load that misses the own-data lane can be a prototype
                    // hop, an accessor, or an exotic receiver: all of those need
                    // the real opcode, so the shared handler runs it.
                }
                bump(&C_GUARD_MISSES);
            }
            vm_op_inner(ctx, pc)
        }
        Instr::GetPropConst { dst, obj, key } => {
            let Some(o) = ctx.reg(*obj) else {
                return ST_DECLINE;
            };
            if lane {
                // Only a plain string key takes the guarded own-data lane; an
                // ill-formed UTF-16 key keeps the VM's own conversion order.
                let name = match func.constants.get(*key as usize) {
                    Some(Constant::Str(s)) => s.clone(),
                    _ => {
                        bump(&C_GUARD_MISSES);
                        return vm_op_inner(ctx, pc);
                    }
                };
                if let Value::Object(oref) = &o {
                    if let Some(v) = fast_own_load(unit, interp, *oref, &name) {
                        if !ctx.set_reg(*dst, v) {
                            return ST_DECLINE;
                        }
                        return ST_OK;
                    }
                    // A miss here can be a prototype hop, an accessor or an
                    // exotic receiver: the shared handler runs the real opcode.
                }
                bump(&C_GUARD_MISSES);
            }
            vm_op_inner(ctx, pc)
        }
        Instr::SetProp { dst, obj, key, val } => {
            let (Some(o), Some(k), Some(v)) = (ctx.reg(*obj), ctx.reg(*key), ctx.reg(*val)) else {
                return ST_DECLINE;
            };
            if let (Value::Object(oref), Value::String(name)) = (&o, &k) {
                if lane {
                    if let Some(slot) = fast_own_store_slot(unit, interp, *oref, name) {
                        match heap_get_mut(&mut interp.heap, *oref) {
                            Ok(h) => {
                                if slot < h.fields.len() {
                                    h.fields[slot] = v;
                                    if !ctx.set_reg(*dst, Value::Bool(true)) {
                                        return ST_DECLINE;
                                    }
                                    return ST_OK;
                                }
                            }
                            Err(_) => return ST_DECLINE,
                        }
                    }
                }
                if is_ordinary_object(interp, *oref) {
                    // The VM's own [[Set]]: `vm_set_until_proxy` runs the
                    // guarded own-data write, the shape transition, the
                    // accessor dispatch and the prototype walk — the same walk
                    // the VM's opcode dispatches through. A `Setter(..)`
                    // outcome means a guest setter must run, which only the
                    // VM's opcode can do, so that case goes to the shared
                    // handler; `Done(ok)` mirrors the VM's `Bool(ok)` result
                    // exactly (a silently-ignored sloppy write is `false`).
                    // The narrower `vm_set_prop` must NOT be used here: it
                    // performs an own-data write only, which would drop a
                    // setter and shadow an inherited one. A proxy anywhere on the
                    // chain must dispatch through the VM opcode before any trap runs.
                    match interp.vm_set_until_proxy(o.clone(), &k, v) {
                        Ok(Ok(crate::vm::ops_classes::SetOutcome::Done(ok))) => {
                            // A *failed* write in strict code is a TypeError
                            // (ES §10.1.9 OrdinarySet [[Set]] answers false ⇒
                            // the strict assignment throws). The guarded lane
                            // must never consume that as a value: the VM's own
                            // opcode is the only place that raises the exact
                            // error, so decline to it. `cur_strict` reads the
                            // live frame, which is this function's own (the
                            // lane runs inline, not parked).
                            if !ok && interp.cur_strict() {
                                return vm_op_inner(ctx, pc);
                            }
                            if !ctx.refresh_frame() {
                                return ST_DECLINE;
                            }
                            if !ctx.set_reg(*dst, Value::Bool(ok)) {
                                return ST_DECLINE;
                            }
                            return ST_OK;
                        }
                        _ => return vm_op_inner(ctx, pc),
                    }
                }
            }
            if lane {
                bump(&C_GUARD_MISSES);
            }
            vm_op_inner(ctx, pc)
        }
        Instr::SetPropConst { dst, obj, key, val } => {
            let (Some(o), Some(v)) = (ctx.reg(*obj), ctx.reg(*val)) else {
                return ST_DECLINE;
            };
            // Only a plain string key takes any lane; an ill-formed UTF-16
            // key keeps the VM's own conversion order. The name is needed by
            // both the guarded lane and the ordinary [[Set]] walk below, so
            // it is resolved once.
            let name = match func.constants.get(*key as usize) {
                Some(Constant::Str(s)) => s.clone(),
                _ => {
                    if lane {
                        bump(&C_GUARD_MISSES);
                    }
                    return vm_op_inner(ctx, pc);
                }
            };
            if let Value::Object(oref) = &o {
                if lane {
                    if let Some(slot) = fast_own_store_slot(unit, interp, *oref, &name) {
                        match heap_get_mut(&mut interp.heap, *oref) {
                            Ok(h) => {
                                if slot < h.fields.len() {
                                    h.fields[slot] = v;
                                    if !ctx.set_reg(*dst, Value::Bool(true)) {
                                        return ST_DECLINE;
                                    }
                                    return ST_OK;
                                }
                            }
                            Err(_) => return ST_DECLINE,
                        }
                    }
                }
                if is_ordinary_object(interp, *oref) {
                    // As in the `SetProp` arm: the VM's own [[Set]] walk, with
                    // a `Setter(..)` outcome deferred to the VM's opcode. A
                    // *failed* write in strict code is a TypeError, and only the
                    // VM's opcode raises it with the exact message, so it is
                    // never consumed as `Bool(false)` here.
                    match interp.vm_set_until_proxy(o.clone(), &Value::String(name.into()), v) {
                        Ok(Ok(crate::vm::ops_classes::SetOutcome::Done(ok))) => {
                            if !ok && interp.cur_strict() {
                                return vm_op_inner(ctx, pc);
                            }
                            if !ctx.refresh_frame() {
                                return ST_DECLINE;
                            }
                            if !ctx.set_reg(*dst, Value::Bool(ok)) {
                                return ST_DECLINE;
                            }
                            return ST_OK;
                        }
                        _ => return vm_op_inner(ctx, pc),
                    }
                }
            }
            if lane {
                bump(&C_GUARD_MISSES);
            }
            vm_op_inner(ctx, pc)
        }
        // ---- scalar fast paths the runtime discharges synchronously -------
        // These are the same functions the VM's own opcode arms call, so the
        // answer is bit-identical; the only cases routed on are the ones the
        // VM itself parks (an object operand that needs a re-entrant
        // ToPrimitive).
        Instr::Add { dst, a, b }
        | Instr::Sub { dst, a, b }
        | Instr::Mul { dst, a, b }
        | Instr::Div { dst, a, b }
        | Instr::Mod { dst, a, b } => {
            let (Some(x), Some(y)) = (ctx.reg(*a), ctx.reg(*b)) else {
                return ST_DECLINE;
            };
            if needs_coercion(&interp.heap, &x) || needs_coercion(&interp.heap, &y) {
                return vm_op_inner(ctx, pc);
            }
            // A BigInt operand is answered by the VM's own exact BigInt
            // arithmetic — the scalar helpers refuse objects — and the VM's
            // `vm_bigint_bin` performs it without a frame park. A mixing
            // TypeError is the VM's own error, so it parks and raises.
            if matches!(x, Value::Object(_)) || matches!(y, Value::Object(_)) {
                let bigint_op = match instr.opcode() {
                    Opcode::Add => Some(crate::runtime::bigint::Binary::Add),
                    Opcode::Sub => Some(crate::runtime::bigint::Binary::Sub),
                    Opcode::Mul => Some(crate::runtime::bigint::Binary::Mul),
                    Opcode::Div => Some(crate::runtime::bigint::Binary::Div),
                    Opcode::Mod => Some(crate::runtime::bigint::Binary::Rem),
                    _ => None,
                };
                if let Some(op) = bigint_op {
                    match interp.vm_bigint_bin(op, &x, &y) {
                        // Not a BigInt operation after all (a wrapper or
                        // another exotic object): the scalar path below
                        // refuses it and the operation parks.
                        Ok(None) => {}
                        Ok(Some(v)) => {
                            if !ctx.set_reg(*dst, v) {
                                return ST_DECLINE;
                            }
                            return ST_OK;
                        }
                        Err(_) => return vm_op_inner(ctx, pc),
                    }
                }
            }
            let out = match instr.opcode() {
                Opcode::Add => crate::vm::helpers::add(x, y),
                Opcode::Sub => crate::vm::helpers::num_binop(NumOp::Sub, x, y),
                Opcode::Mul => crate::vm::helpers::num_binop(NumOp::Mul, x, y),
                Opcode::Div => crate::vm::helpers::num_binop(NumOp::Div, x, y),
                _ => crate::vm::helpers::num_binop(NumOp::Mod, x, y),
            };
            match out {
                Ok(v) => {
                    if !ctx.set_reg(*dst, v) {
                        return ST_DECLINE;
                    }
                    ST_OK
                }
                Err(_) => vm_op_inner(ctx, pc),
            }
        }
        Instr::Neg { dst, a } => {
            let Some(x) = ctx.reg(*a) else {
                return ST_DECLINE;
            };
            // A BigInt operand negates exactly: its digits are a decimal
            // string, so the negation is a sign *character* change and never
            // touches the magnitude (BigInt has no negative zero). The
            // digits are copied out before anything can allocate, and the
            // safepoint runs before the result object is built.
            let negated: Option<String> =
                crate::vm::helpers::bigint_digits(&interp.heap, &x).map(|d| {
                    let zero = |s: &str| !s.is_empty() && s.bytes().all(|b| b == b'0');
                    match d.strip_prefix('-') {
                        Some(rest) => {
                            if zero(rest) {
                                "0".to_string()
                            } else {
                                rest.to_string()
                            }
                        }
                        None => {
                            if zero(d) {
                                "0".to_string()
                            } else {
                                format!("-{d}")
                            }
                        }
                    }
                });
            if let Some(digits) = negated {
                gc_poll_budget(ctx);
                let v = interp.vm_make_bigint(digits);
                if !ctx.set_reg(*dst, v) {
                    return ST_DECLINE;
                }
                return ST_OK;
            }
            match crate::vm::helpers::neg(x) {
                Ok(v) => {
                    if !ctx.set_reg(*dst, v) {
                        return ST_DECLINE;
                    }
                    ST_OK
                }
                Err(_) => vm_op_inner(ctx, pc),
            }
        }
        Instr::Not { dst, a } => {
            let Some(x) = ctx.reg(*a) else {
                return ST_DECLINE;
            };
            let b = !crate::vm::helpers::to_boolean_heap(&interp.heap, &x);
            if !ctx.set_reg(*dst, Value::Bool(b)) {
                return ST_DECLINE;
            }
            ST_OK
        }
        Instr::BitNot { dst, a }
        | Instr::BitAnd { dst, a, b: _ }
        | Instr::BitOr { dst, a, b: _ }
        | Instr::BitXor { dst, a, b: _ }
        | Instr::Shl { dst, a, b: _ }
        | Instr::Shr { dst, a, b: _ }
        | Instr::UShr { dst, a, b: _ } => {
            let (Some(x), y) = (ctx.reg(*a), ctx.reg(second_reg(instr))) else {
                return ST_DECLINE;
            };
            let op = match instr.opcode() {
                Opcode::BitNot => {
                    // Unary: the VM's `~` is ToInt32 then complement — the
                    // complement of `x` is `x ^ -1`, NOT `x & -1` (which is
                    // the identity and would answer `~undefined === 0`).
                    match crate::vm::helpers::bit_binop(BitOp::Xor, x, Value::Int(-1)) {
                        Ok(v) => {
                            if !ctx.set_reg(*dst, v) {
                                return ST_DECLINE;
                            }
                            return ST_OK;
                        }
                        Err(_) => return vm_op_inner(ctx, pc),
                    }
                }
                Opcode::BitAnd => BitOp::And,
                Opcode::BitOr => BitOp::Or,
                Opcode::BitXor => BitOp::Xor,
                Opcode::Shl => BitOp::Shl,
                Opcode::Shr => BitOp::Shr,
                _ => BitOp::UShr,
            };
            let Some(y) = y else {
                return ST_DECLINE;
            };
            match crate::vm::helpers::bit_binop(op, x, y) {
                Ok(v) => {
                    if !ctx.set_reg(*dst, v) {
                        return ST_DECLINE;
                    }
                    ST_OK
                }
                Err(_) => vm_op_inner(ctx, pc),
            }
        }
        Instr::Eq { dst, a, b }
        | Instr::Ne { dst, a, b }
        | Instr::StrictEq { dst, a, b }
        | Instr::StrictNe { dst, a, b }
        | Instr::Lt { dst, a, b }
        | Instr::Le { dst, a, b }
        | Instr::Gt { dst, a, b }
        | Instr::Ge { dst, a, b } => {
            let (Some(x), Some(y)) = (ctx.reg(*a), ctx.reg(*b)) else {
                return ST_DECLINE;
            };
            // The scalar helpers answer primitives only. An OBJECT operand
            // can be a BigInt — whose `==`/`<` compare VALUES, while
            // `vm::helpers::abstract_eq` compares two objects by identity and
            // would answer `false` for two equal BigInts — a wrapper whose
            // ToPrimitive may run guest code, or a Proxy. `needs_coercion`
            // covers the reentrant cases; the explicit object test covers the
            // rest. All of them go to the VM's own comparison, which is exact.
            // A BigInt operand compares by VALUE, never by object identity:
            // `vm::helpers::strict_eq` answers two distinct BigInt objects
            // with the same digits `false`, which is a wrong answer. Parse
            // the digit strings and answer directly; a BigInt against a
            // non-BigInt still goes to the VM, exactly as before.
            //
            // A BigInt is a heap object in this engine (`bigint_digits`
            // answers `None` for every other tag), so the two digit probes are
            // short-circuited on "neither operand is an object": that is the
            // overwhelmingly common scalar comparison, and it is exactly
            // equivalent — the probes could only have returned `None`.
            let (bx, by) = if matches!(x, Value::Object(_)) || matches!(y, Value::Object(_)) {
                (
                    crate::vm::helpers::bigint_digits(&interp.heap, &x),
                    crate::vm::helpers::bigint_digits(&interp.heap, &y),
                )
            } else {
                (None, None)
            };
            if let (Some(xd), Some(yd)) = (bx, by) {
                let xa = crate::runtime::bigint::string_to_bigint(xd);
                let ya = crate::runtime::bigint::string_to_bigint(yd);
                if let (Some(xa), Some(ya)) = (xa, ya) {
                    let r = match instr.opcode() {
                        Opcode::Eq | Opcode::StrictEq => xa == ya,
                        Opcode::Ne | Opcode::StrictNe => xa != ya,
                        Opcode::Lt => xa < ya,
                        Opcode::Le => xa <= ya,
                        Opcode::Gt => xa > ya,
                        _ => xa >= ya,
                    };
                    if !ctx.set_reg(*dst, Value::Bool(r)) {
                        return ST_DECLINE;
                    }
                    return ST_OK;
                }
            }
            if needs_coercion(&interp.heap, &x)
                || needs_coercion(&interp.heap, &y)
                || matches!(x, Value::Object(_))
                || matches!(y, Value::Object(_))
            {
                return vm_op_inner(ctx, pc);
            }
            let op = match instr.opcode() {
                Opcode::Eq => CmpOp::Eq,
                Opcode::Ne => CmpOp::Ne,
                Opcode::StrictEq => CmpOp::StrictEq,
                Opcode::StrictNe => CmpOp::StrictNe,
                Opcode::Lt => CmpOp::Lt,
                Opcode::Le => CmpOp::Le,
                Opcode::Gt => CmpOp::Gt,
                _ => CmpOp::Ge,
            };
            match crate::vm::helpers::compare(op, &x, &y) {
                Ok(v) => {
                    if !ctx.set_reg(*dst, Value::Bool(v)) {
                        return ST_DECLINE;
                    }
                    ST_OK
                }
                Err(_) => vm_op_inner(ctx, pc),
            }
        }
        Instr::ToBoolean { dst, src } => {
            let Some(x) = ctx.reg(*src) else {
                return ST_DECLINE;
            };
            let b = crate::vm::helpers::to_boolean_heap(&interp.heap, &x);
            if !ctx.set_reg(*dst, Value::Bool(b)) {
                return ST_DECLINE;
            }
            ST_OK
        }
        // Everything else — including every opcode this emitter does not
        // implement — is executed on the JX-VM itself.
        _ => vm_op_inner(ctx, pc),
    }
}

/// The second operand register of a two-operand instruction.
fn second_reg(i: &Instr) -> Reg {
    use Instr::*;
    match i {
        BitAnd { b, .. }
        | BitOr { b, .. }
        | BitXor { b, .. }
        | Shl { b, .. }
        | Shr { b, .. }
        | UShr { b, .. } => *b,
        _ => 0,
    }
}

/// The VM's own coercion predicate: an object operand that is neither a
/// primitive wrapper nor a BigInt needs a re-entrant ToPrimitive, which a
/// linear body cannot park.
fn needs_coercion(heap: &Heap, v: &Value) -> bool {
    match v {
        Value::Object(_) => {
            wrapper_prim(Some(heap), v).is_none() && crate::vm::helpers::bigint_digits(heap, v).is_none()
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Park-phase profiler (diagnostic only: `JX_PARK_PROFILE=1`)
//
// The runtime handler is a full VM re-entry, so its per-operation cost is the
// sum of several independent phase costs (park+pin, transfer allocation, the
// global record's transfer slot add, the resume module, the VM operation
// itself, the slot delete, the unpin). `bl_trace!` prints one line per park,
// which is unreadable for a workload that parks per operation; this profiler
// accumulates each phase and prints a cumulative average every
// [`PARK_PROF_REPORT`] parks, so the dominant phase is a single number.
// ---------------------------------------------------------------------------

/// Phase slots of [`PARK_PROF_NANOS`].
pub(super) const PARK_PHASE_TOTAL: usize = 0;
pub(super) const PARK_PHASE_PARK: usize = 1;
pub(super) const PARK_PHASE_ALLOC: usize = 2;
pub(super) const PARK_PHASE_ADD: usize = 3;
pub(super) const PARK_PHASE_SLOT: usize = 4;
pub(super) const PARK_PHASE_RESUME: usize = 5;
pub(super) const PARK_PHASE_RUN: usize = 6;
pub(super) const PARK_PHASE_THROWN: usize = 7;
pub(super) const PARK_PHASE_DEL: usize = 8;
pub(super) const PARK_PHASE_UNPIN: usize = 9;
pub(super) const PARK_PHASE_COUNT: usize = 10;

static PARK_PROF_NANOS: [std::sync::atomic::AtomicU64; PARK_PHASE_COUNT] =
    [const { std::sync::atomic::AtomicU64::new(0) }; PARK_PHASE_COUNT];
static PARK_PROF_PARKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The park count the profiler last reported, so one boundary prints once.
static PARK_PROF_LAST_REPORT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Parks whose transfer slot SURVIVED the handler's delete.
static PARK_PROF_SLOT_LEFT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Parks after which `interp.global_env` no longer named the record the
/// handler wrote the transfer slot into (the record was replaced, or a moving
/// collection relocated it — the two are indistinguishable here and both mean
/// "the post-operation delete may target a different object").
static PARK_PROF_GENV_CHANGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Parks that reached the channel build at all (before any decline).
static PARK_PROF_REACHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Which channel route served the park: set by the learned pair / derived, and
/// delete by the learned pair / derived (`JX_PARK_PROFILE` only).
static PARK_PROF_ROUTES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Count one channel route (`JX_PARK_PROFILE` only).
#[inline]
fn park_prof_route(slot: usize) {
    if park_prof_on() {
        PARK_PROF_ROUTES[slot].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

const PARK_ROUTE_SET_LEARNED: usize = 0;
const PARK_ROUTE_SET_DERIVED: usize = 1;
const PARK_ROUTE_DEL_LEARNED: usize = 2;
const PARK_ROUTE_DEL_DERIVED: usize = 3;

/// Report one cumulative average per this many parks.
const PARK_PROF_REPORT: u64 = 4096;

fn park_prof_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("JX_PARK_PROFILE").is_some())
}

/// Keep predecoded dispatch for a callee tail-handoff sub-run (default ON).
///
/// The epoch yields at the armed stop depth, which retired the single-step
/// workaround this flag preserves as an A/B arm (`JX_BL_HANDOFF_PREDECODE=0`).
fn handoff_predecode_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("JX_BL_HANDOFF_PREDECODE").as_deref()
            != Some(std::ffi::OsStr::new("0"))
    })
}

/// Close one phase: add its elapsed time to `slot` and re-arm the mark.
#[inline]
fn park_prof_lap(slot: usize, mark: &mut Option<std::time::Instant>) {
    if let Some(m) = *mark {
        let now = std::time::Instant::now();
        PARK_PROF_NANOS[slot].fetch_add(
            now.duration_since(m).as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        *mark = Some(now);
    }
}

/// Print the cumulative per-phase averages when the park count reaches a
/// report boundary. Called once per park (skipped entirely when disabled).
fn park_prof_report() {
    use std::sync::atomic::Ordering::Relaxed;
    let parks = PARK_PROF_PARKS.load(Relaxed);
    if parks < PARK_PROF_REPORT || parks % PARK_PROF_REPORT != 0 {
        return;
    }
    let last = PARK_PROF_LAST_REPORT.swap(parks, Relaxed);
    if last == parks {
        return;
    }
    let us = |slot: usize| {
        PARK_PROF_NANOS[slot].load(Relaxed) as f64 / parks as f64 / 1000.0
    };
    // Gated: this function is only reached with `JX_PARK_PROFILE` set — the
    // gate is `park_prof_on`, which reads `std::env::var_os` once.
    eprintln!(
        "JX-PARK-PROFILE: parks={parks} total={:.1}us park={:.1}us alloc={:.1}us \
         slot-add={:.1}us slot-verify={:.1}us resume={:.1}us run={:.1}us \
         thrown={:.1}us slot-del={:.1}us unpin={:.1}us \
         slot_left={} genv_changed={} reached={} \
         set_learned={} set_derived={} del_learned={} del_derived={}",
        us(PARK_PHASE_TOTAL),
        us(PARK_PHASE_PARK),
        us(PARK_PHASE_ALLOC),
        us(PARK_PHASE_ADD),
        us(PARK_PHASE_SLOT),
        us(PARK_PHASE_RESUME),
        us(PARK_PHASE_RUN),
        us(PARK_PHASE_THROWN),
        us(PARK_PHASE_DEL),
        us(PARK_PHASE_UNPIN),
        PARK_PROF_SLOT_LEFT.load(Relaxed),
        PARK_PROF_GENV_CHANGED.load(Relaxed),
        PARK_PROF_REACHED.load(Relaxed),
        PARK_PROF_ROUTES[PARK_ROUTE_SET_LEARNED].load(Relaxed),
        PARK_PROF_ROUTES[PARK_ROUTE_SET_DERIVED].load(Relaxed),
        PARK_PROF_ROUTES[PARK_ROUTE_DEL_LEARNED].load(Relaxed),
        PARK_PROF_ROUTES[PARK_ROUTE_DEL_DERIVED].load(Relaxed),
    );
}

/// Does object `o` currently carry an own data field named [`HOLDER_KEY`]?
/// Used to prove the transfer slot is gone after a park (and to drive the
/// last-resort removal below).
pub(super) fn transport_slot_present(interp: &Interpreter, o: ObjectRef) -> bool {
    let Ok(h) = heap_get(&interp.heap, o) else { return false };
    let Some(shape) = interp.heap.get_shape(h.shape_id) else { return false };
    crate::vm::ops_objects::cached_own_field_slot(&interp.heap, shape, HOLDER_KEY).is_some()
}

/// Remove the transfer slot by rebuilding the record's plain shape directly.
///
/// This is the *same descriptor* a successful `vm_del_prop` derives — the
/// record's shape without [`HOLDER_KEY`], named `shape-baseline-frame`, the
/// name the property path gives a deletion — built from the record's own live
/// shape, with the field dropped at its index. It is the park path's delete
/// (the property machinery runs only for exotic records and in the opt-out
/// arm), and it is also the last line of defence: the property delete is what
/// the handler has always relied on, and it left the transfer object — the
/// parked frame's whole register file — on the global record for good
/// (`Object.getOwnPropertyNames(globalThis)` reported `baseline-frame`, and a
/// `"baseline-frame" in globalThis` check answered `true`, for the rest of the
/// run), so the handler re-checks and calls this where the slot survived.
///
/// It is safe to be this direct because the field is the handler's own and the
/// removal is gated on **value identity** (`expect`): only a field that still
/// holds *this* park's transfer object is removed, so a record a guest rewrote
/// during the operation keeps whatever the guest installed there. Attribute
/// state is deliberately **not** consulted: `Object.seal|freeze(globalThis)`
/// executed inside a park makes the slot non-configurable (it is an own property
/// while the operation runs), and deferring to the real delete at that point is
/// exactly what used to strand the transfer object on the record and decline
/// every later park. The identity check is the strictly stronger guard — it
/// removes the handler's own transfer object and nothing else.
fn transport_force_remove(interp: &mut Interpreter, global: ObjectRef, expect: ObjectRef) -> bool {
    let (shape_id, nfields) = match heap_get(&interp.heap, global) {
        Ok(h) => (h.shape_id, h.fields.len()),
        Err(_) => return false,
    };
    let (idx, names, types, flags, elem_kind) = {
        let Some(s) = interp.heap.get_shape(shape_id) else { return false };
        let Some(idx) = s.field_names.iter().position(|k| k == HOLDER_KEY) else {
            return false;
        };
        if s.field_names.len() != nfields || idx >= nfields {
            return false;
        }
        let mut names = s.field_names.clone();
        let mut types = s.field_types.clone();
        names.remove(idx);
        if types.len() == s.field_names.len() {
            types.remove(idx);
        }
        if types.len() != names.len() {
            types = vec![crate::vm::helpers::dynamic_field_type(); names.len()];
        }
        (idx, names, types, s.flags, s.elem_kind)
    };
    // The name the engine's own delete would have produced for this record.
    let plain = interp.heap.create_shape(PLAIN_SHAPE_NAME.to_string(), names, types, flags, elem_kind);
    let Ok(h) = heap_get_mut(&mut interp.heap, global) else { return false };
    if h.shape_id != shape_id || h.fields.len() != nfields || idx >= h.fields.len() {
        return false;
    }
    // Identity, not just the (internal) name: only the transfer object this
    // park published is removed. A guest that replaced the field during the
    // operation keeps its value, so the record can never lose guest state.
    if !matches!(h.fields.get(idx), Some(Value::Object(o)) if o.0 == expect.0) {
        return false;
    }
    h.fields.remove(idx);
    h.shape_id = plain;
    true
}

thread_local! {
    /// The runtime handler's transfer shapes, keyed by
    /// `(heap owner, field count, has_env)`.
    ///
    /// A shape descriptor is immutable for the heap's lifetime and its id is
    /// unique inside one heap, so a hit can never be stale; a different heap
    /// carries a different owner id and misses. The cache is a pure function
    /// of immutable descriptors, so clearing it is always sound.
    static FRAME_SHAPES: RefCell<HashMap<(u64, usize, bool), u32>> =
        RefCell::new(HashMap::new());
}

/// Bound on the transfer-shape cache. A program can carry one shape per
/// distinct frame size; past this many the cache is dropped rather than grown.
const FRAME_SHAPE_CACHE_CAP: usize = 64;

/// The transfer shape for a parked frame's register object.
///
/// The shape is fully determined by the field count and whether the frame
/// carries a closure environment: the names are `"0".."n-1"` (plus a trailing
/// `baseline-env` slot), the field types are all dynamic, and the flags are
/// zero. Building it per operation instead — which is what this used to do —
/// allocated one `String` per register of the *whole* frame and hashed the
/// full name list for **every** operation the emitter does not inline, so the
/// per-operation cost grew with the frame size. Measured: a 513-statement
/// top-level function with a 5314-register frame paid ~0.2 s per runtime-handler
/// operation (`left-shift/S11.7.1_A4_T4` 7.2 s against 0.44 s,
/// `addition/bigint-arithmetic` past 40 s).
fn frame_shape_of(interp: &mut Interpreter, field_count: usize, has_env: bool) -> u32 {
    let key = (interp.heap.owner_id(), field_count, has_env);
    if let Some(id) = FRAME_SHAPES.with(|c| c.borrow().get(&key).copied()) {
        return id;
    }
    let mut names: Vec<String> = (0..field_count).map(|i| i.to_string()).collect();
    if has_env {
        if let Some(last) = names.last_mut() {
            *last = "baseline-env".to_string();
        }
    }
    // An ordinary-object shape (`shape+*`, no flags) is what the VM's own
    // own-data fast path answers for a plain-name key; a marker-shaped holder
    // would read back as `undefined` and the resumed operation would see an
    // empty frame.
    let id = interp.heap.create_shape(
        "shape+baseline-frame".into(),
        names,
        vec![crate::vm::helpers::dynamic_field_type(); field_count],
        0,
        crate::vm::helpers::object_elem_kind(),
    );
    FRAME_SHAPES.with(|c| {
        let mut m = c.borrow_mut();
        if m.len() >= FRAME_SHAPE_CACHE_CAP {
            m.clear();
        }
        m.insert(key, id);
    });
    id
}

// ---------------------------------------------------------------------------
// The transfer channel: a *shape-stable* own data field on the global record
// ---------------------------------------------------------------------------
//
// The synthetic resume body reaches its register transfer object through
// `GetGlobalEnv` + `GetPropConst(HOLDER_KEY)`, so the parked operation must be
// published as an own *data* property of the global record for the duration of
// the run — and only for that duration.
//
// The channel is **seal-proof by construction**, not by hiding the slot: the
// guest runs arbitrary code (a call, `Object.seal`, a Proxy trap, `eval`) while
// the slot is published, so the protocol assumes the guest can harden it. The
// two rules that make that harmless are
//
//  * the slot is removed **unconditionally**, gated only on value identity
//    (`transport_force_remove` / `transport_del_cached` take the park's own
//    holder and remove the field only while it still *is* that object), so
//    `Object.seal|freeze(globalThis)` inside a park — which snapshots the slot
//    and makes it non-configurable — can no longer make the delete fail; and
//  * publishing does not consult `[[Extensible]]` ([`transport_set_cached`]), so
//    a sealed / frozen / `preventExtensions`'d record still accepts the slot,
//    even though `vm_set_prop` would refuse to add a *property* to it.
//
// Before those two rules the channel poisoned itself: the seal ran inside a
// park, the delete refused, the record kept a stale transfer object (a whole
// register file) and every later park failed its identity read-back, so the
// whole body declined — a valid program refused on the default and hybrid tiers
// while `--tier=vm-only` answered correctly.
//
// The slot keeps the engine-internal name [`HOLDER_KEY`] (`«baseline-frame»`),
// which is what makes it invisible to a guest inspecting `globalThis` *from
// inside* a parked operation — an integrity query like
// `Object.isSealed(globalThis)` is itself a builtin call that parks, so a
// guest-visible slot would make `Object.seal(globalThis)` report back as
// `isSealed === false`. What the key must **not** do is name the record's own
// descriptor: `shape-` descriptors derived from it must stay in the family the
// guarded lanes admit, or every global-variable store loses its native lane
// (measured: +62 % parks on property churn). Hence the decoupling described at
// [`PLAIN_SHAPE_NAME`] — the field name is internal, every removal lands the
// record on `shape-baseline-frame`, and a learned pair is only kept when its
// plain half is that descriptor.
//
// Publishing it with the real property machinery (`vm_set_prop` +
// `vm_del_prop`) is a property *transition* on the largest ordinary object in
// the realm, and it costs the realm two shapes per parked operation:
//
//  * the add derives `record shape + HOLDER_KEY` and queues the record's
//    previous shape for reclamation — a whole-arena exclusivity pass
//    (`Heap::shape_has_other_user`, batched but still O(#objects)) once the
//    record's field list is long enough to be worth reclaiming;
//  * the delete rebuilds the record's plain descriptor from scratch — one
//    `String` clone, one full-name-list hash and one `Vec<Value>` memmove per
//    field of the record — and the `property_attrs` entry is re-keyed twice.
//
// Measured on the release binary (`JX_PARK_PROFILE=1`, a Proxy-backed read
// loop where the native lane cannot serve a single element read): a park cost
// 54 µs with the stock global record and 310 µs with 340 extra globals, i.e.
// the per-park cost grew with the *realm's* size, and a heap holding 20 000
// long-lived objects made it 2.8 ms — a parked operation that is 20-200× the
// cost of running the same operation on the VM (`--tier=vm-only`).
//
// The slot is always the record's **last** field: the add appends it and the
// delete removes it, so the pair of shapes the record moves between is a pure
// function of the record's current shape. That pair is learned once, from the
// *delete* (which hands back the exact plain descriptor the record returns to),
// and is then applied directly:
//
//   * in:  `fields.push(holder)` then `shape_id = slot shape`;
//   * out: `fields.pop()`       then `shape_id = plain shape`.
//
// The first park of a record shape derives both descriptors with
// `create_shape` (which dedups, so the same pair is reused for good) instead of
// asking `vm_set_prop`/`vm_del_prop` to transition the record, and from then on
// the park path creates no descriptor, re-keys no `property_attrs` key and asks
// the heap for **no** shape retirement — the shape the record abandons on the
// first park is queued once, and every later park moves inside the learned
// pair. That is what makes the parked-operation cost independent of the realm's
// size *and* of the heap's shape-retirement policy: `JX_SHAPE_RETIRE_IMMEDIATE`
// (one whole-arena exclusivity pass per property addition) and the batched
// queue cannot differ here, because there is no property addition to police.
//
// Learning from the delete rather than from the add is a soundness
// requirement, not a shortcut: `shape_transition_add` queues the shape it
// leaves for reclamation together with the record as its owner, and the
// batched pass that resolves that queue reclaims a candidate as soon as its
// owner is the last object carrying it. A pair learned from an add would hand
// the record back to a shape that is queued *with the record as owner*, and
// the pass would then empty the descriptor the record is sitting on — every
// global would disappear. The delete queues nothing, and a shape it produced is
// only left again through a real add when the channel declined (in which case
// the next delete learns a fresh pair), so a learned plain shape is never
// queued while the record carries it.
//
// Both descriptors are interned, immutable for the heap's lifetime, and their
// ids are unique inside it, so a learned pair can never name another heap's
// descriptor; every use re-validates the relation it was learned from (field
// count, trailing `HOLDER_KEY`, flags, element kind) and every use re-reads the
// live record, so a record whose shape is not the learned one (a guest added a
// global or rewrote/deleted the slot during the operation) falls back to the
// real property path. The `property_attrs` entry is still written and removed
// exactly as before, so a descriptor query inside the operation sees the same
// attributes, and the slot is genuinely *absent* afterwards — which the
// property path failed to achieve (it deleted from `interp.global_env`, which a
// parked operation's own `SetGlobalEnv` can replace, stranding the transfer
// object — the parked frame's whole register file — on the replaced record).
//
// `JX_PARK_SLOT_CACHE` selects the arm: `1` uses the learned pair, `0` keeps
// the real `vm_set_prop`/`vm_del_prop` path for an A/B on one binary.
thread_local! {
    /// Learned transfer-slot pairs, keyed by `(heap owner, record shape)`; each
    /// value is `(record shape, slot shape)`, where the slot shape is the
    /// record shape with [`HOLDER_KEY`] appended as its last field.
    static TRANSPORT_SHAPES: RefCell<HashMap<(u64, u32), (u32, u32)>> =
        RefCell::new(HashMap::new());
}

/// Bound on the learned-pair cache. A program has one record shape per
/// distinct set of globals (a `var` added between parks makes a new one), so
/// past this many the cache is dropped rather than grown.
const TRANSPORT_SHAPE_CAP: usize = 32;

/// The **admitted resting descriptor** of a global record: the shape the record
/// sits on between parks.
///
/// Deliberately *not* `format!("shape-{HOLDER_KEY}")`. The engine's own
/// `vm_del_prop` derives `shape-«baseline-frame»` for this key, and that name is
/// outside the family the guarded lanes admit (`Object`, `shape+*`,
/// `shape-baseline-frame`), so a record resting on it loses the global-variable
/// store lane for the rest of the run (measured: `vm_op_calls 14010 → 22686
/// (+62 %)` on a property-churn loop). Every removal therefore lands the record
/// here ([`transport_force_remove`], [`transport_del_cached`]'s learned pair and
/// [`canonicalize_plain_shape`] after a property-path delete), and a learned pair
/// is only ever kept when its plain half is this descriptor — so the channel's
/// cost cannot depend on which delete route ran.
///
/// The global-binding fast lane in `crate::vm::ops_calls` also recognises this
/// name as "the live global, its transfer slot has just been removed" and reads
/// the record's own fields through it.
const PLAIN_SHAPE_NAME: &str = "shape-baseline-frame";

/// Is the shape-stable transfer channel enabled?
///
/// On by default; `JX_PARK_SLOT_CACHE=0` restores the property path
/// (`vm_set_prop` + `vm_del_prop`) for an A/B on one binary.
fn transport_cache_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var_os("JX_PARK_SLOT_CACHE").as_deref(),
            Some(v) if v == std::ffi::OsStr::new("0")
        )
    })
}

/// The learned `(record shape, slot shape)` pair for a record whose own shape
/// is `record_shape`, if both descriptors are still live and still describe
/// the relation they were learned from.
fn learned_transport_pair(interp: &Interpreter, record_shape: u32) -> Option<(u32, u32)> {
    let owner = interp.heap.owner_id();
    let (plain, slot) = TRANSPORT_SHAPES.with(|c| {
        c.borrow().get(&(owner, record_shape)).copied()
    })?;
    if plain != record_shape || plain == slot {
        return None;
    }
    let plain_shape = interp.heap.get_shape(plain)?;
    let slot_shape = interp.heap.get_shape(slot)?;
    // The plain half must be the admitted resting descriptor
    // ([`PLAIN_SHAPE_NAME`]) — a pair whose plain shape is a delete-derived
    // `shape-…` name would move the record onto a descriptor the global-variable
    // lanes reject (see [`canonicalize_plain_shape`]).
    if plain_shape.name != PLAIN_SHAPE_NAME
        || slot_shape.flags != plain_shape.flags
        || slot_shape.elem_kind != plain_shape.elem_kind
        || slot_shape.field_names.len() != plain_shape.field_names.len() + 1
        || slot_shape.field_types.len() != slot_shape.field_names.len()
        || slot_shape.field_names.last().is_none_or(|k| k != HOLDER_KEY)
    {
        return None;
    }
    Some((plain, slot))
}

/// Record that `slot` is `plain` with a trailing [`HOLDER_KEY`] field.
fn learn_transport_pair(interp: &Interpreter, plain: u32, slot: u32) {
    if plain == slot || !transport_cache_on() {
        return;
    }
    let owner = interp.heap.owner_id();
    let related = match (interp.heap.get_shape(plain), interp.heap.get_shape(slot)) {
        (Some(p), Some(s)) => {
            // The plain half must be the *admitted* descriptor ([`PLAIN_SHAPE_NAME`]):
            // a pair whose plain shape is a delete-derived `shape-…` name would move
            // the record back onto a descriptor no lane admits, which is exactly the
            // 62 %-park regression [`canonicalize_plain_shape`] exists to prevent.
            p.name == PLAIN_SHAPE_NAME
                && s.field_names.len() == p.field_names.len() + 1
                && s.field_names.last().is_some_and(|k| k == HOLDER_KEY)
                && s.flags == p.flags
                && s.elem_kind == p.elem_kind
        }
        _ => false,
    };
    if !related {
        return;
    }
    TRANSPORT_SHAPES.with(|c| {
        let mut m = c.borrow_mut();
        if m.len() >= TRANSPORT_SHAPE_CAP {
            m.clear();
        }
        m.insert((owner, plain), (plain, slot));
    });
}

/// Would adding the transfer slot as an own data field differ from what the
/// property machinery would do?
///
/// `[[Set]]` on the record walks the prototype chain first: an accessor for the
/// key is *called* (guest code observes the write), and a Proxy anywhere on the
/// chain runs its traps (including `has`/`getOwnPropertyDescriptor` on the walk
/// itself). Both are answers only the VM can give, so the park keeps the
/// property path in that case. Anything else on the chain — `Object.prototype`,
/// another record, an array — answers no accessor and no trap, which is exactly
/// the state in which the property path adds an own data field.
///
/// Bounded: a chain deeper than this, or one whose header cannot be read, is
/// treated as "keep the property path".
fn transport_proto_needs_property_path(interp: &Interpreter, record: ObjectRef) -> bool {
    const MAX_HOPS: usize = 16;
    let mut cur = match heap_get(&interp.heap, record) {
        Ok(h) => crate::runtime::object::proto_of(h),
        Err(_) => return true,
    };
    for _ in 0..MAX_HOPS {
        let Some(proto) = cur else { return false };
        let Ok(ph) = heap_get(&interp.heap, proto) else { return true };
        if ph.flags & crate::runtime::object::PROXY_INSTANCE != 0 {
            return true;
        }
        let Some(shape) = interp.heap.get_shape(ph.shape_id) else { return true };
        if crate::vm::ops_objects::shape_has_accessor_marker(&interp.heap, shape, HOLDER_KEY) {
            return true;
        }
        cur = crate::runtime::object::proto_of(ph);
    }
    true
}

/// Move `record` onto [`PLAIN_SHAPE_NAME`] without changing its fields.
///
/// The record's resting descriptor decides whether the *global-variable* lanes
/// admit it at all: `is_ordinary_shape` (used by this file's store/load lanes)
/// admits `Object`, `shape+*` and [`PLAIN_SHAPE_NAME`], and the VM's own
/// `try_fast_ordinary_own_load_name` / `env_chain_probe` admit the same family.
/// The engine's own `vm_del_prop` names the descriptor it derives *after the
/// key*, which for [`HOLDER_KEY`] is `shape-«baseline-frame»` — outside that
/// family. A single fallback through the property delete would therefore leave
/// the record parked on an inadmissible descriptor for the rest of the run, and
/// from then on **every global-variable store** misses its native lane and parks
/// the frame (measured: `vm_op_calls 14010 → 22686 (+62 %)` on a
/// `o.tmp = i; delete o.tmp` churn loop). Every removal path therefore ends
/// here, so the channel's cost never depends on which delete route ran.
///
/// Returns `true` when the record is (or now is) on that descriptor.
fn canonicalize_plain_shape(interp: &mut Interpreter, record: ObjectRef) -> bool {
    let (shape_id, nfields) = match heap_get(&interp.heap, record) {
        Ok(h) => (h.shape_id, h.fields.len()),
        Err(_) => return false,
    };
    let (names, types, flags, elem_kind) = {
        let Some(s) = interp.heap.get_shape(shape_id) else { return false };
        if s.name == PLAIN_SHAPE_NAME {
            return true;
        }
        // A published transfer slot is not a resting state, and a shape whose
        // descriptor disagrees with the object is not one this may rewrite.
        if s.field_names.iter().any(|k| k == HOLDER_KEY) || s.field_names.len() != nfields {
            return false;
        }
        (s.field_names.clone(), s.field_types.clone(), s.flags, s.elem_kind)
    };
    let plain = interp.heap.create_shape(
        PLAIN_SHAPE_NAME.to_string(),
        names,
        types,
        flags,
        elem_kind,
    );
    let Ok(h) = heap_get_mut(&mut interp.heap, record) else { return false };
    if h.shape_id != shape_id || h.fields.len() != nfields {
        return false;
    }
    h.shape_id = plain;
    // The descriptor just abandoned is a delete-derived one no lane admits. It is
    // deliberately **not** queued for reclamation: retirement is a pure memory
    // optimisation (skipping it is always sound), and the delete that created this
    // descriptor could have deduped it with one another record carries — queueing
    // it with *this* record as owner would then be unsound.
    true
}

/// Publish `holder` in the global record's transfer slot.
///
/// Three routes, cheapest first, and the first two are taken for an ordinary
/// record:
///
///  * the record already carries the slot (a leftover from a park that declined
///    between publishing and deleting): overwrite the field in place, O(1), no
///    transition at all;
///  * a learned `(plain, slot)` pair for the record's current shape:
///    `fields.push` + `shape_id = slot`, O(1), no transition;
///  * otherwise derive the slot descriptor from the record's live shape
///    (`create_shape(record shape + HOLDER_KEY)`, which dedups) and move to it.
///    This is what `shape_transition_add` would build — same name, flags,
///    element kind and field list — except that the *retirement request* is not
///    part of the per-operation path: the shape the record leaves is queued
///    once, because the record never comes back to it (the delete derives a
///    fresh plain descriptor), and every later park moves between the learned
///    pair.
///
/// Returns `false` — never a wrong state — for a record whose shape is not an
/// ordinary one (a branded/exotic or dense-index shape: the port's shape names
/// carry their own meaning) or whose field count disagrees with its descriptor,
/// so the caller runs the real property add instead.
fn transport_set_cached(interp: &mut Interpreter, global: ObjectRef, holder: ObjectRef) -> bool {
    let (record_shape, nfields, other_flags) = match heap_get(&interp.heap, global) {
        Ok(h) => (
            h.shape_id,
            h.fields.len(),
            // Everything but the per-object NON_EXTENSIBLE bit (0x0001), which
            // is deliberately NOT part of this gate: see below.
            h.flags & 0xFFFE,
        ),
        Err(_) => return false,
    };
    // A sealed/frozen/preventExtensions'd record does **not** block this move.
    //
    // `vm_set_prop` refuses to *add a property* to a non-extensible record, and
    // the old version copied that rule — which is exactly how
    // `Object.seal(globalThis)` executed inside a parked operation turned into a
    // refused program: the seal ran while the transfer slot was published,
    // every later publish then hit this gate (and the property path behind it),
    // failed the identity read-back, and declined the whole body.
    //
    // The gate is not needed: `[[Extensible]]` governs *guest properties*, and
    // this slot is put back for the duration of one parked operation and removed
    // again by the handler — it is not something the guest adds or keeps. Without
    // this exemption a sealed / frozen / `preventExtensions`'d record could never
    // be parked on again (the property path behind it refuses the add), which is
    // how `Object.seal(globalThis)` used to turn a valid program into a refusal.
    // A genuine exotic record (Proxy, array, typed array, other per-object flags)
    // still keeps the property path.
    if other_flags != 0 {
        return false;
    }
    // A prototype accessor or a Proxy hop would have the property path call
    // guest code for this write; only the VM can answer that.
    if transport_proto_needs_property_path(interp, global) {
        return false;
    }
    // ---- route 1: a leftover slot, overwritten in place --------------------
    let leftover = {
        let Some(s) = interp.heap.get_shape(record_shape) else { return false };
        crate::vm::ops_objects::cached_own_field_slot(&interp.heap, s, HOLDER_KEY)
    };
    if let Some(idx) = leftover {
        let Ok(h) = heap_get_mut(&mut interp.heap, global) else { return false };
        if h.shape_id != record_shape {
            return false;
        }
        match h.fields.get_mut(idx) {
            Some(v) => {
                *v = Value::Object(holder);
                return true;
            }
            None => return false,
        }
    }
    // ---- route 2: a learned shape pair -------------------------------------
    if let Some((plain, slot)) = learned_transport_pair(interp, record_shape) {
        let fields_want = {
            let Some(ps) = interp.heap.get_shape(plain) else { return false };
            if nfields != ps.field_names.len() {
                return false;
            }
            nfields
        };
        let Ok(h) = heap_get_mut(&mut interp.heap, global) else { return false };
        if h.fields.len() != fields_want || h.shape_id != plain {
            return false;
        }
        h.fields.push(Value::Object(holder));
        h.shape_id = slot;
        park_prof_route(PARK_ROUTE_SET_LEARNED);
        return true;
    }
    // ---- route 3: derive the slot descriptor from the live record ----------
    let (names, types, flags, elem_kind, queue_abandoned) = {
        let Some(s) = interp.heap.get_shape(record_shape) else { return false };
        // A dense index record keeps its keys implicit (`field_names` empty) and
        // a branded/exotic shape's name carries meaning the add path preserves;
        // both are real property-path states, so leave them to the VM.
        if s.field_names.len() != nfields || nfields == 0 {
            return false;
        }
        if matches!(
            s.name.as_str(),
            "Class"
                | "Arguments"
                | "Generator"
                | "AsyncGenerator"
                | "Promise"
                | "WeakRef"
                | "FinalizationRegistry"
                | "NumberObj"
                | "StringObj"
                | "BooleanObj"
                | "BigIntObj"
                | "SymbolObj"
        ) {
            return false;
        }
        let mut names = s.field_names.clone();
        let mut types = s.field_types.clone();
        names.push(HOLDER_KEY.to_string());
        if types.len() + 1 == names.len() {
            types.push(crate::vm::helpers::dynamic_field_type());
        }
        if types.len() != names.len() {
            types = vec![crate::vm::helpers::dynamic_field_type(); names.len()];
        }
        // Queueing the descriptor the record abandons is what keeps a program
        // that grows its realm one global at a time from retaining O(N²) field
        // storage. It is only sound to queue the shape the record is *leaving*
        // when the delete cannot hand the record back to it — and the delete
        // derives a descriptor named [`PLAIN_SHAPE_NAME`] (the same name this
        // add derives, so the pair dedups to one id), so a record already
        // sitting on that name must not be queued (the derivation would dedup
        // straight back to it and a later exclusivity pass could empty the
        // descriptor the record is on).
        (names, types, s.flags, s.elem_kind, s.name != PLAIN_SHAPE_NAME)
    };
    let slot = interp.heap.create_shape(
        format!("shape+{HOLDER_KEY}"),
        names,
        types,
        flags,
        elem_kind,
    );
    {
        let Ok(h) = heap_get_mut(&mut interp.heap, global) else { return false };
        if h.shape_id != record_shape || h.fields.len() != nfields {
            return false;
        }
        h.fields.push(Value::Object(holder));
        h.shape_id = slot;
    }
    // Queue the abandoned descriptor once per record shape (never per park) —
    // retirement is a pure memory optimisation, so skipping it where the
    // delete could hand the shape back is always sound.
    if queue_abandoned {
        interp.heap.request_shape_retire(record_shape, global);
    }
    park_prof_route(PARK_ROUTE_SET_DERIVED);
    true
}

/// Remove the transfer slot again by moving the record back to its plain shape.
/// Returns `false` when the record is not (or no longer) in the learned slot
/// state — a guest that rewrote the slot, added a global, or deleted the
/// property during the operation — so the caller runs the real delete.
fn transport_del_cached(interp: &mut Interpreter, global: ObjectRef, expect: ObjectRef) -> bool {
    let (record_shape, nfields) = match heap_get(&interp.heap, global) {
        Ok(h) => (h.shape_id, h.fields.len()),
        Err(_) => return false,
    };
    let owner = interp.heap.owner_id();
    // Reverse lookup by slot shape: the learned pair whose slot shape is the
    // record's current shape.
    let Some((plain, slot)) = TRANSPORT_SHAPES.with(|c| {
        c.borrow()
            .iter()
            .find(|((o, _), (_, s))| *o == owner && *s == record_shape)
            .map(|(_, v)| *v)
    }) else {
        return false;
    };
    if slot != record_shape {
        return false;
    }
    // The cache is a hint, never a fact: re-validate the pair it names.
    if learned_transport_pair(interp, plain) != Some((plain, slot)) {
        return false;
    }
    match (interp.heap.get_shape(slot), interp.heap.get_shape(plain)) {
        // The plain half must be the *admitted* resting descriptor: moving the
        // record onto a delete-derived `shape-…` name would cost every later
        // global-variable store its native lane (see
        // [`canonicalize_plain_shape`]), so such a pair is treated as a miss and
        // the derived removal (which always lands on `PLAIN_SHAPE_NAME`) runs.
        (Some(s), Some(p)) if s.field_names.len() == nfields && nfields > 0
            && p.name == PLAIN_SHAPE_NAME => {}
        _ => return false,
    }
    // The slot's recorded attributes are deliberately not consulted: the value
    // identity below is the guard that matters (only *this* park's transfer
    // object is removed). `Object.seal` / `freeze` / `preventExtensions` run
    // inside a park make the slot non-configurable — and `freeze` non-writable —
    // and deferring to the real delete there is what used to strand the transfer
    // object on the record.
    let Ok(h) = heap_get_mut(&mut interp.heap, global) else { return false };
    if h.shape_id != slot || h.fields.len() != nfields {
        return false;
    }
    if !matches!(h.fields.last(), Some(Value::Object(o)) if o.0 == expect.0) {
        return false;
    }
    h.fields.pop();
    h.shape_id = plain;
    true
}
/// `jx_bl_vm_op(ctx, pc)` — the shared runtime handler.
///
/// Executes exactly the one bytecode operation at `pc` on the JX-VM, with
/// the frame's exact register state, and writes its result back into the
/// same register. The native frames are parked (and pinned, so a moving
/// collection cannot invalidate a register), the operation runs as the
/// module's entry function — which gives it the VM's full call, coercion,
/// accessor and exception machinery — and the frames are restored
/// afterwards. Nothing is replayed from function entry.
unsafe extern "C" fn jx_bl_vm_op(ctx: *mut NativeCtx, pc: u64) -> i64 {
    let ctx = &mut *ctx;
    vm_op_inner(ctx, Pc::from_u64(pc))
}

pub(super) unsafe fn vm_op_inner(ctx: &mut NativeCtx, pc: Pc) -> i64 {
    // Every VM-operation execution is counted here, whichever entry path
    // reached it (the emitter's `emit_vm_op`, or a guarded lane's decline
    // inside `jx_bl_op`/`jx_bl_call`): the counter means "the VM ran a
    // bytecode operation for this activation", not "one particular call
    // site fired".
    bump(&C_VM_OP_CALLS);
    // Runtime admission: charge this park to the body that paid it and latch a
    // body off to the JX-VM once its parks are a real fraction of its calls
    // (`CompiledUnit::note_park`). No borrow of the unit is live here yet — the
    // first one is taken far below — so the shared reborrow cannot alias.
    {
        let fid = (*ctx.frame).func as usize;
        (&*ctx.unit).note_park(fid);
    }
    // ---- bottom-frame tail handoff --------------------------------------
    // A single-activation program (a `<main>` body, the shape every measured
    // park-dominated workload has: `native_calls=1`) pays one park per
    // delegated operation for its whole run. Once those parks are a measured
    // fraction of the work, the JX-VM runs the *rest* of that frame — one
    // handoff instead of N parks, and, because the Tier-1 frame is the VM's own
    // frame, at exactly the VM's own cost from there on.
    if let Some(status) = tail_handoff(ctx, pc) {
        return status;
    }
    // Diagnostic phase clock (see `PARK_PROF_*`): `None` — a single
    // predictable test per lap — unless `JX_PARK_PROFILE=1`.
    let prof_start = if park_prof_on() {
        PARK_PROF_PARKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(std::time::Instant::now())
    } else {
        None
    };
    let mut prof_mark = prof_start;
    let interp = &mut *ctx.interp;
    let module = &*ctx.module;
    let Some(func) = module.functions.get((*ctx.frame).func as usize) else {
        return ST_DECLINE;
    };
    let Some(instr) = func.instr_at(pc) else {
        return ST_DECLINE;
    };
    // The iterator-close protocol is the one VM op whose behaviour depends on
    // the frame's *suspended completion*: the interpreter reads its own
    // `pending_stack`, and Tier-1 keeps the same information in
    // `unit.pending_native`. Reproduce the VM's rule here, where every
    // runtime-handler path converges (the emitter's `emit_vm_op`, a guarded
    // lane's decline, and the call helper's fallback all reach
    // `vm_op_inner`).
    //
    // Without it a `break` out of a `for-of` closed the iterator **twice**:
    // the lowerer's break site (`close_b`) closes on its way out, and the
    // finally-shaped abrupt-completion handler (`close_hb`) is entered first
    // with the break suspended there. The VM skips that copy; a native
    // activation ran it, so a guest `return` method saw two calls.
    //
    // The VM's rule, reproduced exactly:
    //  * a suspended `break`/`continue` skips the close (the loop's own break
    //    site closes explicitly), and
    //  * a suspended `throw` closes with `throwing = true`, so a close error
    //    can never replace the exception already in flight.
    if let Instr::IteratorClose { throwing, .. } = instr {
        pending_sync(ctx);
        let kind = (*ctx.unit)
            .pending_native
            .borrow()
            .last()
            .map(|p| p.kind)
            .unwrap_or(NP_NONE);
        match kind {
            NP_BREAK | NP_CONTINUE => return ST_OK,
            NP_THROW => {
                if !ctx.set_reg(*throwing, Value::Bool(true)) {
                    return ST_DECLINE;
                }
            }
            _ => {}
        }
    }
    let dst = instruction_dst(instr);

    // ---- `[[SourceText]]` probe (`JX_BL_SRC_PROBE=1`, diagnostic) --------
    if baseline_debug_enabled() && src_probe_enabled() {
        src_probe(interp, module, pc, instr);
    }

    // ---- park the native frames -----------------------------------------
    let mut frames = std::mem::take(&mut interp.frames);
    if frames.is_empty() {
        interp.frames = frames;
        return ST_DECLINE;
    }

    // ---- fail closed on the frame states this walker cannot enumerate -----
    // `collect_value_slots` below walks the *plain* value slots of a frame.
    // Five frame fields hold `Value`s it does not walk: `pending_iter_proto`,
    // `pending_collection`, `pending_reflect` and `ret_promise` (each owns a
    // live continuation built out of guest values) and `new_target_override`.
    // The last one is a plain `Option<Value>` and is walked; the other four
    // are nested state machines whose value sets live next to
    // `Frame::remap_refs` — enumerating them here would duplicate that map,
    // and a duplicate that drifts is exactly how a live object becomes dead
    // (a missed pin is a use-after-free, a missed remap a stale index).
    //
    // So a frame carrying one of them does not park: the activation declines
    // and the verified bytecode answers, which is the correctness floor.
    // Every one of these states is a suspended continuation, and a suspended
    // continuation has never been the park's fast path.
    let mut unwalked_continuation = false;
    for f in frames.iter() {
        if f.pending_iter_proto.is_some()
            || !f.pending_collection.is_empty()
            || !f.pending_reflect.is_empty()
            || f.ret_promise.is_some()
        {
            unwalked_continuation = true;
            break;
        }
    }
    if unwalked_continuation {
        bl_trace!("DBG decline: a parked frame carries an unwalked continuation state");
        interp.frames = frames;
        return ST_DECLINE;
    }

    // ---- pin every object the parked frames hold --------------------------
    // A collection during the resumed operation may move objects; a pin is
    // a strong root in the same heap, and `resolve_root` re-reads the
    // object's current index afterwards.
    //
    // The pin is taken per *reference*, not per slot shape: a slot holding a
    // `Value::Object` and a slot holding `BuiltinMethod { receiver: Box::new(
    // Value::Object(..)) }` both carry one heap reference, and pinning only
    // the first (as this walker used to) left the receiver of a bound method
    // neither kept alive nor followed across a compaction. `Heap::pin_value_into`
    // walks whatever variant carries the reference (`Value::visit_object_refs`
    // is the one definition of that set), and `Heap::follow_value_pins`
    // rewrites it in place — through the `Box`, so the bound method stays a
    // bound method and only its receiver moves.
    let mut slots: Vec<*mut Value> = Vec::new();
    for f in frames.iter_mut() {
        collect_value_slots(f, &mut slots);
    }
    let mut pin_roots: Vec<CanonicalRoot> = Vec::new();
    let mut pins: Vec<(*mut Value, std::ops::Range<usize>)> = Vec::new();
    for s in slots {
        // SAFETY: `s` points at a `Value` owned by `frames`, which is parked
        // in this scope; nothing else can move or drop those vectors until the
        // frames are restored below.
        let v = unsafe { &*s };
        match interp.heap.pin_value_into(v, &mut pin_roots) {
            Some(range) => pins.push((s, range)),
            None => {
                // A slot carrying a reference this heap cannot pin (it already
                // names a dead slot) means the frame cannot be kept consistent
                // across a collection. Never run the operation against a value
                // that may go stale: decline, and the bytecode answers.
                for root in pin_roots.drain(..) {
                    interp.heap.release_root(root);
                }
                interp.frames = frames;
                return ST_DECLINE;
            }
        }
    }
    park_prof_lap(PARK_PHASE_PARK, &mut prof_mark);

    // ---- build the transfer object and run the operation ------------------
    // One bounded/aggregated decision per park (see [`park_trace_this_park`]):
    // a park-dominated program prints a handful of parks and a rate-limited
    // sample carrying the running total, instead of ~7 KB of stderr per park.
    let park_trace = park_trace_this_park();
    let outcome = (|| -> Result<(Result<Value, String>, Option<Value>), String> {
        // The frame this operation belongs to, read once: its register count
        // and its environment decide the transfer object's shape. The borrow
        // is dropped before the transfer object is filled (the fill writes the
        // frame's own value slots through the pins).
        let (n, env_val) = {
            let top = frames.last().ok_or("Tier-1: no frame to resume")?;
            (top.regs.len(), top.env.clone())
        };
        // The transfer object's environment slot and the `PushEnv` the
        // synthetic body emits to restore it must come from **one** frame.
        //
        // They used to be derived separately: `has_env` was read from
        // `(*ctx.frame)` *before* the frames were parked, while the value came
        // from `frames.last()`. When those two ever named different frames the
        // slot was left `Undefined` (the write is guarded by
        // `(has_env, &env_val)`, which a mismatch never satisfies) while the
        // synthetic body still pushed it, so the resumed operation died with
        // `push_env: env must be an object, got Undefined` — a hard error, not
        // a decline. Measured on eight regression-list tests whose shape is a
        // `try`/`catch` function resumed after its catch while the callee runs
        // a direct `eval` (`statements/function/13.0-7-s` and siblings).
        //
        // Deriving both from the parked top frame makes the invariant
        // "`has_env` ⇒ the slot holds a value" hold by construction, and the
        // slot is additionally required to hold an *object*: a frame
        // environment is an object whenever it is present (the VM's own
        // `PushEnv` refuses anything else), so a non-object slot restores no
        // environment, exactly like a frame that has none.
        let mut has_env = matches!(&env_val, Some(Value::Object(_)));
        let field_count = if has_env { n + 1 } else { n };
        // The holder must be an ORDINARY object (shape `shape+*`, no flags):
        // the VM's `GetProp` fast path assumes the own-data lane already ran
        // for any other receiver, so a marker-shaped holder would read back
        // as `undefined` and the resumed operation would see an empty frame.
        //
        // The shape is *cached* (see `CompiledUnit::frame_shape`): it is fully
        // determined by the field count and the trailing `baseline-env` slot,
        // and it is immutable for the heap's lifetime, so rebuilding it per
        // operation only bought one `String` allocation per register of the
        // whole frame plus a full name-list hash — a per-operation cost that
        // grew with the frame size and made `left-shift/S11.7.1_A4_T4` (7.2 s
        // against 0.44 s) and `addition/bigint-arithmetic` (>40 s against
        // 0.13 s) time out.
        let shape = frame_shape_of(interp, field_count, has_env);
        // A cached shape id is only meaningful for the heap that interned it.
        // Verify the descriptor before a transfer object is read back through
        // it — one shape lookup on a path that is already a full VM re-entry —
        // and rebuild without the cache if it does not describe this transfer
        // object, so a resumed operation can never read its registers (or its
        // environment slot) through a shape that does not name them.
        let faithful = interp.heap.get_shape(shape).is_some_and(|s| {
            s.field_names.len() == field_count
                && (!has_env || s.field_names.get(n).is_some_and(|k| k == "baseline-env"))
        });
        let shape = if faithful {
            shape
        } else {
            FRAME_SHAPES.with(|c| c.borrow_mut().clear());
            frame_shape_of(interp, field_count, has_env)
        };
        if park_trace {
            let names = interp.heap.get_shape(shape).map(|s| s.field_names.len());
            let (is_top, ctx_some, ctx_obj) = frames.last().map_or((false, false, false), |t| {
                let ctx_env = &(*ctx.frame).env;
                (
                    std::ptr::eq(t as *const Frame, ctx.frame as *const Frame),
                    ctx_env.is_some(),
                    matches!(ctx_env, Some(Value::Object(_))),
                )
            });
            bl_trace!(
                "DBG transfer parks={} pc={pc:?} n={n} has_env={has_env} \
                 frame_is_top={is_top} ctx_env_some={ctx_some} ctx_env_obj={ctx_obj} \
                 shape={shape} names={names:?}",
                C_VM_OP_CALLS.value()
            );
        }
        let holder = interp.heap.try_allocate(shape, field_count)?;
        // The allocation above can collect, and a moving collection relocates
        // every object. The parked frames' value slots are pinned but are only
        // rewritten by the write-back at the end of this operation, so
        // re-resolve them **now**: the transfer object must never carry a
        // pre-collection object index, which would hand the resumed operation
        // another object's identity (or a released slot) — a wrong answer, not
        // a decline.
        //
        // The write-back rewrites each slot's *reference*, whichever variant
        // carries it, so a bound method keeps its method name and moves only
        // its receiver. It must never rebuild the slot as `Value::Object`:
        // doing that to a `BuiltinMethod` slot would replace a callable with
        // its receiver.
        for (slot, range) in pins.iter() {
            // SAFETY: `slot` points at a live `Value` inside a parked frame.
            let v = unsafe { &mut **slot };
            if !interp.heap.follow_value_pins(v, &pin_roots[range.clone()]) {
                return Err(
                    "Tier-1: a parked frame value did not survive the transfer-object allocation"
                        .into(),
                );
            }
        }
        {
            let h = heap_get_mut(&mut interp.heap, holder)?;
            // `try_allocate` already filled every field with `Undefined`
            // (`fill_undefined_fields`), so a register that holds `Undefined`
            // needs no transfer: the field is byte-identical. Skipping it
            // saves one `Value` clone and store per unused register on every
            // park. Every other value is cloned exactly as before — the
            // transfer object must own its own copy of each live register.
            for (i, v) in frames.last().ok_or("Tier-1: no frame to resume")?.regs.iter().enumerate() {
                if i < h.fields.len() && !matches!(v, Value::Undefined) {
                    h.fields[i] = v.clone();
                }
            }
            // `has_env` is derived from this same frame's environment, so the
            // slot is written whenever the synthetic body will push it; the
            // value is re-read after the re-resolve pass so it cannot be a
            // pre-collection index either.
            if has_env {
                if let Some(Value::Object(e)) =
                    frames.last().ok_or("Tier-1: no frame to resume")?.env.as_ref()
                {
                    if n < h.fields.len() {
                        h.fields[n] = Value::Object(*e);
                    }
                }
            }
        }
        park_prof_lap(PARK_PHASE_ALLOC, &mut prof_mark);
        // The environment slot must hold the object the synthetic body will
        // push. If it does not — a shape that does not name the slot, a heap
        // that refused the write — the restore is dropped instead of emitted:
        // the operation then runs with no frame environment, exactly like a
        // frame that has none, rather than dying in `push_env` with
        // "env must be an object, got Undefined".
        if has_env {
            let slot_holds_env = heap_get(&interp.heap, holder).ok().is_some_and(|h| {
                interp
                    .heap
                    .get_shape(h.shape_id)
                    .and_then(|s| {
                        crate::vm::ops_objects::cached_own_field_slot(&interp.heap, s, "baseline-env")
                    })
                    .and_then(|i| h.fields.get(i))
                    .is_some_and(|v| matches!(v, Value::Object(_)))
            });
            if !slot_holds_env {
                has_env = false;
            }
        }
        // The global environment is the channel the synthetic body reads the
        // transfer object through (`GetGlobalEnv` + `GetPropConst`).
        let genv = interp
            .global_env
            .clone()
            .ok_or_else(|| {
                if baseline_debug_enabled() {
                    bl_trace!(
                        "DBG no-genv: pc={pc:?} frames={} func={}",
                        interp.frames.len(),
                        (*ctx.frame).func
                    );
                }
                "Tier-1: no global environment for the runtime handler".to_string()
            })?;
        let genv_ref = match &genv {
            Value::Object(o) => *o,
            _ => return Err("Tier-1: global environment is not an object".into()),
        };
        if prof_mark.is_some() {
            PARK_PROF_REACHED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        // ---- publish the transfer object ----------------------------------
        // The transfer slot is the record's last own data field for exactly the
        // duration of the operation. The shape-stable channel moves the record
        // between the two shapes that transition already uses (see
        // [`transport_set_cached`]); anything it cannot prove — an unlearned
        // record shape, a record whose field count does not match it — takes
        // the real property path.
        //
        // The pair of shapes is learned from the *delete* only, never from the
        // add: `shape_transition_add` queues the shape it leaves for
        // reclamation (`request_shape_retire`), and the batched pass that
        // resolves the queue reclaims a queued shape as soon as its recorded
        // owner is the one object still carrying it. A pair learned from an add
        // would therefore hand the record back to a shape that is queued for
        // reclamation *with the record itself as the owner* — the pass would
        // then empty the descriptor the record is sitting on and every global
        // would disappear. The delete queues nothing, and a shape it produced
        // is only ever left again through a real add when the channel declined
        // (in which case the next delete learns a fresh pair), so a learned
        // pair's plain shape is never queued while the record carries it.
        // With the channel on (the default) the direct move is the publish. With
        // it off (`JX_PARK_SLOT_CACHE=0`, an A/B arm) the historical property
        // path is used — but a sealed / frozen / `preventExtensions`'d record
        // cannot take a new own property at all (`vm_set_prop` refuses), and
        // correctness must never depend on which cost arm is selected, so that
        // case falls through to the direct move as well: the handler's transfer
        // field is re-created for the duration of one operation, not grown by the
        // program, so `[[Extensible]]` does not govern it (see
        // [`transport_set_cached`]). Only a record the direct move also cannot
        // describe declines, and it declines *here* — before any guest code runs
        // and before anything is published.
        let placed = transport_cache_on() && transport_set_cached(interp, genv_ref, holder);
        if !placed {
            let extensible = heap_get(&interp.heap, genv_ref)
                .map(crate::runtime::object::is_extensible)
                .unwrap_or(false);
            if extensible {
                interp.vm_set_prop(
                    genv.clone(),
                    Value::String(HOLDER_KEY.into()),
                    Value::Object(holder),
                )?;
            } else if !transport_set_cached(interp, genv_ref, holder) {
                return Err(
                    "Tier-1: the global record cannot carry the runtime-handler transfer slot"
                        .into(),
                );
            }
        }
        // The transfer slot must be WRITABLE, non-enumerable and configurable.
        //
        // The attrs tuple is `(writable, enumerable, configurable)` and this
        // used to be `(false, true, true)` — non-writable. The slot is removed
        // again at the end of the operation, but *any* early return between the
        // set and the delete (a resume-module build or verification failure, a
        // failed allocation) skips the delete, and a leftover non-writable
        // property then makes every later `vm_set_prop` a silent no-op (ES
        // sloppy assignment to a read-only property). The synthetic body would
        // then read a **previous** operation's transfer object — another
        // frame's registers, through a shape that need not even have the
        // `baseline-env` slot. That is exactly how
        // `push_env: env must be an object, got Undefined` was reached, and it
        // is a wrong-answer class rather than a refusal. Writable means a
        // leftover is always overwritten; the read-back below turns any
        // residual mismatch into a clean decline instead of a wrong answer.
        interp.property_attrs.insert(
            (genv_ref.0, HOLDER_KEY.to_string()),
            (true, false, true),
        );
        park_prof_lap(PARK_PHASE_ADD, &mut prof_mark);
        // Prove the slot holds *this* holder before the operation runs: the
        // synthetic body reaches the transfer object only through this field, so
        // a slot that does not name it must never be allowed to answer for it
        // (that would hand the resumed operation another frame's registers — a
        // wrong answer). This reads the same own data slot the synthetic body's
        // `GetPropConst` reads.
        let slot_ok = 'slot: {
            let Ok(h) = heap_get(&interp.heap, genv_ref) else {
                break 'slot false;
            };
            let Some(shape) = interp.heap.get_shape(h.shape_id) else {
                break 'slot false;
            };
            let Some(idx) = crate::vm::ops_objects::cached_own_field_slot(
                &interp.heap,
                shape,
                HOLDER_KEY,
            ) else {
                break 'slot false;
            };
            matches!(h.fields.get(idx), Some(Value::Object(o)) if o.0 == holder.0)
        };
        if !slot_ok {
            // Never leave the record poisoned. The only way this can fail is a
            // record the channel could not describe (so it took the property
            // path and something there did not land). Removing a slot that still
            // holds *this* park's transfer object is unconditional — the field
            // is engine-internal and the identity is proven — so a mismatch can
            // never strand a whole register file on the global record and make
            // every later park fail the same way.
            if transport_force_remove(interp, genv_ref, holder) {
                TRANSPORT_SHAPES.with(|c| c.borrow_mut().clear());
            }
            return Err("Tier-1: the runtime-handler transfer slot is not the transfer object".into());
        }
        park_prof_lap(PARK_PHASE_SLOT, &mut prof_mark);
        // The synthetic body runs as the module's entry function, so the VM's
        // own dispatch — calls, coercions, accessors, exceptions — applies.
        //
        // This is the per-park block that made a debug run unusable: it renders
        // the whole register file (`{v:?}` prints guest strings verbatim), so
        // `bench/strings.js` wrote ~7 KB per park. `park_trace` is the bounded
        // form (first few parks, then one sample per 65 536 — see
        // [`park_trace_this_park`]); `JX_BL_DEBUG_PARKS=1` restores every park.
        if park_trace {
            let top = frames.last().unwrap();
            bl_trace!(
                "DBG re-entry parks={} pc={pc:?} func={} n={} reg1={:?} reg0={:?}",
                C_VM_OP_CALLS.value(),
                top.func,
                top.regs.len(),
                top.regs.get(1),
                top.regs.first()
            );
            bl_trace!("DBG re-entry instr={instr:?}");
            if top.regs.len() <= 48 {
                let dump: Vec<String> = top
                    .regs
                    .iter()
                    .enumerate()
                    .map(|(i, v)| format!("{i}={v:?}"))
                    .collect();
                bl_trace!("DBG re-entry regs {}", dump.join(" "));
            }
            let h = heap_get(&interp.heap, holder).ok();
            if let Some(h) = h {
                let env_slot = interp.heap.get_shape(h.shape_id).and_then(|s| {
                    crate::vm::ops_objects::cached_own_field_slot(&interp.heap, s, "baseline-env")
                });
                let env_kind = env_slot.and_then(|i| h.fields.get(i)).map(|v| match v {
                    Value::Object(_) => "object",
                    Value::Undefined => "undefined",
                    Value::Null => "null",
                    _ => "other",
                });
                bl_trace!(
                    "DBG holder fields={} shape={:?} env_slot={env_slot:?} env_kind={env_kind:?} first3={:?}",
                    h.fields.len(),
                    h.shape_id,
                    h.fields.iter().take(3).collect::<Vec<_>>()
                );
            }
        }
        // ---- pin the transfer objects across the sub-run ---------------------
        // `run_baseline_operation` may **compact** the heap
        // (`Heap::compact_live`, one per collection at this container's default
        // budget — measured: `JX-GC: … arena 4096->106 compacted=1`). A
        // compaction renumbers *every* live object and remaps every strong
        // root, so an `ObjectRef` taken before the run names a different
        // object afterwards — or, when the arena shrank below that index, no
        // object at all.
        //
        // The transfer object and the record that carries it are exactly such
        // locals, and the marker the synthetic catch-all handler writes for a
        // thrown operation lives *on the transfer object*. With a stale index
        // that marker is unreadable, the operation is taken for a completed
        // one, and a `Throw` — an op with no `dst` — answers ST_OK: the
        // exception is dropped and the activation runs the **next**
        // instruction. Measured before this pin (8-line reproducer, no
        // strings, no user allocation): `nthrow=4000 caught=3999` and the
        // losing call returned `f(i)`'s value — a wrong answer, not a
        // refusal, and exactly one per compaction.
        //
        // A pin is a strong root the relocation remaps (it rewrites every
        // `canonical_roots` target through the same index map as the object
        // graph), so `resolve_root` after the run hands back the current
        // index. The parked frames' value slots already use that mechanism
        // (`pins`, below); these two objects are not in a frame, so they need
        // pins of their own.
        let unit = &mut *ctx.unit;
        let __t_resume = std::time::Instant::now();
        let merged = unit.resume_module(func, pc, has_env)?;
        let holder_pin = interp.heap.pin_root(holder);
        let genv_pin = interp.heap.pin_root(genv_ref);
        let __dt_resume = __t_resume.elapsed();
        park_prof_lap(PARK_PHASE_RESUME, &mut prof_mark);
        let saved_printed = interp.printed;
        let saved_module = interp.module.take();
        let __t_run = std::time::Instant::now();
        let ran = interp.run_baseline_operation(&merged);
        let __dt_run = __t_run.elapsed();
        park_prof_lap(PARK_PHASE_RUN, &mut prof_mark);
        // ---- follow the pins across the sub-run -----------------------------
        // The operation may have compacted the heap (see where these are
        // pinned): re-derive the transfer object and its record from their
        // pins so every use below — the thrown marker, both delete targets,
        // the `property_attrs` row — names the *current* index. A stale
        // transfer object is a swallowed exception (the marker cannot be read
        // back, and a `Throw` has no `dst` to fall back on) and a stale record
        // strands the internal slot on whatever now owns that index.
        let (holder_now, genv_pinned_now) = match (
            pinned_object(interp, holder_pin),
            pinned_object(interp, genv_pin),
        ) {
            (Some(h), Some(g)) => (h, g),
            // Unreachable by construction: a pin is a strong root and the
            // relocation remaps it (a collection that cannot remap one fails
            // closed and does not compact at all). If it is ever reached, the
            // activation declines — the correctness floor — rather than
            // guessing an object index. A guess here IS a wrong answer.
            _ => {
                for pin in [holder_pin, genv_pin].into_iter().flatten() {
                    interp.heap.release_root(pin);
                }
                return Err(
                    "Tier-1: the runtime-handler transfer objects did not survive the operation"
                        .into(),
                );
            }
        };
        let holder = holder_now;
        let genv_ref = genv_pinned_now;
        if prof_mark.is_some() {
            // Did the parked operation replace the realm's global record? The
            // handler deletes its transfer slot from `interp.global_env`
            // *after* the operation, so a replacement would strand the slot on
            // the record it actually wrote.
            let swapped = !matches!(&interp.global_env, Some(Value::Object(g)) if g.0 == genv_ref.0);
            if swapped {
                PARK_PROF_GENV_CHANGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if park_trace {
            bl_trace!(
                "DBG op-cost parks={} n={n} resume={:?} run={:?}",
                C_VM_OP_CALLS.value(),
                __dt_resume,
                __dt_run
            );
        }
        // `run` installs the merged arena; keep it only when the operation
        // itself grew it (a dynamic `eval`), otherwise restore the original.
        let grew = interp
            .module
            .as_ref()
            .map(|m| m.functions.len() > merged.function_count())
            .unwrap_or(false);
        if !grew {
            interp.module = saved_module;
        } else {
            // The VM merged runtime-compiled functions (a dynamic `eval` or
            // the `Function` constructor) into its arena, so the arena the
            // runtime handler must build its resume module from has grown.
            //
            // `self.module` is NOT replaced: it is the module the emitted
            // code was lowered from, every `NativeCtx::module` on the native
            // stack points at it, and `func_index_of` identifies a function by
            // pointer identity *within* it. Repointing it (as this used to do)
            // made `func_index_of` miss for every subsequent operation, so
            // `resume_module` keyed its cache on `(u32::MAX, packed_pc)` — two
            // different functions at the same PC then shared one synthetic
            // body and executed each other's instruction with their own
            // registers. That is a wrong answer, measured on
            // `for-of/typedarray-backed-by-resizable-buffer-shrink-*`
            // (`TypeError: Int(0) is not a function`) after the test's
            // `new Function` subclass helper had grown the arena.
            //
            // The grown arena is tracked separately as `self.arena`, which is
            // what the resume modules are built from, so a closure the guest
            // created at runtime still resolves. Function ids below the
            // compiled prefix are identical in both modules, so a native
            // frame's own instruction lookup is unaffected.
            drop(saved_module);
            let grown = Rc::clone(interp.module.as_ref().unwrap());
            unit.resume_cache.borrow_mut().clear();
            // The arena grew: its base functions must be re-verified once
            // before any resume module built from them is trusted.
            unit.base_verified.set(false);
            unit.argument_retention = argument_retention(&grown);
            unit.arena = grown;
        }
        interp.printed = saved_printed;
        // The synthetic catch-all handler records a thrown operation on the
        // transfer object; read it back before the holder is dropped, so the
        // native dispatch re-raises the exact thrown `Value` (identity
        // included) instead of the VM's rendered error string.
        let thrown = (|| -> Option<Value> {
            let holder = Value::Object(holder);
            if !matches!(
                interp.vm_get_prop(holder.clone(), Value::String(THROWN_MARKER_KEY.into())),
                Ok(Value::Bool(true))
            ) {
                return None;
            }
            interp
                .vm_get_prop(holder, Value::String(THROWN_VALUE_KEY.into()))
                .ok()
        })();
        park_prof_lap(PARK_PHASE_THROWN, &mut prof_mark);
        // ---- remove the transfer slot again --------------------------------
        // The slot is dropped from the record it was written into — which is
        // not necessarily `interp.global_env`: an operation that installs a new
        // global environment (`SetGlobalEnv`, realm setup) used to strand the
        // transfer object — the parked frame's *whole register file* — on the
        // replaced record, where `Object.getOwnPropertyNames(globalThis)` and
        // `"baseline-frame" in globalThis` then reported it for the rest of the
        // run. Both records are cleaned, the written one first.
        let mut del_targets: [Option<ObjectRef>; 2] = [Some(genv_ref), None];
        if let Some(Value::Object(g)) = &interp.global_env {
            if *g != genv_ref {
                del_targets[1] = Some(*g);
            }
        }
        for (i, target) in del_targets.into_iter().enumerate() {
            let Some(target) = target else { continue };
            if transport_cache_on() {
                // Cheapest first: the learned pair, then the same descriptor
                // the real delete would derive, and only then the property
                // machinery itself (an exotic record, or the opt-out arm). The
                // learned pair belongs to the record the slot was written into,
                // so only that one can use — or invalidate — it.
                if i == 0 {
                    if transport_del_cached(interp, target, holder) {
                        park_prof_route(PARK_ROUTE_DEL_LEARNED);
                        continue;
                    }
                    // Not the learned pair — so the record went through shapes
                    // of its own during the operation (a guest added or removed
                    // a global, replaced the slot, …) and the pair we learned
                    // for it may name a descriptor the heap has since queued
                    // for reclamation. Drop the cache rather than risk moving
                    // the record back onto such a shape (the flush would empty
                    // the descriptor the record is sitting on), and re-learn
                    // from this delete.
                    TRANSPORT_SHAPES.with(|c| c.borrow_mut().clear());
                }
                let pre = heap_get(&interp.heap, target).ok().map(|h| h.shape_id);
                if transport_force_remove(interp, target, holder) {
                    if let (Some(pre), Ok(h)) = (pre, heap_get(&interp.heap, target)) {
                        learn_transport_pair(interp, h.shape_id, pre);
                    }
                    park_prof_route(PARK_ROUTE_DEL_DERIVED);
                    continue;
                }
            }
            let pre = heap_get(&interp.heap, target).ok().map(|h| h.shape_id);
            let _ = interp.vm_del_prop(Value::Object(target), Value::String(HOLDER_KEY.into()));
            // The property delete names the descriptor after the key
            // (`shape-«baseline-frame»`), which the global-variable lanes do
            // **not** admit. Put the record back on the admitted descriptor
            // before anything else runs, so this fallback costs one shape move
            // instead of parking every later global store (see
            // [`canonicalize_plain_shape`]).
            canonicalize_plain_shape(interp, target);
            if let (Some(pre), Ok(h)) = (pre, heap_get(&interp.heap, target)) {
                // The delete just showed the pair this record moves between —
                // and `learn_transport_pair` keeps the pair only when its plain
                // half is the admitted descriptor, which is what the record is
                // on now.
                learn_transport_pair(interp, h.shape_id, pre);
            }
        }
        // The slot's recorded attributes are the handler's own: drop them with
        // it. The real delete removes them only where it finds the field, so a
        // record that already lost the slot would otherwise keep a descriptor
        // for a property that no longer exists (which is what makes
        // `"baseline-frame" in globalThis` answer `true` after a park today).
        interp
            .property_attrs
            .remove(&(genv_ref.0, HOLDER_KEY.to_string()));
        // ---- prove the slot is gone, and remove it if it is not -----------
        // The property delete is what the handler has always relied on, and it
        // used to leave the transfer object on the record for the rest of the
        // run (see `transport_force_remove`). Re-check both records — the one
        // the slot was written into and the one the interpreter now calls the
        // global environment — and remove it directly where it survived.
        let genv_now: Option<ObjectRef> = match interp.global_env.as_ref() {
            Some(Value::Object(o)) => Some(*o),
            _ => None,
        };
        // The deletes above run guest-invisible property machinery that can
        // allocate a shape and therefore collect: follow the pin again so this
        // verification names the same object the slot holds (a stale index
        // cannot remove anything — `transport_force_remove` proves identity —
        // but it would leave the internal slot behind for the rest of the run).
        let holder = pinned_object(interp, holder_pin).unwrap_or(holder);
        for target in [Some(genv_ref), genv_now].into_iter().flatten() {
            if transport_slot_present(interp, target) {
                let pre = heap_get(&interp.heap, target).ok().map(|h| h.shape_id);
                if transport_force_remove(interp, target, holder) {
                    // The forced removal is a delete by another route, so it
                    // names a (record, slot) pair exactly like the real one —
                    // and the plain shape it produced is one `create_shape`
                    // made here, i.e. nothing has queued it for reclamation.
                    if let (Some(pre), Ok(h)) = (pre, heap_get(&interp.heap, target)) {
                        learn_transport_pair(interp, h.shape_id, pre);
                    }
                }
            }
        }
        park_prof_lap(PARK_PHASE_DEL, &mut prof_mark);
        if prof_mark.is_some() {
            let left = [Some(genv_ref), genv_now]
                .into_iter()
                .flatten()
                .any(|o| transport_slot_present(interp, o));
            if left {
                PARK_PROF_SLOT_LEFT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        // The pins are done: the transfer object's last use is above, and the
        // record still roots it. Releasing them keeps the canonical-root table
        // at its steady-state size (one park per operation, so a leak here
        // would grow it without bound).
        for pin in [holder_pin, genv_pin].into_iter().flatten() {
            interp.heap.release_root(pin);
        }
        Ok((ran, thrown))
    })();

    // ---- re-resolve the pins ----------------------------------------------
    let mut declined = false;
    for (slot, range) in pins {
        // SAFETY: `slot` points at a live `Value` inside a parked frame; the
        // frames are restored immediately below, so this is the last write.
        let v = unsafe { &mut *slot };
        if !interp.heap.follow_value_pins(v, &pin_roots[range]) {
            declined = true;
        }
    }
    for root in pin_roots.drain(..) {
        interp.heap.release_root(root);
    }
    park_prof_lap(PARK_PHASE_UNPIN, &mut prof_mark);
    if let Some(start) = prof_start {
        PARK_PROF_NANOS[PARK_PHASE_TOTAL].fetch_add(
            start.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        park_prof_report();
    }

    // ---- restore the frames ------------------------------------------------
    interp.frames = frames;
    // The parked frames were moved out of the interpreter and back, so the
    // context's frame pointer is stale: re-derive it before any use.
    if !ctx.refresh_frame() {
        bl_trace!("DBG decline: refresh_frame failed");
        return ST_DECLINE;
    }

    if declined {
        bl_trace!("DBG decline: a pinned root did not resolve");
        return ST_DECLINE;
    }
    match outcome {
        Ok((Ok(v), thrown)) => {
            // The operation threw: hand the exact value to the native
            // dispatch, which re-raises it at this PC through the frame's
            // own handler table (or propagates it out).
            if let Some(tv) = thrown {
                ctx.thrown = tv;
                return ST_THROWN;
            }
            // A parked `Throw` that "completed" is impossible: the operation
            // always raises, and the synthetic catch-all handler records the
            // raise on the transfer object. Reaching this line for one means
            // the marker was lost, and this arm has no `dst` to fall back on —
            // ST_OK would then **drop the exception** and let the activation
            // run the next instruction. That is the worst wrong answer this
            // engine can produce (measured before the transfer objects are
            // pinned below the sub-run: one caught throw per compaction,
            // `nthrow=4000 caught=3999`). Decline instead: the activation is
            // abandoned and the verified bytecode answers, which is the
            // correctness floor.
            if matches!(instr, Instr::Throw { .. }) {
                bl_trace!("DBG decline: a parked `Throw` completed without a thrown marker");
                return ST_DECLINE;
            }
            if let Some(d) = dst {
                if !ctx.set_reg(d, v) {
                    bl_trace!("DBG decline: set_reg({dst:?}) failed");
                    return ST_DECLINE;
                }
            }
            ST_OK
        }
        Ok((Err(e), _)) => {
            ctx.thrown = Value::String(e.into());
            ST_THROWN
        }
        Err(e) => {
            bl_trace!("DBG decline: handler error {e}");
            ST_DECLINE
        }
    }
}

/// Hand the remaining execution of a park-dominated frame to the JX-VM,
/// **at whatever depth the park happens** (stop-at-depth handoff).
///
/// Two forms, one mechanism:
///
/// * **`D == 1`** (bottom frame of the outermost native activation): the
///   activation is over when the frame completes, and the completion reaches
///   the driver through [`CompiledUnit::tail`] / `finish_native` — the
///   original bottom-frame handoff, unchanged.
/// * **`D >= 2`** (a callee activation): the parked frame runs to completion,
///   the VM stops when the stack is back at `D-1`, and the completion is
///   delivered at the caller's own `call_inner` through
///   [`CompiledUnit::callee_handoff`]. This is where the measured cost lives:
///   `bench/strings.js` is 73.4 s default against 4.64 s vm-only, and **99.7 %
///   of that gap is parks at depth >= 2**
///   (`rollingHash` at depth 3: 15 604 ms against 875 ms vm-only; the
///   identical loop written directly in `<main>` — depth 1 — costs 323 ms and
///   is fixed by the bottom-frame form).
///
/// Returns `Some(status)` when the handoff ran — the caller must return that
/// status immediately, and either the activation is over or its completion is
/// waiting in `callee_handoff` — and `None` when this park takes the historical
/// per-operation path.
///
/// **Why one delivery point serves every depth**
///
/// At a park the parked frame is `interp.frames.last()` and it is a Tier-1
/// activation, and `pending_native` holds **one slot per Tier-1 activation**
/// (pushed by `run_program`/`run_function`/`call_inner` before the frame, popped
/// by that activation's `finish_native`/`call_inner`). So
/// `pending_native.len() == frames.len() == D` holds by construction, the frame
/// at `D-2` is *always* the `call_inner` Rust frame that entered the parked
/// activation, and delivering the callee's completion at depth `D-1` is
/// identical for every `D >= 2`. No frame field, no caller-PC reconstruction:
/// `call_inner` already holds its call site's `dst`. The equality is *checked*
/// (not assumed), so any drift in the invariant is a fallback, never a wrong
/// answer.
///
/// **Why the handoff is sound**
///
/// * A Tier-1 frame *is* the VM's frame: `NativeCtx::regs` is `frame.regs`,
///   every register write the emitter performed is already in it, and every
///   frame is a precise GC root because the stack never leaves
///   `interp.frames` (unlike a per-operation park, which `mem::take`s it). The
///   VM therefore continues from exactly the state the native body reached,
///   and a collection during the sub-run is safe.
/// * The parked operation has **not** executed — the park *is* its execution —
///   so `frame.pc` is set back to the parked PC and the VM performs that
///   instruction exactly once. Nothing is replayed, so no effect is applied
///   twice.
/// * The parked frame is the **top** frame (`ptr::eq(frames.last(), ctx.frame)`),
///   so no VM frame sits above it, and the frames below it are the native
///   activations whose `call_inner`s are waiting — untouched, their PCs never
///   written.
/// * Every piece of interpreter state the VM's own entry points require to be
///   idle is required idle here too (`baseline_tail_idle`), and the module the
///   frame's `func` indexes must be the one installed *by pointer identity*.
/// * The status returned is always [`ST_COMPLETED`], which every emitted call
///   site routes to the plain epilogue (`test rax, rax` / `jne epi`) and never
///   to the throw-dispatch stub — that stub would consult the parked frame,
///   which the VM has already unwound. Never `ST_THROWN` for the same reason:
///   a thrown completion travels as `CalleeHandoff::Thrown` and is re-raised by
///   the *caller's* own `call_inner`/handler table.
unsafe fn tail_handoff(ctx: &mut NativeCtx, pc: Pc) -> Option<i64> {
    if !tail_handoff_enabled() {
        return None;
    }
    let unit = &*ctx.unit;
    // The handoff is the *entry-frame* half of the same whole-pipeline cost
    // policy the demote latch applies to callees, so it is governed by the same
    // switch: a unit whose embedder never asked for runtime admission keeps its
    // documented per-operation park behaviour (and its park counters), which is
    // what the park-cost evidence suites measure.
    if !unit.demote_latch.get() {
        return None;
    }
    let interp = &mut *ctx.interp;
    // ---- the parked frame is the top frame, at any depth -----------------
    let depth = interp.frames.len();
    if depth == 0 {
        return None;
    }
    if !interp.frames.last().is_some_and(|f| std::ptr::eq(f, ctx.frame)) {
        return None;
    }
    // One `pending_native` slot per Tier-1 activation (`run_program`,
    // `run_function`, `call_inner`). Equal to the frame depth whenever every
    // live frame is a Tier-1 activation; a mismatch (a VM frame left below by
    // something this entry does not own) is a clean fallback.
    if unit.pending_native.borrow().len() != depth {
        return None;
    }
    // A handoff of ours is already outstanding: this park must not run, or the
    // later `call_inner` would take a completion for the wrong call.
    if unit.callee_handoff.borrow().is_some() || unit.tail.borrow().is_some() {
        return None;
    }
    // A suspended abrupt completion belongs to the native dispatch: the VM's
    // own `pending_stack` mirror is what a resumed operation would read.
    if unit
        .pending_native
        .borrow()
        .last()
        .map(|p| p.kind)
        .unwrap_or(NP_NONE)
        != NP_NONE
    {
        return None;
    }
    // A generator/async continuation frame is resumed by machinery this entry
    // does not own; so is a frame with a parked builtin continuation.
    //
    // `ctor_this` / `ctor_class` / `is_super_ctor_call` are the `[[Construct]]`
    // shapes: their completion is *re-derived* from `ctor_this`
    // (`pop_return` substitutes the instance for a primitive return, and
    // `call_inner` reads it back for `new`), which the stop point deliberately
    // has not reached — so they keep the per-operation park.
    // `is_iter_close` owns a protocol continuation. (The interpreter's own
    // capture predicate refuses exactly this list; refusing here keeps the
    // historical park instead of an `Engine`.)
    {
        let f = &*ctx.frame;
        if f.is_gen_resume
            || f.gen_start
            || f.gen_obj.is_some()
            || f.ret_promise.is_some()
            || f.pending_mcall.is_some()
            || f.pending_iter_proto.is_some()
            || f.tpk_obj.is_some()
            || !f.pending_collection.is_empty()
            || !f.pending_reflect.is_empty()
            || f.ctor_this.is_some()
            || f.ctor_class.is_some()
            || f.is_super_ctor_call
            || f.is_iter_close
        {
            return None;
        }
    }
    if !interp.baseline_tail_idle() {
        return None;
    }
    // ---- the arena the frame's `func` indexes, by pointer identity -------
    let Some(module) = interp.module.as_ref().map(Rc::clone) else {
        return None;
    };
    if Rc::as_ptr(&module) != ctx.module {
        return None;
    }
    // ---- admission: have this body's parks measured as a real loss? ------
    let fid = (*ctx.frame).func as usize;
    // The interpreter's capture predicate refuses a generator/async body
    // (their completion is wrapped/re-derived, not the raw return value), so a
    // sub-run on one would stop without a capture and fail closed to `Engine`.
    // Refuse here instead: the historical per-operation park is exact.
    {
        let flags = interp.call_flags_for(fid);
        if flags.is_gen || flags.is_async {
            return None;
        }
    }
    let parks = unit.park_calls.get(fid).map_or(0, |c| c.get());
    let (helper_calls, ..) = snapshot_counters();
    if !should_hand_off_tail(parks, helper_calls, tail_handoff_parks()) {
        return None;
    }
    // ---- run the rest of the frame on the JX-VM -------------------------
    bl_trace!(
        "DBG tail-handoff fid={fid} depth={depth} parks={parks} helpers={helper_calls} pc={pc:?}"
    );
    if depth == 1 {
        // The bottom-frame form, byte for byte what it always was: the
        // activation is over when the frame completes, and the completion
        // reaches the driver through `CompiledUnit::tail`/`finish_native`.
        let Some(outcome) = interp.resume_baseline_tail(module, pc) else {
            // A precondition inside the interpreter refused before anything
            // ran: the historical per-operation park is still exact.
            bl_trace!("DBG tail-handoff refused before running");
            return None;
        };
        let frame_unwound = interp.frames.is_empty();
        bump(&C_TAIL_HANDOFFS);
        *unit.tail.borrow_mut() = Some(TailHandoff {
            outcome,
            frame_unwound,
        });
        ctx.status = ST_COMPLETED;
        return Some(ST_COMPLETED);
    }
    // ---- the callee form (D >= 2): stop at the caller's depth -----------
    let stop_depth = depth - 1;
    // Run the sub-run on the same predecoded dispatcher the rest of the
    // program uses.
    //
    // This used to force `predecode_on = false` for the duration of a callee
    // sub-run: `decoded_epoch` had no `baseline_stop_depth` yield, so once a
    // stop hook had captured the callee's completion the epoch kept
    // dispatching the *caller* (a Tier-1 frame whose `pc` native code does not
    // maintain) from a stale PC — an endless re-entry. The epoch now yields at
    // the armed stop depth (`epoch_yields_at_the_armed_stop_depth_instead_of_
    // running_the_caller` in `src/vm/interpreter.rs`), which is the fix that
    // workaround was waiting for, so the sub-run keeps the epoch.
    //
    // It is also cheaper: the epoch's inline `GetEnvStrict` arm resolves a
    // global through `vm_plain_lexical_head`, while the single-step path paid
    // the full `env_lookup_from` walk — measured 20 % on a global-read loop
    // handed off at depth 2. `JX_BL_HANDOFF_PREDECODE=0` restores the
    // historical single-step sub-run as an A/B arm; the bottom-frame form
    // above is untouched.
    let outer_predecode = interp.predecode_on;
    if !handoff_predecode_on() {
        interp.predecode_on = false;
    }
    let outcome = interp.resume_baseline_tail_to(module, pc, stop_depth);
    interp.predecode_on = outer_predecode;
    let Some(outcome) = outcome else {
        // A precondition inside the interpreter refused before anything ran
        // (the second, self-defending check). Counted so a stop census can be
        // taken: `callee_handoffs() + handoff_refusals()` is the number of
        // sub-run attempts, against `vm_op_calls` the number of parks.
        bump(&C_HANDOFF_REFUSED);
        bl_trace!("DBG tail-handoff refused before running");
        return None;
    };
    match outcome {
        BaselineTail::Activation(outcome) => {
            // Unreachable: `Activation` is returned only for `stop_depth == 0`,
            // which this entry passes only at depth 1. Treated exactly like the
            // bottom form rather than guessed at.
            let frame_unwound = interp.frames.is_empty();
            bump(&C_TAIL_HANDOFFS);
            *unit.tail.borrow_mut() = Some(TailHandoff {
                outcome,
                frame_unwound,
            });
        }
        BaselineTail::Frame(Ok(v)) => {
            // The parked frame's own completion, delivered by the `call_inner`
            // that entered it.
            bump(&C_CALLEE_HANDOFFS);
            *unit.callee_handoff.borrow_mut() = Some(CalleeHandoff::Returned(v));
        }
        BaselineTail::Frame(Err(t)) => {
            bump(&C_CALLEE_HANDOFFS);
            *unit.callee_handoff.borrow_mut() = Some(CalleeHandoff::Thrown(t));
        }
        BaselineTail::Engine(e) => {
            // Unreachable by construction (nothing ran unless every
            // precondition held). Never a guessed value: the caller raises it.
            bump(&C_HANDOFF_ENGINE);
            bl_trace!("DBG tail-handoff engine: {e}");
            *unit.callee_handoff.borrow_mut() = Some(CalleeHandoff::Engine(e));
        }
    }
    // `ST_COMPLETED` is the one status no emitted site routes anywhere but the
    // epilogue, and the frame it would otherwise report on is gone.
    ctx.status = ST_COMPLETED;
    Some(ST_COMPLETED)
}

/// Every `Value` slot of a frame, as raw pointers, so a moving collection
/// can be re-resolved into each one.
/// The current index of a pinned object, re-read after any step that may have
/// compacted the heap.
///
/// `Heap::compact_live` rebuilds the object arena and renumbers every live
/// object, so an `ObjectRef` held in a Rust local across a collection is a
/// *stale semantic index*: it names a different object (or none, once the
/// arena is shorter than the index). A [`CanonicalRoot`] pin is a strong root
/// the relocation remaps, so resolving it afterwards yields the object's
/// current index — the only sound way to follow an object across a park.
///
/// `None` means "the pin was not taken, or the object did not survive"; every
/// caller treats that as a decline, never as a value.
fn pinned_object(interp: &Interpreter, pin: Option<CanonicalRoot>) -> Option<ObjectRef> {
    pin.and_then(|r| interp.heap.resolve_root(r))
}

fn collect_value_slots(f: &mut Frame, out: &mut Vec<*mut Value>) {
    let regs = f.regs.as_mut_ptr();
    for i in 0..f.regs.len() {
        // SAFETY: `i` is inside the vector's length.
        out.push(unsafe { regs.add(i) });
    }
    out.push(&mut f.this_val as *mut Value);
    if let Some(v) = f.env.as_mut() {
        out.push(v as *mut Value);
    }
    if let Some(v) = f.ctor_this.as_mut() {
        out.push(v as *mut Value);
    }
    if let Some(v) = f.self_closure.as_mut() {
        out.push(v as *mut Value);
    }
    if let Some(v) = f.ctor_class.as_mut() {
        out.push(v as *mut Value);
    }
    if let Some(v) = f.pending.as_mut() {
        out.push(v as *mut Value);
    }
    for v in f.yields.iter_mut() {
        out.push(v as *mut Value);
    }
    for v in f.args.iter_mut() {
        out.push(v as *mut Value);
    }
    for e in f.env_stack.iter_mut() {
        if let Some(v) = e.as_mut() {
            out.push(v as *mut Value);
        }
    }
    if let Some(v) = f.tpk_obj.as_mut() {
        out.push(v as *mut Value);
    }
    if let Some((_, v, args)) = f.pending_mcall.as_mut() {
        out.push(v as *mut Value);
        for a in args.iter_mut() {
            out.push(a as *mut Value);
        }
    }
    if let Some(v) = f.gen_obj.as_mut() {
        out.push(v as *mut Value);
    }
    // `new.target` overridden by `Reflect.construct`. The other Value-carrying
    // frame states (`pending_iter_proto`, `pending_collection`,
    // `pending_reflect`, `ret_promise`) are *not* walked here on purpose:
    // `vm_op_inner` declines a park that would carry one (see where the frames
    // are parked), so this list never has to duplicate `Frame::remap_refs`.
    if let Some(v) = f.new_target_override.as_mut() {
        out.push(v as *mut Value);
    }
}

/// Is `o` an ordinary object — the shape the guarded lanes admit?
///
/// A guard miss on such a receiver means only "the property is not there
/// yet", which the VM's own [[Get]]/[[Set]] discharges directly. Anything
/// else (array, Proxy, accessor-carrying or exotic shape) keeps the shared
/// runtime handler, which runs the real opcode.
fn is_ordinary_object(interp: &Interpreter, o: ObjectRef) -> bool {
    let Ok(h) = heap_get(&interp.heap, o) else {
        return false;
    };
    if h.flags & (0x0020 | FLAG_ARRAY) != 0 {
        return false;
    }
    match interp.heap.get_shape(h.shape_id) {
        Some(s) => s.flags == 0 && is_ordinary_shape(s),
        None => false,
    }
}

/// The guarded ordinary own-data load lane.
///
/// A read-only re-implementation of the VM's `try_fast_ordinary_own_load_name`
/// using only this crate's public surface: an ordinary object (shape `Object`
/// or `shape+*`, no flags) with an own data field named `n`. Everything else
/// — Proxy, array, typed array, arguments object, accessor, prototype hop,
/// private name — returns `None` and the operation goes to the VM, so the
/// guard can never admit a case the VM would answer differently.
fn fast_own_load(unit: &CompiledUnit, interp: &Interpreter, o: ObjectRef, n: &str) -> Option<Value> {
    fast_own_load_slot(unit, interp, o, n).map(|(_, v)| v)
}

/// [`fast_own_load`] with the own-field slot it resolved.
///
/// The slot is what an inline-cache entry records, so the guarded lane and
/// the emitter's IC learn from exactly the same admission.
fn fast_own_load_slot(
    unit: &CompiledUnit,
    interp: &Interpreter,
    o: ObjectRef,
    n: &str,
) -> Option<(usize, Value)> {
    if n.starts_with('«') {
        return None;
    }
    let h = match heap_get(&interp.heap, o) {
        Ok(h) => h,
        Err(e) => {
            bl_trace!("DBG fast_own_load FAIL ref={} name={n:?} err={e}", o.0);
            return None;
        }
    };
    let shape = interp.heap.get_shape(h.shape_id)?;
    if !is_ordinary_shape(shape) {
        return None;
    }
    // One per-unit probe resolves the own-field slot. The global environment
    // carries ~100 fields, and rescanning them on every monomorphic load was
    // pure overhead; the cached answer is identical to the `position` scan it
    // replaces for every shape this lane admits (an index shape never reaches
    // here: `is_ordinary_shape` rejects it).
    let (slot, _) = lane_resolve(&unit.lane_cache, &interp.heap, shape, n);
    let slot = slot?;
    let v = h.fields.get(slot)?;
    if matches!(v, Value::TdzSentinel) {
        return None;
    }
    Some((slot, v.clone()))
}

// ---------------------------------------------------------------------------
// Per-unit lane cache (one probe for the slot AND the accessor fact)
// ---------------------------------------------------------------------------

/// One cached lane resolution for an immutable shape: the own-field slot
/// (`None` when the name is not an own field) and whether the shape carries an
/// accessor pair for it. Stores only immutable shape metadata — a heap owner
/// id, a shape id and the guest key — never a JS value, handle or native
/// address, so a moving collection cannot make an entry refer to anything
/// else: the full key is re-checked on every probe.
struct LaneEntry {
    heap_id: u64,
    shape_id: u32,
    name: String,
    slot: Option<usize>,
    has_accessor: bool,
}

/// Direct-mapped buckets, the same shape as the VM's own `SPECIAL_SLOT_CACHE`.
/// A pure cache over immutable shapes: a collision only forces a
/// re-derivation, never a wrong answer.
const LANE_BUCKETS: usize = 512;

#[derive(Default)]
struct LaneCache {
    entries: Vec<Option<LaneEntry>>,
}

impl LaneCache {
    fn new() -> Self {
        Self {
            entries: (0..LANE_BUCKETS).map(|_| None).collect(),
        }
    }
}

#[inline]
fn lane_bucket(heap_id: u64, shape_id: u32, n: &str) -> usize {
    let bytes = n.as_bytes();
    let first = bytes.first().copied().unwrap_or(0) as usize;
    let last = bytes.last().copied().unwrap_or(0) as usize;
    ((heap_id as usize).wrapping_mul(0x9e3779b1)
        ^ (shape_id as usize).wrapping_mul(0x85ebca6b)
        ^ first.wrapping_mul(0x27d4eb2f)
        ^ last.wrapping_mul(0x165667b1)
        ^ n.len().wrapping_mul(0xc2b2ae35))
        & (LANE_BUCKETS - 1)
}

/// The guarded lanes' per-(heap, shape, name) resolution — the own-field slot
/// and the accessor-pair fact — in ONE probe.
///
/// This replaces two thread-local probes (`vm::ops_objects::cached_own_field_slot`
/// and a separate accessor-pair cache) with a single direct-mapped cache that
/// lives on the compiled unit: the thread-local access itself was a
/// measurable fraction of a property operation. The answers are identical to
/// what the lanes derived before — `cached_own_field_slot` returns exactly
/// what a `field_names.iter().position()` scan returns for every shape these
/// lanes admit, and the accessor fact is the exact `«get»n`/`«set»n` field
/// test. Shapes are immutable and their ids are never reused (`create_shape`
/// hands them out densely), which is what makes the (heap owner, shape id,
/// name) key stable — the same invariant the VM's own caches rely on.
fn lane_resolve(
    cache: &RefCell<LaneCache>,
    heap: &Heap,
    shape: &crate::runtime::value::Shape,
    n: &str,
) -> (Option<usize>, bool) {
    let owner = heap.owner_id();
    let bucket = lane_bucket(owner, shape.id, n);
    {
        let c = cache.borrow();
        if let Some(e) = &c.entries[bucket] {
            if e.heap_id == owner && e.shape_id == shape.id && e.name == n {
                return (e.slot, e.has_accessor);
            }
        }
    }
    let slot = crate::vm::ops_objects::cached_own_field_slot(heap, shape, n);
    let has_accessor = shape_field_is_accessor_pair(shape, n);
    cache.borrow_mut().entries[bucket] = Some(LaneEntry {
        heap_id: owner,
        shape_id: shape.id,
        name: n.to_string(),
        slot,
        has_accessor,
    });
    (slot, has_accessor)
}

/// The uncached accessor answer, computed without allocating: a field is the
/// getter or setter for `n` exactly when it is `«get»`/`«set»` (the 7-byte
/// UTF-8 sequences `C2 AB 'g' 'e' 't' C2 BB` / `C2 AB 's' 'e' 't' C2 BB`)
/// followed by `n`.
fn shape_field_is_accessor_pair(shape: &crate::runtime::value::Shape, n: &str) -> bool {
    const GET: &[u8] = "«get»".as_bytes();
    const SET: &[u8] = "«set»".as_bytes();
    let key = n.as_bytes();
    shape.field_names.iter().any(|f| {
        let b = f.as_bytes();
        b.len() == GET.len() + key.len()
            && (b.starts_with(GET) || b.starts_with(SET))
            && b[GET.len()..] == *key
    })
}

/// The guarded ordinary own-store lane (the VM's
/// `vm_fast_ordinary_own_store_slot`), likewise read-only and conservative:
/// any doubt declines to the VM.
fn fast_own_store_slot(unit: &CompiledUnit, interp: &Interpreter, o: ObjectRef, n: &str) -> Option<usize> {
    if n.starts_with('«')
        || n == "constructor"
        || n.starts_with("@@symbol:")
        || is_private_key(n)
    {
        return None;
    }
    let h = match heap_get(&interp.heap, o) {
        Ok(h) => h,
        Err(e) => {
            bl_trace!("DBG fast_own_store FAIL ref={} name={n:?} err={e}", o.0);
            return None;
        }
    };
    // A Proxy instance is branded in the object flags; an array carries
    // FLAG_ARRAY. Both are excluded here (and by the shape-name test).
    if h.flags & (0x0020 | FLAG_ARRAY) != 0 {
        return None;
    }
    let shape = interp.heap.get_shape(h.shape_id)?;
    // Environment records hold their bindings as plain own data fields, and
    // the VM's own `vm_fast_ordinary_own_store_slot` admits them to this same
    // guarded lane: a lexical record is `«outer»`-first, the global record is
    // `«this»`-first and IS `interp.global_env`. Key the "is this an
    // environment record?" decision on the object's shape/identity rather
    // than on the crude "first field is `«`" test — that test rejected the
    // global environment (whose first field the lowerer emits as `«this»`),
    // so every hot script-var store missed this lane and paid the VM-op
    // park/pin/resume. A `«`-first field that is NOT an environment record
    // still declines, exactly as the VM does, so the guard can never admit a
    // case the VM would answer differently.
    let env_record = match shape.field_names.first() {
        Some(f) if f == "«outer»" => true,
        Some(f) if f == "«this»" => {
            matches!(interp.global_env, Some(Value::Object(g)) if g == o)
        }
        _ => false,
    };
    if shape.flags != 0
        || !is_ordinary_shape(shape)
        || (!env_record && shape.field_names.first().is_some_and(|f| f.starts_with('«')))
    {
        return None;
    }
    // One per-unit probe resolves the own-field slot AND the accessor-pair
    // fact (see `fast_own_load`): no thread-local access, no `format!`
    // rebuild of `«get»<n>`/`«set»<n>`, and no rescan of the global
    // environment's ~100 fields on a monomorphic store.
    let (slot, has_accessor) = lane_resolve(&unit.lane_cache, &interp.heap, shape, n);
    let slot = slot?;
    if h.fields.get(slot).is_none() {
        return None;
    }
    // An accessor pair for this name keeps the VM's path (its own opcode
    // invokes the setter); the fact is the exact `«get»n`/`«set»n` field
    // test, cached per (heap, shape, name).
    if has_accessor {
        return None;
    }
    if interp
        .property_attrs
        .get(&crate::vm::fast_hash::attr_key(o.0, n))
        .is_some_and(|attrs| !attrs.0)
    {
        return None;
    }
    Some(slot)
}

/// The ordinary-object predicate: shape `Object` or `shape+*` with no flags.
/// Every exotic family (Array, the typed arrays, ArrayBuffer, DataView,
/// Arguments, Closure, Class, ModuleNamespace, Proxy, Intl.* and every
/// `«…»` marker shape) begins with a different byte, so one test rejects
/// them all.
///
/// The one admitted exception is the holder-parked global environment. The
/// shared runtime handler parks its register-transfer holder on the global
/// environment and then deletes it again; the VM's `vm_del_prop` names the
/// post-delete shape `shape-<field>` (a *hyphen*, not the `shape+` plus the
/// add path uses), so after the first runtime-handler resume the global
/// environment carries `shape-baseline-frame` and would otherwise be read as
/// non-ordinary — sending every hot script-var store/load back to the VM-op
/// park/pin/resume. The deleted `baseline-frame` field is *not* in that
/// shape's field list (it was removed), so admitting the shape lets the
/// guarded lanes reach the real script-var slots exactly as the VM's own
/// data-field walk would; a guest read of the now-absent `baseline-frame`
/// still misses the lane and walks, matching the VM.
fn is_ordinary_shape(shape: &crate::runtime::value::Shape) -> bool {
    let name = shape.name.as_bytes();
    let ordinary = match name.first() {
        Some(b'O') => name == b"Object",
        Some(b's') => {
            name.starts_with(b"shape+") || name == b"shape-baseline-frame"
        }
        _ => false,
    };
    ordinary && shape.flags == 0
}

/// Successful frame pushes from caller registers, and the fused method subset.
pub fn register_call_counts() -> (u64, u64) {
    (C_REGISTER_CALLS.value(), C_REGISTER_METHODS.value())
}

/// Match the interpreter's ordinary-closure admission. FLAG_CLOSURE alone
/// also brands special callable objects which require runtime dispatch.
fn register_target(interp: &Interpreter, callee: &Value) -> Option<(usize, Option<Value>)> {
    match callee {
        Value::Closure { func, .. } => Some((*func, None)),
        Value::Object(o) => {
            let h = heap_get(&interp.heap, *o).ok()?;
            if !interp.heap.get_shape(h.shape_id).is_some_and(|shape| {
                shape.flags == crate::vm::helpers::FLAG_CLOSURE
                    && shape.field_names.first().is_some_and(|key| key == "fid")
                    && shape.field_names.get(1).is_some_and(|key| key == "env")
            })
                || h.flags & crate::runtime::object::PROXY_INSTANCE != 0
            {
                return None;
            }
            let Value::Int(fid) = h.fields.first()? else { return None };
            let env = match h.fields.get(1)? {
                Value::Object(o) => Some(Value::Object(*o)),
                _ => None,
            };
            Some((usize::try_from(*fid).ok()?, env))
        }
        _ => None,
    }
}

unsafe extern "C" fn sampled_register_call(ctx: *mut NativeCtx, pc: u64) -> i64 {
    let _sample = HelperSample::<0>::begin();
    call_inner::<true, true>(ctx, pc)
}

unsafe extern "C" fn sampled_call(ctx: *mut NativeCtx, pc: u64) -> i64 {
    let _sample = HelperSample::<0>::begin();
    call_inner::<false, true>(ctx, pc)
}

unsafe extern "C" fn sampled_op(ctx: *mut NativeCtx, pc: u64) -> i64 {
    let _sample = HelperSample::<1>::begin();
    jx_bl_op(ctx, pc)
}

unsafe extern "C" fn sampled_op_nolane(ctx: *mut NativeCtx, pc: u64) -> i64 {
    let _sample = HelperSample::<1>::begin();
    jx_bl_op_nolane(ctx, pc)
}

unsafe extern "C" fn sampled_prop_load(ctx: *mut NativeCtx, site: u64, obj: u64, dst: u64, key_src: u64) -> i64 {
    let _sample = HelperSample::<2>::begin();
    jx_bl_prop_load(ctx, site, obj, dst, key_src)
}

unsafe extern "C" fn sampled_prop_store(ctx: *mut NativeCtx, site: u64, obj: u64, dst: u64, val: u64, key_src: u64) -> i64 {
    let _sample = HelperSample::<3>::begin();
    jx_bl_prop_store(ctx, site, obj, dst, val, key_src)
}

unsafe extern "C" fn sampled_lex_read(
    ctx: *mut NativeCtx, site: u32, name: u32, dst: u32, strict: u32, pc: u64,
) -> i64 {
    let _sample = HelperSample::<4>::begin();
    emitter::jx_bl_lex_read(ctx, site, name, dst, strict, pc)
}

unsafe extern "C" fn sampled_lexical(ctx: *mut NativeCtx, packed: u64, name: u32, dst: u32, strict: u32) -> i64 {
    let _sample = HelperSample::<4>::begin();
    jx_bl_lexical_read(ctx, packed, name, dst, strict)
}

unsafe extern "C" fn jx_bl_register_call(ctx: *mut NativeCtx, pc: u64) -> i64 {
    call_inner::<true, false>(ctx, pc)
}

/// `jx_bl_call(ctx, pc)` — call lowering.
///
/// A call to a Tier-1 compiled closure is a direct native call on a frame
/// the VM itself pushed (so `this` binding, the closure environment, the
/// argument vector and the 8000-frame depth limit are the VM's own). Every
/// other callee — a builtin, a bound function, a Proxy, a class, a
/// generator, or a function Tier-1 did not compile — is executed by the
/// shared runtime handler on the JX-VM.
unsafe extern "C" fn jx_bl_call(ctx: *mut NativeCtx, pc: u64) -> i64 {
    call_inner::<false, false>(ctx, pc)
}

// Re-prove the receiver and its current prototype on every hit. A shape
// transition, prototype replacement, proxy or accessor takes the full path.
fn cached_inherited_method(
    unit: &CompiledUnit, interp: &Interpreter, fid: u32, name: u32, receiver: ObjectRef,
) -> Option<Value> {
    let index = (fid as usize).wrapping_mul(31).wrapping_add(name as usize) % METHOD_CACHE_SIZE;
    let e = unit.method_cache[index].get()?;
    if e.heap != interp.heap.owner_id() || e.fid != fid || e.name != name {
        return None;
    }
    let h = heap_get(&interp.heap, receiver).ok()?;
    if h.flags != 0 || h.shape_id != e.receiver_shape { return None; }
    let proto = crate::runtime::object::proto_of(h)?;
    let holder = heap_get(&interp.heap, proto).ok()?;
    if holder.flags != 0 || holder.shape_id != e.holder_shape { return None; }
    let value = holder.fields.get(e.slot)?;
    if matches!(value, Value::TdzSentinel) { return None; }
    Some(crate::vm::ops_objects::clone_value(value))
}

fn learn_inherited_method(
    unit: &CompiledUnit, interp: &Interpreter, fid: u32, name: u32, receiver: ObjectRef, key: &str,
) {
    // Called only after inherited_plain_data has proved ordinary receiver,
    // absent own/builtin property, and an ordinary own-data prototype slot.
    let Some(h) = heap_get(&interp.heap, receiver).ok() else { return };
    let Some(proto) = crate::runtime::object::proto_of(h) else { return };
    let Some(holder) = heap_get(&interp.heap, proto).ok() else { return };
    let Some(shape) = interp.heap.get_shape(holder.shape_id) else { return };
    let Some(slot) = crate::vm::ops_objects::cached_own_field_slot(&interp.heap, shape, key) else { return };
    let index = (fid as usize).wrapping_mul(31).wrapping_add(name as usize) % METHOD_CACHE_SIZE;
    unit.method_cache[index].set(Some(InheritedMethodEntry {
        heap: interp.heap.owner_id(), fid, name, receiver_shape: h.shape_id,
        holder_shape: holder.shape_id, slot,
    }));
}

/// Resolve `oref.push` exactly as the VM's own `get_prop` does, for a plain
/// dense array `oref`: walk the prototype chain and return the first **own data
/// field** named `push`, but only when its value is the canonical
/// `Array.push` builtin. On the intrinsic `Array.prototype` that field is the
/// stored `BuiltinMethod { receiver: Null, method: "Array.push" }` (methods are
/// materialized as plain field names, not `«m»` markers), so this returns
/// exactly the value the VM returns for `a.push`.
///
/// Declines (`None`) on: a non-plain receiver, an accessor marker for `push` at
/// any hop (a getter the VM may dispatch), a stored `push` that is not the
/// canonical builtin (a user override), or no such field — every one of those
/// takes the shared handler, which performs the VM's exact read.
fn array_push_method_value(interp: &Interpreter, oref: ObjectRef) -> Option<Value> {
    let h = heap_get(&interp.heap, oref).ok()?;
    if !is_plain_dense_array(&interp.heap, h) {
        return None;
    }
    let mut cur = Some(oref);
    let mut hops = 0u32;
    while let Some(c) = cur {
        hops += 1;
        if hops > 256 {
            return None;
        }
        let ch = heap_get(&interp.heap, c).ok()?;
        let sh = interp.heap.get_shape(ch.shape_id)?;
        // A getter/setter for `push` at this hop changes the read; the VM's
        // accessor-aware path answers it, so decline.
        if crate::vm::ops_objects::shape_has_accessor_marker(&interp.heap, sh, "push") {
            return None;
        }
        // The first own data field `push` is what `get_prop` returns.
        if let Some(slot) = crate::vm::ops_objects::cached_own_field_slot(&interp.heap, sh, "push") {
            let v = ch.fields.get(slot)?;
            return match v {
                Value::BuiltinMethod { method, .. } if method.as_str() == "Array.push" => {
                    Some(crate::vm::ops_objects::clone_value(v))
                }
                // A stored non-builtin `push` (a user override) declines.
                _ => None,
            };
        }
        cur = crate::runtime::object::proto_of(ch);
    }
    None
}

/// Execute `arr.push(x)` in place for a proven-canonical plain dense array.
///
/// All guards (canonical `push`, plain dense, extensible, one argument) must
/// already have passed; this only reads the argument, confirms the destination
/// and performs the VM's own `Array.push` fast path (`vm_array_push_multi`),
/// which is a single `try_reserve` + `extend` that either fully succeeds or
/// fails before any mutation. `None` means "fall back to the VM", which then
/// raises the exact error (a rejected push, a bad register).
unsafe fn do_array_push(ctx: &mut NativeCtx, oref: ObjectRef, val: u32, dst: u32) -> Option<i64> {
    let interp = &mut *ctx.interp;
    let v = ctx.reg(val)?;
    // Confirm the destination *before* mutating, so a bad register can never
    // leave a push behind without its result (which would double-apply on the
    // VM fall-back).
    if ctx.reg_ref(dst).is_none() {
        return None;
    }
    match interp.vm_array_push_multi(Value::Object(oref), vec![v]) {
        Ok(n) => {
            if ctx.set_reg(dst, n) {
                Some(ST_OK)
            } else {
                None
            }
        }
        Err(_) => None,
    }
}

/// `CallMethodConst` fast lane: `arr.push(x)` with a *literal* argument lowers
/// to a fused method call; execute it in place when the receiver is a plain
/// dense array and the callee is the canonical `Array.prototype.push`.
/// `push_mask[fid][k]` = constant `k` of `fid` is the string `"push"`.
fn build_push_mask(funcs: &[Option<CompiledFunction>]) -> Vec<Vec<bool>> {
    funcs
        .iter()
        .map(|f| match f {
            Some(f) => f
                .consts
                .iter()
                .map(|v| matches!(v, Value::String(s) if s.as_str() == "push"))
                .collect::<Vec<bool>>(),
            None => Vec::new(),
        })
        .collect()
}

/// Does function `fid`'s constant `k` name `"push"`? Mirrors the const-key
/// arm of [`key_name`] exactly: in range and the string `"push"`.
fn const_is_push(unit: &CompiledUnit, fid: usize, k: usize) -> bool {
    unit.push_mask
        .get(fid)
        .and_then(|m| m.get(k))
        .copied()
        .unwrap_or(false)
}

unsafe fn array_method_lane(
    ctx: &mut NativeCtx,
    obj: u32,
    method: u32,
    args: &[u32],
    dst: u32,
) -> Option<i64> {
    if args.len() != 1 {
        return None;
    }
    let is_push = if (&*ctx.unit).push_const_enabled {
        const_is_push(&*ctx.unit, (*ctx.frame).func as usize, method as usize)
    } else {
        key_name(ctx, emitter::pack_key_src(KEY_REG_NONE, method))
            .map(|n| n == "push")
            .unwrap_or(false)
    };
    if !is_push {
        return None;
    }
    let interp = &mut *ctx.interp;
    let Value::Object(oref) = ctx.reg(obj)? else {
        return None;
    };
    let h = heap_get(&interp.heap, oref).ok()?;
    if !is_plain_dense_array(&interp.heap, h)
        || !crate::runtime::object::is_extensible(h)
        || array_push_method_value(interp, oref).is_none()
    {
        return None;
    }
    do_array_push(ctx, oref, args[0], dst)
}

/// `CallThis` fast lane: `arr.push(x)` with a *non-literal* argument lowers to
/// `GetProp "push"` + `CallThis`. The `GetProp` lane (in `prop_load_inner`)
/// already answers the canonical `Array.push` builtin natively, so the callee
/// register holds `BuiltinMethod { receiver: arr, method: "Array.push" }`.
/// When that receiver is the same plain dense array `this` and the call carries
/// one argument, the push runs in place. Every guard is re-proven; anything
/// else falls back to the VM.
unsafe fn array_callthis_lane(
    ctx: &mut NativeCtx,
    callee: u32,
    this: u32,
    args: &[u32],
    dst: u32,
) -> Option<i64> {
    if args.len() != 1 {
        return None;
    }
    // Read the callee by reference: cloning a `Value::Closure` clones its
    // captured environment, and this runs on every one-argument method call.
    // The canonical `Array.push` is the value stored on `Array.prototype`
    // (a `BuiltinMethod { receiver: Null, method: "Array.push" }`); its
    // `receiver` is a placeholder — the call's `this` is the actual array
    // (`Array.push` is a `this_arg` builtin, `builtin_method_uses_this_arg`).
    {
        let cv = ctx.reg_ref(callee)?;
        let Value::BuiltinMethod { method, .. } = cv else {
            return None;
        };
        if method.as_str() != "Array.push" {
            return None;
        }
    }
    let oref = match ctx.reg_ref(this) {
        Some(Value::Object(o)) => *o,
        _ => return None,
    };
    // The callee is the `BuiltinMethod` the `GetProp` captured *before* the
    // arguments ran (ES evaluates the method reference first), so it is the
    // canonical `Array.push` by construction — no chain walk is needed here.
    // What CAN have changed while the arguments ran is the receiver (`this`),
    // so its plain-dense and extensible facts are re-checked freshly.
    let interp = &mut *ctx.interp;
    let h = heap_get(&interp.heap, oref).ok()?;
    if !is_plain_dense_array(&interp.heap, h) || !crate::runtime::object::is_extensible(h) {
        return None;
    }
    do_array_push(ctx, oref, args[0], dst)
}

unsafe fn call_inner<const DIRECT: bool, const PROFILE: bool>(ctx: *mut NativeCtx, pc: u64) -> i64 {
    let ctx = &mut *ctx;
    bump(&C_HELPER_CALLS);
    let pc = Pc::from_u64(pc);
    let module = &*ctx.module;
    let Some(func) = module.functions.get((*ctx.frame).func as usize) else {
        return ST_DECLINE;
    };
    let Some(instr) = func.instr_at(pc) else {
        return ST_DECLINE;
    };
    // ---- guarded Array-mutator method lane ------------------------------
    // `arr.push(x)` on a plain dense array is executed in place — the exact
    // operation the VM's own `Array.push` fast path performs
    // (`vm_array_push_multi`) — instead of parking the whole activation on
    // the VM for one call. `DIRECT` is true for every fused method call the
    // emitter emits (`JX_BL_REGISTER_CALLS`, the default). Every guard is
    // re-proven per call against the live heap; any miss returns `None` and
    // the normal resolution below (which ends in `vm_op_inner`) runs the
    // VM's exact operation.
    if DIRECT {
        match instr {
            // `arr.push(literal)` — the fused method-call form.
            Instr::CallMethodConst { dst, obj, method, args } => {
                if let Some(status) = array_method_lane(ctx, *obj, *method, args, *dst) {
                    return status;
                }
            }
            // `arr.push(expr)` — the `GetProp "push"` + `CallThis` form (the
            // lowerer emits this whenever an argument is not a literal).
            Instr::CallThis { dst, callee, this, args } => {
                if let Some(status) = array_callthis_lane(ctx, *callee, *this, args, *dst) {
                    return status;
                }
            }
            _ => {}
        }
    }
    let interp = &mut *ctx.interp;
    // A synthetic one-op VM frame has no caller arguments. Keep the
    // original activation rooted while constructing its argument objects.
    if matches!(instr, Instr::RestArgs { .. } | Instr::MakeArguments { .. }) {
        let Some(frame) = interp.frames.last() else { return ST_DECLINE };
        if !std::ptr::eq(frame, ctx.frame) { return ST_DECLINE; }
        let (dst, result) = match instr {
            Instr::RestArgs { dst, skip } => {
                let values = frame.args.get(*skip as usize..).unwrap_or(&[]).to_vec();
                (*dst, interp.vm_array_from_values(values))
            }
            Instr::MakeArguments { dst } => {
                let params = crate::vm::helpers::decode_mapped_arguments(&func.name);
                if params.as_ref().is_some_and(|p| p.len() != func.param_count as usize) {
                    return ST_DECLINE;
                }
                (*dst, interp.vm_make_arguments(params.as_deref()))
            }
            _ => return ST_DECLINE,
        };
        return match result {
            Ok(v) => if ctx.set_reg(dst, v) { ST_OK } else { ST_DECLINE },
            Err(_) => ST_DECLINE,
        };
    }
    let is_new = matches!(instr, Instr::New { .. });
    let method_call = matches!(instr, Instr::CallMethodConst { .. });
    let (dst, callee_reg, this_val, args) = match instr {
        Instr::Call { dst, callee, args } => (*dst, *callee, Value::Undefined, args),
        Instr::CallThis { dst, callee, this, args } => {
            let Some(t) = ctx.reg(*this) else { return ST_DECLINE };
            (*dst, *callee, t, args)
        }
        Instr::New { dst, ctor, args } => (*dst, *ctor, Value::Undefined, args),
        Instr::CallMethodConst { dst, obj, args, .. } if DIRECT => {
            let Some(t) = ctx.reg(*obj) else { return ST_DECLINE };
            (*dst, *obj, t, args)
        }
        _ => return ST_DECLINE,
    };
    // Fused bytecode already evaluated its arguments. Only a positive,
    // effect-free data lookup can bypass the VM's pending getter protocol.
    let callee = if let Instr::CallMethodConst { method, .. } = instr {
        let _method_sample = if PROFILE { Some(HelperSample::<5>::nested()) } else { None };
        let Value::Object(o) = &this_val else { return vm_op_inner(ctx, pc) };
        let fid = (*ctx.frame).func;
        let unit = &*ctx.unit;
        if let Some(v) = unit.method_cache_enabled
            .then(|| cached_inherited_method(unit, interp, fid, *method, *o)).flatten()
        {
            v
        } else {
            let Some(name) = key_name(ctx, emitter::pack_key_src(KEY_REG_NONE, *method)) else {
                return vm_op_inner(ctx, pc);
            };
            if let Some(v) = interp.try_fast_ordinary_own_load_name(*o, name) {
                v
            } else {
                let Some(holder) = heap_get(&interp.heap, *o).ok() else { return vm_op_inner(ctx, pc) };
                let Some(v) = inherited_plain_data(interp, *o, holder, name) else {
                    return vm_op_inner(ctx, pc);
                };
                if unit.method_cache_enabled {
                    learn_inherited_method(unit, interp, fid, *method, *o, name);
                }
                v
            }
        }
    } else {
        let _copy_sample = if PROFILE { Some(HelperSample::<8>::nested()) } else { None };
        let Some(v) = ctx.reg(callee_reg) else { return ST_DECLINE };
        v
    };
    let target = if DIRECT && !is_new && interp.realms.len() <= 1
        && interp.frames.last().is_some_and(|f| std::ptr::eq(f, ctx.frame))
        && matches!(this_val, Value::Object(_) | Value::Undefined | Value::Null)
    {
        register_target(interp, &callee)
    } else {
        None
    };
    if method_call {
        // Fused calls used to park the entire operation. Do not split a
        // protected call or a protected callee across the native boundary:
        // pending VM completions must reach the original catch unchanged.
        let Some((fid, _)) = target.as_ref() else { return vm_op_inner(ctx, pc) };
        if !func.handlers.is_empty()
            || module.functions.get(*fid).is_none_or(|f| !f.handlers.is_empty())
        {
            return vm_op_inner(ctx, pc);
        }
    }
    // Keep the old argument copy in the control arm for matched ablation.
    let _argument_sample = if PROFILE { Some(HelperSample::<7>::nested()) } else { None };
    let copied = if DIRECT { None } else { Some(args.clone()) };
    let args = copied.as_ref().unwrap_or(args);
    let mut argv = Vec::new();
    if target.is_none() {
        argv.reserve(args.len());
        for &r in args {
            let Some(v) = ctx.reg(r) else { return ST_DECLINE };
            argv.push(v);
        }
    }

    drop(_argument_sample);
    // ---- native-to-native fast path --------------------------------------
    if let Some(fid) = target.as_ref().map(|t| t.0).or_else(|| closure_fid_debug(interp, &callee)) {
        // An arrow has [[Call]] but not [[Construct]]: `new` keeps the VM.
        let arrow = is_new && module.functions.get(fid)
            .map(|f| crate::vm::helpers::has_arrow_marker(&f.name))
            .unwrap_or(true);
        if !(is_new && arrow) {
            // A body the runtime park latch demoted is executed by the JX-VM,
            // exactly like a body the emitter refused (`entry_of` → `None`
            // falls through to `vm_op_inner` below).
            let demoted = (&*ctx.unit).is_demoted(fid);
            if let Some(entry) = ctx.entry_of(fid).filter(|_| !demoted) {
                (&*ctx.unit).note_native_call(fid);
                if call_trace_this_call() {
                    bl_trace!("DBG jx_bl_call: NATIVE PATH fid={} entry={:x}", fid, entry);
                }
                // `new F()`: a fresh instance whose prototype is F.prototype.
                //
                // A Rust local is **not** a GC root, and the prototype
                // lookup below can allocate (and therefore collect), which
                // would leave both the instance and the callee pointing at
                // a relocated object. The instance is pinned across the
                // setup; the callee is re-read from its register, which the
                // collector remaps in place.
                let this_obj = if is_new {
                    let t = match interp.vm_new_object() {
                        Ok(t) => t,
                        Err(_) => return vm_op_inner(ctx, pc),
                    };
                    let pin = match &t {
                        Value::Object(o) => interp.heap.pin_root(*o),
                        _ => None,
                    };
                    let proto = interp
                        .vm_get_prop(callee.clone(), Value::String("prototype".into()));
                    // Refresh both from their roots: the lookup may have
                    // moved them.
                    let callee = ctx.reg(callee_reg).unwrap_or_else(|| callee.clone());
                    let t = match pin {
                        Some(r) => {
                            let moved = interp.heap.resolve_root(r).map(Value::Object);
                            interp.heap.release_root(r);
                            moved.unwrap_or(t)
                        }
                        None => t,
                    };
                    if let Ok(Value::Object(p)) = proto {
                        if interp.vm_set_proto(t.clone(), Value::Object(p)).is_err() {
                            return vm_op_inner(ctx, pc);
                        }
                    }
                    Some(t)
                } else {
                    None
                };
                let (this_arg, ctor_this) = match &this_obj {
                    Some(t) => (t.clone(), Some(t.clone())),
                    None => (this_val, None),
                };
                // The prototype lookup above can run guest code (an
                // accessor), which pushes frames and can move this one.
                if is_new && !ctx.refresh_frame() {
                    return ST_DECLINE;
                }
                let from_regs = target.is_some();
                if let Some((_, env)) = target {
                    let flags = interp.call_flags_for(fid);
                    if flags.is_gen || flags.is_async {
                        return vm_op_inner(ctx, pc);
                    }
                    let keep_arguments = (&(*ctx.unit).argument_retention).get(fid).copied();
                    let _prepare_sample = if PROFILE { Some(HelperSample::<6>::nested()) } else { None };
                    if interp.prepare_register_call(module, callee, this_arg, fid, env, args, keep_arguments).is_err() {
                        return vm_op_inner(ctx, pc);
                    }
                    bump(&C_REGISTER_CALLS);
                    if method_call { bump(&C_REGISTER_METHODS); }
                } else if interp.prepare_call(module, callee, this_arg, ctor_this, argv).is_err() {
                    return vm_op_inner(ctx, pc);
                }
                // The callee's suspended completions live on the unit's
                // parallel stack, one slot per Tier-1 frame.
                (*ctx.unit).pending_native.borrow_mut().push(NativePending::default());
                let frame = match interp.frames.last_mut() {
                    Some(f) => f as *mut Frame,
                    None => return ST_DECLINE,
                };
                let unit = &mut *ctx.unit;
                let consts = unit.consts_ptr(fid);
                let mut sub = NativeCtx::new(
                    interp as *mut Interpreter,
                    module as *const BytecodeModule,
                    frame,
                    consts,
                    ctx.entries,
                    ctx.entries_len as usize,
                    ctx.unit,
                );
                let f: extern "C" fn(*mut NativeCtx) -> i64 = std::mem::transmute(entry);
                let status = {
                    let _guest_sample = if PROFILE { Some(HelperSample::<10>::nested()) } else { None };
                    f(&mut sub as *mut NativeCtx)
                };
                let _sync_sample = if PROFILE { Some(HelperSample::<9>::nested()) } else { None };
                // ---- callee (depth >= 2) tail handoff ------------------------
                // The JX-VM ran **this** activation's frame to completion inside
                // the park (`tail_handoff` -> `resume_baseline_tail_to`, bounded
                // to `depth-1`) and already popped and recycled it, so:
                //   * the frame below is back on top: do NOT pop it again, and do
                //     NOT read `instance` from it (it is the caller's, not the
                //     callee's);
                //   * the completion is the VM's own and is taken exactly once,
                //     here — `finish_call` never ran for it. `finish_call` is
                //     what would write this native caller's `regs[dst]` and
                //     `step()` its PC, i.e. the double-apply this delivery point
                //     exists to prevent.
                // `pending_native` is popped exactly once, matching the slot this
                // activation pushed above.
                let handoff = (*ctx.unit).callee_handoff.borrow_mut().take();
                if let Some(h) = handoff {
                    (*ctx.unit).pending_native.borrow_mut().pop();
                    bump(&C_NATIVE_CALLS);
                    // `prepare_*call` pushed a frame, which can reallocate
                    // `interp.frames` and move this activation's `Frame`: take
                    // the pointer again before touching the context.
                    if !ctx.refresh_frame() {
                        return ST_DECLINE;
                    }
                    // `[[Construct]]` re-derives its result from the callee
                    // frame's `ctor_this` (below), which the stop point
                    // deliberately does not reach. `tail_handoff` refuses those
                    // frames, so this is unreachable — fail closed instead of
                    // guessing an instance.
                    debug_assert!(!is_new, "a `new` call must never be handed off");
                    if is_new {
                        return ST_DECLINE;
                    }
                    return match h {
                        CalleeHandoff::Returned(v) => {
                            if ctx.set_reg(dst, v) {
                                ST_OK
                            } else {
                                ST_DECLINE
                            }
                        }
                        // The caller's own throw dispatch re-raises the exact
                        // value at this call site (`may_throw_here(Call)` gives
                        // every protected call site a throw-bail stub), so a
                        // `throw` through the callee reaches the caller's
                        // `try`/`catch`/`finally` unchanged.
                        CalleeHandoff::Thrown(t) => {
                            ctx.thrown = t;
                            ST_THROWN
                        }
                        // Unreachable by construction (nothing runs unless every
                        // precondition held): a thrown error, never a value.
                        CalleeHandoff::Engine(e) => {
                            ctx.thrown = Value::String(e.into());
                            ST_THROWN
                        }
                    };
                }
                // The constructed instance, read back from the callee frame
                // (a GC root the collector remaps in place) rather than from
                // the Rust local above, which a collection during the call
                // would have left stale.
                let instance = interp.frames.last().and_then(|f| f.ctor_this.clone());
                if let Some(mut frame) = interp.frames.pop() {
                    if from_regs { interp.recycle_guest_buffers(&mut frame); }
                }
                (*ctx.unit).pending_native.borrow_mut().pop();
                bump(&C_NATIVE_CALLS);
                // `prepare_call` pushed a frame, which can reallocate
                // `interp.frames` and move this activation's `Frame`: take
                // the pointer again before touching the context.
                if !ctx.refresh_frame() {
                    return ST_DECLINE;
                }
                if status == ST_COMPLETED || status == ST_OK {
                    let v = sub.result;
                    if is_new {
                        bl_trace!("DBG new-call result={:?} instance={:?}", v, instance);
                    }
                    // ES [[Construct]]: an object result wins, an ordinary
                    // base constructor's primitive return is ignored.
                    let result = match &instance {
                        Some(t) => {
                            if is_object_result(interp, &v) {
                                v
                            } else {
                                t.clone()
                            }
                        }
                        None => v,
                    };
                    if !ctx.set_reg(dst, result) {
                        return ST_DECLINE;
                    }
                    return ST_OK;
                }
                if status == ST_THROWN {
                    ctx.thrown = sub.thrown;
                }
                return status;
            }
        } else {
            if call_trace_this_call() {
                bl_trace!("DBG jx_bl_call: NO ENTRY for fid={}", fid);
            }
        }
    } else {
        if call_trace_this_call() {
            bl_trace!("DBG jx_bl_call: ARROW NEW - fallback");
        }
    }

    // ---- everything else: the VM performs the call ------------------------
    if call_trace_this_call() {
        bl_trace!("DBG jx_bl_call: FALLBACK TO VM");
    }
    vm_op_inner(ctx, pc)
}

/// The function id behind a callable value, when it is a guest closure.
fn closure_fid(interp: &Interpreter, v: &Value) -> Option<usize> {
    match v {
        Value::Closure { func, .. } => Some(*func),
        Value::Object(o) if crate::vm::helpers::is_closure(&interp.heap, *o) => {
            let h = heap_get(&interp.heap, *o).ok()?;
            match h.fields.first()? {
                Value::Int(i) if *i >= 0 => Some(*i as usize),
                Value::Float(f) if f.is_finite() && *f >= 0.0 && f.fract() == 0.0 => {
                    Some(*f as usize)
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// The function id behind a callable value, when it is a guest closure (debug version).
fn closure_fid_debug(interp: &Interpreter, v: &Value) -> Option<usize> {
    let result = closure_fid(interp, v);
    if call_trace_this_call() {
        bl_trace!("DBG closure_fid: value={:?} -> {:?}", v, result);
    }
    result
}

/// ES [[Construct]]'s "is an object" test (`Interpreter::reflect_object`).
fn is_object_result(interp: &Interpreter, v: &Value) -> bool {
    matches!(v, Value::Object(_) | Value::Closure { .. } | Value::BuiltinMethod { .. })
        && crate::vm::helpers::bigint_digits(&interp.heap, v).is_none()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod admission_tests {
    use super::*;

    fn func_with(name: &str, blocks: Vec<Vec<Instr>>) -> BytecodeFunction {
        BytecodeFunction {
            name: name.into(),
            param_count: 0,
            register_count: 16,
            constants: Vec::new(),
            blocks: blocks
                .into_iter()
                .map(|instrs| crate::vm::Block { instrs })
                .collect(),
            handlers: Vec::new(),
            markers: Vec::new(),
            src_map: Vec::new(),
        }
    }

    /// The parked operation runs as the synthetic body, so that body must carry
    /// the *caller's* strictness — the VM's `cur_strict` reads the running
    /// frame's function name marker, and without it every strict-mode rule
    /// inside a parked operation (a write to a non-writable own property, an add
    /// to a non-extensible object, `delete` of a non-configurable one, a Proxy
    /// trap that answers `false`) was answered as the SLOPPY no-op on the
    /// native tier. Measured against node 22.24.0 and `--tier=vm-only`: a strict
    /// `o.x = 2` on `{value:1,writable:false}` printed `no-throw:1` natively and
    /// `TypeError:1` on both oracles.
    #[test]
    fn the_parked_body_carries_the_callers_strictness() {
        for (strict, label) in [(false, "sloppy"), (true, "strict")] {
            let base_name = crate::vm::helpers::encode_fn_meta("f", 1, strict);
            let f = func_with(
                &base_name,
                vec![vec![Instr::Undef { dst: 0 }, Instr::Ret { val: 0 }]],
            );
            let module = BytecodeModule {
                version: crate::vm::bytecode::BYTECODE_VERSION,
                functions: vec![f],
                entry: 0,
            };
            let merged = build_resume_module(&module, &module.functions[0], Pc::new(0, 0), false)
                .expect("resume module");
            let synth = merged.functions.last().expect("synthetic body");
            match crate::vm::helpers::decode_fn_meta(&synth.name) {
                Some((disp, _, body_strict, _)) => {
                    assert!(strict, "{label}: a sloppy caller must keep the bare name");
                    assert!(body_strict, "{label}: the parked body must stay strict");
                    assert_eq!(disp.as_str(), SYNTHETIC_OP_NAME);
                }
                None => {
                    assert!(!strict, "{label}: a strict caller needs the meta marker");
                    assert_eq!(synth.name.as_str(), SYNTHETIC_OP_NAME);
                }
            }
        }
    }

    /// A program that writes `o.x = 2` from a function and completes with
    /// `o.x`, so the completion value also pins whether the rejected write
    /// changed the property.
    fn store_program(strict: bool, setup: &str) -> String {
        format!(
            "{}\nfunction setX(o){{ o.x = 2; }}\n{}\nsetX(o);\no.x;\n",
            if strict { "\"use strict\";" } else { "" },
            setup
        )
    }

    fn module_from_source(src: &str) -> BytecodeModule {
        let toks = crate::frontend::lexer::tokenize(src).expect("tokenize");
        let prog = crate::frontend::parser::Parser::new(toks, true)
            .parse_program()
            .expect("parse");
        crate::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&prog)
            .expect("lower")
            .module
    }

    fn run_vm_only(src: &str) -> Result<Value, String> {
        let module = module_from_source(src);
        let mut vm = Interpreter::new();
        vm.run(&module)
    }

    fn run_tier1(src: &str) -> (Result<Value, String>, BaselineStats) {
        let module = module_from_source(src);
        let mut unit = CompiledUnit::compile(&module).expect("Tier-1 compile");
        let mut vm = Interpreter::new();
        let out = unit.run_program(&mut vm);
        (out, unit.stats())
    }

    /// The tail-handoff policy: a park budget *and* a measured share.
    #[test]
    fn tail_handoff_policy_needs_both_a_budget_and_a_measured_share() {
        let budget = TAIL_HANDOFF_PARKS;
        // Below the budget a body keeps its native code, however it parks.
        assert!(!should_hand_off_tail(budget - 1, 0, budget));
        // At the budget with parks dominating the native work: hand off.
        assert!(should_hand_off_tail(budget, 1, budget));
        assert!(should_hand_off_tail(
            budget,
            u64::from(budget) * DEMOTE_RATE,
            budget
        ));
        // At the budget but with millions of native operations per park: a
        // park is 20–80× a native operation, so this body is not losing.
        assert!(!should_hand_off_tail(
            budget,
            u64::from(budget) * DEMOTE_RATE + 1,
            budget
        ));
    }

    /// The `out` global of a finished run, rendered — the completion value of
    /// a `<main>` body is always `undefined`, so the answer is read from the
    /// realm's global record exactly like `tests/baseline_native.rs` does.
    fn out_global(vm: &Interpreter) -> String {
        let Some(Value::Object(g)) = vm.global_env.clone() else {
            return "<no realm>".into();
        };
        let Ok(h) = crate::vm::helpers::heap_get(&vm.heap, g) else {
            return "<no record>".into();
        };
        let Some(shape) = vm.heap.get_shape(h.shape_id) else {
            return "<no shape>".into();
        };
        match shape.field_names.iter().position(|n| n == "out") {
            Some(i) => h
                .fields
                .get(i)
                .map(|v| format!("{v:?}"))
                .unwrap_or_else(|| "<missing field>".into()),
            None => "<no out>".into(),
        }
    }

    /// The bottom-frame tail handoff: a single-activation program whose parks
    /// dominate its work hands the rest of its frame to the JX-VM **once**,
    /// and answers exactly what the VM answers.
    ///
    /// The program is the measured shape (`bench/jx/micro/strings.js`): a
    /// `<main>` loop whose every iteration delegates an operation the emitter
    /// has no lane for — here `t.charAt(...)`, a method call on a *primitive*
    /// string receiver, which the guarded lanes cannot take.
    #[test]
    fn tail_handoff_runs_the_rest_of_a_park_dominated_bottom_frame_on_the_vm() {
        let src = "var t = \"abcdef\";\n\
                   var n = 0;\n\
                   for (var i = 0; i < 400; i++) { n = n + t.charAt(i & 3); }\n\
                   var out = n;\n";
        let module = module_from_source(src);
        let entry = module.entry as usize;

        let mut vm_only = Interpreter::new();
        vm_only.run(&module).expect("the VM must run it");
        let want = out_global(&vm_only);

        // Arm 1 — the historical per-operation park (runtime admission off, so
        // the handoff is off: it is the entry-frame half of that policy).
        let mut off = CompiledUnit::compile(&module).expect("Tier-1 compile");
        let mut vm = Interpreter::new();
        off.run_program(&mut vm)
            .expect("the per-operation arm must run");
        let off_out = out_global(&vm);
        let off_parks = off.park_calls.get(entry).map_or(0, |c| c.get());

        // Arm 2 — the same program with runtime admission enabled.
        let mut on = CompiledUnit::compile(&module).expect("Tier-1 compile");
        on.enable_demote_latch();
        let handoffs_before = tail_handoffs();
        let mut vm = Interpreter::new();
        on.run_program(&mut vm).expect("the handoff arm must run");
        let on_out = out_global(&vm);
        let on_parks = on.park_calls.get(entry).map_or(0, |c| c.get());

        if off_parks < 100 {
            // The premise is "this program parks on every iteration". A future
            // lane that answers `t.charAt` natively would remove it; say so
            // instead of asserting a number that no longer means anything.
            eprintln!(
                "SKIP tail_handoff_...: the per-operation arm parked only {off_parks} times"
            );
            return;
        }
        assert_eq!(off_out, want, "park arm answer");
        assert_eq!(on_out, want, "handoff arm answer");
        assert!(
            tail_handoffs() > handoffs_before,
            "the tail handoff never fired (parks={off_parks})"
        );
        assert!(
            on_parks <= tail_handoff_parks(),
            "the handoff did not stop the per-operation parks: {on_parks} parks against \
             {off_parks} in the per-operation arm (budget {})",
            tail_handoff_parks()
        );
        assert!(
            on_parks * 4 < off_parks,
            "the handoff arm parked {on_parks} times against {off_parks}"
        );
    }

    /// The **callee** (depth >= 2) handoff: a park-dominated body that is
    /// *called* — not the bottom frame — hands its remaining execution to the
    /// JX-VM and its completion is delivered at the caller's own call site.
    ///
    /// This is the measured headline: `bench/strings.js` is 73.4 s default
    /// against 4.64 s vm-only, 99.7 % of the gap at depth >= 2 (the identical
    /// loop written directly in `<main>` — depth 1 — costs 323 ms and the
    /// bottom-frame form already fixes it). Without this form a nesting depth
    /// of one changes the cost of the same work by 11×.
    ///
    /// The assertions are about *delivery*: the answer must equal the VM's
    /// exactly (a lost or double-applied callee completion would differ), the
    /// callee handoff must have fired, and no sub-run may have failed closed
    /// (`handoff_engine_failures` = 0 — an `Engine` is a bug signal, not a
    /// fallback).
    ///
    /// The whole measurement runs on a **fresh thread**: the counters and the
    /// admission denominator are thread-local, and `libtest` runs every test on
    /// one thread, so by the time this test runs the process-wide
    /// `helper_calls` that `should_hand_off_tail` divides by already holds the
    /// work of dozens of earlier tests and the admission test cannot fire. A
    /// fresh thread is exactly the production condition (a process running one
    /// program: `helper_calls` starts at zero), and it keeps this test's own
    /// arms from poisoning each other.
    #[test]
    fn callee_handoff_completes_a_nested_park_dominated_frame_on_the_vm() {
        // `hashIt` parks on every iteration at depth 3 (called from `wrap`, at
        // depth 2, called from `<main>`); `wrap` then parks in its own loop at
        // depth 2. So both delivery depths are exercised — D = 3 delivers into
        // `wrap`'s `call_inner`, D = 2 delivers into `<main>`'s — and the answer
        // depends on every character read, so a lost or doubled call is visible.
        let src = "var t = \"abcdef\";\n\
                   var n = 0;\n\
                   function hashIt(k) {\n\
                     var s = 0;\n\
                     for (var i = 0; i < 400; i++) { s = s + t.charCodeAt((i + k) & 3); }\n\
                     return s;\n\
                   }\n\
                   function wrap(k) {\n\
                     var a = hashIt(k);\n\
                     var b = 0;\n\
                     for (var i = 0; i < 400; i++) { b = b + t.charCodeAt((i + k + 1) & 3); }\n\
                     return a + b;\n\
                   }\n\
                   for (var j = 0; j < 20; j++) { n = n + wrap(j); }\n\
                   var out = n + \":\" + wrap(7);\n"
            .to_string();
        // (want, off_out, off_parks, on_out, on_parks, callee_handoffs, engines)
        let measured = std::thread::spawn(move || {
            let module = module_from_source(&src);
            let mut vm_only = Interpreter::new();
            vm_only.run(&module).expect("the VM must run it");
            let want = out_global(&vm_only);

            // Arm 2 FIRST — runtime admission on, on a thread whose
            // `helper_calls` is still ~0, so the admission rule sees this
            // program's own parks only (the production condition).
            let mut on = CompiledUnit::compile(&module).expect("Tier-1 compile");
            on.enable_demote_latch();
            let on_before = on.stats().vm_op_calls;
            let mut vm = Interpreter::new();
            on.run_program(&mut vm).expect("the handoff arm must run");
            let on_out = out_global(&vm);
            let on_parks = on.stats().vm_op_calls - on_before;
            let handoffs = callee_handoffs();
            let engines = handoff_engine_failures();

            // Arm 1 — runtime admission off: no handoff of any form.
            let mut off = CompiledUnit::compile(&module).expect("Tier-1 compile");
            let off_before = off.stats().vm_op_calls;
            let mut vm = Interpreter::new();
            off.run_program(&mut vm)
                .expect("the per-operation arm must run");
            let off_out = out_global(&vm);
            let off_parks = off.stats().vm_op_calls - off_before;
            (want, off_out, off_parks, on_out, on_parks, handoffs, engines)
        })
        .join()
        .expect("the measurement thread must not panic");
        let (want, off_out, off_parks, on_out, on_parks, handoffs, engines) = measured;

        assert_eq!(off_out, want, "the per-operation arm's answer");
        assert_eq!(on_out, want, "the handoff arm's answer");
        if off_parks < 1_000 {
            // The premise is "this body parks on every iteration". A future
            // native lane for `charAt`/`charCodeAt` would remove it; say so
            // instead of asserting a number that no longer means anything.
            eprintln!(
                "SKIP callee_handoff_...: the per-operation arm parked only {off_parks} times"
            );
            return;
        }
        assert!(
            handoffs > 0,
            "the callee handoff never fired (per-operation arm parked {off_parks} times, \
             handoff arm {on_parks})"
        );
        assert!(
            on_parks * 4 < off_parks,
            "the callee handoff parked {on_parks} times against {off_parks}"
        );
        assert_eq!(
            engines, 0,
            "a callee sub-run failed closed (an `Engine` is a bug, not a fallback)"
        );
    }

    /// The primitive-String `length` lane: every string shape must answer the
    /// VM's own code-unit count, and the lane must actually engage (a park
    /// would answer the same thing, so the hit counter is what proves the lane
    /// ran).
    #[test]
    fn primitive_string_length_is_answered_natively() {
        // ASCII, empty, Latin-1 (é is one unit), a surrogate PAIR (2 units
        // each), an ill-formed lone surrogate, and a rope built by `+`.
        let src = "var a = \"abcdef\";\n\
                   var b = \"\";\n\
                   var c = \"\u{e9}\u{e9}\u{e9}\";\n\
                   var d = \"\u{1F600}\u{1F600}\";\n\
                   var e = \"\\uD800\";\n\
                   var r = a;\n\
                   for (var i = 0; i < 40; i++) { r = r + a; }\n\
                   var n = 0;\n\
                   for (var k = 0; k < 100; k++) {\n\
                     n = n + a.length + b.length + c.length + d.length + e.length + r.length;\n\
                   }\n\
                   var out = n;\n";
        let module = module_from_source(src);
        let mut vm_only = Interpreter::new();
        vm_only.run(&module).expect("the VM must run it");
        let want = out_global(&vm_only);

        let mut unit = CompiledUnit::compile(&module).expect("Tier-1 compile");
        let hits_before = C_STR_LENGTH_HITS.value();
        let mut vm = Interpreter::new();
        unit.run_program(&mut vm).expect("Tier-1 must run it");
        let got = out_global(&vm);
        assert_eq!(got, want, "native and VM disagree on the code-unit counts");
        // Six reads per iteration, 100 iterations; an ill-formed receiver (a
        // lone surrogate, if the parser stores one as `Utf16String`) declines
        // by design, so require the clear majority rather than all six.
        assert!(
            C_STR_LENGTH_HITS.value() - hits_before >= 400,
            "the primitive-String length lane answered only {} of 600 reads",
            C_STR_LENGTH_HITS.value() - hits_before
        );
    }

    /// The whole chain, not only the name marker: a STRICT write the spec
    /// rejects must reach the native dispatch as the VM's own `TypeError` —
    /// the parked operation raises it inside the shared runtime, the synthetic
    /// catch-all hands the thrown value back, and the native dispatch re-raises
    /// it at the parked PC — while the SLOPPY twin stays the silent no-op the
    /// spec asks for (no over-throw).
    ///
    /// Before the synthetic body carried the caller's strictness every case
    /// below answered `no-throw` on the native tier and `TypeError` on the VM
    /// and node 22.24.0. The `vm_op_calls` assertion is what ties the answer to
    /// the shared runtime, so a native lane that quietly answered the store
    /// itself could not satisfy this test.
    #[test]
    fn strict_store_failures_raise_the_vms_typeerror_on_the_native_tier() {
        // (label, setup) — `o` is the receiver, `setX(o)` writes `o.x = 2`.
        let cases = [
            (
                "own non-writable",
                "var o={};Object.defineProperty(o,\"x\",{value:1,writable:false});",
            ),
            ("add on non-extensible", "var o={};Object.preventExtensions(o);"),
            (
                "inherited non-writable",
                "var p={};Object.defineProperty(p,\"x\",{value:1,writable:false});var o=Object.create(p);",
            ),
            ("frozen", "var o={};Object.freeze(o);"),
        ];
        for (label, setup) in cases {
            let strict = store_program(true, setup);
            let vm_err = run_vm_only(&strict).expect_err(&format!("{label}: the VM must raise"));
            let (native, stats) = run_tier1(&strict);
            let native_err =
                native.expect_err(&format!("{label}: Tier-1 must raise the VM's TypeError"));
            assert!(vm_err.contains("TypeError"), "{label}: vm said {vm_err}");
            assert_eq!(
                native_err, vm_err,
                "{label}: the native tier must raise the VM's exact error"
            );
            assert!(
                stats.vm_op_calls > 0,
                "{label}: the store must be answered by the shared runtime, stats={stats:?}"
            );

            let sloppy = store_program(false, setup);
            let vm_ok =
                run_vm_only(&sloppy).expect(&format!("{label}: the sloppy VM must not raise"));
            let (native_ok, _) = run_tier1(&sloppy);
            let native_ok =
                native_ok.expect(&format!("{label}: the sloppy native tier must not raise"));
            assert_eq!(
                format!("{native_ok:?}"),
                format!("{vm_ok:?}"),
                "{label}: a sloppy write stays the silent no-op"
            );
        }
    }

    /// A float condition carrying `-0` is falsy on the native tier, in every
    /// branch form — the seven-shape regression for the bit-pattern test.
    ///
    /// `emit_float_truthiness` answered `ToBoolean(number)` by testing the
    /// payload's **bit pattern** (`test rdx, rdx`). `-0.0` *is*
    /// `0x8000_0000_0000_0000`, so the test said "non-zero" and every float
    /// condition holding `-0` took the true arm, while node, the JX-VM
    /// (`runtime/coercion.rs:44`) and the compiled arm
    /// (`fcmp one <v>, 0.0`) all take the false one. `NaN` was caught by the
    /// `comisd`/`jp` above the bug, so only the signed zero was wrong — on
    /// `if`, `?:`, `while`, `&&`, `||`, `!` and `!!` alike, because all three
    /// of `Jcc`, `Not` and `ToBoolean` read their answer off that one helper.
    ///
    /// The answers are compared as **values**, through the `out` global, not
    /// through `print`: a `<main>` body's completion value is always
    /// `undefined`, so a `print`-only body would compare `undefined` to
    /// `undefined` and could not fail.
    #[test]
    fn a_negative_zero_condition_is_falsy_on_the_native_tier() {
        for src in [
            "function g(v){ if (v) { return 1; } return 0; } var out = g(-0);",
            "function g(v){ return v ? 1 : 0; } var out = g(-0);",
            "function g(v){ var n = 0; while (v) { n = 1; break; } return n; } var out = g(-0);",
            "function g(v){ if (v && 1) { return 1; } return 0; } var out = g(-0);",
            "function g(v){ if (v || 0) { return 1; } return 0; } var out = g(-0);",
            "function g(v){ if (!v) { return 0; } return 1; } var out = g(-0);",
            "function g(v){ if (!!v) { return 1; } return 0; } var out = g(-0);",
            "function g(v){ return v ? 1 : 0; } var out = g(0 / 0);",
            // `-0` is not only the literal: arithmetic, a typed-array element
            // and a float field all reach the same predicate.
            "function g(v){ if (v) { return 1; } return 0; } var out = g(0 * -1);",
            "function g(v){ if (v) { return 1; } return 0; } var t = new Float64Array(1); t[0] = -0; var out = g(t[0]);",
            "function g(v){ if (v) { return 1; } return 0; } var o = { x: 1 }; o.x = 0 * -1; var out = g(o.x);",
            // controls: the two other falsy numbers and a truthy one
            "function g(v){ if (v) { return 1; } return 0; } var out = g(0);",
            "function g(v){ if (v) { return 1; } return 0; } var out = g(0.5 - 0.5);",
            "function g(v){ if (v) { return 1; } return 0; } var out = g(-1);",
        ] {
            let module = module_from_source(src);
            let mut vm_only = Interpreter::new();
            vm_only.run(&module).expect("the VM must run it");
            let want = out_global(&vm_only);

            let mut unit = CompiledUnit::compile(&module).expect("Tier-1 compile");
            let mut vm = Interpreter::new();
            unit.run_program(&mut vm).expect("Tier-1 must run it");
            let got = out_global(&vm);
            let stats = unit.stats();
            assert!(
                stats.functions_compiled > 0 && stats.native_calls > 0,
                "{src}: the body must be native, stats={stats:?}"
            );
            assert_eq!(got, want, "{src}");
        }
    }

    /// The same `-0` value through the **comparison** lanes: `emit_cmp` must
    /// answer by value, so `-0 === 0`, `-0 == 0`, `NaN === NaN` and every
    /// ordering agree with the VM, and `1/-0` stays `-Infinity`.
    ///
    /// The audit that found the truthiness bug also walked every `test`/`cmp`
    /// on a payload in `emitter.rs`; the comparison lanes were already
    /// `ucomisd`-based and tag-guarded, so these cases pin the behaviour rather
    /// than repair it.
    #[test]
    fn a_negative_zero_compares_by_value_on_the_native_tier() {
        for src in [
            "var out = ((0 * -1) === 0) ? 1 : 0;",
            "var out = ((0 * -1) == 0) ? 1 : 0;",
            "var out = ((0.5 - 0.5) === (0 * -1)) ? 1 : 0;",
            "var out = ((0 / 0) === (0 / 0)) ? 1 : 0;",
            "var out = ((0 / 0) == (0 / 0)) ? 1 : 0;",
            "var out = ((0 / 0) !== (0 / 0)) ? 1 : 0;",
            "var out = ((0 / 0) < 1) ? 1 : 0;",
            "var out = ((0 / 0) >= 1) ? 1 : 0;",
            "var out = ((0 * -1) < 0) ? 1 : 0;",
            "var out = ((0 * -1) <= 0) ? 1 : 0;",
            "var out = (1 / (0 * -1) < 0) ? 1 : 0;",
            "var out = (1 / (0.5 - 0.5) < 0) ? 1 : 0;",
            "var q = 1 / (0 * -1); var out = q;",
            "var t = new Float64Array(1); t[0] = -0; var out = 1 / t[0];",
            "var out = (1 === 0.5 + 0.5) ? 1 : 0;",
            "var out = (\"1\" === 1) ? 1 : 0;",
            "var out = (true === 1) ? 1 : 0;",
        ] {
            let module = module_from_source(src);
            let mut vm_only = Interpreter::new();
            vm_only.run(&module).expect("the VM must run it");
            let want = out_global(&vm_only);

            let mut unit = CompiledUnit::compile(&module).expect("Tier-1 compile");
            let mut vm = Interpreter::new();
            unit.run_program(&mut vm).expect("Tier-1 must run it");
            let got = out_global(&vm);
            assert_eq!(got, want, "{src}");
        }
    }

    /// The delegated families are exactly the opcodes with no emitter lane; the
    /// native-fast ones must not be counted, or a native-good body (a dense
    /// read loop, an arithmetic kernel) would be declined for no reason.
    #[test]
    fn the_park_set_is_the_unlowered_family() {
        for op in [
            Opcode::DefineField,
            Opcode::DelProp,
            Opcode::HasProp,
            Opcode::GetIterator,
            Opcode::IteratorDone,
            Opcode::EnumKeys,
            Opcode::CallMethod,
            Opcode::PushWithEnv,
            Opcode::InstanceOf,
            Opcode::NewClass,
        ] {
            assert!(parks_on_the_vm(op), "{op:?} must be a delegated operation");
        }
        for op in [
            Opcode::Add,
            Opcode::GetPropConst,
            Opcode::SetPropConst,
            Opcode::GetElem,
            Opcode::NewObject,
            Opcode::Call,
            Opcode::CallThis,
            Opcode::CallMethodConst,
            Opcode::Jcc,
            Opcode::LoopPoll,
            Opcode::Mov,
            Opcode::ToNumeric,
        ] {
            assert!(!parks_on_the_vm(op), "{op:?} has a native lowering");
        }
    }

    /// A churn body — a property add and a delete inside a hot loop — is
    /// park-dominated: native execution would pay two 77–88 µs parks per
    /// iteration where the VM pays ~1 µs per operation.
    #[test]
    fn churn_loop_is_park_dominated() {
        let f = func_with(
            "<main>",
            vec![
                vec![Instr::NewObject { dst: 0 }, Instr::Jmp { target: 1 }],
                vec![
                    Instr::NewObject { dst: 1 },
                    Instr::DefineField { obj: 1, key: 2, val: 3 },
                    Instr::SetPropConst { dst: 4, obj: 1, key: 0, val: 3 },
                    Instr::GetPropConst { dst: 5, obj: 1, key: 0 },
                    Instr::Add { dst: 6, a: 6, b: 5 },
                    Instr::DelProp { dst: 7, obj: 1, key: 2 },
                    Instr::LoopPoll { target: 1 },
                ],
            ],
        );
        let est = estimate_function(&f);
        assert!(est.weighted_parks >= ADMISSION_MIN_PARKS, "{est:?}");
        assert!(
            est.park_dominated(ADMISSION_SHARE_PERMILLE),
            "churn loop must be declined to the VM: {est:?}"
        );
        // Loop weighting: the 7-instruction loop body counts ×8, the prologue ×1.
        assert_eq!(est.weighted_ops, 2 + 7 * LOOP_WEIGHT);
        assert_eq!(est.weighted_parks, 2 * LOOP_WEIGHT);
        assert_eq!(est.loop_blocks, 1);
    }

    /// The native-good shapes must stay admitted: an arithmetic loop (the
    /// kernels), a dense array read, a plain-call loop and a property-store
    /// loop (`new Pt`) contain no delegated operation at all.
    #[test]
    fn native_good_bodies_are_admitted() {
        let kernels = func_with(
            "<main>",
            vec![
                vec![Instr::Const { dst: 0, k: 0 }, Instr::Jmp { target: 1 }],
                vec![
                    Instr::Add { dst: 0, a: 0, b: 1 },
                    Instr::Lt { dst: 2, a: 0, b: 3 },
                    Instr::Jcc { cond: 2, target: 1 },
                    Instr::Ret { val: 0 },
                ],
            ],
        );
        assert!(!estimate_function(&kernels).park_dominated(ADMISSION_SHARE_PERMILLE));

        let dense_read = func_with(
            "read",
            vec![
                vec![Instr::Const { dst: 0, k: 0 }, Instr::Jmp { target: 1 }],
                vec![
                    Instr::GetElem { dst: 1, arr: 2, idx: 0 },
                    Instr::Add { dst: 3, a: 3, b: 1 },
                    Instr::NumericStep { dst: 0, src: 0, inc: true },
                    Instr::LoopPoll { target: 1 },
                ],
            ],
        );
        assert!(!estimate_function(&dense_read).park_dominated(ADMISSION_SHARE_PERMILLE));

        let property_store = func_with(
            "Pt",
            vec![vec![
                Instr::SetPropConst { dst: 0, obj: 1, key: 0, val: 2 },
                Instr::SetPropConst { dst: 0, obj: 1, key: 1, val: 3 },
                Instr::GetThis { dst: 1 },
                Instr::Ret { val: 0 },
            ]],
        );
        let est = estimate_function(&property_store);
        assert_eq!(est.weighted_parks, 0, "{est:?}");
        assert!(!est.park_dominated(ADMISSION_SHARE_PERMILLE));
    }

    /// A delegated operation in *cold* straight-line code does not make a body
    /// park-dominated: the loop-weighted share, not the raw count, decides.
    #[test]
    fn a_cold_delegated_op_does_not_decline_a_hot_native_loop() {
        let f = func_with(
            "<main>",
            vec![
                vec![
                    Instr::NewObject { dst: 9 },
                    Instr::HasProp { dst: 8, obj: 9, key: 7 },
                    Instr::Jmp { target: 1 },
                ],
                vec![
                    Instr::Add { dst: 0, a: 0, b: 1 },
                    Instr::Add { dst: 0, a: 0, b: 1 },
                    Instr::Add { dst: 0, a: 0, b: 1 },
                    Instr::Add { dst: 0, a: 0, b: 1 },
                    Instr::Lt { dst: 2, a: 0, b: 3 },
                    Instr::Jcc { cond: 2, target: 1 },
                ],
            ],
        );
        let est = estimate_function(&f);
        // 1 weighted park against 3 + 6*8 = 51 weighted ops = 19 ‰.
        assert_eq!(est.weighted_parks, 1);
        assert_eq!(est.weighted_ops, 51);
        assert_eq!(est.share_permille, 19);
        assert!(!est.park_dominated(ADMISSION_SHARE_PERMILLE));
        // The share alone is not enough: the `ADMISSION_MIN_PARKS` floor keeps
        // one cold delegated site from declining an otherwise native body, even
        // when the threshold is lowered below the body's share.
        assert!(
            !est.park_dominated(10),
            "the min-parks floor must hold one cold site back: {est:?}"
        );
    }

    /// The default is on; `JX_NATIVE_ADMISSION_COST=0` is the A/B "old
    /// always-admit" arm. The env read is cached process-wide, so this test
    /// only asserts the default policy (never mutates the environment, which
    /// would race the other tests in this binary).
    #[test]
    fn the_cost_model_is_on_by_default() {
        assert!(
            admission_cost_enabled(),
            "the cost model is the default policy (JX_NATIVE_ADMISSION_COST=0 opts out)"
        );
        assert_eq!(admission_share_permille(), ADMISSION_SHARE_PERMILLE);
        assert!(ADMISSION_SHARE_PERMILLE > 0 && ADMISSION_SHARE_PERMILLE <= 1000);
        assert!(demote_enabled(), "the park latch is the default policy");
        assert_eq!(demote_parks(), DEMOTE_PARKS);
    }

    /// The runtime latch's policy: the absolute floor keeps one cold site from
    /// demoting a body; the rate keeps a hot native-good body (a million calls,
    /// a hundred parks) native, while a body that parks on a few percent of its
    /// calls is latched to the VM.
    #[test]
    fn the_demote_latch_policy() {
        let b = DEMOTE_PARKS;
        assert!(!should_demote(63, 63, b), "below the floor, fires nothing");
        assert!(should_demote(64, 64, b), "a body that parks on every call");
        assert!(
            !should_demote(100, 1_000_000, b),
            "a hot native-good body with a hundred parks stays native"
        );
        assert!(should_demote(1000, 20_000, b), "5 % of the calls park");
        assert!(!should_demote(1000, 100_000, b), "1 % of the calls park");
        assert!(should_demote(64, 1, b), "the single-activation entry");
        assert!(!should_demote(0, 0, b), "no parks, no demotion");
    }

    /// A body that builds a typed array at run time is RECOGNISED (the flag is
    /// on the trace line) but its element operations are NOT charged as parks:
    /// the baseline's typed element lanes answer `ta[i]`/`ta[i] = v` natively,
    /// so a typed element loop is native-good and must stay admitted. Charging
    /// it — as this test used to require, from before those lanes existed —
    /// would decline exactly the bodies the lanes make native.
    ///
    /// What must still hold is that recognition never becomes a blanket
    /// admission: the same body with ONE genuinely unlowered operation inside
    /// the loop (a property delete, `Instr::DelProp`, has no emitter lane) is
    /// park-dominated again.
    #[test]
    fn a_typed_array_body_is_recognised_but_its_element_ops_are_not_charged() {
        let loop_blocks = |ctor: Instr| {
            func_with(
                "<main>",
                vec![
                    vec![
                        Instr::Str { dst: 0, k: 0 },
                        Instr::GetEnv { dst: 1, name: 0 },
                        ctor,
                        Instr::Jmp { target: 1 },
                    ],
                    vec![
                        Instr::GetElem { dst: 3, arr: 2, idx: 4 },
                        Instr::Add { dst: 5, a: 5, b: 3 },
                        Instr::NumericStep { dst: 4, src: 4, inc: true },
                        Instr::Lt { dst: 6, a: 4, b: 7 },
                        Instr::Jcc { cond: 6, target: 1 },
                    ],
                ],
            )
        };
        let mut typed = loop_blocks(Instr::New { dst: 2, ctor: 1, args: Vec::new() });
        typed.constants = vec![Constant::Str("Float64Array".into())];
        let est = estimate_function(&typed);
        assert!(est.typed_arrays, "the Float64Array constructor must be recognised: {est:?}");
        assert_eq!(est.weighted_parks, 0, "a typed element lane is a native op: {est:?}");
        assert!(!est.park_dominated(ADMISSION_SHARE_PERMILLE), "{est:?}");

        // The same shape with a dense `new Array(n)` — the element lane answers
        // that one natively too, so the two estimates are identical.
        let mut dense = loop_blocks(Instr::NewArray { dst: 2, len: 4 });
        dense.constants = vec![Constant::Str("Array".into())];
        let est = estimate_function(&dense);
        assert!(!est.typed_arrays, "an Array constructor is not a typed array: {est:?}");
        assert_eq!(est.weighted_parks, 0, "{est:?}");
        assert!(!est.park_dominated(ADMISSION_SHARE_PERMILLE), "{est:?}");

        // Recognition is not a blanket admission: one unlowered op in the same
        // typed body's loop is charged (×LOOP_WEIGHT) and declines it.
        let mut parked = loop_blocks(Instr::New { dst: 2, ctor: 1, args: Vec::new() });
        parked.constants = vec![Constant::Str("Float64Array".into())];
        parked.blocks[1].instrs.insert(1, Instr::DelProp { dst: 8, obj: 2, key: 4 });
        let est = estimate_function(&parked);
        assert!(est.typed_arrays, "{est:?}");
        assert_eq!(est.weighted_parks, LOOP_WEIGHT, "{est:?}");
        assert!(est.park_dominated(ADMISSION_SHARE_PERMILLE), "{est:?}");
    }

    /// A body whose cold prologue dwarfs its hot loop must still be judged on
    /// the loop: a parked operation inside the loop is a per-iteration cost, and
    /// a long straight-line prologue (the engine's own `«meta»` scaffolding is
    /// hundreds of instructions) must not dilute it below the threshold.
    #[test]
    fn a_large_cold_prologue_does_not_dilute_a_park_dominated_loop() {
        let mut cold: Vec<Instr> = (0..60).map(|_| Instr::Mov { dst: 0, src: 0 }).collect();
        cold.push(Instr::Jmp { target: 1 });
        let f = func_with(
            "<main>",
            vec![
                cold,
                vec![
                    Instr::DefineField { obj: 1, key: 2, val: 3 },
                    Instr::Add { dst: 4, a: 4, b: 4 },
                    Instr::Add { dst: 4, a: 4, b: 4 },
                    Instr::LoopPoll { target: 1 },
                ],
            ],
        );
        let est = estimate_function(&f);
        assert_eq!(est.weighted_ops, 61 + 4 * LOOP_WEIGHT);
        assert_eq!(est.weighted_parks, LOOP_WEIGHT);
        // body 8/93 = 86 ‰, loop 8/32 = 250 ‰ → the loop decides.
        assert_eq!(est.share_permille, 250, "{est:?}");
        assert!(est.park_dominated(ADMISSION_SHARE_PERMILLE), "{est:?}");
    }

    /// `new Float64Array(n)` is lowered to the generic call path with the
    /// `«new:Float64Array»` marker name, **not** to `Instr::New`: a detector
    /// that only watched `New` missed the 51× typed-array case entirely. Pin
    /// the real shape.
    #[test]
    fn a_builtin_constructor_marker_is_recognised() {
        let mut f = func_with(
            "<main>",
            vec![
                vec![
                    Instr::Str { dst: 0, k: 0 },
                    Instr::GetEnv { dst: 1, name: 0 },
                    Instr::Const { dst: 2, k: 1 },
                    Instr::Call { dst: 3, callee: 1, args: vec![2] },
                    Instr::Jmp { target: 1 },
                ],
                vec![
                    Instr::GetElem { dst: 4, arr: 3, idx: 2 },
                    Instr::Add { dst: 5, a: 5, b: 4 },
                    Instr::NumericStep { dst: 2, src: 2, inc: true },
                    Instr::Jcc { cond: 6, target: 1 },
                ],
            ],
        );
        f.constants = vec![
            Constant::Str("«new:Float64Array»".into()),
            Constant::Int(4),
        ];
        // The marker (not the bare name) is what a bare builtin-global callee
        // lowers to, so it must be recognised through the `«new:…»` wrapper.
        assert!(
            constructs_typed_array(&f),
            "the «new:Float64Array» marker must name the constructor"
        );
        // …and the element operation on that receiver must NOT be charged as a
        // park: the baseline answers `ta[i]` natively (`load_element`'s typed
        // lane), so a typed-array element loop is not park-dominated and must
        // keep its native code.
        let est = estimate_function(&f);
        assert!(est.typed_arrays, "{est:?}");
        assert_eq!(
            est.weighted_parks, 0,
            "a typed-array element operation is not a park: {est:?}"
        );
        assert!(!est.park_dominated(ADMISSION_SHARE_PERMILLE), "{est:?}");
    }

    /// The `%TypedArray%` element lanes: `ta[i]` and `ta[i] = v` on a
    /// canonical view must be answered **natively** — one park per element
    /// before the lanes existed, none after — and must answer exactly what
    /// the JX-VM answers.
    ///
    /// This is the hook the lane was missing: the bodies (`ta_fast_get`,
    /// `ta_fast_set`, `ta_fast_get_index`) and the receiver predicate
    /// (`ta_fast_elem_eligible`) existed and were exercised by the VM's own
    /// element dispatch, but the baseline backend never called them, so
    /// `ta[i]` parked the whole frame on the JX-VM once per access (measured
    /// 1.000 parks/element, 14–24× the same loop in the VM).
    ///
    /// A park answers the same value, so the *counters* are the evidence: the
    /// element-hit counter must advance once per access (768 accesses here),
    /// and the per-body park counter must stay at zero. The pair is what
    /// makes the test meaningful — a body that was not compiled natively
    /// would show zero parks *and* zero element hits.
    #[test]
    fn typed_array_element_lanes_answer_reads_and_writes_without_parking() {
        // The loops live in called functions on purpose: a `<main>` body is
        // capped by the bottom-frame tail handoff, so only a *nested* frame
        // still pays a per-operation park (and only a nested frame proves
        // the lane answered).
        let src = "function wr(a, n) { for (var i = 0; i < n; i++) a[i] = i * 0.5; }\n\
                   function rd(a, n) { var s = 0; for (var i = 0; i < n; i++) s += a[i]; return s; }\n\
                   var f = new Float64Array(128);\n\
                   wr(f, 128);\n\
                   var a = rd(f, 128);\n\
                   var g = new Int32Array(128);\n\
                   wr(g, 128);\n\
                   var b = rd(g, 128);\n\
                   var h = new Uint8Array(128);\n\
                   wr(h, 128);\n\
                   var c = rd(h, 128);\n\
                   var out = a + b + c;\n";
        let module = module_from_source(src);
        let mut vm_only = Interpreter::new();
        vm_only.run(&module).expect("the VM must run it");
        let want = out_global(&vm_only);

        let fid = |name: &str| {
            module
                .functions
                .iter()
                .position(|f| match crate::vm::helpers::decode_fn_meta(&f.name) {
                    // A lowered function carries a `«meta:display:length:strict;»`
                    // prefix; the display name is what the source called it.
                    Some((display, _, _, _)) => display == name,
                    None => f.name == name,
                })
                .unwrap_or_else(|| panic!("no function {name} in the module"))
        };
        let (rd_fid, wr_fid) = (fid("rd"), fid("wr"));

        let mut unit = CompiledUnit::compile(&module).expect("Tier-1 compile");
        let hits_before = typed_array_element_hits();
        let mut vm = Interpreter::new();
        unit.run_program(&mut vm).expect("Tier-1 must run it");
        assert_eq!(
            out_global(&vm),
            want,
            "native and VM disagree on the typed-array elements"
        );
        let parks = |f: usize| unit.park_calls.get(f).map_or(0, |c| c.get());
        assert_eq!(
            parks(rd_fid),
            0,
            "the typed-array READ lane did not answer: `rd` parked {} times for 384 \
             element reads (the lane must answer them natively)",
            parks(rd_fid)
        );
        assert_eq!(
            parks(wr_fid),
            0,
            "the typed-array WRITE lane did not answer: `wr` parked {} times for 384 \
             element writes",
            parks(wr_fid)
        );
        // Three constructors × 128 writes + three × 128 reads.
        let hits = typed_array_element_hits() - hits_before;
        assert!(
            hits >= 700,
            "the element lanes answered only {hits} of 768 accesses"
        );
    }
}

#[cfg(test)]
mod store_lane_tests {
    use super::*;
    use crate::runtime::value::Shape;

    fn shape_with(fields: &[&str]) -> Shape {
        Shape::new(
            1,
            "Object".into(),
            fields.iter().map(|s| (*s).to_string()).collect(),
            vec![crate::vm::helpers::dynamic_field_type(); fields.len()],
            0,
            crate::vm::helpers::object_elem_kind(),
        )
    }

    /// The uncached accessor probe must answer exactly what the expression it
    /// replaced answered: "some field equals `«get»{n}` or `«set»{n}`".
    #[test]
    fn accessor_probe_matches_the_direct_check() {
        let shapes: &[&[&str]] = &[
            &[],
            &["x", "y"],
            &["x", "«get»x", "«set»x"],
            &["«get»abc", "abc"],
            &["«set»only"],
            &["«get»", "«set»"],
            &["«getx»", "x"],
            &["«get»x", "«set»y"],
            &["«this»", "i", "acc"],
            &["«get»i", "«set»i", "«outer»"],
        ];
        let names = [
            "", "x", "y", "abc", "only", "i", "acc", "x»", "this", "outer", "get", "set", "«x",
        ];
        for fields in shapes {
            let shape = shape_with(fields);
            for n in names {
                let direct = shape.field_names.iter().any(|f| {
                    *f == format!("«get»{n}") || *f == format!("«set»{n}")
                });
                assert_eq!(
                    shape_field_is_accessor_pair(&shape, n),
                    direct,
                    "probe disagrees with the direct check for name {n:?} in {fields:?}"
                );
            }
        }
    }

    /// The cached probe must answer exactly what the uncached probe answers,
    /// for every key, on a real heap — a stale or cross-key entry would
    /// silently change which stores the guarded lane admits.
    #[test]
    fn cached_accessor_probe_matches_the_uncached_probe() {
        let mut heap = Heap::new();
        let plain = heap.create_shape(
            "Object".into(),
            vec!["a".into(), "b".into()],
            vec![
                crate::vm::helpers::dynamic_field_type(),
                crate::vm::helpers::dynamic_field_type(),
            ],
            0,
            crate::vm::helpers::object_elem_kind(),
        );
        let with_getter = heap.create_shape(
            "Object".into(),
            vec!["a".into(), "«get»a".into()],
            vec![
                crate::vm::helpers::dynamic_field_type(),
                crate::vm::helpers::dynamic_field_type(),
            ],
            0,
            crate::vm::helpers::object_elem_kind(),
        );
        let shapes = [plain, with_getter];
        let names = ["a", "b", "zz", ""];
        // Two passes: the first populates the cache, the second must hit it
        // and still answer per-key.
        let cache = RefCell::new(LaneCache::new());
        for _ in 0..2 {
            for id in shapes {
                let shape = heap.get_shape(id).expect("shape");
                for n in names {
                    let (_, cached) = lane_resolve(&cache, &heap, shape, n);
                    assert_eq!(
                        cached,
                        shape_field_is_accessor_pair(shape, n),
                        "cache disagrees for shape {id} name {n:?}"
                    );
                }
            }
        }
    }

}
