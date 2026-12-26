// JX-Metal Native Dispatcher — M4 Tier Dispatcher Refactor (BASELINE.md M4)
//
// Dispatches to JX-Metal (native code via LLVM/Cranelift). Manages the
// artifact cache and profile-guided variant selection.
//
// Per BASELINE M4: "Tier Dispatcher Refactor (execution paths ≠ compilation tiers).
// Dispatch to JX-VM (bytecode) + JX-Metal (native). Compilation policies:
// baseline native, optimizing native, adaptive recompilation."

use crate::reference::interpreter::{ObjectRef, Value};
use crate::artifact::cache::{
    ArtifactCache, CachedVariant, CacheError, SELECTION_BUDGET_SHARE,
};
use crate::artifact::selection::{
    selection_from_env, HostCapabilities, ProfileGuidedSelector, SelectionPlan,
    SELECTION_PROFILE_ENV,
};
use crate::artifact::format::{NativeVariant, TargetFeatures};
use crate::artifact::install::NativeDispatchTable;
use crate::backend::mssa::{
    ConstImm, MFunction, MInstId, MOp, MValueId, PcssaFunctionView, PcssaOp,
};
use crate::ir::pcssa::ids::{InstId, ValueId};
use crate::ir::pcssa::ValueDefinition;
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::collections::HashSet;
use std::io::Write;
use std::sync::{Arc, Mutex};

// Backend selection. When the Cranelift backend is compiled in the real
// `NativeBackend` (with its artifact tag and `from_features`) is used, so a
// variant's provenance round-trips through the artifact. When it is not, this
// module still answers "llvm only" rather than failing to build: a caller that
// offers `--backend=cranelift` reports "not built" instead of a link error.
#[cfg(feature = "cranelift-backend")]
pub use crate::backend::cranelift::{
    backend_by_name, cranelift_backend_enabled, NativeBackend,
};
#[cfg(not(feature = "cranelift-backend"))]
pub use crate::backend::metal_dispatch::fallback_backend::{
    backend_by_name, cranelift_backend_enabled, NativeBackend,
};

/// Resolve a `--backend=` value to a [`NativeBackend`].
///
/// The mapping is [`backend_by_name`], so `"llvm"` and `"cranelift"` are the
/// only accepted spellings and anything else is an error naming the accepted
/// values. A typo must never silently compile with a backend the user did not
/// ask for.
pub fn backend_from_flag(value: &str) -> Result<NativeBackend, String> {
    let trimmed = value.trim();
    match backend_by_name(trimmed) {
        Some(b) => {
            // A backend that was not compiled in is reported as "not built",
            // not as a link error deep inside compilation.
            match b {
                NativeBackend::Llvm if !llvm_backend_enabled() => Err(format!(
                    "--backend=llvm requested but the LLVM backend is not compiled in \
                     (build with --features llvm-backend)"
                )),
                #[cfg(feature = "cranelift-backend")]
                NativeBackend::Cranelift if !cranelift_backend_enabled() => Err(format!(
                    "--backend=cranelift requested but the Cranelift backend is not compiled in \
                     (build with --features cranelift-backend)"
                )),
                _ => Ok(b),
            }
        }
        None => Err(unknown_backend_reason(trimmed)),
    }
}

/// Why a `--backend=` value named no backend in this build.
///
/// A name this build simply does not have is distinguished from a typo. With
/// `cranelift-backend` off, `"cranelift"` is a real backend that was not
/// compiled in, and answering "unknown value" would send a reader hunting for
/// a spelling mistake that is not there — so it gets the same "not compiled
/// in" reason the compiled-in path gives.
fn unknown_backend_reason(value: &str) -> String {
    #[cfg(not(feature = "cranelift-backend"))]
    let not_built = value == "cranelift";
    #[cfg(feature = "cranelift-backend")]
    let not_built = false;
    if not_built {
        return format!(
            "--backend=cranelift requested but the Cranelift backend is not compiled in \
             (build with --features cranelift-backend)"
        );
    }
    format!("unknown --backend value {value:?}; expected \"llvm\" or \"cranelift\"")
}

/// Runtime path selected by the real native-or-VM dispatcher.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifiedBytecodeTier {
    /// Real LLVM machine execution, followed by an exact-PC V2 receiver.
    MetalV2,
    /// V2 admission declined before native entry; execute only in JX-VM.
    Vm,
}

/// A production-dispatch entry for verified JX register bytecode.
///
/// JX-Metal V2 receives the EXACT bytecode module that JX-VM would run.
/// Compilation is a pure, fail-closed admission check: only a rejection
/// *before* native entry can choose the bytecode VM. After emitted native
/// instructions execute, all errors are terminal; replaying guest source or
/// interpreter bytecode would duplicate allocations, guest calls or writes.
///
/// This lives in the normal Metal dispatcher rather than inside the test
/// harness. Current V2 admissibility remains narrow; unsupported modules
/// retain the existing optimized SSA backend or verified VM path.
pub fn dispatch_verified_bytecode_v2(
    module: &crate::vm::bytecode::BytecodeModule,
    vm: &mut crate::vm::interpreter::Interpreter,
    admit_native: bool,
) -> Result<(Value, VerifiedBytecodeTier), String> {
    #[cfg(feature = "llvm-backend")]
    if admit_native {
        if let Ok(region) = crate::backend::llvm::native_v2::MetalV2ScalarRegion::compile(module) {
            // F38 property admission is dependent on the *current* prototype
            // graph. An inherited setter or exotic prototype must refuse
            // BEFORE native instructions run; VM-only is then safe.
            if region.preflight_vm(module,vm).is_err() {
                return vm.run(module).map(|value|(value,VerifiedBytecodeTier::Vm));
            }
            // Never catch this error to invoke vm.run(module). A failed
            // native transfer may have already executed observable effects.
            return region.run_and_resume(module, vm)
                .map(|value| (value, VerifiedBytecodeTier::MetalV2));
        }
    }
    #[cfg(not(feature = "llvm-backend"))]
    let _ = admit_native;
    vm.run(module).map(|value| (value, VerifiedBytecodeTier::Vm))
}

/// Whether the LLVM backend was compiled in (`--features llvm-backend`).
///
/// When false, every native-compilation request falls back to the JX-VM
/// bytecode path with a clear error (BASELINE.md freeze rule: a defined
/// fallback is mandatory).
pub fn llvm_backend_enabled() -> bool {
    cfg!(feature = "llvm-backend")
}

/// Backend selection for builds without the Cranelift backend.
///
/// The real `NativeBackend` lives in `backend::cranelift`, which is gated on
/// the `cranelift-backend` feature. When that feature is off this module still
/// has to answer "which backend?" — the answer is always LLVM, and asking for
/// anything else is a clean error rather than a missing symbol.
#[cfg(not(feature = "cranelift-backend"))]
pub mod fallback_backend {
    /// The artifact tag the LLVM backend is recorded under.
    ///
    /// The same string `backend::cranelift::LLVM_BACKEND_TAG` carries when the
    /// Cranelift backend is compiled in, so an artifact written by either build
    /// is read identically.
    pub const LLVM_BACKEND_TAG: &str = "backend=llvm";

    /// Which native code generator a unit is compiled with.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
    pub enum NativeBackend {
        /// LLVM (primary AOT backend) — the only one in this build.
        #[default]
        Llvm,
    }

    impl NativeBackend {
        /// The artifact tag for this backend.
        pub fn tag(self) -> &'static str {
            LLVM_BACKEND_TAG
        }

        /// Human-readable name, for diagnostics and reports.
        pub fn name(self) -> &'static str {
            match self {
                NativeBackend::Llvm => "llvm",
            }
        }

        /// The backend an artifact's `TargetFeatures` selects.
        ///
        /// There is only one backend here, so every tag — including an absent
        /// one — resolves to it. The signature matches the compiled-in
        /// `NativeBackend::from_features` so a caller does not need a `cfg` of
        /// its own to ask the question.
        pub fn from_features(_features: &crate::artifact::format::TargetFeatures) -> Self {
            NativeBackend::Llvm
        }

        /// Write this backend's tag into a `TargetFeatures` list (idempotent).
        pub fn apply_to(self, features: &mut crate::artifact::format::TargetFeatures) {
            let tag = self.tag();
            if !features.features.iter().any(|f| f == tag) {
                features.features.push(tag.to_string());
            }
        }
    }

    /// Whether the Cranelift backend was compiled in. It never is, here.
    pub const fn cranelift_backend_enabled() -> bool {
        false
    }

    /// Resolve a backend name. Only `"llvm"` exists in this build.
    ///
    /// `"cranelift"` is deliberately *not* an answer: it is a real backend
    /// this build does not have, and [`super::backend_from_flag`] turns that
    /// `None` into a "not compiled in" reason rather than a typo complaint.
    pub fn backend_by_name(name: &str) -> Option<NativeBackend> {
        match name.trim() {
            "llvm" => Some(NativeBackend::Llvm),
            _ => None,
        }
    }
}

/// Reason for invalidating a native variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InvalidationReason {
    /// An assumption the native code relied on has failed (e.g., shape guard)
    AssumptionFailed,
    /// Profile data has changed, making the variant suboptimal
    ProfileChanged,
    /// Cache eviction (LRU, size limit)
    CacheEvicted,
    /// Explicit invalidation (e.g., from host API or recompilation)
    Explicit,
}

/// One scalar slot of a C-ABI-compatible native signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeScalar {
    I64,
    F64,
}

/// A C-ABI-compatible native signature (all params homogeneous i64 or f64).
/// When present on a [`NativeFunction`], `execute_native` can call the entry
/// point directly; when `None`, execution falls back to JX-VM bytecode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeAbiSig {
    pub params: Vec<NativeScalar>,
    pub ret: NativeScalar,
}

/// A compiled native function ready for execution.
#[derive(Debug, Clone)]
pub struct NativeFunction {
    pub func_id: u32,
    pub variant_hash: [u8; 32],
    pub entry_point: usize, // Raw function pointer as usize
    pub frame_size: usize,
    pub unwind_info: Option<crate::backend::mssa::UnwindInfo>,
    pub target_features: TargetFeatures,
    /// C-ABI signature for direct native calls, if the function's MSSA
    /// signature is scalar-only (i64/f64 params and return).
    pub abi_sig: Option<NativeAbiSig>,
}

/// Default target features for x86_64.
pub fn default_target_features() -> TargetFeatures {
    TargetFeatures {
        arch: "x86_64".to_string(),
        features: Vec::new(),
    }
}

/// Call an installed native entry point through the C ABI for a scalar
/// signature (homogeneous i64 or f64 params, i64/f64 return, arity 0..=4).
/// Any non-scalar argument or unsupported shape is a clean error — the
/// caller falls back to JX-VM bytecode (never a crash).
#[cfg(feature = "llvm-backend")]
fn call_native_scalar(entry: usize, sig: &NativeAbiSig, args: &[Value]) -> Result<Value, String> {
    use NativeScalar::*;
    if args.len() != sig.params.len() {
        return Err(format!(
            "arg count mismatch: native expects {}, got {}; falling back to JX-VM bytecode",
            sig.params.len(),
            args.len()
        ));
    }
    // Marshal arguments: all params must be the same scalar kind.
    let all_i64 = sig.params.iter().all(|p| *p == I64);
    let all_f64 = sig.params.iter().all(|p| *p == F64);
    if sig.params.is_empty() {
        // no params: kind irrelevant
    } else if !all_i64 && !all_f64 {
        return Err("mixed scalar signature not supported; falling back to JX-VM bytecode".into());
    }
    let to_i64 = |v: &Value| -> Result<i64, String> {
        match v {
            Value::Int(i) => Ok(*i as i64),
            Value::Float(f) => Ok(*f as i64),
            other => Err(format!("cannot marshal {other:?} as i64; falling back to JX-VM bytecode")),
        }
    };
    let to_f64 = |v: &Value| -> Result<f64, String> {
        match v {
            Value::Int(i) => Ok(*i as f64),
            Value::Float(f) => Ok(*f),
            other => Err(format!("cannot marshal {other:?} as f64; falling back to JX-VM bytecode")),
        }
    };

    macro_rules! call {
        ($entry:expr, $ret:ty; $($t:ty => $v:expr),* $(,)?) => {{
            let f: extern "C" fn($($t),*) -> $ret = unsafe { std::mem::transmute($entry) };
            f($($v),*)
        }};
    }

    let entry = entry as *const ();
    match (sig.params.len(), all_f64, sig.ret) {
        (0, _, I64) => Ok(Value::Int(call!(entry, i64; ) as i32)),
        (0, _, F64) => Ok(Value::Float(call!(entry, f64; ))),
        (1, false, I64) => Ok(Value::Int(call!(entry, i64; i64 => to_i64(&args[0])?) as i32)),
        (1, false, F64) => Ok(Value::Float(call!(entry, f64; f64 => to_f64(&args[0])?))),
        (1, true, I64) => Ok(Value::Int(call!(entry, i64; f64 => to_f64(&args[0])?) as i32)),
        (1, true, F64) => Ok(Value::Float(call!(entry, f64; f64 => to_f64(&args[0])?))),
        (2, false, I64) => Ok(Value::Int(call!(entry, i64; i64 => to_i64(&args[0])?, i64 => to_i64(&args[1])?) as i32)),
        (2, false, F64) => Ok(Value::Float(call!(entry, f64; f64 => to_f64(&args[0])?, f64 => to_f64(&args[1])?))),
        (2, true, I64) => Ok(Value::Int(call!(entry, i64; f64 => to_f64(&args[0])?, f64 => to_f64(&args[1])?) as i32)),
        (2, true, F64) => Ok(Value::Float(call!(entry, f64; f64 => to_f64(&args[0])?, f64 => to_f64(&args[1])?))),
        (3, false, I64) => Ok(Value::Int(call!(entry, i64; i64 => to_i64(&args[0])?, i64 => to_i64(&args[1])?, i64 => to_i64(&args[2])?) as i32)),
        (3, false, F64) => Ok(Value::Float(call!(entry, f64; f64 => to_f64(&args[0])?, f64 => to_f64(&args[1])?, f64 => to_f64(&args[2])?))),
        (3, true, I64) => Ok(Value::Int(call!(entry, i64; f64 => to_f64(&args[0])?, f64 => to_f64(&args[1])?, f64 => to_f64(&args[2])?) as i32)),
        (3, true, F64) => Ok(Value::Float(call!(entry, f64; f64 => to_f64(&args[0])?, f64 => to_f64(&args[1])?, f64 => to_f64(&args[2])?))),
        (4, false, I64) => Ok(Value::Int(call!(entry, i64; i64 => to_i64(&args[0])?, i64 => to_i64(&args[1])?, i64 => to_i64(&args[2])?, i64 => to_i64(&args[3])?) as i32)),
        (4, false, F64) => Ok(Value::Float(call!(entry, f64; f64 => to_f64(&args[0])?, f64 => to_f64(&args[1])?, f64 => to_f64(&args[2])?, f64 => to_f64(&args[3])?))),
        (4, true, I64) => Ok(Value::Int(call!(entry, i64; f64 => to_f64(&args[0])?, f64 => to_f64(&args[1])?, f64 => to_f64(&args[2])?, f64 => to_f64(&args[3])?) as i32)),
        (4, true, F64) => Ok(Value::Float(call!(entry, f64; f64 => to_f64(&args[0])?, f64 => to_f64(&args[1])?, f64 => to_f64(&args[2])?, f64 => to_f64(&args[3])?))),
        _ => Err(format!(
            "unsupported native signature (arity {}, f64={}); falling back to JX-VM bytecode",
            sig.params.len(),
            all_f64
        )),
    }
}

// =========================================================================
// Generic native runtime helper calls — C6 (`spec/native_runtime_abi.md`)
//
// JX-Metal only emits an operation inline when it can prove it. Everything
// else is lowered to a call into the canonical shared runtime through the
// ABI below. An unknown type must never prevent AOT: a function with zero
// proofs still compiles — its unproven operations become helper calls.
//
// Every failure mode is a clean error naming the JX-VM bytecode fallback
// (BASELINE freeze rule: a defined fallback is mandatory). Nothing here
// panics, aborts, or synthesizes a semantic result.
// =========================================================================

/// Fixed capacity of a [`RuntimeHelperArgs`] block. Fixed capacity keeps the
/// block a compile-time-sized stack object: a helper call site allocates
/// nothing. A call needing more arguments is a clean error → VM fallback.
pub const RUNTIME_HELPER_MAX_ARGS: usize = 6;

/// Reserved `func_id` range for runtime-helper dispatch entries.
///
/// Real JS function ids come from the compiler and are small; helper entries
/// live in the high half of the id space so the two can never collide in
/// `NativeDispatchTable`.
pub const RUNTIME_HELPER_ID_BASE: u32 = 0x8000_0000;

/// Helper status: success, `block.ret` holds the result value.
pub const JX_RT_OK: i64 = 0;
/// Helper status: the helper threw; `block.thrown` holds the tagged value.
pub const JX_RT_THROWN: i64 = -1;
/// Helper status: the helper could not discharge the operation (unknown
/// shape, unrooted reference, allocation failure, no active native scope).
/// The caller falls back to the JX-VM bytecode path — never to a fabricated
/// value. Distinct from `JX_RT_THROWN`: nothing was raised.
pub const JX_RT_FALLBACK: i64 = 1;

// ---------------------------------------------------------------------------
// Native helper wire encoding (v1)
// ---------------------------------------------------------------------------
//
// The argument block is a flat array of machine words plus a parallel tag
// array. This is deliberate, not a shortcut:
//
// * The LLVM lowering builds the block from *untagged* machine values
//   (`MType::I64`/`F64`). A wire format that needed the Rust `Value` enum
//   layout could not be produced by the backend, could not be checked by the
//   independent verifier, and would silently rot when the enum gains a
//   variant. Words + tags are fully specified and exactly representable in
//   LLVM IR.
// * A value with no wire representation is never silently truncated:
//   encoding it fails and the call declines to JX-VM bytecode.
//
// `spec/native_runtime_abi.md` §3.2 described the block as carrying tagged
// `Value`s inline. No shim was ever written against that layout (C6 §8 item
// 1), so this is the first implementation and the layout below is the one
// the shims and the LLVM lowering both build.

/// Wire tag: `undefined`.
pub const WIRE_UNDEFINED: u64 = 0;
/// Wire tag: `null`.
pub const WIRE_NULL: u64 = 1;
/// Wire tag: boolean; the word is 0 or 1.
pub const WIRE_BOOL: u64 = 2;
/// Wire tag: 32-bit signed integer; the word is the ZERO-extended `u32` bit
/// pattern of the `i32`.
///
/// Zero- rather than sign-extension is what makes [`encode_wire`] and
/// [`decode_wire`] exact inverses: a sign-extended `-1` would be `u64::MAX`,
/// which is not a valid `i32` word and would fail to decode. The consumer
/// truncates to `i32` either way (`MType::I32` lowering), so no caller sees a
/// difference — only the round trip does.
pub const WIRE_INT32: u64 = 3;
/// Wire tag: IEEE 754 double; the word is the `f64` bit pattern.
pub const WIRE_F64: u64 = 4;
/// Wire tag: heap object; the word is the semantic `ObjectRef` index.
///
/// NOT stable across a moving collection: a native caller must hold a
/// [`WIRE_ROOT`] handle instead and resolve it afresh after every
/// allocation-capable call.
pub const WIRE_OBJECT: u64 = 5;
/// Wire tag: pinned canonical root; the word is a native root handle issued
/// by the active [`NativeRuntimeScope`]. This is the only object currency
/// compiled Metal code may retain across a safepoint.
pub const WIRE_ROOT: u64 = 6;

/// Wire tag: an unboxed machine word read from a non-reference own-data slot.
///
/// This is deliberately NOT a tagged JS value. `NativeField::Bits` is
/// explicitly "not the canonical semantic `Value` ABI" (WORKTRACK Round 54),
/// so there is no `Value` to hand back and [`decode_wire`] rejects the tag.
/// Compiled Metal code consumes the word directly (the LLVM lowering loads
/// `ret` as an `i64`); a host that needs a JS value must resolve the slot
/// through `NativeOrdinaryContext`, which knows the field's declared type.
///
/// Append-only: adding a tag never renumbers an existing one, so a unit
/// compiled against an older table still decodes.
pub const WIRE_RAW: u64 = 7;

/// Wire tag: string; the word is an index into this process's wire string
/// table (see [`intern_wire_string`]).
///
/// Exceptions are propagatable values, and `throw "msg"` is the most common
/// shape in real code: without this tag every string exception would have to
/// degrade to `JX_RT_FALLBACK`, discarding the thrown value. The table is
/// append-only and de-duplicated, so a repeated message costs one lookup and
/// never a new entry; entries are never freed, which keeps a decoded string
/// valid for the life of the process (no use-after-free, no generation check).
pub const WIRE_STRING: u64 = 8;

/// Number of distinct wire tags. A tag at or above this is not decodable.
pub const WIRE_TAG_COUNT: u64 = 9;

/// Effect flags of a runtime helper. They are the *upper bound* a lowering
/// must assume; they drive the C1 recheck point and the safepoint obligation
/// at the call site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HelperEffects {
    /// Can raise a JS exception (needs an exceptional edge / handler).
    pub may_throw: bool,
    /// Can run JS (getter, `valueOf`, proxy trap, callback): invalidates
    /// every guard in the caller across the call (C1 recheck point).
    pub may_reenter: bool,
    /// Can allocate, so a collection may run at the call.
    pub may_allocate: bool,
}

impl HelperEffects {
    pub const PURE: Self = Self { may_throw: false, may_reenter: false, may_allocate: false };
    pub const THROWS: Self = Self { may_throw: true, may_reenter: false, may_allocate: false };
    pub const REENTERS: Self = Self { may_throw: false, may_reenter: true, may_allocate: false };
    pub const ALLOCATES: Self = Self { may_throw: false, may_reenter: false, may_allocate: true };
    pub const THROWS_REENTERS: Self = Self { may_throw: true, may_reenter: true, may_allocate: false };
    pub const THROWS_ALLOCATES: Self = Self { may_throw: true, may_reenter: false, may_allocate: true };
    pub const THROWS_REENTERS_ALLOCATES: Self =
        Self { may_throw: true, may_reenter: true, may_allocate: true };
    pub const REENTERS_ALLOCATES: Self =
        Self { may_throw: false, may_reenter: true, may_allocate: true };

    /// True when the helper can run JS, so the caller must revalidate every
    /// guard after the call (C1 §3).
    pub fn may_run_js(&self) -> bool {
        self.may_reenter
    }

    /// True when the helper needs no exceptional edge and no recheck.
    pub fn is_pure(&self) -> bool {
        !self.may_throw && !self.may_reenter && !self.may_allocate
    }
}

/// A generic semantic helper that native code calls when a proof is absent.
///
/// The discriminant order is part of the ABI: it selects the reserved
/// dispatch-table id. New variants are appended only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RuntimeHelper {
    ToBoolean,
    ToNumber,
    ToNumeric,
    ToString,
    ToPrimitive,
    ToObject,
    ToPropertyKey,
    TypeOf,
    InstanceOf,
    StrictEquals,
    SameValueZero,
    LooselyEquals,
    GetProperty,
    SetProperty,
    HasProperty,
    DeleteProperty,
    DefineOwnProperty,
    GetOwnProperty,
    OwnPropertyKeys,
    CallFunction,
    Construct,
    StringConcat,
    StringCharAt,
    StringLength,
    ArrayPush,
    MapGet,
    MapSet,
    MapHas,
    MapDelete,
    SetAdd,
    SetHas,
    SetDelete,
    BigIntBinary,
    RegExpExec,
    TemporalMethod,
    IntlFormat,
    // -----------------------------------------------------------------------
    // P0 native object execution (append-only: discriminants are part of the
    // dispatch-id ABI, so a new variant is always added at the end).
    // -----------------------------------------------------------------------
    /// `(shape_id: u32, field_count: usize) -> root handle`.
    ///
    /// Allocates in the ONE canonical *physical* owner — the existing
    /// `runtime::heap::Heap` generational collector — through
    /// `NativeOrdinaryContext::allocate_rooted`, which validates the shape,
    /// the fixed-offset/8-byte field layout and the GC reference mask
    /// *before* allocating, and pins the new object with
    /// `Heap::pin_native_object` before returning. No safepoint can separate
    /// the allocation from its root. There is no native-only heap, no shadow
    /// object and no second payload: this is the same collector the VM's
    /// migrated ordinary objects live in.
    ///
    /// The returned handle is a `u64` index into the active
    /// [`NativeRuntimeScope`] table, whose entry is a `GcHandle`
    /// (`CanonicalPhysicalRoot`). It is NOT a `CanonicalRoot` and NOT a
    /// `runtime::value::ObjectRef` index: those are a different owner's
    /// currency and must never be bitcast to or from it (WORKTRACK R54/R55).
    ///
    /// Declines (`JX_RT_FALLBACK`) for an unknown shape, a field count that
    /// disagrees with the registered layout, or an unregistered reference
    /// mask. Nothing is raised: this family performs no JS semantics.
    AllocObject,
    /// `(root) -> root handle`.
    ///
    /// Issues a second, *independent* strong root aliasing the exact same
    /// physical object (`NativeOrdinaryContext::pin_alias`). Neither alias
    /// carries an unprotected pointer across a safepoint, and both survive a
    /// moving collection because each is its own `GcHandle`.
    ///
    /// Used when a value crosses into native code: the host adopts the object
    /// with `NativeRuntimeScope::pin_object` and passes the resulting handle
    /// as an ordinary machine word; compiled code then aliases it here so it
    /// holds a root of its own.
    PinRoot,
    /// `(a: root, b: root) -> bool`.
    ///
    /// Logical identity through `NativeOrdinaryContext::same_object`: two
    /// independent handles to one payload compare equal, by *current physical
    /// referent* rather than by handle slot/generation, so the answer is
    /// stable across nursery evacuation and major compaction. This is the
    /// only alias/identity primitive compiled Metal code may use.
    SameRootObject,
    /// `(root, index) -> raw word` (tag [`WIRE_RAW`]).
    ///
    /// A raw inline own-data slot read of a *non-reference* field. This is
    /// explicitly NOT JavaScript `[[Get]]`: no prototype walk, no accessor, no
    /// Proxy, no guest callback, and the word is not a tagged JS value. An
    /// object-valued slot is declined (`JX_RT_FALLBACK`) — the caller must
    /// use [`RuntimeHelper::LoadRootReference`], which hands back a root.
    ReadRootSlot,
    /// `(root, index, scalar value) -> ()`.
    ///
    /// A raw inline-slot write of a *scalar*. The tagged argument's wire word
    /// is stored verbatim: the sign-extended `i32` for [`WIRE_INT32`], the
    /// IEEE-754 bit pattern for [`WIRE_F64`]. Reference stores go through
    /// [`RuntimeHelper::StoreRootReference`] so the canonical owner can apply
    /// its write barrier.
    StoreRootScalar,
    /// `(owner: root, index, child: root) -> ()`.
    ///
    /// A reference store through `NativeOrdinaryContext::store_own_data`,
    /// which validates the field's GC mask and the child root before writing
    /// and then applies the collector's remembered-set/SATB barrier
    /// (`Heap::store_native_slot`). This is a write-barrier point: the native
    /// scope records the event so the obligation is auditable rather than
    /// assumed.
    StoreRootReference,
    /// `(owner: root, index) -> root handle`.
    ///
    /// Loads an object-valued slot and returns a *fresh independent* strong
    /// root, so the referent stays live even if the container is released
    /// before the next safepoint. Declines for a scalar or null slot.
    LoadRootReference,
    /// `(root) -> ()`.
    ///
    /// Releases one strong root. Reusing a handle cannot resurrect an old
    /// object: the canonical owner clears the handle slot.
    ReleaseRoot,
    /// `(root) -> raw word` (tag [`WIRE_RAW`]).
    ///
    /// The object's OWN header shape id, read from the canonical physical
    /// heap through the same handle resolution [`RuntimeHelper::ReadRootSlot`]
    /// uses. This is the primitive that makes a C2 runtime shape guard
    /// expressible: compiled code asks the collector what the object IS
    /// right now, rather than trusting the shape the compile-time facts
    /// assumed.
    ///
    /// It deliberately reports the *current* header word and nothing else. It
    /// performs no JS semantics — no prototype walk, no transition, no
    /// allocation — and it cannot be used to *establish* a shape: a caller
    /// that compares the answer against an expected id and then takes a
    /// fixed-offset fast path has a guard, and the comparison is the only
    /// thing that licenses the access.
    ///
    /// Two shapes with the SAME field layout have DIFFERENT ids
    /// (`define_shape` mints a fresh id per call), so a layout collision does
    /// not fool the guard: "same offsets" is not "same shape". Declines
    /// (`JX_RT_FALLBACK`) for a released, foreign or zero handle, which is the
    /// same fail-closed answer a wrong shape produces — the caller must not
    /// take the fast path.
    RootShape,
}

/// One row of the native runtime-helper table (C6 §6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeHelperEntry {
    pub id: RuntimeHelper,
    /// `extern "C"` symbol the linked native image imports.
    pub symbol: &'static str,
    /// Arguments that occupy the first block slots.
    pub fixed_args: usize,
    /// Whether further block slots carry additional arguments.
    pub variadic: bool,
    /// Upper-bound effects the caller must assume.
    pub effects: HelperEffects,
}

/// The native runtime-helper table: the contract the `extern "C"` shims over
/// `src/runtime/**` must satisfy. The P0 object/root family has working shims
/// and `CallFunction` has one that declines cleanly (see
/// `helper_shim_address`); the rest resolve to a clean fallback until C6 §8
/// item 1 is discharged for them.
pub const RUNTIME_HELPER_TABLE: &[RuntimeHelperEntry] = &[
    RuntimeHelperEntry { id: RuntimeHelper::ToBoolean, symbol: "jx_rt_to_boolean", fixed_args: 1, variadic: false, effects: HelperEffects::PURE },
    RuntimeHelperEntry { id: RuntimeHelper::ToNumber, symbol: "jx_rt_to_number", fixed_args: 1, variadic: false, effects: HelperEffects::THROWS_REENTERS },
    RuntimeHelperEntry { id: RuntimeHelper::ToNumeric, symbol: "jx_rt_to_numeric", fixed_args: 1, variadic: false, effects: HelperEffects::THROWS_REENTERS },
    RuntimeHelperEntry { id: RuntimeHelper::ToString, symbol: "jx_rt_to_string", fixed_args: 1, variadic: false, effects: HelperEffects::THROWS_REENTERS },
    RuntimeHelperEntry { id: RuntimeHelper::ToPrimitive, symbol: "jx_rt_to_primitive", fixed_args: 2, variadic: false, effects: HelperEffects::THROWS_REENTERS },
    RuntimeHelperEntry { id: RuntimeHelper::ToObject, symbol: "jx_rt_to_object", fixed_args: 1, variadic: false, effects: HelperEffects::THROWS_ALLOCATES },
    RuntimeHelperEntry { id: RuntimeHelper::ToPropertyKey, symbol: "jx_rt_to_property_key", fixed_args: 1, variadic: false, effects: HelperEffects::THROWS_REENTERS },
    RuntimeHelperEntry { id: RuntimeHelper::TypeOf, symbol: "jx_rt_typeof", fixed_args: 1, variadic: false, effects: HelperEffects::REENTERS },
    RuntimeHelperEntry { id: RuntimeHelper::InstanceOf, symbol: "jx_rt_instance_of", fixed_args: 2, variadic: false, effects: HelperEffects::THROWS_REENTERS },
    RuntimeHelperEntry { id: RuntimeHelper::StrictEquals, symbol: "jx_rt_strict_equals", fixed_args: 2, variadic: false, effects: HelperEffects::PURE },
    RuntimeHelperEntry { id: RuntimeHelper::SameValueZero, symbol: "jx_rt_same_value_zero", fixed_args: 2, variadic: false, effects: HelperEffects::PURE },
    RuntimeHelperEntry { id: RuntimeHelper::LooselyEquals, symbol: "jx_rt_loosely_equals", fixed_args: 2, variadic: false, effects: HelperEffects::THROWS_REENTERS },
    RuntimeHelperEntry { id: RuntimeHelper::GetProperty, symbol: "jx_rt_get_property", fixed_args: 2, variadic: false, effects: HelperEffects::THROWS_REENTERS_ALLOCATES },
    RuntimeHelperEntry { id: RuntimeHelper::SetProperty, symbol: "jx_rt_set_property", fixed_args: 3, variadic: false, effects: HelperEffects::THROWS_REENTERS },
    RuntimeHelperEntry { id: RuntimeHelper::HasProperty, symbol: "jx_rt_has_property", fixed_args: 2, variadic: false, effects: HelperEffects::THROWS_REENTERS },
    RuntimeHelperEntry { id: RuntimeHelper::DeleteProperty, symbol: "jx_rt_delete_property", fixed_args: 2, variadic: false, effects: HelperEffects::THROWS_REENTERS },
    RuntimeHelperEntry { id: RuntimeHelper::DefineOwnProperty, symbol: "jx_rt_define_own_property", fixed_args: 3, variadic: false, effects: HelperEffects::THROWS_REENTERS },
    RuntimeHelperEntry { id: RuntimeHelper::GetOwnProperty, symbol: "jx_rt_get_own_property", fixed_args: 2, variadic: false, effects: HelperEffects::THROWS_REENTERS },
    RuntimeHelperEntry { id: RuntimeHelper::OwnPropertyKeys, symbol: "jx_rt_own_property_keys", fixed_args: 1, variadic: false, effects: HelperEffects::THROWS_REENTERS_ALLOCATES },
    RuntimeHelperEntry { id: RuntimeHelper::CallFunction, symbol: "jx_rt_call", fixed_args: 2, variadic: true, effects: HelperEffects::THROWS_REENTERS_ALLOCATES },
    RuntimeHelperEntry { id: RuntimeHelper::Construct, symbol: "jx_rt_construct", fixed_args: 2, variadic: true, effects: HelperEffects::THROWS_REENTERS_ALLOCATES },
    RuntimeHelperEntry { id: RuntimeHelper::StringConcat, symbol: "jx_rt_string_concat", fixed_args: 2, variadic: false, effects: HelperEffects::ALLOCATES },
    RuntimeHelperEntry { id: RuntimeHelper::StringCharAt, symbol: "jx_rt_string_char_at", fixed_args: 2, variadic: false, effects: HelperEffects::PURE },
    RuntimeHelperEntry { id: RuntimeHelper::StringLength, symbol: "jx_rt_string_length", fixed_args: 1, variadic: false, effects: HelperEffects::PURE },
    RuntimeHelperEntry { id: RuntimeHelper::ArrayPush, symbol: "jx_rt_array_push", fixed_args: 2, variadic: false, effects: HelperEffects::THROWS_ALLOCATES },
    RuntimeHelperEntry { id: RuntimeHelper::MapGet, symbol: "jx_rt_map_get", fixed_args: 2, variadic: false, effects: HelperEffects::THROWS },
    RuntimeHelperEntry { id: RuntimeHelper::MapSet, symbol: "jx_rt_map_set", fixed_args: 3, variadic: false, effects: HelperEffects::THROWS_ALLOCATES },
    RuntimeHelperEntry { id: RuntimeHelper::MapHas, symbol: "jx_rt_map_has", fixed_args: 2, variadic: false, effects: HelperEffects::THROWS },
    RuntimeHelperEntry { id: RuntimeHelper::MapDelete, symbol: "jx_rt_map_delete", fixed_args: 2, variadic: false, effects: HelperEffects::THROWS },
    RuntimeHelperEntry { id: RuntimeHelper::SetAdd, symbol: "jx_rt_set_add", fixed_args: 2, variadic: false, effects: HelperEffects::THROWS_ALLOCATES },
    RuntimeHelperEntry { id: RuntimeHelper::SetHas, symbol: "jx_rt_set_has", fixed_args: 2, variadic: false, effects: HelperEffects::THROWS },
    RuntimeHelperEntry { id: RuntimeHelper::SetDelete, symbol: "jx_rt_set_delete", fixed_args: 2, variadic: false, effects: HelperEffects::THROWS },
    RuntimeHelperEntry { id: RuntimeHelper::BigIntBinary, symbol: "jx_rt_bigint_binary", fixed_args: 3, variadic: false, effects: HelperEffects::THROWS },
    RuntimeHelperEntry { id: RuntimeHelper::RegExpExec, symbol: "jx_rt_regexp_exec", fixed_args: 2, variadic: false, effects: HelperEffects::THROWS_REENTERS_ALLOCATES },
    RuntimeHelperEntry { id: RuntimeHelper::TemporalMethod, symbol: "jx_rt_temporal_method", fixed_args: 2, variadic: true, effects: HelperEffects::THROWS_REENTERS_ALLOCATES },
    RuntimeHelperEntry { id: RuntimeHelper::IntlFormat, symbol: "jx_rt_intl_format", fixed_args: 3, variadic: false, effects: HelperEffects::THROWS_ALLOCATES },
    // P0 native object execution — every row below has a real `extern "C"`
    // shim in this module (C6 §8 item 1), so these symbols resolve in-process
    // and a unit that imports them compiles instead of declining.
    RuntimeHelperEntry { id: RuntimeHelper::AllocObject, symbol: "jx_rt_alloc_object", fixed_args: 2, variadic: false, effects: HelperEffects::THROWS_ALLOCATES },
    RuntimeHelperEntry { id: RuntimeHelper::PinRoot, symbol: "jx_rt_pin_root", fixed_args: 1, variadic: false, effects: HelperEffects::PURE },
    RuntimeHelperEntry { id: RuntimeHelper::SameRootObject, symbol: "jx_rt_same_root_object", fixed_args: 2, variadic: false, effects: HelperEffects::PURE },
    RuntimeHelperEntry { id: RuntimeHelper::ReadRootSlot, symbol: "jx_rt_read_root_slot", fixed_args: 2, variadic: false, effects: HelperEffects::PURE },
    RuntimeHelperEntry { id: RuntimeHelper::StoreRootScalar, symbol: "jx_rt_store_root_scalar", fixed_args: 3, variadic: false, effects: HelperEffects::PURE },
    RuntimeHelperEntry { id: RuntimeHelper::StoreRootReference, symbol: "jx_rt_store_root_reference", fixed_args: 3, variadic: false, effects: HelperEffects::PURE },
    RuntimeHelperEntry { id: RuntimeHelper::LoadRootReference, symbol: "jx_rt_load_root_reference", fixed_args: 2, variadic: false, effects: HelperEffects::PURE },
    RuntimeHelperEntry { id: RuntimeHelper::ReleaseRoot, symbol: "jx_rt_release_root", fixed_args: 1, variadic: false, effects: HelperEffects::PURE },
    RuntimeHelperEntry { id: RuntimeHelper::RootShape, symbol: "jx_rt_root_shape", fixed_args: 1, variadic: false, effects: HelperEffects::PURE },
];

/// Every helper id, in discriminant order. Kept beside the table so tests can
/// prove the two never drift apart.
pub const RUNTIME_HELPER_ALL: &[RuntimeHelper] = &[
    RuntimeHelper::ToBoolean,
    RuntimeHelper::ToNumber,
    RuntimeHelper::ToNumeric,
    RuntimeHelper::ToString,
    RuntimeHelper::ToPrimitive,
    RuntimeHelper::ToObject,
    RuntimeHelper::ToPropertyKey,
    RuntimeHelper::TypeOf,
    RuntimeHelper::InstanceOf,
    RuntimeHelper::StrictEquals,
    RuntimeHelper::SameValueZero,
    RuntimeHelper::LooselyEquals,
    RuntimeHelper::GetProperty,
    RuntimeHelper::SetProperty,
    RuntimeHelper::HasProperty,
    RuntimeHelper::DeleteProperty,
    RuntimeHelper::DefineOwnProperty,
    RuntimeHelper::GetOwnProperty,
    RuntimeHelper::OwnPropertyKeys,
    RuntimeHelper::CallFunction,
    RuntimeHelper::Construct,
    RuntimeHelper::StringConcat,
    RuntimeHelper::StringCharAt,
    RuntimeHelper::StringLength,
    RuntimeHelper::ArrayPush,
    RuntimeHelper::MapGet,
    RuntimeHelper::MapSet,
    RuntimeHelper::MapHas,
    RuntimeHelper::MapDelete,
    RuntimeHelper::SetAdd,
    RuntimeHelper::SetHas,
    RuntimeHelper::SetDelete,
    RuntimeHelper::BigIntBinary,
    RuntimeHelper::RegExpExec,
    RuntimeHelper::TemporalMethod,
    RuntimeHelper::IntlFormat,
    RuntimeHelper::AllocObject,
    RuntimeHelper::PinRoot,
    RuntimeHelper::SameRootObject,
    RuntimeHelper::ReadRootSlot,
    RuntimeHelper::StoreRootScalar,
    RuntimeHelper::StoreRootReference,
    RuntimeHelper::LoadRootReference,
    RuntimeHelper::ReleaseRoot,
    RuntimeHelper::RootShape,
];

/// The table row for a helper, or `None` for an id with no row.
pub fn runtime_helper_entry(id: RuntimeHelper) -> Option<&'static RuntimeHelperEntry> {
    RUNTIME_HELPER_TABLE.iter().find(|row| row.id == id)
}

/// The `extern "C"` symbol a helper's calls import.
pub fn runtime_helper_symbol(id: RuntimeHelper) -> Option<&'static str> {
    runtime_helper_entry(id).map(|row| row.symbol)
}

/// The table row for a symbol (used by the lowering and by the
/// unresolved-`externals` check in `compile_via_llvm`).
pub fn runtime_helper_by_symbol(symbol: &str) -> Option<&'static RuntimeHelperEntry> {
    RUNTIME_HELPER_TABLE.iter().find(|row| row.symbol == symbol)
}

/// True when `symbol` is a declared runtime-helper import. A native unit that
/// imports anything else fails compilation of that unit (→ bytecode fallback)
/// instead of silently binding an arbitrary host symbol.
pub fn is_declared_runtime_symbol(symbol: &str) -> bool {
    runtime_helper_by_symbol(symbol).is_some()
}

/// How one argument slot of a helper call is encoded on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HelperArgKind {
    /// A tagged JS value: the word is the payload and the tag says how to
    /// read it. Used for values the helper must interpret as JavaScript.
    ///
    /// The lowering derives the tag from the argument's machine type — see
    /// `backend::llvm::builder::wire_tag_for_mtype`. That is sound only
    /// because the family specified below has exactly one tagged slot (a
    /// scalar value, which is an `i64` integer or an `f64` double) and
    /// `helper_arg_kinds` returns `None` for every other helper, so the
    /// convention cannot leak into a call it was not pinned for.
    Tagged,
    /// A bare machine word: a native root handle, a slot index, a shape id, a
    /// field count. The tag slot is written as [`WIRE_UNDEFINED`] and the
    /// shim reads the word with `RuntimeHelperArgs::arg_word`, which ignores
    /// the tag entirely.
    Raw,
}

/// The wire encoding of a helper's argument slots, in call order.
///
/// `None` means the encoding is NOT specified. The LLVM lowering refuses to
/// emit a call for such a helper rather than guessing a tag: a guessed tag is
/// a silent mis-encode that only surfaces once someone writes the shim, and
/// by then the caller has been wrong the whole time. The unit declines to
/// JX-VM bytecode, which is the same outcome the missing shim produces today.
///
/// The P0 object/root family is specified, and so is `CallFunction`'s pair
/// of fixed slots. `RootShape` is specified too: it is the one read a C2
/// runtime shape guard is built from, and pinning its single raw slot is what
/// lets a guard be emitted at all. Every other row is `None` until its shim
/// exists and its slots are pinned.
///
/// The slice pins the FIXED slots only. A variadic helper's tail is not a
/// static slice — its length is a property of the call site, not of the
/// helper — so it is declared by [`helper_wire_arity`] instead and carried
/// on the wire by the argc/args-pointer header described there. Keeping the
/// two apart is what lets the Cranelift lowering keep consuming this
/// function unchanged: its exact-arity check is the fail-closed floor for
/// that backend, and it must not be able to mistake a tail for a fixed slot.
pub fn helper_arg_kinds(id: RuntimeHelper) -> Option<&'static [HelperArgKind]> {
    use HelperArgKind::{Raw, Tagged};
    use RuntimeHelper::*;
    Some(match id {
        // (shape_id, field_count) — both are machine words, not JS values.
        AllocObject => &[Raw, Raw],
        // (object address) — HOST SIDE ONLY: adopt an object the host already
        // owns as a scope-owned strong root. Compiled code never passes a bare
        // object pointer, because a moving collection invalidates it.
        PinRoot => &[Raw],
        // (root handle, root handle) — identity is compared on handles.
        SameRootObject => &[Raw, Raw],
        // (root handle, slot index).
        ReadRootSlot => &[Raw, Raw],
        // (root handle, slot index, scalar value) — the value IS a JS value.
        StoreRootScalar => &[Raw, Raw, Tagged],
        // (owner root, slot index, child root).
        StoreRootReference => &[Raw, Raw, Raw],
        // (owner root, slot index).
        LoadRootReference => &[Raw, Raw],
        // (root handle).
        ReleaseRoot => &[Raw],
        // (root handle) — the answer is a shape id, a bare machine word.
        RootShape => &[Raw],
        // (callee root handle, this) — the two FIXED slots of C6 §6.
        //
        // The callee is a scope-owned root handle, not a tagged object word:
        // a bare `ObjectRef` is exactly what a moving collection invalidates,
        // so it crosses the boundary as `Raw` and the shim resolves the word
        // through the active scope. `this` is a tagged JS value.
        //
        // The variadic tail — the call's arguments — is deliberately NOT
        // pinned here: its length is a property of the call site, not of the
        // helper, so no static slice can describe it. The tail is declared by
        // [`helper_wire_arity`] and carried by the argc/args-pointer header
        // documented there. The LLVM lowering emits that header; the
        // Cranelift lowering's exact-arity check still declines every wider
        // call, which is the fail-closed floor for that backend.
        CallFunction => &[Raw, Tagged],
        _ => return None,
    })
}

/// The wire arity of a helper's slots: `(fixed, variadic)`.
///
/// `fixed` is the number of leading block slots whose encoding
/// [`helper_arg_kinds`] pins. `variadic` is whether the call site may append
/// a tail of further slots, and how that tail is carried.
///
/// A variadic tail is NOT stored in the fixed-size argument block. The block
/// holds `RUNTIME_HELPER_MAX_ARGS` slots (C6 §3.2 pins 6), and a JS call is
/// not bounded by that: `f(a,b,c,d,e,f,g,h)` has eight arguments and no
/// encoding that squeezes them into six slots is sound. So the tail lives in
/// a separate, scope-owned buffer — parallel `words`/`tags` arrays, the same
/// layout [`RuntimeHelperArgs`] uses — and the block's first two tail slots
/// carry the header instead:
///
/// ```text
///   slot 0        callee root handle      (Raw)
///   slot 1        this                    (Tagged)
///   slot 2        argc                    (Raw — number of tail arguments)
///   slot 3        args pointer            (Raw — address of the tail buffer)
///   tail buffer   words[0..argc], tags[0..argc]
/// ```
///
/// `argc` is the number of TAIL arguments, not the total slot count: the two
/// fixed slots are always present, so a zero-argument call encodes
/// `argc = 0` and a null pointer, and every wider call encodes
/// `argc = n` with a pointer to `n` word/tag pairs.
///
/// The buffer is an alloca in the caller's frame, so it dies with the frame
/// and the shim never stores it. It holds tagged JS values, which makes the
/// call site a safepoint whose stack map must cover the buffer as well as
/// the block — the LLVM lowering records it as an additional synthetic root
/// entry (see `lower_helper_call`).
///
/// This is an ADMISSION change, not an execution one: `jx_rt_call` still
/// declines every call (`JX_RT_FALLBACK`, counted) until C1 lands. What the
/// header buys is that the decline is now an informed one — the shim can see
/// the real arity and the real argument words instead of a block that
/// silently claimed two.
pub fn helper_wire_arity(id: RuntimeHelper) -> Option<(usize, bool)> {
    use RuntimeHelper::*;
    Some(match id {
        AllocObject => (2, false),
        PinRoot => (1, false),
        SameRootObject => (2, false),
        ReadRootSlot => (2, false),
        StoreRootScalar => (3, false),
        StoreRootReference => (3, false),
        LoadRootReference => (2, false),
        ReleaseRoot => (1, false),
        RootShape => (1, false),
        // (callee, this) fixed; the call's arguments form the variadic tail.
        CallFunction => (2, true),
        // Every other helper is unspecified until its shim exists, exactly as
        // `helper_arg_kinds` reports it.
        _ => return None,
    })
}

/// The machine signature every helper shares: one pointer to the argument
/// block in, one status code out (C6 §3.1).
pub fn runtime_helper_abi(_id: RuntimeHelper) -> NativeAbiSig {
    NativeAbiSig { params: vec![NativeScalar::I64], ret: NativeScalar::I64 }
}

/// Reserved dispatch-table id for a helper entry.
pub fn runtime_helper_dispatch_id(id: RuntimeHelper) -> u32 {
    RUNTIME_HELPER_ID_BASE + id as u32
}

/// Inverse of [`runtime_helper_dispatch_id`]; `None` for real func ids.
pub fn runtime_helper_from_dispatch_id(func_id: u32) -> Option<RuntimeHelper> {
    if func_id < RUNTIME_HELPER_ID_BASE {
        return None;
    }
    let offset = func_id - RUNTIME_HELPER_ID_BASE;
    RUNTIME_HELPER_ALL.iter().find(|h| **h as u32 == offset).copied()
}

/// Argument block for a generic runtime-helper call (C6 §3.2, wire v1).
///
/// The payload is machine words plus tags — see the wire-encoding notes
/// above. It is process-internal (host binary and shims are built from the
/// same crate); the frozen cross-process boundary is the C3 package format's
/// `abi_fingerprint` plus the not-yet-frozen `JXValue` encoding
/// (`spec/jxvalue-abi.md`).
///
/// The block lives on the native stack and holds GC references (root
/// handles), so a helper call site is a safepoint whose stack map must cover
/// the whole block.
#[derive(Debug, Clone)]
#[repr(C)]
pub struct RuntimeHelperArgs {
    /// Argument words; only `words[0..argc]` are meaningful.
    pub words: [u64; RUNTIME_HELPER_MAX_ARGS],
    /// Argument tags; `words[i]` is interpreted according to `tags[i]`.
    pub tags: [u64; RUNTIME_HELPER_MAX_ARGS],
    /// Arguments actually present.
    pub argc: u64,
    /// Out: result word when the helper returns [`JX_RT_OK`].
    pub ret: u64,
    /// Out: result tag when the helper returns [`JX_RT_OK`].
    pub ret_tag: u64,
    /// Out: exception word when the helper returns [`JX_RT_THROWN`].
    pub thrown: u64,
    /// Out: exception tag when the helper returns [`JX_RT_THROWN`].
    pub thrown_tag: u64,
}

impl RuntimeHelperArgs {
    /// Build a block for `args`. Too many arguments, or a value with no wire
    /// representation, is a clean error — the caller falls back to JX-VM
    /// bytecode rather than truncating or mis-encoding.
    pub fn new(args: &[Value]) -> Result<Self, RuntimeHelperError> {
        if args.len() > RUNTIME_HELPER_MAX_ARGS {
            return Err(RuntimeHelperError::Fallback(format!(
                "runtime helper block holds at most {} arguments, got {}; falling back to JX-VM bytecode",
                RUNTIME_HELPER_MAX_ARGS,
                args.len()
            )));
        }
        let mut words = [0u64; RUNTIME_HELPER_MAX_ARGS];
        let mut tags = [WIRE_UNDEFINED; RUNTIME_HELPER_MAX_ARGS];
        for (i, v) in args.iter().enumerate() {
            let Some((word, tag)) = encode_wire(v) else {
                return Err(RuntimeHelperError::Fallback(format!(
                    "value {v:?} has no native wire representation; falling back to JX-VM bytecode"
                )));
            };
            words[i] = word;
            tags[i] = tag;
        }
        Ok(RuntimeHelperArgs {
            words,
            tags,
            argc: args.len() as u64,
            ret: 0,
            ret_tag: WIRE_UNDEFINED,
            thrown: 0,
            thrown_tag: WIRE_UNDEFINED,
        })
    }

    /// Decode argument slot `i`. `None` when the slot is absent or the
    /// word/tag pair does not decode — the caller declines, never guesses.
    pub fn arg(&self, i: usize) -> Option<Value> {
        if i >= self.argc as usize {
            return None;
        }
        decode_wire(self.words[i], self.tags[i])
    }

    /// Decode argument slot `i` as a bare machine word (shape ids, slot
    /// indices, counts — values that are not JS values at all).
    pub fn arg_word(&self, i: usize) -> Option<u64> {
        if i >= self.argc as usize {
            return None;
        }
        Some(self.words[i])
    }

    /// Record the success result. `false` when `v` has no wire
    /// representation, in which case the caller must return
    /// [`JX_RT_FALLBACK`] instead of [`JX_RT_OK`].
    pub fn set_ret(&mut self, v: &Value) -> bool {
        match encode_wire(v) {
            Some((word, tag)) => {
                self.ret = word;
                self.ret_tag = tag;
                true
            }
            None => false,
        }
    }

    /// Record a native root handle as the result (tag [`WIRE_ROOT`]).
    ///
    /// A root handle is the only object currency compiled code may retain
    /// across a safepoint, so it is set directly rather than through
    /// [`RuntimeHelperArgs::set_ret`], which would reject it as an
    /// unrepresentable value.
    pub fn set_ret_root(&mut self, handle: u64) {
        self.ret = handle;
        self.ret_tag = WIRE_ROOT;
    }

    /// Record a raw word/tag result (booleans, counts, shape ids).
    pub fn set_ret_word(&mut self, word: u64, tag: u64) {
        self.ret = word;
        self.ret_tag = tag;
    }

    /// Decode the result as a native root handle.
    pub fn ret_root(&self) -> Option<u64> {
        (self.ret_tag == WIRE_ROOT).then_some(self.ret)
    }

    /// Record the thrown value. `false` when `v` has no wire representation.
    pub fn set_thrown(&mut self, v: &Value) -> bool {
        match encode_wire(v) {
            Some((word, tag)) => {
                self.thrown = word;
                self.thrown_tag = tag;
                true
            }
            None => false,
        }
    }

    /// The decoded success result, or `None` when it does not decode.
    pub fn ret_value(&self) -> Option<Value> {
        decode_wire(self.ret, self.ret_tag)
    }

    /// The decoded thrown value, or `None` when it does not decode.
    pub fn thrown_value(&self) -> Option<Value> {
        decode_wire(self.thrown, self.thrown_tag)
    }
}

/// Encode a tagged value into its `(word, tag)` wire pair.
///
/// `None` for every value the wire cannot carry. Strings, UTF-16 strings,
/// symbols, closures, bound methods and the TDZ sentinel are all rejected
/// here: a native unit that needs them must stay on the JX-VM path until the
/// `JXValue` boundary encoding (`spec/jxvalue-abi.md`) is frozen.
pub fn encode_wire(v: &Value) -> Option<(u64, u64)> {
    match v {
        Value::Undefined => Some((0, WIRE_UNDEFINED)),
        Value::Null => Some((0, WIRE_NULL)),
        Value::Bool(b) => Some((u64::from(*b), WIRE_BOOL)),
        Value::Int(i) => Some((u64::from(*i as u32), WIRE_INT32)),
        Value::Float(f) | Value::Number(f) => Some((f.to_bits(), WIRE_F64)),
        Value::Object(o) => Some((o.0 as u64, WIRE_OBJECT)),
        // An ill-formed string is lossily promoted: the surrogate pairs that
        // made it ill-formed cannot survive a UTF-8 round trip, and a
        // half-translated message is strictly better than no message at all.
        Value::String(s) => Some((intern_wire_string(s), WIRE_STRING)),
        Value::Utf16String(u) => Some((intern_wire_string(&String::from_utf16_lossy(u)), WIRE_STRING)),
        _ => None,
    }
}

/// Inverse of [`encode_wire`]. `None` for an unknown tag or a word that does
/// not fit the tag (for example a `WIRE_INT32` word outside `i32` range).
pub fn decode_wire(word: u64, tag: u64) -> Option<Value> {
    match tag {
        WIRE_UNDEFINED => Some(Value::Undefined),
        WIRE_NULL => Some(Value::Null),
        WIRE_BOOL => match word {
            0 => Some(Value::Bool(false)),
            1 => Some(Value::Bool(true)),
            _ => None,
        },
        WIRE_INT32 => u32::try_from(word).ok().map(|w| Value::Int(w as i32)),
        WIRE_F64 => Some(Value::Float(f64::from_bits(word))),
        WIRE_OBJECT => usize::try_from(word).ok().map(|n| Value::Object(ObjectRef(n))),
        WIRE_STRING => wire_string(word).map(|s| Value::String(s.into())),
        // A raw own-slot word has no JS-value representation by design: see
        // `WIRE_RAW`. Reporting "undecodable" here is what makes the host path
        // decline instead of inventing a tagged value for an unboxed word.
        WIRE_RAW => None,
        _ => None,
    }
}

/// Process-local table backing [`WIRE_STRING`].
///
/// Append-only and de-duplicated: an entry, once written, is never moved or
/// freed, so a decoded `Value::String` stays valid for the life of the
/// process without any generation check. The cost is that the table grows
/// with the number of *distinct* strings a helper ever puts on the wire —
/// bounded in practice by the distinct exception messages a program can
/// produce, and never by how often it produces them.
static WIRE_STRINGS: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// Intern `s` and return its stable wire index. Index 0 is reserved so a
/// zero-initialised word never decodes as the empty string.
fn intern_wire_string(s: &str) -> u64 {
    let mut table = WIRE_STRINGS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(idx) = table.iter().position(|existing| existing == s) {
        return (idx + 1) as u64;
    }
    table.push(s.to_string());
    table.len() as u64
}

/// The interned string for `word`, or `None` for an out-of-range index.
fn wire_string(word: u64) -> Option<String> {
    let idx = usize::try_from(word).ok()?.checked_sub(1)?;
    WIRE_STRINGS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(idx)
        .cloned()
}

/// Why a generic runtime-helper call did not produce a value.
#[derive(Debug, Clone, PartialEq)]
pub enum RuntimeHelperError {
    /// The helper threw; the tagged exception value is carried so the caller
    /// can propagate it (or deopt) without re-executing anything.
    Thrown(Value),
    /// The call could not be made or completed. The string names the reason
    /// and the JX-VM bytecode fallback.
    Fallback(String),
}

impl std::fmt::Display for RuntimeHelperError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RuntimeHelperError::Thrown(v) => write!(f, "runtime helper threw {v:?}"),
            RuntimeHelperError::Fallback(msg) => write!(f, "{msg}"),
        }
    }
}

/// Call a resolved helper entry point through the C ABI (C6 §3).
///
/// `entry` must be the address of an `extern "C" fn(*const RuntimeHelperArgs)
/// -> i64`. Arity is checked against the table row *before* any pointer is
/// built, so a malformed call never reaches a symbol.
fn call_runtime_helper(
    entry: usize,
    row: &RuntimeHelperEntry,
    args: &[Value],
) -> Result<Value, RuntimeHelperError> {
    if args.len() < row.fixed_args {
        return Err(RuntimeHelperError::Fallback(format!(
            "runtime helper {} expects at least {} argument(s), got {}; falling back to JX-VM bytecode",
            row.symbol,
            row.fixed_args,
            args.len()
        )));
    }
    if !row.variadic && args.len() != row.fixed_args {
        return Err(RuntimeHelperError::Fallback(format!(
            "runtime helper {} expects exactly {} argument(s), got {}; falling back to JX-VM bytecode",
            row.symbol,
            row.fixed_args,
            args.len()
        )));
    }
    let block = RuntimeHelperArgs::new(args)?;
    let f: extern "C" fn(*const RuntimeHelperArgs) -> i64 =
        unsafe { std::mem::transmute(entry as *const ()) };
    let status = f(&block);
    match status {
        JX_RT_OK => block
            .ret_value()
            .ok_or_else(|| {
                RuntimeHelperError::Fallback(format!(
                    "runtime helper {} returned an undecodable result word; falling back to JX-VM bytecode",
                    row.symbol
                ))
            }),
        JX_RT_THROWN => Err(RuntimeHelperError::Thrown(
            block
                .thrown_value()
                .unwrap_or(Value::Undefined),
        )),
        JX_RT_FALLBACK => Err(RuntimeHelperError::Fallback(format!(
            "runtime helper {} declined the operation; falling back to JX-VM bytecode",
            row.symbol
        ))),
        other => Err(RuntimeHelperError::Fallback(format!(
            "runtime helper {} returned unknown status {other}; falling back to JX-VM bytecode",
            row.symbol
        ))),
    }
}

/// Resolve an `extern "C"` symbol in the host process.
///
/// The in-process shim registry is consulted FIRST: it is deterministic,
/// needs no `--export-dynamic`, and cannot be shadowed by an unrelated
/// symbol of the same name in a loaded library. Only a symbol this crate
/// does not define falls through to the process symbol table.
///
/// A symbol that is present but NULL is treated as unresolved (standard
/// `dlsym` practice).
#[cfg(unix)]
pub fn resolve_runtime_symbol(symbol: &str) -> Option<usize> {
    if let Some(addr) = helper_symbols().get(symbol) {
        return Some(*addr);
    }
    let c_name = std::ffi::CString::new(symbol).ok()?;
    let ptr = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c_name.as_ptr()) };
    if ptr.is_null() {
        None
    } else {
        Some(ptr as usize)
    }
}

/// Non-Unix targets have no process symbol table to search, so only the
/// in-process shim registry can resolve a helper.
#[cfg(not(unix))]
pub fn resolve_runtime_symbol(symbol: &str) -> Option<usize> {
    helper_symbols().get(symbol).copied()
}

// ---------------------------------------------------------------------------
// P0: native object execution — canonical physical-heap scope and shims
// ---------------------------------------------------------------------------

use crate::gc::generational::{GcHandle, ObjectHeader};
use crate::runtime::context::NativeOrdinaryContext;
use crate::runtime::heap::{Heap as NativeHeap, NativeField};
use crate::runtime::layout::{FieldLayout, LayoutShapeId};

/// Auditable record of what a native scope actually did.
///
/// Every counter is an obligation that was discharged, not an assumption:
/// `reference_stores` and `reference_loads` are write-barrier points,
/// `allocations` are safepoints, and `fallbacks` are operations the native
/// unit could not prove and handed back to JX-VM.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NativeScopeStats {
    /// Canonical-heap allocations (each one is a GC safepoint).
    pub allocations: u64,
    /// Strong roots pinned (allocation, pin, and reference load).
    pub pins: u64,
    /// Strong roots released.
    pub releases: u64,
    /// Identity comparisons through `same_root_object`.
    pub identity_compares: u64,
    /// Raw inline-slot reads.
    pub slot_reads: u64,
    /// Scalar inline-slot writes.
    pub scalar_stores: u64,
    /// Reference stores — write-barrier points.
    pub reference_stores: u64,
    /// Reference loads — each yields a fresh independent root.
    pub reference_loads: u64,
    /// Operations the scope declined (→ JX-VM bytecode).
    pub fallbacks: u64,
}

impl NativeScopeStats {
    /// The zero record, for a thread that never ran a native scope.
    pub const ZERO: Self = Self {
        allocations: 0,
        pins: 0,
        releases: 0,
        identity_compares: 0,
        slot_reads: 0,
        scalar_stores: 0,
        reference_stores: 0,
        reference_loads: 0,
        fallbacks: 0,
    };
}

/// A native execution scope over the ONE canonical physical heap.
///
/// Compiled Metal code never holds a `GcHandle` by value across a call it
/// does not own, and never holds a bare `runtime::heap::ObjectRef` (a raw
/// pointer a moving collection invalidates). It holds a `u64` *native root
/// handle*: an index into this table. The table is the single place a handle
/// is translated, so a moving collection only has to rebind here — which is
/// exactly what `GcHandle` already guarantees, because it is slot+generation
/// checked rather than positional (WORKTRACK Round 54).
///
/// The handle is NOT a `CanonicalRoot` and NOT a `runtime::value::ObjectRef`
/// index. Those belong to the semantic heap, which is still a separate
/// physical owner until the VM ordinary-family cutover lands; bitcasting
/// between them is exactly the bug Round 54/55 forbid.
// F38: unique issuance serial, not merely physical slot identity. Native
// roots can be recycled without ABA even across different JX VM scopes.
const NATIVE_ROOT_SLOT_BITS: u32 = 24;
const NATIVE_ROOT_SLOT_MASK: u64 = (1u64 << NATIVE_ROOT_SLOT_BITS) - 1;
const NATIVE_ROOT_MAX_SERIAL: u64 = (1u64 << (64 - NATIVE_ROOT_SLOT_BITS)) - 1;
static NEXT_NATIVE_ROOT_SERIAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

pub struct NativeRuntimeScope {
    heap: *mut NativeHeap,
    /// Handle → pinned root. Index 0 is permanently `None`: handle 0 means
    /// "no object", so a zero-initialised native register is never mistaken
    /// for a live root.
    roots: Vec<Option<GcHandle>>,
    // Index-aligned public token. Each new root gets a globally fresh token.
    tokens: Vec<u64>,
    // Internal reusable slot indices, never external root tokens.
    free: Vec<u64>,
    /// Zero-initialisation scratch for `alloc_object`, reused across objects.
    ///
    /// The initial field image is a pure function of the shape's pointer mask,
    /// so it does not need a fresh `Vec` per allocation: the compiled
    /// allocation helper used to build one `Vec<NativeField>` for every object
    /// it created, i.e. one heap allocation per object on the native tier.
    /// The buffer is cleared (not shrunk) so its capacity is retained, and it
    /// is never a GC root — it holds `Bits(0)`/`NullReference` only, both of
    /// which are barrier-free non-references.
    init_scratch: Vec<NativeField>,
    /// Handles currently pinned by this scope, and the high-water mark of that
    /// number.
    ///
    /// `peak_live` is the metric that names the leak this scope used to have:
    /// it grew with the number of *allocations* rather than with the guest's
    /// live set, because nothing released a handle before `finish`. It is
    /// reported (to stderr only) when `JX_METAL_ROOTS` is set, and costs one
    /// increment per issuance/release otherwise.
    live: usize,
    peak_live: usize,
    stats: NativeScopeStats,
}

impl NativeRuntimeScope {
    fn new(heap: &mut NativeHeap) -> Self {
        NativeRuntimeScope {
            heap,
            roots: vec![None],
            tokens: vec![0],
            free: Vec::new(),
            init_scratch: Vec::new(),
            live: 0,
            peak_live: 0,
            stats: NativeScopeStats::ZERO,
        }
    }

    /// Enter a native execution scope over `heap`.
    ///
    /// Fails (never panics, never nests) when a scope is already active on
    /// this thread: a second scope would silently re-point the heap that
    /// live root handles resolve against.
    pub fn enter(heap: &mut NativeHeap) -> Result<NativeScopeGuard<'_>, String> {
        let active = NATIVE_SCOPE.with(|slot| slot.borrow().is_some());
        if active {
            return Err("a native runtime scope is already active on this thread".into());
        }
        NATIVE_SCOPE.with(|slot| *slot.borrow_mut() = Some(NativeRuntimeScope::new(heap)));
        Ok(NativeScopeGuard { heap: Some(heap) })
    }

    /// End the active scope, releasing every root it issued.
    fn end(heap: &mut NativeHeap) -> NativeScopeStats {
        NATIVE_SCOPE
            .with(|slot| slot.borrow_mut().take())
            .map(|scope| scope.finish(heap))
            .unwrap_or(NativeScopeStats::ZERO)
    }

    fn finish(mut self, heap: &mut NativeHeap) -> NativeScopeStats {
        let mut ctx = NativeOrdinaryContext::from_native_heap(heap);
        for slot in self.roots.iter_mut() {
            if let Some(root) = slot.take() {
                ctx.release_root(root);
                self.stats.releases += 1;
            }
        }
        self.roots.clear();
        self.tokens.clear();
        self.free.clear();
        // Opt-in observability for the pinned-root set. `peak_live` is the
        // number of objects the region held alive at once; with
        // `insert_root_releases` it tracks the guest's live set, without it it
        // tracked the region's allocation count.
        if std::env::var_os("JX_METAL_ROOTS").is_some() {
            eprintln!(
                "JX-METAL-ROOTS: allocations={} pins={} releases={} peak_live_roots={}",
                self.stats.allocations, self.stats.pins, self.stats.releases, self.peak_live
            );
        }
        self.stats
    }

    /// Issue a handle for `root`, reusing a freed slot when possible.
    fn issue(&mut self, root: GcHandle) -> Option<u64> {
        // The low 24 bits index the scope vector (up to 16M simultaneous
        // roots). A process-global 40-bit serial makes reissued handles
        // unique across free-slot reuse AND across entirely new scopes.
        let index = self.free.last().copied().unwrap_or(self.roots.len() as u64);
        if index > NATIVE_ROOT_SLOT_MASK { return None; }
        let serial = NEXT_NATIVE_ROOT_SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if serial == 0 || serial > NATIVE_ROOT_MAX_SERIAL { return None; }
        let token = (serial << NATIVE_ROOT_SLOT_BITS) | index;
        if let Some(reused) = self.free.pop() {
            self.roots[reused as usize] = Some(root);
            self.tokens[reused as usize] = token;
        } else {
            self.roots.push(Some(root));
            self.tokens.push(token);
        }
        self.live += 1;
        if self.live > self.peak_live {
            self.peak_live = self.live;
        }
        Some(token)
    }

    fn root_of(&self, handle: u64) -> Option<GcHandle> {
        let index = (handle & NATIVE_ROOT_SLOT_MASK) as usize;
        if self.tokens.get(index).copied() != Some(handle) { return None; }
        self.roots.get(index).copied().flatten()
    }

    // -- operations -------------------------------------------------------

    /// Allocate in the canonical physical heap and pin BEFORE returning, so
    /// no safepoint can separate the allocation from its root.
    ///
    /// Every field starts as the shape's declared zero value: `Bits(0)` for a
    /// non-reference slot, `NullReference` for a GC-reference slot. The
    /// reference mask is read from the collector's own descriptor, never
    /// guessed, and `allocate_rooted` re-validates it before allocating.
    fn alloc_object(&mut self, shape_id: u32, count: usize) -> Option<u64> {
        let shape = LayoutShapeId(shape_id);
        let heap = unsafe { &*self.heap };
        let layout = heap.get_layout(shape)?;
        if layout.fields.len() != count {
            return None;
        }
        let mask = heap.gc().native_shape_mask(u16::try_from(shape_id).ok()?)?;
        if mask.len() != count {
            return None;
        }
        // Reuse the scope's scratch image instead of allocating one `Vec` per
        // object. `clear()` keeps the capacity, and every element is
        // overwritten below, so no stale field value can survive.
        self.init_scratch.clear();
        self.init_scratch.extend(mask.iter().map(|&is_ref| {
            if is_ref {
                NativeField::NullReference
            } else {
                NativeField::Bits(0)
            }
        }));
        // `allocate_rooted` validates shape, layout and mask, allocates, and
        // pins the new object before returning: the root exists before any
        // caller-visible safepoint can run.
        let root = NativeOrdinaryContext::from_native_heap(unsafe { &mut *self.heap })
            .allocate_rooted(shape, &self.init_scratch)
            .ok()?;
        let token = self.issue(root);
        if token.is_none() {
            unsafe { &mut *self.heap }.release_native_handle(root);
            return None;
        }
        self.stats.allocations += 1;
        self.stats.pins += 1;
        token
    }

    /// Adopt an object the host already owns, as a scope-owned strong root.
    ///
    /// HOST SIDE ONLY: compiled code must never call this, because a bare
    /// `ObjectRef` is a raw pointer that a moving collection invalidates.
    /// The host pins it into a `GcHandle` before any compiled code can run.
    pub fn pin_object(&mut self, object: crate::runtime::heap::ObjectRef) -> Option<u64> {
        let root = unsafe { &mut *self.heap }.pin_native_object(object);
        let token = self.issue(root);
        if token.is_none() {
            unsafe { &mut *self.heap }.release_native_handle(root);
        } else {
            self.stats.pins += 1;
        }
        token
    }

    /// F38: copy an independently rooted VM physical alias into the scope.
    /// A fresh alias avoids double-releasing the receipt owned by the
    /// canonical lease; both names remain stable across moving collection.
    fn pin_existing_physical_alias(&mut self, physical: GcHandle) -> Option<u64> {
        let alias = unsafe { &mut *self.heap }.gc_mut().alias_handle(physical)?;
        let token = self.issue(alias);
        if token.is_none() {
            unsafe { &mut *self.heap }.release_native_handle(alias);
        } else {
            self.stats.pins += 1;
        }
        token
    }

    /// Logical identity: two independent handles to one payload compare equal.
    fn same_object(&mut self, a: u64, b: u64) -> Option<bool> {
        let (ra, rb) = (self.root_of(a)?, self.root_of(b)?);
        let same = NativeOrdinaryContext::from_native_heap(unsafe { &mut *self.heap })
            .same_object(ra, rb)
            .ok()?;
        self.stats.identity_compares += 1;
        Some(same)
    }

    /// Raw own-data slot read. NOT JavaScript `[[Get]]`.
    ///
    /// The compiled helper ABI already carries the certified slot *index*, so
    /// no field name is materialised: the previous shape of this call cloned
    /// the layout's `String` and handed it to a name-addressed load that
    /// searched the layout for the position it had just come from — one heap
    /// allocation and one name scan per slot operation, on every object field
    /// the native tier touches. `NativeOrdinaryContext::load_own_data_at`
    /// validates the index directly (and fails closed on an ambiguous or
    /// out-of-line field, exactly as the name-addressed path did).
    ///
    /// A reference result is issued as a FRESH scope-owned strong root before
    /// returning, so it is released exactly once at scope end even when the
    /// caller declines to take it.
    fn read_slot(&mut self, handle: u64, index: usize) -> Option<NativeSlotRead> {
        let root = self.root_of(handle)?;
        let field = NativeOrdinaryContext::from_native_heap(unsafe { &mut *self.heap })
            .load_own_data_at(root, index)
            .ok()?;
        self.stats.slot_reads += 1;
        match field {
            NativeField::Bits(bits) => Some(NativeSlotRead::Scalar(bits)),
            NativeField::NullReference => Some(NativeSlotRead::Null),
            NativeField::Reference(child) => {
                let Some(token) = self.issue(child) else {
                    unsafe { &mut *self.heap }.release_native_handle(child);
                    return None;
                };
                self.stats.pins += 1;
                self.stats.reference_loads += 1;
                Some(NativeSlotRead::Reference(token))
            }
        }
    }

    /// Raw own-slot write of a scalar. The canonical owner rejects a
    /// reference value here; those go through `store_reference`.
    fn store_scalar(&mut self, handle: u64, index: usize, bits: u64) -> Option<()> {
        let root = self.root_of(handle)?;
        NativeOrdinaryContext::from_native_heap(unsafe { &mut *self.heap })
            .store_own_data_at(root, index, NativeField::Bits(bits))
            .ok()?;
        self.stats.scalar_stores += 1;
        Some(())
    }

    /// Reference store — a write-barrier point. The canonical owner validates
    /// the field's GC mask and the child root, then applies the collector's
    /// remembered-set/SATB barrier; this scope records that the point was
    /// reached so the obligation is auditable rather than assumed.
    fn store_reference(&mut self, owner: u64, index: usize, child: u64) -> Option<()> {
        let (owner_root, child_root) = (self.root_of(owner)?, self.root_of(child)?);
        NativeOrdinaryContext::from_native_heap(unsafe { &mut *self.heap })
            .store_own_data_at(owner_root, index, NativeField::Reference(child_root))
            .ok()?;
        self.stats.reference_stores += 1;
        Some(())
    }

    /// Load an object-valued slot as a FRESH independent strong root.
    fn load_reference(&mut self, owner: u64, index: usize) -> Option<u64> {
        match self.read_slot(owner, index)? {
            NativeSlotRead::Reference(handle) => Some(handle),
            // A scalar or null slot issues no root, so there is nothing to
            // hand back and nothing to release.
            NativeSlotRead::Scalar(_) | NativeSlotRead::Null => None,
        }
    }

    /// Release one strong root. The canonical owner clears the handle slot,
    /// so a reused handle cannot resurrect the old object.
    fn release(&mut self, handle: u64) -> Option<()> {
        let root = self.root_of(handle)?;
        let released = NativeOrdinaryContext::from_native_heap(unsafe { &mut *self.heap })
            .release_root(root);
        if !released {
            return None;
        }
        let index = handle & NATIVE_ROOT_SLOT_MASK;
        self.roots[index as usize] = None;
        self.free.push(index);
        if self.live > 0 {
            self.live -= 1;
        }
        self.stats.releases += 1;
        Some(())
    }

    /// The object's OWN header shape id, as the collector records it.
    ///
    /// This is what a C2 runtime shape guard compares against. It is read
    /// from the live header through the same handle resolution every other
    /// operation uses, so it is the object's identity *now*: a handle to an
    /// object whose shape changed answers with the new id, and a handle to a
    /// different object with the same field layout answers with that object's
    /// own id. Neither is the id the compile-time facts assumed, which is
    /// exactly why the caller must compare rather than trust.
    ///
    /// `None` — a decline — for a released, foreign, zero or out-of-range
    /// handle. The caller treats that as "the guard did not pass", never as
    /// "the shape is whatever I expected".
    fn root_shape(&self, handle: u64) -> Option<u32> {
        let root = self.root_of(handle)?;
        let object = unsafe { &*self.heap }.resolve_native_handle(root)?;
        // SAFETY: `resolve_native_handle` returned a live, handle-owned
        // object, so its header is readable. The id is widened from the
        // header's `u16` to the `u32` the layout table is keyed by.
        Some(u32::from(unsafe { (*object.as_ptr()).shape_id }))
    }

    // -- host-side introspection ------------------------------------------

    /// Stats recorded by the most recently ended scope on this thread.
    pub fn last_scope_stats() -> NativeScopeStats {
        LAST_SCOPE_STATS.with(|cell| cell.get())
    }

    /// Whether a native scope is active on this thread.
    pub fn scope_active() -> bool {
        NATIVE_SCOPE.with(|slot| slot.borrow().is_some())
    }

    /// Number of live root handles in the active scope (0 when none).
    pub fn active_root_count() -> usize {
        NATIVE_SCOPE.with(|slot| {
            slot.borrow()
                .as_ref()
                .map(|scope| scope.roots.iter().filter(|r| r.is_some()).count())
                .unwrap_or(0)
        })
    }

    /// Resolve a native root handle to the physical object it denotes.
    ///
    /// HOST SIDE ONLY. Compiled code must never call this: it yields a bare
    /// `runtime::heap::ObjectRef`, which a moving collection invalidates. The
    /// VM uses it to adopt an object the native region produced.
    pub fn host_object_of(handle: u64) -> Option<crate::runtime::heap::ObjectRef> {
        NATIVE_SCOPE.with(|slot| {
            let borrow = slot.borrow();
            let scope = borrow.as_ref()?;
            let root = scope.root_of(handle)?;
            unsafe { &*scope.heap }.resolve_native_handle(root)
        })
    }
}

/// F38: a native region exclusively borrowing the actual VM physical
/// collector. Canonical and physical root receipts are paired by design:
/// a physical GcHandle alone cannot identify a semantic JX ObjectRef.
struct VmCompileScopeFlag;
impl VmCompileScopeFlag {
    fn enter() -> Result<Self, String> {
        if VM_COMPILE_SCOPE.with(|f| f.replace(true)) {
            return Err("F38 nested VM-backed native compilation refused".into());
        }
        Ok(Self)
    }
}
impl Drop for VmCompileScopeFlag {
    fn drop(&mut self) { VM_COMPILE_SCOPE.with(|f| f.set(false)); }
}

struct VmLeaseScopeFlag;
impl VmLeaseScopeFlag {
    fn enter() -> Result<Self, String> {
        if NativeRuntimeScope::scope_active() || VM_LEASE_SCOPE.with(|f| f.replace(true)) {
            return Err("F38 nested native VM heap lease refused".into());
        }
        Ok(Self)
    }
}
impl Drop for VmLeaseScopeFlag {
    fn drop(&mut self) {
        VM_NATIVE_ENTRY_TOKEN.with(|f| f.set(false));
        VM_LEASE_SCOPE.with(|f| f.set(false));
    }
}

pub struct NativeVmHeapLease<'a> {
    semantic: &'a mut crate::runtime::value::Heap,
    receipts: Vec<(crate::runtime::value::CanonicalRoot, GcHandle)>,
}

impl<'a> NativeVmHeapLease<'a> {
    pub fn new(semantic: &'a mut crate::runtime::value::Heap) -> Self {
        Self { semantic, receipts: Vec::new() }
    }

    /// The only heap native VM code may enter; lazily creates the existing
    /// VM-owned collector and preserves its reserved HeapObject shape.
    pub fn physical_heap(&mut self) -> &mut NativeHeap {
        self.semantic.lease_native_physical_heap_for_metal()
    }

    /// Pin an ALREADY-existing ordinary JS object into both lifetime domains.
    /// An allocation in a raw native shape has no semantic ObjectRef and is
    /// NOT convertible here: a separate checked adoption API is required.
    pub fn pin_existing(
        &mut self,
        object: crate::runtime::value::ObjectRef,
    ) -> Result<(crate::runtime::value::CanonicalRoot, GcHandle), String> {
        let canonical = self.semantic.pin_migrated_root(object)
            .ok_or("F38 refuses a non-migrated, stale or foreign semantic object")?;
        let Some(physical) = self.semantic.pin_physical_from_canonical_root(canonical) else {
            self.semantic.release_root(canonical);
            return Err("F38 could not root the canonical VM object physically".into());
        };
        self.receipts.push((canonical, physical));
        Ok((canonical, physical))
    }

    /// F38: one native-requested ordinary JS allocation through the VM's
    /// authoritative semantic allocator, never the raw native-shape ABI.
    ///
    /// The `prototype` is a canonical root receipt, NOT an untrusted numeric
    /// ObjectRef. A foreign or released receipt is rejected before allocation.
    /// The VM's own `Object` shape installs the correct HeapObject payload in
    /// its reserved physical GC descriptor. Thus normal JS [[Get]]/[[Set]],
    /// shape transitions, `===`, prototype links and moving-GC all use one
    /// semantic identity; no native raw slots are reinterpreted as JS values.
    ///
    /// This host-side operation is usable at an explicit native allocation
    /// boundary where NO NativeRuntimeScope is active. It does not yet license
    /// LLVM `AllocObject` emission while native code holds live handles:
    /// doing so requires an additional audited helper and receiver/StateMap.
    pub fn allocate_ordinary(
        &mut self,
        prototype: Option<crate::runtime::value::CanonicalRoot>,
    ) -> Result<(
        crate::runtime::value::ObjectRef,
        crate::runtime::value::CanonicalRoot,
        GcHandle,
    ), String> {
        if NativeRuntimeScope::scope_active() {
            return Err("F38 canonical allocation cannot reenter an active native root scope".into());
        }
        let proto = match prototype {
            Some(receipt) => {
                let obj = self.semantic.resolve_root(receipt)
                    .ok_or("F38 canonical allocation rejects stale or foreign prototype root")?;
                // `set_proto_link` stores index+1 in a u32, so check before
                // any allocation or panic-capable field mutation.
                if u32::try_from(obj.0).ok().and_then(|v| v.checked_add(1)).is_none() {
                    return Err("F38 prototype index exceeds the VM encoded prototype range".into());
                }
                Some(obj)
            }
            None => None, // a proven null prototype is a valid JS object
        };
        let shape = self.semantic.create_shape(
            "Object".into(), Vec::new(), Vec::new(), 0,
            crate::ir::types::ElemKind::PackedObject,
        );
        let obj = self.semantic.try_allocate(shape, 0)?;
        crate::runtime::object::set_proto_link(self.semantic.get_mut(obj), proto);
        // Before returning the guest-observable ObjectRef, pin BOTH
        // lifetime domains. The allocation is not handed to native code
        // until this succeeds, and the lease releases both receipts on Drop.
        let (canonical, physical) = self.pin_existing(obj)?;
        Ok((obj, canonical, physical))
    }

    pub fn receipt_count(&self) -> usize { self.receipts.len() }
}

impl Drop for NativeVmHeapLease<'_> {
    fn drop(&mut self) {
        // Release independently minted alias receipts before canonical roots;
        // neither owning handle is a bare pointer, and neither may outlive
        // the VM isolate. A live native scope must be ended before this Drop.
        debug_assert!(!NativeRuntimeScope::scope_active(),
            "native scope must end before VM physical lease");
        for (canonical, physical) in self.receipts.drain(..).rev() {
            if let Some(heap) = self.semantic.native_physical_heap_mut() {
                heap.release_native_handle(physical);
            }
            self.semantic.release_root(canonical);
        }
    }
}

/// Result of a raw own-data slot read.
///
/// A scalar slot yields an unboxed machine word ([`WIRE_RAW`]); a reference
/// slot yields a scope-owned root handle ([`WIRE_ROOT`]); a null reference
/// yields nothing to hand back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeSlotRead {
    /// Unboxed machine word from a non-reference own-data slot.
    Scalar(u64),
    /// The slot holds the null reference.
    Null,
    /// The slot holds an object; the word is a fresh scope root handle.
    Reference(u64),
}

thread_local! {
    static NATIVE_SCOPE: std::cell::RefCell<Option<NativeRuntimeScope>> =
        std::cell::RefCell::new(None);
    static LAST_SCOPE_STATS: std::cell::Cell<NativeScopeStats> =
        std::cell::Cell::new(NativeScopeStats::ZERO);
    static VM_LEASE_SCOPE: std::cell::Cell<bool> = std::cell::Cell::new(false);
    /// True only while get_or_compile is preparing a VM-backed image. Shape
    /// descriptors discovered in that preparation are installed into the VM
    /// owner at admission, never the standalone harness heap.
    static VM_COMPILE_SCOPE: std::cell::Cell<bool> = std::cell::Cell::new(false);
    /// One-shot privilege for the exact native entry initiated by the VM.
    /// Guest callbacks cannot acquire it and cannot nest another dispatcher
    /// call while the canonical physical heap is mutably leased.
    static VM_NATIVE_ENTRY_TOKEN: std::cell::Cell<bool> = std::cell::Cell::new(false);
}

/// Proof that a native scope is active on this thread.
///
/// Holds the exclusive `&mut NativeHeap` borrow for the whole native region,
/// so no other owner can touch the heap while compiled code may hold root
/// handles. Dropping the guard ends the scope and releases every root it
/// issued.
pub struct NativeScopeGuard<'a> {
    heap: Option<&'a mut NativeHeap>,
}

impl<'a> Drop for NativeScopeGuard<'a> {
    fn drop(&mut self) {
        if let Some(heap) = self.heap.take() {
            let stats = NativeRuntimeScope::end(heap);
            LAST_SCOPE_STATS.with(|cell| cell.set(stats));
        }
    }
}

/// Run `body` against the active scope.
///
/// A missing scope, a declined operation, or a panic all produce `None` —
/// never a fabricated value and never an abort.
fn run_in_scope<T>(body: impl FnOnce(&mut NativeRuntimeScope) -> Option<T>) -> Option<T> {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        NATIVE_SCOPE.with(|slot| {
            let mut borrow = slot.borrow_mut();
            let scope = borrow.as_mut()?;
            body(scope)
        })
    }));
    outcome.ok().flatten()
}

/// Borrow the caller's block for writing the result. The block is this
/// process's own stack allocation; `None` only for a null pointer.
unsafe fn block_mut(block: *const RuntimeHelperArgs) -> Option<&'static mut RuntimeHelperArgs> {
    if block.is_null() {
        return None;
    }
    Some(unsafe { &mut *(block as *mut RuntimeHelperArgs) })
}

// -- shims (C6 §8 item 1: the object/root family) ---------------------------
//
// Every shim below is a thin, callback-free shell over the canonical owner
// in `src/runtime/context.rs`. It performs no JS semantics of its own: no
// prototype walk, no accessor, no Proxy, no guest call. Anything observable
// stays on the JX-VM continuation path.

/// `(shape_id, field_count) -> root handle`.
#[no_mangle]
pub extern "C" fn jx_rt_alloc_object(block: *const RuntimeHelperArgs) -> i64 {
    ledger_helper_call();
    let Some(b) = (unsafe { block.as_ref() }) else { return JX_RT_FALLBACK };
    let shape = b.arg_word(0).and_then(|w| u32::try_from(w).ok());
    let count = b.arg_word(1).and_then(|w| usize::try_from(w).ok());
    let (Some(shape), Some(count)) = (shape, count) else { return JX_RT_FALLBACK };
    let handle = run_in_scope(|scope| {
        let issued = scope.alloc_object(shape, count);
        if issued.is_none() {
            scope.stats.fallbacks += 1;
        }
        issued
    });
    match handle {
        Some(handle) => match unsafe { block_mut(block) } {
            Some(b) => {
                b.set_ret_root(handle);
                JX_RT_OK
            }
            None => JX_RT_FALLBACK,
        },
        None => JX_RT_FALLBACK,
    }
}

/// `(object address) -> root handle`.
///
/// The word is the raw address of a `runtime::heap::ObjectRef` the HOST
/// already owns. HOST SIDE ONLY: compiled code must never call this, because
/// a bare object pointer is exactly what a moving collection invalidates.
/// The host pins it into a `GcHandle` before any compiled code can run.
#[no_mangle]
pub extern "C" fn jx_rt_pin_root(block: *const RuntimeHelperArgs) -> i64 {
    ledger_helper_call();
    let Some(b) = (unsafe { block.as_ref() }) else { return JX_RT_FALLBACK };
    let object = b
        .arg_word(0)
        .and_then(|w| usize::try_from(w).ok())
        .and_then(|addr| std::ptr::NonNull::new(addr as *mut ObjectHeader))
        .map(crate::runtime::heap::ObjectRef);
    let Some(object) = object else { return JX_RT_FALLBACK };
    let handle = run_in_scope(|scope| {
        let issued = scope.pin_object(object);
        if issued.is_none() {
            scope.stats.fallbacks += 1;
        }
        issued
    });
    match handle {
        Some(handle) => match unsafe { block_mut(block) } {
            Some(b) => {
                b.set_ret_root(handle);
                JX_RT_OK
            }
            None => JX_RT_FALLBACK,
        },
        None => JX_RT_FALLBACK,
    }
}

/// `(a, b) -> bool` — logical identity, never token-slot equality.
#[no_mangle]
pub extern "C" fn jx_rt_same_root_object(block: *const RuntimeHelperArgs) -> i64 {
    ledger_helper_call();
    let Some(b) = (unsafe { block.as_ref() }) else { return JX_RT_FALLBACK };
    let a = b.arg_word(0);
    let c = b.arg_word(1);
    let (Some(a), Some(c)) = (a, c) else { return JX_RT_FALLBACK };
    let same = run_in_scope(|scope| {
        let answer = scope.same_object(a, c);
        if answer.is_none() {
            scope.stats.fallbacks += 1;
        }
        answer
    });
    match same {
        Some(same) => match unsafe { block_mut(block) } {
            Some(b) => {
                b.set_ret_word(u64::from(same), WIRE_BOOL);
                JX_RT_OK
            }
            None => JX_RT_FALLBACK,
        },
        None => JX_RT_FALLBACK,
    }
}

/// `(root, index) -> raw word` (tag [`WIRE_RAW`]) or root handle
/// (tag [`WIRE_ROOT`]). Object-valued *scalar* slots are declined.
///
/// This is a raw own-data slot read, NOT JavaScript `[[Get]]`: no prototype
/// walk, no accessor, no Proxy, no guest callback. The returned word is an
/// unboxed machine word, not a tagged JS value — see [`WIRE_RAW`].
#[no_mangle]
pub extern "C" fn jx_rt_read_root_slot(block: *const RuntimeHelperArgs) -> i64 {
    ledger_helper_call();
    let Some(b) = (unsafe { block.as_ref() }) else { return JX_RT_FALLBACK };
    let handle = b.arg_word(0);
    let index = b.arg_word(1).and_then(|w| usize::try_from(w).ok());
    let (Some(handle), Some(index)) = (handle, index) else { return JX_RT_FALLBACK };
    let read = run_in_scope(|scope| {
        let read = scope.read_slot(handle, index);
        if read.is_none() {
            scope.stats.fallbacks += 1;
        }
        read
    });
    let Some(read) = read else { return JX_RT_FALLBACK };
    match unsafe { block_mut(block) } {
        Some(b) => match read {
            NativeSlotRead::Scalar(bits) => {
                b.set_ret_word(bits, WIRE_RAW);
                JX_RT_OK
            }
            NativeSlotRead::Reference(child) => {
                b.set_ret_root(child);
                JX_RT_OK
            }
            // A null reference has no root to hand back and no scalar word:
            // the caller must fall back rather than treat null as 0.
            NativeSlotRead::Null => JX_RT_FALLBACK,
        },
        None => JX_RT_FALLBACK,
    }
}

/// `(root, index, raw scalar word) -> ()`.
///
/// The word is stored verbatim: the sign-extended `i32` for [`WIRE_INT32`],
/// the IEEE-754 bit pattern for [`WIRE_F64`]. Reference stores go through
/// [`jx_rt_store_root_reference`] so the canonical owner can apply its write
/// barrier.
#[no_mangle]
pub extern "C" fn jx_rt_store_root_scalar(block: *const RuntimeHelperArgs) -> i64 {
    ledger_helper_call();
    let Some(b) = (unsafe { block.as_ref() }) else { return JX_RT_FALLBACK };
    let handle = b.arg_word(0);
    let index = b.arg_word(1).and_then(|w| usize::try_from(w).ok());
    let bits = b.arg_word(2);
    let (Some(handle), Some(index), Some(bits)) = (handle, index, bits) else {
        return JX_RT_FALLBACK;
    };
    let stored = run_in_scope(|scope| {
        let ok = scope.store_scalar(handle, index, bits);
        if ok.is_none() {
            scope.stats.fallbacks += 1;
        }
        ok
    });
    if stored.is_some() {
        JX_RT_OK
    } else {
        JX_RT_FALLBACK
    }
}

/// `(owner, index, child) -> ()` — a write-barrier point.
#[no_mangle]
pub extern "C" fn jx_rt_store_root_reference(block: *const RuntimeHelperArgs) -> i64 {
    ledger_helper_call();
    let Some(b) = (unsafe { block.as_ref() }) else { return JX_RT_FALLBACK };
    let owner = b.arg_word(0);
    let index = b.arg_word(1).and_then(|w| usize::try_from(w).ok());
    let child = b.arg_word(2);
    let (Some(owner), Some(index), Some(child)) = (owner, index, child) else {
        return JX_RT_FALLBACK;
    };
    let stored = run_in_scope(|scope| {
        let ok = scope.store_reference(owner, index, child);
        if ok.is_none() {
            scope.stats.fallbacks += 1;
        }
        ok
    });
    if stored.is_some() {
        JX_RT_OK
    } else {
        JX_RT_FALLBACK
    }
}

/// `(owner, index) -> root handle` — a fresh independent strong root.
#[no_mangle]
pub extern "C" fn jx_rt_load_root_reference(block: *const RuntimeHelperArgs) -> i64 {
    ledger_helper_call();
    let Some(b) = (unsafe { block.as_ref() }) else { return JX_RT_FALLBACK };
    let owner = b.arg_word(0);
    let index = b.arg_word(1).and_then(|w| usize::try_from(w).ok());
    let (Some(owner), Some(index)) = (owner, index) else { return JX_RT_FALLBACK };
    let handle = run_in_scope(|scope| {
        let issued = scope.load_reference(owner, index);
        if issued.is_none() {
            scope.stats.fallbacks += 1;
        }
        issued
    });
    match handle {
        Some(handle) => match unsafe { block_mut(block) } {
            Some(b) => {
                b.set_ret_root(handle);
                JX_RT_OK
            }
            None => JX_RT_FALLBACK,
        },
        None => JX_RT_FALLBACK,
    }
}

/// `(root) -> ()`.
#[no_mangle]
pub extern "C" fn jx_rt_release_root(block: *const RuntimeHelperArgs) -> i64 {
    ledger_helper_call();
    let Some(b) = (unsafe { block.as_ref() }) else { return JX_RT_FALLBACK };
    let handle = b.arg_word(0);
    let Some(handle) = handle else { return JX_RT_FALLBACK };
    let released = run_in_scope(|scope| {
        let ok = scope.release(handle);
        if ok.is_none() {
            scope.stats.fallbacks += 1;
        }
        ok
    });
    if released.is_some() {
        JX_RT_OK
    } else {
        JX_RT_FALLBACK
    }
}

/// `(root) -> raw word` (tag [`WIRE_RAW`]) — the object's own header shape id.
///
/// The primitive a C2 runtime shape guard is built from. The answer is the
/// collector's current record of what the object is, so a guard that compares
/// it against the shape its fixed-offset access was admitted under is a real
/// check rather than a restatement of the assumption.
///
/// A decline (`JX_RT_FALLBACK`) is the answer for a released, foreign or zero
/// handle: the caller cannot take the fast path on a shape it could not read.
/// The result is a bare machine word under [`WIRE_RAW`], never a tagged JS
/// value — a shape id is not a JS value and must not be decodable as one.
#[no_mangle]
pub extern "C" fn jx_rt_root_shape(block: *const RuntimeHelperArgs) -> i64 {
    ledger_helper_call();
    let Some(b) = (unsafe { block.as_ref() }) else { return JX_RT_FALLBACK };
    let handle = b.arg_word(0);
    let Some(handle) = handle else { return JX_RT_FALLBACK };
    let shape = run_in_scope(|scope| {
        let shape = scope.root_shape(handle);
        if shape.is_none() {
            scope.stats.fallbacks += 1;
        }
        shape
    });
    match shape {
        Some(shape) => match unsafe { block_mut(block) } {
            Some(b) => {
                b.set_ret_word(u64::from(shape), WIRE_RAW);
                JX_RT_OK
            }
            None => JX_RT_FALLBACK,
        },
        None => JX_RT_FALLBACK,
    }
}

/// `(callee root handle, this, argc, args_ptr, ...args) -> result`.
///
/// The two FIXED slots of C6 §6: the callee is a scope-owned root handle
/// (`Raw`), `this` is a tagged JS value. The variadic tail — the call's
/// arguments — is NOT in the block: the block holds six slots and a JS call
/// is not bounded by six. Slots 2 and 3 carry the tail header instead (see
/// [`helper_wire_arity`]): `argc` is the number of tail arguments and
/// `args_ptr` addresses a caller-owned buffer of `argc` word/tag pairs.
///
/// The shim resolves the callee and then DECLINES. Performing the call is
/// re-entrant JS execution: it needs a nested frame, a GC stack map covering
/// that frame, and the C1 callback-return protocol to rebuild the logical
/// state when the callee returns (`spec/native_runtime_abi.md` §8 item 3 —
/// not yet wired). No shim in this family performs JS semantics of its own,
/// so the call stays on the JX-VM continuation path, which is always correct.
///
/// The callee is resolved rather than assumed so the decline is informed: a
/// handle this scope never issued is a stale root, which is not the same
/// failure as a live callee whose call is simply unavailable here. Both
/// answer `JX_RT_FALLBACK` today; conflating them would hide the first.
///
/// The header is CHECKED, not trusted. A non-zero `argc` with a null
/// `args_ptr` is a malformed encoding — the caller promised arguments it did
/// not provide — and it declines before the callee is resolved, because a
/// caller that cannot encode its own arity has already lost the call. The
/// shim never dereferences `args_ptr` (it performs no call), so the check is
/// a validity assertion about the wire, not a safety one.
#[no_mangle]
pub extern "C" fn jx_rt_call(block: *const RuntimeHelperArgs) -> i64 {
    ledger_helper_call();
    let Some(b) = (unsafe { block.as_ref() }) else { return JX_RT_FALLBACK };
    // Both fixed slots must be present. A short block is the caller's arity
    // error, not a zero-argument call.
    if b.argc < 2 {
        return JX_RT_FALLBACK;
    }
    let Some(callee) = b.arg_word(0) else { return JX_RT_FALLBACK };
    // `this` is a tagged JS value: it must decode, or the caller encoded a
    // slot under a tag it does not have.
    if b.arg(1).is_none() {
        return JX_RT_FALLBACK;
    }
    // The tail header: argc in slot 2, the buffer pointer in slot 3. A block
    // too short to carry the header is a fixed-slot arity error and declines
    // above; a header that promises arguments without a buffer is malformed.
    let tail_argc = b.arg_word(2).unwrap_or(0);
    let tail_ptr = b.arg_word(3).unwrap_or(0);
    if tail_argc > 0 && tail_ptr == 0 {
        return JX_RT_FALLBACK;
    }
    let live = run_in_scope(|scope| {
        let root = scope.root_of(callee);
        scope.stats.fallbacks += 1;
        root
    });
    if live.is_none() {
        // A handle this scope never issued.
        return JX_RT_FALLBACK;
    }
    // A live callee this shim cannot call — see the note above.
    JX_RT_FALLBACK
}

/// The id of the most recent native trap on this process.
///
/// Recorded before the process leaves, so a host that inspects it — or a test
/// that reads it in a forked child — sees which guard failed. It is a plain
/// atomic rather than a scope field because the trap ends the process: there
/// is no frame left to hand a value back to.
pub static JX_NATIVE_TRAP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Decimal digits of `v`, most significant first. Returns the byte count.
fn write_decimal(out: &mut [u8], v: u64) -> usize {
    let mut reversed = [0u8; 20];
    let mut n = 0usize;
    let mut v = v;
    loop {
        reversed[n] = b'0' + (v % 10) as u8;
        n += 1;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    for i in 0..n {
        out[i] = reversed[n - 1 - i];
    }
    n
}

// ===========================================================================
// C1: the trap-to-generic handoff (BASELINE.md F1 / contract C1)
// ===========================================================================
//
// A runtime shim that declines (`JX_RT_FALLBACK`) leaves its caller through a
// trap: `lower_helper_call` splits the status, and the non-OK edge ends in
// `call jx_trap(HELPER_THROWN_TRAP_ID); unreachable`. Until this section
// landed that was the end of the process — the native frame's work was
// discarded and the answer with it.
//
// The handoff below turns that exit into a transfer. `jx_trap` synthesises the
// one record the receiver can always fill in truthfully — an *entry resume*:
// the JX-VM re-executes the module's entry function from its entry PC with an
// all-`Undefined` register file, exactly the frame `Interpreter::run` builds.
// Every value the native frame had computed is discarded, and the VM
// recomputes it in its own object model. That is sound precisely because the
// unit was admitted only when nothing observable happened before the decline.
//
// Why entry resume and not call-site resume: at a helper-call exit the callee
// operand is a scope-owned root handle (`GcHandle`), not a
// `MachineValuePayload::Int64` word. Handing it to the VM register file would
// have `to_value` reinterpret a handle as an i32/Number. Re-running the entry
// function never needs that conversion.
//
// The escape is `longjmp`. `lower_trap` emits `call jx_trap` followed by
// `unreachable`, so returning from `jx_trap` is undefined behaviour; the only
// way out of a live native frame that neither returns nor dies is a non-local
// jump. The landing pad is established in `execute_native`, around the native
// call and nowhere else, and the native scope's guard is dropped on the normal
// path out of that frame — so every root the abandoned frame issued is still
// released exactly once.

/// Storage for one `setjmp` landing pad.
///
/// Deliberately larger and more strictly aligned than any Unix `jmp_buf`:
/// `_setjmp` writes only what its own ABI needs, so an oversized buffer is
/// harmless while an undersized one would not be. The exact layout is libc's,
/// not ours, which is why nothing here reads a field.
#[cfg(all(unix, target_os = "linux", target_pointer_width = "64"))]
#[repr(C, align(16))]
struct C1JmpBuf {
    words: [u64; 64],
}

#[cfg(all(unix, target_os = "linux", target_pointer_width = "64"))]
extern "C" {
    fn _setjmp(env: *mut C1JmpBuf) -> libc::c_int;
    fn longjmp(env: *const C1JmpBuf, val: libc::c_int) -> !;
}

thread_local! {
    /// The landing pad the native call in progress returns to.
    ///
    /// A thread-local rather than a stack local because `longjmp` needs a
    /// stable address: the buffer must not move between `setjmp` and the
    /// `longjmp` that unwinds to it.
    #[cfg(all(unix, target_os = "linux", target_pointer_width = "64"))]
    static C1_JMP_BUF: std::cell::UnsafeCell<C1JmpBuf> =
        const { std::cell::UnsafeCell::new(C1JmpBuf { words: [0u64; 64] }) };

    /// What the native call in progress may hand to the JX-VM.
    ///
    /// `None` for every unit that is not C1-eligible, and for every target
    /// without a non-local exit — so a trap in those units keeps its generic
    /// report-and-exit rather than reaching for a transfer it cannot make.
    static C1_HANDOFF: std::cell::RefCell<Option<C1Handoff>> = std::cell::RefCell::new(None);

    /// The value the JX-VM produced when a C1 handoff completed.
    ///
    /// Parked here rather than returned through the abandoned native frame:
    /// the frame is gone by the time anyone can read it.
    static C1_RESUMED_VALUE: std::cell::RefCell<Option<Value>> = std::cell::RefCell::new(None);
}

/// What a C1-eligible native call publishes for the duration of the call.
#[derive(Debug, Clone, Copy)]
struct C1Handoff {
    /// Frame size the synthesized record declares. Non-zero, or the producer
    /// refuses the exit map outright.
    frame_size: u32,
}

/// Publish (or clear) the C1 handoff around one native call.
fn publish_c1_handoff(handoff: Option<C1Handoff>) {
    C1_HANDOFF.with(|slot| *slot.borrow_mut() = handoff);
}

/// A PC=entry replay is sound only for a provably effect-free *whole image*.
///
/// The sole permitted helper is `jx_rt_call`: its in-process shim validates
/// the wire and always declines *without executing guest JavaScript*. Every
/// other helper may allocate, reenter, mutate or throw after visible effects,
/// even if its current implementation often returns `JX_RT_FALLBACK`.
///
/// Positive allowlist: new MSSA opcodes are rejected by default until their
/// replay-safety proof is reviewed. This is intentionally independent of the
/// F39 mid-function StateMap path, which must not replay effects at entry.
fn c1_entry_handoff_eligible(mfunc: &crate::backend::mssa::MFunction) -> bool {
    use crate::backend::mssa::MOp;
    let decline_only = runtime_helper_dispatch_id(RuntimeHelper::CallFunction);
    let mut helper_calls = 0usize;
    for f in std::iter::once(mfunc).chain(mfunc.companions.iter().map(|(_, f)| f)) {
        for inst in f.insts.values() {
            match &inst.op {
                MOp::HelperCall { helper, .. } if *helper == decline_only => {
                    helper_calls += 1;
                    if helper_calls > 1 { return false; }
                }
                // Pure machine computations and branches cannot mutate the
                // guest observable state. A failed guard can therefore replay
                // them without duplicating a JS-side effect.
                MOp::Const { .. }
                | MOp::Load { .. } | MOp::VecLoad { .. }
                | MOp::Add { .. } | MOp::Sub { .. } | MOp::Mul { .. } | MOp::Div { .. }
                | MOp::FAdd { .. } | MOp::FSub { .. } | MOp::FMul { .. } | MOp::FDiv { .. }
                | MOp::And { .. } | MOp::Or { .. } | MOp::Xor { .. }
                | MOp::Shl { .. } | MOp::Sar { .. } | MOp::ShrU { .. }
                | MOp::ICmp { .. } | MOp::FCmp { .. } | MOp::Convert { .. }
                | MOp::VecBinOp { .. }
                | MOp::Br { .. } | MOp::Jump { .. } | MOp::Ret { .. }
                | MOp::Switch { .. } | MOp::Unreachable
                | MOp::Trap { .. } | MOp::Guard { .. }
                | MOp::GlobalBase { .. } | MOp::AddrOf { .. }
                | MOp::Phi { .. } | MOp::Gep { .. } => {},
                // Stores, JS calls, arbitrary helper effects, stack/object
                // allocation, safepoints, throw/unwind, deopt and boxing are
                // NOT replayable without an exact continuation/effect map.
                _ => return false,
            }
        }
    }
    helper_calls == 1
}

// ---------------------------------------------------------------------------
// Root-handle lifetime: release at last use
// ---------------------------------------------------------------------------

/// The runtime helpers that hand compiled code a *new* scope-owned root handle.
///
/// A handle is an index into [`NativeRuntimeScope`]'s table, and every table
/// entry is a **strong** GC root: while the entry exists the object it names
/// can never be collected. The scope released every handle it issued only when
/// the region ended (`finish`), so a region that allocated N objects pinned all
/// N of them for its whole life even when the guest dropped each one on the
/// next instruction. A churn loop therefore grew peak RSS in proportion to the
/// number of *dead* objects: measured 115.5 / 154.9 / 269.3 / 457.5 MB for
/// 1 / 2 / 5 / 10 rounds of 300 k dead `{x,y}` objects against a flat
/// 98.4 / 99.6 / 100.2 / 100.5 MB on `--tier=vm-only` — ≈126 B per dead
/// object, unbounded.
///
/// The emitter is the only place that lifetime is knowable, because a handle
/// is an SSA value and every instruction that can read it is an explicit use.
/// [`insert_root_releases`] gives each handle a lifetime that ends at its last
/// use.
fn root_issuing_helpers() -> [RuntimeHelper; 3] {
    [
        RuntimeHelper::AllocObject,
        RuntimeHelper::LoadRootReference,
        RuntimeHelper::PinRoot,
    ]
}

/// Whether `helper` only *consumes* a root handle.
///
/// Each of these resolves the handle through the active scope and answers with
/// a scalar, a boolean, or a **new** handle. None of them stores the handle
/// where a later instruction could recover it, and none returns the handle
/// itself to a caller — so a handle whose last use is one of these is dead
/// afterwards. Any other consumer (a call, a return, a deopt record, a throw)
/// can hand the word to code the emitter does not see, and is refused.
fn helper_consumes_root(helper: RuntimeHelper) -> bool {
    matches!(
        helper,
        RuntimeHelper::SameRootObject
            | RuntimeHelper::ReadRootSlot
            | RuntimeHelper::StoreRootScalar
            | RuntimeHelper::StoreRootReference
            | RuntimeHelper::LoadRootReference
            | RuntimeHelper::RootShape
            | RuntimeHelper::ReleaseRoot
    )
}

/// Which root-handle lifetime rule the emitter applies.
///
/// The three modes are cumulative, and all three are available on one binary so
/// the difference between them is measurable without rebuilding:
///
/// * [`RootReleaseMode::Off`] — the pre-fix behaviour: every handle a region
///   issues stays a strong GC root until `finish`. `JX_METAL_ROOT_RELEASE=0`.
/// * [`RootReleaseMode::BlockLocal`] — release a handle only when every use of
///   it is a root-family read inside the block that defined it.
///   `JX_METAL_ROOT_RELEASE=legacy`.
/// * [`RootReleaseMode::Liveness`] — the default: block-local releases, plus
///   handles whose only out-of-block uses are φ copies that are themselves
///   dead, plus death-block placement for a handle whose token is read in more
///   than one block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RootReleaseMode {
    Off,
    BlockLocal,
    Liveness,
}

/// The root-lifetime rule to apply. Default: [`RootReleaseMode::Liveness`].
fn root_release_mode() -> RootReleaseMode {
    static MODE: std::sync::OnceLock<RootReleaseMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("JX_METAL_ROOT_RELEASE").as_deref() {
        Ok("0") | Ok("off") | Ok("false") | Ok("no") => RootReleaseMode::Off,
        Ok("legacy") | Ok("block") | Ok("block-local") => RootReleaseMode::BlockLocal,
        _ => RootReleaseMode::Liveness,
    })
}

/// The CFG successors of `block`, read off its terminator.
///
/// `Guard` is deliberately absent: it traps on its fail edge and *continues in
/// the same block* on its pass edge, so it is not a terminator. `Ret`, `Throw`,
/// `Trap`, `Deopt` and `Unreachable` leave the region and have no successor.
/// `TryEnter`'s `finally` is listed even though it is reached through the body
/// or the catch rather than directly: over-approximating the successor set can
/// only make a live range *longer*, never shorter, so it is the safe direction.
fn block_successors(
    f: &crate::backend::mssa::MFunction,
    block: crate::backend::mssa::MBlockId,
) -> Vec<crate::backend::mssa::MBlockId> {
    use crate::backend::mssa::MOp;
    let Some(ids) = f.blocks.get(&block) else { return Vec::new() };
    let Some(last) = ids.last().and_then(|id| f.insts.get(id)) else { return Vec::new() };
    match &last.op {
        MOp::Br { then, els, .. } => vec![*then, *els],
        MOp::Jump { target } => vec![*target],
        MOp::Switch { cases, default, .. } => {
            let mut v: Vec<_> = cases.iter().map(|(_, b)| *b).collect();
            v.push(*default);
            v
        }
        MOp::TryEnter { body, catch, finally } => {
            let mut v = vec![*body, *catch];
            if let Some(fin) = finally {
                v.push(*fin);
            }
            v
        }
        _ => Vec::new(),
    }
}

/// Release every scope-issued root handle at its last use.
///
/// Appends one `jx_rt_release_root` call per handle immediately after the last
/// instruction that can read its token, and answers with the number inserted.
///
/// # The liveness argument
///
/// A handle `v` is an SSA value with a single definition, so the set of
/// instructions that can read it is exactly the set of explicit uses
/// (`MFunction::uses`, which is exhaustive over [`MOp`] — the match has no
/// wildcard arm, so a new opcode fails to compile until it is classified). A
/// release is inserted only when all of these hold:
///
/// 1. **The function holds no `MOp::Box`/`MOp::Unbox`.** `MOp::uses` does not
///    name `Box`'s operand — it is a PC-SSA `ValueId`, not an `MValueId`, and
///    the producer's value map is not available here — so a boxed handle would
///    be a use this pass cannot see. Refusing the whole function keeps the
///    analysis total instead of assuming an operand is unused.
/// 2. **The token never escapes.** A handle passed to `MOp::Call`/`DirectCall`
///    (a callee may return its argument), named by `MOp::Ret` (it must outlive
///    the frame), carried by `MOp::Deopt` (the record hands it to the VM) or
///    thrown is refused, and so is a handle whose token is copied into a φ that
///    escapes that way. Every non-φ use must be a `jx_rt_*` call from the P0
///    root family ([`helper_consumes_root`]); those answer with a scalar, a
///    boolean or a *new* handle and never store the handle where a later
///    instruction could recover it.
/// 3. **Every φ that copies the token is a pure copy and is dead.** The
///    producer threads every live value as a **block parameter**, so a handle
///    live at a branch is "used" by the φ of each successor even when neither
///    reads it. A φ copy of the token is not a read of the token: if the φ
///    value itself is never read (directly, or through further φ copies), the
///    word it carries is never resolved to an object and the pin can go. A φ
///    that also receives some *other* handle's token is refused, because the
///    release would then be ambiguous — and could release one handle twice.
/// 4. **The release runs after the last read of the token on every path.**
///    When every read is in the defining block the release goes directly after
///    the last of them (case A below). When the token is read in more than one
///    block, exact backward liveness over the CFG ([`block_successors`]) picks
///    the **death blocks** — the blocks that are live-in but not live-out for
///    the token — and the release goes after the last read in each (case B).
///    The definition **kills** the token: it is not live on entry to the block
///    that allocates it (every read there is after the allocation), which is
///    what stops the liveness of a handle allocated inside a loop from
///    propagating all the way round the back edge.
///
/// The call is placed before the block's terminator, so it runs on the same
/// path the last read did. If a trap or an exit sits between the last read and
/// the release, the release does not run and the handle keeps its old scope-end
/// lifetime: one leaked handle, never a release of a live one.
///
/// ## Why at most one release runs per handle instance
///
/// The token is released exactly once because (a) [`NativeRuntimeScope::issue`]
/// stamps a process-global 40-bit serial into every handle, so a second release
/// of the same token is a declined no-op rather than a free of a recycled slot
/// (`root_of` compares the serial), and (b) this pass emits **at most one**
/// release per SSA value (`planned`), and the pure-copy rule in (3) makes a
/// carrier φ belong to at most one handle.
///
/// ## Why a death block is unique per execution
///
/// Suppose a path ran two death blocks `b1` then `b2` for the same token. `b1`
/// being a death block means the token is not live out of it, so it is not
/// live-in to any successor on that path; liveness can only re-acquire it
/// through a *redefinition*, and a handle has exactly one definition, so `b2`
/// would be a different dynamic instance. Each instance is therefore released
/// once. A death block inside a cycle is likewise safe: if the token were still
/// needed on the next iteration it would be live-out of the block and the block
/// would not be a death block — so a loop can only re-enter a death block with
/// a *fresh* instance from the loop body's own allocation.
///
/// A released handle is not the only thing keeping its object alive: a child
/// object reachable from a live parent's reference slot is traced through that
/// slot (`Heap::store_native_slot` resolves the child handle and stores the raw
/// pointer, which the collector's own shape mask marks), so releasing the child's
/// own handle cannot free an object the guest can still reach.
fn insert_root_releases(
    f: &mut crate::backend::mssa::MFunction,
    mode: RootReleaseMode,
) -> usize {
    use crate::backend::mssa::{MBlockId, MType, MValueId, MOp};
    use std::collections::{BTreeMap, BTreeSet};

    if mode == RootReleaseMode::Off {
        return 0;
    }

    // (1) A boxed value's operand is invisible to `MOp::uses`.
    if f.insts
        .values()
        .any(|i| matches!(&i.op, MOp::Box { .. } | MOp::Unbox { .. }))
    {
        return 0;
    }

    // Every handle this function defines.
    struct Site {
        value: MValueId,
        block: MBlockId,
        def_pos: usize,
    }
    let mut sites: Vec<Site> = Vec::new();
    for (&block, ids) in &f.blocks {
        for (pos, &id) in ids.iter().enumerate() {
            let Some(inst) = f.insts.get(&id) else { continue };
            let MOp::HelperCall { helper, ret, .. } = &inst.op else { continue };
            if *ret == MType::Void {
                continue;
            }
            let Some(h) = runtime_helper_from_dispatch_id(*helper) else { continue };
            if !root_issuing_helpers().contains(&h) {
                continue;
            }
            sites.push(Site { value: MValueId(id.0), block, def_pos: pos });
        }
    }
    if sites.is_empty() {
        return 0;
    }

    // Classify every use exactly once, over the whole function.
    //
    // * `reads`        — root-family reads of a value, with their position.
    // * `escapes`      — values named by an instruction that may hand the word
    //                    to code this pass cannot see.
    // * `phi_operands` — a φ value's operands (a *copy*, not a read).
    // * `operand_phis` — the φ values that copy a given value.
    // * `phi_block`    — the block a φ value is defined in.
    let mut reads: BTreeMap<MValueId, Vec<(MBlockId, usize)>> = BTreeMap::new();
    let mut escapes: BTreeSet<MValueId> = BTreeSet::new();
    let mut phi_operands: BTreeMap<MValueId, Vec<MValueId>> = BTreeMap::new();
    let mut operand_phis: BTreeMap<MValueId, Vec<MValueId>> = BTreeMap::new();
    let mut phi_block: BTreeMap<MValueId, MBlockId> = BTreeMap::new();
    let mut phi_ty: BTreeMap<MValueId, MType> = BTreeMap::new();
    for (&block, ids) in &f.blocks {
        for (pos, &id) in ids.iter().enumerate() {
            let Some(inst) = f.insts.get(&id) else { continue };
            let uses = f.uses(id);
            if uses.is_empty() {
                continue;
            }
            if matches!(&inst.op, MOp::Phi { .. }) {
                let phi = MValueId(id.0);
                phi_block.insert(phi, block);
                phi_ty.insert(phi, inst.ty);
                for u in uses {
                    phi_operands.entry(phi).or_default().push(u);
                    operand_phis.entry(u).or_default().push(phi);
                }
                continue;
            }
            let consumes = match &inst.op {
                MOp::HelperCall { helper, .. } => runtime_helper_from_dispatch_id(*helper)
                    .map(helper_consumes_root)
                    .unwrap_or(false),
                _ => false,
            };
            for u in uses {
                if consumes {
                    reads.entry(u).or_default().push((block, pos));
                } else {
                    escapes.insert(u);
                }
            }
        }
    }

    // Where each release goes: `(insert-at index, value released, minimum
    // index)`. The minimum keeps a release from ever being placed ahead of the
    // definition it releases. A block's terminator is its last instruction, so
    // the insertion index must also stay strictly below the block length.
    let mut plan: BTreeMap<MBlockId, Vec<(usize, MValueId, usize)>> = BTreeMap::new();
    // One release per SSA value, so no token can be released twice.
    let mut planned: BTreeSet<MValueId> = BTreeSet::new();

    for site in &sites {
        let v = site.value;
        // The handle's own machine type; a carrier φ must match it.
        let site_ty = f
            .insts
            .get(&crate::backend::mssa::MInstId(v.0))
            .map(|i| i.ty)
            .unwrap_or(MType::Void);

        // (2) A handle whose token escapes anywhere is refused.
        if escapes.contains(&v) {
            continue;
        }

        // (3) The φ copies of `v`'s token, transitively.
        let mut carriers: BTreeSet<MValueId> = BTreeSet::new();
        if mode == RootReleaseMode::Liveness {
            let mut work = vec![v];
            while let Some(w) = work.pop() {
                if let Some(phis) = operand_phis.get(&w) {
                    for &p in phis {
                        if carriers.insert(p) {
                            work.push(p);
                        }
                    }
                }
            }
            let mut pure = true;
            for &p in &carriers {
                if escapes.contains(&p) {
                    pure = false;
                    break;
                }
                for &op in phi_operands.get(&p).map(|o| o.as_slice()).unwrap_or(&[]) {
                    if op != v && !carriers.contains(&op) {
                        pure = false;
                        break;
                    }
                }
            }
            if !pure {
                continue;
            }
        } else if operand_phis.contains_key(&v) {
            // `BlockLocal` keeps the first lane's rule exactly: a value carried
            // across an edge by a φ is refused outright.
            continue;
        }

        // (4) Every read of the token: `v`'s own, plus every carrier's. A dead
        // carrier contributes nothing, so this is the exact read set.
        let mut token_reads: Vec<(MBlockId, usize)> = reads.get(&v).cloned().unwrap_or_default();
        for &p in &carriers {
            if let Some(r) = reads.get(&p) {
                token_reads.extend(r.iter().copied());
            }
        }

        // Case A: no read at all, or every read in the defining block.
        if token_reads.iter().all(|(b, _)| *b == site.block) {
            let at = match token_reads.iter().map(|(_, p)| *p).max() {
                Some(last) => last + 1,
                None => site.def_pos + 1,
            };
            if planned.insert(v) {
                plan.entry(site.block).or_default().push((at, v, site.def_pos));
            }
            continue;
        }
        if mode == RootReleaseMode::BlockLocal {
            // Case A is the only lane this mode has.
            continue;
        }

        // Case B: the token is read in more than one block, so it needs exact
        // backward liveness to find where it dies.
        let blocks: Vec<MBlockId> = f.blocks.keys().copied().collect();
        let succ: BTreeMap<MBlockId, Vec<MBlockId>> =
            blocks.iter().map(|&b| (b, block_successors(f, b))).collect();
        let read_in: BTreeSet<MBlockId> = token_reads.iter().map(|(b, _)| *b).collect();
        let mut live_in: BTreeMap<MBlockId, bool> = blocks.iter().map(|&b| (b, false)).collect();
        let mut live_out: BTreeMap<MBlockId, bool> = blocks.iter().map(|&b| (b, false)).collect();
        loop {
            let mut changed = false;
            for &b in blocks.iter().rev() {
                let lo = succ
                    .get(&b)
                    .map(|s| s.iter().any(|x| live_in.get(x).copied().unwrap_or(false)))
                    .unwrap_or(false);
                // The definition kills the token: it is not live on *entry* to
                // the block that defines it, because every read there happens
                // after the allocation. Keeping `use[b]` here (the textbook
                // `live_in = use ∪ (live_out − def)`) would make the defining
                // block live-in for its own reads and, whenever the allocation
                // sits inside a loop, would propagate that liveness all the way
                // round the back edge and hide every death block.
                let li = b != site.block && (read_in.contains(&b) || lo);
                if live_out[&b] != lo {
                    live_out.insert(b, lo);
                    changed = true;
                }
                if live_in[&b] != li {
                    live_in.insert(b, li);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for &b in &blocks {
            if !live_in[&b] || live_out[&b] {
                continue;
            }
            // The value named by the release in `b`: the handle itself when `b`
            // defines it, otherwise the φ that carries its token into `b`. The
            // block-parameter convention makes that φ exist whenever the token
            // is live into a block it was not defined in; a death block without
            // one is refused rather than guessed at.
            let (value, min_at) = if b == site.block {
                (v, site.def_pos)
            } else {
                // The carrier must carry the *same* machine type as the handle:
                // the release helper reads one raw word, so a φ of a different
                // type is not provably the same token.
                let want = site_ty;
                match carriers
                    .iter()
                    .copied()
                    .find(|p| phi_block.get(p) == Some(&b) && phi_ty.get(p) == Some(&want))
                {
                    Some(carrier) => (carrier, 0),
                    None => continue,
                }
            };
            // A death block is live-in, so it holds a read of the token.
            let Some(last) = token_reads
                .iter()
                .filter(|(bb, _)| *bb == b)
                .map(|(_, p)| *p)
                .max()
            else {
                continue;
            };
            if !planned.insert(value) {
                continue;
            }
            plan.entry(b).or_default().push((last + 1, value, min_at));
        }
    }

    let mut inserted = 0usize;
    for (block, mut list) in plan {
        // Descending, so an earlier insertion never shifts a later index.
        list.sort_by(|a, b| b.0.cmp(&a.0));
        for (at, value, min_at) in list {
            let len = f.blocks.get(&block).map(|v| v.len()).unwrap_or(0);
            if at <= min_at || at >= len {
                continue;
            }
            let id = f.add_inst(
                block,
                MOp::HelperCall {
                    helper: runtime_helper_dispatch_id(RuntimeHelper::ReleaseRoot),
                    args: vec![value],
                    ret: MType::Void,
                },
                MType::Void,
            );
            // `add_inst` appends; move it to the planned slot, which is before
            // the terminator.
            if let Some(ids) = f.blocks.get_mut(&block) {
                ids.pop();
                let at = at.min(ids.len());
                ids.insert(at, id);
            }
            inserted += 1;
        }
    }
    inserted
}

#[cfg(test)]
mod root_release_lifetime_tests {
    use super::*;
    use crate::backend::mssa::{ConstImm, MFunction, MInstId, MType, MValueId, MOp};

    /// A block-local handle: `alloc` + two slot stores, then `term`.
    fn alloc_then_stores(f: &mut MFunction, block: crate::backend::mssa::MBlockId) -> MValueId {
        let shape = f.add_inst(
            block,
            MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) },
            MType::I64,
        );
        let count = f.add_inst(
            block,
            MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) },
            MType::I64,
        );
        let handle = f.add_inst(
            block,
            MOp::HelperCall {
                helper: runtime_helper_dispatch_id(RuntimeHelper::AllocObject),
                args: vec![MValueId(shape.0), MValueId(count.0)],
                ret: MType::Ptr,
            },
            MType::Ptr,
        );
        let index = f.add_inst(
            block,
            MOp::Const { ty: MType::I64, imm: ConstImm::Int(8) },
            MType::I64,
        );
        let value = f.add_inst(
            block,
            MOp::Const { ty: MType::I64, imm: ConstImm::Int(7) },
            MType::I64,
        );
        for _ in 0..2 {
            f.add_inst(
                block,
                MOp::HelperCall {
                    helper: runtime_helper_dispatch_id(RuntimeHelper::StoreRootScalar),
                    args: vec![MValueId(handle.0), MValueId(index.0), MValueId(value.0)],
                    ret: MType::Void,
                },
                MType::Void,
            );
        }
        MValueId(handle.0)
    }

    fn release_ids(f: &MFunction) -> Vec<MInstId> {
        f.insts
            .values()
            .filter(|i| match &i.op {
                MOp::HelperCall { helper, .. } => {
                    runtime_helper_from_dispatch_id(*helper) == Some(RuntimeHelper::ReleaseRoot)
                }
                _ => false,
            })
            .map(|i| i.id)
            .collect()
    }

    /// The churn shape: a handle used only inside the block that allocated it is
    /// released once, after its last use and before the terminator.
    #[test]
    fn block_local_handle_is_released_after_its_last_use() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let handle = alloc_then_stores(&mut f, entry);
        f.add_inst(entry, MOp::Ret { val: None }, MType::Void);

        assert_eq!(insert_root_releases(&mut f, RootReleaseMode::Liveness), 1, "exactly one release");
        let ids = f.blocks.get(&entry).expect("entry block");
        let releases = release_ids(&f);
        assert_eq!(releases.len(), 1);
        // Last instruction is still the terminator; the release sits directly
        // before it, i.e. after both stores.
        assert!(matches!(&f.insts[&ids[ids.len() - 1]].op, MOp::Ret { .. }));
        assert_eq!(ids[ids.len() - 2], releases[0]);
        assert_eq!(
            f.uses(releases[0]),
            vec![handle],
            "the release names the handle and nothing else"
        );
    }

    /// A handle the function RETURNS must outlive the frame: no release.
    #[test]
    fn returned_handle_is_never_released() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let handle = alloc_then_stores(&mut f, entry);
        f.add_inst(entry, MOp::Ret { val: Some(handle) }, MType::Void);
        assert_eq!(insert_root_releases(&mut f, RootReleaseMode::Liveness), 0);
        assert!(release_ids(&f).is_empty());
    }

    /// A handle read in another block with **no φ carrying it there** is
    /// refused. Real producer output always threads a live-in value as a block
    /// parameter, so this is the fail-closed answer for an input that does not:
    /// the pass will not guess which value holds the token in the death block.
    /// (When the carrier φ *is* present the handle is released there — see
    /// `handle_read_in_a_successor_is_released_in_its_death_block`.)
    #[test]
    fn handle_used_in_another_block_is_never_released() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let handle = alloc_then_stores(&mut f, entry);
        let tail = f.add_block();
        f.add_inst(entry, MOp::Jump { target: tail }, MType::Void);
        let index = f.add_inst(
            tail,
            MOp::Const { ty: MType::I64, imm: ConstImm::Int(8) },
            MType::I64,
        );
        let value = f.add_inst(
            tail,
            MOp::Const { ty: MType::I64, imm: ConstImm::Int(9) },
            MType::I64,
        );
        f.add_inst(
            tail,
            MOp::HelperCall {
                helper: runtime_helper_dispatch_id(RuntimeHelper::StoreRootScalar),
                args: vec![handle, MValueId(index.0), MValueId(value.0)],
                ret: MType::Void,
            },
            MType::Void,
        );
        f.add_inst(tail, MOp::Ret { val: None }, MType::Void);
        assert_eq!(insert_root_releases(&mut f, RootReleaseMode::Liveness), 0);
        assert!(release_ids(&f).is_empty());
    }

    /// A handle handed to a call may be returned by the callee: no release.
    #[test]
    fn handle_passed_to_a_call_is_never_released() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let handle = alloc_then_stores(&mut f, entry);
        f.add_inst(
            entry,
            MOp::Call { target: handle, args: vec![handle], ret: MType::I64 },
            MType::I64,
        );
        f.add_inst(entry, MOp::Ret { val: None }, MType::Void);
        assert_eq!(insert_root_releases(&mut f, RootReleaseMode::Liveness), 0);
        assert!(release_ids(&f).is_empty());
    }

    /// `MOp::uses` does not name `Box`'s operand, so a boxed function is left
    /// alone entirely rather than releasing a handle whose uses are not total.
    #[test]
    fn boxed_function_keeps_the_region_lifetime() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let _ = alloc_then_stores(&mut f, entry);
        f.add_inst(
            entry,
            MOp::Box { val: crate::ir::pcssa::ValueId(0), ty: MType::I64 },
            MType::Ptr,
        );
        f.add_inst(entry, MOp::Ret { val: None }, MType::Void);
        assert_eq!(insert_root_releases(&mut f, RootReleaseMode::Liveness), 0);
        assert!(release_ids(&f).is_empty());
    }

    /// Two handles dying at different points in one block each get exactly one
    /// release, and neither lands after the terminator.
    #[test]
    fn several_handles_get_one_release_each_in_order() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let _first = alloc_then_stores(&mut f, entry);
        let _second = alloc_then_stores(&mut f, entry);
        f.add_inst(entry, MOp::Ret { val: None }, MType::Void);
        assert_eq!(insert_root_releases(&mut f, RootReleaseMode::Liveness), 2);
        let ids = f.blocks.get(&entry).expect("entry block");
        assert!(matches!(&f.insts[&ids[ids.len() - 1]].op, MOp::Ret { .. }));
        let releases = release_ids(&f);
        assert_eq!(releases.len(), 2);
        assert!(ids[..ids.len() - 1].contains(&releases[0]));
        assert!(ids[..ids.len() - 1].contains(&releases[1]));
    }

    /// Build a `MOp::Phi` from `(edge, source block, operand)` triples.
    fn phi(
        block: crate::backend::mssa::MBlockId,
        ops: &[(u32, crate::backend::mssa::MBlockId, MValueId)],
    ) -> MOp {
        let mut operands = std::collections::BTreeMap::new();
        for &(edge, src, val) in ops {
            operands.insert(crate::ir::pcssa::EdgeId(edge), (src, val));
        }
        MOp::Phi { block, operands }
    }

    fn position_of(f: &MFunction, block: crate::backend::mssa::MBlockId, id: MInstId) -> usize {
        f.blocks
            .get(&block)
            .and_then(|ids| ids.iter().position(|x| *x == id))
            .unwrap_or_else(|| panic!("{id:?} is not in {block:?}"))
    }

    /// A φ that copies the token into successors that never read it is a *dead
    /// pass-through*, not a use: the pin can go at the end of the block that
    /// allocated the object. This is exactly the `perf_set_gc_churn` shape
    /// (`if (i % 100) { … }` threads `temporary` as a block argument into both
    /// arms and the join, where none of them reads it).
    #[test]
    fn dead_phi_passthrough_is_released_in_the_defining_block() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let handle = alloc_then_stores(&mut f, entry);
        let then = f.add_block();
        let els = f.add_block();
        let join = f.add_block();
        // The branch threads the handle as a block parameter into both arms.
        let p_then = f.add_inst(then, phi(then, &[(0, entry, handle)]), MType::Ptr);
        let p_els = f.add_inst(els, phi(els, &[(1, entry, handle)]), MType::Ptr);
        f.add_inst(then, MOp::Jump { target: join }, MType::Void);
        f.add_inst(els, MOp::Jump { target: join }, MType::Void);
        let _p_join = f.add_inst(
            join,
            phi(join, &[(2, then, MValueId(p_then.0)), (3, els, MValueId(p_els.0))]),
            MType::Ptr,
        );
        f.add_inst(join, MOp::Ret { val: None }, MType::Void);
        // The terminator of `entry` goes last.
        let cond = f.add_inst(
            entry,
            MOp::Const { ty: MType::I8, imm: ConstImm::Bool(true) },
            MType::I8,
        );
        let br = f.add_inst(
            entry,
            MOp::Br { cond: MValueId(cond.0), then, els },
            MType::Void,
        );

        assert_eq!(insert_root_releases(&mut f, RootReleaseMode::Liveness), 1, "exactly one release");
        let releases = release_ids(&f);
        assert_eq!(releases.len(), 1);
        assert_eq!(f.insts[&releases[0]].block, entry, "released where it was defined");
        assert!(
            position_of(&f, entry, releases[0]) < position_of(&f, entry, br),
            "the release runs before the branch that copies the token"
        );
        assert_eq!(f.uses(releases[0]), vec![handle]);
    }

    /// A handle whose token is read in a successor is released in the block
    /// where it dies, naming the φ that carries the token there. This is the
    /// `perf_set_descriptor_churn` shape.
    #[test]
    fn handle_read_in_a_successor_is_released_in_its_death_block() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let handle = alloc_then_stores(&mut f, entry);
        let tail = f.add_block();
        f.add_inst(entry, MOp::Jump { target: tail }, MType::Void);
        let carrier = f.add_inst(tail, phi(tail, &[(0, entry, handle)]), MType::Ptr);
        let carrier = MValueId(carrier.0);
        let index = f.add_inst(
            tail,
            MOp::Const { ty: MType::I64, imm: ConstImm::Int(8) },
            MType::I64,
        );
        let value = f.add_inst(
            tail,
            MOp::Const { ty: MType::I64, imm: ConstImm::Int(9) },
            MType::I64,
        );
        let store = f.add_inst(
            tail,
            MOp::HelperCall {
                helper: runtime_helper_dispatch_id(RuntimeHelper::StoreRootScalar),
                args: vec![carrier, MValueId(index.0), MValueId(value.0)],
                ret: MType::Void,
            },
            MType::Void,
        );
        f.add_inst(tail, MOp::Ret { val: None }, MType::Void);

        assert_eq!(insert_root_releases(&mut f, RootReleaseMode::Liveness), 1, "one release, in the death block");
        let releases = release_ids(&f);
        assert_eq!(releases.len(), 1);
        assert_eq!(f.insts[&releases[0]].block, tail);
        assert!(
            position_of(&f, tail, releases[0]) > position_of(&f, tail, store),
            "the release runs after the last read of the token"
        );
        assert_eq!(f.uses(releases[0]), vec![carrier], "it names the carrier φ");
    }

    /// A token that is still needed on the next iteration of a loop must never
    /// be released inside the loop: it is live out of every block it is read in,
    /// so no block is a death block.
    #[test]
    fn loop_carried_handle_is_never_released() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let handle = alloc_then_stores(&mut f, entry);
        let header = f.add_block();
        let body = f.add_block();
        let exit = f.add_block();
        f.add_inst(entry, MOp::Jump { target: header }, MType::Void);
        let p = f.add_inst(header, phi(header, &[(0, entry, handle)]), MType::Ptr);
        let pv = MValueId(p.0);
        // The back edge carries the φ itself: the token is loop-carried.
        if let Some(inst) = f.insts.get_mut(&p) {
            if let MOp::Phi { operands, .. } = &mut inst.op {
                operands.insert(crate::ir::pcssa::EdgeId(1), (body, pv));
            }
        }
        let index = f.add_inst(
            header,
            MOp::Const { ty: MType::I64, imm: ConstImm::Int(8) },
            MType::I64,
        );
        let value = f.add_inst(
            header,
            MOp::Const { ty: MType::I64, imm: ConstImm::Int(9) },
            MType::I64,
        );
        f.add_inst(
            header,
            MOp::HelperCall {
                helper: runtime_helper_dispatch_id(RuntimeHelper::StoreRootScalar),
                args: vec![pv, MValueId(index.0), MValueId(value.0)],
                ret: MType::Void,
            },
            MType::Void,
        );
        let cond = f.add_inst(
            header,
            MOp::Const { ty: MType::I8, imm: ConstImm::Bool(true) },
            MType::I8,
        );
        f.add_inst(
            header,
            MOp::Br { cond: MValueId(cond.0), then: body, els: exit },
            MType::Void,
        );
        f.add_inst(body, MOp::Jump { target: header }, MType::Void);
        f.add_inst(exit, MOp::Ret { val: None }, MType::Void);

        assert_eq!(
            insert_root_releases(&mut f, RootReleaseMode::Liveness),
            0,
            "a token needed on the next iteration must stay pinned"
        );
        assert!(release_ids(&f).is_empty());
    }

    /// A φ that merges two different handles carries an ambiguous token, so
    /// releasing either one through it could release one handle twice. Both are
    /// left pinned.
    #[test]
    fn carrier_that_merges_two_handles_is_refused() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let first = alloc_then_stores(&mut f, entry);
        let second = alloc_then_stores(&mut f, entry);
        let tail = f.add_block();
        f.add_inst(entry, MOp::Jump { target: tail }, MType::Void);
        let _merge = f.add_inst(
            tail,
            phi(tail, &[(0, entry, first), (1, entry, second)]),
            MType::Ptr,
        );
        f.add_inst(tail, MOp::Ret { val: None }, MType::Void);
        assert_eq!(insert_root_releases(&mut f, RootReleaseMode::Liveness), 0);
        assert!(release_ids(&f).is_empty());
    }

    /// A token copied through a chain of dead φs is still released exactly once,
    /// where it was defined.
    #[test]
    fn token_through_a_chain_of_dead_phis_is_released_once() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let handle = alloc_then_stores(&mut f, entry);
        let mid = f.add_block();
        let tail = f.add_block();
        f.add_inst(entry, MOp::Jump { target: mid }, MType::Void);
        let p1 = f.add_inst(mid, phi(mid, &[(0, entry, handle)]), MType::Ptr);
        f.add_inst(mid, MOp::Jump { target: tail }, MType::Void);
        let _p2 = f.add_inst(tail, phi(tail, &[(1, mid, MValueId(p1.0))]), MType::Ptr);
        f.add_inst(tail, MOp::Ret { val: None }, MType::Void);

        assert_eq!(insert_root_releases(&mut f, RootReleaseMode::Liveness), 1);
        let releases = release_ids(&f);
        assert_eq!(releases.len(), 1);
        assert_eq!(f.insts[&releases[0]].block, entry);
        assert_eq!(f.uses(releases[0]), vec![handle]);
    }

    /// `JX_METAL_ROOT_RELEASE=legacy` reproduces the first lane's rule exactly:
    /// a handle carried by a φ is refused even when every φ that carries it is
    /// dead.
    #[test]
    fn legacy_mode_refuses_a_dead_phi_passthrough() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let handle = alloc_then_stores(&mut f, entry);
        let tail = f.add_block();
        f.add_inst(entry, MOp::Jump { target: tail }, MType::Void);
        let _p = f.add_inst(tail, phi(tail, &[(0, entry, handle)]), MType::Ptr);
        f.add_inst(tail, MOp::Ret { val: None }, MType::Void);
        assert_eq!(insert_root_releases(&mut f, RootReleaseMode::BlockLocal), 0);
        assert!(release_ids(&f).is_empty());
        // …and the default rule releases it, so the mode really is the switch.
        assert_eq!(insert_root_releases(&mut f, RootReleaseMode::Liveness), 1);
    }

    /// `JX_METAL_ROOT_RELEASE=0` is the pre-fix whole-region pinning: no pass at
    /// all, on any shape.
    #[test]
    fn off_mode_emits_nothing() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let _handle = alloc_then_stores(&mut f, entry);
        f.add_inst(entry, MOp::Ret { val: None }, MType::Void);
        assert_eq!(insert_root_releases(&mut f, RootReleaseMode::Off), 0);
        assert!(release_ids(&f).is_empty());
    }
}

#[cfg(test)]
mod c1_entry_replay_safety_tests {
    use super::*;
    use crate::backend::mssa::{ConstImm, MFunction, MOp, MType, MValueId};

    fn pure_decline() -> MFunction {
        let mut f = MFunction::new(MType::I64);
        f.add_inst(f.entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(5) }, MType::I64);
        f.add_inst(f.entry, MOp::HelperCall {
            helper: runtime_helper_dispatch_id(RuntimeHelper::CallFunction),
            args: vec![], ret: MType::I64,
        }, MType::I64);
        f
    }

    #[test]
    fn only_side_effect_free_native_prefix_can_replay_at_entry() {
        let f = pure_decline();
        assert!(c1_entry_handoff_eligible(&f), "pure scalar work then no-op decline is replayable");
        let mut f = pure_decline();
        f.add_inst(f.entry, MOp::Alloc { ty: MType::I64, count: 3 }, MType::Ptr);
        assert!(!c1_entry_handoff_eligible(&f), "allocation may trigger GC and cannot replay");
        let mut f = pure_decline();
        f.add_inst(f.entry, MOp::Safepoint { id: 7 }, MType::Void);
        assert!(!c1_entry_handoff_eligible(&f), "GC safepoint requires exact state");
        let mut f = pure_decline();
        f.add_inst(f.entry, MOp::Store { ty: MType::I64, addr: MValueId(0), offset: 0, val: MValueId(1) }, MType::Void);
        assert!(!c1_entry_handoff_eligible(&f), "native writes cannot be replayed");
        let mut f = pure_decline();
        f.add_inst(f.entry, MOp::HelperCall {
            helper: runtime_helper_dispatch_id(RuntimeHelper::StoreRootReference),
            args: vec![], ret: MType::Void,
        }, MType::Void);
        assert!(!c1_entry_handoff_eligible(&f), "effectful helper is forbidden even if it sometimes declines");
        let mut f = pure_decline();
        f.add_inst(f.entry, MOp::HelperCall {
            helper: runtime_helper_dispatch_id(RuntimeHelper::CallFunction),
            args: vec![], ret: MType::I64,
        }, MType::I64);
        assert!(!c1_entry_handoff_eligible(&f), "multiple helper sites have ambiguous origin");
    }

    #[test]
    fn nested_companion_effect_cannot_be_hidden_by_pure_entry() {
        let mut f = pure_decline();
        let mut companion = MFunction::new(MType::I64);
        companion.add_inst(companion.entry, MOp::Safepoint { id: 2 }, MType::Void);
        f.companions.push((99, companion));
        assert!(!c1_entry_handoff_eligible(&f));
    }
}

/// Try to hand this trap's continuation to the JX-VM.
///
/// Returns `true` when the VM accepted and ran the continuation, in which case
/// the caller must leave the native frame without returning from it. Returns
/// `false` — with the VM untouched — for every unit or situation that cannot
/// produce a truthful record, and the caller keeps its generic report.
#[cfg(all(unix, target_os = "linux", target_pointer_width = "64"))]
fn c1_try_handoff(_trap_id: u64) -> bool {
    use crate::backend::mssa::continuation::NativeExitIdentity;
    // F38: an exclusive VM physical-heap lease is still active. Any
    // entry-replay continuation here would mutably reenter its owner and
    // violate the borrow/root contract. F39 must release + reconcile first.
    if VM_LEASE_SCOPE.with(|flag| flag.get()) { return false; }

    let Some(handoff) = C1_HANDOFF.with(|slot| slot.borrow().clone()) else {
        return false;
    };
    if handoff.frame_size == 0 {
        return false;
    }
    // The identity is the receiver's own, established from the module and the
    // heap it published: a record that guessed either would be refused, so
    // there is nothing to hand over without one.
    let Some((entry_func, identity)) = NATIVE_EXIT_RECEIVER.with(|slot| {
        let borrow = slot.borrow();
        let receiver = borrow.as_ref()?;
        // SAFETY: the publishing guard holds the exclusive `&mut Interpreter`
        // borrow for at least as long as this native call, and the native
        // frame is inside it right now.
        let vm = unsafe { &*receiver.vm };
        let entry = receiver.module.entry;
        Some((
            entry,
            NativeExitIdentity::establish(&receiver.module, &vm.heap, entry),
        ))
    }) else {
        return false;
    };

    c1_resume_at_entry(&handoff, entry_func, identity)
}

/// Build the entry-resume record and hand it to the published receiver.
///
/// The record is PC 0, the entry function's own frame, and no live values at
/// all — the VM rebuilds the register file from scratch. `values` is null
/// because `value_count` is zero, which is the one case the record's own
/// `value_locations` accepts without a pointer.
///
/// The wire vocabulary the record is spelled in is `transfer_wire`'s, so a
/// build with no `llvm-backend` has no record to build and declines instead of
/// inventing a layout.
#[cfg(feature = "llvm-backend")]
fn c1_resume_at_entry(
    handoff: &C1Handoff,
    entry_func: u32,
    identity: crate::backend::mssa::continuation::NativeExitIdentity,
) -> bool {
    // The entry-resume record: PC 0, the entry function's own frame, and no
    // live values at all — the VM rebuilds the register file from scratch.
    // `values` is null because `value_count` is zero, which is the one case
    // the record's own `value_locations` accepts without a pointer.
    let record = transfer_wire::JxTransferRecord {
        bytecode_hash: identity.bytecode_hash,
        bytecode_pc: 0,
        heap_owner: identity.heap_owner,
        relocation_epoch: identity.relocation_epoch,
        // `TransferPhase::BeforeInstruction`.
        phase: 0,
        value_count: 0,
        gc_ref_count: 0,
        frame_size: handoff.frame_size,
        state_id: 0,
        // `ExitKind::Deopt(StateId(0))`.
        exit_tag: 0,
        bytecode_version: identity.bytecode_version,
        function_id: entry_func,
        // The tagged wire: the record carries no locations, so there is no
        // payload word to misread, and a tag-aware reader must still see the
        // version it knows rather than the pre-tag zero.
        reserved: transfer_wire::TRANSFER_WIRE_VERSION,
        values: std::ptr::null(),
        gc_refs: std::ptr::null(),
    };
    // Never dereferenced: the record names no locations, so the receiver reads
    // no words out of the frame it is handed.
    let frame: u64 = 0;
    match receive_transfer(&record, &frame as *const u64 as *const u8) {
        Ok(value) => {
            C1_RESUMED_VALUE.with(|slot| *slot.borrow_mut() = Some(value));
            LAST_TRANSFER_VERDICT.with(|cell| cell.set(TransferVerdict::Resumed));
            true
        }
        Err(_) => {
            LAST_TRANSFER_VERDICT.with(|cell| cell.set(TransferVerdict::Declined));
            false
        }
    }
}

/// No `llvm-backend`: no record vocabulary, so an entry resume is not
/// something this build can offer.
///
/// The trap keeps the generic report-and-exit, and the reason is named in the
/// ledger rather than swallowed — a refusal nobody can explain is a refusal
/// nobody can fix.
#[cfg(not(feature = "llvm-backend"))]
fn c1_resume_at_entry(
    _handoff: &C1Handoff,
    _entry_func: u32,
    _identity: crate::backend::mssa::continuation::NativeExitIdentity,
) -> bool {
    if let Some(func_id) = current_native_func() {
        metal_ledger_decline(func_id, &transfer_wire::unavailable("an entry resume"));
    }
    false
}

/// Targets without `setjmp`/`longjmp` cannot leave a live native frame, so a
/// trap in them keeps the documented last resort.
#[cfg(not(all(unix, target_os = "linux", target_pointer_width = "64")))]
fn c1_try_handoff(_trap_id: u64) -> bool {
    false
}

/// Call a native entry with the C1 landing pad established around it.
///
/// The pad is armed *after* the caller published the handoff and entered the
/// native scope, and nothing the caller needs is mutated between arming it and
/// the call — which is what makes the non-local return well defined.
#[cfg(all(
    feature = "llvm-backend",
    unix,
    target_os = "linux",
    target_pointer_width = "64"
))]
fn call_native_c1(entry: usize, sig: &NativeAbiSig, args: &[Value]) -> Result<Value, String> {
    // SAFETY: the buffer is a thread-local at a fixed address, `_setjmp` is
    // called from this frame, and the matching `longjmp` is the only other
    // user. The pointer — not a reference — is what crosses the call, so
    // nothing this frame owns is borrowed while the native frame runs.
    let raw = C1_JMP_BUF.with(|slot| slot.get());
    let landed = unsafe { _setjmp(raw) };
    if landed == 0 {
        return call_native_scalar(entry, sig, args);
    }
    // The native frame abandoned itself. Its continuation already ran in the
    // JX-VM, and the value it produced is parked; a missing value is a bug, not
    // a result, so it is an error rather than a fabricated answer.
    C1_RESUMED_VALUE
        .with(|slot| slot.borrow_mut().take())
        .ok_or_else(|| {
            "a C1 handoff resumed without parking a VM value; falling back to JX-VM bytecode"
                .to_string()
        })
}

/// Without a non-local exit there is no pad to arm: the call is the plain one.
#[cfg(all(
    feature = "llvm-backend",
    not(all(unix, target_os = "linux", target_pointer_width = "64"))
))]
fn call_native_c1(entry: usize, sig: &NativeAbiSig, args: &[Value]) -> Result<Value, String> {
    call_native_scalar(entry, sig, args)
}

/// Report a trap on stderr and leave the process with status 1.
///
/// The last resort, and the only correct answer for a unit that cannot
/// transfer: the id is recorded, a fixed-size message is written, and the
/// process leaves cleanly. The buffer is fixed-size rather than a `format!`
/// because this path has already lost every guarantee the optimizer was given,
/// and an allocation failure here must not turn a clean exit into an abort.
fn report_trap_and_exit(trap_id: u64) -> ! {
    // The ledger is printed before the process leaves, because this is the one
    // exit that skips every destructor: a trap the C1 handoff could not take
    // is exactly the run an operator needs the ledger for. `dump` is a no-op
    // unless the ledger is on, and it never allocates on the disabled path.
    metal_ledger_dump();
    const PRE: &[u8] = b"runtime trap ";
    const POST: &[u8] = b" (a guard failed)\n";
    let mut buf = [0u8; 64];
    buf[..PRE.len()].copy_from_slice(PRE);
    let mut len = PRE.len() + write_decimal(&mut buf[PRE.len()..], trap_id);
    buf[len..len + POST.len()].copy_from_slice(POST);
    len += POST.len();
    unsafe {
        libc::write(2, buf.as_ptr() as *const libc::c_void, len);
        libc::_exit(1);
    }
}

/// The `extern "C"` symbol every Metal trap site calls.
///
/// `lower_trap` (LLVM `src/backend/llvm/builder.rs`, Cranelift
/// `src/backend/cranelift/builder.rs`) ends a failed guard with
/// `call jx_trap` followed by `unreachable`, so this MUST NOT return:
/// returning would fall into the `unreachable` and kill the process with a
/// signal instead of reporting one.
///
/// The contract is *report + clean exit*, the same one `runtime.c`'s `jx_trap`
/// satisfies for a standalone artifact: the id is recorded, the message the
/// in-memory driver prints is written to stderr, and the process leaves with
/// status 1 — never a signal, never a hang.
///
/// C1 adds one path ahead of that. When the trap is a runtime shim's decline
/// inside an admitted unit whose whole image is effect-free up to that call,
/// and a JX-VM receiver is published for this thread, the continuation is
/// handed to the VM instead: it re-executes the module's entry function from
/// its entry PC and produces the answer the native frame could not. Every
/// other trap — a guard that failed on a unit that did run effects, a target
/// with no non-local exit, a receiver that refused the record — keeps the
/// report-and-exit below, because a transfer that cannot be made truthfully is
/// worse than one that is not made.
pub extern "C" fn jx_trap(trap_id: u64) -> ! {
    JX_NATIVE_TRAP.store(trap_id, std::sync::atomic::Ordering::SeqCst);
    // A trap is a side exit whichever way it is answered: a C1 handoff leaves
    // generated code just as surely as the report-and-exit below.
    if let Some(func_id) = current_native_func() {
        metal_ledger_exit(func_id);
    }
    if c1_try_handoff(trap_id) {
        #[cfg(all(unix, target_os = "linux", target_pointer_width = "64"))]
        {
            // SAFETY: `execute_native` armed this pad around the native call
            // that is running right now, and this is the only `longjmp` that
            // targets it. The native scope's guard is dropped on the normal
            // path out of that frame, so every root is still released.
            let buf = C1_JMP_BUF.with(|slot| slot.get());
            unsafe { longjmp(buf, 1) }
        }
        #[cfg(not(all(unix, target_os = "linux", target_pointer_width = "64")))]
        {
            report_trap_and_exit(trap_id);
        }
    }
    report_trap_and_exit(trap_id);
}

/// Address of the shim this crate defines for `symbol`, if any.
///
/// The P0 object/root family has working shims here, and `jx_rt_call` has a
/// shim that validates its fixed slots and declines. Every other declared
/// helper still resolves to nothing, so a unit that imports one declines to
/// the JX-VM bytecode path. C6 §8 item 1 is partially discharged, not faked.
fn helper_shim_address(symbol: &str) -> Option<usize> {
    // The Metal trap site is not a `RuntimeHelper`: it takes the trap id,
    // reports it and leaves the process, so it has no status word to hand
    // back. It is registered here for the same reason the transfer receiver
    // is — an in-memory image that imports it must resolve through the
    // deterministic in-process registry instead of depending on
    // `--export-dynamic`.
    if symbol == "jx_trap" {
        let shim: extern "C" fn(u64) -> ! = jx_trap;
        return Some(shim as usize);
    }
    // The transfer receiver is not a `RuntimeHelper`: it takes the wire record
    // and the live native frame, and answers with a verdict rather than a
    // tagged helper result. It is registered here so the in-memory image
    // resolves it through the same deterministic in-process registry as every
    // other symbol, instead of depending on `--export-dynamic`.
    //
    // The address comes from `transfer_wire`, which is where this build's half
    // of the wire vocabulary lives: with `llvm-backend` it is the real
    // receiver, and without it there is no receiver to name, so an image that
    // imports the stub leaves the symbol unresolved and the unit declines.
    if symbol == transfer_wire::TRANSFER_STUB_SYMBOL {
        return transfer_wire::stub_address();
    }
    let f: extern "C" fn(*const RuntimeHelperArgs) -> i64 = match symbol {
        "jx_rt_alloc_object" => jx_rt_alloc_object,
        "jx_rt_pin_root" => jx_rt_pin_root,
        "jx_rt_same_root_object" => jx_rt_same_root_object,
        "jx_rt_read_root_slot" => jx_rt_read_root_slot,
        "jx_rt_store_root_scalar" => jx_rt_store_root_scalar,
        "jx_rt_store_root_reference" => jx_rt_store_root_reference,
        "jx_rt_load_root_reference" => jx_rt_load_root_reference,
        "jx_rt_release_root" => jx_rt_release_root,
        "jx_rt_root_shape" => jx_rt_root_shape,
        "jx_rt_call" => jx_rt_call,
        _ => return None,
    };
    Some(f as usize)
}

/// In-process registry of helper shims, built once from the table.
static HELPER_SYMBOLS: std::sync::OnceLock<HashMap<&'static str, usize>> =
    std::sync::OnceLock::new();

fn helper_symbols() -> &'static HashMap<&'static str, usize> {
    HELPER_SYMBOLS.get_or_init(|| {
        let mut map: HashMap<&'static str, usize> = RUNTIME_HELPER_TABLE
            .iter()
            .filter_map(|row| helper_shim_address(row.symbol).map(|a| (row.symbol, a)))
            .collect();
        // The transfer receiver is not a table row, so it is registered
        // separately: an in-memory image that imports it must resolve through
        // this same deterministic registry like every other symbol. A build
        // with no receiver gets `None` here and simply does not register it.
        if let Some(addr) = helper_shim_address(transfer_wire::TRANSFER_STUB_SYMBOL) {
            map.insert(
                transfer_wire::TRANSFER_STUB_SYMBOL,
                addr,
            );
        }
        // Neither is the Metal trap site: `lower_trap` emits
        // `call jx_trap` + `unreachable`, and an image that imports it
        // resolves through this registry like every other symbol.
        if let Some(addr) = helper_shim_address("jx_trap") {
            map.insert("jx_trap", addr);
        }
        map
    })
}

/// True when this crate provides a real shim for `symbol`. A declared helper
/// without a shim still declines the importing unit.
pub fn has_runtime_helper_shim(symbol: &str) -> bool {
    helper_symbols().contains_key(symbol)
}

// ---------------------------------------------------------------------------
// The native→VM transfer wire vocabulary, resolved once per build
//
// The same shape as `artifact::format::jxgm`: the artifact layer names the GC
// stack-map codec through one path and that path resolves it per build, so a
// configuration with no LLVM backend still compiles and every entry point
// refuses rather than guesses. This module is that path for the transfer
// wire — the record layout, the payload tags, the wire version and the stub
// symbol the receiver answers to.
//
// | build | vocabulary |
// |-------|-----------|
// | `llvm-backend` (default, and llvm-only) | [`crate::backend::llvm::gc`] |
// | `cranelift-backend` only | the fail-closed stub below |
// | neither | the fail-closed stub below |
//
// Why the Cranelift-only row is the stub and not `backend::cranelift::gc`:
// that module mirrors the JXGM *stack-map* container and nothing else. The
// transfer wire has exactly one definition — `backend::llvm::gc` — and the
// Cranelift backend consumes it directly when the feature is on
// (`backend::cranelift::builder` imports it) and, when it is off, its own
// `build_transfer_records` twin produces no records at all, so every exit
// keeps its generic runtime trap. There is therefore nothing for a
// Cranelift-only build to resolve *to*: a second copy of the record layout
// here would be a second opinion about bytes one receiver reads, which is
// exactly what the shared-path rule exists to prevent. The honest answer is
// the stub, and the stub's answer is always "decline, with the reason named".
// ---------------------------------------------------------------------------
pub mod transfer_wire {
    /// With `llvm-backend`: the one definition of the wire, re-exported
    /// rather than restated.
    #[cfg(feature = "llvm-backend")]
    pub use crate::backend::llvm::gc::{
        check_payload_tags, JxTransferRecord, JxTransferValue, PayloadTag, TransferRecord,
        LOC_KIND_STACK, TRANSFER_STUB_SYMBOL, TRANSFER_WIRE_VERSION,
    };

    /// Address of the `jx_deopt_transfer` receiver shim, when this build has
    /// one.
    ///
    /// `None` is not a missing symbol: it says this build has no receiver, so
    /// an image that imports the stub leaves it unresolved and the unit
    /// declines to the JX-VM bytecode path — which is always correct.
    #[cfg(feature = "llvm-backend")]
    pub fn stub_address() -> Option<usize> {
        let shim: extern "C" fn(*const JxTransferRecord, *const u8) -> i32 =
            super::jx_deopt_transfer;
        Some(shim as usize)
    }

    /// No `llvm-backend` in this build: no record vocabulary and no receiver.
    ///
    /// The stub symbol is still spelled out, because a loader that recognizes
    /// the name can refuse an image that imports it deliberately instead of
    /// leaving it unresolved by accident.
    #[cfg(not(feature = "llvm-backend"))]
    mod no_llvm {
        /// The wire symbol an image imports to reach the receiver.
        pub const TRANSFER_STUB_SYMBOL: &str = "jx_deopt_transfer";

        /// No receiver exists here, so no address can name one.
        pub fn stub_address() -> Option<usize> {
            None
        }

        /// The named reason every entry point declines with.
        ///
        /// A refusal that cannot say why is a refusal nobody can act on, so
        /// the reason is spelled out at the one place that knows it.
        pub fn unavailable(what: &str) -> String {
            format!(
                "this build has no llvm-backend, so it has no native→VM transfer wire: \
                 {what} is not available; every exit keeps its generic runtime trap"
            )
        }
    }

    #[cfg(not(feature = "llvm-backend"))]
    pub use no_llvm::*;
}

// ---------------------------------------------------------------------------
// C4: the native→VM transfer receiver and the `jx_deopt_transfer` shim
// ---------------------------------------------------------------------------

/// Verdict codes the `jx_deopt_transfer` shim returns to the native caller.
///
/// The native frame returns this word to whoever called it; the caller is the
/// only party that owns the JX-VM, so the verdict — not a resumed native
/// value — is what tells it what happened.
pub const TRANSFER_RESUMED: i32 = 1;
/// The receiver declined the record; the VM was not touched.
pub const TRANSFER_DECLINED: i32 = 0;

/// What the most recent native→VM transfer on this thread did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferVerdict {
    /// No transfer has happened on this thread since the last receiver was
    /// published.
    None,
    /// The VM accepted the continuation and ran it to completion.
    Resumed,
    /// The receiver declined; the native caller must not treat the native
    /// return value as a JS result.
    Declined,
}

thread_local! {
    /// The JX-VM receiver a native image compiled on this thread transfers to.
    static NATIVE_EXIT_RECEIVER: std::cell::RefCell<Option<NativeExitReceiver>> =
        std::cell::RefCell::new(None);
    /// Verdict of the most recent transfer on this thread.
    static LAST_TRANSFER_VERDICT: std::cell::Cell<TransferVerdict> =
        std::cell::Cell::new(TransferVerdict::None);
    /// The bytecode PC the compiled function's entry state resumes at.
    ///
    /// A transfer record names the PC the VM will resume at, so it is state
    /// like any other: a producer that invented one would resume the wrong
    /// instruction. Only a caller that knows the bytecode↔MSSA correspondence
    /// can supply it, and until a bytecode→PC-SSA lowerer exists no in-tree
    /// caller does — so it starts `None` and the producer emits no transfer
    /// records at all, leaving every exit on its generic runtime trap.
    static NATIVE_EXIT_RESUME_PC: std::cell::Cell<Option<u64>> =
        std::cell::Cell::new(None);
}

/// The receiver a compiled Metal image hands its continuation to.
struct NativeExitReceiver {
    /// The bytecode realm the image was compiled against. Cloned so the
    /// receiver's identity check compares against the exact bytes the producer
    /// hashed, not against a module that has since been replaced.
    module: crate::vm::bytecode::BytecodeModule,
    /// The live interpreter that validates and resumes.
    vm: *mut crate::vm::interpreter::Interpreter,
}

/// Clears the published receiver when the publishing scope ends, including on
/// a panic.
struct NativeExitReceiverGuard;

impl Drop for NativeExitReceiverGuard {
    fn drop(&mut self) {
        NATIVE_EXIT_RECEIVER.with(|slot| *slot.borrow_mut() = None);
        LAST_TRANSFER_VERDICT.with(|cell| cell.set(TransferVerdict::None));
        NATIVE_EXIT_RESUME_PC.with(|cell| cell.set(None));
    }
}

/// The bytecode PC the compiled function's entry state resumes at, when the
/// caller established one.
pub fn native_exit_resume_pc() -> Option<u64> {
    NATIVE_EXIT_RESUME_PC.with(|cell| cell.get())
}

/// Establish the bytecode PC the compiled function's entry state resumes at.
///
/// Called only by a caller that knows the bytecode↔MSSA correspondence. The
/// value is scoped exactly like the receiver: it is cleared when the
/// publishing scope ends, so an image compiled outside that scope carries no
/// transfer records.
pub fn set_native_exit_resume_pc(pc: u64) {
    NATIVE_EXIT_RESUME_PC.with(|cell| cell.set(Some(pc)));
}

/// Publish the VM receiver for the duration of `body`.
///
/// One publication serves both halves of the transfer. The producer reads it
/// to establish the [`NativeExitIdentity`] it stamps into every record; the
/// runtime shim reads it to validate that identity and resume. An image
/// compiled outside a receiver therefore has no transfer records at all and
/// keeps its generic runtime traps — which is the correct fallback, never a
/// wrong answer.
pub fn with_native_exit_receiver<T>(
    module: &crate::vm::bytecode::BytecodeModule,
    vm: &mut crate::vm::interpreter::Interpreter,
    body: impl FnOnce(&mut crate::vm::interpreter::Interpreter) -> Result<T, String>,
) -> Result<T, String> {
    NATIVE_EXIT_RECEIVER.with(|slot| {
        *slot.borrow_mut() = Some(NativeExitReceiver {
            module: module.clone(),
            vm: vm as *mut crate::vm::interpreter::Interpreter,
        });
    });
    let _guard = NativeExitReceiverGuard;
    body(vm)
}

/// Establish the transfer identity for `func_id` from the published receiver.
///
/// `None` when no receiver is published. The hash is the receiver's own
/// `verified_bytecode_hash`, so a producer cannot invent one the VM would not
/// recompute from the same bytes, and the heap fields are read from the heap
/// itself rather than passed in.
#[cfg(feature = "llvm-backend")]
fn establish_exit_identity(func_id: u32) -> Option<crate::backend::mssa::continuation::NativeExitIdentity> {
    NATIVE_EXIT_RECEIVER.with(|slot| {
        let borrow = slot.borrow();
        let receiver = borrow.as_ref()?;
        // SAFETY: the guard that published this receiver holds the exclusive
        // `&mut Interpreter` borrow for at least as long as this call, and the
        // producer only runs inside that window.
        let vm = unsafe { &*receiver.vm };
        Some(crate::backend::mssa::continuation::NativeExitIdentity::establish(
            &receiver.module,
            &vm.heap,
            func_id,
        ))
    })
}

/// Verdict of the most recent native→VM transfer on this thread.
pub fn last_transfer_verdict() -> TransferVerdict {
    LAST_TRANSFER_VERDICT.with(|cell| cell.get())
}

/// `jx_deopt_transfer`: the native→VM continuation entry point.
///
/// The record pointer names the private constant global the emitter
/// materialised; the frame pointer is one past the end of the spill array the
/// lowering site emitted, so every location in the record is a negative,
/// 8-aligned offset from it.
///
/// The receiver reads the actual words out of the live native frame — not a
/// snapshot — checks the identity exactly the way `validate_native_vm_exit`
/// does, and only then installs and resumes. Every decline leaves the VM
/// untouched: a receiver that half-installed a continuation would be worse
/// than one that refused it.
#[cfg(feature = "llvm-backend")]
extern "C" fn jx_deopt_transfer(
    record: *const transfer_wire::JxTransferRecord,
    frame: *const u8,
) -> i32 {
    // F38: the VM canonical collector is exclusively borrowed by an
    // active native scope. Reentering VM through a deopt/exception callback
    // would alias that mutable heap; refuse instead of invoking the receiver.
    // F39 must end the scope and reconcile receipts BEFORE VM continuation.
    if VM_LEASE_SCOPE.with(|flag| flag.get()) {
        return decline();
    }
    if record.is_null() || frame.is_null() {
        return decline();
    }
    // SAFETY: the emitter materialises a `JxTransferRecord` constant global
    // and passes its address; that global is 8-aligned in the linked image.
    let rec = unsafe { &*record };
    match receive_transfer(rec, frame) {
        // The value is deliberately dropped: this shim can only report a
        // verdict word to the native frame that called it, and that frame is
        // the one that resumes. The C1 handoff is the path that has to answer.
        Ok(_) => {
            LAST_TRANSFER_VERDICT.with(|cell| cell.set(TransferVerdict::Resumed));
            TRANSFER_RESUMED
        }
        Err(_) => decline(),
    }
}

/// A refused transfer: the native frame keeps its generic answer.
#[cfg(feature = "llvm-backend")]
fn decline() -> i32 {
    LAST_TRANSFER_VERDICT.with(|cell| cell.set(TransferVerdict::Declined));
    // A refused transfer is a side exit: generated code asked to leave and the
    // receiver said no, so the native frame keeps its generic answer.
    if let Some(func_id) = current_native_func() {
        metal_ledger_exit(func_id);
    }
    TRANSFER_DECLINED
}

/// Read the record, validate it against the published receiver, and resume.
///
/// Returns the value the JX-VM produced. `jx_deopt_transfer` can only report a
/// verdict word to the native frame that called it, so it drops the value; the
/// C1 handoff parks it, because that path is the one that has to answer.
///
/// The wire is read under the tagged vocabulary and nothing else. The record's
/// version must be the one this reader knows, every location must carry a tag
/// this reader knows, and the tags must agree with the GC-reference map: an
/// integer word transfers as an integer word, and a root handle transfers as
/// the object it names — pinned while the frame is still live, resolved before
/// anything can move, and released once the VM's own frame roots it. A record
/// that breaks any of those rules is refused before a single word is
/// interpreted, and the VM is never touched.
///
/// A transfer whose published receiver is a *synthetic aligned receiver*
/// ([`crate::lower::bytecode_to_pcssa::is_aligned_receiver_module`]) is
/// refused outright (SEV-1, 2026-12-23) — see the gate in `receive_transfer`
/// for why that corridor is not a resumable continuation.
#[cfg(feature = "llvm-backend")]
fn receive_transfer(
    rec: &transfer_wire::JxTransferRecord,
    frame: *const u8,
) -> Result<crate::reference::interpreter::Value, String> {
    // The VM owns this exact physical heap exclusively inside an F38 lease.
    // A native-to-VM side exit must release the lease and install checked
    // state maps BEFORE it can touch the VM; while leased, fail closed.
    if VM_LEASE_SCOPE.with(|flag| flag.get()) {
        return Err("F38 native VM heap lease active: exact F39 exit required".into());
    }
    use transfer_wire::{check_payload_tags, PayloadTag, LOC_KIND_STACK};
    use crate::backend::mssa::continuation::{
        ExitKind, ExitStateMap, PHASE_BEFORE_INSTRUCTION, PHASE_EXCEPTIONAL_COMPLETION,
    };
    use crate::backend::mssa::producer::{
        build_native_vm_exit, ExitTransferInput, LiveMachineValue, MachineValuePayload,
    };
    use crate::backend::mssa::{MachineLoc, MInstId, StateId};
    use crate::ir::pcssa::ids::ValueId;
    use crate::runtime::value::CanonicalRoot;
    use crate::vm::bytecode::Pc;
    use crate::vm::native_transfer::NativeResumePhase;
    use crate::vm::opcodes::Instr;
    use std::collections::BTreeMap;

    NATIVE_EXIT_RECEIVER.with(|slot| {
        let borrow = slot.borrow();
        let Some(receiver) = borrow.as_ref() else {
            return Err("no native exit receiver is published on this thread".to_string());
        };

        // ---- 0a. A synthetic corridor is not a resumable continuation -----
        //
        // SEV-1 (2026-12-23): `var t = (a*b)|0` with `a*b` past i32 answered
        // `a*b` (10000000000) where the program answers ToInt32(a*b)
        // (1410065408). The aligned receiver's corridor re-executes the
        // admitted view's operations in JS, and that view has *lost* the
        // ToInt32 a source `| 0` applies: `I32Wrap` of an int-typed value
        // lowers to the identity (`bin/jx/llvm_entry.rs`, `Op::I32Wrap`) —
        // sound on the success path, where the machine word already *is* the
        // i32, and a guard exit is raised exactly when that stopped being
        // true. Both programs produce byte-identical views (they differ only
        // by a dead `const 0` value), so no receiver built from the view can
        // decide which one it is looking at: `var t = a*b` needs the
        // un-truncated product and `var t = (a*b)|0` needs its ToInt32, and
        // the guard only ever fires for values where the two differ.
        //
        // So a corridor PC is published for *admission*, never as an answer:
        // refusing here is fail-closed. `jx_deopt_transfer` then reports
        // `Declined`, and the driver answers from the JX-VM, which executes
        // the program's own bytecode — the artifact with the `| 0` in it —
        // and is byte-identical to `--tier=vm-only`. A guard that never fires
        // is untouched by this: the unit still runs natively, which is the
        // whole reason a guarded admission exists.
        //
        // The test is the receiver's *identity*, not its PCs: a program's own
        // bytecode uses the same PC encoding (`Pc { block, offset }` packs as
        // `block << 32 | offset`), so no PC range distinguishes a corridor
        // from a real instruction in block 1. The JX-Metal v2 dispatcher
        // publishes the program's own module, so its records keep resuming.
        // Remove this gate when the bridge carries the truncation into the
        // view (an explicit `Convert{I64 -> I32}` where the `I32Wrap` is
        // dropped today): the corridor's re-execution is faithful from that
        // point on, and `lower::bytecode_to_pcssa::lower_op` lowers that
        // conversion to the VM's own `| 0`.
        if crate::lower::bytecode_to_pcssa::is_aligned_receiver_module(&receiver.module) {
            return Err(format!(
                "record PC {:#x} resumes a synthetic aligned-receiver corridor, not the \
                 program's own bytecode: the view cannot express the source `| 0` \
                 (`ToInt32`) the bridge folded away, so this exit declines to the JX-VM \
                 instead of answering from a lossy reconstruction",
                rec.bytecode_pc
            ));
        }

        // ---- 0. The wire vocabulary, before a single word is read --------
        //
        // A record written before payload tags existed carries no tags, so
        // reading its location words under the tagged vocabulary would
        // interpret an integer word as a root handle (or the reverse) — which
        // is precisely the wrong answer this reader exists to prevent. The
        // version is what makes that misreading inexpressible; the tag check
        // is what makes a tag that disagrees with the GC-reference map
        // inexpressible. Both refuse, and neither repairs.
        rec.check_wire_version()?;
        check_payload_tags(rec)?;

        // ---- 1. Identity, exactly as the VM receiver compares it ----------
        //
        // A record that attests to a different module, a foreign heap or a
        // stale moving-GC epoch is refused before a single word of state is
        // read. Installing it would resume the wrong program.
        if rec.bytecode_version != receiver.module.version
            || rec.bytecode_hash != crate::vm::native_transfer::verified_bytecode_hash(&receiver.module)
        {
            return Err("transfer record attests to a different bytecode module".to_string());
        }
        // SAFETY: as in `establish_exit_identity` — the publishing guard holds
        // the exclusive borrow for at least as long as this call.
        let vm = unsafe { &mut *receiver.vm };
        if vm.heap.owner_id() != rec.heap_owner || vm.heap.relocation_epoch() != rec.relocation_epoch {
            return Err("transfer record names a foreign heap or a stale GC epoch".to_string());
        }
        let entry = receiver
            .module
            .functions
            .get(receiver.module.entry as usize)
            .ok_or_else(|| "the module has no entry function".to_string())?;
        if rec.function_id != receiver.module.entry {
            // Only the entry function's frame can be reconstructed here: a
            // callee's closure environment is not in the wire record, and a
            // receiver that invented one would resume with the wrong scope.
            return Err("only the module entry function's continuation is establishable".to_string());
        }
        let register_count = entry.register_count as usize;

        // ---- 2. The live values, read from the frame that still exists ----
        //
        // The GC-reference array names the same locations the value array
        // does, so a root handle is read once. The tag is read *before* the
        // word is interpreted: a location whose tag this reader does not know
        // is a refusal, never a default.
        let values = rec.value_locations()?;
        let refs = rec.gc_ref_locations()?;
        let frame_address = frame as usize as i64;
        /// One live value as the wire describes it: where it sits, which
        /// register it reconciles into, what its word is, and what that word
        // actually is.
        struct WireWord {
            id: ValueId,
            loc: MachineLoc,
            register: u32,
            tag: PayloadTag,
            bits: u64,
        }
        let mut words: Vec<WireWord> = Vec::with_capacity(values.len());
        for w in values.iter().chain(refs.iter()) {
            if w.kind != LOC_KIND_STACK {
                return Err(format!("transferred value {} is not in the frame", w.value_id));
            }
            let offset = w.offset as i64;
            if offset >= 0 || offset % 8 != 0 || -offset > rec.frame_size as i64 {
                return Err(format!(
                    "transferred value {} is outside the declared frame",
                    w.value_id
                ));
            }
            let tag = w.payload_tag().ok_or_else(|| {
                format!(
                    "transferred value {} carries a payload tag this reader does not know ({})",
                    w.value_id, w.reserved
                )
            })?;
            if w.value_id >= register_count as u32 {
                return Err(format!(
                    "transferred value {id} names register {id} outside the {register_count}-register frame",
                    id = w.value_id
                ));
            }
            if words.iter().any(|word| word.id.0 == w.value_id) {
                continue;
            }
            // SAFETY: the offset was validated against the frame size the
            // producer declared, and the native frame is still live — this
            // call is inside it.
            let bits = unsafe { ((frame_address + offset) as *const u64).read_volatile() };
            words.push(WireWord {
                id: ValueId(w.value_id),
                loc: MachineLoc::stack(w.offset),
                register: w.value_id,
                tag,
                bits,
            });
        }

        // ---- 3. Pin every root handle, before anything can move ----------
        //
        // The word in the frame is an object index, and an index is only a
        // root once something holds it: a moving collection between this read
        // and the continuation's installation would otherwise leave the VM
        // resuming with a dangling reference. A pin that cannot be taken is a
        // decline, and the pins already taken are released with it — a
        // half-pinned receipt set is worse than none.
        let mut pins: Vec<(ValueId, CanonicalRoot)> = Vec::new();
        for word in &words {
            if word.tag != PayloadTag::PtrRootHandle {
                continue;
            }
            match vm.heap.pin_root(ObjectRef(word.bits as usize)) {
                Some(root) => pins.push((word.id, root)),
                None => {
                    for (_, root) in pins.drain(..) {
                        vm.heap.release_root(root);
                    }
                    return Err(format!(
                        "transferred value {} names object {}, which is not live in the receiving heap",
                        word.id.0, word.bits
                    ));
                }
            }
        }

        // ---- 4. Assemble, install, resume -------------------------------
        //
        // Everything from here can fail, and every failure path must leave the
        // heap exactly as it was found — so the receiver's own pins are
        // released after the attempt, whatever it answered.
        //
        // `build_native_vm_exit` is the producer's own assembler: it re-checks
        // the map, the payloads and the register reconciliation, and declines
        // rather than fabricate. Nothing is pinned by it and nothing is
        // installed unless it accepts.
        let attempted = (|| -> Result<crate::reference::interpreter::Value, String> {
            let mut live: Vec<LiveMachineValue> = Vec::with_capacity(words.len());
            let mut value_to_register: BTreeMap<ValueId, u32> = BTreeMap::new();
            let mut value_locations: BTreeMap<ValueId, MachineLoc> = BTreeMap::new();
            let mut gc_ref_locations: BTreeMap<ValueId, MachineLoc> = BTreeMap::new();
            let mut frame_regs =
                vec![crate::reference::interpreter::Value::Undefined; register_count];
            for word in words {
                let payload = match word.tag {
                    PayloadTag::Int64Word => MachineValuePayload::Int64(word.bits),
                    PayloadTag::PtrRootHandle => {
                        // The object the VM resumes with is the one the root
                        // names *now*, not the index the frame happened to
                        // hold — and an object payload lives in the
                        // GC-reference map, exactly as the producer demands.
                        let root = pins
                            .iter()
                            .find(|(id, _)| *id == word.id)
                            .map(|(_, root)| *root)
                            .ok_or_else(|| {
                                format!("transferred value {} lost its pinned root", word.id.0)
                            })?;
                        let object = vm.heap.resolve_root(root).ok_or_else(|| {
                            format!(
                                "transferred value {}'s pinned root did not survive",
                                word.id.0
                            )
                        })?;
                        gc_ref_locations.insert(word.id, word.loc);
                        MachineValuePayload::Object(object)
                    }
                };
                value_locations.insert(word.id, word.loc);
                value_to_register.insert(word.id, word.register);
                if let Some(slot) = frame_regs.get_mut(word.register as usize) {
                    *slot = payload.to_value();
                }
                live.push(LiveMachineValue {
                    value_id: word.id,
                    loc: word.loc,
                    payload,
                });
            }

            // ---- 5. The phase decides what kind of exit this is ----------
            //
            // The record's phase is the producer's own, and it is the only
            // thing that says how the VM must resume: a before-instruction
            // phase re-executes the instruction at the resume PC, an
            // exceptional phase propagates an exception the native frame has
            // already raised. An after-call resume needs the call's origin PC,
            // which the record does not carry, so it is refused rather than
            // reconstructed from a guess.
            let state_id = StateId(rec.state_id);
            let resume_pc = Pc::from_u64(rec.bytecode_pc);
            let (kind, phase) = if rec.phase == PHASE_BEFORE_INSTRUCTION as u32 {
                (
                    ExitKind::Deopt(state_id),
                    NativeResumePhase::BeforeInstruction,
                )
            } else if rec.phase == PHASE_EXCEPTIONAL_COMPLETION as u32 {
                // The thrown value is the one the bytecode's own throwing
                // instruction names: a register the record does not cover
                // would resume the VM with a value the native frame never
                // produced, and a handler-entry resume needs the pending
                // exception the record does not carry.
                let Some(Instr::Throw { val: thrown }) = entry.instr_at(resume_pc) else {
                    return Err(
                        "an exceptional transfer must resume at a throwing instruction".to_string()
                    );
                };
                let thrown = *thrown;
                if !value_to_register.values().any(|r| *r == thrown) {
                    return Err(format!(
                        "the thrown register {thrown} is not in the transferred state"
                    ));
                }
                let value = frame_regs
                    .get(thrown as usize)
                    .cloned()
                    .ok_or_else(|| {
                        format!("the thrown register {thrown} is outside the frame")
                    })?;
                (
                    ExitKind::Exception,
                    NativeResumePhase::Throw {
                        origin: resume_pc,
                        value,
                    },
                )
            } else {
                return Err(format!(
                    "transfer phase {} has no honest resume in this receiver",
                    rec.phase
                ));
            };

            let exit_map = ExitStateMap {
                exit: MInstId(0),
                kind,
                state_id,
                bytecode_pc: rec.bytecode_pc,
                transfer_phase: rec.phase as u8,
                value_locations,
                gc_ref_locations,
                unresolved: Vec::new(),
                frame_size: rec.frame_size,
            };
            let input = ExitTransferInput {
                function_id: rec.function_id,
                exit_map,
                phase,
                resume_pc,
                frame_regs,
                handlers: entry.handlers.clone(),
                live,
                value_to_register,
                already_printed: false,
                heap_owner: rec.heap_owner,
                relocation_epoch: rec.relocation_epoch,
                bytecode_version: rec.bytecode_version,
                bytecode_hash: rec.bytecode_hash,
                realm_global: vm.global_env.clone(),
                pending_finally: vec![None],
                materialized: Vec::new(),
            };
            let exit = build_native_vm_exit(&mut vm.heap, &input)
                .map_err(|d| format!("the producer declined the continuation: {d:?}"))?;
            vm.install_native_vm_exit(&receiver.module, exit)?;
            vm.resume_installed_native_vm_exit()
        })();
        // The receiver's own pins are released on every path: after a
        // successful install the VM's frame roots the object, and after a
        // refusal nothing does.
        for (_, root) in pins.drain(..) {
            vm.heap.release_root(root);
        }
        attempted
    })
}

/// Build the wire records for the exits `mfunc` hands to the JX-VM.
///
/// Every ingredient is checked, and any missing one produces an empty map:
/// an exit with no record keeps its generic runtime trap, which is always
/// correct. That is the whole admission rule — a transfer is emitted only
/// when the identity, the state map, the resume PC and the payload kinds are
/// all establishable, and never because emitting one would be convenient.
///
/// The record type is `transfer_wire`'s, so this producer exists only where
/// the wire does: its one caller is the LLVM lowering, and a build without
/// `llvm-backend` has no wire to produce records in.
#[cfg(feature = "llvm-backend")]
fn build_transfer_records(
    mfunc: &crate::backend::mssa::MFunction,
    func_id: u32,
) -> HashMap<crate::backend::mssa::MInstId, transfer_wire::TransferRecord> {
    use crate::backend::mssa::continuation::{
        build_exit_state_table, exit_live_values_are_integer,
    };
    use crate::backend::mssa::continuation::frame::FrameLayout;

    let mut records = HashMap::new();
    // 1. The resume PC. Without it the record would name a PC nobody derived
    //    from the bytecode, and the VM would resume the wrong instruction.
    let Some(base_pc) = native_exit_resume_pc() else {
        return records;
    };
    // 2. The identity. Without a published receiver there is no module and no
    //    heap to attest to.
    let Some(identity) = establish_exit_identity(func_id) else {
        return records;
    };
    // 3. The state map, from the function's own frame layout and liveness.
    let layout = FrameLayout::new(mfunc);
    let table = build_exit_state_table(mfunc, &layout, base_pc);
    for (inst, map) in table.vm_transfer_exits() {
        // The wire record carries no payload tag, so a float or pointer word
        // would be a guess on the receiver's side.
        if !exit_live_values_are_integer(mfunc, map) {
            continue;
        }
        if let Some(record) = transfer_wire::TransferRecord::from_exit(
            map,
            Some(identity),
        ) {
            records.insert(inst, record);
        }
    }
    records
}

// ---------------------------------------------------------------------------
// Fail-closed guard-exit admission
// ---------------------------------------------------------------------------

/// Why a `Guard` in `f` cannot hand its failure to the JX-VM, if it cannot.
///
/// `llvm::builder`'s `lower_guard` lowers a guard's fail edge two ways: to
/// `jx_deopt_transfer` when the image carries a transfer record for that
/// guard, and to `jx_trap` when it does not. `jx_trap` writes
/// `runtime trap <id> (a guard failed)` and leaves the process with status 1 —
/// so a guard that can fail on a legal JS value must never be emitted without
/// a record.
///
/// Every guard the *guarded admission* emits is exactly that kind: it exists
/// because the interval analysis could not prove the i32 result stays in
/// range (`bin/jx/llvm_entry.rs`, the `ovf` arm), and its whole purpose is to
/// be able to fail. The receiver that engages that admission
/// (`lower::bytecode_to_pcssa::build_aligned_receiver`) checks the **bytecode**
/// view of the unit (`guard_live_values_are_integer`, which requires every live
/// value to be an `I64`); the records, however, are built here from the machine
/// form of the image that is actually emitted. Two independent frontends can
/// disagree — a `break` out of a loop threads a value the bytecode view calls
/// an integer through a block parameter the machine form types `I32`, which has
/// no payload tag — and a disagreement used to turn a clean decline into a
/// process-ending trap. Measured: `for(…){ if(i>1342){ out=i; break; } }` then
/// `print(out + k*1000000)` trapped at `runtime trap 0`, while the same program
/// without the `break` declined to the JX-VM and answered correctly.
///
/// This is the producer's own answer, computed on the producer's own image, so
/// it cannot disagree with itself. `Some(reason)` means: refuse to emit this
/// image and let the caller decline the unit, which the driver answers from the
/// JX-VM — the always-correct path. A clean decline is strictly better than a
/// trap, and both are better than a wrong answer.
///
/// Every way `lower_vm_transfer` can return `false` (which is what makes
/// `lower_guard` emit the trap) is covered:
///
/// * **no record** for the guard — an untaggable live value, an incomplete
///   state map, or a missing identity;
/// * **an empty record** — `emit_transfer_stub` declines `values.is_empty()`,
///   and `lower_vm_transfer` returns `false` for `n == 0`;
/// * **a value with no machine value at the exit** — the same predicate the
///   builder's `TransferAvailability` applies: a parameter is available
///   everywhere, otherwise the definition must be in the guard's own block
///   before the guard, or in a block that dominates it;
/// * **a gc-ref row the value rows do not carry**, which `lower_vm_transfer`
///   refuses outright.
///
/// The CFG is [`block_successors`] — the same superset of the emitted LLVM
/// edges the builder uses (exceptional edges included), so "dominates" here
/// implies "dominates" there. A guard in a block that is unreachable from the
/// entry is skipped: it cannot fail at runtime.
///
/// `JX_METAL_TRANSFER_DIAG=1` prints one line per guard
/// (`JX-METAL-TRANSFER-DIAG: guard=… block=… idx=… record=<bool> values=<n>`),
/// which is what named the `break` defect in one line. Off by default, so a
/// normal run writes nothing.
#[cfg(feature = "llvm-backend")]
fn guard_exits_transfer(
    f: &MFunction,
    records: &HashMap<MInstId, transfer_wire::TransferRecord>,
) -> Option<String> {
    use crate::backend::mssa::MBlockId;

    let diag = std::env::var_os("JX_METAL_TRANSFER_DIAG").is_some();

    let mut guards: Vec<(MInstId, MBlockId, usize)> = Vec::new();
    for (&block, ids) in &f.blocks {
        for (idx, &id) in ids.iter().enumerate() {
            if f.insts
                .get(&id)
                .is_some_and(|inst| matches!(&inst.op, MOp::Guard { .. }))
            {
                guards.push((id, block, idx));
            }
        }
    }
    if guards.is_empty() {
        return None;
    }

    // The CFG, once: successors per block, then the predecessor sets derived
    // from them.
    let succs: HashMap<MBlockId, Vec<MBlockId>> = f
        .blocks
        .keys()
        .map(|&b| (b, block_successors(f, b)))
        .collect();
    let mut preds: HashMap<MBlockId, Vec<MBlockId>> = HashMap::new();
    for (&b, ss) in &succs {
        for &s in ss {
            preds.entry(s).or_default().push(b);
        }
    }

    // Reachable blocks.
    let mut reachable: HashSet<MBlockId> = HashSet::new();
    let mut work: Vec<MBlockId> = vec![f.entry];
    while let Some(b) = work.pop() {
        if !reachable.insert(b) {
            continue;
        }
        for s in succs.get(&b).into_iter().flatten() {
            work.push(*s);
        }
    }

    // Dominator sets, as a monotone decreasing fixpoint:
    // `dom[entry] = {entry}`, `dom[b] = {b} ∪ ⋂ dom[pred]`. A block with no
    // reachable predecessor keeps an empty set, so a value defined there is
    // never called available (fail-closed).
    let mut dom: HashMap<MBlockId, HashSet<MBlockId>> = HashMap::new();
    for &b in &reachable {
        if b == f.entry {
            let mut s: HashSet<MBlockId> = HashSet::new();
            s.insert(b);
            dom.insert(b, s);
        } else {
            dom.insert(b, reachable.clone());
        }
    }
    loop {
        let mut changed = false;
        for &b in &reachable {
            if b == f.entry {
                continue;
            }
            let mut next: HashSet<MBlockId> = HashSet::new();
            let mut first = true;
            for p in preds.get(&b).into_iter().flatten() {
                if !reachable.contains(p) {
                    continue;
                }
                let Some(pdom) = dom.get(p) else { continue };
                if first {
                    next = pdom.clone();
                    first = false;
                } else {
                    next.retain(|x| pdom.contains(x));
                }
            }
            next.insert(b);
            if dom.get(&b) != Some(&next) {
                dom.insert(b, next);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let params: HashSet<MValueId> = f.params.iter().map(|(v, _)| *v).collect();
    // A value's id is its defining instruction's id — the builder's own
    // convention (`TransferAvailability::value_def`).
    let mut def_at: HashMap<MValueId, (MBlockId, usize)> = HashMap::new();
    for (&block, ids) in &f.blocks {
        for (idx, &id) in ids.iter().enumerate() {
            def_at.insert(MValueId(id.0), (block, idx));
        }
    }

    for (gid, gblock, gidx) in guards {
        if !reachable.contains(&gblock) {
            continue;
        }
        let record = records.get(&gid);
        if diag {
            eprintln!(
                "JX-METAL-TRANSFER-DIAG: guard={gid:?} block={gblock:?} idx={gidx} record={} values={}",
                record.is_some(),
                record.map(|r| r.values.len()).unwrap_or(0)
            );
        }
        let Some(record) = record else {
            return Some(format!(
                "Metal scalar bridge: guard {gid:?} in {gblock:?} has no transfer record, \
                 so its failure would end the process instead of resuming the JX-VM"
            ));
        };
        if record.values.is_empty() {
            return Some(format!(
                "Metal scalar bridge: guard {gid:?} in {gblock:?} carries an empty transfer \
                 record, so its failure would end the process instead of resuming the JX-VM"
            ));
        }
        for v in &record.values {
            let value = MValueId(v.value_id);
            let available = params.contains(&value)
                || match def_at.get(&value) {
                    Some(&(dblock, didx)) if dblock == gblock => didx < gidx,
                    Some(&(dblock, _)) => dom
                        .get(&gblock)
                        .is_some_and(|d| d.contains(&dblock)),
                    None => false,
                };
            if !available {
                return Some(format!(
                    "Metal scalar bridge: guard {gid:?} in {gblock:?} transfers value {} which \
                     has no machine value at the exit",
                    v.value_id
                ));
            }
        }
        for r in &record.gc_refs {
            if !record.values.iter().any(|v| v.value_id == r.value_id) {
                return Some(format!(
                    "Metal scalar bridge: guard {gid:?} in {gblock:?} transfers gc ref {} that \
                     the value rows do not carry",
                    r.value_id
                ));
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Tests: the guard-exit admission rule
// ---------------------------------------------------------------------------

#[cfg(all(test, feature = "llvm-backend"))]
mod guard_exit_admission_tests {
    use super::*;
    use crate::backend::llvm::gc::{JxTransferValue, TransferRecord};
    use crate::backend::mssa::{MBlockId, MType};

    /// A block-local `const` and the guard that consumes it.
    fn guard(f: &mut MFunction, block: MBlockId) -> (MInstId, MInstId) {
        let cond = f.add_inst(
            block,
            MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) },
            MType::I64,
        );
        let g = f.add_inst(
            block,
            MOp::Guard { cond: MValueId(cond.0), trap: 7 },
            MType::Void,
        );
        (g, cond)
    }

    fn record(values: Vec<u32>) -> TransferRecord {
        TransferRecord {
            bytecode_pc: 0,
            phase: 0,
            frame_size: 16,
            state_id: 0,
            exit_tag: 7,
            identity: None,
            values: values
                .into_iter()
                .map(|value_id| JxTransferValue {
                    value_id,
                    kind: 0,
                    reg_or_const: 0,
                    offset: 0,
                    reserved: 0,
                })
                .collect(),
            gc_refs: Vec::new(),
        }
    }

    /// The trap this gate exists to prevent: a guard with no record lowers to
    /// `jx_trap`, which ends the process. It must be refused instead, so the
    /// unit declines to the JX-VM and the program is answered correctly.
    #[test]
    fn a_guard_with_no_record_is_refused() {
        let mut f = MFunction::new(MType::I64);
        let e = f.entry;
        let (g, _) = guard(&mut f, e);
        f.add_inst(e, MOp::Ret { val: None }, MType::Void);
        let why = guard_exits_transfer(&f, &HashMap::new()).expect("refused");
        assert!(why.contains("no transfer record"), "{why}");
        assert!(why.contains(&format!("{g:?}")), "the reason names the guard: {why}");
    }

    /// `lower_vm_transfer` returns `false` for an empty record, which is the
    /// trap path again.
    #[test]
    fn an_empty_record_is_refused() {
        let mut f = MFunction::new(MType::I64);
        let e = f.entry;
        let (g, _) = guard(&mut f, e);
        f.add_inst(e, MOp::Ret { val: None }, MType::Void);
        let mut records = HashMap::new();
        records.insert(g, record(Vec::new()));
        let why = guard_exits_transfer(&f, &records).expect("refused");
        assert!(why.contains("empty transfer record"), "{why}");
    }

    /// A value defined in a block that does not dominate the guard has no
    /// machine value at the exit, so the lowering refuses to spill it and the
    /// guard keeps its trap. The producer must decline instead.
    #[test]
    fn a_value_from_a_non_dominating_block_is_refused() {
        let mut f = MFunction::new(MType::I64);
        let e = f.entry;
        let then = f.add_block();
        let els = f.add_block();
        let (g, _) = guard(&mut f, then);
        let foreign = f.add_inst(
            els,
            MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) },
            MType::I64,
        );
        f.add_inst(els, MOp::Ret { val: None }, MType::Void);
        f.add_inst(then, MOp::Ret { val: None }, MType::Void);
        let cond = f.add_inst(
            e,
            MOp::Const { ty: MType::I8, imm: ConstImm::Bool(true) },
            MType::I8,
        );
        f.add_inst(
            e,
            MOp::Br { cond: MValueId(cond.0), then, els },
            MType::Void,
        );
        let mut records = HashMap::new();
        records.insert(g, record(vec![foreign.0]));
        let why = guard_exits_transfer(&f, &records).expect("refused");
        assert!(why.contains("no machine value at the exit"), "{why}");
    }

    /// The shape the guarded admission actually emits: a record naming a value
    /// defined before the guard in its own block. That exit transfers, so the
    /// gate must not decline it.
    #[test]
    fn a_record_of_a_block_local_value_passes() {
        let mut f = MFunction::new(MType::I64);
        let e = f.entry;
        let (g, cond) = guard(&mut f, e);
        f.add_inst(e, MOp::Ret { val: None }, MType::Void);
        let mut records = HashMap::new();
        records.insert(g, record(vec![cond.0]));
        assert_eq!(guard_exits_transfer(&f, &records), None);
    }

    /// A parameter is available in every block, so a record naming one passes
    /// wherever the guard sits.
    #[test]
    fn a_record_of_a_parameter_passes() {
        let mut f = MFunction::new(MType::I64);
        f.params.push((MValueId(1000), MType::I64));
        let e = f.entry;
        let (g, _) = guard(&mut f, e);
        f.add_inst(e, MOp::Ret { val: None }, MType::Void);
        let mut records = HashMap::new();
        records.insert(g, record(vec![1000]));
        assert_eq!(guard_exits_transfer(&f, &records), None);
    }

    /// A function with no guard has nothing to transfer, so it is never
    /// refused — the pass is a no-op on the kernels.
    #[test]
    fn a_function_without_guards_passes() {
        let mut f = MFunction::new(MType::I64);
        let e = f.entry;
        f.add_inst(e, MOp::Ret { val: None }, MType::Void);
        assert_eq!(guard_exits_transfer(&f, &HashMap::new()), None);
    }
}

// ---------------------------------------------------------------------------
// Metal observability ledger (audit TOP_20 rank 17)
//
// The Metal path used to be a black box: a function either ran natively or it
// did not, and nothing said which, why, or what the native code actually did.
// This ledger answers all three, and it is *diagnostic only* — it never
// decides admission, never changes a verdict, and no decision reads it.
//
// The gate is `JX_METAL_LEDGER`. It is resolved exactly once, through a
// `OnceLock`, and every recording site starts with a relaxed load of the
// answer, so a process that never asks for the ledger pays one atomic load per
// event: no lock, no allocation, no format, no write. That is what makes
// "off" free — the default run is the run it always was.
//
// Direct runs only. The test262 harness sets no such variable, so a gated run
// and an ungated one are indistinguishable to it.
// ---------------------------------------------------------------------------

/// Environment variable that turns the Metal observability ledger on.
///
/// Any non-empty value other than `"0"` enables it. The summary is written to
/// stderr when the dispatcher that owns the native images is dropped — for the
/// CLI, the end of the run.
pub const METAL_LEDGER_ENV: &str = "JX_METAL_LEDGER";

/// One function's row in the Metal ledger.
///
/// Every counter is cumulative over the process: a function called a thousand
/// times shows a thousand entries, not just the last one.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MetalLedgerRow {
    /// The function this row describes.
    pub func_id: u32,
    /// Whether a native variant is currently installed for it.
    pub admitted: bool,
    /// Why the most recent admission attempt was refused, when it was.
    pub decline_reason: Option<String>,
    /// Calls that reached generated code.
    pub native_entries: u64,
    /// Traps and refused transfers that left generated code early.
    pub side_exits: u64,
    /// Calls generated code made into a runtime-helper shim.
    pub helper_calls: u64,
    /// Total time spent inside generated code, in nanoseconds.
    pub native_ns: u64,
    /// Bytes of generated code installed for this function.
    ///
    /// Populated by the path that installs into this dispatcher's own cache:
    /// [`Self::compile_via_llvm`] records the linked image, and a unit loaded
    /// from the artifact cache records the bytes read. The Cranelift installer
    /// (`backend::cranelift::compile_via_cranelift`) installs into a private
    /// cache of its own and reports no size, so a Cranelift row reads `0`
    /// here — a known gap, not a zero-length image.
    pub code_bytes: u64,
    /// Lookups answered from a cache (in-memory, dispatch table, or artifact).
    pub cache_hits: u64,
    /// Lookups that had to compile, or found nothing usable.
    pub cache_misses: u64,
    /// Compiled units a corpus plan declined to ship to the artifact cache.
    ///
    /// Shipping is a build decision, not an admission one: a skipped unit is
    /// installed, registered and running natively in this process, so this
    /// counter never touches `admitted` and never erases a decline reason.
    /// It answers a different question — "which native builds did this build
    /// choose not to pay for?" — and the answer is a cost, never a fault.
    pub ship_skipped: u64,
    /// Why the most recent ship was skipped, when one was.
    pub ship_skip_reason: Option<String>,
}

/// Process-wide ledger state: the realized backend plus one row per function.
#[derive(Default)]
struct MetalLedgerState {
    /// The backend fresh compilation actually used, as a trace label.
    backend: String,
    /// Rows keyed by func_id, so the summary order is deterministic.
    rows: BTreeMap<u32, MetalLedgerRow>,
}

/// The ledger itself. A plain `Mutex` in a `static`: nothing is allocated on
/// the hot path, and poisoning is recovered from rather than propagated,
/// because a panicked diagnostic must not take the engine with it.
static METAL_LEDGER: std::sync::Mutex<MetalLedgerState> = std::sync::Mutex::new(MetalLedgerState {
    backend: String::new(),
    rows: BTreeMap::new(),
});

/// The gate, resolved on first use and thereafter a single relaxed load.
static METAL_LEDGER_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

thread_local! {
    /// The func_id whose generated code is running on this thread right now.
    ///
    /// A trap or a helper shim is reached *from inside* generated code, so the
    /// only channel that can name the function is the one the caller published
    /// around the call. `None` outside a native call, so an event nothing
    /// attributes is not charged to function 0.
    static CURRENT_NATIVE_FUNC: std::cell::Cell<Option<u32>> = std::cell::Cell::new(None);
}

/// Whether the Metal ledger is on for this process.
///
/// Reads the environment once. Every recording site calls this first, which is
/// what makes the disabled path free.
#[inline]
pub fn metal_ledger_enabled() -> bool {
    *METAL_LEDGER_ON.get_or_init(|| {
        std::env::var_os(METAL_LEDGER_ENV)
            .map(|value| !value.is_empty() && value != "0")
            .unwrap_or(false)
    })
}

/// Lock the ledger, recovering from a poisoned mutex rather than panicking.
fn metal_ledger_lock() -> std::sync::MutexGuard<'static, MetalLedgerState> {
    METAL_LEDGER
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Collapse a reason's whitespace so a multi-line diagnostic cannot forge an
/// extra ledger line.
fn ledger_sanitize(reason: &str) -> String {
    let mut out = String::with_capacity(reason.len());
    for word in reason.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

/// The trace label for a backend — the one traces and the ledger both print.
///
/// This is the *realized* backend, never a default: a run Cranelift compiled
/// says `cranelift`. A trace that says `llvm21-metal` while Cranelift generated
/// the code is exactly the mislabel this function exists to prevent.
pub fn backend_label(backend: NativeBackend) -> &'static str {
    match backend {
        NativeBackend::Llvm => "llvm21-metal",
        #[cfg(feature = "cranelift-backend")]
        NativeBackend::Cranelift => "cranelift",
    }
}

/// Record which backend this process's fresh compilation actually uses.
pub fn metal_ledger_set_backend(label: &str) {
    if !metal_ledger_enabled() {
        return;
    }
    metal_ledger_lock().backend = label.to_string();
}

/// Record that `func_id` now has a native variant, `code_bytes` of it.
///
/// A zero `code_bytes` (a unit served from memory or from the dispatch table,
/// whose size this process never measured) leaves any previously recorded size
/// alone rather than erasing it.
pub fn metal_ledger_admit(func_id: u32, code_bytes: u64) {
    if !metal_ledger_enabled() {
        return;
    }
    let mut state = metal_ledger_lock();
    let row = state.rows.entry(func_id).or_default();
    row.func_id = func_id;
    row.admitted = true;
    row.decline_reason = None;
    if code_bytes > 0 {
        row.code_bytes = code_bytes;
    }
}

/// Record that `func_id` was refused, and why.
pub fn metal_ledger_decline(func_id: u32, reason: &str) {
    if !metal_ledger_enabled() {
        return;
    }
    let mut state = metal_ledger_lock();
    let row = state.rows.entry(func_id).or_default();
    row.func_id = func_id;
    row.admitted = false;
    row.decline_reason = Some(ledger_sanitize(reason));
}

/// Record that `func_id`'s compiled unit was not shipped to the artifact
/// cache, and why.
///
/// Deliberately *not* a decline: the unit is admitted, installed and running.
/// A corpus plan that skips it is saying the artifact does not need to pay
/// for a second copy of code this process already executes, which is a cost
/// decision about shipping and says nothing about whether the native path
/// works. Recording it as a refusal would make the ledger claim a function
/// has no native variant when it demonstrably does.
pub fn metal_ledger_ship_skip(func_id: u32, reason: &str) {
    if !metal_ledger_enabled() {
        return;
    }
    let mut state = metal_ledger_lock();
    let row = state.rows.entry(func_id).or_default();
    row.func_id = func_id;
    row.ship_skipped += 1;
    row.ship_skip_reason = Some(ledger_sanitize(reason));
}

/// Record one call that reached generated code.
pub fn metal_ledger_entry(func_id: u32) {
    if !metal_ledger_enabled() {
        return;
    }
    metal_ledger_lock().rows.entry(func_id).or_default().native_entries += 1;
}

/// Record one trap or refused transfer that left generated code early.
pub fn metal_ledger_exit(func_id: u32) {
    if !metal_ledger_enabled() {
        return;
    }
    metal_ledger_lock().rows.entry(func_id).or_default().side_exits += 1;
}

/// Record one call generated code made into a runtime-helper shim.
pub fn metal_ledger_helper(func_id: u32) {
    if !metal_ledger_enabled() {
        return;
    }
    metal_ledger_lock().rows.entry(func_id).or_default().helper_calls += 1;
}

/// Record time spent inside generated code.
pub fn metal_ledger_native_ns(func_id: u32, ns: u64) {
    if !metal_ledger_enabled() {
        return;
    }
    metal_ledger_lock().rows.entry(func_id).or_default().native_ns += ns;
}

/// Record the outcome of one cache lookup for `func_id`.
pub fn metal_ledger_cache(func_id: u32, hit: bool) {
    if !metal_ledger_enabled() {
        return;
    }
    let mut state = metal_ledger_lock();
    let row = state.rows.entry(func_id).or_default();
    if hit {
        row.cache_hits += 1;
    } else {
        row.cache_misses += 1;
    }
}

/// Publish the function whose generated code is running on this thread.
fn publish_current_native_func(func_id: Option<u32>) {
    CURRENT_NATIVE_FUNC.with(|slot| slot.set(func_id));
}

/// The function whose generated code is running on this thread, if any.
fn current_native_func() -> Option<u32> {
    CURRENT_NATIVE_FUNC.with(|slot| slot.get())
}

/// Count one call from generated code into a runtime-helper shim.
#[inline]
fn ledger_helper_call() {
    if let Some(func_id) = current_native_func() {
        metal_ledger_helper(func_id);
    }
}

/// Render the ledger summary as its exact output lines.
///
/// Pure — no clock, no environment, no lock — so the format can be pinned by a
/// test without a process. `metal_ledger_dump` is the only caller that decides
/// whether the lines are written at all.
fn ledger_summary_lines(backend: &str, rows: &[MetalLedgerRow]) -> Vec<String> {
    let mut admitted = 0u64;
    let mut declined = 0u64;
    let mut totals = MetalLedgerRow::default();
    for row in rows {
        if row.admitted {
            admitted += 1;
        } else {
            declined += 1;
        }
        totals.native_entries += row.native_entries;
        totals.side_exits += row.side_exits;
        totals.helper_calls += row.helper_calls;
        totals.native_ns += row.native_ns;
        totals.code_bytes += row.code_bytes;
        totals.cache_hits += row.cache_hits;
        totals.cache_misses += row.cache_misses;
        totals.ship_skipped += row.ship_skipped;
    }
    let mut lines = Vec::with_capacity(rows.len() * 2 + 3);
    lines.push(format!(
        "JX-METAL-LEDGER: begin backend={} functions={}",
        backend,
        rows.len()
    ));
    for row in rows {
        lines.push(format!(
            "JX-METAL-LEDGER: func={} admitted={} entries={} exits={} helpers={} \
             native_ns={} code_bytes={} cache_hits={} cache_misses={}",
            row.func_id,
            if row.admitted { "yes" } else { "no" },
            row.native_entries,
            row.side_exits,
            row.helper_calls,
            row.native_ns,
            row.code_bytes,
            row.cache_hits,
            row.cache_misses,
        ));
        if let Some(reason) = &row.decline_reason {
            lines.push(format!(
                "JX-METAL-LEDGER: func={} decline={}",
                row.func_id, reason
            ));
        }
        // A skipped ship is a separate fact from a refusal, so it gets its
        // own line rather than overloading `decline=`. Nothing is printed
        // when nothing was skipped, so a run that ships every unit has
        // exactly the summary it always had.
        if row.ship_skipped > 0 {
            lines.push(format!(
                "JX-METAL-LEDGER: func={} ship_skip={} ship_skip_reason={}",
                row.func_id,
                row.ship_skipped,
                row.ship_skip_reason.as_deref().unwrap_or("unknown")
            ));
        }
    }
    lines.push(format!(
        "JX-METAL-LEDGER: totals functions={} admitted={} declined={} entries={} exits={} \
         helpers={} native_ns={} code_bytes={} cache_hits={} cache_misses={} ship_skipped={}",
        rows.len(),
        admitted,
        declined,
        totals.native_entries,
        totals.side_exits,
        totals.helper_calls,
        totals.native_ns,
        totals.code_bytes,
        totals.cache_hits,
        totals.cache_misses,
        totals.ship_skipped,
    ));
    lines.push("JX-METAL-LEDGER: end".to_string());
    lines
}

/// Write the ledger summary to stderr and clear the rows.
///
/// Called when the dispatcher that owns the native images is dropped. Taking
/// the rows rather than borrowing them means a second dispatcher in the same
/// process prints only what it added, so the summary is never duplicated and
/// never stale. Returns whether anything was written.
///
/// The write goes through a locked `Stderr` with every error dropped: a
/// diagnostic must never turn a finished run into a panic.
pub fn metal_ledger_dump() -> bool {
    if !metal_ledger_enabled() {
        return false;
    }
    let mut state = metal_ledger_lock();
    if state.rows.is_empty() {
        return false;
    }
    let backend = if state.backend.is_empty() {
        "unknown".to_string()
    } else {
        state.backend.clone()
    };
    let rows: Vec<MetalLedgerRow> = state.rows.values().cloned().collect();
    let mut err = std::io::stderr().lock();
    for line in ledger_summary_lines(&backend, &rows) {
        let _ = writeln!(err, "{line}");
    }
    state.rows.clear();
    true
}

/// One Metal-compiled unit waiting to be recorded in the per-unit artifact
/// cache.
///
/// The bytes are not carried here: `install_native_variant` already wrote
/// them, content-addressed, under the cache's own `native/` directory, and
/// that file is the copy the cache authenticates on every later read. A
/// pending unit therefore names the unit (`func_id`, `variant_hash`,
/// `code_size`) plus the small facts a [`CachedVariant`] record needs, and
/// the write path reads the code back from the cache rather than keeping a
/// second copy of every compiled image resident for the life of the process.
pub struct PendingNativeUnit {
    /// The function this unit is a build of.
    pub func_id: u32,
    /// Hash of the installed image — the cache's content address for it.
    pub variant_hash: [u8; 32],
    /// Bytes of installed code, measured before the image moved.
    pub code_size: usize,
    /// Stack maps and unwind info, exactly as installed.
    pub metadata: Vec<u8>,
    /// The bytecode this unit was compiled from, when the view knows it.
    pub bytecode_hash: [u8; 32],
    /// Interprocedural summaries the unit was compiled against.
    pub summary_hashes: Vec<[u8; 32]>,
    /// What the image claims about its target.
    pub target_features: TargetFeatures,
    /// The ABI the image was built against — this host's, because this
    /// process built it for this host.
    pub abi_fingerprint: [u8; 32],
}

/// What one unit-cache write pass did.
///
/// The counts are the evidence for the narrowing: `written + skipped` is the
/// number of units the pass was given, so nothing is dropped silently, and
/// `bytes_written` is the code the corpus plan actually committed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UnitCacheFlush {
    /// Units recorded in the cache by this pass.
    pub written: usize,
    /// Units the corpus plan declined to ship, each with its reason recorded.
    pub skipped: usize,
    /// Code bytes this pass committed to the cache.
    pub bytes_written: u64,
    /// Code bytes the plan declined to ship.
    pub bytes_skipped: u64,
    /// The code-size budget the plan ran under, when a profile was in force.
    pub selection_budget_bytes: Option<usize>,
}

/// Whether a corpus profile is in force for this process.
///
/// Read live rather than cached once: a build that names a profile after this
/// dispatcher was created must still be narrowed by it, and a run that clears
/// the variable must get the unnarrowed behaviour back. An empty value means
/// unset, exactly as [`selection_from_env`] reads it, so `JX_SELECTION_PROFILE=`
/// in a makefile is the default rather than a refusal.
fn selection_profile_requested() -> bool {
    std::env::var_os(SELECTION_PROFILE_ENV)
        .map(|value| !value.is_empty())
        .unwrap_or(false)
}

/// JX-Metal Native Dispatcher.
///
/// Executes native code and manages the artifact cache with profile-guided
/// variant selection.
/// The standalone Metal harness has no JX-VM instance to lease from.
/// Its heap is intentionally confined to standalone native kernels. VM
/// transfers NEVER enter this owner; see F38 NativeVmHeapLease.
#[derive(Default)]
struct NativeStandaloneHost {
    heap: Option<NativeHeap>,
}

pub struct MetalDispatcher {
    pub native_dispatch: NativeDispatchTable,
    pub artifact_cache: Arc<Mutex<ArtifactCache>>,
    pub profile_selector: ProfileGuidedSelector,
    /// Per-function native function cache (func_id -> NativeFunction)
    native_functions: HashMap<u32, NativeFunction>,
    /// PC-SSA views registered for native compilation (func_id -> view).
    /// A native backend lowers these; without a registered view there
    /// is nothing to compile and the dispatcher falls back to bytecode.
    pcssa_views: HashMap<u32, PcssaFunctionView>,
    /// Which code generator fresh compilation uses.
    ///
    /// Defaults to [`NativeBackend::Llvm`]: adding Cranelift must not change
    /// the behaviour of any existing artifact or caller. The choice is made
    /// once, here, and every later step (variant hashing, compilation,
    /// installation) honours it — it is never re-decided per function.
    backend: NativeBackend,
    /// What this process can execute: architecture, target triple, host CPU
    /// features, the runtime ABI fingerprint, and the backend above.
    ///
    /// Every native unit this dispatcher installs — from the artifact cache,
    /// from a package, or freshly compiled — is checked against these
    /// capabilities first. A variant built for a machine this is not is
    /// refused with a reason rather than mapped and hoped to work: the
    /// function then runs on JX-VM bytecode, which is always correct.
    host: HostCapabilities,
    /// Compilation budget for adaptive recompilation (milliseconds)
    recompilation_budget_ms: u64,
    /// Time spent on recompilation in current window (milliseconds)
    recompilation_time_ms: u64,
    /// The heap native object code allocates into.
    ///
    /// The object/root shims resolve their handles against the scope entered
    /// around a native call, and that scope owns exactly one heap — so the
    /// dispatcher owns it. It is created on first use rather than in `new`:
    /// a dispatcher that only ever runs scalar kernels pays nothing for it.
    /// Every root the scope issues is released when the scope ends, so
    /// nothing allocated natively outlives the call that allocated it.
    standalone: NativeStandaloneHost,
    /// func_ids whose admitted shapes are already in the standalone heap layout
    /// table. The derivation is a pure function of the registered view, so it
    /// runs once per function instead of on every call.
    shapes_registered: HashSet<u32>,
    /// func_ids whose compiled image may hand a runtime-shim decline to the
    /// JX-VM (BASELINE F1 / contract C1), with the frame size the synthesized
    /// entry-resume record declares.
    ///
    /// Populated only by [`Self::compile_via_llvm`], from the machine image it
    /// just built. A function loaded from the artifact cache, inserted by a
    /// foreign caller, or compiled by another backend has no entry here — so a
    /// trap in it keeps the generic report-and-exit rather than reaching for a
    /// transfer nobody proved was sound. The map cannot live on
    /// [`NativeFunction`]: that type is constructed in several read-only
    /// call sites, and a field they do not set would be a silent lie.
    c1_handoff: HashMap<u32, C1Handoff>,
    /// Units this dispatcher compiled that are not yet recorded in the
    /// per-unit artifact cache.
    ///
    /// Queuing is free of I/O and of decisions: a compiled unit is installed
    /// and runs natively whether or not it is ever written here, so the
    /// default run is unchanged by this buffer existing. What the buffer
    /// buys is a *batch*: the corpus plan ranks the pending units against
    /// each other and against one code-size budget, which is the only way
    /// "narrowed by the corpus plan within budget" can mean anything.
    pending_units: Vec<PendingNativeUnit>,
    /// Code bytes this dispatcher has already committed to the cache, so the
    /// budget a later plan runs under is the budget that is left.
    shipped_code_bytes: u64,
}

impl Drop for MetalDispatcher {
    /// Print the Metal ledger, if it is on.
    ///
    /// Teardown is the one moment every path shares: a run that admitted a
    /// unit, a run that declined one, and a run that trapped all end here, so
    /// the summary cannot be skipped by an early return. `dump` takes the
    /// rows, so a process that builds more than one dispatcher prints each
    /// one's contribution exactly once.
    fn drop(&mut self) {
        metal_ledger_dump();
    }
}

    /// One shape's native layout, recovered from a registered view.
struct NativeShapeEvidence {
    shape_id: u32,
    /// Slot index → `Some(is_gc_ref)` once an access pinned the kind.
    /// `None` is a hole: the shape is not describable yet.
    slots: Vec<Option<bool>>,
}

/// Recover every native object shape a view allocates, with its per-slot GC
/// mask, from the view's own instructions.
///
/// The evidence is the lowering's, not a re-derivation: `AllocObject` carries
/// the shape id and field count as constants, and each root-slot access
/// carries its slot index as a constant and names the object it operates on.
/// A scalar access (`ReadRootSlot`, `StoreRootScalar`) pins its slot
/// non-reference; a reference access (`LoadRootReference`,
/// `StoreRootReference`) pins it reference. The two families are disjoint by
/// construction — the shims reject a scalar store into a reference slot and
/// vice versa — so a conflict means the view is malformed and the shape is
/// refused rather than registered from a guess.
///
/// A shape whose slots are not *all* pinned is refused too: an unpinned slot
/// would be registered with an arbitrary mask, and the first access to it
/// would then either trap or, worse, store a pointer the collector does not
/// trace. Admission's must-initialization proof already requires every field
/// of an admitted private object to be stored, so a complete view always
/// pins every slot; a hole means the view and the proof disagree.
fn derive_native_shapes(view: &PcssaFunctionView) -> Result<Vec<NativeShapeEvidence>, String> {
    let mut shapes: BTreeMap<u32, NativeShapeEvidence> = BTreeMap::new();
    // InstId of an `AllocObject` → the shape id it allocated.
    let mut allocs: HashMap<InstId, u32> = HashMap::new();

    let const_word = |v: ValueId| -> Option<i64> {
        let ValueDefinition::Constant(cid) = *view.value_defs.get(&v)? else {
            return None;
        };
        match view.constants.get(&cid)?.1 {
            ConstImm::Int(i) => Some(i),
            _ => None,
        }
    };

    for inst in view.insts.values() {
        let PcssaOp::HelperCall { helper, args, .. } = &inst.op else {
            continue;
        };
        let Some(id) = runtime_helper_from_dispatch_id(*helper) else {
            continue;
        };
        let (shape_id, count, slot, is_ref) = match id {
            RuntimeHelper::AllocObject => {
                let (Some(shape), Some(count)) = (
                    args.first().and_then(|&a| const_word(a)),
                    args.get(1).and_then(|&a| const_word(a)),
                ) else {
                    // A non-constant shape id or field count is not something
                    // this derivation can describe.
                    return Err(format!(
                        "native AllocObject at {:?} does not pin its shape id and field count as constants; falling back to JX-VM bytecode",
                        inst.id
                    ));
                };
                let count = usize::try_from(count).map_err(|_| {
                    "native AllocObject field count is negative".to_string()
                })?;
                let shape_id = u32::try_from(shape)
                    .map_err(|_| "native shape id is negative".to_string())?;
                allocs.insert(inst.id, shape_id);
                (shape_id, count, None, false)
            }
            RuntimeHelper::ReadRootSlot
            | RuntimeHelper::LoadRootReference
            | RuntimeHelper::StoreRootScalar
            | RuntimeHelper::StoreRootReference => {
                let is_ref = matches!(
                    id,
                    RuntimeHelper::LoadRootReference | RuntimeHelper::StoreRootReference
                );
                let (Some(obj), Some(slot)) = (
                    args.first().and_then(|&a| defining_inst(view, a)),
                    args.get(1).and_then(|&a| const_word(a)),
                ) else {
                    continue;
                };
                let Some(&shape_id) = allocs.get(&obj) else {
                    continue;
                };
                let slot = usize::try_from(slot)
                    .map_err(|_| "native slot index is negative".to_string())?;
                (shape_id, 0, Some(slot), is_ref)
            }
            _ => continue,
        };

        let entry = shapes.entry(shape_id).or_insert_with(|| NativeShapeEvidence {
            shape_id,
            slots: vec![None; count],
        });
        if let Some(slot) = slot {
            if slot >= entry.slots.len() {
                return Err(format!(
                    "native slot index {slot} is outside shape {shape_id}'s {} fields; falling back to JX-VM bytecode",
                    entry.slots.len()
                ));
            }
            match entry.slots[slot] {
                Some(prev) if prev != is_ref => {
                    return Err(format!(
                        "native shape {shape_id} slot {slot} is accessed as both a scalar and a reference; falling back to JX-VM bytecode"
                    ));
                }
                _ => entry.slots[slot] = Some(is_ref),
            }
        }
    }

    for shape in shapes.values() {
        if let Some(hole) = shape.slots.iter().position(|s| s.is_none()) {
            return Err(format!(
                "native shape {} slot {hole} is never stored, so its GC mask cannot be derived; falling back to JX-VM bytecode",
                shape.shape_id
            ));
        }
    }
    Ok(shapes.into_values().collect())
}

/// F38 executable scalar-only vertical slice. The native allocation is
/// *provably unobservable*: exactly one ordinary object is allocated, every
/// use is a fixed own-data scalar store/read, all reads follow their writes,
/// and the only externally visible result is the read scalar. There are no
/// callbacks, exits, aliases, phi nodes, or reference slots in this contract.
///
/// This is NOT semantic ObjectRef adoption. A returned or escaping object,
/// mixed-field/guarded program, or any unproven dataflow still declines.
/// Keeping the proof narrower than the code generator is intentional.
// Without LLVM there is no private-scalar native-object admission at all.
// The guarded fallback is a compile-time refusal, never a fake JS object.
#[cfg(not(feature = "llvm-backend"))]
fn proves_private_scalar_native_object(_view: &PcssaFunctionView) -> bool { false }

#[cfg(feature = "llvm-backend")]
fn proves_private_scalar_native_object(view: &PcssaFunctionView) -> bool {
    use crate::backend::mssa::MType;
    use crate::ir::pcssa::block::Terminator;
    use std::collections::BTreeSet;
    if !view.params.is_empty() || !view.phis.is_empty() || !view.edges.is_empty()
        || view.blocks.len()!=1 || view.terminators.len()!=1
        || view.ret_ty!=MType::F64
    { return false; }
    let Some(instructions)=view.blocks.get(&view.entry) else {return false};
    if instructions.len()!=view.insts.len() {return false;}
    let Some(Terminator::Return {value:Some(returned)}) = view.terminators.get(&view.entry)
        else { return false; };
    let const_slot = |v: ValueId| -> Option<i64> {
        let ValueDefinition::Constant(cid)=*view.value_defs.get(&v)? else {return None};
        match view.constants.get(&cid)?.1 {ConstImm::Int(i) if i>=0=>Some(i),_=>None}
    };
    let mut allocated=None;
    let mut written=BTreeSet::new();
    let mut reads=BTreeSet::new();
    for inst_id in instructions {
        let Some(inst)=view.insts.get(inst_id) else {return false};
        match &inst.op {
            PcssaOp::HelperCall {helper,args,..} => match runtime_helper_from_dispatch_id(*helper) {
                Some(RuntimeHelper::AllocObject) if allocated.is_none() && args.len()==2 => {
                    allocated=Some(*inst_id);
                }
                Some(RuntimeHelper::StoreRootScalar) if args.len()==3 => {
                    if defining_inst(view,args[0])!=allocated || allocated.is_none() {return false;}
                    let Some(slot)=const_slot(args[1]) else {return false};
                    // A root token may never masquerade as a scalar payload.
                    if defining_inst(view,args[2])==allocated {return false;}
                    let Some(source)=view.value_defs.get(&args[2]) else {return false};
                    match *source {
                        ValueDefinition::Constant(cid) if matches!(view.constants.get(&cid),Some((MType::I64,_))) => {},
                        ValueDefinition::Instruction(i) if view.insts.get(&i).is_some_and(|d|matches!(&d.op,
                            PcssaOp::Convert {from:MType::F64,to:MType::I64,..})) => {},
                        _=>return false,
                    }
                    written.insert(slot);
                }
                Some(RuntimeHelper::ReadRootSlot) if args.len()==2 && inst.ty==MType::F64 => {
                    if defining_inst(view,args[0])!=allocated || allocated.is_none(){return false;}
                    let Some(slot)=const_slot(args[1]) else {return false};
                    if !written.contains(&slot){return false;}
                    reads.insert(*inst_id);
                }
                _=>return false,
            },
            PcssaOp::Convert {from:MType::F64,to:MType::I64,val,..} => {
                // Only immutable numeric constants may feed a raw slot
                // initializer. Other conversions might observe JS state.
                let Some(ValueDefinition::Constant(cid))=view.value_defs.get(val) else {return false};
                if !matches!(view.constants.get(cid),Some((MType::F64,_))) {return false;}
            }
            _=>return false,
        }
    }
    allocated.is_some() && !reads.is_empty() && defining_inst(view,*returned)
        .is_some_and(|id| reads.contains(&id))
}

/// The instruction that defines `v`, when `v` is an ordinary instruction
/// result. Constants, parameters, φ-nodes and entry definitions have no
/// single defining instruction, so they answer `None` — an object handle
/// that is not an allocation result is not one this derivation tracks.
fn defining_inst(view: &PcssaFunctionView, v: ValueId) -> Option<InstId> {
    match *view.value_defs.get(&v)? {
        ValueDefinition::Instruction(i) => Some(i),
        _ => None,
    }
}

/// [`derive_native_shapes`] over one lowered machine function.
///
/// The machine form is the authoritative one: it is what the backends
/// actually emit, so a shape recovered here is a shape the emitted code
/// really allocates. It is also the only form that sees a *whole image* —
/// `MFunction::companions` carries every other admitted function of the
/// same unit, and an object program's entry function is usually a thin
/// caller whose object code lives in a companion.
///
/// Ordinary instructions keep their numeric identity in the lowering
/// (`MInstId(i)` defines `MValueId(i)`), so an allocation's result value
/// addresses its own instruction directly, and a constant operand addresses
/// its `Const` instruction.
fn derive_native_shapes_from_mssa(f: &MFunction) -> Result<Vec<NativeShapeEvidence>, String> {
    let mut shapes: BTreeMap<u32, NativeShapeEvidence> = BTreeMap::new();
    let mut allocs: HashMap<MInstId, u32> = HashMap::new();

    let const_int = |v: MValueId| -> Option<i64> {
        match &f.insts.get(&MInstId(v.0))?.op {
            MOp::Const { imm: ConstImm::Int(i), .. } => Some(*i),
            _ => None,
        }
    };

    for inst in f.insts.values() {
        let MOp::HelperCall { helper, args, .. } = &inst.op else {
            continue;
        };
        let Some(id) = runtime_helper_from_dispatch_id(*helper) else {
            continue;
        };
        let (shape_id, count, slot, is_ref) = match id {
            RuntimeHelper::AllocObject => {
                let (Some(shape), Some(count)) = (
                    args.first().and_then(|&a| const_int(a)),
                    args.get(1).and_then(|&a| const_int(a)),
                ) else {
                    return Err(format!(
                        "native AllocObject in f{} does not pin its shape id and field count as constants; falling back to JX-VM bytecode",
                        f.entry.0
                    ));
                };
                let count = usize::try_from(count)
                    .map_err(|_| "native AllocObject field count is negative".to_string())?;
                let shape_id = u32::try_from(shape)
                    .map_err(|_| "native shape id is negative".to_string())?;
                allocs.insert(inst.id, shape_id);
                (shape_id, count, None, false)
            }
            RuntimeHelper::ReadRootSlot
            | RuntimeHelper::LoadRootReference
            | RuntimeHelper::StoreRootScalar
            | RuntimeHelper::StoreRootReference => {
                let is_ref = matches!(
                    id,
                    RuntimeHelper::LoadRootReference | RuntimeHelper::StoreRootReference
                );
                let (Some(obj), Some(slot)) = (
                    args.first().and_then(|&a| allocs.get(&MInstId(a.0)).copied()),
                    args.get(1).and_then(|&a| const_int(a)),
                ) else {
                    continue;
                };
                let slot = usize::try_from(slot)
                    .map_err(|_| "native slot index is negative".to_string())?;
                (obj, 0, Some(slot), is_ref)
            }
            _ => continue,
        };

        let entry = shapes.entry(shape_id).or_insert_with(|| NativeShapeEvidence {
            shape_id,
            slots: vec![None; count],
        });
        if let Some(slot) = slot {
            if slot >= entry.slots.len() {
                return Err(format!(
                    "native slot index {slot} is outside shape {shape_id}'s {} fields; falling back to JX-VM bytecode",
                    entry.slots.len()
                ));
            }
            match entry.slots[slot] {
                Some(prev) if prev != is_ref => {
                    return Err(format!(
                        "native shape {shape_id} slot {slot} is accessed as both a scalar and a reference; falling back to JX-VM bytecode"
                    ));
                }
                _ => entry.slots[slot] = Some(is_ref),
            }
        }
    }

    for shape in shapes.values() {
        if let Some(hole) = shape.slots.iter().position(|s| s.is_none()) {
            return Err(format!(
                "native shape {} slot {hole} is never stored, so its GC mask cannot be derived; falling back to JX-VM bytecode",
                shape.shape_id
            ));
        }
    }
    Ok(shapes.into_values().collect())
}

impl MetalDispatcher {
    /// Create a new Metal dispatcher.
    ///
    /// The backend is [`NativeBackend::Llvm`] unless `JX_BACKEND` names
    /// another one (see [`backend_from_flag`]). Reading the environment here
    /// — rather than at each call site — means a caller that never asks for a
    /// backend still gets a deterministic, single answer.
    pub fn new(cache: ArtifactCache, selector: ProfileGuidedSelector) -> Self {
        let backend = std::env::var("JX_BACKEND")
            .ok()
            .and_then(|v| backend_by_name(v.trim()))
            .unwrap_or_default();
        // The backend is part of the cache's admission world, so it is
        // recorded there before anything is looked up: a unit built by the
        // other backend is a world mismatch, never a hit. The ABI
        // fingerprint native code must be built against is the cache
        // world's — the one every unit this dispatcher admits was recorded
        // under. A cache that cannot be read is not a cache that can serve
        // a unit, so the fingerprint stays zeroed and every cached variant
        // is refused by the ABI check rather than installed blind.
        let mut cache = cache;
        cache.set_backend(backend.name());
        let abi_fingerprint = cache.current_world().abi_fingerprint;
        // The ledger names the backend this process actually realized, so a
        // summary never claims LLVM built a unit Cranelift built.
        metal_ledger_set_backend(backend_label(backend));
        MetalDispatcher {
            native_dispatch: NativeDispatchTable::new(),
            artifact_cache: Arc::new(Mutex::new(cache)),
            profile_selector: selector,
            native_functions: HashMap::new(),
            pcssa_views: HashMap::new(),
            backend,
            host: HostCapabilities::current(abi_fingerprint, backend.name()),
            recompilation_budget_ms: 100, // Default 100ms budget per window
            recompilation_time_ms: 0,
            standalone: NativeStandaloneHost::default(),
            shapes_registered: HashSet::new(),
            c1_handoff: HashMap::new(),
            pending_units: Vec::new(),
            shipped_code_bytes: 0,
        }
    }

    /// Create a new Metal dispatcher with an explicit backend.
    ///
    /// This is the constructor a `--backend=` flag should call: the name is
    /// resolved through [`backend_by_name`], so an unknown name is an error
    /// rather than a silent fallback to a backend the caller did not ask for.
    ///
    /// The choice moves *every* fact the backend is part of, not just the
    /// field the compile step reads: the host capabilities a cached unit is
    /// matched against, the cache's admission world, and the ledger's label
    /// all name the same backend (see [`Self::set_backend`]). Setting only
    /// `backend` would compile Cranelift code while matching it against an
    /// LLVM world — a unit recorded under one backend and served to the other.
    pub fn with_backend(
        cache: ArtifactCache,
        selector: ProfileGuidedSelector,
        backend: NativeBackend,
    ) -> Self {
        let mut dispatcher = Self::new(cache, selector);
        dispatcher.set_backend(backend);
        dispatcher
    }

    /// Create a new Metal dispatcher with custom recompilation budget.
    pub fn with_budget(cache: ArtifactCache, selector: ProfileGuidedSelector, budget_ms: u64) -> Self {
        let mut dispatcher = Self::new(cache, selector);
        dispatcher.recompilation_budget_ms = budget_ms;
        dispatcher
    }

    /// Which backend fresh compilation will use.
    pub fn backend(&self) -> NativeBackend {
        self.backend
    }

    /// Choose the backend for subsequent fresh compilations.
    ///
    /// Already-compiled functions are untouched: their installed entry points
    /// stay valid, and the in-memory cache keeps serving them. Only functions
    /// compiled after this call use the new backend.
    ///
    /// The host capabilities move with the choice, because the backend is
    /// part of what a variant must match: a unit recorded by Cranelift is
    /// never served to a caller that asked for LLVM, and vice versa. The
    /// cache's admission world moves too, so a unit recorded under the old
    /// backend is a world mismatch from here on — a clean miss, never a
    /// wrong answer. (The per-unit cache key already names the backend, so
    /// the two mechanisms are independent: either alone would separate the
    /// backends, and together a stale index cannot cross them.)
    pub fn set_backend(&mut self, backend: NativeBackend) {
        self.backend = backend;
        self.host.backend = backend.name().to_string();
        metal_ledger_set_backend(backend_label(backend));
        if let Ok(mut cache) = self.artifact_cache.lock() {
            cache.set_backend(backend.name());
        }
    }

    /// What this process can execute. Every native unit is checked against it
    /// before a page is mapped.
    pub fn host_capabilities(&self) -> &HostCapabilities {
        &self.host
    }

    /// The per-unit artifact-cache key for `func_id` on this host.
    ///
    /// The key names the architecture, target triple, backend and CPU
    /// feature set, so a unit built for another machine — or by another
    /// backend — is a clean miss rather than a wrong answer.
    pub fn native_variant_key(&self, func_id: u32) -> [u8; 32] {
        crate::artifact::selection::variant_cache_key(func_id, &self.host)
    }

    /// Execute a native function by func_id with the given arguments.
    ///
    /// Returns the result value or an error string. When the function has a
    /// C-ABI scalar signature (`abi_sig`) and the LLVM backend is compiled
    /// in, the installed entry point is called directly; otherwise the error
    /// names the fallback (JX-VM bytecode) and the caller executes there.
    pub fn execute_native(&mut self, func_id: u32, args: &[Value]) -> Result<Value, String> {
        // A VM-owned heap lease authorizes exactly ONE native dispatcher
        // entry. An attempted reentrant invocation may not borrow or mutate
        // the same canonical heap, even if it runs on the same thread.
        if VM_LEASE_SCOPE.with(|flag| flag.get())
            && !VM_NATIVE_ENTRY_TOKEN.with(|flag| flag.replace(false))
        {
            return Err("F38 nested native VM dispatch refused under exclusive heap lease".into());
        }
        // Get or compile the native function. If no native variant can be
        // produced, the error names the fallback (JX-VM bytecode) and the
        // caller executes the function there instead.
        let native_fn = self.get_or_compile(func_id)?;

        #[cfg(feature = "llvm-backend")]
        {
            if let Some(sig) = &native_fn.abi_sig {
                // The object/root shims decline without an active scope, so
                // the scope is entered here — around the call and nowhere
                // else. Its guard ends the scope on every path out of this
                // block, error returns included, and `end` releases every
                // root the scope issued: a native-produced object never
                // outlives the call that produced it.
                //
                // A scope that is already active on this thread is an error
                // rather than a nesting: a second scope would re-point the
                // heap live handles resolve against. The caller falls back to
                // JX-VM bytecode, which is always correct.
                // F38: an existing scope is permitted ONLY when entered by
                // execute_native_with_vm_transfer on the VM's canonical heap.
                // Standalone calls still own an independent standalone scope.
                let guard = if NativeRuntimeScope::scope_active() {
                    if !VM_LEASE_SCOPE.with(|flag| flag.get()) {
                        return Err("nested or foreign native scope refused; falling back to JX-VM bytecode".into());
                    }
                    None
                } else {
                    let heap = self.standalone.heap.get_or_insert_with(NativeHeap::new);
                    Some(NativeRuntimeScope::enter(heap).map_err(|e| {
                        format!(
                            "native runtime scope unavailable ({e}); falling back to JX-VM bytecode"
                        )
                    })?)
                };
                // C1: publish what a trap in this image may hand to the JX-VM
                // before the call, and clear it after. `None` for every unit
                // whose image was not proven effect-free up to its one helper
                // call, so a trap there keeps the generic report-and-exit.
                let handoff = self.c1_handoff.get(&native_fn.func_id).copied();
                publish_c1_handoff(handoff);
                // Ledger: the entry is recorded before the call so a trap that
                // never returns still shows the call that reached generated
                // code, and the timer is only started when the ledger is on —
                // `Instant::now` is not free, and a disabled ledger pays nothing.
                let ledger = metal_ledger_enabled();
                if ledger {
                    metal_ledger_entry(native_fn.func_id);
                    publish_current_native_func(Some(native_fn.func_id));
                }
                let started = if ledger {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                let out = call_native_c1(native_fn.entry_point, sig, args);
                if let Some(started) = started {
                    metal_ledger_native_ns(native_fn.func_id, started.elapsed().as_nanos() as u64);
                }
                if ledger {
                    publish_current_native_func(None);
                }
                publish_c1_handoff(None);
                drop(guard);
                return out;
            }
        }

        // No direct-call ABI (object signatures, JXValue marshalling, C1
        // callback-return protocol) — fall back to the bytecode path.
        Err(format!(
            "native entry point installed for func_id {} at {:#x} but no C-ABI scalar signature is available; falling back to JX-VM bytecode",
            native_fn.func_id, native_fn.entry_point
        ))
    }

    /// Register the PC-SSA view used to compile `func_id` natively.
    ///
    /// The LLVM backend lowers this view (PC-SSA → JX-MSSA → LLVM IR →
    /// object). Without a registered view, `get_or_compile` cannot compile
    /// and falls back to the JX-VM bytecode path.
    pub fn register_pcssa_view(&mut self, func_id: u32, view: PcssaFunctionView) {
        self.pcssa_views.insert(func_id, view);
    }

    /// Get the registered PC-SSA view for a function, if any.
    pub fn pcssa_view(&self, func_id: u32) -> Option<&PcssaFunctionView> {
        self.pcssa_views.get(&func_id)
    }

    /// Compile and run `func_id` natively with the JX-VM published as the
    /// transfer receiver.
    ///
    /// This is the production entry that ties the two halves of a native→VM
    /// transfer together. Inside this call:
    ///
    /// * the receiver is published, so [`compile_via_llvm`] can establish the
    ///   [`NativeExitIdentity`] it stamps into every record and the runtime
    ///   shim can validate that identity against the very same module and heap;
    /// * `resume_pc` is established, so a record names a PC the caller derived
    ///   from the bytecode rather than one the producer invented;
    /// * the emitted image's unresolved `jx_deopt_transfer` import resolves to
    ///   this process's shim, so an admitted function that reaches an exit it
    ///   cannot prove hands its continuation to the VM instead of trapping
    ///   into the generic runtime with its state discarded.
    ///
    /// The returned verdict is what the native frame returned. `Resumed` means
    /// the VM accepted and ran the continuation; `Declined` means the receiver
    /// refused the record and the native return value is **not** a JS result.
    /// A caller that ignores the verdict would be treating a declined transfer
    /// as a successful native call.
    pub fn execute_native_with_vm_transfer(
        &mut self,
        module: &crate::vm::bytecode::BytecodeModule,
        vm: &mut crate::vm::interpreter::Interpreter,
        view: &crate::backend::mssa::PcssaFunctionView,
        func_id: u32,
        args: &[crate::reference::interpreter::Value],
        resume_pc: u64,
    ) -> Result<(crate::reference::interpreter::Value, TransferVerdict), String> {
        self.register_pcssa_view(func_id, view.clone());
        set_native_exit_resume_pc(resume_pc);
        let value = with_native_exit_receiver(module, vm, |vm| {
            // Resolve/compile BEFORE taking an exclusive VM heap borrow.
            let _compiled = {
                let _vm_compile = VmCompileScopeFlag::enter()?;
                self.get_or_compile(func_id)?
            };

            // An object allocated via the native-shape raw-slot ABI does NOT
            // yet have a semantic VM ObjectRef. F38 must not return that as a
            // JS object or expose mismatched property/identity semantics.
            // Until the adoption/StateMap bridge is proven, native object
            // images fail closed; scalar variants may use the VM heap lease.
            let view = self.pcssa_views.get(&func_id)
                .ok_or("F38 VM admission requires a registered PC-SSA view")?;
            let mfunc = crate::backend::mssa::MssaBuilder::lower_function(view);
            let mut shapes = derive_native_shapes_from_mssa(&mfunc)?;
            for (_, companion) in &mfunc.companions {
                shapes.extend(derive_native_shapes_from_mssa(companion)?);
            }

            let mut lease = NativeVmHeapLease::new(&mut vm.heap);
            Self::register_native_shapes_into(lease.physical_heap(), &shapes)?;
            if !shapes.is_empty() {
                // The only non-adoption entry is a single private object with
                // an exclusively scalar result. Every other object image
                // still requires the full F38 semantic ObjectRef/F39 bridge.
                if !mfunc.companions.is_empty() || shapes.len()!=1
                    || shapes[0].slots.iter().any(|slot| *slot!=Some(false))
                    || !proves_private_scalar_native_object(view)
                {
                    return Err("F38 native objects require semantic ObjectRef adoption and checked return roots; VM fallback before entry".into());
                }
            }
            // The VM-owned physical collector, never the dispatcher standalone
            // heap, backs this native execution. No guest reentry while the
            // exclusive borrow is held (transfer shim refuses until F39
            // finalizes the roots and unwinds the native scope).
            let _scope_flag = VmLeaseScopeFlag::enter()?;
            let guard = NativeRuntimeScope::enter(lease.physical_heap())?;
            VM_NATIVE_ENTRY_TOKEN.with(|flag| flag.set(true));
            let result = self.execute_native(func_id, args);
            VM_NATIVE_ENTRY_TOKEN.with(|flag| flag.set(false));
            drop(guard);
            result
        })?;
        Ok((value, last_transfer_verdict()))
    }

    /// Deterministic variant hash for the default native variant of a
    /// function on this host (used for artifact-cache lookups).
    ///
    /// The key names everything that makes two builds of the same function
    /// different code: the architecture, the target triple, the backend and
    /// the CPU feature set. The backend is part of the key because the
    /// artifact-cache lookup in [`Self::get_or_compile`] runs *before* a
    /// backend is chosen, so without this a variant built by LLVM would be
    /// handed to a caller that asked for Cranelift — the flag would be
    /// silently ignored for any function whose variant was already cached.
    /// The CPU feature set is part of it so a unit built for an AVX2 host and
    /// a unit built for a baseline host are two units, not one: a lookup on
    /// the wrong machine is a miss, never a wrong answer.
    fn default_variant_hash(&self, func_id: u32) -> [u8; 32] {
        self.native_variant_key(func_id)
    }

    /// Get a native function, compiling it if necessary.
    ///
    /// Resolution order:
    /// 1. in-memory native function cache,
    /// 2. installed dispatch-table entry,
    /// 3. per-unit variant in the artifact cache (loaded + W^X-installed),
    /// 4. fresh compilation through the selected backend (requires that
    ///    backend's feature AND a registered PC-SSA view).
    ///
    /// If none of these produce a native variant, a clear error is returned
    /// and the caller falls back to JX-VM bytecode execution.
    ///
    /// The ledger wrapper is what records the outcome: one row per function,
    /// admitted or declined with the reason the fallback was named, plus the
    /// cache verdict. Wrapping rather than instrumenting each `return Err`
    /// means a decline added later is recorded too, without anyone remembering
    /// to add a call.
    pub fn get_or_compile(&mut self, func_id: u32) -> Result<NativeFunction, String> {
        let outcome = self.get_or_compile_inner(func_id);
        match &outcome {
            // A zero size never overwrites one that was already measured, so
            // this only fills a row the installing path left blank.
            Ok(_) => metal_ledger_admit(func_id, 0),
            Err(reason) => metal_ledger_decline(func_id, reason),
        }
        outcome
    }

    /// The resolution itself. See [`Self::get_or_compile`].
    fn get_or_compile_inner(&mut self, func_id: u32) -> Result<NativeFunction, String> {
        // 0. Shapes first. An admitted object unit allocates through the
        //    native heap, and the heap's layout table must already describe
        //    the shape the lowering pinned — with the same field count and the
        //    same per-slot GC mask — or the allocation declines at run time
        //    and the unit traps. This runs before every cache lookup so a
        //    variant served from the artifact cache is just as described as a
        //    freshly compiled one.
        self.ensure_native_shapes(func_id)?;

        // 1. In-memory cache.
        if let Some(native_fn) = self.native_functions.get(&func_id) {
            metal_ledger_cache(func_id, true);
            return Ok(native_fn.clone());
        }

        // 2. Already-installed dispatch entry.
        if let Some(ptr) = self.native_dispatch.get(func_id) {
            metal_ledger_cache(func_id, true);
            let native_fn = NativeFunction {
                func_id,
                variant_hash: self.default_variant_hash(func_id),
                entry_point: ptr as usize,
                frame_size: 0,
                unwind_info: None,
                target_features: default_target_features(),
                abi_sig: None,
            };
            self.native_functions.insert(func_id, native_fn.clone());
            return Ok(native_fn);
        }

        // 3. Artifact cache: per-unit native variant.
        //
        // The cache files a unit under the hash of its bytes, so the lookup
        // is "which unit recorded for this function can this host run?" —
        // not "is there a unit under this key?". A unit that is found but
        // cannot run here — a different ABI, a CPU feature this host lacks,
        // a backend this process does not run — is a miss, not a failure:
        // compilation continues from step 4 and produces a variant for
        // *this* host. The refusal is remembered so the final diagnostic can
        // name it instead of collapsing every reason into "no view
        // registered".
        let mut cached_refusal: Option<String> = None;
        let cached = {
            let cache = self
                .artifact_cache
                .lock()
                .map_err(|e| format!("Cache lock failed: {}", e))?;
            cache.find_unit_for_host(func_id, &self.host)
        };
        match cached {
            Ok(cached) => {
                let variant_hash = cached.variant_hash;
                match self.load_cached_variant(func_id, &variant_hash, &cached) {
                    Ok(native_fn) => {
                        metal_ledger_cache(func_id, true);
                        self.native_functions.insert(func_id, native_fn.clone());
                        return Ok(native_fn);
                    }
                    Err(refusal) => cached_refusal = Some(refusal),
                }
            }
            Err(refusal) => {
                // Nothing usable was recorded. A refusal is worth reporting
                // when it names a real mismatch; "no variants at all" is the
                // ordinary first-run case and says nothing the caller can act
                // on.
                if !matches!(
                    refusal,
                    crate::artifact::selection::VariantRejection::NoVariants
                ) {
                    cached_refusal = Some(refusal.to_string());
                }
            }
        }
        // Nothing above answered, so this lookup is a miss and step 4 has to
        // build a variant for this host. Exactly one verdict is recorded per
        // lookup, which is what makes the hit/miss pair add up.
        metal_ledger_cache(func_id, false);

        // 4. Fresh compilation, through whichever backend was selected.
        //
        // Everything that admits a unit — proof checking, guard emission and
        // the C4 machine-map coverage check — has already run by this point:
        // both backends consume the same verified JX-MSSA produced from the
        // same PC-SSA view, and each runs its own verifier *and* the shared C4
        // coverage check before emitting a single instruction. Selecting a
        // backend here therefore cannot weaken a proof check; it only chooses
        // the code generator.
        //
        // A backend that is not compiled in, or that has no registered view,
        // declines with a reason naming the JX-VM bytecode fallback.
        let view = self.pcssa_views.get(&func_id).cloned();
        let Some(view) = view else {
            // The diagnostic names every reason this function has no native
            // variant — a refused cached unit first, then the absent view —
            // and always names the fallback, so a caller can print it and run
            // bytecode without guessing which step failed.
            let detail = match &cached_refusal {
                Some(refusal) => format!("{refusal}; "),
                None => String::new(),
            };
            return Err(format!(
                "no native variant for func_id {func_id}: {detail}no PC-SSA view registered for native compilation; falling back to JX-VM bytecode"
            ));
        };
        let native_fn = match self.backend {
            NativeBackend::Llvm => {
                #[cfg(feature = "llvm-backend")]
                {
                    self.compile_via_llvm(func_id, &view)?
                }
                #[cfg(not(feature = "llvm-backend"))]
                {
                    let _ = view;
                    return Err(format!(
                        "no native variant for func_id {func_id}: LLVM backend not enabled (build with --features llvm-backend); falling back to JX-VM bytecode"
                    ));
                }
            }
            #[cfg(feature = "cranelift-backend")]
            NativeBackend::Cranelift => {
                #[cfg(feature = "cranelift-backend")]
                {
                    crate::backend::cranelift::compile_via_cranelift(func_id, &view)?
                }
                #[cfg(not(feature = "cranelift-backend"))]
                {
                    let _ = view;
                    return Err(format!(
                        "no native variant for func_id {func_id}: Cranelift backend not enabled (build with --features cranelift-backend); falling back to JX-VM bytecode"
                    ));
                }
            }
        };
        self.native_functions.insert(func_id, native_fn.clone());
        return Ok(native_fn);
    }

    /// Describe every shape the registered view allocates, in this
    /// dispatcher's own native heap.
    ///
    /// The lowering pins a shape id as a *constant* at each `AllocObject` and
    /// addresses fields by *constant* slot index at each root-slot access, so
    /// the whole native layout is recoverable from the view alone — no host
    /// registry, no second opinion, no guess. What is recovered here is
    /// exactly what the shims validate against at run time:
    /// [`NativeRuntimeScope::alloc_object`] declines unless the layout's field
    /// count and the collector's per-slot mask both match, and every slot
    /// access declines unless the layout's `is_gc_ref` for that index agrees
    /// with the access's own kind. A shape registered from anything other
    /// than this evidence would turn a sound unit into a trap.
    ///
    /// Declining is the failure mode. An incomplete derivation returns `Err`
    /// and the caller runs the function in JX-VM bytecode, which is always
    /// correct — the native path is an optimization, never a requirement.
    fn ensure_native_shapes(&mut self, func_id: u32) -> Result<(), String> {
        // VM-backed images register their masks/layouts only after obtaining
        // the canonical VM heap. Never poison the standalone shape cache
        // with a registration performed for another physical owner.
        if VM_COMPILE_SCOPE.with(|f| f.get()) || VM_LEASE_SCOPE.with(|f| f.get()) {
            return Ok(());
        }
        if self.shapes_registered.contains(&func_id) {
            return Ok(());
        }
        let Some(view) = self.pcssa_views.get(&func_id) else {
            // No view: nothing was admitted for native object execution, so
            // there is no shape to describe. Scalar units take this path.
            return Ok(());
        };
        let shapes = derive_native_shapes(view)?;
        self.register_native_shapes(&shapes)?;
        self.shapes_registered.insert(func_id);
        Ok(())
    }

    /// Install recovered shape descriptors in this dispatcher's native heap.
    ///
    /// Both derivations funnel through here, so the entry view's shapes and a
    /// companion's shapes are installed by exactly the same code and an
    /// already-installed shape is simply re-described identically.
    fn register_native_shapes(&mut self, shapes: &[NativeShapeEvidence]) -> Result<(), String> {
        // Fresh LLVM compilation may recover additional companion shapes.
        // For VM-backed native images, no private heap is even created:
        // all those descriptors are registered into the VM after compilation.
        if VM_COMPILE_SCOPE.with(|f| f.get()) || VM_LEASE_SCOPE.with(|f| f.get()) {
            return Ok(());
        }
        if shapes.is_empty() {
            return Ok(());
        }
        let heap = self.standalone.heap.get_or_insert_with(NativeHeap::new);
        Self::register_native_shapes_into(heap, shapes)
    }

    /// F38: same shape derivation and GC masks, but into the VM's actual
    /// physical heap. Shape IDs must be conflict-free and never alias the
    /// reserved semantic HeapObject payload descriptor.
    fn register_native_shapes_into(heap: &mut NativeHeap, shapes: &[NativeShapeEvidence]) -> Result<(), String> {
        for shape in shapes {
            // The collector reserves shape 0 and the ids at the top of the
            // u16 space, and both it and the layout table *assert* rather
            // than decline. A view naming a reserved id is therefore
            // rejected here, before any assertion can fire: the unit falls
            // back to bytecode instead of aborting the process.
            if shape.shape_id == 0
                || shape.shape_id >= u32::from(crate::gc::generational::INTERNAL_WEAKMAP_SHAPE_ID) - 1
            {
                return Err(format!(
                    "native shape id {} is reserved by the collector; falling back to JX-VM bytecode",
                    shape.shape_id
                ));
            }
            let id = u16::try_from(shape.shape_id).map_err(|_| {
                format!(
                    "native shape id {} exceeds the collector's u16 shape space",
                    shape.shape_id
                )
            })?;
            let fields: Vec<FieldLayout> = shape
                .slots
                .iter()
                .enumerate()
                .map(|(i, slot)| {
                    // Every slot is `Some` by the time we get here; the
                    // derivation refuses a shape with a hole.
                    let is_ref = slot.expect("shape derivation refuses incomplete masks");
                    FieldLayout::new_inline(format!("f{i}"), i, is_ref)
                })
                .collect();
            let mask: Vec<bool> = shape.slots.iter().map(|s| s.expect("complete mask")).collect();
            // Same order `Heap::define_shape` uses, with the lowerer's own
            // id instead of a freshly issued one: the collector's descriptor
            // first, then the layout table that names the slots.
            if let Some(existing) = heap.get_layout(LayoutShapeId(shape.shape_id)) {
                let same = existing.fields.len() == fields.len()
                    && existing.fields.iter().zip(fields.iter()).all(|(a,b)| {
                        a.name == b.name && a.is_gc_ref == b.is_gc_ref
                            && a.is_fixed_offset == b.is_fixed_offset
                    });
                if !same || heap.gc().native_shape_mask(id) != Some(mask.as_slice()) {
                    return Err(format!("F38 shape {} conflicts with the canonical physical heap layout", shape.shape_id));
                }
                continue;
            }
            if heap.gc().native_shape_mask(id).is_some() {
                return Err(format!("F38 native shape {} has a GC mask without a matching layout", shape.shape_id));
            }
            heap.gc_mut().register_native_shape(id, &mask);
            heap.layout_table_mut().get_or_create(LayoutShapeId(shape.shape_id), &fields);
        }
        Ok(())
    }

    /// Load a cached per-unit variant from disk and install it W^X.
    fn load_cached_variant(
        &mut self,
        func_id: u32,
        variant_hash: &[u8; 32],
        cached: &CachedVariant,
    ) -> Result<NativeFunction, String> {
        let code = std::fs::read(&cached.code_path)
            .map_err(|e| format!("failed to read cached native code for func_id {func_id}: {e}"))?;
        let variant = crate::artifact::format::NativeVariant {
            func_id,
            bytecode_hash: cached.bytecode_hash,
            summary_hashes: cached.summary_hashes.clone(),
            target_features: cached.target_features.clone(),
            abi_fingerprint: cached.abi_fingerprint,
            code,
            relocations: Vec::new(),
            stack_maps: Vec::new(),
            unwind_info: crate::artifact::format::UnwindInfo {
                func_id,
                frame_size: 0,
                spill_map: Default::default(),
                gc_ref_offsets: Vec::new(),
                continuation_links: Vec::new(),
            },
        };
        // A cached unit is input from outside this process: its recorded
        // `TargetFeatures` are a claim, not a fact. The claim is checked
        // against this host — ABI, architecture, backend, every required CPU
        // feature — before a single page is mapped, so a unit built for a
        // machine this is not is refused rather than installed and hoped to
        // work. The refusal names the function and the reason; the caller
        // either recompiles for this host or runs JX-VM bytecode.
        let cache = self.artifact_cache.lock().map_err(|e| format!("Cache lock failed: {}", e))?;
        let installed = crate::artifact::install::install_native_variant_checked(
            &variant,
            &cache,
            &self.native_dispatch,
            &self.host,
        )
        .map_err(|e| format!("cached native variant for func_id {func_id} was refused: {e}"))?;
        drop(cache);
        self.native_dispatch.register(func_id, installed.code_ptr);
        // The ledger records the size of the code that was actually read, so
        // "code_bytes" means generated bytes on disk, not a claim.
        metal_ledger_admit(func_id, variant.code.len() as u64);
        Ok(NativeFunction {
            func_id,
            variant_hash: *variant_hash,
            entry_point: installed.code_ptr as usize,
            frame_size: installed.unwind_info.frame_size as usize,
            unwind_info: None,
            target_features: cached.target_features.clone(),
            abi_sig: None,
        })
    }

    /// Compile a function natively through the LLVM backend:
    /// PC-SSA view → JX-MSSA → LLVM IR → optimization pipeline → object,
    /// then W^X-install the emitted code and register the entry point.
    ///
    /// NOTE (M3 vertical slice): the emitted bytes are the LLVM object for
    /// the function; raw `.text` extraction / linking into an executable
    /// image is the next step. `execute_native` still guards actual calls,
    /// so the registered entry point is never invoked before that lands.
    #[cfg(feature = "llvm-backend")]
    fn compile_via_llvm(&mut self, func_id: u32, view: &PcssaFunctionView) -> Result<NativeFunction, String> {
        use crate::backend::llvm::{LlvmBuilder, LlvmEmitter, LlvmPipeline, OptimizationLevel};
        use crate::backend::mssa::{ContKind, FuncId, MOp, MssaBuilder};
        use inkwell::context::Context;
        use inkwell::targets::TargetMachine;

        // PC-SSA → JX-MSSA.
        let mut mfunc = MssaBuilder::lower_function(view);

        // The image's shapes, recovered from what was just lowered.
        //
        // This runs here rather than only on the registered entry view
        // because an object program's entry function is usually a thin
        // caller: the allocation and the slot accesses live in a companion,
        // and only the lowered image has them all in one place. Deriving
        // from the machine form also means the descriptor matches the code
        // that is about to be emitted, not a second reading of the source.
        //
        // A refusal declines the unit to JX-VM bytecode, which is always
        // correct — the native path is an optimization, never a requirement.
        let mut image_shapes = derive_native_shapes_from_mssa(&mfunc)?;
        for (_, companion) in &mfunc.companions {
            image_shapes.extend(derive_native_shapes_from_mssa(companion)?);
        }
        self.register_native_shapes(&image_shapes)?;

        let unwind = mfunc.build_unwind_info(FuncId(func_id));

        // C1: whether a runtime-shim decline in this image may hand its
        // continuation to the JX-VM. The gate is structural — the whole image,
        // entry plus companions, must be effect-free up to its single helper
        // call — and the frame size is the one the synthesized entry-resume
        // record declares. Computed here, from the machine image that was
        // actually built, so a function this dispatcher never compiled has no
        // entry and a trap in it keeps the generic report-and-exit.
        if c1_entry_handoff_eligible(&mfunc) {
            self.c1_handoff.insert(
                func_id,
                C1Handoff {
                    frame_size: unwind.frame_size,
                },
            );
        } else {
            self.c1_handoff.remove(&func_id);
        }

        // C4: the exits this function hands to the JX-VM.
        //
        // Built here, before lowering, because the decision is per-instruction
        // and the builder makes it while it lowers. Every ingredient comes from
        // a source that can be checked: the frame layout and liveness from the
        // MSSA function itself, the identity from the published receiver, the
        // resume PC from the caller that knows the bytecode correspondence.
        // Anything missing means no records — and an exit with no record keeps
        // its generic runtime trap, which is always correct.
        let transfer_records = build_transfer_records(&mfunc, func_id);

        // Fail-closed guard-exit admission.
        //
        // The records above are what decides, per guard, whether a failure
        // resumes the JX-VM or ends the process. A caller that publishes a
        // resume PC (the guarded-admission flow) is explicitly relying on that
        // transfer for a guard it *knows* can fail, so an image in which any
        // guard's exit cannot transfer is refused here — the unit then runs on
        // the JX-VM, which is always correct. Without this gate the guard fell
        // through to `jx_trap` and the process exited with
        // `runtime trap <id> (a guard failed)`: a `break` out of a loop was
        // enough to make the two frontends disagree about the exit's live set.
        //
        // A companion can never transfer — the receiver reconstructs only the
        // entry function's frame and the records are built from the entry's own
        // blocks — so a guard in one is refused outright rather than left to a
        // trap (or, worse, to a record id that collides with an entry guard).
        if native_exit_resume_pc().is_some() {
            if let Some(why) = guard_exits_transfer(&mfunc, &transfer_records) {
                return Err(why);
            }
            for (fid, companion) in &mfunc.companions {
                if let Some(why) =
                    guard_exits_transfer(companion, &HashMap::new())
                {
                    return Err(format!("{why} (companion {fid})"));
                }
            }
        }

        // Root-handle lifetime: end each one at its last use.
        //
        // Every analysis above read the producer's own form, and the records
        // name exits rather than helper call sites, so the releases are a pure
        // addition to what is lowered: they cannot change an exit's state map,
        // the image's shapes, the unwind info or the C1 eligibility verdict.
        // They are inserted before lowering because the builder is what emits
        // the call, and they are what stops a region's pinned root set from
        // growing with the number of objects the guest has already dropped.
        let released_roots = match root_release_mode() {
            RootReleaseMode::Off => 0,
            mode => {
                let mut n = insert_root_releases(&mut mfunc, mode);
                for (_, companion) in &mut mfunc.companions {
                    n += insert_root_releases(companion, mode);
                }
                n
            }
        };
        if std::env::var_os("JX_METAL_ROOTS").is_some() {
            eprintln!(
                "JX-METAL-ROOTS: func={func_id} emitted_releases={released_roots}"
            );
        }

        // JX-MSSA → LLVM IR → optimized IR.
        let context = Context::create();
        let mut builder = LlvmBuilder::new(&context, &format!("jx_func_{func_id}"));
        builder.set_transfer_records(transfer_records);
        builder
            .build_function(&mfunc)
            .map_err(|e| format!("LLVM IR build failed for func_id {func_id}: {e}"))?;
        let triple = TargetMachine::get_default_triple().to_string();
        let pipeline = LlvmPipeline::new(OptimizationLevel::Default, &triple)
            .map_err(|e| format!("LLVM pipeline init failed: {e}"))?;
        pipeline
            .run(builder.module())
            .map_err(|e| format!("LLVM pipeline failed for func_id {func_id}: {e}"))?;

        // Optimized IR → object.
        let emitter = LlvmEmitter::new(&triple).map_err(|e| format!("LLVM emitter init failed: {e}"))?;
        let obj = emitter
            .emit(builder.module())
            .map_err(|e| format!("LLVM object emission failed for func_id {func_id}: {e}"))?;

        // The emitted bytes are a relocatable ELF object; extract the raw
        // `.text` section and the function's entry offset within it so the
        // installed image is directly executable.
        // LlvmBuilder names the function after the MSSA entry block id.
        let func_symbol = format!("jx_func_{}", mfunc.entry.0);
        let linked = crate::backend::llvm::link_text_image(&obj.code,&func_symbol)
            .map_err(|e|format!("ELF link failed for func_id {func_id}: {e}"))?;
        // Resolve the image's external references against this process.
        //
        // A declared runtime helper this crate implements resolves through
        // the in-process shim registry (deterministic; no reliance on
        // `--export-dynamic` and no shadowing by a same-named library
        // symbol). Anything else falls through to the process symbol table.
        // A symbol nothing defines still declines the unit: linking it would
        // produce an image whose call lands on address 0.
        let mut patches: Vec<ResolvedExternal> = Vec::with_capacity(linked.externals.len());
        let mut unresolved: Vec<String> = Vec::new();
        for ext in &linked.externals {
            match resolve_runtime_symbol(&ext.symbol) {
                Some(target) => patches.push(ResolvedExternal {
                    offset: ext.offset,
                    addend: ext.addend,
                    target,
                }),
                None => unresolved.push(ext.symbol.clone()),
            }
        }
        if !unresolved.is_empty() {
            return Err(format!("LLVM function {func_id} requires unresolved runtime symbols: {unresolved:?}"));
        }
        let text=linked.image;
        let entry_off=linked.entry;
        if entry_off as usize>=text.len(){return Err("LLVM entry outside linked image".into());}
        // The ledger's code size is the linked, installed image — the bytes
        // this process is about to execute, not the relocatable object. The
        // length is taken here, before the image moves into the variant.
        let installed_code_bytes = text.len() as u64;

        // C-ABI signature for direct calls: only when every param and the
        // return are scalar i64/f64.
        let to_scalar = |t: crate::backend::mssa::MType| -> Option<NativeScalar> {
            match t {
                crate::backend::mssa::MType::I64 => Some(NativeScalar::I64),
                crate::backend::mssa::MType::F64 => Some(NativeScalar::F64),
                _ => None,
            }
        };
        let abi_sig = match to_scalar(mfunc.ret_ty) {
            Some(ret) => {
                let mut params = Vec::with_capacity(mfunc.params.len());
                let mut ok = true;
                for (_, ty) in &mfunc.params {
                    match to_scalar(*ty) {
                        Some(p) => params.push(p),
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok { Some(NativeAbiSig { params, ret }) } else { None }
            }
            None => None,
        };

        // C4: final machine maps captured at each safepoint during lowering.
        let stack_maps = builder.native_stack_maps(&mfunc);
        builder
            .verify_machine_map_coverage(&mfunc)
            .map_err(|e| format!("C4 machine-map coverage failed for func_id {func_id}: {e}"))?;

        let variant_hash: [u8; 32] = blake3::hash(&text).into();
        // Record which backend built this variant, exactly as the Cranelift
        // path does. Without the tag, `NativeBackend::from_features` cannot
        // tell an LLVM artifact from one built by a backend this build does not
        // know about, and a variant selected at load time could not be checked
        // against a backend that is present.
        let mut target_features = default_target_features();
        NativeBackend::Llvm.apply_to(&mut target_features);
        let variant = crate::artifact::format::NativeVariant {
            func_id,
            bytecode_hash: [0u8; 32],
            summary_hashes: Vec::new(),
            target_features: target_features.clone(),
            abi_fingerprint: variant_hash,
            code: text,
            relocations: Vec::new(),
            stack_maps,
            unwind_info: crate::artifact::format::UnwindInfo {
                func_id,
                frame_size: unwind.frame_size,
                spill_map: unwind.spill_map.iter().map(|(k, v)| (k.0, *v)).collect(),
                gc_ref_offsets: unwind.gc_ref_offsets.clone(),
                continuation_links: unwind
                    .continuation_links
                    .iter()
                    .map(|l| crate::artifact::format::ContinuationLink {
                        from_state: l.from_state.0,
                        to_state: l.to_state.0,
                        kind: match l.kind {
                            ContKind::Normal => crate::artifact::format::ContKind::Normal,
                            ContKind::Exception => crate::artifact::format::ContKind::Exception,
                            ContKind::Deopt => crate::artifact::format::ContKind::Deopt,
                            ContKind::OsrEntry => crate::artifact::format::ContKind::OsrEntry,
                            ContKind::OsrExit => crate::artifact::format::ContKind::OsrExit,
                        },
                    })
                    .collect(),
            },
        };

        // W^X-install and register the entry point.
        let cache = self.artifact_cache.lock().map_err(|e| format!("Cache lock failed: {}", e))?;
        let installed = crate::artifact::install::install_native_variant(&variant, &cache)
            .map_err(|e| format!("failed to install compiled native variant for func_id {func_id}: {e}"))?;
        drop(cache);
        // The emitted references are PC-relative: their displacements need
        // the load address, which only exists now. Patch before the entry
        // point is registered, so a failure registers nothing.
        patch_installed_externals(installed.code_ptr, installed.code_size, &patches)
            .map_err(|e| {
                format!("failed to patch runtime-helper references for func_id {func_id}: {e}")
            })?;
        let entry_point = installed.code_ptr as usize + entry_off as usize;
        self.native_dispatch.register(func_id,entry_point as *mut u8);
        metal_ledger_admit(func_id, installed_code_bytes);

        // The unit is installed and running; queue it for the artifact cache.
        // Queuing writes nothing and decides nothing, so a run with no
        // corpus profile in force is the run it always was.
        self.queue_compiled_unit(func_id, variant_hash, &variant, installed_code_bytes);
        // A corpus profile in force narrows what ships, so the write happens
        // here, while the batch is what has been compiled so far. A profile
        // that cannot be used refuses the write by name — the compiled unit
        // still runs natively, because shipping is a cost decision and never
        // an admission one.
        if selection_profile_requested() {
            if let Err(reason) = self.flush_unit_cache() {
                metal_ledger_ship_skip(func_id, &reason);
            }
        }

        Ok(NativeFunction {
            func_id,
            variant_hash,
            entry_point,
            frame_size: unwind.frame_size as usize,
            unwind_info: Some(unwind),
            target_features,
            abi_sig,
        })
    }

    // -----------------------------------------------------------------------
    // The unit-cache write path, narrowed by the corpus plan (M4)
    // -----------------------------------------------------------------------

    /// Queue a unit this dispatcher has just compiled and installed for the
    /// per-unit artifact cache.
    ///
    /// Queuing decides nothing and writes nothing. The unit is installed,
    /// registered and running before this is called, and it stays that way
    /// whether or not it is ever recorded here — the artifact cache is a
    /// reuse optimization, never a requirement. What queuing buys is a
    /// *batch*: the corpus plan ranks the pending units against each other
    /// and against one code-size budget, which is the only sense in which
    /// "narrowed by the corpus plan within budget" can mean anything.
    ///
    /// Only this dispatcher's own LLVM path queues: the Cranelift installer
    /// (`backend::cranelift::compile_via_cranelift`) installs into a private
    /// cache of its own and reports no size, so there is nothing here for it
    /// to queue — the same known gap the ledger's `code_bytes` records.
    fn queue_compiled_unit(
        &mut self,
        func_id: u32,
        variant_hash: [u8; 32],
        variant: &NativeVariant,
        code_size: u64,
    ) {
        // The metadata file the cache entry will name is the same pair the
        // install mapped: stack maps and unwind info, serialized once here
        // rather than re-derived from the image later.
        let metadata = bincode::serialize(&(variant.stack_maps.clone(), variant.unwind_info.clone()))
            .unwrap_or_default();
        self.pending_units.push(PendingNativeUnit {
            func_id,
            variant_hash,
            code_size: usize::try_from(code_size).unwrap_or(usize::MAX),
            metadata,
            bytecode_hash: variant.bytecode_hash,
            summary_hashes: variant.summary_hashes.clone(),
            target_features: variant.target_features.clone(),
            // The claim a later load checks is "built for this host's ABI",
            // and this process built the image for this host — so the host's
            // own fingerprint is the truthful record, not the image's
            // content hash (which says what the bytes are, not what they
            // were built against).
            abi_fingerprint: self.host.abi_fingerprint,
        });
    }

    /// Write the compiled units this dispatcher has not yet recorded, through
    /// the corpus plan when one is in force.
    ///
    /// This is the dispatcher's unit-cache write path. With no profile in
    /// force it is the per-unit put the cache already offers, once per
    /// pending unit, in batch order — the unchanged admission chain, with the
    /// cache's own version limits, byte and unit budgets, world match and
    /// content-hash authentication deciding every write.
    ///
    /// With `JX_SELECTION_PROFILE` naming a corpus profile, the pending units
    /// are ranked by what the corpus paid for and the plan stops at the
    /// code-size budget. Units the plan skips are counted — in the Metal
    /// ledger and in the cache's selection metrics — each with the reason it
    /// was skipped, and they are simply not written: the function keeps
    /// running the native unit this process already installed.
    ///
    /// **A profile is a cost hint, never a proof.** Nothing here admits a
    /// unit, weakens a check or overrides the verifier: the narrowed set is
    /// still admitted by exactly the same chain, and a load-time capability
    /// check is unchanged by it. Selection decides which variants ship; it
    /// never decides which ones are admissible.
    ///
    /// A profile that cannot be read or parsed refuses the whole pass by
    /// name and writes nothing — a build asked to narrow by a corpus it
    /// cannot read fails closed rather than silently shipping every variant,
    /// or none. The units stay queued, so a later pass with a readable
    /// profile still ships them.
    ///
    /// A write the cache itself refuses — its byte or unit budget, a world
    /// mismatch, bytes that do not hash to their key — is recorded rather
    /// than propagated: the unit is installed and running either way, so a
    /// cache that says no costs reuse and never correctness. The selection
    /// budget is a *code* budget, exactly as the whole-program put's is,
    /// while the cache's own byte budget charges code and metadata; the
    /// latter stays the hard limit and refuses by name whatever does not fit.
    pub fn flush_unit_cache(&mut self) -> Result<UnitCacheFlush, String> {
        let mut pending = std::mem::take(&mut self.pending_units);
        if pending.is_empty() {
            return Ok(UnitCacheFlush::default());
        }
        // The batch is ordered by (func_id, variant hash) rather than by the
        // order the units happened to compile in, so the plan — and every
        // count it produces — is a function of the units, never of a
        // schedule.
        pending.sort_by(|a, b| {
            a.func_id
                .cmp(&b.func_id)
                .then_with(|| a.variant_hash.cmp(&b.variant_hash))
        });

        let (root, budget) = {
            let cache = self
                .artifact_cache
                .lock()
                .map_err(|e| format!("Cache lock failed: {e}"))?;
            // The same share of the cache's own memory budget the
            // whole-program put plans under, so "the corpus pays for it" and
            // "the cache has room for it" stay one question. The cache's byte
            // budget remains the hard limit and still refuses by name
            // whatever does not fit.
            let room = cache.max_size_bytes() / SELECTION_BUDGET_SHARE;
            (
                cache.root.clone(),
                usize::try_from(room).unwrap_or(usize::MAX),
            )
        };
        // What is left of that budget after what this dispatcher already
        // committed, so a corpus-wide budget is honoured across every pass
        // rather than reset by each one.
        let remaining = budget.saturating_sub(
            usize::try_from(self.shipped_code_bytes).unwrap_or(usize::MAX),
        );

        // The candidates the plan ranks. The code is read back from the
        // content-addressed file the install wrote, so the hash the plan
        // records is the hash the cache authenticates on every later read —
        // and the dispatcher keeps no second copy of the image resident.
        let mut candidates: Vec<NativeVariant> = Vec::with_capacity(pending.len());
        let mut unread: Option<String> = None;
        for unit in &pending {
            let code_path = root.join("native").join(hex::encode(unit.variant_hash));
            match std::fs::read(&code_path) {
                Ok(code) => candidates.push(NativeVariant {
                    func_id: unit.func_id,
                    bytecode_hash: unit.bytecode_hash,
                    summary_hashes: unit.summary_hashes.clone(),
                    target_features: unit.target_features.clone(),
                    abi_fingerprint: unit.abi_fingerprint,
                    code,
                    relocations: Vec::new(),
                    stack_maps: Vec::new(),
                    unwind_info: crate::artifact::format::UnwindInfo {
                        func_id: unit.func_id,
                        frame_size: 0,
                        spill_map: Default::default(),
                        gc_ref_offsets: Vec::new(),
                        continuation_links: Vec::new(),
                    },
                }),
                Err(e) => {
                    // A pass that cannot read its own units writes nothing
                    // and loses nothing: the batch goes back untouched.
                    unread = Some(format!(
                        "native code for func_id {} is not in the artifact cache at {}: {e}; \
                         falling back to JX-VM bytecode",
                        unit.func_id,
                        code_path.display()
                    ));
                    break;
                }
            }
        }
        if let Some(reason) = unread {
            self.pending_units = pending;
            return Err(reason);
        }

        // Off by default: no profile is the put every caller already makes.
        let plan: Option<SelectionPlan> = match selection_from_env(&candidates, remaining) {
            Ok(Some(plan)) => Some(plan),
            Ok(None) => None,
            // A profile was asked for and could not be used. Fail closed and
            // name it: nothing is written, and the units stay queued.
            Err(e) => {
                self.pending_units = pending;
                return Err(format!(
                    "selection profile refused the unit-cache write: {e}"
                ));
            }
        };
        // The decision is evidence whether or not the writes that follow
        // succeed: the counters say which units this build chose and why it
        // refused the rest, which is the whole point of recording them on the
        // write path rather than reconstructing them later.
        if let Some(plan) = &plan {
            let cache = self
                .artifact_cache
                .lock()
                .map_err(|e| format!("Cache lock failed: {e}"))?;
            cache.record_selection_plan(plan);
        }

        let selected: HashSet<(u32, [u8; 32])> = plan
            .iter()
            .flat_map(|p| p.selected.iter())
            .map(|j| (j.func_id, j.variant_hash))
            .collect();
        let mut flush = UnitCacheFlush {
            selection_budget_bytes: plan.as_ref().map(|p| p.budget_bytes),
            ..UnitCacheFlush::default()
        };

        for unit in &pending {
            // With a plan in force, a unit it did not choose is skipped with
            // its reason rather than written. Without one, nothing is
            // skipped: every pending unit goes through the put below.
            if let Some(plan) = &plan {
                if !selected.contains(&(unit.func_id, unit.variant_hash)) {
                    // Every omission carries its reason, so the plan accounts
                    // for the whole batch: written + skipped is what it was
                    // given.
                    let reason = plan
                        .skipped
                        .iter()
                        .find(|j| {
                            j.func_id == unit.func_id && j.variant_hash == unit.variant_hash
                        })
                        .map(|j| j.reason.clone())
                        .unwrap_or_else(|| "not selected by the corpus plan".to_string());
                    metal_ledger_ship_skip(
                        unit.func_id,
                        &format!("not shipped to the artifact cache: {reason}"),
                    );
                    flush.skipped += 1;
                    flush.bytes_skipped += unit.code_size as u64;
                    continue;
                }
            }
            // The unchanged admission chain. A refusal here — the byte or unit
            // budget, a world mismatch, bytes that do not hash to their key —
            // is recorded rather than propagated: the unit is installed and
            // running either way, and a cache that says no costs reuse, never
            // correctness.
            match self.write_unit_to_cache(&root, unit) {
                Ok(()) => {
                    flush.written += 1;
                    flush.bytes_written += unit.code_size as u64;
                    self.shipped_code_bytes += unit.code_size as u64;
                }
                Err(reason) => {
                    metal_ledger_ship_skip(
                        unit.func_id,
                        &format!("not shipped to the artifact cache: {reason}"),
                    );
                    flush.skipped += 1;
                    flush.bytes_skipped += unit.code_size as u64;
                }
            }
        }
        Ok(flush)
    }

    /// Record one pending unit in the per-unit artifact cache.
    ///
    /// The code file is the one the install already wrote, content-addressed
    /// under the cache's own `native/` directory; the metadata file is
    /// written here so the entry never names a file that is not there. Every
    /// admission decision after that is the cache's own.
    fn write_unit_to_cache(
        &mut self,
        root: &std::path::Path,
        unit: &PendingNativeUnit,
    ) -> Result<(), String> {
        let code_path = root.join("native").join(hex::encode(unit.variant_hash));
        let metadata_path = root.join("metadata").join(hex::encode(unit.variant_hash));
        if let Some(parent) = metadata_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cache metadata directory: {e}"))?;
        }
        std::fs::write(&metadata_path, &unit.metadata)
            .map_err(|e| format!("cache metadata for func_id {}: {e}", unit.func_id))?;
        let now = std::time::SystemTime::now();
        let mut cache = self
            .artifact_cache
            .lock()
            .map_err(|e| format!("Cache lock failed: {e}"))?;
        match cache.put_unit(
            unit.func_id,
            CachedVariant {
                func_id: unit.func_id,
                variant_hash: unit.variant_hash,
                code_path,
                metadata_path,
                bytecode_hash: unit.bytecode_hash,
                summary_hashes: unit.summary_hashes.clone(),
                target_features: unit.target_features.clone(),
                abi_fingerprint: unit.abi_fingerprint,
                installed_at: now,
                last_accessed: now,
                access_count: 0,
                code_size: unit.code_size,
                metadata_size: unit.metadata.len(),
                world_hash: [0; 32],
                reclamation_epoch: 0,
                retired: false,
            },
        ) {
            Ok(()) => Ok(()),
            // Already recorded: the bytes are content-addressed, so a second
            // record of the same image is the same artifact, not a conflict.
            Err(CacheError::AlreadyExists) => Ok(()),
            Err(e) => Err(format!("func_id {}: {e}", unit.func_id)),
        }
    }

    /// Invalidate a native variant for a function.
    pub fn invalidate_variant(&mut self, func_id: u32, reason: InvalidationReason) {
        // Remove from local cache
        self.native_functions.remove(&func_id);

        // Remove from dispatch table
        self.native_dispatch.remove(func_id);

        // C1: the entry-resume handoff described the image that is going away.
        // Leaving it behind would let a trap in whatever replaces it hand the
        // VM a frame size that no longer describes the code running.
        self.c1_handoff.remove(&func_id);

        // Update artifact cache - we can't directly access the index, so we'd need
        // a public method on ArtifactCache for this. For now, we just clear local state.
        let _ = reason; // Suppress unused warning for now
    }

    /// Check if a function has a native variant available (in cache or memory).
    pub fn has_native_variant(&self, func_id: u32) -> bool {
        self.native_functions.contains_key(&func_id) ||
        self.native_dispatch.get(func_id).is_some()
    }

    /// Get the native dispatch table for direct access.
    pub fn dispatch_table(&self) -> &NativeDispatchTable {
        &self.native_dispatch
    }

    /// Get a mutable reference to the native dispatch table.
    pub fn dispatch_table_mut(&mut self) -> &mut NativeDispatchTable {
        &mut self.native_dispatch
    }

    /// Set the recompilation budget (milliseconds per window).
    pub fn set_recompilation_budget(&mut self, budget_ms: u64) {
        self.recompilation_budget_ms = budget_ms;
    }

    /// Get the current recompilation budget.
    pub fn recompilation_budget(&self) -> u64 {
        self.recompilation_budget_ms
    }

    /// Record recompilation time spent.
    pub fn record_recompilation_time(&mut self, time_ms: u64) {
        self.recompilation_time_ms += time_ms;
    }

    /// Check if recompilation budget is exhausted.
    pub fn is_budget_exhausted(&self) -> bool {
        self.recompilation_time_ms >= self.recompilation_budget_ms
    }

    /// Reset the recompilation time counter (call at window boundary).
    pub fn reset_recompilation_window(&mut self) {
        self.recompilation_time_ms = 0;
    }

    /// Get the profile selector for making compilation decisions.
    pub fn profile_selector(&mut self) -> &mut ProfileGuidedSelector {
        &mut self.profile_selector
    }

    /// Get a reference to the artifact cache.
    pub fn artifact_cache(&self) -> &Arc<Mutex<ArtifactCache>> {
        &self.artifact_cache
    }

    /// Insert a native function (for testing).
    pub fn insert_native_function(&mut self, func: NativeFunction) {
        self.native_functions.insert(func.func_id, func);
    }

    /// Register the entry point of a runtime helper in the reserved helper
    /// range of the dispatch table (C6 §7 step 1). This is how an installed
    /// artifact's helper imports are satisfied.
    pub fn register_runtime_helper(&mut self, id: RuntimeHelper, code_ptr: *mut u8) {
        self.native_dispatch
            .register(runtime_helper_dispatch_id(id), code_ptr);
    }

    /// Remove a helper's dispatch entry (invalidation / uninstall).
    pub fn unregister_runtime_helper(&mut self, id: RuntimeHelper) -> Option<*mut u8> {
        self.native_dispatch
            .remove(runtime_helper_dispatch_id(id))
    }

    /// Whether a helper has a dispatch-table entry installed.
    pub fn has_runtime_helper(&self, id: RuntimeHelper) -> bool {
        self.native_dispatch
            .get(runtime_helper_dispatch_id(id))
            .is_some()
    }

    /// Resolve a helper's entry point: dispatch-table entry first, then the
    /// host process symbol table (C6 §7). `None` means the caller must fall
    /// back to JX-VM bytecode.
    pub fn resolve_runtime_helper(&self, id: RuntimeHelper) -> Option<usize> {
        if let Some(ptr) = self.native_dispatch.get(runtime_helper_dispatch_id(id)) {
            return Some(ptr as usize);
        }
        let row = runtime_helper_entry(id)?;
        resolve_runtime_symbol(row.symbol)
    }

    /// Execute a generic runtime helper (C6 §7).
    ///
    /// Resolution order: dispatch-table entry → process symbol table → clean
    /// fallback error. A thrown exception is returned as
    /// [`RuntimeHelperError::Thrown`] carrying the tagged value; every other
    /// failure names the JX-VM bytecode fallback. Never panics.
    pub fn execute_runtime_helper(
        &self,
        id: RuntimeHelper,
        args: &[Value],
    ) -> Result<Value, RuntimeHelperError> {
        let row = runtime_helper_entry(id).ok_or_else(|| {
            RuntimeHelperError::Fallback(format!(
                "no runtime-helper table row for {id:?}; falling back to JX-VM bytecode"
            ))
        })?;
        let entry = self.resolve_runtime_helper(id).ok_or_else(|| {
            RuntimeHelperError::Fallback(format!(
                "unresolved runtime helper symbol {}; falling back to JX-VM bytecode",
                row.symbol
            ))
        })?;
        call_runtime_helper(entry, row, args)
    }
}

// ---------------------------------------------------------------------------
// External-reference patching for installed native images
// ---------------------------------------------------------------------------

/// One external reference resolved to an absolute address, ready to write.
#[derive(Debug, Clone, Copy)]
pub struct ResolvedExternal {
    /// Image-relative offset of the rel32 field.
    pub offset: u64,
    /// The relocation's own addend (`-4` for `R_X86_64_PC32`/`PLT32`).
    pub addend: i64,
    /// Absolute address of the resolved symbol.
    pub target: usize,
}

/// Bytes occupied by one far-call thunk.
///
/// `49 BA <imm64>` (`movabs r10, imm64`) plus `41 FF E2` (`jmp r10`) is 13
/// bytes; every thunk is padded to 16 so the next one stays aligned.
pub const FAR_THUNK_LEN: usize = 16;

/// Thunks that carry a `rel32` call site to a target a 32-bit displacement
/// cannot reach.
///
/// The kernel places an installed image wherever it likes, while the host
/// process that owns the runtime-helper shims is normally tens of terabytes
/// away — far outside `i32`. A thunk mapped close to the image is always in
/// range, and its `movabs` carries the full 64-bit target.
///
/// The mapping is deliberately never released: it has to outlive the code
/// that calls through it, so its lifetime is the process's.
#[derive(Debug, Default)]
pub struct FarCallBridge {
    /// `(absolute target, thunk address)` for every bridged symbol.
    entries: Vec<(usize, usize)>,
    /// Base of the thunk mapping (0 when nothing was bridged).
    region: usize,
    /// Length of the thunk mapping in bytes.
    region_len: usize,
}

impl FarCallBridge {
    /// The thunk that reaches `target`, if one was built for it.
    pub fn thunk_for_target(&self, target: usize) -> Option<usize> {
        self.entries.iter().find(|(t, _)| *t == target).map(|(_, a)| *a)
    }

    /// How many distinct targets were bridged.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when every reference was written directly, with no thunk.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// `(base, length)` of the leaked thunk mapping, for diagnostics.
    pub fn region(&self) -> (usize, usize) {
        (self.region, self.region_len)
    }
}

/// Write resolved external `rel32` fields into an installed code region.
///
/// Thin wrapper over [`patch_externals_with_bridge`] for callers that do not
/// need to inspect the bridge.
#[cfg(unix)]
fn patch_installed_externals(
    code_ptr: *mut u8,
    code_len: usize,
    patches: &[ResolvedExternal],
) -> Result<(), String> {
    patch_externals_with_bridge(code_ptr, code_len, patches).map(|_| ())
}

/// Write resolved external `rel32` fields into an installed code region,
/// bridging any target a 32-bit displacement cannot reach.
///
/// The emitted references are PC-relative, so a displacement is only known
/// once the image has a load address. W^X is preserved exactly as
/// `artifact::install::patch_relocations` does it: pages are flipped writable
/// only for the duration of the writes and restored to executable afterwards,
/// and every displacement is computed and range-checked *before* the first
/// write, so a failure leaves the code region untouched.
///
/// A target outside `±2 GiB` of the image is reached through a thunk mapped
/// close to the image (see [`FarCallBridge`]). The returned bridge reports
/// where each thunk ended up so a caller can audit the chain.
#[cfg(unix)]
pub fn patch_externals_with_bridge(
    code_ptr: *mut u8,
    code_len: usize,
    patches: &[ResolvedExternal],
) -> Result<FarCallBridge, String> {
    if patches.is_empty() {
        return Ok(FarCallBridge::default());
    }
    let page_sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize };
    let base = code_ptr as usize;
    let start = base & !(page_sz - 1);
    let end = base
        .checked_add(code_len)
        .ok_or("external patch range overflows")?
        .div_ceil(page_sz)
        * page_sz;
    let span = end - start;

    // disp32 = S + A - P, where P is the address of the field itself.
    let field_of = |p: &ResolvedExternal| -> Result<usize, String> {
        let field = base
            .checked_add(p.offset as usize)
            .ok_or("external patch offset overflows")?;
        if field + 4 > base + code_len {
            return Err(format!(
                "external rel32 field at image offset {} is outside the {} -byte code region",
                p.offset, code_len
            ));
        }
        Ok(field)
    };
    let displacement = |p: &ResolvedExternal, target: usize| -> Result<i64, String> {
        let field = field_of(p)? as i64;
        (target as i64)
            .checked_add(p.addend)
            .and_then(|s| s.checked_sub(field))
            .ok_or_else(|| format!("external displacement for target {target:#x} overflows"))
    };

    // First pass: which targets are out of rel32 range? Nothing is written
    // yet, so a decline here leaves the code region untouched.
    let mut far: Vec<usize> = Vec::new();
    for p in patches {
        if i32::try_from(displacement(p, p.target)?).is_err() && !far.contains(&p.target) {
            far.push(p.target);
        }
    }

    let mut bridge = FarCallBridge::default();
    if !far.is_empty() {
        let (region, region_len) = map_thunk_region_near(base, far.len())?;
        bridge.region = region;
        bridge.region_len = region_len;
        // Write the thunks while the region is still writable, then seal it.
        for (i, &target) in far.iter().enumerate() {
            let thunk = region + i * FAR_THUNK_LEN;
            write_far_thunk(thunk as *mut u8, target);
            bridge.entries.push((target, thunk));
        }
        let sealed = unsafe {
            libc::mprotect(
                region as *mut libc::c_void,
                region_len,
                libc::PROT_READ | libc::PROT_EXEC,
            )
        };
        if sealed != 0 {
            return Err("failed to seal the far-call thunk region as read+execute".into());
        }
    }

    // Second pass: every displacement is now known and in range.
    let mut words: Vec<(usize, i32)> = Vec::with_capacity(patches.len());
    for p in patches {
        let field = field_of(p)?;
        let via = bridge.thunk_for_target(p.target);
        let target = via.unwrap_or(p.target);
        let word = i32::try_from(displacement(p, target)?).map_err(|_| {
            format!(
                "target {:#x} is out of rel32 range of image offset {}",
                target, p.offset
            )
        })?;
        words.push((field, word));
    }

    let flipped = unsafe {
        libc::mprotect(start as *mut libc::c_void, span, libc::PROT_READ | libc::PROT_WRITE)
    };
    if flipped != 0 {
        return Err("failed to make installed code region writable for external patching".into());
    }
    for (field, word) in &words {
        // SAFETY: `field` was bounds-checked against the mapped region above
        // and the pages are writable for the duration of this loop.
        unsafe { std::ptr::copy_nonoverlapping(word.to_le_bytes().as_ptr(), *field as *mut u8, 4) };
    }
    let restored = unsafe {
        libc::mprotect(start as *mut libc::c_void, span, libc::PROT_READ | libc::PROT_EXEC)
    };
    if restored != 0 {
        return Err("failed to restore installed code region to PROT_READ|PROT_EXEC".into());
    }
    Ok(bridge)
}

/// Map a region holding `thunks` thunks close enough to `code_base` for a
/// `rel32` to reach every call site in the image.
///
/// The image was mapped by the kernel in a sparse area, so a window a few
/// megabytes below it is free with near certainty. The hint is only a
/// request — the result is checked to be genuinely within `±2 GiB` of the
/// whole image, and a window that is not is released and the next one tried.
/// Nothing is ever overwritten: no `MAP_FIXED` is used.
#[cfg(unix)]
fn map_thunk_region_near(code_base: usize, thunks: usize) -> Result<(usize, usize), String> {
    let page_sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize };
    let len = (thunks * FAR_THUNK_LEN).div_ceil(page_sz) * page_sz;
    // A call site anywhere in the image must reach the thunk, so the whole
    // mapping has to sit inside the image's ±2 GiB window.
    let reach = 1i64 << 31;
    let in_range = |region: usize| -> bool {
        let lo = region as i64;
        let hi = region as i64 + len as i64;
        lo >= code_base as i64 - reach && hi <= code_base as i64 + reach
    };
    for gap in [64 << 20, 16 << 20, 4 << 20, 1 << 20, 256 << 10] {
        let Some(top) = code_base.checked_sub(gap) else {
            continue;
        };
        let hint = top & !(page_sz - 1);
        let got = unsafe {
            libc::mmap(
                hint as *mut libc::c_void,
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if got == libc::MAP_FAILED {
            continue;
        }
        let region = got as usize;
        if !in_range(region) {
            unsafe { libc::munmap(got, len) };
            continue;
        }
        return Ok((region, len));
    }
    Err("no address window within rel32 range of the installed image is available for far-call thunks"
        .into())
}

/// Emit `movabs r10, imm64; jmp r10` at `dst`.
///
/// The thunk is entered by a `call`, so the return address is already on the
/// stack and the target's `ret` returns straight into the compiled code.
/// `r10` is caller-saved, so no live value can be sitting in it.
#[cfg(unix)]
fn write_far_thunk(dst: *mut u8, target: usize) {
    // 49 BA <imm64>   movabs r10, imm64
    // 41 FF E2        jmp r10
    let prologue: [u8; 2] = [0x49, 0xBA];
    let epilogue: [u8; 3] = [0x41, 0xFF, 0xE2];
    unsafe {
        std::ptr::copy_nonoverlapping(prologue.as_ptr(), dst, prologue.len());
        std::ptr::write_unaligned(dst.add(2) as *mut u64, target as u64);
        std::ptr::copy_nonoverlapping(epilogue.as_ptr(), dst.add(10), epilogue.len());
    }
}

/// Non-Unix targets have no `mprotect`, so an image with external references
/// cannot be patched. The unit declines rather than run a call to address 0.
#[cfg(not(unix))]
fn patch_installed_externals(
    _code_ptr: *mut u8,
    _code_len: usize,
    patches: &[ResolvedExternal],
) -> Result<(), String> {
    if patches.is_empty() {
        Ok(())
    } else {
        Err("external runtime-helper references cannot be patched on this target".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact::cache::ArtifactCache;
    use crate::artifact::selection::ProfileGuidedSelector;
    use std::path::PathBuf;

    fn create_test_cache() -> ArtifactCache {
        ArtifactCache::new(PathBuf::from("/tmp/test_cache")).unwrap()
    }

    #[test]
    fn test_metal_dispatch_native() {
        let cache = create_test_cache();
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = MetalDispatcher::new(cache, selector);

        // Test that dispatcher is created successfully
        assert!(!dispatcher.has_native_variant(1));
    }

    #[test]
    fn test_invalidation() {
        let cache = create_test_cache();
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = MetalDispatcher::new(cache, selector);

        // Manually add a native function to test invalidation
        dispatcher.native_functions.insert(1, NativeFunction {
            func_id: 1,
            variant_hash: [0u8; 32],
            entry_point: 0x1000,
            frame_size: 64,
            unwind_info: None,
            target_features: default_target_features(),
            abi_sig: None,
        });
        dispatcher.native_dispatch.register(1, 0x1000 as *mut u8);

        assert!(dispatcher.has_native_variant(1));

        // Invalidate
        dispatcher.invalidate_variant(1, InvalidationReason::AssumptionFailed);

        assert!(!dispatcher.has_native_variant(1));
    }

    #[test]
    fn test_invalidation_reasons() {
        let cache = create_test_cache();
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = MetalDispatcher::new(cache, selector);

        dispatcher.native_functions.insert(1, NativeFunction {
            func_id: 1,
            variant_hash: [0u8; 32],
            entry_point: 0x1000,
            frame_size: 64,
            unwind_info: None,
            target_features: default_target_features(),
            abi_sig: None,
        });
        dispatcher.native_dispatch.register(1, 0x1000 as *mut u8);

        // Test all invalidation reasons
        dispatcher.invalidate_variant(1, InvalidationReason::AssumptionFailed);
        assert!(!dispatcher.has_native_variant(1));

        dispatcher.native_functions.insert(2, NativeFunction {
            func_id: 2,
            variant_hash: [0u8; 32],
            entry_point: 0x2000,
            frame_size: 64,
            unwind_info: None,
            target_features: default_target_features(),
            abi_sig: None,
        });
        dispatcher.native_dispatch.register(2, 0x2000 as *mut u8);
        dispatcher.invalidate_variant(2, InvalidationReason::ProfileChanged);
        assert!(!dispatcher.has_native_variant(2));

        dispatcher.native_functions.insert(3, NativeFunction {
            func_id: 3,
            variant_hash: [0u8; 32],
            entry_point: 0x3000,
            frame_size: 64,
            unwind_info: None,
            target_features: default_target_features(),
            abi_sig: None,
        });
        dispatcher.native_dispatch.register(3, 0x3000 as *mut u8);
        dispatcher.invalidate_variant(3, InvalidationReason::CacheEvicted);
        assert!(!dispatcher.has_native_variant(3));

        dispatcher.native_functions.insert(4, NativeFunction {
            func_id: 4,
            variant_hash: [0u8; 32],
            entry_point: 0x4000,
            frame_size: 64,
            unwind_info: None,
            target_features: default_target_features(),
            abi_sig: None,
        });
        dispatcher.native_dispatch.register(4, 0x4000 as *mut u8);
        dispatcher.invalidate_variant(4, InvalidationReason::Explicit);
        assert!(!dispatcher.has_native_variant(4));
    }

    #[test]
    fn test_recompilation_budget() {
        let cache = create_test_cache();
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = MetalDispatcher::with_budget(cache, selector, 50);

        assert_eq!(dispatcher.recompilation_budget(), 50);
        assert!(!dispatcher.is_budget_exhausted());

        dispatcher.record_recompilation_time(30);
        assert!(!dispatcher.is_budget_exhausted());

        dispatcher.record_recompilation_time(25);
        assert!(dispatcher.is_budget_exhausted());

        dispatcher.reset_recompilation_window();
        assert!(!dispatcher.is_budget_exhausted());
    }

    fn create_unique_test_cache(tag: &str) -> ArtifactCache {
        let dir = std::env::temp_dir().join(format!("jx_metal_dispatch_{tag}_{}", std::process::id()));
        ArtifactCache::new(dir).unwrap()
    }

    #[test]
    fn test_metal_dispatch_fallback() {
        // No cached variant, no dispatch entry, no registered PC-SSA view:
        // get_or_compile must fail with a fallback error, and the function
        // must NOT appear as having a native variant (bytecode path owns it).
        let cache = create_unique_test_cache("fallback");
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = MetalDispatcher::new(cache, selector);

        let err = dispatcher.get_or_compile(42).unwrap_err();
        assert!(err.contains("func_id 42"), "error: {err}");
        assert!(err.contains("falling back to JX-VM bytecode"), "error: {err}");
        assert!(!dispatcher.has_native_variant(42));

        // execute_native surfaces the same fallback instead of panicking.
        let exec_err = dispatcher.execute_native(42, &[]).unwrap_err();
        assert!(exec_err.contains("func_id 42"), "error: {exec_err}");
        assert!(exec_err.contains("falling back"), "error: {exec_err}");
    }

    #[test]
    fn test_metal_dispatch_error_clear() {
        // The error message must name the function, state the reason, and
        // name the fallback path — never a bare "not implemented".
        let cache = create_unique_test_cache("errclear");
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = MetalDispatcher::new(cache, selector);

        // A registered view, but only where there is no LLVM backend to compile it:
        // there the decline is the backend's own rather than "nothing was
        // registered", which is the difference between naming the missing
        // feature and naming a missing view. With `llvm-backend` the view
        // stays unregistered, so this test keeps exercising the no-view
        // decline it always did.
        #[cfg(not(feature = "llvm-backend"))]
        dispatcher.register_pcssa_view(7, scalar_chain_view(7));
        let err = dispatcher.get_or_compile(7).unwrap_err();
        assert!(err.contains("func_id 7"), "error: {err}");
        assert!(err.contains("falling back to JX-VM bytecode"), "error: {err}");
        assert!(!err.contains("not yet implemented"), "error: {err}");
        #[cfg(not(feature = "llvm-backend"))]
        assert!(err.contains("llvm-backend"), "error: {err}");
    }

    #[test]
    fn test_get_or_compile_dispatch_table_hit() {
        // An installed dispatch entry satisfies get_or_compile without
        // invoking the compiler.
        let cache = create_unique_test_cache("tablehit");
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = MetalDispatcher::new(cache, selector);

        dispatcher.native_dispatch.register(5, 0x5000 as *mut u8);
        let native_fn = dispatcher.get_or_compile(5).expect("dispatch entry must satisfy get_or_compile");
        assert_eq!(native_fn.func_id, 5);
        assert_eq!(native_fn.entry_point, 0x5000);
        assert!(dispatcher.has_native_variant(5));
        // Second call hits the in-memory cache.
        let again = dispatcher.get_or_compile(5).unwrap();
        assert_eq!(again.entry_point, 0x5000);
    }

    #[test]
    fn test_llvm_backend_enabled_flag_consistent() {
        assert_eq!(llvm_backend_enabled(), cfg!(feature = "llvm-backend"));
    }

    // -----------------------------------------------------------------------
    // M3/M4: cached-unit reuse and the missing-native-variant fallback
    // -----------------------------------------------------------------------

    /// Record a cached unit for `func_id` exactly as `host` would have built
    /// it, so the cache's own admission checks pass and the claim matches.
    fn record_cached_unit(
        dir: &std::path::Path,
        cache: &mut ArtifactCache,
        func_id: u32,
        host: &HostCapabilities,
        code: &[u8],
    ) -> [u8; 32] {
        use crate::artifact::cache::CachedVariant;
        let variant_hash: [u8; 32] = blake3::hash(code).into();
        let code_path = dir.join("native").join(hex::encode(variant_hash));
        let metadata_path = dir.join("metadata").join(hex::encode(variant_hash));
        std::fs::create_dir_all(code_path.parent().unwrap()).unwrap();
        std::fs::create_dir_all(metadata_path.parent().unwrap()).unwrap();
        std::fs::write(&code_path, code).unwrap();
        std::fs::write(&metadata_path, b"meta").unwrap();
        let features: Vec<String> = host
            .cpu_features
            .iter()
            .cloned()
            .chain(std::iter::once(format!(
                "{}{}",
                crate::artifact::selection::BACKEND_TAG_PREFIX,
                host.backend
            )))
            .collect();
        cache
            .put_unit(
                func_id,
                CachedVariant {
                    func_id,
                    variant_hash,
                    code_path,
                    metadata_path,
                    bytecode_hash: [2; 32],
                    summary_hashes: vec![[3; 32]],
                    target_features: crate::artifact::format::TargetFeatures {
                        arch: host.arch.clone(),
                        features,
                    },
                    abi_fingerprint: host.abi_fingerprint,
                    installed_at: std::time::SystemTime::now(),
                    last_accessed: std::time::SystemTime::now(),
                    access_count: 0,
                    code_size: code.len(),
                    metadata_size: 4,
                    world_hash: [0; 32],
                    reclamation_epoch: 0,
                    retired: false,
                },
            )
            .unwrap();
        variant_hash
    }

    /// `mov rax, 42; ret` — a valid, never-called scalar unit.
    fn cached_unit_code() -> Vec<u8> {
        vec![0x48, 0xC7, 0xC0, 0x2A, 0x00, 0x00, 0x00, 0xC3]
    }

    #[test]
    fn a_cached_unit_this_host_can_run_is_reused() {
        use tempfile::tempdir;
        let dir = tempdir().unwrap();
        let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = MetalDispatcher::new(cache, selector);

        // Recorded exactly as this host would have built it.
        let host = dispatcher.host_capabilities().clone();
        let variant_hash = {
            let mut cache = dispatcher.artifact_cache.lock().unwrap();
            record_cached_unit(dir.path(), &mut cache, 7, &host, &cached_unit_code())
        };

        // The cached unit is served: no compilation, no fallback.
        let native_fn = dispatcher
            .get_or_compile(7)
            .expect("a usable cached unit must be reused, not recompiled");
        assert_eq!(native_fn.func_id, 7);
        assert_eq!(native_fn.variant_hash, variant_hash);
        assert!(dispatcher.has_native_variant(7));
    }

    #[test]
    fn a_cached_unit_this_host_cannot_run_falls_back_to_bytecode() {
        use tempfile::tempdir;
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = MetalDispatcher::new(cache, selector);

        // A unit built for a machine with a feature this host lacks — and the
        // absence is *checked*, not assumed.
        //
        // The premise is the whole test, and naming one feature unconditionally
        // turns the test into a description of the machine rather than of the
        // refusal: on an AVX-512 host `avx512f` is present, so a unit requiring
        // it is a unit this host *can* run, and installing it is the correct
        // behaviour — the assertion below would then be demanding a refusal of
        // something runnable. That is exactly how this test went red on an
        // AVX-512 CI runner while passing on an AVX2 one, with no code change
        // in between. Ask the host instead, and keep a name no host reports as
        // the last candidate, so the premise holds on every machine.
        let absent = ["avx512vbmi2", "avx512bitalg", "jx-absent-feature"]
            .into_iter()
            .find(|f| {
                dispatcher
                    .host_capabilities()
                    .supports(&[(*f).to_string()])
                    .is_err()
            })
            .expect("no candidate feature is absent, so no unit can be shown unrunnable")
            .to_string();
        let mut fancy = dispatcher.host_capabilities().clone();
        fancy.cpu_features = fancy
            .cpu_features
            .iter()
            .cloned()
            .chain([absent.clone()])
            .collect();
        {
            let mut cache = dispatcher.artifact_cache.lock().unwrap();
            record_cached_unit(dir.path(), &mut cache, 8, &fancy, &cached_unit_code());
        }

        // No view is registered, so the only paths are the refused unit and
        // bytecode. The refusal must be named, not swallowed.
        let err = dispatcher
            .get_or_compile(8)
            .expect_err("an unrunnable unit must not be installed");
        assert!(err.contains("func_id 8"), "{err}");
        assert!(
            err.contains(&absent),
            "the refusal must name the missing feature `{absent}`: {err}"
        );
        assert!(err.contains("JX-VM bytecode"), "the fallback must be named: {err}");
        assert!(!dispatcher.has_native_variant(8));
    }

    #[test]
    fn a_cached_unit_from_another_backend_falls_back_to_bytecode() {
        use tempfile::tempdir;
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = MetalDispatcher::new(cache, selector);

        // The same machine, the other code generator.
        let mut other = dispatcher.host_capabilities().clone();
        other.backend = if other.backend == "llvm" {
            "cranelift".to_string()
        } else {
            "llvm".to_string()
        };
        {
            let mut cache = dispatcher.artifact_cache.lock().unwrap();
            record_cached_unit(dir.path(), &mut cache, 9, &other, &cached_unit_code());
        }

        let err = dispatcher
            .get_or_compile(9)
            .expect_err("another backend's unit must not be installed");
        assert!(err.contains("func_id 9"), "{err}");
        assert!(
            err.contains("backend") || err.contains(&other.backend),
            "the refusal must name the backend mismatch: {err}"
        );
        assert!(err.contains("JX-VM bytecode"), "the fallback must be named: {err}");
        assert!(!dispatcher.has_native_variant(9));
    }

    /// Build a minimal PC-SSA view for `f(x: T) -> T { x OP const }`.
    #[cfg(feature = "llvm-backend")]
    fn scalar_view(ty: crate::backend::mssa::MType, op: crate::backend::mssa::BinOp, imm: crate::backend::mssa::ConstImm) -> PcssaFunctionView {
        use crate::backend::mssa::{PcssaInst, PcssaOp};
        use crate::ir::pcssa::block::Terminator;
        use crate::ir::pcssa::ids::{BlockId, ConstantId, InstId, ParamId, ValueId};
        use crate::ir::pcssa::value::ValueDefinition;
        use std::collections::BTreeMap;

        PcssaFunctionView {
            entry: BlockId(0),
            ret_ty: ty,
            blocks: BTreeMap::from([(BlockId(0), vec![InstId(0)])]),
            insts: BTreeMap::from([(
                InstId(0),
                PcssaInst {
                    id: InstId(0),
                    op: PcssaOp::Bin { op, ty, a: ValueId(0), b: ValueId(1) },
                    ty,
                },
            )]),
            phis: BTreeMap::new(),
            terminators: BTreeMap::from([(BlockId(0), Terminator::Return { value: Some(ValueId(2)) })]),
            value_defs: BTreeMap::from([
                (ValueId(0), ValueDefinition::Parameter(ParamId(0))),
                (ValueId(1), ValueDefinition::Constant(ConstantId(0))),
                (ValueId(2), ValueDefinition::Instruction(InstId(0))),
            ]),
            params: vec![(ValueId(0), ty)],
            constants: BTreeMap::from([(ConstantId(0), (ty, imm))]),
            edges: BTreeMap::new(),
        }
    }

    /// M3 checked direct call: compile `f(x: i64) = x + 1` through the real
    /// LLVM backend via the dispatcher and execute the native code.
    #[cfg(feature = "llvm-backend")]
    #[test]
    fn test_execute_native_int_via_llvm() {
        use crate::backend::mssa::{BinOp, ConstImm, MType};

        let cache = create_unique_test_cache("exec_int");
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = MetalDispatcher::new(cache, selector);
        dispatcher.register_pcssa_view(9, scalar_view(MType::I64, BinOp::Add, ConstImm::Int(1)));

        let v = dispatcher.execute_native(9, &[Value::Int(41)]).expect("native exec must succeed");
        assert_eq!(v, Value::Int(42), "native x+1(41) must be 42, got {v:?}");
        let v = dispatcher.execute_native(9, &[Value::Int(-1)]).expect("native exec must succeed");
        assert_eq!(v, Value::Int(0));
    }

    /// F38 native/VM integration: scalar native execution uses the VM's
    /// canonical collector, never the standalone dispatcher owner.
    #[cfg(feature = "llvm-backend")]
    #[test]
    fn f38_vm_native_scalar_entry_leases_canonical_heap_without_standalone_heap() {
        use crate::backend::mssa::{BinOp, ConstImm, MType};
        use crate::vm::bytecode::{Block,BytecodeFunction,BytecodeModule,Constant};
        use crate::vm::opcodes::Instr;
        use crate::vm::interpreter::Interpreter;
        // Function id 9 is the same proven scalar native entry used in
        // test_execute_native_int_via_llvm. Give the bytecode module that
        // index too: the native-to-VM identity must name an existing function.
        let m=BytecodeModule::new(vec![BytecodeFunction{
            name:"<main>".into(),param_count:0,register_count:1,
            constants:vec![Constant::Int(0)],
            blocks:vec![Block{instrs:vec![Instr::Const{dst:0,k:0},Instr::Ret{val:0}]}],
            handlers:vec![],markers:vec![],src_map:vec![]
        };10],9);
        crate::vm::verify::verify_module(&m).expect("bytecode identity verified");
        let cache=create_unique_test_cache("f38_vm_scalar_lease");
        let mut dispatcher=MetalDispatcher::new(cache,ProfileGuidedSelector::new());
        let mut vm=Interpreter::new();
        assert!(vm.heap.native_physical_heap().is_none(),"owner is lazy");
        let view=scalar_view(MType::I64,BinOp::Add,ConstImm::Int(1));
        let (value,verdict)=dispatcher.execute_native_with_vm_transfer(
            &m,&mut vm,&view,9,&[Value::Int(41)],0
        ).expect("scalar Metal executes with VM lease");
        assert_eq!(value,Value::Int(42));
        assert_eq!(verdict,TransferVerdict::None);
        assert!(vm.heap.native_physical_heap().is_some(),"the VM owns the native collector");
        assert!(dispatcher.standalone.heap.is_none(),"VM entry never allocates a private Metal heap");
        assert!(!NativeRuntimeScope::scope_active());
    }

    /// Native PC-SSA AllocObject + T2 own-property scalar round trip in the
    /// VM's one physical heap (NOT semantic ObjectRef adoption).
    #[cfg(feature = "llvm-backend")]
    #[test]
    fn f38_private_scalar_native_object_runs_in_vm_owned_heap() {
        use crate::vm::bytecode::{Block,BytecodeFunction,BytecodeModule,Constant};
        use crate::vm::opcodes::Instr;
        use crate::vm::interpreter::Interpreter;
        let m=BytecodeModule::new(vec![BytecodeFunction{
            name:"<main>".into(),param_count:0,register_count:1,
            constants:vec![Constant::Int(0)],
            blocks:vec![Block{instrs:vec![Instr::Const{dst:0,k:0},Instr::Ret{val:0}]}],
            handlers:vec![],markers:vec![],src_map:vec![]
        };12],11);
        crate::vm::verify::verify_module(&m).expect("verified bytecode identity");
        let cache=create_unique_test_cache("f38_vm_private_scalar");
        let mut dispatcher=MetalDispatcher::new(cache,ProfileGuidedSelector::new());
        let mut vm=Interpreter::new();
        assert!(vm.heap.native_physical_heap().is_none());
        for _ in 0..2 {
            let (value,verdict)=dispatcher.execute_native_with_vm_transfer(
                &m,&mut vm,&object_view(),11,&[],0
            ).expect("private scalar native AllocObject + own data ops");
            assert_eq!(value,Value::Float(1.5));
            assert_eq!(verdict,TransferVerdict::None);
            assert_eq!(vm.heap.active_root_count(),0);
            assert!(!NativeRuntimeScope::scope_active());
        }
        assert!(vm.heap.native_physical_heap().is_some());
        assert!(dispatcher.standalone.heap.is_none());
    }

    /// Publishing a native object without canonical adoption is still banned.
    #[cfg(feature = "llvm-backend")]
    #[test]
    fn f38_object_escape_remains_blocked_before_native_entry() {
        use crate::backend::mssa::MType;
        use crate::ir::pcssa::block::Terminator;
        use crate::ir::pcssa::ids::{BlockId,ValueId};
        use crate::vm::bytecode::{Block,BytecodeFunction,BytecodeModule,Constant};
        use crate::vm::opcodes::Instr;
        use crate::vm::interpreter::Interpreter;
        let m=BytecodeModule::new(vec![BytecodeFunction{
            name:"<main>".into(),param_count:0,register_count:1,
            constants:vec![Constant::Int(0)],
            blocks:vec![Block{instrs:vec![Instr::Const{dst:0,k:0},Instr::Ret{val:0}]}],
            handlers:vec![],markers:vec![],src_map:vec![]
        };12],11);
        let mut view=object_view();
        view.ret_ty=MType::I64;
        view.terminators.insert(BlockId(0),Terminator::Return{value:Some(ValueId(2))});
        let cache=create_unique_test_cache("f38_vm_escape_decline");
        let mut dispatcher=MetalDispatcher::new(cache,ProfileGuidedSelector::new());
        let mut vm=Interpreter::new();
        let err=dispatcher.execute_native_with_vm_transfer(&m,&mut vm,&view,11,&[],0)
            .expect_err("native object escape must require semantic adoption");
        assert!(err.contains("semantic ObjectRef adoption"),"{err}");
        assert!(dispatcher.standalone.heap.is_none());
        assert!(!NativeRuntimeScope::scope_active());
    }

    /// Scalar Float64 kernel through the dispatcher (C5 numeric semantics).
    #[cfg(feature = "llvm-backend")]
    #[test]
    fn test_execute_native_float_via_llvm() {
        use crate::backend::mssa::{BinOp, ConstImm, MType};

        let cache = create_unique_test_cache("exec_f64");
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = MetalDispatcher::new(cache, selector);
        dispatcher.register_pcssa_view(10, scalar_view(MType::F64, BinOp::Mul, ConstImm::Float(2.0f64.to_bits())));

        let v = dispatcher.execute_native(10, &[Value::Float(21.0)]).expect("native exec must succeed");
        assert_eq!(v, Value::Float(42.0), "native x*2(21) must be 42.0, got {v:?}");
        let v = dispatcher.execute_native(10, &[Value::Float(f64::NAN)]).expect("native exec must succeed");
        assert!(matches!(v, Value::Float(f) if f.is_nan()), "NaN must propagate, got {v:?}");
    }

    /// The T2 object program as a PC-SSA view: `let o = {a: 1.5}; return o.a;`.
    ///
    /// Shape 1 with a single Float64 field is what the lowerer derives for
    /// `{a: 1.5}`, and the driver runs exactly this program end to end (the
    /// e2e test in `tests/elf.rs`). The instruction sequence mirrors
    /// `src/bin/jx/llvm_entry.rs`: the allocation's shape and field-count
    /// constants, the store's bitcast of the double into its wire word, and
    /// the read's constant slot index.
    #[cfg(feature = "llvm-backend")]
    fn object_view() -> PcssaFunctionView {
        use crate::backend::mssa::{MType, PcssaInst, PcssaOp};
        use crate::ir::pcssa::block::Terminator;
        use crate::ir::pcssa::ids::{BlockId, ConstantId, InstId, ValueId};
        use crate::ir::pcssa::value::ValueDefinition;

        let alloc = runtime_helper_dispatch_id(RuntimeHelper::AllocObject);
        let store = runtime_helper_dispatch_id(RuntimeHelper::StoreRootScalar);
        let read = runtime_helper_dispatch_id(RuntimeHelper::ReadRootSlot);

        PcssaFunctionView {
            entry: BlockId(0),
            ret_ty: MType::F64,
            blocks: BTreeMap::from([(
                BlockId(0),
                vec![InstId(0), InstId(1), InstId(2), InstId(3)],
            )]),
            insts: BTreeMap::from([
                (
                    InstId(0),
                    PcssaInst {
                        id: InstId(0),
                        op: PcssaOp::HelperCall {
                            helper: alloc,
                            args: vec![ValueId(0), ValueId(1)],
                            ret: MType::I64,
                        },
                        ty: MType::I64,
                    },
                ),
                (
                    InstId(1),
                    PcssaInst {
                        id: InstId(1),
                        op: PcssaOp::Convert {
                            from: MType::F64,
                            to: MType::I64,
                            val: ValueId(5),
                            js_to_int32: false,
                        },
                        ty: MType::I64,
                    },
                ),
                (
                    InstId(2),
                    PcssaInst {
                        id: InstId(2),
                        op: PcssaOp::HelperCall {
                            helper: store,
                            args: vec![ValueId(2), ValueId(3), ValueId(4)],
                            ret: MType::I64,
                        },
                        ty: MType::Void,
                    },
                ),
                (
                    InstId(3),
                    PcssaInst {
                        id: InstId(3),
                        op: PcssaOp::HelperCall {
                            helper: read,
                            args: vec![ValueId(2), ValueId(3)],
                            ret: MType::F64,
                        },
                        ty: MType::F64,
                    },
                ),
            ]),
            phis: BTreeMap::new(),
            terminators: BTreeMap::from([(
                BlockId(0),
                Terminator::Return {
                    value: Some(ValueId(6)),
                },
            )]),
            value_defs: BTreeMap::from([
                (ValueId(0), ValueDefinition::Constant(ConstantId(0))),
                (ValueId(1), ValueDefinition::Constant(ConstantId(1))),
                (ValueId(2), ValueDefinition::Instruction(InstId(0))),
                (ValueId(3), ValueDefinition::Constant(ConstantId(2))),
                (ValueId(4), ValueDefinition::Instruction(InstId(1))),
                (ValueId(5), ValueDefinition::Constant(ConstantId(3))),
                (ValueId(6), ValueDefinition::Instruction(InstId(3))),
            ]),
            params: vec![],
            constants: BTreeMap::from([
                (ConstantId(0), (MType::I64, ConstImm::Int(1))),
                (ConstantId(1), (MType::I64, ConstImm::Int(1))),
                (ConstantId(2), (MType::I64, ConstImm::Int(0))),
                (
                    ConstantId(3),
                    (MType::F64, ConstImm::Float(1.5f64.to_bits())),
                ),
            ]),
            edges: BTreeMap::new(),
        }
    }

    /// T2 end to end in process: an admitted object unit compiles, installs
    /// the shape its emitted code allocates, and runs — the value the
    /// compiled code reads back out of the object it allocated is the value
    /// the driver prints for the same program.
    ///
    /// This is the blocker-3 proof at the level that owns the registration:
    /// the layout table the allocation shim reads and the collector's
    /// pointer mask must both name shape 1 with one non-reference field, and
    /// they must agree with each other, or `alloc_object` declines and the
    /// unit traps instead of returning 1.5.
    #[cfg(feature = "llvm-backend")]
    #[test]
    fn test_native_object_unit_registers_its_shape_and_runs() {
        use crate::runtime::layout::LayoutShapeId;

        let cache = create_unique_test_cache("obj_shape");
        let selector = ProfileGuidedSelector::new();
        let mut dispatcher = MetalDispatcher::new(cache, selector);
        dispatcher.register_pcssa_view(11, object_view());

        // Compiling installs the shape the emitted code allocates.
        dispatcher
            .get_or_compile(11)
            .expect("the object unit must compile");
        let heap = dispatcher
            .standalone.heap
            .as_ref()
            .expect("an object unit has a native heap");

        // ... in the layout table the allocation shim reads ...
        let layout = heap
            .layout_table()
            .get(LayoutShapeId(1))
            .expect("shape 1 must be registered");
        assert_eq!(layout.fields.len(), 1, "one field, got {}", layout.fields.len());
        assert_eq!(layout.fields[0].name, "f0");
        assert!(
            !layout.fields[0].is_gc_ref,
            "the Float64 field is not a GC reference"
        );

        // ... and in the collector's mask, which must agree with the layout.
        let mask = heap
            .gc()
            .native_shape_mask(1)
            .expect("the collector's mask must be registered");
        assert_eq!(mask, [false], "the mask must agree with the layout");

        // And the compiled code runs: alloc → store 1.5 → read → 1.5.
        let v = dispatcher
            .execute_native(11, &[])
            .expect("native object execution must succeed");
        assert_eq!(v, Value::Float(1.5), "got {v:?}");

        // A second run enters and leaves a fresh scope: the first call's
        // roots were released, so the second allocation is independent and
        // the unit still answers 1.5.
        let v = dispatcher
            .execute_native(11, &[])
            .expect("the second object run must succeed too");
        assert_eq!(v, Value::Float(1.5), "got {v:?}");
    }

    // =====================================================================
    // C6 generic native runtime helper ABI — `spec/native_runtime_abi.md`
    // =====================================================================

    /// Fixture helper: doubles a numeric argument, throws anything else.
    /// Declared with the exact machine signature of C6 §3.1.
    extern "C" fn fixture_double(block: *const RuntimeHelperArgs) -> i64 {
        let b = unsafe { &mut *(block as *mut RuntimeHelperArgs) };
        if b.argc != 1 {
            if !b.set_thrown(&Value::String(
                "fixture_double: expected exactly 1 argument".into(),
            )) {
                return JX_RT_FALLBACK;
            }
            return JX_RT_THROWN;
        }
        match b.arg(0) {
            Some(Value::Int(i)) => {
                b.set_ret(&Value::Int(i.wrapping_mul(2)));
                JX_RT_OK
            }
            Some(Value::Float(f)) => {
                b.set_ret(&Value::Float(f * 2.0));
                JX_RT_OK
            }
            other => {
                // Throw the value back untranslated — no synthesized error.
                match other {
                    Some(v) if b.set_thrown(&v) => JX_RT_THROWN,
                    _ => JX_RT_FALLBACK,
                }
            }
        }
    }

    /// Fixture helper: returns a status the dispatcher must reject.
    extern "C" fn fixture_unknown_status(_block: *const RuntimeHelperArgs) -> i64 {
        77
    }

    static FIXTURE_CALLED: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    /// Fixture helper: records that it was reached.
    extern "C" fn fixture_records_call(_block: *const RuntimeHelperArgs) -> i64 {
        FIXTURE_CALLED.store(true, std::sync::atomic::Ordering::SeqCst);
        JX_RT_OK
    }

    fn fixture_ptr(
        f: extern "C" fn(*const RuntimeHelperArgs) -> i64,
    ) -> *mut u8 {
        f as usize as *mut u8
    }

    #[test]
    fn test_runtime_helper_table_is_complete_and_well_formed() {
        assert_eq!(
            RUNTIME_HELPER_TABLE.len(),
            RUNTIME_HELPER_ALL.len(),
            "table and id list must never drift apart"
        );
        let mut seen_ids = std::collections::HashSet::new();
        let mut seen_symbols = std::collections::HashSet::new();
        for row in RUNTIME_HELPER_TABLE {
            assert!(seen_ids.insert(row.id), "duplicate table row for {:?}", row.id);
            assert!(seen_symbols.insert(row.symbol), "duplicate symbol {}", row.symbol);
            assert!(row.symbol.starts_with("jx_rt_"), "bad symbol {}", row.symbol);
            assert!(
                row.fixed_args >= 1 && row.fixed_args <= RUNTIME_HELPER_MAX_ARGS,
                "{} fixed arity {} outside 1..={}",
                row.symbol,
                row.fixed_args,
                RUNTIME_HELPER_MAX_ARGS
            );
            if row.variadic {
                assert!(
                    row.fixed_args < RUNTIME_HELPER_MAX_ARGS,
                    "variadic {} leaves no room for arguments",
                    row.symbol
                );
            }
        }
        for id in RUNTIME_HELPER_ALL {
            let row = runtime_helper_entry(*id).expect("every id must have a table row");
            assert_eq!(row.id, *id);
        }
    }

    #[test]
    fn test_runtime_helper_dispatch_ids_round_trip_and_never_collide() {
        assert_eq!(RUNTIME_HELPER_ID_BASE, 0x8000_0000);
        // Real func ids are small compiler-assigned numbers.
        for func_id in [0u32, 1, 7, 1_000, 1_000_000] {
            assert!(
                runtime_helper_from_dispatch_id(func_id).is_none(),
                "func_id {func_id} must not resolve as a runtime helper"
            );
        }
        for id in RUNTIME_HELPER_ALL {
            let dispatch_id = runtime_helper_dispatch_id(*id);
            assert_eq!(
                runtime_helper_from_dispatch_id(dispatch_id),
                Some(*id),
                "dispatch id round-trip failed for {id:?}"
            );
        }
    }

    #[test]
    fn test_runtime_helper_abi_is_one_pointer_in_one_status_out() {
        for id in RUNTIME_HELPER_ALL {
            let abi = runtime_helper_abi(*id);
            assert_eq!(abi.params, vec![NativeScalar::I64], "{id:?} takes one pointer");
            assert_eq!(abi.ret, NativeScalar::I64, "{id:?} returns one status");
        }
    }

    #[test]
    fn test_runtime_helper_symbol_lookup() {
        assert!(is_declared_runtime_symbol("jx_rt_to_number"));
        assert_eq!(
            runtime_helper_by_symbol("jx_rt_to_number").map(|r| r.id),
            Some(RuntimeHelper::ToNumber)
        );
        assert_eq!(runtime_helper_symbol(RuntimeHelper::GetProperty), Some("jx_rt_get_property"));
        assert!(!is_declared_runtime_symbol("jx_rt_made_up_helper"));
        assert!(!is_declared_runtime_symbol("system"));
        assert!(!is_declared_runtime_symbol(""));
    }

    #[test]
    fn test_runtime_helper_effects_are_declared() {
        let get = runtime_helper_entry(RuntimeHelper::GetProperty).unwrap();
        assert!(get.effects.may_throw && get.effects.may_run_js() && get.effects.may_allocate);
        let to_bool = runtime_helper_entry(RuntimeHelper::ToBoolean).unwrap();
        assert!(to_bool.effects.is_pure());
        let concat = runtime_helper_entry(RuntimeHelper::StringConcat).unwrap();
        assert!(concat.effects.may_allocate && !concat.effects.may_run_js());
        let call = runtime_helper_entry(RuntimeHelper::CallFunction).unwrap();
        assert!(call.variadic && call.effects.may_run_js());
    }

    #[test]
    fn test_helper_block_rejects_overflow_and_fills_slots() {
        let too_many: Vec<Value> =
            (0..=RUNTIME_HELPER_MAX_ARGS).map(|i| Value::Int(i as i32)).collect();
        match RuntimeHelperArgs::new(&too_many).unwrap_err() {
            RuntimeHelperError::Fallback(msg) => assert!(
                msg.contains(&format!("at most {RUNTIME_HELPER_MAX_ARGS}")),
                "{msg}"
            ),
            other => panic!("expected fallback, got {other:?}"),
        }
        let block = RuntimeHelperArgs::new(&[Value::Int(7)]).expect("one arg fits");
        assert_eq!(block.argc, 1);
        assert_eq!(block.words[0], 7);
        assert_eq!(block.tags[0], WIRE_INT32);
        assert_eq!(block.arg(0), Some(Value::Int(7)));
        assert_eq!(block.arg_word(0), Some(7));
        // Unset result slots decode as `undefined`, never as a guess.
        assert_eq!(block.ret_tag, WIRE_UNDEFINED);
        assert_eq!(block.ret_value(), Some(Value::Undefined));
        assert_eq!(block.thrown_value(), Some(Value::Undefined));
        // A slot past `argc` is absent, not zero.
        assert_eq!(block.arg(1), None);
        assert_eq!(block.arg_word(1), None);
    }

    #[test]
    fn test_helper_wire_codec_round_trips_every_representable_value() {
        for v in [
            Value::Undefined,
            Value::Null,
            Value::Bool(false),
            Value::Bool(true),
            Value::Int(0),
            Value::Int(-1),
            Value::Int(i32::MAX),
            Value::Int(i32::MIN),
            Value::Float(0.5),
            Value::Float(-0.0),
            // `Float` and `Number` share one machine representation and one
            // wire tag, so the round trip preserves the double, not which
            // side of the VM/generic split produced it.
            Value::Float(f64::INFINITY),
            Value::Number(0.5),
        ] {
            let (word, tag) = encode_wire(&v)
                .unwrap_or_else(|| panic!("{v:?} must have a wire representation"));
            let decoded = decode_wire(word, tag).unwrap_or_else(|| panic!("{v:?} must decode"));
            // `Float` and `Number` share one machine representation and one
            // wire tag, so the round trip preserves the double, not which
            // side of the VM/generic split produced it. Everything else is
            // compared as a value.
            match (&v, &decoded) {
                (Value::Float(a) | Value::Number(a), Value::Float(b) | Value::Number(b)) => {
                    assert_eq!(a.to_bits(), b.to_bits(), "{v:?}");
                }
                _ => assert_eq!(decoded, v, "{v:?}"),
            }
        }
    }

    #[test]
    fn test_helper_wire_codec_rejects_values_with_no_representation() {
        for v in [
            Value::Symbol(1),
            Value::Closure { func: 0, env: 0 },
            Value::TdzSentinel,
        ] {
            assert!(
                encode_wire(&v).is_none(),
                "{v:?} must not be encodable: a native unit needing it stays on the JX-VM path"
            );
        }
    }

    #[test]
    fn test_helper_wire_codec_round_trips_strings_and_negative_ints() {
        // A negative int must survive the round trip: the word is the
        // zero-extended u32 pattern, so `-1` is `0xffff_ffff` and not
        // `u64::MAX` (which is not a valid i32 word and would not decode).
        for v in [Value::Int(-1), Value::Int(i32::MIN), Value::Int(i32::MAX)] {
            let (word, tag) = encode_wire(&v).expect("representable");
            assert_eq!(tag, WIRE_INT32);
            assert_eq!(decode_wire(word, tag), Some(v.clone()), "{v:?}");
        }
        // Strings intern, so the same message decodes to an equal value and
        // costs one table entry however often it is thrown. A UTF-16 string
        // comes back as a `String` carrying the same code units: the wire has
        // one string tag, and the units themselves are what must survive.
        for (v, expected) in [
            (Value::String(String::new().into()), Value::String(String::new().into())),
            (
                Value::String("fixture_double: expected exactly 1 argument".into()),
                Value::String("fixture_double: expected exactly 1 argument".into()),
            ),
            (
                Value::Utf16String(vec![0x61, 0x42, 0x00].into()),
                Value::String("aB\0".into()),
            ),
        ] {
            let (word, tag) = encode_wire(&v).expect("representable");
            assert_eq!(tag, WIRE_STRING);
            assert_eq!(decode_wire(word, tag), Some(expected), "{v:?}");
        }
        // An ill-formed string (lone surrogate) is promoted lossily: the
        // surrogate cannot survive a UTF-8 round trip, and a readable
        // message beats no message. The contract pinned here is the *shape*
        // of the loss — it comes back as a `String` produced by
        // `from_utf16_lossy`, never as a `Utf16String` claiming to still hold
        // the original units — not a hand-copied replacement character.
        let ill = Value::Utf16String(vec![0x61, 0xd8, 0x00].into());
        let (word, tag) = encode_wire(&ill).expect("representable");
        let promoted = String::from_utf16_lossy(&[0x61, 0xd8, 0x00]);
        match decode_wire(word, tag) {
            Some(Value::String(s)) => {
                assert_eq!(s, promoted);
                assert_eq!(
                    s.encode_utf16().collect::<Vec<u16>>(),
                    vec![0x61, 0xd8, 0x00],
                    "a lone surrogate must not survive as the same code unit"
                );
            }
            other => panic!("expected a promoted String, got {other:?}"),
        }
        let a = intern_wire_string("same message");
        let b = intern_wire_string("same message");
        assert_eq!(a, b, "interning must de-duplicate");
        assert_ne!(intern_wire_string(""), 0, "index 0 is reserved");
    }

    #[test]
    fn test_helper_block_declines_a_value_it_cannot_encode() {
        // A closure has no wire form at all: it names a function plus an
        // environment arena, neither of which a native unit can hold.
        match RuntimeHelperArgs::new(&[Value::Closure { func: 0, env: 0 }]).unwrap_err() {
            RuntimeHelperError::Fallback(msg) => {
                assert!(msg.contains("no native wire representation"), "{msg}")
            }
            other => panic!("expected fallback, got {other:?}"),
        }
    }

    #[test]
    fn test_helper_block_int_word_outside_i32_range_fails_closed() {
        // A raw word tagged INT32 that does not fit i32 must not decode into a
        // silently truncated value.
        assert_eq!(decode_wire(0x1_0000_0000, WIRE_INT32), None);
        assert_eq!(decode_wire(u64::MAX, WIRE_INT32), None);
    }

    #[test]
    fn test_helper_arg_kinds_cover_exactly_the_shimmed_family() {
        use HelperArgKind::{Raw, Tagged};
        // Every row with a pinned encoding, and the encoding itself.
        for (id, kinds) in [
            (RuntimeHelper::AllocObject, &[Raw, Raw][..]),
            (RuntimeHelper::PinRoot, &[Raw][..]),
            (RuntimeHelper::SameRootObject, &[Raw, Raw][..]),
            (RuntimeHelper::ReadRootSlot, &[Raw, Raw][..]),
            (RuntimeHelper::StoreRootScalar, &[Raw, Raw, Tagged][..]),
            (RuntimeHelper::StoreRootReference, &[Raw, Raw, Raw][..]),
            (RuntimeHelper::LoadRootReference, &[Raw, Raw][..]),
            (RuntimeHelper::ReleaseRoot, &[Raw][..]),
            // The C2 runtime shape guard's read: one raw root handle in, the
            // object's own header shape id out.
            (RuntimeHelper::RootShape, &[Raw][..]),
            // C6 §6: the callee is a scope-owned root handle and `this` is a
            // tagged JS value. The variadic tail is deliberately NOT pinned —
            // its length belongs to the call site, so it is declared by
            // `helper_wire_arity` and carried by the argc/args-pointer
            // header instead of by a static slice.
            (RuntimeHelper::CallFunction, &[Raw, Tagged][..]),
        ] {
            assert_eq!(
                helper_arg_kinds(id),
                Some(kinds),
                "{id:?} wire encoding drifted"
            );
        }
        // Every other row is unspecified: the lowering declines rather than
        // guessing a tag.
        for id in RUNTIME_HELPER_ALL {
            if matches!(
                id,
                RuntimeHelper::AllocObject
                    | RuntimeHelper::PinRoot
                    | RuntimeHelper::SameRootObject
                    | RuntimeHelper::ReadRootSlot
                    | RuntimeHelper::StoreRootScalar
                    | RuntimeHelper::StoreRootReference
                    | RuntimeHelper::LoadRootReference
                    | RuntimeHelper::ReleaseRoot
                    | RuntimeHelper::RootShape
                    | RuntimeHelper::CallFunction
            ) {
                continue;
            }
            assert_eq!(
                helper_arg_kinds(*id),
                None,
                "{id:?} has a wire encoding but no shim to honour it"
            );
        }
        // The invariant the message above claims, checked directly: a pinned
        // encoding is a promise the shim must keep, so the row must resolve
        // through the in-process registry. `CallFunction`'s shim keeps it by
        // validating its fixed slots and declining — see `jx_rt_call`.
        for id in [
            RuntimeHelper::AllocObject,
            RuntimeHelper::PinRoot,
            RuntimeHelper::SameRootObject,
            RuntimeHelper::ReadRootSlot,
            RuntimeHelper::StoreRootScalar,
            RuntimeHelper::StoreRootReference,
            RuntimeHelper::LoadRootReference,
            RuntimeHelper::ReleaseRoot,
            RuntimeHelper::RootShape,
            RuntimeHelper::CallFunction,
        ] {
            let symbol = runtime_helper_symbol(id)
                .unwrap_or_else(|| panic!("{id:?} pins an encoding but has no symbol"));
            assert!(
                has_runtime_helper_shim(symbol),
                "{id:?} pins a wire encoding but {symbol} has no shim"
            );
        }
    }

    #[test]
    fn test_helper_arg_kinds_never_exceed_the_block() {
        for id in RUNTIME_HELPER_ALL {
            if let Some(kinds) = helper_arg_kinds(*id) {
                assert!(
                    kinds.len() <= RUNTIME_HELPER_MAX_ARGS,
                    "{id:?} specifies more slots than the block holds"
                );
            }
        }
    }

    #[test]
    fn test_helper_wire_arity_matches_the_pinned_family() {
        // Fixed counts agree with `helper_arg_kinds`, and only the two
        // call-shaped rows are variadic.
        for id in RUNTIME_HELPER_ALL {
            let Some((fixed, variadic)) = helper_wire_arity(*id) else {
                assert_eq!(
                    helper_arg_kinds(*id),
                    None,
                    "{id:?} declares an arity but no wire encoding"
                );
                continue;
            };
            let kinds = helper_arg_kinds(*id)
                .unwrap_or_else(|| panic!("{id:?} declares an arity but no wire encoding"));
            assert_eq!(
                kinds.len(),
                fixed,
                "{id:?} arity disagrees with its pinned fixed slots"
            );
            // The table row is the other statement of the same fact; the two
            // must not drift apart.
            let row = runtime_helper_entry(*id).expect("row");
            assert_eq!(row.fixed_args, fixed, "{id:?} table row drifted");
            assert_eq!(row.variadic, variadic, "{id:?} table row drifted");
        }
        assert_eq!(
            helper_wire_arity(RuntimeHelper::CallFunction),
            Some((2, true)),
            "CallFunction is the variadic call row"
        );
        // A variadic helper's fixed header must leave room for the tail
        // header (argc + args pointer) inside the block: 2 fixed + 2 header
        // slots, not 2 fixed + an unbounded tail.
        let (fixed, variadic) = helper_wire_arity(RuntimeHelper::CallFunction).unwrap();
        assert!(variadic);
        assert!(
            fixed + 2 <= RUNTIME_HELPER_MAX_ARGS,
            "the tail header must fit in the block alongside the fixed slots"
        );
    }

    #[test]
    fn test_jx_rt_call_declines_a_header_that_promises_no_buffer() {
        // A non-zero argc with a null args pointer is a malformed encoding:
        // the caller promised arguments it did not provide. The shim must
        // decline it rather than treat it as a zero-argument call.
        let mut block = RuntimeHelperArgs {
            words: [0; RUNTIME_HELPER_MAX_ARGS],
            tags: [WIRE_UNDEFINED; RUNTIME_HELPER_MAX_ARGS],
            argc: 4,
            ret: 0,
            ret_tag: WIRE_UNDEFINED,
            thrown: 0,
            thrown_tag: WIRE_UNDEFINED,
        };
        block.words[0] = 7; // callee handle
        block.tags[0] = WIRE_UNDEFINED; // Raw
        block.words[1] = 0; // this = undefined
        block.tags[1] = WIRE_UNDEFINED;
        block.words[2] = 3; // argc = 3 tail arguments...
        block.words[3] = 0; // ...and no buffer to hold them
        assert_eq!(jx_rt_call(&block), JX_RT_FALLBACK);

        // The same header with a buffer present is a well-formed encoding of
        // a three-argument call, which still declines — the shim performs no
        // call — but for the C1 reason, not the malformed one.
        let mut tail = [0u64; 2];
        block.words[3] = tail.as_mut_ptr() as u64;
        assert_eq!(jx_rt_call(&block), JX_RT_FALLBACK);
    }

    #[test]
    fn test_unresolved_helper_falls_back_cleanly_for_every_row() {
        let cache = create_unique_test_cache("helpers_unresolved");
        let dispatcher = MetalDispatcher::new(cache, ProfileGuidedSelector::new());
        for id in RUNTIME_HELPER_ALL {
            let err = dispatcher
                .execute_runtime_helper(*id, &[])
                .expect_err("no shim exists yet: every row must fall back");
            match err {
                RuntimeHelperError::Fallback(msg) => {
                    assert!(msg.contains("falling back to JX-VM bytecode"), "{msg}");
                    assert!(
                        msg.contains(runtime_helper_symbol(*id).unwrap()),
                        "{msg}"
                    );
                }
                other => panic!("expected a fallback for {id:?}, got {other:?}"),
            }
            assert!(!dispatcher.has_runtime_helper(*id));
        }
    }

    #[test]
    fn test_dispatch_table_entry_is_called_through_the_helper_abi() {
        let cache = create_unique_test_cache("helpers_hit");
        let mut dispatcher = MetalDispatcher::new(cache, ProfileGuidedSelector::new());
        dispatcher.register_runtime_helper(RuntimeHelper::ToNumber, fixture_ptr(fixture_double));
        assert!(dispatcher.has_runtime_helper(RuntimeHelper::ToNumber));
        assert_eq!(
            dispatcher.resolve_runtime_helper(RuntimeHelper::ToNumber),
            Some(fixture_ptr(fixture_double) as usize)
        );

        let v = dispatcher
            .execute_runtime_helper(RuntimeHelper::ToNumber, &[Value::Int(21)])
            .expect("fixture must be called");
        assert_eq!(v, Value::Int(42), "fixture doubles its argument");
        let v = dispatcher
            .execute_runtime_helper(RuntimeHelper::ToNumber, &[Value::Float(0.5)])
            .expect("fixture must be called");
        assert_eq!(v, Value::Float(1.0));

        // Unregistering restores the clean fallback.
        dispatcher.unregister_runtime_helper(RuntimeHelper::ToNumber);
        assert!(!dispatcher.has_runtime_helper(RuntimeHelper::ToNumber));
        assert!(matches!(
            dispatcher
                .execute_runtime_helper(RuntimeHelper::ToNumber, &[Value::Int(1)])
                .unwrap_err(),
            RuntimeHelperError::Fallback(_)
        ));
    }

    #[test]
    fn test_helper_thrown_status_carries_the_tagged_value() {
        let cache = create_unique_test_cache("helpers_throw");
        let mut dispatcher = MetalDispatcher::new(cache, ProfileGuidedSelector::new());
        // A variadic row (CallFunction: 2 fixed + extra args) lets the call
        // reach the fixture with an arity the fixture itself rejects.
        dispatcher.register_runtime_helper(RuntimeHelper::CallFunction, fixture_ptr(fixture_double));
        match dispatcher
            .execute_runtime_helper(
                RuntimeHelper::CallFunction,
                &[Value::Int(1), Value::Int(2), Value::Int(3)],
            )
            .unwrap_err()
        {
            RuntimeHelperError::Thrown(v) => {
                assert!(matches!(v, Value::String(ref s) if s.contains("fixture_double")), "{v:?}")
            }
            other => panic!("expected Thrown, got {other:?}"),
        }
        // A non-numeric value is thrown back untranslated — no synthesized error.
        dispatcher.register_runtime_helper(RuntimeHelper::ToNumber, fixture_ptr(fixture_double));
        match dispatcher
            .execute_runtime_helper(RuntimeHelper::ToNumber, &[Value::Bool(true)])
            .unwrap_err()
        {
            RuntimeHelperError::Thrown(v) => assert_eq!(v, Value::Bool(true)),
            other => panic!("expected Thrown, got {other:?}"),
        }
    }

    #[test]
    fn test_helper_unknown_status_falls_back() {
        let cache = create_unique_test_cache("helpers_status");
        let mut dispatcher = MetalDispatcher::new(cache, ProfileGuidedSelector::new());
        dispatcher.register_runtime_helper(
            RuntimeHelper::StringLength,
            fixture_ptr(fixture_unknown_status),
        );
        match dispatcher
            .execute_runtime_helper(RuntimeHelper::StringLength, &[Value::Int(3)])
            .unwrap_err()
        {
            RuntimeHelperError::Fallback(msg) => {
                assert!(msg.contains("unknown status 77"), "{msg}");
                assert!(msg.contains("falling back to JX-VM bytecode"), "{msg}");
            }
            other => panic!("expected Fallback, got {other:?}"),
        }
    }

    #[test]
    fn test_helper_arity_is_checked_before_the_call() {
        use std::sync::atomic::Ordering;
        let cache = create_unique_test_cache("helpers_arity");
        let mut dispatcher = MetalDispatcher::new(cache, ProfileGuidedSelector::new());
        dispatcher.register_runtime_helper(RuntimeHelper::ToBoolean, fixture_ptr(fixture_records_call));
        FIXTURE_CALLED.store(false, Ordering::SeqCst);

        // ToBoolean is fixed-arity 1 and non-variadic: two arguments must be
        // rejected before any pointer is built.
        match dispatcher
            .execute_runtime_helper(RuntimeHelper::ToBoolean, &[Value::Int(1), Value::Int(2)])
            .unwrap_err()
        {
            RuntimeHelperError::Fallback(msg) => assert!(msg.contains("exactly 1"), "{msg}"),
            other => panic!("expected Fallback, got {other:?}"),
        }
        match dispatcher
            .execute_runtime_helper(RuntimeHelper::ToBoolean, &[])
            .unwrap_err()
        {
            RuntimeHelperError::Fallback(msg) => assert!(msg.contains("at least 1"), "{msg}"),
            other => panic!("expected Fallback, got {other:?}"),
        }
        assert!(
            !FIXTURE_CALLED.load(Ordering::SeqCst),
            "a rejected arity must never reach the helper"
        );

        // The matching arity does reach it.
        let v = dispatcher
            .execute_runtime_helper(RuntimeHelper::ToBoolean, &[Value::Int(0)])
            .expect("matching arity must call the helper");
        assert_eq!(v, Value::Undefined, "fixture leaves ret untouched");
        assert!(FIXTURE_CALLED.load(Ordering::SeqCst));
    }

    #[test]
    fn test_helper_dispatch_ids_do_not_shadow_real_functions() {
        let cache = create_unique_test_cache("helpers_ids");
        let mut dispatcher = MetalDispatcher::new(cache, ProfileGuidedSelector::new());
        dispatcher.register_runtime_helper(RuntimeHelper::ToNumber, fixture_ptr(fixture_double));
        // A real function id must not resolve through the helper range.
        assert!(dispatcher.native_dispatch.get(7).is_none());
        assert!(dispatcher.resolve_runtime_helper(RuntimeHelper::ToNumber).is_some());
        assert!(dispatcher.native_dispatch.get(runtime_helper_dispatch_id(RuntimeHelper::ToNumber)).is_some());
    }

    /// The process-symbol resolution path itself (C6 §7 step 2). libc's own
    /// symbols are in the global scope, so this does not depend on Rust
    /// export flags; the positive `jx_rt_*` case lands with the shims
    /// (C6 §8 item 1).
    #[cfg(unix)]
    #[test]
    fn test_resolve_runtime_symbol_uses_the_process_symbol_table() {
        assert!(resolve_runtime_symbol("malloc").is_some(), "dlsym path must work");
        assert!(resolve_runtime_symbol("jx_rt_no_such_helper_symbol").is_none());
        assert!(resolve_runtime_symbol("").is_none());
    }

    // -- P0: the native object/root family over the canonical physical heap --
    //
    // Every case below drives the `extern "C"` shims, which is the ONLY
    // surface compiled Metal code has. Nothing here reaches into the scope's
    // private methods: what is being proven is the ABI a real native unit
    // uses, not a Rust API that native code cannot call.

    /// A heap configured so a moving collection is reachable from INSIDE a
    /// native scope: a small nursery, promotion on the first survival, and no
    /// soft allocation threshold (so the only trigger is the semispace end —
    /// exactly what a long native region hits).
    fn moving_native_heap() -> NativeHeap {
        NativeHeap::with_config(crate::gc::generational::GcConfig {
            nursery_size: 1 << 16,
            old_gen_size: 1 << 20,
            promotion_threshold: 1,
            allocation_threshold: 0,
            major_threshold: 0,
            compaction_threshold: 0.0,
            ..Default::default()
        })
    }

    /// `(scalar: non-reference, next: reference)` — the ordinary shape the
    /// canonical owner's own tests use.
    fn ordinary_shape_id(heap: &mut NativeHeap) -> u32 {
        heap.define_shape("Ordinary", &[("scalar", false), ("next", true)]).0
    }

    /// A ~4 KB all-scalar shape, used to fill the nursery from inside a scope.
    fn filler_shape_id(heap: &mut NativeHeap) -> u32 {
        heap.define_shape("Filler", &[("f", false); 512]).0
    }

    /// Call a shim exactly as compiled code does: one pointer to an argument
    /// block in, one status word out. The block is built from raw words
    /// because that is what the lowering emits — no tagged JS value is
    /// involved in the object family at all.
    fn shim(symbol: &str, args: &[u64]) -> (i64, RuntimeHelperArgs) {
        assert!(args.len() <= RUNTIME_HELPER_MAX_ARGS, "block overflow");
        let mut block = RuntimeHelperArgs {
            words: [0; RUNTIME_HELPER_MAX_ARGS],
            tags: [WIRE_UNDEFINED; RUNTIME_HELPER_MAX_ARGS],
            argc: args.len() as u64,
            ret: 0,
            ret_tag: WIRE_UNDEFINED,
            thrown: 0,
            thrown_tag: WIRE_UNDEFINED,
        };
        block.words[..args.len()].copy_from_slice(args);
        let addr = helper_shim_address(symbol).unwrap_or_else(|| panic!("{symbol} must have a shim"));
        let f: extern "C" fn(*const RuntimeHelperArgs) -> i64 =
            unsafe { std::mem::transmute(addr as *const ()) };
        let status = f(&block);
        (status, block)
    }

    /// Allocate one ordinary object and return its root handle.
    fn alloc_ordinary(shape_id: u32) -> u64 {
        let (status, block) = shim("jx_rt_alloc_object", &[u64::from(shape_id), 2]);
        assert_eq!(status, JX_RT_OK, "allocation must succeed");
        block.ret_root().expect("allocation must issue a root handle")
    }

    /// F38: the VM and native region share ONE physical collector, not the
    /// dispatcher's standalone heap. Independent canonical+physical receipts
    /// survive forced nursery GC; scope aliases compare by object identity.
    #[test]
    fn f38_vm_lease_paired_roots_survive_moving_nursery_and_preserve_js_property() {
        use crate::reference::interpreter::Value;
        use crate::vm::interpreter::Interpreter;
        let mut vm = Interpreter::new();
        let recv = vm.vm_new_object().expect("allocate a canonical VM object");
        let obj = recv.as_object().expect("VM object identity");
        assert!(vm.vm_set_prop(recv.clone(),Value::String("x".into()),Value::Int(42)).unwrap());
        let mut lease = NativeVmHeapLease::new(&mut vm.heap);
        let (canonical, physical) = lease.pin_existing(obj).expect("root semantic + physical identity");
        assert_eq!(lease.receipt_count(), 1);
        {
            let _scope = NativeRuntimeScope::enter(lease.physical_heap()).expect("lease enters VM owner");
            let a = run_in_scope(|scope| scope.pin_existing_physical_alias(physical)).unwrap();
            let b = run_in_scope(|scope| scope.pin_existing_physical_alias(physical)).unwrap();
            let (status,block) = shim("jx_rt_same_root_object", &[a,b]);
            assert_eq!(status,JX_RT_OK);
            assert_eq!(block.ret,1,"two roots denote the same canonical object");
            let before = run_in_scope(|scope| {
                let h=scope.root_of(a)?;
                let p=unsafe { &*scope.heap }.resolve_native_handle(h)?;
                Some(p.as_ptr() as usize)
            }).unwrap();
            // A real moving nursery collection while the native scope is
            // active; no guest VM reentry occurs under the exclusive borrow.
            let after = run_in_scope(|scope| {
                unsafe { &mut *scope.heap }.collect_nursery();
                let h=scope.root_of(a)?;
                let p=unsafe { &*scope.heap }.resolve_native_handle(h)?;
                Some(p.as_ptr() as usize)
            }).unwrap();
            assert_ne!(before,after,"the real GC must relocate the object");
            let (status,block) = shim("jx_rt_same_root_object", &[a,b]);
            assert_eq!(status,JX_RT_OK);
            assert_eq!(block.ret,1,"identity survives relocation");
            assert_eq!(NativeRuntimeScope::active_root_count(),2);
        }
        // The semantic pinned receipt still resolves to exactly the same
        // ObjectRef after GC, not a native slot number reinterpreted as JS.
        assert_eq!(lease.semantic.resolve_root(canonical),Some(obj));
        drop(lease);
        assert_eq!(vm.heap.active_root_count(),0);
        assert_eq!(vm.vm_get_prop(recv,Value::String("x".into())).unwrap(),Value::Int(42),
            "JS property remains readable after native GC and root release");
    }

    /// Native-requested allocation creates a *new* canonical JS object,
    /// unlike pin_existing (which can only alias an old one). All three
    /// names continue to identify one object after a REAL moving collection.
    #[test]
    fn f38_canonical_born_object_survives_native_gc_and_vm_property_roundtrip() {
        use crate::reference::interpreter::Value;
        use crate::vm::interpreter::Interpreter;
        let mut vm = Interpreter::new();
        let proto = vm.object_prototype();
        let proto_receipt = vm.heap.pin_root(proto).expect("VM prototype root");
        let born;
        {
            let mut lease = NativeVmHeapLease::new(&mut vm.heap);
            let (object, semantic, physical) = lease.allocate_ordinary(Some(proto_receipt))
                .expect("canonical born allocation");
            born = object;
            assert_eq!(crate::runtime::object::proto_of(lease.semantic.get(object)),Some(proto));
            let (semantic_alias, physical_alias) = lease.pin_existing(object).expect("two independently rooted views");
            assert_eq!(lease.semantic.same_root_object(semantic,semantic_alias),Some(true));
            assert_eq!(lease.receipt_count(),2);
            {
                let _scope = NativeRuntimeScope::enter(lease.physical_heap()).expect("canonical runtime scope");
                let first = run_in_scope(|scope| scope.pin_existing_physical_alias(physical)).unwrap();
                let second = run_in_scope(|scope| scope.pin_existing_physical_alias(physical_alias)).unwrap();
                let (status,block) = shim("jx_rt_same_root_object", &[first,second]);
                assert_eq!((status,block.ret),(JX_RT_OK,1));
                let before = run_in_scope(|scope| {
                    let root=scope.root_of(first)?;
                    Some(unsafe { &*scope.heap }.resolve_native_handle(root)?.as_ptr() as usize)
                }).unwrap();
                let after = run_in_scope(|scope| {
                    unsafe { &mut *scope.heap }.collect_nursery();
                    let root=scope.root_of(first)?;
                    Some(unsafe { &*scope.heap }.resolve_native_handle(root)?.as_ptr() as usize)
                }).unwrap();
                assert_ne!(before,after,"forced nursery GC must relocate the new object");
                let (status,block) = shim("jx_rt_same_root_object", &[first,second]);
                assert_eq!((status,block.ret),(JX_RT_OK,1));
            }
            assert_eq!(lease.semantic.resolve_root(semantic),Some(object));
            assert_eq!(lease.semantic.resolve_root(semantic_alias),Some(object));
        }
        assert_eq!(vm.heap.active_root_count(),1,"only the caller's prototype receipt remains");
        assert!(vm.heap.release_root(proto_receipt));
        let value=Value::Object(born);
        assert_eq!(vm.vm_set_prop(value.clone(),Value::String("answer".into()),Value::Int(42)).unwrap(),true);
        assert_eq!(vm.vm_get_prop(value.clone(),Value::String("answer".into())).unwrap(),Value::Int(42));
        assert_eq!(value,Value::Object(born),"the returned VM identity must be unchanged");
    }

    #[test]
    fn f38_native_requested_allocation_rejects_foreign_and_released_prototypes() {
        use crate::vm::interpreter::Interpreter;
        let mut own=Interpreter::new();
        let mut foreign=Interpreter::new();
        let p=foreign.object_prototype();
        let foreign_root=foreign.heap.pin_root(p).unwrap();
        let before=own.heap.object_count();
        {
            let mut lease=NativeVmHeapLease::new(&mut own.heap);
            assert!(lease.allocate_ordinary(Some(foreign_root)).is_err(),"wrong owner must reject");
            assert_eq!(lease.semantic.object_count(),before,"no allocation on rejected receipt");
            assert_eq!(lease.receipt_count(),0);
        }
        assert!(foreign.heap.release_root(foreign_root));
        {
            let mut lease=NativeVmHeapLease::new(&mut foreign.heap);
            assert!(lease.allocate_ordinary(Some(foreign_root)).is_err(),"released generation must reject");
            assert_eq!(lease.receipt_count(),0);
            let (created,root,_) = lease.allocate_ordinary(None).expect("null-prototype ordinary object");
            assert_eq!(crate::runtime::object::proto_of(lease.semantic.get(created)),None);
            assert_eq!(lease.semantic.resolve_root(root),Some(created));
        }
        assert_eq!(foreign.heap.active_root_count(),0);
    }

    #[test]
    fn f38_canonical_shape_install_is_idempotent_and_rejects_conflicts() {
        use crate::vm::interpreter::Interpreter;
        let mut vm=Interpreter::new();
        let mut lease=NativeVmHeapLease::new(&mut vm.heap);
        let original=NativeShapeEvidence{shape_id:7,slots:vec![Some(false),Some(true)]};
        MetalDispatcher::register_native_shapes_into(lease.physical_heap(),&[original])
            .expect("first canonical shape registration");
        MetalDispatcher::register_native_shapes_into(lease.physical_heap(),&[
            NativeShapeEvidence{shape_id:7,slots:vec![Some(false),Some(true)]}
        ]).expect("identical mask and layout are idempotent");
        let conflict=MetalDispatcher::register_native_shapes_into(lease.physical_heap(),&[
            NativeShapeEvidence{shape_id:7,slots:vec![Some(true),Some(false)]}
        ]).expect_err("same ID must never acquire a different reference mask");
        assert!(conflict.contains("conflicts"),"{conflict}");
        let reserved=MetalDispatcher::register_native_shapes_into(lease.physical_heap(),&[
            NativeShapeEvidence{
                shape_id:u32::from(crate::gc::generational::INTERNAL_WEAKMAP_SHAPE_ID)-1,
                slots:vec![Some(false)]
            }
        ]).expect_err("reserved VM physical payload shape must be rejected");
        assert!(reserved.contains("reserved"),"{reserved}");
    }

    #[test]
    fn f38_vm_lease_refuses_unbacked_semantic_objects_and_releases_every_receipt() {
        use crate::vm::interpreter::Interpreter;
        let mut vm = Interpreter::new();
        let shape = vm.heap.create_shape("F38NonMigrated".into(),vec![],vec![],0,crate::ir::types::ElemKind::PackedObject);
        let obj = vm.heap.allocate(shape,0);
        let mut lease=NativeVmHeapLease::new(&mut vm.heap);
        assert!(lease.pin_existing(obj).is_err(),"non-migrated object has no physical identity");
        assert_eq!(lease.receipt_count(),0);
        assert_eq!(lease.semantic.active_root_count(),0);
        assert!(!NativeRuntimeScope::scope_active());
    }

    #[test]
    fn test_native_scope_allocates_zeroed_slots_and_round_trips_a_scalar() {
        let mut heap = moving_native_heap();
        let shape = ordinary_shape_id(&mut heap);
        let _guard = NativeRuntimeScope::enter(&mut heap).expect("first scope");
        let obj = alloc_ordinary(shape);
        assert_ne!(obj, 0, "handle 0 permanently means \"no object\"");

        // A fresh object's scalar slot is the shape's declared zero value and
        // comes back as an unboxed machine word, never as an invented value.
        let (status, block) = shim("jx_rt_read_root_slot", &[obj, 0]);
        assert_eq!(status, JX_RT_OK);
        assert_eq!(block.ret_tag, WIRE_RAW);
        assert_eq!(block.ret, 0);

        // A fresh reference slot is null: there is no root to hand back and no
        // word to invent, so the shim declines rather than reporting 0.
        assert_eq!(shim("jx_rt_read_root_slot", &[obj, 1]).0, JX_RT_FALLBACK);

        // Store 42 into the scalar slot and read it back.
        assert_eq!(shim("jx_rt_store_root_scalar", &[obj, 0, 42]).0, JX_RT_OK);
        let (status, block) = shim("jx_rt_read_root_slot", &[obj, 0]);
        assert_eq!(status, JX_RT_OK);
        assert_eq!(block.ret_tag, WIRE_RAW);
        assert_eq!(block.ret, 42);

        // The collector's own mask decides which store a slot accepts. Neither
        // a scalar store into a reference slot nor a reference store into a
        // scalar slot may silently retype the field.
        assert_eq!(shim("jx_rt_store_root_scalar", &[obj, 1, 42]).0, JX_RT_FALLBACK);
        assert_eq!(shim("jx_rt_store_root_reference", &[obj, 0, obj]).0, JX_RT_FALLBACK);

        // An unknown shape, a wrong field count and an out-of-range slot all
        // decline instead of guessing a layout.
        assert_eq!(shim("jx_rt_alloc_object", &[u64::from(shape), 3]).0, JX_RT_FALLBACK);
        assert_eq!(shim("jx_rt_alloc_object", &[9999, 2]).0, JX_RT_FALLBACK);
        assert_eq!(shim("jx_rt_read_root_slot", &[obj, 2]).0, JX_RT_FALLBACK);

        // Identity is logical, not token equality: a second allocation is a
        // different object even though every field value matches.
        let other = alloc_ordinary(shape);
        let (status, block) = shim("jx_rt_same_root_object", &[obj, other]);
        assert_eq!(status, JX_RT_OK);
        assert_eq!(block.ret_tag, WIRE_BOOL);
        assert_eq!(block.ret, 0, "two allocations are never the same object");
        let (status, block) = shim("jx_rt_same_root_object", &[obj, obj]);
        assert_eq!(status, JX_RT_OK);
        assert_eq!(block.ret, 1);
    }

    #[test]
    fn test_native_scope_reference_store_is_a_barrier_point_and_survives_a_move() {
        let mut heap = moving_native_heap();
        let ordinary = ordinary_shape_id(&mut heap);
        let filler = filler_shape_id(&mut heap);
        let _guard = NativeRuntimeScope::enter(&mut heap).expect("first scope");

        let owner = alloc_ordinary(ordinary);
        let child = alloc_ordinary(ordinary);
        assert_eq!(shim("jx_rt_store_root_scalar", &[child, 0, 998]).0, JX_RT_OK);

        // Storing the child into the owner's reference slot is the write
        // barrier point: the canonical owner validates the field's mask and
        // the child root, then applies its own remembered-set/SATB barrier.
        assert_eq!(shim("jx_rt_store_root_reference", &[owner, 1, child]).0, JX_RT_OK);

        // Loading it back yields a FRESH independent root for the same payload.
        let (status, block) = shim("jx_rt_load_root_reference", &[owner, 1]);
        assert_eq!(status, JX_RT_OK);
        let loaded = block.ret_root().expect("a reference load must root");
        assert_ne!(loaded, child, "each load issues its own root");
        let (status, block) = shim("jx_rt_same_root_object", &[child, loaded]);
        assert_eq!(status, JX_RT_OK);
        assert_eq!(block.ret, 1, "the loaded root denotes the same object");

        // A scalar slot issues no root: there is nothing to hand back.
        assert_eq!(shim("jx_rt_load_root_reference", &[owner, 0]).0, JX_RT_FALLBACK);

        // Force a moving collection from inside the scope by filling the
        // nursery. Root handles must survive it, because a handle is
        // slot+generation checked rather than positional.
        let before = NativeRuntimeScope::host_object_of(child).expect("live root");
        let mut moved = false;
        for _ in 0..64 {
            let (status, _) = shim("jx_rt_alloc_object", &[u64::from(filler), 512]);
            assert_eq!(status, JX_RT_OK);
            let after = NativeRuntimeScope::host_object_of(child).expect("root must stay live");
            if after.0 != before.0 {
                moved = true;
                break;
            }
        }
        assert!(moved, "the test must actually execute a moving collection");
        let (status, block) = shim("jx_rt_read_root_slot", &[child, 0]);
        assert_eq!(status, JX_RT_OK);
        assert_eq!(block.ret, 998, "a moved root keeps its payload");
        let (status, block) = shim("jx_rt_load_root_reference", &[owner, 1]);
        assert_eq!(status, JX_RT_OK);
        let reloaded = block.ret_root().expect("the owner's slot must still root");
        let (status, block) = shim("jx_rt_same_root_object", &[child, reloaded]);
        assert_eq!(status, JX_RT_OK);
        assert_eq!(block.ret, 1, "the owner's slot must still denote the child");
    }

    #[test]
    fn test_native_scope_pin_root_adopts_a_host_object_and_identity_holds() {
        let mut heap = moving_native_heap();
        let shape = ordinary_shape_id(&mut heap);
        let _guard = NativeRuntimeScope::enter(&mut heap).expect("first scope");
        let obj = alloc_ordinary(shape);
        assert_eq!(shim("jx_rt_store_root_scalar", &[obj, 0, 7]).0, JX_RT_OK);

        // The host resolves the root to the physical object and hands the raw
        // ADDRESS back as a machine word. This is the one place a bare pointer
        // crosses the boundary, and it is host-side only: compiled code never
        // passes an address, because a moving collection invalidates it.
        let object = NativeRuntimeScope::host_object_of(obj).expect("live root");
        let adopted = {
            let (status, block) = shim("jx_rt_pin_root", &[object.0.as_ptr() as u64]);
            assert_eq!(status, JX_RT_OK);
            block.ret_root().expect("pin must issue a root handle")
        };
        let (status, block) = shim("jx_rt_same_root_object", &[obj, adopted]);
        assert_eq!(status, JX_RT_OK);
        assert_eq!(block.ret, 1, "an adopted object is the same object");
        let (status, block) = shim("jx_rt_read_root_slot", &[adopted, 0]);
        assert_eq!(status, JX_RT_OK);
        assert_eq!(block.ret, 7);

        // A null address declines rather than pinning garbage.
        assert_eq!(shim("jx_rt_pin_root", &[0]).0, JX_RT_FALLBACK);

        // Releasing the adopted root leaves the original live.
        assert_eq!(shim("jx_rt_release_root", &[adopted]).0, JX_RT_OK);
        let (status, block) = shim("jx_rt_read_root_slot", &[obj, 0]);
        assert_eq!(status, JX_RT_OK);
        assert_eq!(block.ret, 7);

        // A released handle is dead: the slot was cleared, so it cannot
        // resurrect the old object, and a second release declines.
        assert_eq!(shim("jx_rt_read_root_slot", &[adopted, 0]).0, JX_RT_FALLBACK);
        assert_eq!(shim("jx_rt_release_root", &[adopted]).0, JX_RT_FALLBACK);
    }

    #[test]
    fn f38_root_tokens_reject_stale_handles_after_slot_reuse_and_new_scope() {
        let mut heap = moving_native_heap();
        let shape = ordinary_shape_id(&mut heap);
        let stale;
        {
            let _guard = NativeRuntimeScope::enter(&mut heap).expect("first scope");
            let first = alloc_ordinary(shape);
            stale = first;
            assert_eq!(shim("jx_rt_store_root_scalar", &[first, 0, 17]).0, JX_RT_OK);
            assert_eq!(shim("jx_rt_release_root", &[first]).0, JX_RT_OK);
            let second = alloc_ordinary(shape);
            assert_ne!(first, second, "recycled slot must have a distinct token");
            assert_eq!(NativeRuntimeScope::active_root_count(), 1);
            assert_eq!(shim("jx_rt_read_root_slot", &[first, 0]).0, JX_RT_FALLBACK);
            assert_eq!(shim("jx_rt_store_root_scalar", &[first, 0, 99]).0, JX_RT_FALLBACK);
            assert_eq!(shim("jx_rt_release_root", &[first]).0, JX_RT_FALLBACK);
            assert_eq!(shim("jx_rt_same_root_object", &[first, second]).0, JX_RT_FALLBACK);
            assert_eq!(shim("jx_rt_store_root_scalar", &[second, 0, 42]).0, JX_RT_OK);
            run_in_scope(|scope| { unsafe { &mut *scope.heap }.collect_nursery(); Some(()) })
                .expect("real moving GC");
            let (ok, value) = shim("jx_rt_read_root_slot", &[second, 0]);
            assert_eq!(ok, JX_RT_OK);
            assert_eq!(value.ret, 42);
        }
        {
            let _guard = NativeRuntimeScope::enter(&mut heap).expect("second scope");
            let third = alloc_ordinary(shape);
            assert_ne!(third, stale, "new scope must never remint stale token");
            assert_eq!(shim("jx_rt_read_root_slot", &[stale, 0]).0, JX_RT_FALLBACK);
            assert_eq!(shim("jx_rt_same_root_object", &[stale, third]).0, JX_RT_FALLBACK);
            assert_eq!(shim("jx_rt_store_root_scalar", &[third, 0, 81]).0, JX_RT_OK);
            assert_eq!(NativeRuntimeScope::active_root_count(), 1);
        }
    }

    #[test]
    fn test_native_scope_releases_every_root_at_end_and_handle_zero_is_dead() {
        let mut heap = moving_native_heap();
        let shape = ordinary_shape_id(&mut heap);
        {
            let _guard = NativeRuntimeScope::enter(&mut heap).expect("first scope");
            assert!(NativeRuntimeScope::scope_active());
            let a = alloc_ordinary(shape);
            let b = alloc_ordinary(shape);
            assert_eq!(NativeRuntimeScope::active_root_count(), 2);

            // An explicit release is counted and the slot is cleared.
            assert_eq!(shim("jx_rt_release_root", &[a]).0, JX_RT_OK);
            assert_eq!(NativeRuntimeScope::active_root_count(), 1);

            // Handle 0 is permanently "no object": every operation on it
            // declines rather than acting like a successful no-op.
            assert_eq!(shim("jx_rt_release_root", &[0]).0, JX_RT_FALLBACK);
            assert_eq!(shim("jx_rt_read_root_slot", &[0, 0]).0, JX_RT_FALLBACK);
            assert_eq!(shim("jx_rt_store_root_scalar", &[0, 0, 1]).0, JX_RT_FALLBACK);
            assert_eq!(shim("jx_rt_store_root_reference", &[0, 0, b]).0, JX_RT_FALLBACK);
            assert_eq!(shim("jx_rt_load_root_reference", &[0, 0]).0, JX_RT_FALLBACK);
            assert_eq!(shim("jx_rt_same_root_object", &[0, b]).0, JX_RT_FALLBACK);
        }

        // Ending the scope releases whatever is still live: the obligation is
        // discharged by the guard, not by the caller remembering.
        assert!(!NativeRuntimeScope::scope_active());
        assert_eq!(NativeRuntimeScope::active_root_count(), 0);
        let stats = NativeRuntimeScope::last_scope_stats();
        assert_eq!(stats.allocations, 2);
        assert_eq!(stats.pins, 2);
        assert_eq!(stats.releases, 2, "one explicit release plus the guard's");

        // A fresh scope over the same heap works: the previous one left no
        // handle behind that could resolve against a stale heap pointer.
        let shape2 = ordinary_shape_id(&mut heap);
        {
            let _guard = NativeRuntimeScope::enter(&mut heap).expect("second scope");
            let obj = alloc_ordinary(shape2);
            assert_eq!(shim("jx_rt_store_root_scalar", &[obj, 0, 5]).0, JX_RT_OK);
            let (status, block) = shim("jx_rt_read_root_slot", &[obj, 0]);
            assert_eq!(status, JX_RT_OK);
            assert_eq!(block.ret, 5);
        }
    }
}
// ---------------------------------------------------------------------------
// Ledger tests
//
// The format is pinned on the pure renderer, so it cannot drift with a clock,
// an environment, or a process. The gate is pinned on the one property that
// matters for the zero-cost claim: with the ledger off, nothing is written and
// nothing is recorded.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod ledger_tests {
    use super::*;

    fn row(func_id: u32) -> MetalLedgerRow {
        MetalLedgerRow {
            func_id,
            ..MetalLedgerRow::default()
        }
    }

    /// The summary's exact shape, on the two rows a real run produces: one
    /// admitted unit and one declined one.
    ///
    /// Every field the audit asked for is on the line, in a fixed order, so a
    /// consumer can parse it without a schema — and so a change to the format
    /// is a deliberate edit here rather than an accident.
    #[test]
    fn the_summary_format_is_pinned_field_by_field() {
        let mut admitted = row(1);
        admitted.admitted = true;
        admitted.native_entries = 3;
        admitted.side_exits = 1;
        admitted.helper_calls = 7;
        admitted.native_ns = 1234;
        admitted.code_bytes = 576;
        admitted.cache_hits = 2;
        admitted.cache_misses = 1;

        let mut declined = row(2);
        declined.admitted = false;
        declined.decline_reason = Some("no PC-SSA view registered".to_string());
        declined.cache_misses = 1;

        let lines = ledger_summary_lines("llvm21-metal", &[admitted, declined]);
        assert_eq!(
            lines,
            vec![
                "JX-METAL-LEDGER: begin backend=llvm21-metal functions=2".to_string(),
                "JX-METAL-LEDGER: func=1 admitted=yes entries=3 exits=1 helpers=7 \
                 native_ns=1234 code_bytes=576 cache_hits=2 cache_misses=1"
                    .to_string(),
                "JX-METAL-LEDGER: func=2 admitted=no entries=0 exits=0 helpers=0 \
                 native_ns=0 code_bytes=0 cache_hits=0 cache_misses=1"
                    .to_string(),
                "JX-METAL-LEDGER: func=2 decline=no PC-SSA view registered".to_string(),
                "JX-METAL-LEDGER: totals functions=2 admitted=1 declined=1 entries=3 exits=1 \
                 helpers=7 native_ns=1234 code_bytes=576 cache_hits=2 cache_misses=2 \
                 ship_skipped=0"
                    .to_string(),
                "JX-METAL-LEDGER: end".to_string(),
            ],
            "the ledger format is a contract; change it here, deliberately"
        );
    }

    /// The backend label is the realized one. A run Cranelift compiled must not
    /// be reported as LLVM — that mislabel is the bug this ledger exists to end.
    #[test]
    fn the_backend_label_names_the_realized_backend() {
        assert_eq!(backend_label(NativeBackend::Llvm), "llvm21-metal");
        assert_eq!(backend_label(NativeBackend::default()), "llvm21-metal");
        #[cfg(feature = "cranelift-backend")]
        assert_eq!(backend_label(NativeBackend::Cranelift), "cranelift");
    }

    /// A multi-line reason cannot forge an extra ledger line: whitespace is
    /// collapsed, so one decline is always one line.
    #[test]
    fn a_multiline_reason_collapses_to_one_line() {
        assert_eq!(
            ledger_sanitize("first line\n  second\tline"),
            "first line second line"
        );
    }

    /// With the ledger off, the gate answers once and writes nothing.
    ///
    /// This is the zero-cost claim in its testable form: the disabled path
    /// performs no lock, no allocation and no write, so a run that never sets
    /// `JX_METAL_LEDGER` is the run it always was.
    #[test]
    fn a_disabled_ledger_writes_nothing() {
        let on = metal_ledger_enabled();
        // One answer per process: the gate is resolved once and never flips.
        assert_eq!(on, metal_ledger_enabled());
        if !on {
            assert!(
                !metal_ledger_dump(),
                "a disabled ledger must print nothing at all"
            );
        }
    }

    /// The gate is a load, not a lock.
    ///
    /// Twenty million reads must stay orders of magnitude below a mutex
    /// round-trip. The bound is loose enough that a slow CI machine cannot
    /// fail it and tight enough that a regression making the gate lock,
    /// format, or allocate still does.
    #[test]
    fn the_gate_is_a_load_not_a_lock() {
        let iterations = 20_000_000u64;
        let start = std::time::Instant::now();
        let mut seen = 0u64;
        for _ in 0..iterations {
            seen += metal_ledger_enabled() as u64;
        }
        let per_call_ns = start.elapsed().as_nanos() as f64 / iterations as f64;
        assert!(seen <= iterations);
        // Reported as well as bounded: the number is the evidence for the
        // zero-cost claim, and a regression shows up here first.
        println!("metal ledger gate: {per_call_ns:.3} ns per read ({iterations} reads)");
        assert!(
            per_call_ns < 20.0,
            "the ledger gate cost {per_call_ns:.2} ns per call; a lock or an \
             allocation has crept into the disabled path"
        );
    }
}

// ---------------------------------------------------------------------------
// Backend selection
//
// Cranelift is compiled in by default, and selecting it is a one-line change
// at the compile call site — which is exactly why the selection surface has to
// be pinned: a typo must be an error, a backend that was not built must say
// so, and LLVM must stay the answer whenever nobody asked for anything else.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod backend_selection_tests {
    use super::*;

    /// `"llvm"` resolves in every build, to the default backend.
    ///
    /// The *name* always resolves; asking for it through `backend_from_flag`
    /// succeeds only where the backend is compiled in, because a selection
    /// that cannot be honored is an error rather than a silent substitution.
    #[test]
    fn llvm_resolves_in_every_build() {
        assert_eq!(backend_by_name("llvm"), Some(NativeBackend::Llvm));
        #[cfg(feature = "llvm-backend")]
        {
            assert_eq!(backend_from_flag("llvm"), Ok(NativeBackend::Llvm));
            // Whitespace is not part of a name.
            assert_eq!(backend_from_flag("  llvm\t"), Ok(NativeBackend::Llvm));
        }
        #[cfg(not(feature = "llvm-backend"))]
        {
            let err = backend_from_flag("llvm").expect_err("not built is an error");
            assert!(
                err.contains("llvm-backend"),
                "the reason must name the feature: {err}"
            );
        }
    }

    /// LLVM is the default, and the default's label is the one traces print.
    #[test]
    fn llvm_is_the_default_and_its_label_is_the_historical_one() {
        assert_eq!(NativeBackend::default(), NativeBackend::Llvm);
        assert_eq!(backend_label(NativeBackend::default()), "llvm21-metal");
        assert_eq!(NativeBackend::Llvm.name(), "llvm");
        assert_eq!(NativeBackend::Llvm.tag(), "backend=llvm");
    }

    /// `"cranelift"` resolves exactly when the backend is compiled in.
    ///
    /// The two halves are the same fact seen from two sides: with the feature
    /// on it is a selectable backend, with it off it is `None` — and
    /// [`backend_from_flag`] turns that `None` into a reason that names the
    /// feature, not a complaint about a spelling.
    #[test]
    fn cranelift_resolves_exactly_when_it_is_compiled_in() {
        assert_eq!(cranelift_backend_enabled(), cfg!(feature = "cranelift-backend"));
        // Compile-time, not run-time: `NativeBackend::Cranelift` does not
        // exist in a build without the feature, so a run-time `if cfg!(..)`
        // would not compile there — which is the whole point of the else arm.
        #[cfg(feature = "cranelift-backend")]
        {
            assert_eq!(backend_by_name("cranelift"), Some(NativeBackend::Cranelift));
            assert_eq!(backend_from_flag("cranelift"), Ok(NativeBackend::Cranelift));
            assert_eq!(backend_label(NativeBackend::Cranelift), "cranelift");
            assert_eq!(NativeBackend::Cranelift.name(), "cranelift");
            assert_eq!(NativeBackend::Cranelift.tag(), "backend=cranelift");
        }
        #[cfg(not(feature = "cranelift-backend"))]
        {
            assert_eq!(backend_by_name("cranelift"), None);
            let err = backend_from_flag("cranelift").expect_err("not built is an error");
            assert!(
                err.contains("not compiled in") && err.contains("cranelift-backend"),
                "the reason must name the feature, not a typo: {err}"
            );
        }
    }

    /// An unknown name is an error that lists what *is* accepted, and it never
    /// silently compiles with a backend the caller did not ask for.
    #[test]
    fn an_unknown_backend_name_is_an_error_listing_the_accepted_values() {
        for bad in ["", "  ", "clang", "gcc", "LLVM", "Cranelift", "llvm21-metal", "x86_64"] {
            let err = match backend_from_flag(bad) {
                Ok(b) => panic!("{bad:?} must not resolve to a backend, got {b:?}"),
                Err(e) => e,
            };
            assert!(
                err.contains("\"llvm\"") && err.contains("\"cranelift\""),
                "the error must list both accepted spellings: {err}"
            );
            assert!(
                err.contains("unknown --backend value"),
                "the error must say the value was not recognised: {err}"
            );
        }
    }

    /// A backend that is not compiled in is reported as "not built", never as
    /// a link error deep inside compilation — and never as a silent fallback.
    #[test]
    fn a_backend_that_is_not_built_says_so_by_name() {
        if !llvm_backend_enabled() {
            let err = backend_from_flag("llvm").expect_err("llvm not built is an error");
            assert!(
                err.contains("not compiled in") && err.contains("llvm-backend"),
                "the reason must name the feature: {err}"
            );
        }
        if !cranelift_backend_enabled() {
            let err = backend_from_flag("cranelift").expect_err("cranelift not built is an error");
            assert!(
                err.contains("not compiled in") && err.contains("cranelift-backend"),
                "the reason must name the feature: {err}"
            );
        }
    }

    /// The artifact tag round-trips: a variant tagged by one backend is read
    /// back as that backend, and an untagged one is the default.
    #[test]
    fn the_artifact_tag_round_trips_through_target_features() {
        let mut features = crate::artifact::format::TargetFeatures {
            arch: "x86_64".into(),
            features: vec!["avx2".into()],
        };
        NativeBackend::Llvm.apply_to(&mut features);
        assert_eq!(NativeBackend::from_features(&features), NativeBackend::Llvm);
        // Idempotent: applying twice is one tag.
        NativeBackend::Llvm.apply_to(&mut features);
        assert_eq!(
            features
                .features
                .iter()
                .filter(|f| f.as_str() == "backend=llvm")
                .count(),
            1
        );

        #[cfg(feature = "cranelift-backend")]
        {
            let mut cl = crate::artifact::format::TargetFeatures {
                arch: "x86_64".into(),
                features: vec!["avx2".into()],
            };
            NativeBackend::Cranelift.apply_to(&mut cl);
            assert_eq!(NativeBackend::from_features(&cl), NativeBackend::Cranelift);
            // A tag this build does not know is the default, never a panic:
            // artifacts are attacker-controlled input.
            let unknown = crate::artifact::format::TargetFeatures {
                arch: "x86_64".into(),
                features: vec!["backend=somethingelse".into()],
            };
            assert_eq!(NativeBackend::from_features(&unknown), NativeBackend::Llvm);
        }
    }
}

/// `((x + 3) * 2) - 1` as a PC-SSA view, for tests that need something a
/// backend can actually compile.
///
/// The same chain the integration suite compiles on both backends, so "the
/// same view" is a real claim rather than a shape that happens to lower.
#[cfg(test)]
fn scalar_chain_view(func_id: u32) -> PcssaFunctionView {
    use crate::backend::mssa::{BinOp, MType, PcssaInst};
    use crate::ir::pcssa::block::Terminator;
    use crate::ir::pcssa::ids::{BlockId, ConstantId, InstId, ParamId};

    let ty = MType::I64;
    let steps = [(BinOp::Add, 3), (BinOp::Mul, 2), (BinOp::Sub, 1)];
    let mut insts: BTreeMap<InstId, PcssaInst> = BTreeMap::new();
    let mut constants: BTreeMap<ConstantId, (MType, ConstImm)> = BTreeMap::new();
    let mut value_defs = BTreeMap::from([(ValueId(0), ValueDefinition::Parameter(ParamId(0)))]);
    let mut prev = ValueId(0);
    let mut next_value = 1u32;
    let mut next_inst = 0u32;
    let mut next_const = 0u32;
    for (op, imm) in steps {
        let operand = ValueId(next_value);
        next_value += 1;
        let const_id = ConstantId(next_const);
        next_const += 1;
        let result = ValueId(next_value);
        next_value += 1;
        let inst_id = InstId(next_inst);
        next_inst += 1;
        constants.insert(const_id, (ty, ConstImm::Int(imm)));
        value_defs.insert(operand, ValueDefinition::Constant(const_id));
        insts.insert(
            inst_id,
            PcssaInst {
                id: inst_id,
                op: PcssaOp::Bin {
                    op,
                    ty,
                    a: prev,
                    b: operand,
                },
                ty,
            },
        );
        value_defs.insert(result, ValueDefinition::Instruction(inst_id));
        prev = result;
    }
    let _ = func_id;
    PcssaFunctionView {
        entry: BlockId(0),
        ret_ty: ty,
        blocks: BTreeMap::from([(BlockId(0), insts.keys().copied().collect())]),
        insts,
        phis: BTreeMap::new(),
        terminators: BTreeMap::from([(BlockId(0), Terminator::Return { value: Some(prev) })]),
        value_defs,
        params: vec![(ValueId(0), ty)],
        constants,
        edges: BTreeMap::new(),
    }
}

/// The shared transfer-wire path, and what a build without `llvm-backend`
/// does instead of having a wire.
///
/// These run in *every* configuration — that is the point. The record layout
/// exists only where `llvm-backend` does, but the facts that let a loader
/// refuse an image deliberately rather than by accident are the same in all
/// three builds, and the dispatcher's answer to "compile this natively" is a
/// named reason in every one of them.
#[cfg(test)]
mod transfer_wire_tests {
    use super::*;

    /// The stub symbol is one string in every build.
    ///
    /// A Cranelift-only or backendless build has no receiver, but it still
    /// *recognizes* the name: an image that imports `jx_deopt_transfer` is
    /// refused deliberately, not left unresolved by accident.
    #[test]
    fn the_stub_symbol_is_the_same_string_in_every_build() {
        assert_eq!(transfer_wire::TRANSFER_STUB_SYMBOL, "jx_deopt_transfer");
    }

    /// The receiver shim exists exactly where the wire does.
    ///
    /// `Some` under `llvm-backend`, `None` everywhere else — and `None` is an
    /// answer, not a missing symbol: the importing unit declines to the
    /// JX-VM bytecode path, which is always correct.
    #[test]
    fn the_receiver_shim_exists_exactly_where_the_wire_does() {
        assert_eq!(
            transfer_wire::stub_address().is_some(),
            llvm_backend_enabled(),
            "the shim and the feature are the same fact"
        );
        assert_eq!(
            has_runtime_helper_shim(transfer_wire::TRANSFER_STUB_SYMBOL),
            llvm_backend_enabled(),
            "the in-process registry agrees with the codec path"
        );
    }

    /// Without `llvm-backend` the dispatcher still constructs, and a native
    /// request declines with a reason that names what is missing.
    ///
    /// Nothing here panics, and nothing here claims a native variant that does
    /// not exist: the fallback is the JX-VM bytecode path, which is the
    /// correctness floor.
    #[cfg(not(feature = "llvm-backend"))]
    #[test]
    fn without_llvm_the_dispatcher_declines_with_a_named_reason() {
        let root = std::env::temp_dir().join("jx-metal-cfg/no-llvm-dispatcher");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("scratch directory");
        let cache = ArtifactCache::with_limits(root, 1_073_741_824, 1_000)
            .expect("a fresh cache must open");
        let mut dispatcher = MetalDispatcher::new(cache, ProfileGuidedSelector::new());

        // The default backend is LLVM, and LLVM is not in this build.
        assert_eq!(dispatcher.backend(), NativeBackend::Llvm);
        assert!(!dispatcher.has_native_variant(11));

        // A registered view, so the decline is the *backend's* and not the
        // "nothing was registered" one: this is the unit an LLVM build would
        // compile, handed to a build that cannot.
        dispatcher.register_pcssa_view(11, scalar_chain_view(11));
        let reason = dispatcher
            .get_or_compile(11)
            .expect_err("no llvm-backend means no native variant");
        assert!(
            reason.contains("llvm-backend"),
            "the decline must name the missing feature, got: {reason}"
        );
        assert!(
            reason.contains("falling back to JX-VM bytecode"),
            "the decline must name the fallback, got: {reason}"
        );
        assert!(!dispatcher.has_native_variant(11), "nothing was installed");

        // The codec path says the same thing in its own words.
        let named = transfer_wire::unavailable("an entry resume");
        assert!(
            named.contains("llvm-backend") && named.contains("generic runtime trap"),
            "the named reason must say what is missing and what happens instead: {named}"
        );
    }

    /// Without `llvm-backend` the second backend still compiles: the
    /// dispatcher is a working dispatcher, not a stub that only declines.
    ///
    /// The view is the same `((x + 3) * 2) - 1` chain the LLVM-side suite
    /// compiles, so "the same view" is a real claim rather than a shape that
    /// happens to lower.
    #[cfg(all(not(feature = "llvm-backend"), feature = "cranelift-backend"))]
    #[test]
    fn without_llvm_cranelift_still_compiles_the_same_view() {
        let root = std::env::temp_dir().join("jx-metal-cfg/no-llvm-cranelift");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("scratch directory");
        let cache = ArtifactCache::with_limits(root, 1_073_741_824, 1_000)
            .expect("a fresh cache must open");
        let mut dispatcher = MetalDispatcher::new(cache, ProfileGuidedSelector::new());
        dispatcher.set_backend(NativeBackend::Cranelift);
        dispatcher.register_pcssa_view(11, scalar_chain_view(11));

        // `get_or_compile` is the whole dispatcher contract: compile the view
        // through the selected backend and install it. (`execute_native`'s
        // direct-call ABI is the LLVM path's, so a build without it declines
        // there by name and the caller runs the bytecode path.)
        let unit = dispatcher
            .get_or_compile(11)
            .expect("Cranelift must compile the view it was handed");
        assert_eq!(unit.func_id, 11, "the unit names the function it compiles");
        assert!(dispatcher.has_native_variant(11), "the unit is installed");
    }
}


// ---------------------------------------------------------------------------
// D2 boundary: which lane owns which heap (Agent E, Metal native GC
// integration). These tests make the unification gap EXECUTABLE: the V2
// bytecode route must keep allocating in the canonical VM heap, and the
// legacy lane's private instance must stay visibly separate until the
// runtime-side lease hook (`mssa::native_gc::PROPOSED_RUNTIME_HOOK`) lands.
// A future change that quietly moves one lane onto the other lane's heap
// fails here rather than in production.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod d2_heap_ownership_tests {
    use super::*;

    fn module_for(
        constants: Vec<crate::vm::bytecode::Constant>,
        instrs: Vec<crate::vm::opcodes::Instr>,
        registers: u32,
    ) -> crate::vm::bytecode::BytecodeModule {
        use crate::vm::bytecode::{Block, BytecodeFunction, Marker, MarkerKind, Pc};
        use crate::vm::verify::verify_module;
        let markers = instrs
            .iter()
            .enumerate()
            .flat_map(|(index, inst)| {
                let pc = Pc::new(0, index as u32);
                let op = inst.opcode();
                let mut markers = Vec::new();
                if op.may_allocate() {
                    markers.push(Marker { pc, kind: MarkerKind::Alloc });
                }
                if op.may_call() {
                    markers.push(Marker { pc, kind: MarkerKind::Call });
                }
                if op.is_safepoint() {
                    markers.push(Marker { pc, kind: MarkerKind::Safepoint });
                }
                markers
            })
            .collect();
        let module = crate::vm::bytecode::BytecodeModule::new(
            vec![BytecodeFunction {
                name: "<main>".into(),
                param_count: 0,
                register_count: registers,
                constants,
                blocks: vec![Block { instrs }],
                handlers: vec![],
                markers,
                src_map: vec![],
            }],
            0,
        );
        verify_module(&module).expect("valid verified register bytecode");
        module
    }

    /// The V2 production entry allocates through the canonical VM heap: an
    /// object it creates is owned by the VM's own physical GC owner, and the
    /// dispatcher's private heap never sees it.
    #[test]
    #[cfg(feature = "llvm-backend")]
    fn v2_route_allocates_in_the_vm_heap_not_the_dispatcher_instance() {
        let m = module_for(vec![], vec![crate::vm::opcodes::Instr::NewObject { dst: 0 }, crate::vm::opcodes::Instr::Ret { val: 0 }], 1);
        let mut vm = crate::vm::interpreter::Interpreter::new();
        let (value, tier) =
            dispatch_verified_bytecode_v2(&m, &mut vm, true).expect("V2 dispatch must run");
        assert_eq!(tier, VerifiedBytecodeTier::MetalV2, "the native tier must run");
        let Value::Object(obj) = value else {
            panic!("the V2 route must return the object it allocated")
        };
        // The object is owned by the VM's physical GC heap.
        let alias = vm
            .heap
            .pin_physical_root(obj)
            .expect("the V2-allocated object is owned by the canonical heap");
        assert!(vm
            .heap
            .native_physical_heap()
            .expect("the canonical owner exists")
            .resolve_native_handle(alias)
            .is_some());
        assert!(vm
            .heap
            .native_physical_heap_mut()
            .expect("the canonical owner exists")
            .release_native_handle(alias));
        assert_eq!(vm.heap.active_root_count(), 0);
    }

    /// The legacy lane's heap is a SEPARATE instance today (the D2 gap).
    /// A handle minted by it cannot resolve against a VM heap's owner, which
    /// is exactly why the unification needs the lease hook rather than a
    /// cast. This test fails if someone "unifies" the two by making the
    /// legacy lane's handles accidentally resolve in the VM heap.
    #[test]
    fn legacy_lane_instance_is_separate_from_a_vm_heap_owner() {
        let mut vm = crate::vm::interpreter::Interpreter::new();
        // Materialize the VM's canonical owner and pin one object in it.
        let shape = vm.object_shape();
        let vm_obj = vm.heap.allocate(shape, 0);
        let vm_handle = vm
            .heap
            .pin_physical_root(vm_obj)
            .expect("the allocated ordinary object is owned by the canonical heap");
        // A legacy-lane instance: the same TYPE, a different INSTANCE.
        let mut legacy = NativeHeap::new();
        let legacy_shape = legacy.define_shape("LegacyD2", &[("scalar", false)]);
        let legacy_obj = legacy.allocate_object_fields(legacy_shape, &[NativeField::Bits(0)]);
        let legacy_handle = legacy.pin_native_object(legacy_obj);
        // Each resolves in its own heap...
        assert!(legacy.resolve_native_handle(legacy_handle).is_some());
        assert!(vm
            .heap
            .native_physical_heap()
            .expect("owner")
            .resolve_native_handle(vm_handle)
            .is_some());
        // ...and neither resolves in the other's.
        assert!(vm
            .heap
            .native_physical_heap()
            .expect("owner")
            .resolve_native_handle(legacy_handle)
            .is_none());
        assert!(legacy.resolve_native_handle(vm_handle).is_none());
        // The interface's own predicate agrees.
        assert!(!crate::backend::mssa::native_gc::same_physical_owner(
            vm.heap.native_physical_heap().expect("owner"),
            vm_handle,
            legacy_handle
        ));
    }
}
