//! `RuntimeHelper::CallFunction` — the native call wire.
//!
//! C6 §6 pins `CallFunction` as `jx_rt_call` with two FIXED slots — the callee
//! is a scope-owned root handle, `this` is a tagged JS value — and a variadic
//! tail of call arguments. This suite pins the three things that make that row
//! real rather than decorative:
//!
//!   1. **the encoding itself.** `helper_arg_kinds` names the two fixed slots
//!      and `helper_wire_arity` declares the row variadic, so a call unit is
//!      admitted instead of declined with "no native wire encoding is
//!      specified for its arguments". The tail does NOT ride in the fixed-size
//!      argument block — a JS call is not bounded by its six slots — so the
//!      block's next two slots carry a header instead: `argc` (the number of
//!      tail arguments) and a pointer to a caller-owned buffer of
//!      `words[0..argc]` then `tags[0..argc]`, the same layout
//!      [`RuntimeHelperArgs`] uses;
//!   2. **the shim's answer.** Performing the call is re-entrant JS execution:
//!      it needs a nested frame, a GC stack map covering that frame, and the C1
//!      callback-return protocol to rebuild the logical state when the callee
//!      returns (`spec/native_runtime_abi.md` §8 item 3 — not yet wired). So
//!      `jx_rt_call` validates its fixed slots and its tail header and then
//!      DECLINES. It never answers `JX_RT_OK` (it did not call) and never
//!      `JX_RT_THROWN` (it did not raise);
//!   3. **what the compiled unit does with that decline.** It traps to the
//!      generic path — the always-correct floor — rather than returning a value
//!      nobody computed.
//!
//! The adversarial half checks the two ways this could go wrong: a call unit
//! with fewer slots than the fixed encoding is refused at compile time, a
//! header that promises a tail without a buffer is refused at run time, and a
//! callee handle that is null or stale is refused at run time. Neither ever
//! produces a wrong answer.
//!
//! The two backends reached parity on the variadic tail: the Cranelift
//! lowering now carries the same two-slot tail header (argc, args pointer) as
//! LLVM, so both admit a call of any tail width and disagree about nothing.
//! What remains pinned is the shared behaviour — every admitted call still
//! DECLINES at run time until the C1 callback-return protocol is wired, and
//! the two backends decline identically.
#![cfg(all(feature = "llvm-backend", feature = "cranelift-backend"))]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Mutex;

use jx_ir::artifact::cache::ArtifactCache;
use jx_ir::artifact::format::{NativeVariant, TargetFeatures, UnwindInfo};
use jx_ir::artifact::install::install_native_variant;
use jx_ir::backend::cranelift::builder::HELPER_THROWN_TRAP_ID as CRANELIFT_THROWN_TRAP;
use jx_ir::backend::cranelift::emit::link_text_image;
use jx_ir::backend::cranelift::pipeline::{CraneliftOptLevel, CraneliftPipeline};
use jx_ir::backend::cranelift::{CraneliftBuilder, CraneliftEmitter};
use jx_ir::backend::llvm::{
    link_text_image as llvm_link, LlvmBuilder, LlvmEmitter, LlvmPipeline, OptimizationLevel,
};
use jx_ir::backend::llvm::builder::HELPER_THROWN_TRAP_ID as LLVM_THROWN_TRAP;
use jx_ir::backend::metal_dispatch::{
    has_runtime_helper_shim, helper_arg_kinds, helper_wire_arity,
    patch_externals_with_bridge, resolve_runtime_symbol, runtime_helper_dispatch_id,
    runtime_helper_symbol, FarCallBridge, HelperArgKind, JX_RT_FALLBACK, JX_RT_OK,
    NativeRuntimeScope, RUNTIME_HELPER_MAX_ARGS, ResolvedExternal, RuntimeHelper,
    RuntimeHelperArgs, WIRE_BOOL, WIRE_F64, WIRE_INT32, WIRE_NULL, WIRE_OBJECT, WIRE_RAW,
    WIRE_UNDEFINED,
};
use jx_ir::backend::mssa::{ConstImm, MBlockId, MOp, MType, MValueId, MssaFunction};
use jx_ir::runtime::heap::Heap as NativeHeap;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn native_heap() -> NativeHeap {
    NativeHeap::with_config(jx_ir::gc::generational::GcConfig {
        nursery_size: 1 << 16,
        old_gen_size: 1 << 20,
        promotion_threshold: 1,
        allocation_threshold: 0,
        major_threshold: 0,
        compaction_threshold: 0.0,
        ..Default::default()
    })
}

fn ordinary_shape(heap: &mut NativeHeap) -> u32 {
    heap.define_shape("Ordinary", &[("scalar", false), ("next", true)]).0
}

/// A block built from raw words, exactly as the lowering emits one.
///
/// `RuntimeHelperArgs::new` cannot build this: `encode_wire` has no raw
/// representation, so a root-handle slot can only be written the way the
/// backends write it — the word in, the tag left at [`WIRE_UNDEFINED`].
fn block_of(words: &[u64], tags: &[u64]) -> RuntimeHelperArgs {
    assert_eq!(words.len(), tags.len(), "one tag per word");
    assert!(words.len() <= RUNTIME_HELPER_MAX_ARGS, "block overflow");
    let mut block = RuntimeHelperArgs {
        words: [0; RUNTIME_HELPER_MAX_ARGS],
        tags: [WIRE_UNDEFINED; RUNTIME_HELPER_MAX_ARGS],
        argc: words.len() as u64,
        ret: 0,
        ret_tag: WIRE_UNDEFINED,
        thrown: 0,
        thrown_tag: WIRE_UNDEFINED,
    };
    for (i, (&w, &t)) in words.iter().zip(tags.iter()).enumerate() {
        block.words[i] = w;
        block.tags[i] = t;
    }
    block
}

/// Allocate one ordinary object through the real allocator shim and return the
/// root handle the active scope issued for it.
fn alloc_ordinary(shape: u32) -> u64 {
    let block = block_of(&[u64::from(shape), 2], &[WIRE_RAW, WIRE_RAW]);
    let status = jx_ir::backend::metal_dispatch::jx_rt_alloc_object(&block);
    assert_eq!(status, JX_RT_OK, "allocation must succeed");
    block.ret_root().expect("allocation must issue a root handle")
}

// ---------------------------------------------------------------------------
// A — the wire encoding is pinned
// ---------------------------------------------------------------------------

/// The row exists, names the two fixed slots of C6 §6, declares itself
/// variadic, and its shim is reachable through the in-process registry —
/// without that last part an installed image that imports `jx_rt_call` could
/// not resolve its call site.
#[test]
fn a_the_call_wire_encoding_is_pinned() {
    assert_eq!(
        runtime_helper_symbol(RuntimeHelper::CallFunction),
        Some("jx_rt_call"),
        "C6 §6 pins the symbol"
    );
    let kinds = helper_arg_kinds(RuntimeHelper::CallFunction)
        .expect("CallFunction must pin its wire encoding, or no unit may call it");
    assert_eq!(
        kinds,
        &[HelperArgKind::Raw, HelperArgKind::Tagged],
        "the callee is a scope-owned root handle; `this` is a tagged JS value"
    );
    // The arity declaration is what lets a call with more than two slots be
    // admitted: two fixed slots, and a tail the header carries.
    assert_eq!(
        helper_wire_arity(RuntimeHelper::CallFunction),
        Some((2, true)),
        "CallFunction is the variadic row: (callee, this) fixed, arguments in the tail"
    );

    assert!(
        has_runtime_helper_shim("jx_rt_call"),
        "the registry must carry the shim, or the call site stays unresolved"
    );
    let direct: extern "C" fn(*const RuntimeHelperArgs) -> i64 =
        jx_ir::backend::metal_dispatch::jx_rt_call;
    assert_eq!(
        resolve_runtime_symbol("jx_rt_call"),
        Some(direct as usize),
        "the registry must carry this crate's own shim, not a placeholder"
    );
}

/// The tail header is `argc` in slot 2 and the buffer pointer in slot 3, and
/// the shim reads both before it resolves the callee.
///
/// The two declines below are distinguishable by what they cost: a header that
/// promises arguments without a buffer is malformed and is refused BEFORE the
/// scope is entered, so no fallback is counted; a well-formed header reaches
/// the callee check and declines there, which IS counted. A shim that skipped
/// the header check would count both — and, worse, would one day read a
/// buffer nobody wrote.
#[test]
fn a_the_tail_header_is_validated_before_the_callee() {
    let mut heap = native_heap();
    let shape = ordinary_shape(&mut heap);
    let guard = NativeRuntimeScope::enter(&mut heap).expect("scope");
    let callee = alloc_ordinary(shape);

    // argc = 4: the two fixed slots plus the header. The header promises
    // three tail arguments and no buffer to hold them.
    let malformed = block_of(&[callee, 7, 3, 0], &[WIRE_RAW, WIRE_INT32, WIRE_RAW, WIRE_RAW]);
    assert_eq!(
        jx_ir::backend::metal_dispatch::jx_rt_call(&malformed),
        JX_RT_FALLBACK,
        "a header that promises a tail without a buffer is malformed"
    );

    // The same header with a buffer — any address the shim never dereferences,
    // because it declines before reading one.
    let addressed = block_of(
        &[callee, 7, 3, 0x1000],
        &[WIRE_RAW, WIRE_INT32, WIRE_RAW, WIRE_RAW],
    );
    assert_eq!(
        jx_ir::backend::metal_dispatch::jx_rt_call(&addressed),
        JX_RT_FALLBACK,
        "a well-formed header still declines: performing the call is not wired"
    );

    // A zero-length tail with a null pointer is the well-formed EMPTY tail,
    // not a malformed one: it reaches the callee check like any other call.
    let empty = block_of(&[callee, 7, 0, 0], &[WIRE_RAW, WIRE_INT32, WIRE_RAW, WIRE_RAW]);
    assert_eq!(
        jx_ir::backend::metal_dispatch::jx_rt_call(&empty),
        JX_RT_FALLBACK,
        "a zero-argument call is well-formed and still declines"
    );

    drop(guard);
    let stats = NativeRuntimeScope::last_scope_stats();
    assert_eq!(
        stats.fallbacks, 2,
        "the malformed header must be refused before the scope is entered; \
         the two well-formed ones must be counted"
    );
}

// ---------------------------------------------------------------------------
// B — the shim declines, and says so honestly
// ---------------------------------------------------------------------------

/// A live callee is not a licence to call: the C1 callback-return protocol is
/// not wired, so the shim declines even when the handle resolves.
#[test]
fn b_a_live_callee_still_declines_rather_than_calling() {
    let mut heap = native_heap();
    let shape = ordinary_shape(&mut heap);
    let guard = NativeRuntimeScope::enter(&mut heap).expect("scope");
    let callee = alloc_ordinary(shape);

    let block = block_of(&[callee, 7], &[WIRE_RAW, WIRE_INT32]);
    let status = jx_ir::backend::metal_dispatch::jx_rt_call(&block);
    assert_eq!(
        status, JX_RT_FALLBACK,
        "a live callee must still decline: re-entrant JS execution is not wired here"
    );
    assert_eq!(
        (block.ret, block.ret_tag, block.thrown, block.thrown_tag),
        (0, WIRE_UNDEFINED, 0, WIRE_UNDEFINED),
        "a declining shim writes neither a result nor an exception"
    );
    drop(guard);

    let stats = NativeRuntimeScope::last_scope_stats();
    assert!(
        stats.fallbacks >= 1,
        "the decline must be counted in the scope's stats, not silent"
    );
}

/// Handle 0 is permanently reserved for "no object", and a handle far past
/// anything the scope issued is a stale root. Both decline; neither invents a
/// result.
#[test]
fn b_a_null_or_stale_callee_handle_declines() {
    let mut heap = native_heap();
    let shape = ordinary_shape(&mut heap);
    let guard = NativeRuntimeScope::enter(&mut heap).expect("scope");
    let live = alloc_ordinary(shape);

    let null_callee = block_of(&[0, 0], &[WIRE_RAW, WIRE_UNDEFINED]);
    assert_eq!(
        jx_ir::backend::metal_dispatch::jx_rt_call(&null_callee),
        JX_RT_FALLBACK,
        "handle 0 names no object, so it names no callee"
    );

    let stale = block_of(&[live + 100_000, 0], &[WIRE_RAW, WIRE_UNDEFINED]);
    assert_eq!(
        jx_ir::backend::metal_dispatch::jx_rt_call(&stale),
        JX_RT_FALLBACK,
        "a handle this scope never issued is a stale root"
    );

    for b in [&null_callee, &stale] {
        assert_eq!(b.ret, 0, "no result may be invented");
        assert_eq!(b.thrown, 0, "no exception may be invented");
    }
    drop(guard);
}

/// A short block is the caller's arity error, not a zero-argument call, and a
/// null block pointer is not a block at all.
#[test]
fn b_a_short_or_absent_block_declines() {
    let empty = block_of(&[], &[]);
    assert_eq!(
        jx_ir::backend::metal_dispatch::jx_rt_call(&empty),
        JX_RT_FALLBACK,
        "argc 0 carries no callee"
    );

    let callee_only = block_of(&[1], &[WIRE_RAW]);
    assert_eq!(
        jx_ir::backend::metal_dispatch::jx_rt_call(&callee_only),
        JX_RT_FALLBACK,
        "argc 1 carries a callee but no `this`"
    );

    assert_eq!(
        jx_ir::backend::metal_dispatch::jx_rt_call(std::ptr::null()),
        JX_RT_FALLBACK,
        "a null block pointer is not a block"
    );
}

/// `this` is a tagged JS value, so it must decode. A slot the caller encoded
/// under a tag it does not have declines before the callee is even resolved.
#[test]
fn b_an_undecodable_this_slot_declines() {
    // A bool tag whose word is neither 0 nor 1: `decode_wire` refuses it.
    let block = block_of(&[1, 9], &[WIRE_RAW, WIRE_BOOL]);
    assert_eq!(
        jx_ir::backend::metal_dispatch::jx_rt_call(&block),
        JX_RT_FALLBACK,
        "a `this` slot the wire cannot decode must decline"
    );
}

/// Every tagged `this` the wire can decode reaches the same decline. This is
/// the value-versus-reference half of the contract: the callee slot is a bare
/// machine word (a node in the scope's root table) while `this` is a JS value,
/// and the shim checks only that the latter decodes — it never interprets it.
#[test]
fn b_every_tagged_this_value_reaches_the_same_decline() {
    let mut heap = native_heap();
    let shape = ordinary_shape(&mut heap);
    let guard = NativeRuntimeScope::enter(&mut heap).expect("scope");
    let callee = alloc_ordinary(shape);

    for (word, tag, label) in [
        (7u64, WIRE_INT32, "an integer"),
        (1.5f64.to_bits(), WIRE_F64, "a double"),
        (0, WIRE_UNDEFINED, "undefined"),
        (0, WIRE_NULL, "null"),
        // An object reference: decodable, and still not something the shim
        // acts on — it only checks that the tag is one the wire owns.
        (3, WIRE_OBJECT, "an object reference"),
    ] {
        let block = block_of(&[callee, word], &[WIRE_RAW, tag]);
        assert_eq!(
            jx_ir::backend::metal_dispatch::jx_rt_call(&block),
            JX_RT_FALLBACK,
            "`this` = {label} must still decline"
        );
    }
    drop(guard);
}

// ---------------------------------------------------------------------------
// Compiled units — both backends
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Backend {
    Llvm,
    Cranelift,
}

impl Backend {
    fn label(self) -> &'static str {
        match self {
            Backend::Llvm => "llvm",
            Backend::Cranelift => "cranelift",
        }
    }

    /// The trap id this backend's lowering emits for a helper that did not
    /// complete. Both are `u64::MAX` today, but they are two constants in two
    /// modules, so each is checked against its own rather than against a
    /// number this suite happens to know.
    fn thrown_trap(self) -> u64 {
        match self {
            Backend::Llvm => LLVM_THROWN_TRAP,
            Backend::Cranelift => CRANELIFT_THROWN_TRAP,
        }
    }
}

/// One rel32 call site, normalised across the two backends' distinct
/// `ElfRelocation` types.
#[derive(Debug, Clone)]
struct Reloc {
    offset: u64,
    symbol: String,
    addend: i64,
}

/// An installed native image plus everything needed to call into it.
struct Image {
    installed: jx_ir::artifact::format::InstalledVariant,
    entry: usize,
    relocs: Vec<Reloc>,
    bridge: Option<FarCallBridge>,
    _dir: PathBuf,
}

impl Image {
    fn entry(&self) -> *const u8 {
        assert!(self.entry < self.installed.code_size, "entry outside the image");
        unsafe { self.installed.code_ptr.add(self.entry) }
    }

    /// Resolve every external, consulting `extra` first (test-owned symbols
    /// such as the trap stub), then the declared runtime-helper table. An
    /// unresolved external is an error, never a silently-zeroed call site.
    fn patch(&mut self, extra: &[(&str, usize)]) -> Result<usize, String> {
        let mut patches: Vec<ResolvedExternal> = Vec::with_capacity(self.relocs.len());
        for r in &self.relocs {
            let addr = extra
                .iter()
                .find(|(name, _)| *name == r.symbol)
                .map(|(_, a)| *a)
                .or_else(|| resolve_runtime_symbol(&r.symbol))
                .ok_or_else(|| format!("unresolved external symbol {}", r.symbol))?;
            patches.push(ResolvedExternal { offset: r.offset, addend: r.addend, target: addr });
        }
        let count = patches.len();
        self.bridge = Some(patch_externals_with_bridge(
            self.installed.code_ptr,
            self.installed.code_size,
            &patches,
        )?);
        Ok(count)
    }

    /// Read a patched call site back and confirm the EMITTED code — not the
    /// host — reaches `expected`, directly or through this image's own thunk.
    fn assert_calls(&self, symbol: &str, expected: usize) {
        let site_offset = self
            .relocs
            .iter()
            .find(|r| r.symbol == symbol)
            .unwrap_or_else(|| panic!("image must contain a call to {symbol}"))
            .offset as usize;
        let site = unsafe { self.installed.code_ptr.add(site_offset) } as usize;
        let rel32 = unsafe { (site as *const i32).read_unaligned() };
        let target = (site as i64 + 4 + i64::from(rel32)) as usize;
        if target == expected {
            return;
        }
        let thunk = self
            .bridge
            .as_ref()
            .and_then(|b: &FarCallBridge| b.thunk_for_target(expected))
            .unwrap_or_else(|| {
                panic!(
                    "the call to {symbol} at image offset {site_offset} reaches {target:#x}, \
                     which is neither the symbol ({expected:#x}) nor a thunk for it"
                )
            });
        assert_eq!(target, thunk, "the rel32 must call the thunk bridging {symbol}");
        let carried =
            unsafe { std::ptr::read_unaligned((thunk as *const u8).add(2) as *const u64) as usize };
        assert_eq!(carried, expected, "the thunk must carry the symbol's own address");
    }
}

fn variant(code: Vec<u8>, func_id: u32, features: Vec<String>) -> NativeVariant {
    NativeVariant {
        func_id,
        bytecode_hash: [0u8; 32],
        summary_hashes: vec![],
        target_features: TargetFeatures { arch: "x86_64".to_string(), features },
        abi_fingerprint: [0u8; 32],
        code,
        relocations: vec![],
        stack_maps: Vec::new(),
        unwind_info: UnwindInfo {
            func_id,
            frame_size: 0,
            spill_map: HashMap::new(),
            gc_ref_offsets: vec![],
            continuation_links: vec![],
        },
    }
}

/// Compile `mssa` with `backend`, install it, and patch every external.
///
/// Everything downstream of the object file — linking, W^X installation,
/// external resolution — is shared, which is what makes the differential
/// assertions in this suite statements about the lowering rather than about
/// the toolchain.
fn compile_unit(backend: Backend, mssa: &MssaFunction) -> Result<Image, String> {
    let (code, entry, relocs, features) = match backend {
        Backend::Llvm => {
            let context = inkwell::context::Context::create();
            let mut builder = LlvmBuilder::new(&context, "jx_metal_call");
            let _ = builder.build_function(mssa)?;
            // C4 coverage is an independent check, not a build side effect.
            builder.verify_machine_map_coverage(mssa)?;
            let triple = inkwell::targets::TargetMachine::get_default_triple();
            let triple_str =
                triple.as_str().to_str().map_err(|e| e.to_string())?.to_string();
            let pipeline = LlvmPipeline::new(OptimizationLevel::Default, &triple_str)?;
            pipeline.run(builder.module())?;
            let emitter = LlvmEmitter::new(&triple_str)?;
            let obj = emitter.emit(builder.module())?;
            let linked = llvm_link(&obj.code, "jx_func_0")?;
            let relocs = linked
                .externals
                .iter()
                .map(|r| Reloc {
                    offset: r.offset,
                    symbol: r.symbol.clone(),
                    addend: r.addend,
                })
                .collect();
            (linked.image, linked.entry as usize, relocs, vec![])
        }
        Backend::Cranelift => {
            let mut builder = CraneliftBuilder::new("jx_metal_call");
            let _ = builder.build_function(mssa)?;
            let pipeline = CraneliftPipeline::new(CraneliftOptLevel::None)?;
            let isa = pipeline.isa()?;
            builder.verify_with(&*isa)?;
            builder.verify_machine_map_coverage(mssa)?;
            let features = CraneliftPipeline::isa_features(&*isa);
            let emitter = CraneliftEmitter::new(isa, "jx_metal_call")?;
            let symbol = builder.entry_symbol().to_string();
            let emitted = emitter.compile(&builder, mssa)?;
            let linked = link_text_image(&emitted.code, &symbol)?;
            let relocs = linked
                .externals
                .iter()
                .map(|r| Reloc {
                    offset: r.offset,
                    symbol: r.symbol.clone(),
                    addend: r.addend,
                })
                .collect();
            (linked.image, linked.entry as usize, relocs, features)
        }
    };

    assert!(!code.is_empty(), "the linker must produce an image");
    let dir = scratch(&format!("{}-{}", backend.label(), std::process::id()));
    let cache = ArtifactCache::new(dir.clone()).map_err(|e| e.to_string())?;
    let installed = install_native_variant(&variant(code, 1, features), &cache)
        .map_err(|e| e.to_string())?;
    Ok(Image { installed, entry, relocs, bridge: None, _dir: dir })
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("metal-call").join(name);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn def(mssa: &mut MssaFunction, block: MBlockId, op: MOp, ty: MType) -> MValueId {
    MValueId(mssa.add_inst(block, op, ty).0)
}

/// `callee = k0; this = k1; <tail args>; _ = jx_rt_call(callee, this, tail...); return 0`.
///
/// The call's result is deliberately dropped and the unit returns a constant:
/// if the call ever wrongly completed, the unit would report a *return*, which
/// is a different observation from a trap and cannot be mistaken for one.
///
/// The first two constants are always the fixed slots; everything after them
/// is the variadic tail, which is what the widths in section E vary.
fn call_unit(args: &[i64]) -> MssaFunction {
    let mut mssa = MssaFunction::new(MType::I64);
    let entry = mssa.entry;
    let mut ids = Vec::with_capacity(args.len());
    for &a in args {
        ids.push(def(
            &mut mssa,
            entry,
            MOp::Const { ty: MType::I64, imm: ConstImm::Int(a) },
            MType::I64,
        ));
    }
    let _ = def(
        &mut mssa,
        entry,
        MOp::HelperCall {
            helper: runtime_helper_dispatch_id(RuntimeHelper::CallFunction),
            args: ids,
            ret: MType::I64,
        },
        MType::I64,
    );
    let zero =
        def(&mut mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    def(&mut mssa, entry, MOp::Ret { val: Some(zero) }, MType::Void);
    mssa
}

// ---------------------------------------------------------------------------
// Forked-child runner
// ---------------------------------------------------------------------------

/// Serialises the fork-based tests: a trap stub writes to one pipe, so two
/// concurrent children would interleave their reports.
static CALL_LOCK: Mutex<()> = Mutex::new(());

/// Write end of the reporting pipe, or -1 when none is open.
static CALL_FD: AtomicI32 = AtomicI32::new(-1);

/// What the forked child observed.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Observed {
    /// 1 when the entry returned, 0 when it trapped.
    returned: u64,
    /// The value the entry returned (meaningless unless `returned`).
    value: u64,
    /// The trap id the `jx_trap` stub reported (meaningless when `returned`).
    trap: u64,
}

/// The marker a child reports when the handle it was given is not the one the
/// unit baked in. Distinct from any value the unit can return (it returns 0).
const WRONG_HANDLE: u64 = u64::MAX;

/// Report one observation and leave. A trap stub MUST NOT return: `lower_trap`
/// emits `call jx_trap` followed by an unreachable instruction.
fn report(obs: Observed) -> ! {
    let fd = CALL_FD.load(Ordering::SeqCst);
    let bytes = unsafe {
        std::slice::from_raw_parts(
            &obs as *const Observed as *const u8,
            std::mem::size_of::<Observed>(),
        )
    };
    if fd >= 0 {
        let wrote =
            unsafe { libc::write(fd, bytes.as_ptr() as *const libc::c_void, bytes.len()) };
        if wrote != bytes.len() as isize {
            unsafe { libc::_exit(4) };
        }
    }
    unsafe { libc::_exit(0) };
}

extern "C" fn call_trap_report(trap_id: u64) {
    report(Observed { returned: 0, value: 0, trap: trap_id });
}

fn in_forked_child<F>(body: F) -> (Vec<u8>, i32)
where
    F: FnOnce(),
{
    let _serial = CALL_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut fds = [0i32; 2];
    assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0, "pipe");
    CALL_FD.store(fds[1], Ordering::SeqCst);
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0, "fork");
    if pid == 0 {
        unsafe { libc::close(fds[0]) };
        body();
        unsafe { libc::_exit(0) };
    }
    unsafe { libc::close(fds[1]) };
    let bytes = read_exact(fds[0], std::mem::size_of::<Observed>());
    unsafe { libc::close(fds[0]) };
    let mut status = 0i32;
    unsafe { libc::waitpid(pid, &mut status, 0) };
    CALL_FD.store(-1, Ordering::SeqCst);
    (bytes, status)
}

fn read_exact(fd: i32, want: usize) -> Vec<u8> {
    let mut out = Vec::new();
    while out.len() < want {
        let mut buf = [0u8; 64];
        let n = unsafe { libc::read(fd, buf.as_mut_ptr() as *mut libc::c_void, buf.len()) };
        if n <= 0 {
            break;
        }
        out.extend_from_slice(&buf[..n as usize]);
    }
    out
}

fn decode(bytes: Vec<u8>) -> Observed {
    assert_eq!(
        bytes.len(),
        std::mem::size_of::<Observed>(),
        "the child must report exactly one observation"
    );
    unsafe { std::ptr::read_unaligned(bytes.as_ptr() as *const Observed) }
}

/// Enter a scope, allocate the object `callee` names, call the installed
/// entry, and report what happened. Never returns.
fn run_entry(img: &Image, callee: u64) -> ! {
    let mut heap = native_heap();
    let shape = ordinary_shape(&mut heap);
    let _guard = NativeRuntimeScope::enter(&mut heap).expect("scope");
    // The scope issues handles deterministically from an empty table, so the
    // handle the unit baked in must be the one this allocation gets. If it is
    // not, the unit is not exercising the callee it thinks it is.
    let issued = alloc_ordinary(shape);
    if issued != callee {
        report(Observed { returned: 1, value: WRONG_HANDLE, trap: 0 });
    }
    let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };
    let value = f();
    report(Observed { returned: 1, value: value as u64, trap: 0 })
}

/// Compile, install, patch, and run `mssa` in a forked child; return what the
/// child observed.
fn run_unit(backend: Backend, mssa: &MssaFunction, callee: u64) -> Observed {
    let mut img = compile_unit(backend, mssa)
        .unwrap_or_else(|e| panic!("MSSA → {} → install: {e}", backend.label()));
    let patched = img
        .patch(&[("jx_trap", call_trap_report as *const () as usize)])
        .expect("every external symbol must resolve");
    assert!(patched > 0, "the unit must import at least one symbol");

    // The emitted code, not the host, performs the call.
    let shim: extern "C" fn(*const RuntimeHelperArgs) -> i64 =
        jx_ir::backend::metal_dispatch::jx_rt_call;
    img.assert_calls("jx_rt_call", shim as usize);

    let (bytes, status) = in_forked_child(|| run_entry(&img, callee));
    assert!(
        !libc::WIFSIGNALED(status),
        "{}: the child died on a signal ({status:#x}) — a trap stub must report, not crash",
        backend.label()
    );
    decode(bytes)
}

/// Assert that a unit whose call declined traps to the generic path instead of
/// returning a value nobody computed.
fn assert_declines(backend: Backend, mssa: &MssaFunction, callee: u64, why: &str) {
    let obs = run_unit(backend, mssa, callee);
    assert_eq!(
        obs,
        Observed { returned: 0, value: 0, trap: backend.thrown_trap() },
        "{}: {why} — the unit must trap to the generic path, not complete",
        backend.label()
    );
}

// ---------------------------------------------------------------------------
// C — both backends accept the encoding and decline identically
// ---------------------------------------------------------------------------

/// The differential test: one unit, both code generators, the same decline.
///
/// The unit bakes in a LIVE callee handle, so this is the case where the shim
/// has everything it needs except the C1 protocol — and still must not call.
#[test]
fn c_both_backends_decline_a_live_callee_identically() {
    let mssa = call_unit(&[1, 7]);
    let mut seen = Vec::new();
    for backend in [Backend::Llvm, Backend::Cranelift] {
        let obs = run_unit(backend, &mssa, 1);
        assert_eq!(
            obs,
            Observed { returned: 0, value: 0, trap: backend.thrown_trap() },
            "{}: a live callee must trap to the generic path",
            backend.label()
        );
        seen.push(obs);
    }
    assert_eq!(
        seen[0], seen[1],
        "both backends must observe the same decline for the same unit"
    );
}

/// Handle 0 names no object. The unit must trap, not return.
#[test]
fn c_a_null_callee_handle_traps_instead_of_returning() {
    let mssa = call_unit(&[0, 7]);
    for backend in [Backend::Llvm, Backend::Cranelift] {
        assert_declines(backend, &mssa, 1, "a null callee handle");
    }
}

/// A handle far past anything the scope issued is a stale root. The unit must
/// trap, not return.
#[test]
fn c_a_stale_callee_handle_traps_instead_of_returning() {
    let mssa = call_unit(&[999_999, 7]);
    for backend in [Backend::Llvm, Backend::Cranelift] {
        assert_declines(backend, &mssa, 1, "a stale callee handle");
    }
}

// ---------------------------------------------------------------------------
// D — adversarial: the arity the encoding pins
// ---------------------------------------------------------------------------

/// A call with FEWER slots than the two the encoding pins is refused at
/// compile time, by both backends. That is the clean decline: no block is
/// emitted, so there is no call site that could mis-encode a slot.
#[test]
fn d_a_short_call_is_refused_by_both_backends() {
    let mssa = call_unit(&[7]);
    for backend in [Backend::Llvm, Backend::Cranelift] {
        let err = match compile_unit(backend, &mssa) {
            Ok(_) => panic!(
                "{}: a 1-argument call must be refused at compile time",
                backend.label()
            ),
            Err(e) => e,
        };
        assert!(
            err.contains("wire encoding specifies 2") && err.contains("got 1"),
            "{}: expected the short-call refusal, got: {err}",
            backend.label()
        );
    }
}

/// The variadic tail is where the two backends used to DIVERGE, and this now
/// pins the PARITY that replaced it.
///
/// Both lowerings read `helper_wire_arity`, see the row is variadic, and admit
/// a three-slot call — two fixed slots plus a one-argument tail carried by the
/// two-slot header (argc, args pointer). Cranelift once compared the call's
/// width to the fixed slots and refused with "wire encoding specifies 2
/// argument slots, got 3"; it now carries the same header convention as LLVM,
/// so that refusal is gone from both. Both are still fail-closed: neither
/// emits a call it cannot encode, and neither answers the call — each compiled
/// unit declines at run time with its own thrown-trap id, and the two
/// observations are identical.
#[test]
fn d_the_variadic_tail_is_admitted_by_both_backends() {
    let mssa = call_unit(&[1, 7, 42]);

    // Both backends compile the unit, and both compiled units decline at run
    // time (section E) — the same observation from each lowering.
    let mut seen = Vec::new();
    for backend in [Backend::Llvm, Backend::Cranelift] {
        let obs = run_unit(backend, &mssa, 1);
        assert_eq!(
            obs,
            Observed { returned: 0, value: 0, trap: backend.thrown_trap() },
            "{}: a one-argument tail must pass the wire check and then decline",
            backend.label()
        );
        seen.push(obs);
    }
    assert_eq!(
        seen[0], seen[1],
        "both backends must admit the variadic tail and decline it identically"
    );
}

/// A tail wider than the argument BLOCK is no longer a capacity error in
/// either backend, because the tail does not ride in the block.
///
/// This is the case the pointer convention exists for: `RUNTIME_HELPER_MAX_ARGS`
/// is 6, and a seven-argument call cannot be encoded in six slots no matter how
/// the tags are arranged. With the header, the block carries four slots (two
/// fixed plus the header) and the seven arguments ride in the buffer. Cranelift
/// once counted total slots against the block and refused with an "exceed"
/// error — the same divergence as above, seen from the other side — and now
/// counts only what the block carries, exactly as LLVM does. Both compile the
/// unit and both decline it at run time.
#[test]
fn d_a_tail_wider_than_the_block_is_admitted_by_both_backends() {
    let mut args = vec![7i64; RUNTIME_HELPER_MAX_ARGS + 1];
    args[0] = 1; // the callee handle `run_entry` issues
    let mssa = call_unit(&args);

    let mut seen = Vec::new();
    for backend in [Backend::Llvm, Backend::Cranelift] {
        let obs = run_unit(backend, &mssa, 1);
        assert_eq!(
            obs,
            Observed { returned: 0, value: 0, trap: backend.thrown_trap() },
            "{}: a call wider than the block must compile and decline at run time",
            backend.label()
        );
        seen.push(obs);
    }
    assert_eq!(
        seen[0], seen[1],
        "both backends must admit a tail wider than the block and decline identically"
    );
}

// ---------------------------------------------------------------------------
// E — the variadic tail, end to end (LLVM: admitted, then declined)
// ---------------------------------------------------------------------------

/// Every tail width the header can express passes the wire check and reaches
/// the same decline.
///
/// The widths are chosen to cover the whole interesting range: zero tail
/// arguments (the empty tail, already covered by section C), one, three, and
/// eight. Eight is the load-bearing one — ten total slots is more than the
/// block holds, so before the header convention this call could not be
/// encoded at all, and the unit would have been refused at compile time with
/// an "exceed" error instead of being admitted and honestly declined.
#[test]
fn e_every_tail_width_passes_the_wire_check_and_declines() {
    for tail in [1usize, 3, 8] {
        let mut args = Vec::with_capacity(tail + 2);
        args.push(1); // callee handle
        args.push(7); // `this`
        args.extend((0..tail as i64).map(|i| i + 100));
        let mssa = call_unit(&args);

        let obs = run_unit(Backend::Llvm, &mssa, 1);
        assert_eq!(
            obs,
            Observed { returned: 0, value: 0, trap: LLVM_THROWN_TRAP },
            "llvm: a call with {tail} tail argument(s) must pass the wire check, \
             then trap to the generic path"
        );
    }
}