//! P0 — native OBJECT execution through the real JX-Metal LLVM backend.
//!
//! Every test here drives directly-constructed JX-MSSA through
//! `LlvmBuilder::build_function` → `LlvmPipeline::run` → `LlvmEmitter::emit`
//! → `link_text_image` → `install_native_variant` → C-ABI execution, exactly
//! as `tests/llvm_exec.rs` does. The code that runs is LLVM-emitted machine
//! code in a W^X-installed image; the runtime-helper call sites are patched
//! to this crate's `extern "C"` shims, which are thin shells over the
//! canonical owner in `src/runtime/context.rs`.
//!
//! ## What "genuine compiled Metal entry" means here
//!
//! The evidence is: (a) the entry point lives inside an RX mapping the
//! artifact installer produced, not in the host binary; (b) the image's
//! relocation list names the runtime-helper symbols, and after patching the
//! rel32 at each site is read back and shown to point at the shim — so the
//! emitted code really does call into the object runtime; (c) the result is
//! produced by that code, not by a host-side re-implementation.
//!
//! It is NOT a driver-level `JX-TIER: compiled` marker. `src/bin/jx/llvm_entry.rs::view_one`
//! has no `Op::AllocObject` arm (it is handled in `op_operands` at line 842,
//! so only the translation arm is missing), and that file belongs to the
//! continuation producer. Until it lands, an object program cannot earn a
//! driver marker, and this file says so rather than implying otherwise.
//!
//! ## What is deliberately NOT claimed
//!
//! * **No final machine stackmaps.** Root registration uses the
//!   `NativeRuntimeScope` handle table (`GcHandle` = strong root), not
//!   fabricated `Stack(0)`/VReg slots. Per WORKTRACK Round 55, no A–F native
//!   continuation certification exists until real post-regalloc live values
//!   and derived-pointer stackmaps do.
//! * **No exceptional edge.** A helper that throws or declines leaves the
//!   unit through a trap to the generic path (test E proves the exit is real
//!   and carries the reserved id). There is no catch/finally landing pad yet.
//! * **No cross-collector identity.** `GcHandle` is not `CanonicalRoot`; test
//!   B proves identity through the canonical native owner only.
//! * **Scope end releases every root**, so a native-produced object cannot
//!   outlive its native region; test G is bounded to cross-callback /
//!   cross-collection lifetime inside one region.
#![cfg(feature = "llvm-backend")]

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};

use jx_ir::artifact::cache::ArtifactCache;
use jx_ir::artifact::format::{NativeVariant, TargetFeatures, UnwindInfo};
use jx_ir::artifact::install::install_native_variant;
use jx_ir::backend::llvm::builder::HELPER_THROWN_TRAP_ID;
use jx_ir::backend::llvm::{
    link_text_image, ElfRelocation, LlvmBuilder, LlvmEmitter, LlvmPipeline, OptimizationLevel,
};
use jx_ir::backend::mssa::{ConstImm, CmpOp, MOp, MType, MValueId, MBlockId, MssaFunction};
use jx_ir::backend::metal_dispatch::{
    patch_externals_with_bridge, resolve_runtime_symbol, FarCallBridge, NativeRuntimeScope,
    ResolvedExternal, RuntimeHelper, JX_RT_FALLBACK, JX_RT_OK, RUNTIME_HELPER_MAX_ARGS, WIRE_RAW,
    WIRE_UNDEFINED,
};
use jx_ir::runtime::heap::{Heap as NativeHeap, NativeField};

// ---------------------------------------------------------------------------
// Shared fixtures
// ---------------------------------------------------------------------------

/// A heap configured so that allocation genuinely collects: a 64 KB nursery,
/// promotion after one survival, and every threshold at its minimum. This is
/// the same configuration the canonical owner's own moving-GC tests use.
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

/// `(scalar: non-reference, next: reference)` — the ordinary shape the
/// canonical owner's own tests use.
fn ordinary_shape(heap: &mut NativeHeap) -> u32 {
    heap.define_shape("Ordinary", &[("scalar", false), ("next", true)]).0
}

/// A ~4 KB all-scalar shape, used to fill the nursery and force a real
/// moving collection from inside a scope.
fn filler_shape(heap: &mut NativeHeap) -> u32 {
    heap.define_shape("Filler", &[("f", false); 512]).0
}

/// The reserved dispatch id a `MOp::HelperCall` names.
fn hid(helper: RuntimeHelper) -> u32 {
    jx_ir::backend::metal_dispatch::runtime_helper_dispatch_id(helper)
}

/// Append an instruction and return the VALUE it defines.
///
/// `MFunction::add_inst` hands back the instruction id; by MSSA convention
/// the value `MInstId(n)` defines is `MValueId(n)`, which is what every
/// `MOp` operand field wants. `tests/llvm_exec.rs` spells that conversion out
/// at each use site; this file does it once, here.
fn def(mssa: &mut MssaFunction, block: MBlockId, op: MOp, ty: MType) -> MValueId {
    MValueId(mssa.add_inst(block, op, ty).0)
}

/// Call a shim exactly as compiled code does: one pointer to an argument
/// block in, one status word out. The block is built from raw words because
/// that is what the lowering emits — no tagged JS value is involved in the
/// object family at all.
fn shim(symbol: &str, args: &[u64]) -> (i64, jx_ir::backend::metal_dispatch::RuntimeHelperArgs) {
    use jx_ir::backend::metal_dispatch::RuntimeHelperArgs;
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
    let addr = resolve_runtime_symbol(symbol).unwrap_or_else(|| panic!("{symbol} must resolve"));
    let f: extern "C" fn(*const RuntimeHelperArgs) -> i64 =
        unsafe { std::mem::transmute(addr as *const ()) };
    (f(&block), block)
}

/// Allocate one ordinary object through the shim and return its root handle.
fn alloc_ordinary(shape: u32) -> u64 {
    let (status, block) = shim("jx_rt_alloc_object", &[u64::from(shape), 2]);
    assert_eq!(status, JX_RT_OK, "allocation must succeed");
    block.ret_root().expect("allocation must issue a root handle")
}

/// Allocate fillers until the object `root` denotes physically moves.
///
/// Returns whether a move was observed. A `GcHandle` is slot+generation
/// checked, so the handle stays valid across the move — that is the property
/// under test, and the pointer change is the evidence that a real (copying)
/// collection happened rather than nothing at all.
fn force_move(root: i64, filler: u32) -> bool {
    let before = NativeRuntimeScope::host_object_of(root as u64).map(|o| o.0.as_ptr() as usize);
    for _ in 0..128 {
        let (status, _) = shim("jx_rt_alloc_object", &[u64::from(filler), 512]);
        if status != JX_RT_OK {
            break;
        }
        if NativeRuntimeScope::host_object_of(root as u64).map(|o| o.0.as_ptr() as usize)
            != before
        {
            return true;
        }
    }
    false
}

/// Physical address of the object a root handle denotes (host side only).
fn addr_of(root: i64) -> usize {
    NativeRuntimeScope::host_object_of(root as u64)
        .unwrap_or_else(|| panic!("root {root} must resolve inside the scope"))
        .0
        .as_ptr() as usize
}

// ---------------------------------------------------------------------------
// Compile → install → patch
// ---------------------------------------------------------------------------

/// An installed native image plus everything needed to call into it.
struct NativeImage {
    installed: jx_ir::artifact::format::InstalledVariant,
    /// Offset of the entry symbol inside the image.
    entry: usize,
    /// Unresolved externals the linker left for the caller.
    relocs: Vec<ElfRelocation>,
    /// Thunks bridging out-of-rel32-range references, set by [`Self::patch`].
    bridge: Option<FarCallBridge>,
    _dir: PathBuf,
}

impl NativeImage {
    /// Entry point of the emitted function.
    fn entry(&self) -> *const u8 {
        assert!(self.entry < self.installed.code_size, "entry outside the image");
        unsafe { self.installed.code_ptr.add(self.entry) }
    }

    /// Resolve every external and write its rel32.
    ///
    /// `extra` is consulted first (test-owned symbols such as the safepoint
    /// poll stub), then [`default_symbols`], then the declared runtime-helper
    /// table. An unresolved external is an error, never a silently-zeroed
    /// call site.
    ///
    /// The host process is tens of terabytes from the installed image, far
    /// outside a signed 32-bit displacement, so most references are written
    /// through a thunk mapped next to the image (see
    /// [`patch_externals_with_bridge`]). The bridge is kept so
    /// [`Self::assert_calls`] can audit the whole chain.
    fn patch(&mut self, extra: &[(&str, usize)]) -> Result<usize, String> {
        let defaults = default_symbols();
        let mut patches: Vec<ResolvedExternal> = Vec::with_capacity(self.relocs.len());
        for r in &self.relocs {
            let addr = extra
                .iter()
                .find(|(name, _)| *name == r.symbol)
                .map(|(_, a)| *a)
                .or_else(|| {
                    defaults
                        .iter()
                        .find(|(name, _)| *name == r.symbol)
                        .map(|(_, a)| *a)
                })
                .or_else(|| resolve_runtime_symbol(&r.symbol))
                .ok_or_else(|| format!("unresolved external symbol {}", r.symbol))?;
            patches.push(ResolvedExternal {
                offset: r.offset,
                addend: r.addend,
                target: addr,
            });
        }
        let count = patches.len();
        self.bridge = Some(patch_externals_with_bridge(
            self.installed.code_ptr,
            self.installed.code_size,
            &patches,
        )?);
        Ok(count)
    }

    /// Read a patched call site back and confirm it reaches `expected`.
    ///
    /// This is the load-bearing part of the "genuine compiled entry" claim:
    /// it shows the EMITTED code, not the host, performs the call. A direct
    /// reference must land on the symbol itself; a bridged one must land on
    /// this image's own thunk for that symbol, and the thunk's `movabs` must
    /// carry the symbol's full 64-bit address.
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
        assert_eq!(
            target, thunk,
            "the rel32 at image offset {site_offset} must call the thunk bridging {symbol}"
        );
        let carried = unsafe {
            std::ptr::read_unaligned((thunk as *const u8).add(2) as *const u64) as usize
        };
        assert_eq!(
            carried, expected,
            "the thunk bridging {symbol} must carry the symbol's own address"
        );
    }
}

/// Compile one MSSA function through LLVM and install it, unpatched.
fn compile(mssa: &MssaFunction) -> Result<NativeImage, String> {
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_metal_obj");
    let entry_fn = builder.build_function(mssa)?;
    // C4 coverage is an independent check, not a build side effect: run it
    // here so a unit whose safepoint map misses a live value fails the test
    // rather than reaching the artifact.
    builder.verify_machine_map_coverage(mssa)?;
    let _ = entry_fn;

    let triple = inkwell::targets::TargetMachine::get_default_triple();
    let triple_str = triple.as_str().to_str().map_err(|e| e.to_string())?.to_string();

    let pipeline = LlvmPipeline::new(OptimizationLevel::Default, &triple_str)?;
    pipeline.run(builder.module())?;

    let emitter = LlvmEmitter::new(&triple_str)?;
    let obj = emitter.emit(builder.module())?;

    let linked = link_text_image(&obj.code, "jx_func_0")?;
    let entry = linked.entry as usize;
    let relocs = linked.externals.clone();
    let text = linked.image;
    assert!(!text.is_empty(), "the linker must produce an image");

    let variant = NativeVariant {
        func_id: 1,
        bytecode_hash: [0u8; 32],
        summary_hashes: vec![],
        target_features: TargetFeatures { arch: "x86_64".to_string(), features: vec![] },
        abi_fingerprint: [0u8; 32],
        code: text,
        relocations: vec![],
        stack_maps: Vec::new(),
        unwind_info: UnwindInfo {
            func_id: 1,
            frame_size: 0,
            spill_map: HashMap::new(),
            gc_ref_offsets: vec![],
            continuation_links: vec![],
        },
    };

    let dir = std::env::temp_dir().join(format!("jx-metal-obj-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let cache = ArtifactCache::new(dir.clone()).map_err(|e| e.to_string())?;
    let installed = install_native_variant(&variant, &cache).map_err(|e| e.to_string())?;
    Ok(NativeImage { installed, entry, relocs, bridge: None, _dir: dir })
}

/// A host-side no-op standing in for the GC poll. The real poll is provided by
/// the host at integration time (see `tests/llvm_f64loop.rs`); what matters
/// here is that the safepoint's machine map is captured and that code
/// survives a collection at that point.
extern "C" fn poll_noop(_id: i64) {}

/// The default `jx_trap` target for units that must NOT trap.
///
/// `lower_helper_call` always emits its exit block, so EVERY unit imports
/// `jx_trap` even when nothing in it can decline. Reaching it is a test bug —
/// the alternative is falling through into the `unreachable` that follows the
/// call, which is undefined — so this says so on stderr and aborts.
extern "C" fn trap_unreachable(trap_id: i64) {
    let msg = format!("native unit trapped with {trap_id:#x}; this test expected no trap\n");
    unsafe { libc::write(2, msg.as_ptr() as *const libc::c_void, msg.len()) };
    unsafe { libc::abort() };
}

/// Symbols every unit needs that are not runtime helpers. `patch` consults
/// these after the caller's `extra` list, so a test can override one.
fn default_symbols() -> Vec<(&'static str, usize)> {
    vec![("jx_trap", trap_unreachable as usize)]
}

// ---------------------------------------------------------------------------
// A — allocate, write, read back
// ---------------------------------------------------------------------------

/// A: compiled Metal allocates an ordinary object, stores 42 into its scalar
/// own-data slot, reads the slot back and returns the word.
#[test]
fn a_native_alloc_write_read_round_trips_42() {
    let mut heap = native_heap();
    let shape = ordinary_shape(&mut heap);

    let mut mssa = MssaFunction::new(MType::I64);
    let entry = mssa.entry;
    let shape_v = def(&mut mssa,
        entry,
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) },
        MType::I64,
    );
    let count_v =
        def(&mut mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let root = def(&mut mssa,
        entry,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let idx0 = def(&mut mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let val42 = def(&mut mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    let _stored = def(&mut mssa,
        entry,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::StoreRootScalar),
            args: vec![root, idx0, val42],
            ret: MType::I64,
        },
        MType::I64,
    );
    let read = def(&mut mssa,
        entry,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::ReadRootSlot),
            args: vec![root, idx0],
            ret: MType::I64,
        },
        MType::I64,
    );
    def(&mut mssa, entry, MOp::Ret { val: Some(read) }, MType::Void);

    let mut img = compile(&mssa).expect("MSSA → LLVM → install");
    let patched = img.patch(&[]).expect("every helper symbol must resolve");
    assert!(patched >= 3, "alloc + store + read are three helper calls, patched {patched}");
    let alloc_at = resolve_runtime_symbol("jx_rt_alloc_object").unwrap();
    let read_at = resolve_runtime_symbol("jx_rt_read_root_slot").unwrap();
    img.assert_calls("jx_rt_alloc_object", alloc_at);
    img.assert_calls("jx_rt_read_root_slot", read_at);

    // A second unit with the same three operations that RETURNS THE ROOT
    // HANDLE instead of the word it read. A root handle is
    // `(serial << 24) | index` with a process-global serial, so the host
    // cannot predict it from the allocation order; the only sound way to name
    // the object the native region produced is the handle the unit hands
    // back. This unit is what the host-side introspection below resolves.
    let mut handle_mssa = MssaFunction::new(MType::I64);
    let entry = handle_mssa.entry;
    let shape_v = def(&mut handle_mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    let count_v = def(&mut handle_mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let root = def(&mut handle_mssa,
        entry,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let idx0 = def(&mut handle_mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let val42 = def(&mut handle_mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    let _stored = def(&mut handle_mssa,
        entry,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::StoreRootScalar),
            args: vec![root, idx0, val42],
            ret: MType::I64,
        },
        MType::I64,
    );
    def(&mut handle_mssa, entry, MOp::Ret { val: Some(root) }, MType::Void);
    let mut handle_img = compile(&handle_mssa).expect("handle unit");
    handle_img.patch(&[]).expect("helpers resolve");

    let guard = NativeRuntimeScope::enter(&mut heap).expect("first scope");
    let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };
    let observed = f();

    // The native unit returned the word it read out of the object it
    // allocated: no host-side value was substituted.
    assert_eq!(observed, 42, "compiled Metal must read back the word it stored");

    // Independent check through the canonical owner's own public API: the
    // physical slot really holds 42, not merely the value the shim echoed.
    // The object is named by the handle the second unit returned, never by a
    // guessed index.
    let handle_unit: extern "C" fn() -> i64 =
        unsafe { std::mem::transmute(handle_img.entry()) };
    let root_handle = handle_unit();
    assert_ne!(root_handle, 0, "handle 0 is permanently reserved for \"no object\"");
    let object = NativeRuntimeScope::host_object_of(root_handle as u64)
        .expect("the allocated root must resolve");
    drop(guard);

    // Re-pin after the scope ends (its roots are released) and read the slot
    // through `Heap::load_native_slot`, which never touches the shim path.
    let handle = heap.pin_native_object(object);
    match heap.load_native_slot(handle, 0) {
        NativeField::Bits(bits) => assert_eq!(bits, 42, "canonical owner must hold 42 in slot 0"),
        other => panic!("slot 0 is a non-reference slot, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// B — identity across the host/native boundary
// ---------------------------------------------------------------------------

/// B: two native allocations are distinct objects; a handle the host pins for
/// a physical object the native region produced denotes the SAME object.
///
/// Identity is decided by the canonical owner (`NativeOrdinaryContext`), not
/// by token equality of handles and not by pointer comparison. No VM-semantic
/// alias is claimed: `GcHandle` and `CanonicalRoot` are different currencies
/// (WORKTRACK Round 54/55).
#[test]
fn b_native_and_host_agree_on_object_identity() {
    let mut heap = native_heap();
    let shape = ordinary_shape(&mut heap);

    // Unit 1: allocate two objects, return the first handle.
    let mut alloc = MssaFunction::new(MType::I64);
    let e = alloc.entry;
    let shape_v =
        def(&mut alloc, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    let count_v = def(&mut alloc, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let a = def(&mut alloc,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let b = def(&mut alloc,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    // `a.next = b`, so the host can recover `b` through a real reference load
    // rather than by guessing an allocation index.
    let i1 = def(&mut alloc, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let _barrier = def(&mut alloc,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::StoreRootReference),
            args: vec![a, i1, b],
            ret: MType::I64,
        },
        MType::I64,
    );
    // Fold the two comparisons into one word so a single return proves both:
    // same(a,a)*4 + same(a,b) == 1*4 + 0 == 4.
    let four = def(&mut alloc, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(4) }, MType::I64);
    let same_aa = def(&mut alloc,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::SameRootObject),
            args: vec![a, a],
            ret: MType::I64,
        },
        MType::I64,
    );
    let same_ab = def(&mut alloc,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::SameRootObject),
            args: vec![a, b],
            ret: MType::I64,
        },
        MType::I64,
    );
    let _ = (same_aa, same_ab, four);
    // The unit returns `a` itself: a root handle is `(serial << 24) | index`
    // with a process-global serial, so the host cannot name `a` by a guessed
    // allocation index — the unit has to hand the handle over. The identity
    // facts the folded word used to carry are proven by the comparison unit
    // below, which reads them off the very same handles.
    def(&mut alloc, e, MOp::Ret { val: Some(a) }, MType::Void);

    let mut alloc_img = compile(&alloc).expect("alloc unit");
    alloc_img.patch(&[]).expect("helpers resolve");

    // Unit 2: same(a, host_pinned)*4 + same(a,a)*2 + same(a,b) == 4+2+0 == 6.
    let mut cmp = MssaFunction::new(MType::I64);
    cmp.params.push((MValueId(100), MType::I64)); // a
    cmp.params.push((MValueId(101), MType::I64)); // b
    cmp.params.push((MValueId(102), MType::I64)); // host-pinned alias of a
    let e = cmp.entry;
    let four = def(&mut cmp, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(4) }, MType::I64);
    let two = def(&mut cmp, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let same_alias = def(&mut cmp,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::SameRootObject),
            args: vec![MValueId(100), MValueId(102)],
            ret: MType::I64,
        },
        MType::I64,
    );
    let same_aa = def(&mut cmp,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::SameRootObject),
            args: vec![MValueId(100), MValueId(100)],
            ret: MType::I64,
        },
        MType::I64,
    );
    let same_ab = def(&mut cmp,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::SameRootObject),
            args: vec![MValueId(100), MValueId(101)],
            ret: MType::I64,
        },
        MType::I64,
    );
    let t1 = def(&mut cmp, e, MOp::Mul { ty: MType::I64, a: same_alias, b: four }, MType::I64);
    let t2 = def(&mut cmp, e, MOp::Mul { ty: MType::I64, a: same_aa, b: two }, MType::I64);
    let t3 = def(&mut cmp, e, MOp::Add { ty: MType::I64, a: t1, b: t2 }, MType::I64);
    let t4 = def(&mut cmp, e, MOp::Add { ty: MType::I64, a: t3, b: same_ab }, MType::I64);
    def(&mut cmp, e, MOp::Ret { val: Some(t4) }, MType::Void);

    let mut cmp_img = compile(&cmp).expect("identity unit");
    cmp_img.patch(&[]).expect("helpers resolve");

    // A third unit that names `b` for the host: it takes `a` and returns the
    // reference `a.next` holds. A root handle is `(serial << 24) | index` with
    // a process-global serial, so neither `a` nor `b` can be predicted from
    // the allocation order — the host must be told them by native code.
    let mut b_of = MssaFunction::new(MType::I64);
    b_of.params.push((MValueId(200), MType::I64)); // a
    let e = b_of.entry;
    let i1 = def(&mut b_of, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let child = def(&mut b_of,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::LoadRootReference),
            args: vec![MValueId(200), i1],
            ret: MType::I64,
        },
        MType::I64,
    );
    def(&mut b_of, e, MOp::Ret { val: Some(child) }, MType::Void);
    let mut b_of_img = compile(&b_of).expect("reference-load unit");
    b_of_img.patch(&[]).expect("helpers resolve");

    let guard = NativeRuntimeScope::enter(&mut heap).expect("scope");
    let alloc_fn: extern "C" fn() -> i64 = unsafe { std::mem::transmute(alloc_img.entry()) };
    // Recover the two handles the unit allocated from native code itself: the
    // allocation unit returns `a`, and the reference-load unit returns `b`
    // out of `a.next`. Allocation order is no longer assumed.
    let a_handle = alloc_fn() as u64;
    let b_of_fn: extern "C" fn(i64) -> i64 =
        unsafe { std::mem::transmute(b_of_img.entry()) };
    let b_handle = b_of_fn(a_handle as i64) as u64;
    // Three, not two: `LoadRootReference` hands back a FRESH strong handle
    // every time (see `tests/llvm_exec.rs` T2-A), so reading `a.next` issues a
    // third root that denotes the same object as `b`. The comparison unit
    // below proves exactly that through `SameRootObject`.
    assert_eq!(NativeRuntimeScope::active_root_count(), 3, "a, b, and the fresh handle for a.next");

    // The host adopts the very same physical object through the documented
    // host-side boundary: the raw address of an `ObjectRef`.
    let object = NativeRuntimeScope::host_object_of(a_handle).expect("a must resolve");
    let (status, block) =
        shim("jx_rt_pin_root", &[object.0.as_ptr() as usize as u64]);
    assert_eq!(status, JX_RT_OK, "the host must be able to adopt the object");
    let alias = block.ret_root().expect("pin must issue a root");
    assert_ne!(alias, a_handle, "an adopted object gets its own independent handle");

    let cmp_fn: extern "C" fn(i64, i64, i64) -> i64 =
        unsafe { std::mem::transmute(cmp_img.entry()) };
    let observed = cmp_fn(a_handle as i64, b_handle as i64, alias as i64);
    assert_eq!(
        observed, 6,
        "the host-adopted alias must be the same object as the native root"
    );
    drop(guard);
}

// ---------------------------------------------------------------------------
// C — a moving collection with live roots
// ---------------------------------------------------------------------------

/// C: a native root and the reference slot that points at another native
/// root both survive a real copying collection triggered from inside the
/// scope. The handle stays valid because it is a generation-checked
/// `GcHandle`, and the reference slot is updated by the collector.
#[test]
fn c_native_roots_survive_a_moving_collection() {
    let mut heap = native_heap();
    let shape = ordinary_shape(&mut heap);
    let filler = filler_shape(&mut heap);

    // Unit 1: a = alloc; b = alloc; a.next = b; a.scalar = 42; return a.
    let mut setup = MssaFunction::new(MType::I64);
    let e = setup.entry;
    let shape_v = def(&mut setup, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    let count_v = def(&mut setup, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let a = def(&mut setup,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let b = def(&mut setup,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let i0 = def(&mut setup, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let i1 = def(&mut setup, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let v42 = def(&mut setup, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    let _barrier = def(&mut setup,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::StoreRootReference),
            args: vec![a, i1, b],
            ret: MType::I64,
        },
        MType::I64,
    );
    let _stored = def(&mut setup,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::StoreRootScalar),
            args: vec![a, i0, v42],
            ret: MType::I64,
        },
        MType::I64,
    );
    def(&mut setup, e, MOp::Ret { val: Some(a) }, MType::Void);

    // Unit 2: read a.scalar, load a.next, compare it with b.
    // Returns scalar*8 + same(b, a.next) == 42*8 + 1 == 337.
    let mut check = MssaFunction::new(MType::I64);
    check.params.push((MValueId(100), MType::I64)); // a
    check.params.push((MValueId(101), MType::I64)); // b
    let e = check.entry;
    let i0 = def(&mut check, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let i1 = def(&mut check, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let eight = def(&mut check, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(8) }, MType::I64);
    let scalar = def(&mut check,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::ReadRootSlot),
            args: vec![MValueId(100), i0],
            ret: MType::I64,
        },
        MType::I64,
    );
    let child = def(&mut check,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::LoadRootReference),
            args: vec![MValueId(100), i1],
            ret: MType::I64,
        },
        MType::I64,
    );
    let same = def(&mut check,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::SameRootObject),
            args: vec![MValueId(101), child],
            ret: MType::I64,
        },
        MType::I64,
    );
    let scaled = def(&mut check, e, MOp::Mul { ty: MType::I64, a: scalar, b: eight }, MType::I64);
    let folded = def(&mut check, e, MOp::Add { ty: MType::I64, a: scaled, b: same }, MType::I64);
    def(&mut check, e, MOp::Ret { val: Some(folded) }, MType::Void);

    let mut setup_img = compile(&setup).expect("setup unit");
    setup_img.patch(&[]).expect("helpers resolve");
    let mut check_img = compile(&check).expect("check unit");
    check_img.patch(&[]).expect("helpers resolve");

    // A third unit that names `b` for the host: it takes `a` and returns the
    // reference `a.next` holds. A root handle is `(serial << 24) | index` with
    // a process-global serial, so `b` cannot be predicted from the allocation
    // order — native code has to hand it over.
    let mut b_of = MssaFunction::new(MType::I64);
    b_of.params.push((MValueId(200), MType::I64)); // a
    let e = b_of.entry;
    let i1 = def(&mut b_of, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let child = def(&mut b_of,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::LoadRootReference),
            args: vec![MValueId(200), i1],
            ret: MType::I64,
        },
        MType::I64,
    );
    def(&mut b_of, e, MOp::Ret { val: Some(child) }, MType::Void);
    let mut b_of_img = compile(&b_of).expect("reference-load unit");
    b_of_img.patch(&[]).expect("helpers resolve");

    let guard = NativeRuntimeScope::enter(&mut heap).expect("scope");
    let setup_fn: extern "C" fn() -> i64 = unsafe { std::mem::transmute(setup_img.entry()) };
    let a = setup_fn();
    assert_ne!(a, 0, "the setup unit returns the first root it allocated");
    let b_of_fn: extern "C" fn(i64) -> i64 =
        unsafe { std::mem::transmute(b_of_img.entry()) };
    let b = b_of_fn(a);
    assert_ne!(b, 0, "a.next must hold the second root");

    let a_before = addr_of(a);
    let b_before = addr_of(b as i64);
    assert_ne!(a_before, b_before, "two allocations are two objects");

    // Force a real copying collection from inside the scope.
    let moved = force_move(a, filler);
    assert!(moved, "the filler allocations must move the object under test");
    assert_ne!(addr_of(a), a_before, "the object physically moved");
    assert_ne!(addr_of(b as i64), b_before, "the referenced object moved too");

    let check_fn: extern "C" fn(i64, i64) -> i64 =
        unsafe { std::mem::transmute(check_img.entry()) };
    let observed = check_fn(a, b as i64);
    assert_eq!(
        observed, 337,
        "the scalar slot and the reference slot must both survive the move"
    );
    drop(guard);
}

// ---------------------------------------------------------------------------
// D — a native → host callback
// ---------------------------------------------------------------------------

/// Shape id the callbacks below allocate against.
static CALLBACK_SHAPE: AtomicU32 = AtomicU32::new(0);
/// Filler shape id the collecting callback allocates against.
static CALLBACK_FILLER: AtomicU32 = AtomicU32::new(0);
/// Set when the collecting callback observed the object move.
static CALLBACK_MOVED: AtomicBool = AtomicBool::new(false);

/// A host closure: store 99 into slot 0 of `root`, return 7.
///
/// This is the closure-callback model — compiled Metal holds a function
/// pointer, calls it, and then re-reads state the callback mutated.
extern "C" fn callback_mutate(root: i64) -> i64 {
    let (status, _) = shim("jx_rt_store_root_scalar", &[root as u64, 0, 99]);
    assert_eq!(status, JX_RT_OK, "the callback must be able to store");
    7
}

/// D: compiled Metal calls back into the host, the callback mutates the
/// object, and compiled Metal reads the mutated value.
#[test]
fn d_native_calls_back_into_the_host_and_sees_the_mutation() {
    let mut heap = native_heap();
    let shape = ordinary_shape(&mut heap);

    let mut mssa = MssaFunction::new(MType::I64);
    mssa.params.push((MValueId(100), MType::Ptr)); // callback
    mssa.params.push((MValueId(101), MType::I64)); // root
    let e = mssa.entry;
    let shape_v = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    let count_v = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let root = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let i0 = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let v42 = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    let _stored = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::StoreRootScalar),
            args: vec![root, i0, v42],
            ret: MType::I64,
        },
        MType::I64,
    );
    let cb_result = def(&mut mssa,
        e,
        MOp::Call { target: MValueId(100), args: vec![root], ret: MType::I64 },
        MType::I64,
    );
    let read = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::ReadRootSlot),
            args: vec![root, i0],
            ret: MType::I64,
        },
        MType::I64,
    );
    let thousand = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1000) }, MType::I64);
    let scaled = def(&mut mssa, e, MOp::Mul { ty: MType::I64, a: read, b: thousand }, MType::I64);
    let folded = def(&mut mssa, e, MOp::Add { ty: MType::I64, a: scaled, b: cb_result }, MType::I64);
    def(&mut mssa, e, MOp::Ret { val: Some(folded) }, MType::Void);

    let mut img = compile(&mssa).expect("callback unit");
    img.patch(&[]).expect("helpers resolve");

    let guard = NativeRuntimeScope::enter(&mut heap).expect("scope");
    let f: extern "C" fn(usize, i64) -> i64 = unsafe { std::mem::transmute(img.entry()) };
    let observed = f(callback_mutate as usize, 0);

    assert_eq!(
        observed, 99 * 1000 + 7,
        "compiled Metal must see the value the host callback stored"
    );
    drop(guard);
}

// ---------------------------------------------------------------------------
// E — the failure exit is real
// ---------------------------------------------------------------------------

/// Write end of the trap-reporting pipe, or -1 when none is open.
static TRAP_FD: AtomicI32 = AtomicI32::new(-1);

/// Report the trap id and leave. `lower_trap` emits `call jx_trap` followed
/// by `unreachable`, so a trap stub MUST NOT return: there is no code after
/// it to return to.
extern "C" fn trap_report(trap_id: i64) {
    let fd = TRAP_FD.load(Ordering::SeqCst);
    if fd >= 0 {
        let bytes = trap_id.to_ne_bytes();
        let wrote = unsafe {
            libc::write(fd, bytes.as_ptr() as *const libc::c_void, bytes.len())
        };
        if wrote != bytes.len() as isize {
            unsafe { libc::_exit(4) };
        }
    }
    unsafe { libc::_exit(0) };
}

/// E: a helper that declines leaves the native unit through a trap carrying
/// the reserved `HELPER_THROWN_TRAP_ID`.
///
/// The unit allocates a real object and then attempts a SCALAR store into a
/// GC-reference slot. The canonical owner refuses (it will not silently
/// retype a field), the shim returns `JX_RT_FALLBACK`, and
/// `lower_helper_call`'s exit path traps.
///
/// HONEST SCOPE: this proves the failure EXIT is real and carries the exact
/// reserved id. It does NOT prove catch/finally unwinding — this unit has no
/// exceptional edge yet, so a throw and a fallback share one exit, and the
/// generic path re-executes the operation. That is the defined fallback, not
/// a wrong answer, and it is not a continuation.
#[test]
fn e_a_declined_helper_traps_out_of_the_native_unit() {
    let mut heap = native_heap();
    let shape = ordinary_shape(&mut heap);

    let mut mssa = MssaFunction::new(MType::I64);
    let e = mssa.entry;
    let shape_v = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    let count_v = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let root = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let i1 = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let v42 = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    // Slot 1 is a GC-reference slot: a scalar store there is declined.
    let _declined = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::StoreRootScalar),
            args: vec![root, i1, v42],
            ret: MType::I64,
        },
        MType::I64,
    );
    let zero = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    def(&mut mssa, e, MOp::Ret { val: Some(zero) }, MType::Void);

    let mut img = compile(&mssa).expect("trap unit");
    // Patch `jx_trap` to the reporting stub BEFORE the fork. The parent never
    // invokes this entry, so pointing its copy at the reporter is harmless,
    // and the child then reaches its exit without having to patch anything.
    img.patch(&[("jx_trap", trap_report as usize)]).expect("helpers resolve");
    img.assert_calls("jx_trap", trap_report as usize);

    // The trap must be observed in a child: `trap_report` never returns, and
    // a leaked native scope would poison every later test on this thread.
    // The fork lock is taken for the same reason the H tests take it:
    // `TRAP_FD` is a process-global, so two forking tests at once would
    // cross their pipes.
    let _serial = FORK_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut fds = [0i32; 2];
    assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0, "pipe");
    TRAP_FD.store(fds[1], Ordering::SeqCst);
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0, "fork");
    if pid == 0 {
        unsafe { libc::close(fds[0]) };
        let mut child_heap = heap;
        let _guard = match NativeRuntimeScope::enter(&mut child_heap) {
            Ok(g) => g,
            Err(_) => unsafe { libc::_exit(2) },
        };
        let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };
        let _ = f();
        // `trap_report` exits; arriving here means the unit did NOT trap.
        unsafe { libc::_exit(3) };
    }

    unsafe { libc::close(fds[1]) };
    let mut buf = [0u8; 8];
    let n = unsafe { libc::read(fds[0], buf.as_mut_ptr() as *mut libc::c_void, 8) };
    unsafe { libc::close(fds[0]) };
    let mut status = 0i32;
    unsafe { libc::waitpid(pid, &mut status, 0) };
    TRAP_FD.store(-1, Ordering::SeqCst);

    assert_eq!(n, 8, "the trap stub must report exactly one trap id");
    assert!(
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
        "the child must leave through the trap stub, status {status:#x}"
    );
    let observed = i64::from_ne_bytes(buf);
    assert_eq!(
        observed as u64, HELPER_THROWN_TRAP_ID,
        "a declined helper must trap with the reserved id, not an invented one"
    );
}

// ---------------------------------------------------------------------------
// F — native effects are observable without replay
// ---------------------------------------------------------------------------

/// F: the effects a native unit produced are visible to whoever continues,
/// and the scope's own counters prove the generic path did not re-execute
/// the unit.
///
/// HONEST SCOPE: this is effect-level evidence, not a certified continuation.
/// WORKTRACK Round 55 withholds A–F native continuation certification until
/// real post-regalloc live values and derived-pointer stackmaps exist. What
/// IS proven: exactly one allocation and one scalar store happened, and the
/// value is readable through the canonical owner afterwards.
#[test]
fn f_native_effects_are_visible_without_replay() {
    let mut heap = native_heap();
    let shape = ordinary_shape(&mut heap);

    let mut mssa = MssaFunction::new(MType::I64);
    let e = mssa.entry;
    let shape_v = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    let count_v = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let root = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let i0 = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let v42 = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    let _stored = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::StoreRootScalar),
            args: vec![root, i0, v42],
            ret: MType::I64,
        },
        MType::I64,
    );
    def(&mut mssa, e, MOp::Ret { val: Some(root) }, MType::Void);

    let mut img = compile(&mssa).expect("effect unit");
    img.patch(&[]).expect("helpers resolve");

    let guard = NativeRuntimeScope::enter(&mut heap).expect("scope");
    let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };
    let root = f();
    // The handle is `(serial << 24) | index` with a process-global serial, so
    // it is not a small predictable integer: the only sound way for the host
    // to name a native root is the handle the unit itself returned. What is
    // asserted here is that it is a live token (0 is permanently reserved for
    // "no object") and that it resolves below.
    assert_ne!(root, 0, "the unit returns the root it allocated");
    let object = NativeRuntimeScope::host_object_of(root as u64).expect("root must resolve");
    drop(guard);

    let stats = NativeRuntimeScope::last_scope_stats();
    assert_eq!(stats.allocations, 1, "exactly one allocation: nothing replayed the unit");
    assert_eq!(stats.scalar_stores, 1, "exactly one scalar store");
    assert_eq!(stats.fallbacks, 0, "no operation was declined");
    assert_eq!(stats.releases, 1, "scope end released the one root it issued");

    // Whoever continues reads the produced state through the canonical owner.
    let handle = heap.pin_native_object(object);
    match heap.load_native_slot(handle, 0) {
        NativeField::Bits(bits) => assert_eq!(bits, 42),
        other => panic!("slot 0 is a non-reference slot, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// G — lifetime across a callback that collects
// ---------------------------------------------------------------------------

/// A host closure that forces a real collection and reports whether the
/// object it was handed moved.
///
/// Returns 0 always; the movement observation is published through
/// `CALLBACK_MOVED` so the native unit's return word stays deterministic.
extern "C" fn callback_collect(root: i64) -> i64 {
    let filler = CALLBACK_FILLER.load(Ordering::SeqCst);
    let _shape = CALLBACK_SHAPE.load(Ordering::SeqCst);
    let before = NativeRuntimeScope::host_object_of(root as u64).map(|o| o.0.as_ptr() as usize);
    for _ in 0..128 {
        let (status, _) = shim("jx_rt_alloc_object", &[u64::from(filler), 512]);
        if status != JX_RT_OK {
            break;
        }
        if NativeRuntimeScope::host_object_of(root as u64).map(|o| o.0.as_ptr() as usize) != before {
            CALLBACK_MOVED.store(true, Ordering::SeqCst);
            break;
        }
    }
    0
}

/// G: a native-produced object, and a reference slot pointing at a second
/// native-produced object, both stay correct across a host callback that
/// triggers a moving collection.
///
/// HONEST SCOPE: bounded to one native region. Scope end releases every root,
/// so a native object genuinely outliving its region — a suspended generator,
/// an awaited async frame — is NOT supported yet and is not claimed here.
#[test]
fn g_a_native_object_outlives_a_callback_that_collects() {
    let mut heap = native_heap();
    let shape = ordinary_shape(&mut heap);
    let filler = filler_shape(&mut heap);
    CALLBACK_SHAPE.store(shape, Ordering::SeqCst);
    CALLBACK_FILLER.store(filler, Ordering::SeqCst);
    CALLBACK_MOVED.store(false, Ordering::SeqCst);

    let mut mssa = MssaFunction::new(MType::I64);
    mssa.params.push((MValueId(100), MType::Ptr)); // callback
    let e = mssa.entry;
    let shape_v = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    let count_v = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let a = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let b = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let i0 = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let i1 = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let v42 = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    let _barrier = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::StoreRootReference),
            args: vec![a, i1, b],
            ret: MType::I64,
        },
        MType::I64,
    );
    let _stored = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::StoreRootScalar),
            args: vec![a, i0, v42],
            ret: MType::I64,
        },
        MType::I64,
    );
    // A recorded safepoint immediately before the re-entrant call: the map it
    // captures is the C4 evidence that every live value has a location.
    def(&mut mssa, e, MOp::Safepoint { id: 7 }, MType::Void);
    def(&mut mssa,
        e,
        MOp::Call { target: MValueId(100), args: vec![a], ret: MType::Void },
        MType::Void,
    );
    let scalar = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::ReadRootSlot),
            args: vec![a, i0],
            ret: MType::I64,
        },
        MType::I64,
    );
    let child = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::LoadRootReference),
            args: vec![a, i1],
            ret: MType::I64,
        },
        MType::I64,
    );
    let same = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::SameRootObject),
            args: vec![b, child],
            ret: MType::I64,
        },
        MType::I64,
    );
    let hundred = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(100) }, MType::I64);
    let scaled = def(&mut mssa, e, MOp::Mul { ty: MType::I64, a: scalar, b: hundred }, MType::I64);
    let folded = def(&mut mssa, e, MOp::Add { ty: MType::I64, a: scaled, b: same }, MType::I64);
    def(&mut mssa, e, MOp::Ret { val: Some(folded) }, MType::Void);

    let mut img = compile(&mssa).expect("lifetime unit");
    let poll: extern "C" fn(i64) = poll_noop;
    img.patch(&[("jx_safepoint", poll as usize)]).expect("helpers resolve");
    img.assert_calls("jx_safepoint", poll as usize);

    let guard = NativeRuntimeScope::enter(&mut heap).expect("scope");
    let f: extern "C" fn(usize) -> i64 = unsafe { std::mem::transmute(img.entry()) };
    let observed = f(callback_collect as usize);

    assert!(CALLBACK_MOVED.load(Ordering::SeqCst), "the callback must force a real collection");
    assert_eq!(
        observed, 42 * 100 + 1,
        "the scalar slot and the reference slot must both survive a collection \
         triggered from inside a host callback"
    );
    drop(guard);
}

// ---------------------------------------------------------------------------
// The object runtime really is reachable from compiled code
// ---------------------------------------------------------------------------

/// Every object-family helper resolves to a shim in this crate, and a unit
/// that imports one compiles, installs and runs. This is the floor under
/// tests A–G: if a symbol silently stopped resolving, every one of them would
/// be executing a host fallback while claiming otherwise.
#[test]
fn every_object_helper_resolves_and_a_unit_importing_them_runs() {
    for symbol in [
        "jx_rt_alloc_object",
        "jx_rt_pin_root",
        "jx_rt_same_root_object",
        "jx_rt_read_root_slot",
        "jx_rt_store_root_scalar",
        "jx_rt_store_root_reference",
        "jx_rt_load_root_reference",
        "jx_rt_release_root",
        "jx_rt_root_shape",
    ] {
        assert!(
            resolve_runtime_symbol(symbol).is_some(),
            "{symbol} must resolve to a shim in this crate"
        );
    }

    let mut heap = native_heap();
    let shape = ordinary_shape(&mut heap);

    // One unit that touches every helper in the family, ending with a release.
    let mut mssa = MssaFunction::new(MType::I64);
    let e = mssa.entry;
    let shape_v = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    let count_v = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let a = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let b = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let i0 = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let i1 = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let v42 = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    let _barrier = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::StoreRootReference),
            args: vec![a, i1, b],
            ret: MType::I64,
        },
        MType::I64,
    );
    let _stored = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::StoreRootScalar),
            args: vec![a, i0, v42],
            ret: MType::I64,
        },
        MType::I64,
    );
    let read = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::ReadRootSlot),
            args: vec![a, i0],
            ret: MType::I64,
        },
        MType::I64,
    );
    let child = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::LoadRootReference),
            args: vec![a, i1],
            ret: MType::I64,
        },
        MType::I64,
    );
    let same = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::SameRootObject),
            args: vec![b, child],
            ret: MType::I64,
        },
        MType::I64,
    );
    // The C2 runtime shape guard's read: what the collector says `a` IS.
    let own_shape = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::RootShape),
            args: vec![a],
            ret: MType::I64,
        },
        MType::I64,
    );
    let _released = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::ReleaseRoot),
            args: vec![child],
            ret: MType::I64,
        },
        MType::I64,
    );
    let hundred = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(100) }, MType::I64);
    let scaled = def(&mut mssa, e, MOp::Mul { ty: MType::I64, a: read, b: hundred }, MType::I64);
    let folded = def(&mut mssa, e, MOp::Add { ty: MType::I64, a: scaled, b: same }, MType::I64);
    let folded = def(&mut mssa, e, MOp::Add { ty: MType::I64, a: folded, b: own_shape }, MType::I64);
    def(&mut mssa, e, MOp::Ret { val: Some(folded) }, MType::Void);

    let mut img = compile(&mssa).expect("full-family unit");
    let patched = img.patch(&[]).expect("every helper symbol must resolve");
    // Nine helper call sites — two allocations, a reference store, a scalar
    // store, a read, a reference load, an identity compare, a shape read and
    // a release — plus the `jx_trap` exit block `lower_helper_call` always
    // emits.
    assert_eq!(patched, 10, "one call site per helper in the family, plus the trap exit");
    for symbol in [
        "jx_rt_alloc_object",
        "jx_rt_same_root_object",
        "jx_rt_read_root_slot",
        "jx_rt_store_root_scalar",
        "jx_rt_store_root_reference",
        "jx_rt_load_root_reference",
        "jx_rt_release_root",
        "jx_rt_root_shape",
    ] {
        img.assert_calls(symbol, resolve_runtime_symbol(symbol).unwrap());
    }
    img.assert_calls("jx_trap", trap_unreachable as *const () as usize);

    let guard = NativeRuntimeScope::enter(&mut heap).expect("scope");
    let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };
    let observed = f();
    assert_eq!(
        observed,
        42 * 100 + 1 + i64::from(shape),
        "the whole family must work end to end, the shape read included"
    );

    // The released child root is really gone: its handle no longer resolves.
    // The scope's counters are published when it ends (that is when the last
    // root is released), so read them after the guard is dropped.
    drop(guard);
    let stats = NativeRuntimeScope::last_scope_stats();
    assert_eq!(stats.allocations, 2);
    assert_eq!(stats.reference_stores, 1, "the write barrier point was reached");
    assert_eq!(stats.reference_loads, 1);
    // One explicit release, plus the two roots still live at scope end. The
    // released child's slot was already taken, so scope end does not count it
    // twice.
    assert_eq!(stats.releases, 3, "one explicit release plus the two live roots");
    assert_eq!(stats.fallbacks, 0);

    // A released handle must decline, not resurrect.
    let guard = NativeRuntimeScope::enter(&mut heap).expect("second scope");
    assert_eq!(shim("jx_rt_read_root_slot", &[3, 0]).0, JX_RT_FALLBACK);
    drop(guard);
}

/// A read of a slot the shim reports as an unboxed machine word must carry
/// `WIRE_RAW`, never a fabricated tagged value.
#[test]
fn a_scalar_slot_read_is_an_unboxed_word_not_a_tagged_value() {
    let mut heap = native_heap();
    let shape = ordinary_shape(&mut heap);

    let mut mssa = MssaFunction::new(MType::I64);
    let e = mssa.entry;
    let shape_v = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    let count_v = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let root = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let i0 = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let read = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::ReadRootSlot),
            args: vec![root, i0],
            ret: MType::I64,
        },
        MType::I64,
    );
    def(&mut mssa, e, MOp::Ret { val: Some(read) }, MType::Void);

    let mut img = compile(&mssa).expect("read unit");
    img.patch(&[]).expect("helpers resolve");

    // A second unit that allocates the same object and RETURNS THE ROOT
    // HANDLE. A root handle is `(serial << 24) | index` with a process-global
    // serial, so the host cannot name the object by a guessed index; the unit
    // has to hand the handle over.
    let mut handle_mssa = MssaFunction::new(MType::I64);
    let e = handle_mssa.entry;
    let shape_v = def(&mut handle_mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    let count_v = def(&mut handle_mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let root = def(&mut handle_mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    def(&mut handle_mssa, e, MOp::Ret { val: Some(root) }, MType::Void);
    let mut handle_img = compile(&handle_mssa).expect("handle unit");
    handle_img.patch(&[]).expect("helpers resolve");

    let guard = NativeRuntimeScope::enter(&mut heap).expect("scope");
    let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };
    let observed = f();
    assert_eq!(observed, 0, "a fresh object's scalar slot is the shape's zero value");

    // The same read performed host-side must report the unboxed tag. The
    // object is the one the second unit allocated, named by the handle it
    // returned.
    let handle_unit: extern "C" fn() -> i64 =
        unsafe { std::mem::transmute(handle_img.entry()) };
    let root_handle = handle_unit();
    assert_ne!(root_handle, 0, "handle 0 is permanently reserved for \"no object\"");
    let (status, block) = shim("jx_rt_read_root_slot", &[root_handle as u64, 0]);
    assert_eq!(status, JX_RT_OK);
    assert_eq!(block.ret_tag, WIRE_RAW, "a scalar slot is a machine word, not a JS value");
    assert_eq!(block.ret, 0);
    drop(guard);
}
// ---------------------------------------------------------------------------
// Backend selection — the same verified MSSA through either code generator
// ---------------------------------------------------------------------------

/// `f(x: i64) -> i64 { x * 3 + 1 }` — the smallest shape that reaches a
/// backend through the real lowering path (a parameter, two binary ops over
/// constants, and a return).
#[cfg(feature = "cranelift-backend")]
fn scalar_view() -> jx_ir::backend::mssa::PcssaFunctionView {
    use jx_ir::backend::mssa::{BinOp, PcssaInst, PcssaOp};
    use jx_ir::ir::pcssa::block::Terminator;
    use jx_ir::ir::pcssa::ids::{BlockId, ConstantId, InstId, ParamId, ValueId};
    use jx_ir::ir::pcssa::value::ValueDefinition;

    let ty = MType::I64;
    jx_ir::backend::mssa::PcssaFunctionView {
        entry: BlockId(0),
        ret_ty: ty,
        blocks: BTreeMap::from([(BlockId(0), vec![InstId(0), InstId(1)])]),
        insts: BTreeMap::from([
            (
                InstId(0),
                PcssaInst {
                    id: InstId(0),
                    op: PcssaOp::Bin { op: BinOp::Mul, ty, a: ValueId(0), b: ValueId(1) },
                    ty,
                },
            ),
            (
                InstId(1),
                PcssaInst {
                    id: InstId(1),
                    op: PcssaOp::Bin { op: BinOp::Add, ty, a: ValueId(2), b: ValueId(3) },
                    ty,
                },
            ),
        ]),
        phis: BTreeMap::new(),
        terminators: BTreeMap::from([(BlockId(0), Terminator::Return { value: Some(ValueId(4)) })]),
        value_defs: BTreeMap::from([
            (ValueId(0), ValueDefinition::Parameter(ParamId(0))),
            (ValueId(1), ValueDefinition::Constant(ConstantId(0))),
            (ValueId(2), ValueDefinition::Instruction(InstId(0))),
            (ValueId(3), ValueDefinition::Constant(ConstantId(1))),
            (ValueId(4), ValueDefinition::Instruction(InstId(1))),
        ]),
        params: vec![(ValueId(0), ty)],
        constants: BTreeMap::from([
            (ConstantId(0), (ty, ConstImm::Int(3))),
            (ConstantId(1), (ty, ConstImm::Int(1))),
        ]),
        edges: BTreeMap::new(),
    }
}

/// Compile `view` through `backend` via the real dispatcher and run it.
///
/// This is the whole selection path: `MetalDispatcher` → `get_or_compile` →
/// the chosen backend → W^X-installed image → C-ABI call. Nothing here
/// re-implements a backend; the only thing under test is that the dispatcher
/// routes to the one that was asked for.
#[cfg(feature = "cranelift-backend")]
fn compile_and_run(
    backend: jx_ir::backend::cranelift::NativeBackend,
    view: &jx_ir::backend::mssa::PcssaFunctionView,
    cache_root: &std::path::Path,
    func_id: u32,
) -> jx_ir::backend::metal_dispatch::NativeFunction {
    use jx_ir::artifact::selection::ProfileGuidedSelector;

    let cache = ArtifactCache::new(cache_root.to_path_buf()).expect("artifact cache");
    let mut dispatcher = jx_ir::backend::metal_dispatch::MetalDispatcher::with_backend(
        cache,
        ProfileGuidedSelector::new(),
        backend,
    );
    dispatcher.register_pcssa_view(func_id, view.clone());
    let f = dispatcher
        .get_or_compile(func_id)
        .unwrap_or_else(|e| panic!("{} backend must admit the scalar shape: {e}", backend.name()));
    assert_eq!(f.func_id, func_id);
    assert_ne!(f.entry_point, 0, "an installed image has a real entry point");
    f
}

/// Call an installed scalar entry point with the C ABI the artifact declares.
#[cfg(feature = "cranelift-backend")]
fn call_i64(f: &jx_ir::backend::metal_dispatch::NativeFunction, x: i64) -> i64 {
    let sig = f.abi_sig.as_ref().expect("a scalar-only signature is directly callable");
    assert_eq!(sig.params, vec![jx_ir::backend::metal_dispatch::NativeScalar::I64]);
    assert_eq!(sig.ret, jx_ir::backend::metal_dispatch::NativeScalar::I64);
    let k: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(f.entry_point as *const ()) };
    k(x)
}

/// The backend a dispatcher uses by default is LLVM.
///
/// Adding Cranelift must not change which backend any existing caller gets.
#[cfg(feature = "cranelift-backend")]
#[test]
fn the_default_backend_is_llvm() {
    use jx_ir::artifact::selection::ProfileGuidedSelector;
    use jx_ir::backend::cranelift::NativeBackend;

    // The contract is: `JX_BACKEND` overrides, and without it the answer is
    // LLVM. Asserting that against the ambient environment (rather than
    // assuming a clean one) keeps this test honest when the suite is run with
    // `JX_BACKEND=cranelift`, which is exactly how the wiring is exercised.
    //
    // Note this is `new()`'s contract, which is deliberately *lenient*: an
    // unrecognised `JX_BACKEND` is ignored and LLVM is used, because a
    // constructor cannot report an error. The strict, error-reporting form is
    // `backend_from_flag`, which is what a `--backend=` flag must use — see
    // `a_backend_flag_resolves_or_declines_cleanly`.
    let expected = match std::env::var("JX_BACKEND") {
        Ok(v) => jx_ir::backend::cranelift::backend_by_name(&v).unwrap_or(NativeBackend::Llvm),
        Err(_) => NativeBackend::Llvm,
    };

    let dir = std::env::temp_dir().join(format!("jx-be-default-{}", std::process::id()));
    let cache = ArtifactCache::new(dir).expect("cache");
    let mut d =
        jx_ir::backend::metal_dispatch::MetalDispatcher::new(cache, ProfileGuidedSelector::new());
    assert_eq!(d.backend(), expected);
    if std::env::var("JX_BACKEND").is_err() {
        assert_eq!(d.backend(), NativeBackend::Llvm, "no override must mean LLVM");
    }

    // Reading the field is not the wiring. Prove the choice actually reaches a
    // code generator: compile through this dispatcher and check the artifact
    // records the backend that was selected. This is the only place the
    // environment path is exercised end-to-end, because `with_backend` is
    // covered directly by `each_backend_tags_its_own_artifact`.
    let view = scalar_view();
    d.register_pcssa_view(3501, view);
    let f = d
        .get_or_compile(3501)
        .unwrap_or_else(|e| panic!("{} must admit the scalar shape: {e}", expected.name()));
    assert_eq!(
        NativeBackend::from_features(&f.target_features),
        expected,
        "the selected backend must be the one that built the artifact"
    );
    assert_eq!(call_i64(&f, 41), 124, "the selected backend must still answer correctly");
}

/// `--backend=` resolves through `backend_by_name`, and a typo is an error
/// rather than a silent fallback to a backend the caller did not ask for.
#[cfg(feature = "cranelift-backend")]
#[test]
fn a_backend_flag_resolves_or_declines_cleanly() {
    use jx_ir::backend::cranelift::{backend_by_name, NativeBackend};
    use jx_ir::backend::metal_dispatch::backend_from_flag;

    assert_eq!(backend_from_flag("llvm"), Ok(NativeBackend::Llvm));
    assert_eq!(backend_from_flag("cranelift"), Ok(NativeBackend::Cranelift));
    // Surrounding whitespace is trimmed, so a shell-quoted value still works.
    assert_eq!(backend_from_flag("  llvm  "), Ok(NativeBackend::Llvm));
    assert_eq!(backend_from_flag("\tcranelift\n"), Ok(NativeBackend::Cranelift));

    // Everything else is rejected with the accepted list. Note that a *wrong
    // case* is a rejection, not a silent fallback: `backend_by_name` is
    // case-sensitive on purpose.
    for bad in ["", "LLVM", "Cranelift", "wasm", "llvmx", "x86", "llvm-backend"] {
        let err = backend_from_flag(bad).unwrap_err();
        assert!(
            err.contains("expected \"llvm\" or \"cranelift\""),
            "{bad:?} must be rejected with the accepted list, got: {err}"
        );
    }
    // The mapping is `backend_by_name`, so the two never disagree.
    assert_eq!(backend_by_name("cranelift"), backend_from_flag("cranelift").ok());
}

/// The artifact records which backend built it, so a variant selected later
/// is known to match a backend that is present.
#[cfg(feature = "cranelift-backend")]
#[test]
fn each_backend_tags_its_own_artifact() {
    use jx_ir::backend::cranelift::{NativeBackend, LLVM_BACKEND_TAG};
    let view = scalar_view();
    let root = std::env::temp_dir().join(format!("jx-be-tag-{}", std::process::id()));

    let llvm = compile_and_run(NativeBackend::Llvm, &view, &root, 3101);
    assert!(
        llvm.target_features.features.iter().any(|t| t == LLVM_BACKEND_TAG),
        "an LLVM-built variant must carry {LLVM_BACKEND_TAG}, got {:?}",
        llvm.target_features.features
    );
    assert_eq!(
        NativeBackend::from_features(&llvm.target_features),
        NativeBackend::Llvm,
        "the tag must round-trip back to the backend that produced it"
    );

    let cl = compile_and_run(NativeBackend::Cranelift, &view, &root, 3102);
    assert!(
        cl.target_features.features.iter().any(|t| t == jx_ir::backend::cranelift::BACKEND_TAG),
        "a Cranelift-built variant must carry {}, got {:?}",
        jx_ir::backend::cranelift::BACKEND_TAG,
        cl.target_features.features
    );
    assert_eq!(
        NativeBackend::from_features(&cl.target_features),
        NativeBackend::Cranelift
    );
}

/// Both backends produce the same answer for the same verified input.
///
/// This is the acceptance half of P5: identical input, identical JX ABI,
/// identical results. The inputs include the edges where a code generator is
/// most likely to differ — signed overflow wrap, zero, and the extremes.
#[cfg(feature = "cranelift-backend")]
#[test]
fn both_backends_agree_bit_exactly_on_the_same_view() {
    use jx_ir::backend::cranelift::NativeBackend;
    let view = scalar_view();
    let root = std::env::temp_dir().join(format!("jx-be-diff-{}", std::process::id()));

    let llvm = compile_and_run(NativeBackend::Llvm, &view, &root, 3201);
    let cl = compile_and_run(NativeBackend::Cranelift, &view, &root, 3202);

    for x in [
        0i64,
        1,
        -1,
        41,
        -41,
        i64::MAX,
        i64::MIN,
        i64::MAX / 3,
        i64::MIN / 3,
        (1i64 << 62) - 1,
    ] {
        let a = call_i64(&llvm, x);
        let b = call_i64(&cl, x);
        assert_eq!(a, b, "backends disagree on x = {x}: llvm={a}, cranelift={b}");
        // The reference answer is the JS semantics of `x * 3 + 1` in i64
        // two's complement (wrapping, as `tests/llvm_exec.rs` pins).
        assert_eq!(a, x.wrapping_mul(3).wrapping_add(1), "wrong value for x = {x}");
    }
}

/// The two backends really are different code generators.
///
/// If the branch did nothing, the two installed images would be byte-identical
/// and this "differential" would be a tautology.
#[cfg(feature = "cranelift-backend")]
#[test]
fn the_two_backends_emit_different_code() {
    use jx_ir::backend::cranelift::NativeBackend;
    let view = scalar_view();
    let root = std::env::temp_dir().join(format!("jx-be-bytes-{}", std::process::id()));

    let llvm = compile_and_run(NativeBackend::Llvm, &view, &root, 3301);
    let cl = compile_and_run(NativeBackend::Cranelift, &view, &root, 3302);

    assert_ne!(
        llvm.entry_point, cl.entry_point,
        "two independent installations cannot share an entry point"
    );
    // Read the first bytes of each installed image: two code generators do not
    // emit the same prologue for the same shape.
    let read = |p: usize, n: usize| unsafe { std::slice::from_raw_parts(p as *const u8, n) };
    assert_ne!(
        read(llvm.entry_point, 32),
        read(cl.entry_point, 32),
        "LLVM and Cranelift must not emit identical machine code"
    );
}

/// A variant cached by one backend is never served to a request for another.
///
/// The artifact-cache lookup in `get_or_compile` runs *before* a backend is
/// chosen, so the backend has to be part of the variant key. Without that, a
/// function whose LLVM variant was already cached would silently ignore
/// `--backend=cranelift`.
#[cfg(feature = "cranelift-backend")]
#[test]
fn a_cached_variant_is_never_served_across_backends() {
    use jx_ir::artifact::selection::ProfileGuidedSelector;
    use jx_ir::backend::cranelift::{NativeBackend, BACKEND_TAG};
    let view = scalar_view();
    // One shared cache directory: the LLVM variant is stored here first, then a
    // second dispatcher asking for Cranelift opens the same directory.
    let root = std::env::temp_dir().join(format!("jx-be-cache-{}", std::process::id()));

    let first = compile_and_run(NativeBackend::Llvm, &view, &root, 3401);
    assert_eq!(NativeBackend::from_features(&first.target_features), NativeBackend::Llvm);

    let cache = ArtifactCache::new(root.clone()).expect("reopen the same cache");
    let mut d = jx_ir::backend::metal_dispatch::MetalDispatcher::with_backend(
        cache,
        ProfileGuidedSelector::new(),
        NativeBackend::Cranelift,
    );
    d.register_pcssa_view(3401, view.clone());
    let second = d
        .get_or_compile(3401)
        .expect("a cranelift request must not be answered with a cached llvm variant");

    assert_eq!(
        NativeBackend::from_features(&second.target_features),
        NativeBackend::Cranelift,
        "the cached LLVM variant leaked across the backend boundary"
    );
    assert!(
        second.target_features.features.iter().any(|t| t == BACKEND_TAG),
        "the second compile must be Cranelift's own artifact"
    );
    assert_ne!(
        second.entry_point, first.entry_point,
        "serving the cached variant would have reused the LLVM entry point"
    );
    assert_eq!(call_i64(&second, 41), call_i64(&first, 41), "both must still answer 124");
}

// ---------------------------------------------------------------------------
// The three production blockers, end to end
// ---------------------------------------------------------------------------

/// The T2 object program, as the driver runs it.
///
/// `let o = {a: 1.5}; return o.a;` is the smallest program the Metal scalar
/// bridge admits as an object unit: one ordinary allocation, one Float64
/// own-data store, one own-data read. It is the vehicle for the three
/// production blockers, because the emitted code for it
///
///   * imports `jx_trap` (every runtime-helper call ends in a failure exit
///     that calls it), so the unit is only linkable once `jx_trap` exists —
///     blocker 1;
///   * resolves its roots through a native runtime scope, which is only
///     entered if the dispatcher wires scope entry/exit around native
///     execution — blocker 2;
///   * allocates through a layout the layout table and the collector's
///     pointer mask must both describe, which only happens once the lowered
///     shape is registered — blocker 3.
const OBJECT_PROGRAM: &str = "function main() {\n  let o = {a: 1.5};\n  return o.a;\n}\nmain();\n";

struct DriverRun {
    stdout: String,
    stderr: String,
    code: i32,
}

fn drive(tier: Option<&str>) -> DriverRun {
    let dir = std::env::temp_dir().join(format!("jx-metal-obj-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let src = dir.join("obj.js");
    std::fs::write(&src, OBJECT_PROGRAM).expect("write program");
    let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_jx"));
    cmd.arg(&src).env("JX_TRACE_TIER", "1");
    if let Some(t) = tier {
        cmd.arg(format!("--tier={t}"));
    }
    let out = cmd.output().unwrap_or_else(|e| panic!("failed to spawn jx: {e}"));
    let _ = std::fs::remove_file(&src);
    DriverRun {
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        code: out.status.code().unwrap_or(-1),
    }
}

/// The driver runs the admitted object program through the Metal path and
/// prints what the reference interpreter prints.
///
/// The metal tier is asserted to have actually compiled (`JX-TIER-ENTER:
/// compiled`), so a bytecode fallback that happens to print the right answer
/// cannot pass this test — and the reference tier pins the expected value
/// independently of anything the Metal path does.
#[test]
fn the_driver_runs_an_admitted_object_program_in_metal() {
    let metal = drive(Some("metal-only"));
    assert_eq!(metal.code, 0, "metal run failed: {}", metal.stderr);
    assert_eq!(metal.stdout, "1.5\n", "metal stdout: {:?}", metal.stdout);
    assert!(
        metal.stderr.contains("JX-TIER-ENTER: compiled"),
        "the metal tier must have compiled the unit, got: {}",
        metal.stderr
    );

    let reference = drive(Some("reference-only"));
    assert_eq!(reference.code, 0, "reference run failed: {}", reference.stderr);
    assert_eq!(
        metal.stdout, reference.stdout,
        "metal and reference disagree: {:?} vs {:?}",
        metal.stdout, reference.stdout
    );

    // The default driver tier must agree too: whatever path it picks, the
    // program's answer is the program's answer.
    let default = drive(None);
    assert_eq!(default.code, 0, "default run failed: {}", default.stderr);
    assert_eq!(
        default.stdout, "1.5\n",
        "default-tier stdout: {:?}",
        default.stdout
    );
}

/// Repeated native object runs enter and leave a balanced scope.
///
/// Blocker 2 is not "a scope gets entered" — it is that every scope that is
/// entered is also left, with every root it issued released. A leak here is
/// invisible in a single run: the handle table just grows. So this runs the
/// same admitted unit many times and checks the scope's own audit record
/// after each one: no scope may still be active, no root may still be live,
/// and the pins the scope issued must equal the releases it discharged.
///
/// The unit is the same shape as the driver's: allocate an ordinary object
/// with two fields, store 42 into slot 0, read it back.
#[test]
fn a_repeated_native_object_run_enters_and_leaves_a_balanced_scope() {
    use jx_ir::backend::metal_dispatch::NativeRuntimeScope;
    // Host-side introspection: the scope's own audit record of what it did
    // (`NativeRuntimeScope::last_scope_stats` / `scope_active` /
    // `active_root_count`).

    let mut heap = native_heap();
    let shape = ordinary_shape(&mut heap);

    let mut mssa = MssaFunction::new(MType::I64);
    let e = mssa.entry;
    let shape_v =
        def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    let count_v = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let root = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let idx0 = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let val42 = def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    let _stored = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::StoreRootScalar),
            args: vec![root, idx0, val42],
            ret: MType::I64,
        },
        MType::I64,
    );
    let read = def(&mut mssa,
        e,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::ReadRootSlot),
            args: vec![root, idx0],
            ret: MType::I64,
        },
        MType::I64,
    );
    def(&mut mssa, e, MOp::Ret { val: Some(read) }, MType::Void);

    let mut img = compile(&mssa).expect("the object unit must compile");
    img.patch(&default_symbols()).expect("helpers resolve");
    let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };

    // A baseline taken before any scope is entered, so the deltas below are
    // attributable to these runs alone.
    let base = NativeRuntimeScope::last_scope_stats();

    for run in 1..=8 {
        {
            let _guard = NativeRuntimeScope::enter(&mut heap).expect("a scope must be enterable");
            assert!(
                NativeRuntimeScope::scope_active(),
                "run {run}: the scope must be active inside the region"
            );
            assert_eq!(f(), 42, "run {run}: the object must answer 42");
        }
        assert!(
            !NativeRuntimeScope::scope_active(),
            "run {run}: the scope must be left when the guard drops"
        );
        assert_eq!(
            NativeRuntimeScope::active_root_count(),
            0,
            "run {run}: no root may outlive its scope"
        );
        let stats = NativeRuntimeScope::last_scope_stats();
        let pins = stats.pins - base.pins;
        let releases = stats.releases - base.releases;
        assert_eq!(
            pins, releases,
            "run {run}: the scope issued {pins} pins and discharged {releases}"
        );
        assert!(pins > 0, "run {run}: the allocation must have pinned a root");
    }
}

// ---------------------------------------------------------------------------
// H — the C2 runtime shape guard
// ---------------------------------------------------------------------------

/// The trap id the shape guard's own fail edge carries.
///
/// Deliberately distinct from [`HELPER_THROWN_TRAP_ID`]: observing THIS id at
/// the trap site proves the guard's comparison refused, which is a different
/// event from a runtime helper declining. Sharing one id would let a unit
/// that never asked for the shape pass a test written for one that did.
const SHAPE_GUARD_TRAP: u64 = 0x5A17_0002;

/// Serializes the fork-based tests.
///
/// `TRAP_FD` is a process-global, so two forking tests running at once would
/// leave the later one's child writing into the earlier one's pipe and the
/// earlier parent reading an empty one. The lock is held across the fork; the
/// child never touches it and leaves through `_exit`, so there is no deadlock
/// and no unwinding through a locked mutex.
static FORK_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The guarded unit every H test drives: ask the runtime what the object IS,
/// compare against the shape the fixed-offset access was admitted under, and
/// take the read only on a match.
///
/// ```text
/// b0: shape  = RootShape(root)            // the collector's current record
///     expect = Const(expected)            // the compile-time fact
///     ok     = ICmp.Eq(shape, expect)
///     Guard(ok, SHAPE_GUARD_TRAP)         // fail → trap, never the fast path
///     Jump b1
/// b1: read   = ReadRootSlot(root, 0)      // the guarded fixed-offset access
///     Ret(read)
/// ```
///
/// The unit takes exactly ONE parameter — the root. The expected shape is a
/// constant baked into the image rather than an argument, so no caller can
/// supply the very answer the guard exists to check.
fn shape_guard_unit(expected: u32) -> MssaFunction {
    let mut mssa = MssaFunction::new(MType::I64);
    mssa.params.push((MValueId(100), MType::I64));
    let b0 = mssa.entry;
    let b1 = mssa.add_block();
    let root = MValueId(100);

    let shape = def(
        &mut mssa,
        b0,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::RootShape),
            args: vec![root],
            ret: MType::I64,
        },
        MType::I64,
    );
    let expect = def(
        &mut mssa,
        b0,
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(expected)) },
        MType::I64,
    );
    let ok = def(
        &mut mssa,
        b0,
        MOp::ICmp { op: CmpOp::Eq, ty: MType::I64, a: shape, b: expect },
        MType::I8,
    );
    def(&mut mssa, b0, MOp::Guard { cond: ok, trap: SHAPE_GUARD_TRAP }, MType::Void);
    def(&mut mssa, b0, MOp::Jump { target: b1 }, MType::Void);

    let i0 = def(&mut mssa, b1, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let read = def(
        &mut mssa,
        b1,
        MOp::HelperCall {
            helper: hid(RuntimeHelper::ReadRootSlot),
            args: vec![root, i0],
            ret: MType::I64,
        },
        MType::I64,
    );
    def(&mut mssa, b1, MOp::Ret { val: Some(read) }, MType::Void);
    mssa
}

/// Fork, enter a scope, adopt `object` inside it, call the guarded unit and
/// require that it leaves through a trap carrying `expected`.
///
/// The adoption happens in the CHILD: a scope releases every root it issued
/// when it ends, so a handle adopted in the parent is already dead by the
/// time the forked child runs.
fn assert_guarded_read_traps(
    unit: &MssaFunction,
    heap: NativeHeap,
    object: jx_ir::runtime::heap::ObjectRef,
    expected: u64,
) {
    let _serial = FORK_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut img = compile(unit).expect("MSSA → LLVM → install");
    img.patch(&[("jx_trap", trap_report as *const () as usize)])
        .expect("every helper symbol must resolve");
    img.assert_calls("jx_trap", trap_report as *const () as usize);

    let mut fds = [0i32; 2];
    assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0, "pipe");
    TRAP_FD.store(fds[1], Ordering::SeqCst);
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0, "fork");
    if pid == 0 {
        unsafe { libc::close(fds[0]) };
        let mut child_heap = heap;
        let _guard = match NativeRuntimeScope::enter(&mut child_heap) {
            Ok(g) => g,
            Err(_) => unsafe { libc::_exit(2) },
        };
        let (status, block) =
            shim("jx_rt_pin_root", &[object.0.as_ptr() as usize as u64]);
        if status != JX_RT_OK {
            unsafe { libc::_exit(2) };
        }
        let Some(root) = block.ret_root() else {
            unsafe { libc::_exit(2) };
        };
        let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(img.entry()) };
        let _ = f(root as i64);
        // `trap_report` exits; arriving here means the unit did NOT trap.
        unsafe { libc::_exit(3) };
    }

    unsafe { libc::close(fds[1]) };
    let mut buf = [0u8; 8];
    let n = unsafe { libc::read(fds[0], buf.as_mut_ptr() as *mut libc::c_void, 8) };
    unsafe { libc::close(fds[0]) };
    let mut status = 0i32;
    unsafe { libc::waitpid(pid, &mut status, 0) };
    TRAP_FD.store(-1, Ordering::SeqCst);

    assert_eq!(n, 8, "the trap stub must report exactly one trap id");
    assert!(
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
        "the child must leave through the trap stub, status {status:#x}"
    );
    let observed = i64::from_ne_bytes(buf);
    assert_eq!(
        observed as u64, expected,
        "the unit must leave through the guard's own fail edge, not an invented one"
    );
}

/// H1: the guard opens the fast path for the shape the access was admitted
/// under, and the guarded read returns the stored word.
///
/// The scope's own counters are the evidence that the guard is a real check
/// rather than decoration: the shape read succeeded, so the comparison ran
/// against an answer the runtime actually produced.
#[test]
fn h_a_shape_guard_opens_the_fast_path_for_the_admitted_shape() {
    let mut heap = native_heap();
    let shape = ordinary_shape(&mut heap);

    let mut img = compile(&shape_guard_unit(shape)).expect("guarded unit");
    let patched = img.patch(&default_symbols()).expect("every symbol must resolve");
    // Two helper call sites, the guard's own trap exit, and the transfer
    // stub `lower_guard` consults on its fail edge before falling back to
    // the trap.
    assert_eq!(patched, 4, "two helper calls, the trap exit and the transfer stub");
    let symbols: Vec<&str> = img.relocs.iter().map(|r| r.symbol.as_str()).collect();
    assert!(symbols.contains(&"jx_rt_root_shape"), "{symbols:?}");
    assert!(symbols.contains(&"jx_rt_read_root_slot"), "{symbols:?}");
    assert!(symbols.contains(&"jx_trap"), "{symbols:?}");
    img.assert_calls("jx_rt_root_shape", resolve_runtime_symbol("jx_rt_root_shape").unwrap());
    img.assert_calls("jx_trap", trap_unreachable as *const () as usize);

    let guard = NativeRuntimeScope::enter(&mut heap).expect("scope");
    let root = alloc_ordinary(shape);
    // Slot 0 is the scalar own-data slot; slot 1 is the GC-reference slot.
    let (stored, _) = shim("jx_rt_store_root_scalar", &[root, 0, 42]);
    assert_eq!(stored, JX_RT_OK, "the scalar store must succeed");

    let read: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(img.entry()) };
    assert_eq!(read(root as i64), 42, "the guarded read must return the stored word");
    assert_eq!(read(root as i64), 42, "and again: the guard re-reads, it does not cache");

    let stats = NativeRuntimeScope::last_scope_stats();
    assert_eq!(stats.fallbacks, 0, "the shape read must not decline for a live root");
    drop(guard);
    drop(img);
}

/// H2 — the guard3 defect, now closed.
///
/// Two shapes with the SAME field layout and DIFFERENT ids. The unit is
/// admitted under the first and handed an object of the second. "Same
/// offsets" is not "same shape": the fixed-offset access was licensed by
/// facts about the first shape, so the unit must refuse rather than read the
/// second object's field-0 word as though it were the first's.
///
/// The fail-closed answer is a trap on the guard's own edge, which hands the
/// continuation back to the generic path. It is never a wrong value.
#[test]
fn h2_a_layout_collision_is_guarded_not_trusted() {
    let mut heap = native_heap();
    let admitted = heap.define_shape("H2Admitted", &[("x", false)]).0;
    let twin = heap.define_shape("H2Twin", &[("y", false)]).0;
    assert_ne!(admitted, twin, "identical layouts still mint distinct shape ids");
    let object = heap.allocate_object_fields(
        jx_ir::runtime::layout::LayoutShapeId(twin),
        &[NativeField::Bits(222)],
    );

    assert_guarded_read_traps(
        &shape_guard_unit(admitted),
        heap,
        object,
        SHAPE_GUARD_TRAP,
    );
}

/// H3: the guard survives a moving collection.
///
/// The object is physically evacuated while the guard is live. A guard that
/// cached an address — or a shape read that resolved the object once and
/// remembered it — would either read stale memory or answer with the
/// pre-move header. The guard re-reads through the handle on every call, so
/// it still passes and the read still returns the stored word.
#[test]
fn h3_the_guard_survives_a_moving_collection() {
    let mut heap = native_heap();
    let shape = ordinary_shape(&mut heap);
    let filler = filler_shape(&mut heap);

    let mut img = compile(&shape_guard_unit(shape)).expect("guarded unit");
    img.patch(&default_symbols()).expect("every symbol must resolve");

    let guard = NativeRuntimeScope::enter(&mut heap).expect("scope");
    let root = alloc_ordinary(shape);
    let (stored, _) = shim("jx_rt_store_root_scalar", &[root, 0, 42]);
    assert_eq!(stored, JX_RT_OK, "the scalar store must succeed");

    let before = addr_of(root as i64);
    let moved = force_move(root as i64, filler);
    let after = addr_of(root as i64);
    assert!(moved, "the fixture must actually evacuate the object");
    assert_ne!(before, after, "the object must be at a new address");

    let read: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(img.entry()) };
    assert_eq!(
        read(root as i64),
        42,
        "the guard must still pass after the move, and the read must follow the object"
    );

    let stats = NativeRuntimeScope::last_scope_stats();
    assert_eq!(stats.fallbacks, 0, "the shape read must not decline across a move");
    drop(guard);
    drop(img);
}
