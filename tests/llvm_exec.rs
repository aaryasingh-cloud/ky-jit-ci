//! M3 Native Round Trip vertical slice (feature-gated on `llvm-backend`):
//! compile a trivial JX-MSSA function through the real LLVM backend
//! (MSSA → LLVM IR → new-PM pipeline → object file), extract the emitted
//! machine code, W^X-install it, and EXECUTE it through the C ABI.
//!
//! This is the first test that runs LLVM-emitted JX code for real.
#![cfg(feature = "llvm-backend")]

use jx_ir::artifact::cache::ArtifactCache;
use jx_ir::artifact::format::{NativeVariant, StackMap, TargetFeatures, UnwindInfo};
use jx_ir::artifact::install::install_native_variant;
use jx_ir::artifact::selection::ProfileGuidedSelector;
use jx_ir::backend::llvm::builder::HELPER_THROWN_TRAP_ID;
use jx_ir::backend::llvm::{
    link_text_image, ElfRelocation, LlvmBuilder, LlvmEmitter, LlvmPipeline, OptimizationLevel,
};
use jx_ir::backend::metal_dispatch::{
    patch_externals_with_bridge, resolve_runtime_symbol, runtime_helper_dispatch_id, FarCallBridge,
    NativeRuntimeScope, ResolvedExternal, RuntimeHelper, JX_RT_FALLBACK, JX_RT_OK,
    RUNTIME_HELPER_MAX_ARGS, WIRE_RAW, WIRE_UNDEFINED,
};
use jx_ir::backend::mssa::{
    BinOp, CmpOp, ConstImm, MBlockId, MInstId, MOp, MType, MValueId, MssaFunction,
    PcssaFunctionView, PcssaInst, PcssaOp, ShiftOp,
};
use jx_ir::vm::bytecode::BytecodeModule;
use jx_ir::ir::facts::grammar::Fact;
use jx_ir::ir::pcssa::block::{Phi, PhiState, Terminator};
use jx_ir::ir::pcssa::facts_producer::{FactProducer, FactWitness, ObjectModel, ProducedFact};
use jx_ir::ir::pcssa::ids::{BlockId, EdgeId, InstId, InternalDefId, PhiId, ValueId};
use jx_ir::ir::pcssa::ops::{PcConst, PcOp};
use jx_ir::ir::pcssa::value::ValueDefinition;
use jx_ir::verify::PcssaFunction;
use jx_ir::runtime::heap::{Heap as NativeHeap, NativeField};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicI32, Ordering};

// ---------------------------------------------------------------------------
// Compile one MSSA function through LLVM and return executable code + entry.
// ---------------------------------------------------------------------------

fn compile_and_install(
    mssa: &MssaFunction,
    func_name: &str,
) -> Result<(jx_ir::artifact::format::InstalledVariant, usize), String> {
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_exec");
    builder.build_function(mssa)?;

    let triple = inkwell::targets::TargetMachine::get_default_triple();
    let triple_str = triple.as_str().to_str().map_err(|e| e.to_string())?.to_string();

    let pipeline = LlvmPipeline::new(OptimizationLevel::Default, &triple_str)?;
    pipeline.run(builder.module())?;

    let emitter = LlvmEmitter::new(&triple_str)?;
    let obj = emitter.emit(builder.module())?;

    let linked = link_text_image(&obj.code, func_name)?;
    let text = linked.image;
    let sym_off = linked.entry;

    let variant = NativeVariant {
        func_id: 1,
        bytecode_hash: [0u8; 32],
        summary_hashes: vec![],
        target_features: TargetFeatures {
            arch: "x86_64".to_string(),
            features: vec![],
        },
        abi_fingerprint: [0u8; 32],
        code: text,
        relocations: vec![],
        stack_maps: Vec::<StackMap>::new(),
        unwind_info: UnwindInfo {
            func_id: 1,
            frame_size: 0,
            spill_map: HashMap::<u32, u32>::new(),
            gc_ref_offsets: vec![],
            continuation_links: vec![],
        },
    };

    let dir = std::env::temp_dir().join(format!("jx-llvm-exec-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let cache = ArtifactCache::new(dir).map_err(|e| e.to_string())?;
    let installed = install_native_variant(&variant, &cache).map_err(|e| e.to_string())?;
    Ok((installed, sym_off as usize))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// f(x: i64) -> i64 { x + 1 } — executed as native machine code.
#[test]
fn llvm_native_exec_int_add() {
    let mut mssa = MssaFunction::new(MType::I64);
    mssa.params.push((MValueId(100), MType::I64));
    let entry = mssa.entry;
    let one = mssa.add_inst(
        entry,
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) },
        MType::I64,
    );
    let add = mssa.add_inst(
        entry,
        MOp::Add { ty: MType::I64, a: MValueId(100), b: MValueId(one.0) },
        MType::I64,
    );
    let _ret = mssa.add_inst(entry, MOp::Ret { val: Some(MValueId(add.0)) }, MType::Void);

    let (installed, off) = compile_and_install(&mssa, "jx_func_0").expect("compile+install");
    let entry_ptr = unsafe { installed.code_ptr.add(off as usize) };
    let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(entry_ptr) };
    assert_eq!(f(41), 42, "native LLVM code must compute x+1");
    assert_eq!(f(-1), 0);
    // Keep the mapping alive until after the calls.
    drop(installed);
}

/// f(x: f64) -> f64 { x * 2.0 } — scalar Float64 kernel (C5 numeric semantics).
#[test]
fn llvm_native_exec_float_mul() {
    let mut mssa = MssaFunction::new(MType::F64);
    mssa.params.push((MValueId(100), MType::F64));
    let entry = mssa.entry;
    let two = mssa.add_inst(
        entry,
        MOp::Const { ty: MType::F64, imm: ConstImm::Float(2.0f64.to_bits()) },
        MType::F64,
    );
    let mul = mssa.add_inst(
        entry,
        MOp::FMul { ty: MType::F64, a: MValueId(100), b: MValueId(two.0) },
        MType::F64,
    );
    let _ret = mssa.add_inst(entry, MOp::Ret { val: Some(MValueId(mul.0)) }, MType::Void);

    let (installed, off) = compile_and_install(&mssa, "jx_func_0").expect("compile+install");
    let entry_ptr = unsafe { installed.code_ptr.add(off as usize) };
    let f: extern "C" fn(f64) -> f64 = unsafe { std::mem::transmute(entry_ptr) };
    assert_eq!(f(21.0), 42.0, "native LLVM code must compute x*2");
    assert_eq!(f(0.0), 0.0);
    assert!(f(f64::NAN).is_nan(), "NaN must propagate (strict IEEE)");
    drop(installed);
}

/// f() -> i64 { 42 } — constant return, no params.
#[test]
fn llvm_native_exec_const() {
    let mut mssa = MssaFunction::new(MType::I64);
    let entry = mssa.entry;
    let c = mssa.add_inst(
        entry,
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) },
        MType::I64,
    );
    let _ret = mssa.add_inst(entry, MOp::Ret { val: Some(MValueId(c.0)) }, MType::Void);

    let (installed, off) = compile_and_install(&mssa, "jx_func_0").expect("compile+install");
    let entry_ptr = unsafe { installed.code_ptr.add(off as usize) };
    let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(entry_ptr) };
    assert_eq!(f(), 42);
    drop(installed);
}

/// Dynamic f64 input, not a frontend or LLVM constant-folded conversion.
#[test]
fn llvm_native_exec_js_to_int32() {
    let mut mssa = MssaFunction::new(MType::I32);
    mssa.params.push((MValueId(100), MType::F64));
    let entry = mssa.entry;
    let v = mssa.add_inst(entry, MOp::Convert { from: MType::F64, to: MType::I32, val: MValueId(100), js_to_int32: true }, MType::I32);
    mssa.add_inst(entry, MOp::Ret { val: Some(MValueId(v.0)) }, MType::Void);
    let (installed, off) = compile_and_install(&mssa, "jx_func_0").expect("compile+install");
    let f: extern "C" fn(f64) -> i32 = unsafe { std::mem::transmute(installed.code_ptr.add(off)) };
    for (x, want) in [(0.0,0),(-0.0,0),(0.99,0),(-0.99,0),(3.9,3),(-3.9,-3),
        (2147483647.0,i32::MAX),(2147483648.0,i32::MIN),(-2147483648.0,i32::MIN),
        (-2147483649.0,i32::MAX),(4294967295.0,-1),(4294967296.0,0),
        (4294967297.0,1),(-4294967297.0,-1),(9007199254740991.0,-1),
        (f64::NAN,0),(f64::INFINITY,0),(f64::NEG_INFINITY,0),(f64::MAX,0),
        (f64::MIN_POSITIVE,0),(f64::from_bits(1),0)] {
        assert_eq!(f(x),want,"ToInt32({x:?})");
    }
    let mut bits = 0x9e3779b97f4a7c15u64;
    for _ in 0..10000 {
        bits ^= bits << 13; bits ^= bits >> 7; bits ^= bits << 17;
        let x = f64::from_bits(bits);
        let want = if x.is_finite() { (x.trunc() % 4294967296.0) as i64 as i32 } else { 0 };
        assert_eq!(f(x),want,"ToInt32({x:?})");
    }
    drop(installed);
}

// ---------------------------------------------------------------------------
// T2 — own-data property load/store through the Metal bridge
//
// FINAL.md §7 T2 admits a shape-guarded own-property access as a direct
// fixed-offset MSSA access when the facts prove it, and as a guard recipe
// (ExactShape guard + terminal action) when they do not. The facts the bridge
// can actually prove for a Braun `Op::Load`/`Op::Store` are: the object is
// defined by an in-function `Op::AllocObject`, the shape is ordinary, the
// offset maps to a valid slot, the field's static type classifies the slot as
// scalar or reference, and the object never escapes. Under those facts the
// runtime header shape id is immutable and equals the compile-time shape, so
// the `GuardShape` that licensed the access is provably true and discharges as
// a no-op. Everything else declines.
//
// The wire protocol is the P0 root-handle family: `AllocObject` issues a root
// handle, `StoreRootScalar`/`StoreRootReference` write a compile-time-constant
// slot index, `ReadRootSlot`/`LoadRootReference` read one back. A "direct
// fixed offset" is therefore a constant index, not a computed one — there is
// no IC, no name lookup and no prototype walk in the admitted path.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// I8 → I64 / I8 → I32 zero-extension (the `d + (d == 0)` zero-guard shape)
//
// The scalar bridge's division zero-guard (`lower/ast_to_ssa.rs`) emits
//   iszero = I32Eq(b, 0)      — an I8 comparison result (prov = false)
//   safe   = I32Add(b, iszero)
// so an I8 feeds an integer add. Every I8 the MSSA admits is a boolean
// word — `ICmp`/`FCmp` results (always 0/1 in both backends), `Const{Bool}`,
// and `lower_cond_to_bool`'s flag — so widening it is an exact
// zero-extend, never a reinterpretation. These tests pin that: the
// comparison result must reach the add as the exact integer 0 or 1, with
// the upper bits of the widened word zero.
// ---------------------------------------------------------------------------

/// The nbody block-44 shape, end to end through native code:
/// `f(x: i64) -> i64 { x + (x == 0) }` — ICmp → I8, Convert I8→I64, Add.
#[test]
fn llvm_native_exec_i8_zext_zero_guard() {
    let mut mssa = MssaFunction::new(MType::I64);
    mssa.params.push((MValueId(100), MType::I64));
    let entry = mssa.entry;
    let zero = mssa.add_inst(entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let cmp = mssa.add_inst(
        entry,
        MOp::ICmp { op: CmpOp::Eq, ty: MType::I64, a: MValueId(100), b: MValueId(zero.0) },
        MType::I8,
    );
    let wide = mssa.add_inst(
        entry,
        MOp::Convert { from: MType::I8, to: MType::I64, val: MValueId(cmp.0), js_to_int32: false },
        MType::I64,
    );
    let add = mssa.add_inst(
        entry,
        MOp::Add { ty: MType::I64, a: MValueId(100), b: MValueId(wide.0) },
        MType::I64,
    );
    mssa.add_inst(entry, MOp::Ret { val: Some(MValueId(add.0)) }, MType::Void);

    let (installed, off) = compile_and_install(&mssa, "jx_func_0").expect("compile+install");
    let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(installed.code_ptr.add(off)) };
    for x in [0i64, 1, -1, 2, -2, 41, -41, i64::MIN, i64::MAX, 1 << 40, -(1 << 40)] {
        let want = x + (x == 0) as i64;
        assert_eq!(f(x), want, "zero-guard x={x}: native must compute x + (x == 0)");
    }
    drop(installed);
}

/// The same guard subtracted, so a wrong extension (garbage upper bits,
/// sign extension, truncation) cannot hide inside an add:
/// `f(x: i64) -> i64 { 100 - (x == 0) }`.
#[test]
fn llvm_native_exec_i8_zext_exact_bits() {
    let mut mssa = MssaFunction::new(MType::I64);
    mssa.params.push((MValueId(100), MType::I64));
    let entry = mssa.entry;
    let zero = mssa.add_inst(entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let hundred = mssa.add_inst(entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(100) }, MType::I64);
    let cmp = mssa.add_inst(
        entry,
        MOp::ICmp { op: CmpOp::Eq, ty: MType::I64, a: MValueId(100), b: MValueId(zero.0) },
        MType::I8,
    );
    let wide = mssa.add_inst(
        entry,
        MOp::Convert { from: MType::I8, to: MType::I64, val: MValueId(cmp.0), js_to_int32: false },
        MType::I64,
    );
    let sub = mssa.add_inst(
        entry,
        MOp::Sub { ty: MType::I64, a: MValueId(hundred.0), b: MValueId(wide.0) },
        MType::I64,
    );
    mssa.add_inst(entry, MOp::Ret { val: Some(MValueId(sub.0)) }, MType::Void);

    let (installed, off) = compile_and_install(&mssa, "jx_func_0").expect("compile+install");
    let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(installed.code_ptr.add(off)) };
    for x in [0i64, 1, -1, 7, -7, i64::MIN, i64::MAX] {
        // 100 - (x == 0): exactly 99 when x is zero, 100 otherwise. A
        // sign-extended or garbage-upper-bits result would miss by 2^64-k.
        assert_eq!(f(x), 100 - (x == 0) as i64, "exact-bits x={x}");
    }
    drop(installed);
}

/// `f(x: i64) -> i32 { 40 + (x == 0) }` — the I8 → I32 arm: the comparison
/// result widened to 32 bits and consumed by an I32 add.
#[test]
fn llvm_native_exec_i8_zext_i32() {
    let mut mssa = MssaFunction::new(MType::I32);
    mssa.params.push((MValueId(100), MType::I64));
    let entry = mssa.entry;
    let zero = mssa.add_inst(entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let forty = mssa.add_inst(entry, MOp::Const { ty: MType::I32, imm: ConstImm::Int(40) }, MType::I32);
    let cmp = mssa.add_inst(
        entry,
        MOp::ICmp { op: CmpOp::Eq, ty: MType::I64, a: MValueId(100), b: MValueId(zero.0) },
        MType::I8,
    );
    let wide = mssa.add_inst(
        entry,
        MOp::Convert { from: MType::I8, to: MType::I32, val: MValueId(cmp.0), js_to_int32: false },
        MType::I32,
    );
    let add = mssa.add_inst(
        entry,
        MOp::Add { ty: MType::I32, a: MValueId(forty.0), b: MValueId(wide.0) },
        MType::I32,
    );
    mssa.add_inst(entry, MOp::Ret { val: Some(MValueId(add.0)) }, MType::Void);

    let (installed, off) = compile_and_install(&mssa, "jx_func_0").expect("compile+install");
    let f: extern "C" fn(i64) -> i32 = unsafe { std::mem::transmute(installed.code_ptr.add(off)) };
    for x in [0i64, 1, -1, 12345, i64::MIN, i64::MAX] {
        assert_eq!(f(x), 40 + (x == 0) as i32, "i32 zext x={x}");
    }
    drop(installed);
}

/// Adversarial: the two new arms are the ONLY I8 conversions admitted.
/// A cross-class conversion (I8 → F64, F64 → I8) and an unadmitted
/// narrowing (I64 → I8) must still be refused — a bitcast there would be
/// ill-formed (differing bit widths) rather than a value-preserving rewrite.
/// The unit declines, which falls back to the JX-VM; nothing is silently
/// widened or narrowed. Each case's input is a parameter of the declared
/// `from` type, so the refusal is the conversion's own, not a type
/// mismatch's, and the ill-formed bitcast is an instruction the verifier
/// rejects rather than a constant expression it may accept.
#[test]
fn llvm_native_exec_i8_convert_refuses_everything_else() {
    // (from, to, parameter type feeding the conversion, what)
    for (from, to, pty, what) in [
        (MType::I8, MType::F64, MType::I64, "I8 -> F64 (cross-class)"),
        (MType::F64, MType::I8, MType::F64, "F64 -> I8 (cross-class)"),
        (MType::I64, MType::I8, MType::I64, "I64 -> I8 (unadmitted narrowing)"),
        (MType::I8, MType::I16, MType::I64, "I8 -> I16 (outside the admitted pair)"),
    ] {
        let mut mssa = MssaFunction::new(to);
        mssa.params.push((MValueId(100), pty));
        let entry = mssa.entry;
        let input = if from == MType::I8 {
            // An I8 input is a comparison result over the I64 parameter.
            let zero = mssa.add_inst(entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
            let cmp = mssa.add_inst(
                entry,
                MOp::ICmp { op: CmpOp::Eq, ty: MType::I64, a: MValueId(100), b: MValueId(zero.0) },
                MType::I8,
            );
            MValueId(cmp.0)
        } else {
            MValueId(100)
        };
        let conv = mssa.add_inst(
            entry,
            MOp::Convert { from, to, val: input, js_to_int32: false },
            to,
        );
        mssa.add_inst(entry, MOp::Ret { val: Some(MValueId(conv.0)) }, MType::Void);
        let r = compile_and_install(&mssa, "jx_func_0");
        assert!(r.is_err(), "{what}: must be refused, not silently converted");
    }
}

/// A heap configured so allocation genuinely collects: a 64 KB nursery,
/// promotion after one survival, every threshold at its minimum.
fn t2_heap() -> NativeHeap {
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
fn t2_owner_shape(heap: &mut NativeHeap) -> u32 {
    heap.define_shape("Ordinary", &[("scalar", false), ("next", true)]).0
}

/// A one-scalar-field shape, used as the reference child.
fn t2_child_shape(heap: &mut NativeHeap) -> u32 {
    heap.define_shape("Child", &[("v", false)]).0
}

/// A ~4 KB all-scalar shape, used to fill the nursery and force a real moving
/// collection from inside a scope.
fn t2_filler_shape(heap: &mut NativeHeap) -> u32 {
    heap.define_shape("Filler", &[("f", false); 512]).0
}

/// The reserved dispatch id a `MOp::HelperCall` names.
fn t2_hid(helper: RuntimeHelper) -> u32 {
    runtime_helper_dispatch_id(helper)
}

/// Append an instruction and return the VALUE it defines.
fn t2_def(mssa: &mut MssaFunction, block: MBlockId, op: MOp, ty: MType) -> MValueId {
    MValueId(mssa.add_inst(block, op, ty).0)
}

/// An installed native image plus everything needed to call into it.
struct T2Image {
    installed: jx_ir::artifact::format::InstalledVariant,
    entry: usize,
    relocs: Vec<ElfRelocation>,
    bridge: Option<FarCallBridge>,
    _dir: PathBuf,
}

impl T2Image {
    fn entry(&self) -> *const u8 {
        assert!(self.entry < self.installed.code_size, "entry outside the image");
        unsafe { self.installed.code_ptr.add(self.entry) }
    }

    /// Resolve every external and write its rel32. `extra` is consulted first
    /// (test-owned symbols such as the trap stub), then the declared
    /// runtime-helper table. An unresolved external is an error, never a
    /// silently-zeroed call site.
    fn patch(&mut self, extra: &[(&str, usize)]) -> Result<usize, String> {
        let mut patches: Vec<ResolvedExternal> = Vec::with_capacity(self.relocs.len());
        for r in &self.relocs {
            let addr = extra
                .iter()
                .find(|(name, _)| *name == r.symbol)
                .map(|(_, a)| *a)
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
        let carried =
            unsafe { std::ptr::read_unaligned((thunk as *const u8).add(2) as *const u64) as usize };
        assert_eq!(carried, expected, "the thunk must carry the symbol's own address");
    }
}

/// Compile one MSSA function through LLVM and install it, unpatched.
fn t2_compile(mssa: &MssaFunction) -> Result<T2Image, String> {
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_metal_t2");
    let entry_fn = builder.build_function(mssa)?;
    // C4 coverage is an independent check, not a build side effect: run it here
    // so a unit whose safepoint map misses a live value fails the test rather
    // than reaching the artifact.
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
        stack_maps: Vec::<StackMap>::new(),
        unwind_info: UnwindInfo {
            func_id: 1,
            frame_size: 0,
            spill_map: HashMap::<u32, u32>::new(),
            gc_ref_offsets: vec![],
            continuation_links: vec![],
        },
    };

    let dir = std::env::temp_dir().join(format!("jx-metal-t2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let cache = ArtifactCache::new(dir.clone()).map_err(|e| e.to_string())?;
    let installed = install_native_variant(&variant, &cache).map_err(|e| e.to_string())?;
    Ok(T2Image { installed, entry, relocs, bridge: None, _dir: dir })
}

/// Write end of the trap-reporting pipe, or -1 when none is open.
static T2_TRAP_FD: AtomicI32 = AtomicI32::new(-1);

/// Serializes the fork-based tests.
///
/// The pipe's write end is a process-global, so two forking tests running at
/// once would leave the later one's child writing into the earlier one's pipe
/// and the earlier parent reading an empty one. The lock is held across the
/// fork; the child never touches it and leaves through `_exit`, so there is no
/// deadlock and no unwinding through a locked mutex.
static T2_FORK_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Report the trap id and leave. `lower_trap` emits `call jx_trap` followed by
/// `unreachable`, so a trap stub MUST NOT return.
extern "C" fn t2_trap_report(trap_id: i64) {
    let fd = T2_TRAP_FD.load(Ordering::SeqCst);
    if fd >= 0 {
        let bytes = trap_id.to_ne_bytes();
        let wrote =
            unsafe { libc::write(fd, bytes.as_ptr() as *const libc::c_void, bytes.len()) };
        if wrote != bytes.len() as isize {
            unsafe { libc::_exit(4) };
        }
    }
    unsafe { libc::_exit(0) };
}

/// The default `jx_trap` target for units that must NOT trap: reaching it is a
/// test bug, and the alternative is falling through into the `unreachable`
/// that follows the call.
extern "C" fn t2_trap_unreachable(trap_id: i64) {
    let msg = format!("native unit trapped with {trap_id:#x}; this test expected no trap\n");
    unsafe { libc::write(2, msg.as_ptr() as *const libc::c_void, msg.len()) };
    unsafe { libc::abort() };
}

/// Run `mssa` in a forked child inside a native scope and require that it
/// leaves through `jx_trap` carrying `expected`.
///
/// The fork is required: `t2_trap_report` never returns, and a leaked native
/// scope would poison every later test on this thread.
fn t2_assert_unit_traps(mssa: &MssaFunction, heap: NativeHeap, expected: u64) {
    let _serial = T2_FORK_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut img = t2_compile(mssa).expect("MSSA → LLVM → install");
    img.patch(&[("jx_trap", t2_trap_report as *const () as usize)])
        .expect("every helper symbol must resolve");
    img.assert_calls("jx_trap", t2_trap_report as *const () as usize);

    let mut fds = [0i32; 2];
    assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0, "pipe");
    T2_TRAP_FD.store(fds[1], Ordering::SeqCst);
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
        // `t2_trap_report` exits; arriving here means the unit did NOT trap.
        unsafe { libc::_exit(3) };
    }

    unsafe { libc::close(fds[1]) };
    let mut buf = [0u8; 8];
    let n = unsafe { libc::read(fds[0], buf.as_mut_ptr() as *mut libc::c_void, 8) };
    unsafe { libc::close(fds[0]) };
    let mut status = 0i32;
    unsafe { libc::waitpid(pid, &mut status, 0) };
    T2_TRAP_FD.store(-1, Ordering::SeqCst);

    assert_eq!(n, 8, "the trap stub must report exactly one trap id");
    assert!(
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
        "the child must leave through the trap stub, status {status:#x}"
    );
    let observed = i64::from_ne_bytes(buf);
    assert_eq!(
        observed as u64, expected,
        "a declined helper must trap with the reserved id, not an invented one"
    );
}

// ---------------------------------------------------------------------------
// T2-A — the admitted direct-offset case
// ---------------------------------------------------------------------------

/// T2-A: compiled Metal allocates an ordinary object, stores 42 into its
/// scalar own-data slot at the compile-time index 0, publishes a second object
/// into the reference slot at index 1 through the write-barrier point, reads
/// both back and returns the child's scalar slot.
///
/// The value is produced by the emitted code, not by a host-side substitute:
/// the image's relocations name the four runtime-helper symbols and each
/// patched call site is read back and shown to reach the shim.
#[test]
fn t2_a_admitted_own_data_store_and_load_round_trips() {
    let mut heap = t2_heap();
    let owner_shape = t2_owner_shape(&mut heap);
    let child_shape = t2_child_shape(&mut heap);

    let mut mssa = MssaFunction::new(MType::I64);
    let e = mssa.entry;

    // owner = AllocObject(owner_shape, 2)
    let shape_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(owner_shape)) }, MType::I64);
    let count_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let owner = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );

    // child = AllocObject(child_shape, 1); child.v = 7
    let cshape_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(child_shape)) }, MType::I64);
    let ccount_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let child = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::AllocObject),
            args: vec![cshape_v, ccount_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let cidx0 = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let cval7 = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(7) }, MType::I64);
    let _cstore = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::StoreRootScalar),
            args: vec![child, cidx0, cval7],
            ret: MType::I64,
        },
        MType::I64,
    );

    // owner.scalar = 42  (direct fixed-offset store, index 0)
    let oidx0 = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let oval42 = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    let _ostore = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::StoreRootScalar),
            args: vec![owner, oidx0, oval42],
            ret: MType::I64,
        },
        MType::I64,
    );

    // owner.next = child  (reference store — the write-barrier point, index 1)
    let oidx1 = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let _oref = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::StoreRootReference),
            args: vec![owner, oidx1, child],
            ret: MType::I64,
        },
        MType::I64,
    );

    // read owner.scalar, then load owner.next and read the child's slot
    let read_owner = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::ReadRootSlot),
            args: vec![owner, oidx0],
            ret: MType::I64,
        },
        MType::I64,
    );
    let loaded = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::LoadRootReference),
            args: vec![owner, oidx1],
            ret: MType::I64,
        },
        MType::I64,
    );
    let read_child = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::ReadRootSlot),
            args: vec![loaded, cidx0],
            ret: MType::I64,
        },
        MType::I64,
    );
    let sum = t2_def(
        &mut mssa,
        e,
        MOp::Add { ty: MType::I64, a: read_owner, b: read_child },
        MType::I64,
    );
    t2_def(&mut mssa, e, MOp::Ret { val: Some(sum) }, MType::Void);

    let mut img = t2_compile(&mssa).expect("MSSA → LLVM → install");
    // `jx_trap` is patched too: `lower_helper_call` always emits the exit block
    // that calls it, so the symbol is referenced even by a unit that never
    // declines. Reaching it here is a test bug, and the stub says so rather
    // than falling through into the `unreachable` that follows the call.
    let patched = img
        .patch(&[("jx_trap", t2_trap_unreachable as *const () as usize)])
        .expect("every helper symbol must resolve");
    assert!(patched >= 8, "eight helper call sites, patched {patched}");
    for sym in [
        "jx_rt_alloc_object",
        "jx_rt_store_root_scalar",
        "jx_rt_store_root_reference",
        "jx_rt_read_root_slot",
        "jx_rt_load_root_reference",
    ] {
        let at = resolve_runtime_symbol(sym).unwrap_or_else(|| panic!("{sym} must resolve"));
        img.assert_calls(sym, at);
    }

    let guard = NativeRuntimeScope::enter(&mut heap).expect("first scope");
    let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };
    let observed = f();
    assert_eq!(observed, 49, "42 from the owner's slot 0 plus 7 from the child's slot 0");
    drop(guard);

    // The scope's own counters prove the admitted path ran: two allocations,
    // two scalar stores, one reference store (the barrier), two explicit slot
    // reads and one reference load, and NOTHING declined. `last_scope_stats`
    // reports the most recently ENDED scope, so it is read after the guard is
    // dropped.
    //
    // `slot_reads` is 3, not 2: `LoadRootReference` is implemented on top of
    // the same slot read the direct read uses, so the reference load performs
    // one read of its own on the way to issuing the child's root. That is the
    // shim's accounting, and it is stated here rather than papered over.
    let stats = NativeRuntimeScope::last_scope_stats();
    assert_eq!(stats.allocations, 2, "two objects allocated");
    assert_eq!(stats.scalar_stores, 2, "two scalar own-data stores");
    assert_eq!(stats.reference_stores, 1, "one reference store = one write barrier");
    assert_eq!(
        stats.slot_reads, 3,
        "two direct own-data reads plus the one the reference load performs"
    );
    assert_eq!(stats.reference_loads, 1, "one reference load");
    assert_eq!(stats.fallbacks, 0, "the admitted path must not decline");

    // Host-side introspection requires an active scope. A root handle is
    // `(serial << 24) | index` with a process-global serial, so neither root
    // can be named by a guessed allocation index: a second unit performs the
    // very same allocation sequence and RETURNS THE OWNER HANDLE, and a third
    // reads `owner.next` back out to name the child. The host resolves exactly
    // the words native code handed it, in a scope of its own so the counters
    // above stay this unit's alone.
    let mut handle_mssa = MssaFunction::new(MType::I64);
    let e = handle_mssa.entry;
    let owner_shape_v = t2_def(&mut handle_mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(owner_shape)) }, MType::I64);
    let owner_count_v = t2_def(&mut handle_mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let owner_h = t2_def(&mut handle_mssa, e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::AllocObject),
            args: vec![owner_shape_v, owner_count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let child_shape_v = t2_def(&mut handle_mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(child_shape)) }, MType::I64);
    let child_count_v = t2_def(&mut handle_mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let child_h = t2_def(&mut handle_mssa, e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::AllocObject),
            args: vec![child_shape_v, child_count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let oidx1_h = t2_def(&mut handle_mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let _barrier_h = t2_def(&mut handle_mssa, e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::StoreRootReference),
            args: vec![owner_h, oidx1_h, child_h],
            ret: MType::I64,
        },
        MType::I64,
    );
    // The same 42 the first unit stores, so the canonical owner's slot 0 is
    // independently checkable for the object the host resolves.
    let oidx0_h = t2_def(&mut handle_mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let oval42_h = t2_def(&mut handle_mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    let _ostore_h = t2_def(&mut handle_mssa, e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::StoreRootScalar),
            args: vec![owner_h, oidx0_h, oval42_h],
            ret: MType::I64,
        },
        MType::I64,
    );
    t2_def(&mut handle_mssa, e, MOp::Ret { val: Some(owner_h) }, MType::Void);
    let mut handle_img = t2_compile(&handle_mssa).expect("handle unit");
    handle_img
        .patch(&[("jx_trap", t2_trap_unreachable as *const () as usize)])
        .expect("every helper symbol must resolve");

    // `owner.next` → the child's root, read back through a real reference load.
    let mut child_mssa = MssaFunction::new(MType::I64);
    child_mssa.params.push((MValueId(500), MType::I64)); // owner
    let e = child_mssa.entry;
    let oidx1_c = t2_def(&mut child_mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let child_c = t2_def(&mut child_mssa, e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::LoadRootReference),
            args: vec![MValueId(500), oidx1_c],
            ret: MType::I64,
        },
        MType::I64,
    );
    // The same 7 the first unit stores into the child's slot 0, so the
    // canonical owner's copy is independently checkable.
    let cidx0_c = t2_def(&mut child_mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let cval7_c = t2_def(&mut child_mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(7) }, MType::I64);
    let _cstore_c = t2_def(&mut child_mssa, e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::StoreRootScalar),
            args: vec![child_c, cidx0_c, cval7_c],
            ret: MType::I64,
        },
        MType::I64,
    );
    t2_def(&mut child_mssa, e, MOp::Ret { val: Some(child_c) }, MType::Void);
    let mut child_img = t2_compile(&child_mssa).expect("child unit");
    child_img
        .patch(&[("jx_trap", t2_trap_unreachable as *const () as usize)])
        .expect("every helper symbol must resolve");

    let guard = NativeRuntimeScope::enter(&mut heap).expect("introspection scope");
    let handle_fn: extern "C" fn() -> i64 = unsafe { std::mem::transmute(handle_img.entry()) };
    let owner_handle = handle_fn();
    assert_ne!(owner_handle, 0, "handle 0 is permanently reserved for \"no object\"");
    let child_fn: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(child_img.entry()) };
    let child_handle = child_fn(owner_handle);
    assert_ne!(child_handle, 0, "owner.next must hold the child root");

    let owner_obj = NativeRuntimeScope::host_object_of(owner_handle as u64)
        .expect("owner root must resolve");
    let child_obj = NativeRuntimeScope::host_object_of(child_handle as u64)
        .expect("child root must resolve");
    drop(guard);

    let owner_handle = heap.pin_native_object(owner_obj);
    let child_handle = heap.pin_native_object(child_obj);
    match heap.load_native_slot(owner_handle, 0) {
        NativeField::Bits(bits) => assert_eq!(bits, 42, "canonical owner must hold 42 in slot 0"),
        other => panic!("slot 0 is a non-reference slot, got {other:?}"),
    }
    // A reference slot read hands back a FRESH strong handle every time, so
    // object identity is compared through the resolved pointer — never through
    // handle equality, which would compare two distinct pin-table entries.
    let stored = match heap.load_native_slot(owner_handle, 1) {
        NativeField::Reference(target) => target,
        other => panic!("slot 1 is a reference slot, got {other:?}"),
    };
    let stored_obj = heap
        .resolve_native_handle(stored)
        .expect("the stored reference must resolve");
    let child_ptr = heap
        .resolve_native_handle(child_handle)
        .expect("the child must resolve");
    assert_eq!(
        stored_obj.as_ptr(),
        child_ptr.as_ptr(),
        "slot 1 must reference the child object"
    );
    assert!(heap.release_native_handle(stored), "the read's handle is released");
    match heap.load_native_slot(child_handle, 0) {
        NativeField::Bits(bits) => assert_eq!(bits, 7, "canonical owner must hold 7 in slot 0"),
        other => panic!("child slot 0 is a non-reference slot, got {other:?}"),
    }
    assert!(heap.release_native_handle(owner_handle), "the owner pin is released");
    assert!(heap.release_native_handle(child_handle), "the child pin is released");
}

// ---------------------------------------------------------------------------
// T2-B — the guarded case: a declined helper exits, it does not guess
// ---------------------------------------------------------------------------

/// T2-B1: a scalar store into a GC-reference slot is refused by the canonical
/// owner (it will not silently retype a field), the shim returns
/// `JX_RT_FALLBACK`, and `lower_helper_call`'s exit path traps with the
/// reserved `HELPER_THROWN_TRAP_ID`.
///
/// HONEST SCOPE: this proves the failure EXIT is real and carries the exact
/// reserved id. It does NOT prove catch/finally unwinding — this unit has no
/// exceptional edge yet, so a throw and a fallback share one exit and the
/// generic path re-executes the operation. That is the defined fallback, not a
/// wrong answer, and it is not a continuation.
#[test]
fn t2_b1_a_scalar_store_into_a_reference_slot_declines_and_traps() {
    let mut heap = t2_heap();
    let shape = t2_owner_shape(&mut heap);

    let mut mssa = MssaFunction::new(MType::I64);
    let e = mssa.entry;
    let shape_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    let count_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let root = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let i1 = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let v42 = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    let _declined = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::StoreRootScalar),
            args: vec![root, i1, v42],
            ret: MType::I64,
        },
        MType::I64,
    );
    let zero = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    t2_def(&mut mssa, e, MOp::Ret { val: Some(zero) }, MType::Void);

    t2_assert_unit_traps(&mssa, heap, HELPER_THROWN_TRAP_ID);
}

/// T2-B2: a slot index past the shape's field count has no own slot, so the
/// read declines rather than reading neighbouring memory.
#[test]
fn t2_b2_an_out_of_range_slot_index_declines_and_traps() {
    let mut heap = t2_heap();
    let shape = t2_owner_shape(&mut heap);

    let mut mssa = MssaFunction::new(MType::I64);
    let e = mssa.entry;
    let shape_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    let count_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let root = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    // Index 5 is past the two-field shape.
    let i5 = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(5) }, MType::I64);
    let _declined = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::ReadRootSlot),
            args: vec![root, i5],
            ret: MType::I64,
        },
        MType::I64,
    );
    let zero = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    t2_def(&mut mssa, e, MOp::Ret { val: Some(zero) }, MType::Void);

    t2_assert_unit_traps(&mssa, heap, HELPER_THROWN_TRAP_ID);
}

/// T2-B3: a reference store whose child is not a live root is refused. A
/// garbage word must never be written into a GC-tracked slot.
#[test]
fn t2_b3_a_reference_store_of_a_non_root_declines_and_traps() {
    let mut heap = t2_heap();
    let shape = t2_owner_shape(&mut heap);

    let mut mssa = MssaFunction::new(MType::I64);
    let e = mssa.entry;
    let shape_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    let count_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let root = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let i1 = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    // 999 is not a handle this scope ever issued.
    let bogus = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(999) }, MType::I64);
    let _declined = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::StoreRootReference),
            args: vec![root, i1, bogus],
            ret: MType::I64,
        },
        MType::I64,
    );
    let zero = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    t2_def(&mut mssa, e, MOp::Ret { val: Some(zero) }, MType::Void);

    t2_assert_unit_traps(&mssa, heap, HELPER_THROWN_TRAP_ID);
}

/// T2-B4: loading a reference from a scalar slot issues no root, so there is
/// nothing to hand back and the load declines.
#[test]
fn t2_b4_a_reference_load_from_a_scalar_slot_declines_and_traps() {
    let mut heap = t2_heap();
    let shape = t2_owner_shape(&mut heap);

    let mut mssa = MssaFunction::new(MType::I64);
    let e = mssa.entry;
    let shape_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    let count_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let root = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    // Slot 0 is the scalar slot.
    let i0 = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let _declined = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::LoadRootReference),
            args: vec![root, i0],
            ret: MType::I64,
        },
        MType::I64,
    );
    let zero = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    t2_def(&mut mssa, e, MOp::Ret { val: Some(zero) }, MType::Void);

    t2_assert_unit_traps(&mssa, heap, HELPER_THROWN_TRAP_ID);
}

// ---------------------------------------------------------------------------
// T2-C — the admitted access survives a moving collection
// ---------------------------------------------------------------------------

/// T2-C: an own-data store followed by a real moving collection still reads
/// back the stored word. A root handle is slot+generation checked, so the
/// handle the compiled code holds stays valid across the move — which is what
/// makes a fixed-offset access sound at all.
#[test]
fn t2_c_an_admitted_access_survives_a_moving_collection() {
    let mut heap = t2_heap();
    let owner_shape = t2_owner_shape(&mut heap);
    let filler = t2_filler_shape(&mut heap);

    let mut mssa = MssaFunction::new(MType::I64);
    let e = mssa.entry;
    let shape_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(owner_shape)) }, MType::I64);
    let count_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let root = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let i0 = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let v42 = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    let _stored = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::StoreRootScalar),
            args: vec![root, i0, v42],
            ret: MType::I64,
        },
        MType::I64,
    );
    let read = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::ReadRootSlot),
            args: vec![root, i0],
            ret: MType::I64,
        },
        MType::I64,
    );
    t2_def(&mut mssa, e, MOp::Ret { val: Some(read) }, MType::Void);

    let mut img = t2_compile(&mssa).expect("MSSA → LLVM → install");
    img.patch(&[("jx_trap", t2_trap_unreachable as *const () as usize)])
        .expect("every helper symbol must resolve");

    // A second unit with the same three operations that RETURNS THE ROOT
    // HANDLE instead of the word it read. A root handle is
    // `(serial << 24) | index` with a process-global serial, so the host
    // cannot name the object by a guessed allocation index — the unit has to
    // hand the handle over. This is the object whose movement is tracked.
    let mut handle_mssa = MssaFunction::new(MType::I64);
    let e = handle_mssa.entry;
    let shape_v = t2_def(&mut handle_mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(owner_shape)) }, MType::I64);
    let count_v = t2_def(&mut handle_mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let root = t2_def(
        &mut handle_mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let i0 = t2_def(&mut handle_mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let v42 = t2_def(&mut handle_mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    let _stored = t2_def(
        &mut handle_mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::StoreRootScalar),
            args: vec![root, i0, v42],
            ret: MType::I64,
        },
        MType::I64,
    );
    t2_def(&mut handle_mssa, e, MOp::Ret { val: Some(root) }, MType::Void);
    let mut handle_img = t2_compile(&handle_mssa).expect("handle unit");
    handle_img
        .patch(&[("jx_trap", t2_trap_unreachable as *const () as usize)])
        .expect("every helper symbol must resolve");

    // A third unit that reads slot 0 of a handle the host passes in, so the
    // stored word can be read back AFTER the move through compiled code.
    let mut read_mssa = MssaFunction::new(MType::I64);
    read_mssa.params.push((MValueId(600), MType::I64)); // root
    let e = read_mssa.entry;
    let i0 = t2_def(&mut read_mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let read = t2_def(
        &mut read_mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::ReadRootSlot),
            args: vec![MValueId(600), i0],
            ret: MType::I64,
        },
        MType::I64,
    );
    t2_def(&mut read_mssa, e, MOp::Ret { val: Some(read) }, MType::Void);
    let mut read_img = t2_compile(&read_mssa).expect("read unit");
    read_img
        .patch(&[("jx_trap", t2_trap_unreachable as *const () as usize)])
        .expect("every helper symbol must resolve");

    let guard = NativeRuntimeScope::enter(&mut heap).expect("first scope");
    let handle_fn: extern "C" fn() -> i64 = unsafe { std::mem::transmute(handle_img.entry()) };
    let root_handle = handle_fn();
    assert_ne!(root_handle, 0, "handle 0 is permanently reserved for \"no object\"");
    let before = NativeRuntimeScope::host_object_of(root_handle as u64)
        .map(|o| o.0.as_ptr() as usize);
    // Fill the nursery until the object physically moves.
    let mut moved = false;
    for _ in 0..128 {
        let (status, _) = t2_shim_call("jx_rt_alloc_object", &[u64::from(filler), 512]);
        if status != JX_RT_OK {
            break;
        }
        if NativeRuntimeScope::host_object_of(root_handle as u64)
            .map(|o| o.0.as_ptr() as usize) != before
        {
            moved = true;
            break;
        }
    }
    assert!(moved, "the nursery must actually collect for this test to mean anything");

    // The stored word is read back through compiled code, after the move,
    // using the very handle the setup unit returned.
    let read_fn: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(read_img.entry()) };
    let observed = read_fn(root_handle);
    assert_eq!(observed, 42, "the stored word must survive the move");
    drop(guard);
}

/// Call a runtime-helper shim exactly as compiled code does.
fn t2_shim_call(symbol: &str, args: &[u64]) -> (i64, jx_ir::backend::metal_dispatch::RuntimeHelperArgs) {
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

// ---------------------------------------------------------------------------
// The trap site itself — blocker 1
// ---------------------------------------------------------------------------

/// The real `jx_trap` resolves in process and satisfies its contract.
///
/// Every runtime-helper call in emitted code ends in a failure exit that
/// calls `jx_trap`, so the symbol is imported by EVERY unit — including the
/// ones that never decline. Until it had a definition, no unit could be
/// linked at all. This proves both halves of the in-memory half of that fix:
///
///   * `resolve_runtime_symbol("jx_trap")` finds the dispatcher's shim, which
///     is the address the LLVM builder's import resolves to;
///   * the shim honours the contract `lower_trap` depends on — it MUST NOT
///     return, it reports the id, and it leaves with status 1 rather than a
///     signal. Returning would fall into the `unreachable` that follows the
///     call and kill the process with SIGILL/SIGSEGV instead of reporting.
///
/// The fork is required for the same reason the other trap tests fork: the
/// shim never returns, and a leaked native scope would poison every later
/// test on this thread. The child's stderr is redirected to a pipe so the
/// parent can read the message the shim wrote.
#[test]
fn the_real_jx_trap_resolves_and_reports_then_exits_cleanly() {
    use jx_ir::backend::metal_dispatch::jx_trap;

    // The import the builder emits has a definition in this process.
    let resolved = resolve_runtime_symbol("jx_trap").expect("jx_trap must resolve in process");
    assert_eq!(
        resolved,
        jx_trap as *const () as usize,
        "jx_trap must resolve to the dispatcher's shim"
    );

    // A unit that declines: an own-data read past the end of its shape.
    let mut heap = t2_heap();
    let shape = t2_owner_shape(&mut heap);
    let mut mssa = MssaFunction::new(MType::I64);
    let e = mssa.entry;
    let shape_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    let count_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let root = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let i5 = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(5) }, MType::I64);
    let _declined = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::ReadRootSlot),
            args: vec![root, i5],
            ret: MType::I64,
        },
        MType::I64,
    );
    let zero = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    t2_def(&mut mssa, e, MOp::Ret { val: Some(zero) }, MType::Void);

    let _serial = T2_FORK_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut img = t2_compile(&mssa).expect("MSSA → LLVM → install");
    // The REAL shim, not a test double: this is the symbol the builder's
    // import names, so patching it is what an in-memory run actually does.
    img.patch(&[("jx_trap", jx_trap as *const () as usize)])
        .expect("every helper symbol must resolve");
    img.assert_calls("jx_trap", jx_trap as *const () as usize);

    let mut fds = [0i32; 2];
    assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0, "pipe");
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0, "fork");
    if pid == 0 {
        unsafe {
            libc::close(fds[0]);
            // The child's report goes to the pipe, not the test's stderr.
            libc::dup2(fds[1], 2);
            libc::close(fds[1]);
        }
        let mut child_heap = heap;
        let _guard = match NativeRuntimeScope::enter(&mut child_heap) {
            Ok(g) => g,
            Err(_) => unsafe { libc::_exit(2) },
        };
        let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };
        let _ = f();
        // The shim exits; arriving here means the unit did NOT trap.
        unsafe { libc::_exit(3) };
    }

    unsafe { libc::close(fds[1]) };
    let mut buf = Vec::new();
    let mut chunk = [0u8; 256];
    loop {
        let n = unsafe { libc::read(fds[0], chunk.as_mut_ptr() as *mut libc::c_void, chunk.len()) };
        if n <= 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n as usize]);
    }
    unsafe { libc::close(fds[0]) };
    let mut status = 0i32;
    unsafe { libc::waitpid(pid, &mut status, 0) };

    let msg = String::from_utf8_lossy(&buf);
    assert!(
        libc::WIFEXITED(status),
        "the trap must exit, not die on a signal (status {status:#x}, msg {msg:?})"
    );
    assert_eq!(
        libc::WEXITSTATUS(status),
        1,
        "the trap must exit 1 (msg {msg:?})"
    );
    let expected = format!(
        "runtime trap {} (a guard failed)",
        u64::from(HELPER_THROWN_TRAP_ID)
    );
    assert!(
        msg.contains(&expected),
        "the shim must report `{expected}`, got {msg:?}"
    );
}

// ---------------------------------------------------------------------------
// T2-D — a φ whose incoming edge leaves a block the lowering SPLIT
//
// A runtime-helper call (and a guard) does not lower inline: it ends the
// current LLVM block with a conditional branch to a fresh continuation block
// and repositions the builder there. Whatever the MSSA block still has to
// emit — its terminator included — lands in that continuation block, so the
// continuation, and not the block the lowering started in, is the block's
// real predecessor to its successors.
//
// A φ in a successor that names the pre-split block is wrong twice over: the
// φ's predecessor list no longer matches the CFG ("PHI node entries do not
// match predecessors"), and any value defined after the split — the helper's
// return word, say — is attributed to a block that does not dominate it
// ("Instruction does not dominate all uses"). LLVM rejects the image, the
// driver refuses, and a program the bridge admitted fails closed instead of
// running.
//
// The lowering therefore tracks each MSSA block's TAIL — the post-split
// continuation — and names it for φ incoming operands and for terminator
// placement. The shapes below are the ones that broke.
// ---------------------------------------------------------------------------

/// The M3 harness shape, in-process: an object allocated and stored through
/// helper calls in the entry block, live across a loop back edge as a φ.
///
/// ```text
/// b0: owner = AllocObject(shape, 2); owner[0] = 42; i = 0; goto b1
/// b1: phi_i     = φ(i     @b0, i2    @b2)
///     phi_owner = φ(owner @b0, owner @b2)
///     if (phi_i < 10) b2 else b3
/// b2: i2 = phi_i + 1; goto b1
/// b3: return owner[0]
/// ```
///
/// Both φs take an operand from `b0`, whose two helper calls split it into
/// `b0 → rt_ok → rt_ok15`; `rt_ok15` is `b1`'s real predecessor. `phi_owner`
/// additionally consumes the `AllocObject` return word, which is defined in
/// `rt_ok` — a block that dominates the tail but not the pre-split prefix —
/// so this pins BOTH halves of the defect at once.
#[test]
fn t2_d_phi_over_a_loop_names_the_helper_split_tail() {
    let mut heap = t2_heap();
    let owner_shape = t2_owner_shape(&mut heap);

    let mut mssa = MssaFunction::new(MType::I64);
    let b0 = mssa.entry;
    let b1 = mssa.add_block();
    let b2 = mssa.add_block();
    let b3 = mssa.add_block();

    let shape_v = t2_def(
        &mut mssa,
        b0,
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(owner_shape)) },
        MType::I64,
    );
    let count_v = t2_def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let owner = t2_def(
        &mut mssa,
        b0,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let idx0 = t2_def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let val42 = t2_def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    let _store = t2_def(
        &mut mssa,
        b0,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::StoreRootScalar),
            args: vec![owner, idx0, val42],
            ret: MType::I64,
        },
        MType::I64,
    );
    let i0 = t2_def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let ten = t2_def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(10) }, MType::I64);
    let one = t2_def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    t2_def(&mut mssa, b0, MOp::Jump { target: b1 }, MType::Void);

    // The loop header's φs. Only the entry edge is known yet; the back edge is
    // filled in once the body has produced `i2`.
    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, i0));
    let phi_i = t2_def(&mut mssa, b1, MOp::Phi { block: b1, operands: ops_i }, MType::I64);
    let mut ops_owner = BTreeMap::new();
    ops_owner.insert(EdgeId(0), (b0, owner));
    let phi_owner = t2_def(&mut mssa, b1, MOp::Phi { block: b1, operands: ops_owner }, MType::I64);
    let cmp = t2_def(
        &mut mssa,
        b1,
        MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: phi_i, b: ten },
        MType::I8,
    );
    t2_def(&mut mssa, b1, MOp::Br { cond: cmp, then: b2, els: b3 }, MType::Void);

    let i2 = t2_def(&mut mssa, b2, MOp::Add { ty: MType::I64, a: phi_i, b: one }, MType::I64);
    t2_def(&mut mssa, b2, MOp::Jump { target: b1 }, MType::Void);

    let read = t2_def(
        &mut mssa,
        b3,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::ReadRootSlot),
            args: vec![phi_owner, idx0],
            ret: MType::I64,
        },
        MType::I64,
    );
    t2_def(&mut mssa, b3, MOp::Ret { val: Some(read) }, MType::Void);

    // Back edge.
    if let MOp::Phi { operands, .. } = &mut mssa.insts.get_mut(&MInstId(phi_i.0)).unwrap().op {
        operands.insert(EdgeId(1), (b2, i2));
    }
    if let MOp::Phi { operands, .. } = &mut mssa.insts.get_mut(&MInstId(phi_owner.0)).unwrap().op {
        operands.insert(EdgeId(1), (b2, owner));
    }

    // `t2_compile` runs the LLVM verifier through `build_function`, so an
    // invalid φ here is a build failure, not a silently bad image.
    let mut img = t2_compile(&mssa).expect("the φ-over-a-split-block shape must lower to valid IR");
    img.patch(&[("jx_trap", t2_trap_unreachable as *const () as usize)])
        .expect("every helper symbol must resolve");
    for sym in [
        "jx_rt_alloc_object",
        "jx_rt_store_root_scalar",
        "jx_rt_read_root_slot",
    ] {
        let at = resolve_runtime_symbol(sym).unwrap_or_else(|| panic!("{sym} must resolve"));
        img.assert_calls(sym, at);
    }

    let guard = NativeRuntimeScope::enter(&mut heap).expect("first scope");
    let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };
    let observed = f();
    assert_eq!(
        observed, 42,
        "the object handle crossed the loop as a φ and its slot read back 42"
    );
    drop(guard);

    let stats = NativeRuntimeScope::last_scope_stats();
    assert_eq!(stats.allocations, 1, "one object allocated");
    assert_eq!(stats.scalar_stores, 1, "one scalar own-data store");
    assert_eq!(stats.slot_reads, 1, "one direct own-data read");
    assert_eq!(stats.fallbacks, 0, "the admitted path must not decline");
    drop(img);
}

/// The same defect through the other block-splitting lowering: a `Guard` in
/// the entry block. `lower_guard` ends the block with a conditional branch to
/// a fresh pass block and repositions the builder there, so the pass block —
/// not the pre-split entry block — is the loop header's real predecessor.
///
/// ```text
/// b0: i = 0; guard (0 >= 0); goto b1        // the guard splits b0
/// b1: phi_i = φ(i @b0, i2 @b2); if (phi_i < 10) b2 else b3
/// b2: i2 = phi_i + 1; goto b1
/// b3: return phi_i
/// ```
#[test]
fn t2_d_phi_over_a_loop_names_the_guard_split_tail() {
    let mut mssa = MssaFunction::new(MType::I64);
    let b0 = mssa.entry;
    let b1 = mssa.add_block();
    let b2 = mssa.add_block();
    let b3 = mssa.add_block();

    let i0 = t2_def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let zero = t2_def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let ten = t2_def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(10) }, MType::I64);
    let one = t2_def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    // A guard that always passes: 0 >= 0.
    let ok = t2_def(
        &mut mssa,
        b0,
        MOp::ICmp { op: CmpOp::Ge, ty: MType::I64, a: zero, b: zero },
        MType::I8,
    );
    t2_def(&mut mssa, b0, MOp::Guard { cond: ok, trap: 7 }, MType::Void);
    t2_def(&mut mssa, b0, MOp::Jump { target: b1 }, MType::Void);

    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, i0));
    let phi_i = t2_def(&mut mssa, b1, MOp::Phi { block: b1, operands: ops_i }, MType::I64);
    let cmp = t2_def(
        &mut mssa,
        b1,
        MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: phi_i, b: ten },
        MType::I8,
    );
    t2_def(&mut mssa, b1, MOp::Br { cond: cmp, then: b2, els: b3 }, MType::Void);

    let i2 = t2_def(&mut mssa, b2, MOp::Add { ty: MType::I64, a: phi_i, b: one }, MType::I64);
    t2_def(&mut mssa, b2, MOp::Jump { target: b1 }, MType::Void);
    t2_def(&mut mssa, b3, MOp::Ret { val: Some(phi_i) }, MType::Void);

    if let MOp::Phi { operands, .. } = &mut mssa.insts.get_mut(&MInstId(phi_i.0)).unwrap().op {
        operands.insert(EdgeId(1), (b2, i2));
    }

    let mut img = t2_compile(&mssa).expect("the guard-split φ shape must lower to valid IR");
    img.patch(&[("jx_trap", t2_trap_unreachable as *const () as usize)])
        .expect("every helper symbol must resolve");

    let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };
    assert_eq!(f(), 10, "the loop ran to completion over the guard's pass block");
    drop(img);
}

/// A block with NO split at all: the tail is the block itself, so a plain
/// φ over a loop must keep working. This is the control for the two tests
/// above — it fails only if the tail tracking broke the unsplit case.
#[test]
fn t2_d_phi_over_a_loop_without_a_split_still_works() {
    let mut mssa = MssaFunction::new(MType::I64);
    let b0 = mssa.entry;
    let b1 = mssa.add_block();
    let b2 = mssa.add_block();
    let b3 = mssa.add_block();

    let i0 = t2_def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let ten = t2_def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(10) }, MType::I64);
    let one = t2_def(&mut mssa, b0, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    t2_def(&mut mssa, b0, MOp::Jump { target: b1 }, MType::Void);

    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, i0));
    let phi_i = t2_def(&mut mssa, b1, MOp::Phi { block: b1, operands: ops_i }, MType::I64);
    let cmp = t2_def(
        &mut mssa,
        b1,
        MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: phi_i, b: ten },
        MType::I8,
    );
    t2_def(&mut mssa, b1, MOp::Br { cond: cmp, then: b2, els: b3 }, MType::Void);

    let i2 = t2_def(&mut mssa, b2, MOp::Add { ty: MType::I64, a: phi_i, b: one }, MType::I64);
    t2_def(&mut mssa, b2, MOp::Jump { target: b1 }, MType::Void);
    t2_def(&mut mssa, b3, MOp::Ret { val: Some(phi_i) }, MType::Void);

    if let MOp::Phi { operands, .. } = &mut mssa.insts.get_mut(&MInstId(phi_i.0)).unwrap().op {
        operands.insert(EdgeId(1), (b2, i2));
    }

    let img = t2_compile(&mssa).expect("the unsplit φ shape must lower to valid IR");
    let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry()) };
    assert_eq!(f(), 10, "the loop ran to completion with no split anywhere");
    drop(img);
}

// ---------------------------------------------------------------------------
// PART B — a program-level guarded exit, driven through the public API.
//
// The admission bridge (`src/bin/jx/llvm_entry.rs`) is a binary-crate module,
// so an integration test cannot call it. What it *can* do is hand the
// dispatcher the same guarded shape the bridge emits and prove the landed
// machinery carries it: MSSA → LLVM → `jx_deopt_transfer` → the VM, resuming
// at the exact bytecode PC the record names.
// ---------------------------------------------------------------------------

/// `a = 2147483647 + 0; b = 1 + 0; sum = a + b`, then the branchless
/// in-range test contract C2's guard recipe specifies.
///
/// The operands are *instruction*-defined on purpose. `live_at` walks the
/// block's instructions, so a value no instruction defined is not live at the
/// guard and would never reach the exit's C4 state map — the VM would resume
/// with `Undefined` in its place. Every value in the recipe is `I64` for the
/// same reason: `exit_live_values_are_integer` refuses an exit whose live set
/// is not all integer, and an `ICmp`-based condition is always `I8`.
fn guarded_view() -> PcssaFunctionView {
    use jx_ir::ir::pcssa::block::Terminator;
    use jx_ir::ir::pcssa::ids::{BlockId, ConstantId, InstId, ValueId};
    use jx_ir::ir::pcssa::value::ValueDefinition;

    let i64 = MType::I64;
    // Constant pool: the two operands' parts and the recipe's magic numbers.
    let constants: BTreeMap<ConstantId, (MType, ConstImm)> = BTreeMap::from([
        (ConstantId(0), (i64, ConstImm::Int(2147483647))),
        (ConstantId(1), (i64, ConstImm::Int(0))),
        (ConstantId(2), (i64, ConstImm::Int(1))),
        (ConstantId(3), (i64, ConstImm::Int(1i64 << 31))),
        (ConstantId(4), (i64, ConstImm::Int(1i64 << 32))),
        (ConstantId(5), (i64, ConstImm::Int(63))),
    ]);
    let inst = |id: u32, op: PcssaOp| (InstId(id), PcssaInst { id: InstId(id), op, ty: i64 });
    let insts: BTreeMap<InstId, PcssaInst> = BTreeMap::from([
        inst(0, PcssaOp::Bin { op: BinOp::Add, ty: i64, a: ValueId(10), b: ValueId(11) }),
        inst(1, PcssaOp::Bin { op: BinOp::Add, ty: i64, a: ValueId(12), b: ValueId(11) }),
        inst(2, PcssaOp::Bin { op: BinOp::Add, ty: i64, a: ValueId(0), b: ValueId(1) }),
        inst(3, PcssaOp::Bin { op: BinOp::Add, ty: i64, a: ValueId(2), b: ValueId(13) }),
        inst(4, PcssaOp::Shift { op: ShiftOp::ShrU, ty: i64, a: ValueId(3), b: ValueId(15) }),
        inst(5, PcssaOp::Bin { op: BinOp::Sub, ty: i64, a: ValueId(12), b: ValueId(4) }),
        inst(6, PcssaOp::Bin { op: BinOp::Sub, ty: i64, a: ValueId(3), b: ValueId(14) }),
        inst(7, PcssaOp::Shift { op: ShiftOp::ShrU, ty: i64, a: ValueId(6), b: ValueId(15) }),
        inst(8, PcssaOp::Bin { op: BinOp::Mul, ty: i64, a: ValueId(5), b: ValueId(7) }),
        // The guard defines no machine value — `MFunction::defs` says so, and
        // the exit's state map is built from that same rule. It still claims
        // the result id that shares its number, because the PC-SSA structural
        // verifier requires every instruction listed in a block to have a
        // registered definition.
        inst(9, PcssaOp::Guard { cond: ValueId(8), trap: 0 }),
    ]);
    let value_defs: BTreeMap<ValueId, ValueDefinition> = BTreeMap::from([
        (ValueId(0), ValueDefinition::Instruction(InstId(0))),
        (ValueId(1), ValueDefinition::Instruction(InstId(1))),
        (ValueId(2), ValueDefinition::Instruction(InstId(2))),
        (ValueId(3), ValueDefinition::Instruction(InstId(3))),
        (ValueId(4), ValueDefinition::Instruction(InstId(4))),
        (ValueId(5), ValueDefinition::Instruction(InstId(5))),
        (ValueId(6), ValueDefinition::Instruction(InstId(6))),
        (ValueId(7), ValueDefinition::Instruction(InstId(7))),
        (ValueId(8), ValueDefinition::Instruction(InstId(8))),
        (ValueId(9), ValueDefinition::Instruction(InstId(9))),
        (ValueId(10), ValueDefinition::Constant(ConstantId(0))),
        (ValueId(11), ValueDefinition::Constant(ConstantId(1))),
        (ValueId(12), ValueDefinition::Constant(ConstantId(2))),
        (ValueId(13), ValueDefinition::Constant(ConstantId(3))),
        (ValueId(14), ValueDefinition::Constant(ConstantId(4))),
        (ValueId(15), ValueDefinition::Constant(ConstantId(5))),
    ]);
    PcssaFunctionView {
        entry: BlockId(0),
        ret_ty: i64,
        blocks: BTreeMap::from([(BlockId(0), (0..=9).map(InstId).collect::<Vec<_>>())]),
        insts,
        phis: BTreeMap::new(),
        terminators: BTreeMap::from([(BlockId(0), Terminator::Return { value: Some(ValueId(2)) })]),
        value_defs,
        params: vec![],
        constants,
        edges: BTreeMap::new(),
    }
}

/// The continuation the VM runs when the guard fails.
///
/// The add sits at offset `base_pc + guard_inst_id`, which is the PC the
/// record names, and its two operand registers are pre-loaded with wrong
/// constants so the structural verifier accepts the module: the producer
/// overwrites them with the native words, so a result of `2147483648` is only
/// possible if the transferred values really landed there.
fn guarded_resume_module(guard_inst: u32, base_pc: u64) -> BytecodeModule {
    use jx_ir::vm::bytecode::{Block, BytecodeFunction, Constant, Marker, MarkerKind, Pc};
    use jx_ir::vm::opcodes::Instr;

    let add_off = (base_pc + guard_inst as u64) as usize;
    let constants = vec![
        Constant::Int(111),
        Constant::Int(222),
        Constant::Int(0),
        Constant::Int(-1),
        Constant::Str("s".into()),
        Constant::Str("k".into()),
        Constant::Int(1),
        Constant::Str("n".into()),
    ];
    let (k_111, k_222, k_zero, k_sentinel, k_s, k_k, k_one, k_n) = (0u32, 1, 2, 3, 4, 5, 6, 7);
    let (r_a, r_b, r_env, r_key, r_marker, r_pad, r_sum, r_dst) = (0u32, 1, 2, 3, 4, 5, 6, 7);
    // The execution counter's registers: the key naming the counter field, the
    // value read out of it, the constant one, and the incremented sum.
    let (r_n, r_cnt, r_cnt2) = (8u32, 9, 10);
    let register_count = 16;

    let mut instrs: Vec<Instr> = Vec::new();
    let mut markers: Vec<Marker> = Vec::new();
    let mut push = |instr: Instr, instrs: &mut Vec<Instr>| -> usize {
        instrs.push(instr);
        instrs.len() - 1
    };
    let mut alloc = |at: usize, markers: &mut Vec<Marker>| {
        markers.push(Marker { pc: Pc::new(0, at as u32), kind: MarkerKind::Alloc });
    };

    push(Instr::Const { dst: r_a, k: k_111 }, &mut instrs);
    push(Instr::Const { dst: r_b, k: k_222 }, &mut instrs);
    // A marker write *before* the add: reaching it means the VM resumed too
    // early, and the field would hold `-1` instead of staying `Undefined`.
    push(Instr::GetGlobalEnv { dst: r_env }, &mut instrs);
    let at = push(Instr::Str { dst: r_key, k: k_s }, &mut instrs);
    alloc(at, &mut markers);
    push(Instr::Const { dst: r_marker, k: k_sentinel }, &mut instrs);
    let at = push(Instr::SetProp { dst: r_dst, obj: r_env, key: r_key, val: r_marker }, &mut instrs);
    alloc(at, &mut markers);
    markers.push(Marker { pc: Pc::new(0, at as u32), kind: MarkerKind::Call });
    while instrs.len() < add_off {
        push(Instr::Const { dst: r_pad, k: k_zero }, &mut instrs);
    }
    assert_eq!(instrs.len(), add_off, "the add's offset is the record's PC");
    // The exact bytecode PC the guard's record names.
    let at = push(Instr::Add { dst: r_sum, a: r_a, b: r_b }, &mut instrs);
    alloc(at, &mut markers);
    // Observe the recomputed result through the global object.
    push(Instr::GetGlobalEnv { dst: r_env }, &mut instrs);
    let at = push(Instr::Str { dst: r_key, k: k_k }, &mut instrs);
    alloc(at, &mut markers);
    let at = push(Instr::SetProp { dst: r_dst, obj: r_env, key: r_key, val: r_sum }, &mut instrs);
    alloc(at, &mut markers);
    markers.push(Marker { pc: Pc::new(0, at as u32), kind: MarkerKind::Call });
    // One fresh object per execution, and a counter field each execution
    // increments. The counter is the execution count: a continuation that ran
    // twice would leave `2`, and one that never ran would leave `0`.
    let at = push(Instr::NewObject { dst: r_pad }, &mut instrs);
    alloc(at, &mut markers);
    let at = push(Instr::Str { dst: r_n, k: k_n }, &mut instrs);
    alloc(at, &mut markers);
    let at = push(Instr::GetProp { dst: r_cnt, obj: r_env, key: r_n }, &mut instrs);
    alloc(at, &mut markers);
    markers.push(Marker { pc: Pc::new(0, at as u32), kind: MarkerKind::Call });
    push(Instr::Const { dst: r_pad, k: k_one }, &mut instrs);
    let at = push(Instr::Add { dst: r_cnt2, a: r_cnt, b: r_pad }, &mut instrs);
    alloc(at, &mut markers);
    let at = push(Instr::SetProp { dst: r_dst, obj: r_env, key: r_n, val: r_cnt2 }, &mut instrs);
    alloc(at, &mut markers);
    markers.push(Marker { pc: Pc::new(0, at as u32), kind: MarkerKind::Call });
    push(Instr::Ret { val: r_sum }, &mut instrs);

    // A dummy first function, so the continuation is *not* at index 0.
    //
    // The dispatcher names its LLVM module after the registered func_id
    // (`jx_func_1`) and the function symbol after the view's entry block
    // (`jx_func_0`). With both numbers at 0 the module's own FILE symbol would
    // share the function symbol's name, and the object linker — which scans the
    // symbol table in order — would resolve the entry to that absolute FILE
    // symbol instead of the `.text` function. The dummy is never entered: the
    // record names the module entry, and the entry is the continuation.
    let dummy = BytecodeFunction {
        name: "unused".into(),
        param_count: 0,
        register_count: 1,
        constants: vec![Constant::Int(0)],
        blocks: vec![Block {
            instrs: vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
        }],
        handlers: vec![],
        markers: vec![],
        src_map: vec![],
    };
    BytecodeModule::new(
        vec![
            dummy,
            BytecodeFunction {
                name: "«meta:0::0:0;»<main>".into(),
                param_count: 0,
                register_count,
                constants,
                blocks: vec![Block { instrs }],
                handlers: vec![],
                markers,
                src_map: vec![],
            },
        ],
        1,
    )
}

/// A guard that fails at runtime hands the continuation to the JX-VM, which
/// resumes at the exact bytecode PC of the guarded add and recomputes it with
/// full JS semantics — exactly once.
#[test]
fn a_failing_guard_transfers_to_the_vm_at_the_exact_bytecode_pc() {
    use jx_ir::backend::metal_dispatch::{
        last_transfer_verdict, set_native_exit_resume_pc, with_native_exit_receiver,
        MetalDispatcher, TransferVerdict,
    };
    use jx_ir::ir::types::{ElemKind, Type};
    use jx_ir::vm::interpreter::Interpreter;
    use jx_ir::vm::verify_module;

    let view = guarded_view();
    let guard_inst = 9u32;
    // The record's PC is `base_pc + guard_inst_id`; the add sits exactly there.
    let base_pc = 9u64;
    let module = guarded_resume_module(guard_inst, base_pc);
    verify_module(&module).expect("the continuation module is well formed");

    let mut vm = Interpreter::new();
    let shape_id = vm.heap.create_shape(
        "guard_observer".into(),
        vec!["s".into(), "k".into(), "n".into()],
        vec![Type::JxValue, Type::JxValue, Type::JxValue],
        0,
        ElemKind::PackedObject,
    );
    let g = vm.heap.allocate(shape_id, 3);
    // The execution counter starts at zero.
    vm.heap.get_mut(g).fields[2] = jx_ir::reference::interpreter::Value::Int(0);
    vm.global_env = Some(jx_ir::reference::interpreter::Value::Object(g));
    let objects_before = vm.heap.object_count();

    let temp = std::env::temp_dir().join(format!("jx-llvm-exec-guard-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp);
    let ran = (|| {
        let cache = ArtifactCache::new(temp.clone()).map_err(|e| e.to_string())?;
        let mut d = MetalDispatcher::new(cache, ProfileGuidedSelector::new());
        // The record's `function_id` is the module entry index: only the entry
        // function's frame can be reconstructed, because a callee's closure
        // environment is not in the wire record.
        d.register_pcssa_view(module.entry, view);
        // The verdict is read *inside* the published scope: the scope's guard
        // clears it on the way out, so a caller that looked afterwards would
        // see `None` and learn nothing about what the receiver answered.
        with_native_exit_receiver(&module, &mut vm, |_vm| {
            set_native_exit_resume_pc(base_pc);
            let value = d.execute_native(module.entry, &[])?;
            Ok::<(jx_ir::reference::interpreter::Value, TransferVerdict), String>((
                value,
                last_transfer_verdict(),
            ))
        })
    })();
    let _ = std::fs::remove_dir_all(&temp);
    let (value, verdict) = ran.expect("the guarded unit compiles and runs");

    assert_eq!(
        verdict,
        TransferVerdict::Resumed,
        "the receiver accepted the continuation, so the native frame's return \
         value is a verdict word and not a JS result (it returned {value:?})"
    );
    let fields = &vm.heap.get(g).fields;
    assert_eq!(fields.len(), 3);
    assert!(
        matches!(fields[0], jx_ir::reference::interpreter::Value::Undefined),
        "the marker field is still Undefined: the write before the add never \
         ran, so the VM resumed at the add and not before it (got {:?})",
        fields[0]
    );
    assert!(
        matches!(fields[1], jx_ir::reference::interpreter::Value::Float(x) if x == 2147483648.0),
        "the VM recomputed 2147483647 + 1 with full JS semantics from the \
         transferred operands (got {:?})",
        fields[1]
    );
    assert!(
        matches!(fields[2], jx_ir::reference::interpreter::Value::Int(1)),
        "the continuation's own counter says it ran exactly once: a second \
         run would have left 2, and no run would have left 0 (got {:?})",
        fields[2]
    );
    assert!(
        vm.heap.object_count() > objects_before,
        "the continuation really did allocate (the NewObject ran)"
    );
}

// ---------------------------------------------------------------------------
// The guarded overflow op lowers to the LLVM overflow intrinsic
//
// The Metal scalar bridge admits an `i32` add/sub/mul it cannot prove
// overflow-free by emitting the exact `i64` result, a branchless in-range
// test over it, and a `Guard` whose failure is a native exit. That recipe is
// `llvm.sadd.with.overflow.i32` spelled out longhand, so the LLVM backend
// recognises the shape and emits the intrinsic instead: one flag-setting
// instruction the target can fold, rather than six.
//
// The operands are *parameters*, not constants: a constant pair lets the IR
// builder fold the whole recipe before the intrinsic is ever named, which
// would prove nothing about the lowering.
// ---------------------------------------------------------------------------

/// The guarded-overflow recipe over two parameters, for `kind`:
/// `0` = add, `1` = sub, `2` = mul.
fn guarded_param_view(kind: u8) -> PcssaFunctionView {
    use jx_ir::ir::pcssa::block::Terminator;
    use jx_ir::ir::pcssa::ids::{BlockId, ConstantId, InstId, ValueId};
    use jx_ir::ir::pcssa::value::ValueDefinition;

    let i64 = MType::I64;
    // Constant pool: the recipe's magic numbers only. The two operands are
    // parameters, so nothing folds before the intrinsic is emitted.
    let constants: BTreeMap<ConstantId, (MType, ConstImm)> = BTreeMap::from([
        (ConstantId(0), (i64, ConstImm::Int(0))),
        (ConstantId(1), (i64, ConstImm::Int(1))),
        (ConstantId(2), (i64, ConstImm::Int(1i64 << 31))),
        (ConstantId(3), (i64, ConstImm::Int(1i64 << 32))),
        (ConstantId(4), (i64, ConstImm::Int(63))),
    ]);
    let inst = |id: u32, op: PcssaOp| (InstId(id), PcssaInst { id: InstId(id), op, ty: i64 });
    // The two operands, both instruction-defined so they are live at the
    // guard and travel in the exit's state map.
    let (a, b) = (ValueId(10), ValueId(11));
    let arith = match kind {
        0 => PcssaOp::Bin { op: BinOp::Add, ty: i64, a, b },
        1 => PcssaOp::Bin { op: BinOp::Sub, ty: i64, a, b },
        _ => PcssaOp::Bin { op: BinOp::Mul, ty: i64, a, b },
    };
    let insts: BTreeMap<InstId, PcssaInst> = BTreeMap::from([
        // a = p0 + 0, b = p1 + 0 — instruction-defined, not constants.
        inst(0, PcssaOp::Bin { op: BinOp::Add, ty: i64, a: ValueId(20), b: ValueId(12) }),
        inst(1, PcssaOp::Bin { op: BinOp::Add, ty: i64, a: ValueId(21), b: ValueId(12) }),
        // The guarded op itself.
        inst(2, arith),
        // The longhand in-range test the fold replaces.
        inst(3, PcssaOp::Bin { op: BinOp::Add, ty: i64, a: ValueId(2), b: ValueId(14) }),
        inst(4, PcssaOp::Shift { op: ShiftOp::ShrU, ty: i64, a: ValueId(3), b: ValueId(16) }),
        inst(5, PcssaOp::Bin { op: BinOp::Sub, ty: i64, a: ValueId(13), b: ValueId(4) }),
        inst(6, PcssaOp::Bin { op: BinOp::Sub, ty: i64, a: ValueId(3), b: ValueId(15) }),
        inst(7, PcssaOp::Shift { op: ShiftOp::ShrU, ty: i64, a: ValueId(6), b: ValueId(16) }),
        inst(8, PcssaOp::Bin { op: BinOp::Mul, ty: i64, a: ValueId(5), b: ValueId(7) }),
        inst(9, PcssaOp::Guard { cond: ValueId(8), trap: 0 }),
    ]);
    let value_defs: BTreeMap<ValueId, ValueDefinition> = BTreeMap::from([
        (ValueId(0), ValueDefinition::Instruction(InstId(0))),
        (ValueId(1), ValueDefinition::Instruction(InstId(1))),
        (ValueId(2), ValueDefinition::Instruction(InstId(2))),
        (ValueId(3), ValueDefinition::Instruction(InstId(3))),
        (ValueId(4), ValueDefinition::Instruction(InstId(4))),
        (ValueId(5), ValueDefinition::Instruction(InstId(5))),
        (ValueId(6), ValueDefinition::Instruction(InstId(6))),
        (ValueId(7), ValueDefinition::Instruction(InstId(7))),
        (ValueId(8), ValueDefinition::Instruction(InstId(8))),
        (ValueId(9), ValueDefinition::Instruction(InstId(9))),
        (ValueId(10), ValueDefinition::Instruction(InstId(0))),
        (ValueId(11), ValueDefinition::Instruction(InstId(1))),
        (ValueId(12), ValueDefinition::Constant(ConstantId(0))),
        (ValueId(13), ValueDefinition::Constant(ConstantId(1))),
        (ValueId(14), ValueDefinition::Constant(ConstantId(2))),
        (ValueId(15), ValueDefinition::Constant(ConstantId(3))),
        (ValueId(16), ValueDefinition::Constant(ConstantId(4))),
    ]);
    PcssaFunctionView {
        entry: BlockId(0),
        ret_ty: i64,
        blocks: BTreeMap::from([(BlockId(0), (0..=9).map(InstId).collect::<Vec<_>>())]),
        insts,
        phis: BTreeMap::new(),
        terminators: BTreeMap::from([(
            BlockId(0),
            Terminator::Return { value: Some(ValueId(2)) },
        )]),
        value_defs,
        params: vec![(ValueId(20), i64), (ValueId(21), i64)],
        constants,
        edges: BTreeMap::new(),
    }
}

/// The guarded-overflow recipe lowers to `llvm.sadd.with.overflow.i32`, and
/// the longhand shifts it replaced are gone from the emitted IR.
#[test]
fn the_overflow_guard_lowers_to_the_llvm_overflow_intrinsic() {
    use jx_ir::backend::mssa::MssaBuilder;

    let mssa = MssaBuilder::lower_function(&guarded_param_view(0));
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_ovf");
    builder.build_function(&mssa).expect("the guarded unit lowers");
    let ir = builder
        .module()
        .print_to_string()
        .to_str()
        .expect("the module prints")
        .to_string();

    assert!(
        ir.contains("llvm.sadd.with.overflow.i32"),
        "the guarded add must lower to the overflow intrinsic, got:\n{ir}"
    );
    // The recipe's two logical shifts by 63 were the longhand sign-bit read.
    // The intrinsic replaces them, so neither survives in the emitted IR.
    assert!(
        !ir.contains("lshr i64"),
        "the longhand in-range test must be folded into the intrinsic, got:\n{ir}"
    );
    // The guard still exists: the intrinsic's flag only decides which way the
    // branch goes, it does not remove the exit.
    assert!(
        ir.contains("guard_fail"),
        "the guard's fail edge must survive the fold, got:\n{ir}"
    );
}

/// The same recipe over a sub and a mul names the matching intrinsic, so the
/// fold is not add-only.
#[test]
fn the_overflow_fold_names_the_matching_intrinsic_per_operation() {
    use jx_ir::backend::mssa::MssaBuilder;

    for (kind, want) in [
        (0u8, "llvm.sadd.with.overflow.i32"),
        (1, "llvm.ssub.with.overflow.i32"),
        (2, "llvm.smul.with.overflow.i32"),
    ] {
        let mssa = MssaBuilder::lower_function(&guarded_param_view(kind));
        let context = inkwell::context::Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_ovf");
        builder.build_function(&mssa).expect("the guarded unit lowers");
        let ir = builder
            .module()
            .print_to_string()
            .to_str()
            .expect("the module prints")
            .to_string();
        assert!(
            ir.contains(want),
            "kind {kind} must lower to {want}, got:\n{ir}"
        );
    }
}

/// An in-range guarded add passes its guard and the native frame returns the
/// exact sum — the guard is a check, not a rewrite, so the value it protects
/// is the one the program asked for.
#[test]
fn an_in_range_guarded_add_passes_and_returns_the_exact_sum() {
    use jx_ir::backend::mssa::MssaBuilder;

    // `2147483646 + 1` is inside `i32`, so the guard passes.
    let mssa = MssaBuilder::lower_function(&guarded_param_view(0));
    let (installed, off) = compile_and_install(&mssa, "jx_func_0").expect("compile+install");
    let entry_ptr = unsafe { installed.code_ptr.add(off as usize) };
    let f: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(entry_ptr) };
    assert_eq!(f(2147483646, 1), 2147483647, "the exact sum, not a wrap");
    assert_eq!(f(2, 3), 5, "the exact sum of a small pair");
    assert_eq!(f(-5, 5), 0, "the exact sum across zero");
    drop(installed);
}

/// A runtime overflow that actually happens transfers to the VM, and the VM
/// completes with the JS answer — the same value node produces, not a wrap.
#[test]
fn a_runtime_overflow_transfers_and_the_vm_completes_with_js_semantics() {
    use jx_ir::backend::metal_dispatch::{
        last_transfer_verdict, set_native_exit_resume_pc, with_native_exit_receiver,
        MetalDispatcher, TransferVerdict,
    };
    use jx_ir::ir::types::{ElemKind, Type};
    use jx_ir::reference::interpreter::Value;
    use jx_ir::vm::interpreter::Interpreter;
    use jx_ir::vm::verify_module;

    // `2147483647 + 1` genuinely overflows i32. The guard fails, the native
    // frame hands its continuation to the VM at the exact bytecode PC of the
    // add, and the VM recomputes it with full JS semantics.
    let view = guarded_view();
    let guard_inst = 9u32;
    let base_pc = 9u64;
    let module = guarded_resume_module(guard_inst, base_pc);
    verify_module(&module).expect("the continuation module is well formed");

    let mut vm = Interpreter::new();
    // The continuation observes its recomputation through the global object,
    // so the receiver needs one — exactly as the driver publishes it.
    let shape_id = vm.heap.create_shape(
        "guard_observer".into(),
        vec!["s".into(), "k".into(), "n".into()],
        vec![Type::JxValue, Type::JxValue, Type::JxValue],
        0,
        ElemKind::PackedObject,
    );
    let g = vm.heap.allocate(shape_id, 3);
    vm.heap.get_mut(g).fields[2] = Value::Int(0);
    vm.global_env = Some(Value::Object(g));

    let temp = std::env::temp_dir().join(format!("jx-llvm-exec-ovf-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp);
    let ran = (|| {
        let cache = ArtifactCache::new(temp.clone()).map_err(|e| e.to_string())?;
        let mut d = MetalDispatcher::new(cache, ProfileGuidedSelector::new());
        d.register_pcssa_view(module.entry, view);
        with_native_exit_receiver(&module, &mut vm, |_vm| {
            set_native_exit_resume_pc(base_pc);
            let value = d.execute_native(module.entry, &[])?;
            Ok::<(Value, TransferVerdict), String>((value, last_transfer_verdict()))
        })
    })();
    let _ = std::fs::remove_dir_all(&temp);
    let (value, verdict) = ran.expect("the guarded unit compiles and runs");

    assert_eq!(
        verdict,
        TransferVerdict::Resumed,
        "the receiver accepted the continuation (native returned {value:?})"
    );
    // The VM recomputed `2147483647 + 1` with full JS semantics: node's
    // answer is the double 2147483648, not the i32 wrap an unchecked add
    // would give and not a trap.
    let fields = &vm.heap.get(g).fields;
    assert!(
        matches!(fields[1], Value::Float(x) if x == 2147483648.0),
        "the transferred continuation must complete with the JS answer \
         2147483648, got {:?}",
        fields[1]
    );
    assert!(
        matches!(fields[0], Value::Undefined),
        "the marker write before the add never ran: the VM resumed at the \
         add and not before it (got {:?})",
        fields[0]
    );
    assert!(
        matches!(fields[2], Value::Int(1)),
        "the continuation ran exactly once: a replay would have left 2 \
         (got {:?})",
        fields[2]
    );
}

// ---------------------------------------------------------------------------
// The fact contract the Metal admission consumes
//
// `src/bin/jx/llvm_entry.rs` admits a shape only after a `FactIndex` pre-pass
// has run the PC-SSA fact producers over the program and re-witnessed every
// fact they emit. For the loop-bound families the index carries a published
// interval only along the edge the guard lets through: the exit edge takes the
// induction variable one step *outside* it.
//
// That rule is sound only because the producer publishes the interval the
// induction variable holds **while the loop continues** — the exit value is
// never inside it. This pins that contract at the producer, so a change to
// what the payload means cannot silently turn the index's edge rule from
// conservative into unsound.
// ---------------------------------------------------------------------------

fn fid(n: u32) -> ValueId {
    ValueId(n)
}

/// A counted loop, the shape every kernel reduces to:
///
/// ```text
/// b0: init, bound, step constants; jump b1
/// b1: iv = φ(init, inc); guard = iv </<=/>/>= bound; CondBranch(guard, b2, b3)
/// b2: inc = iv + step (or iv - |step|); jump b1
/// b3: return
/// ```
///
/// `upward` picks the guard direction and the increment form, so both a rising
/// and a falling loop are covered — the producer's interval arithmetic treats
/// them differently and the index must be right about both.
fn fact_counted_loop(init: i64, bound: i64, upward: bool, inclusive: bool) -> PcssaFunction {
    let step: i64 = if upward { 1 } else { -1 };
    // The body reads the step's *magnitude*: a rising loop increments with
    // `iv + step`, a falling one with `iv - |step|`. The producer recovers the
    // sign from the op, so `Sub(iv, 1)` is the falling step `-1`.
    let step_lit: i64 = if upward { step } else { -step };
    let mut f = PcssaFunction::new(BlockId(0));

    // b0 — the preheader: init, bound and step as integer constants.
    f.blocks.insert(BlockId(0), vec![InstId(0), InstId(1), InstId(2)]);
    f.insts.insert(InstId(0), PcOp::Const { val: PcConst::Int(init) });
    f.insts.insert(InstId(1), PcOp::Const { val: PcConst::Int(bound) });
    f.insts.insert(InstId(2), PcOp::Const { val: PcConst::Int(step_lit) });
    f.value_defs.insert(fid(1), ValueDefinition::Instruction(InstId(0)));
    f.value_defs.insert(fid(2), ValueDefinition::Instruction(InstId(1)));
    f.value_defs.insert(fid(3), ValueDefinition::Instruction(InstId(2)));
    f.terminators.insert(BlockId(0), Terminator::Jump { target: BlockId(1) });

    // b1 — the header: the φ, the guard, the branch.
    f.blocks.insert(BlockId(1), vec![InstId(3)]);
    let mut phi = Phi::new(PhiId(0), fid(4), BlockId(1));
    phi.add_operand(EdgeId(0), fid(1)); // entry edge: the init constant
    phi.add_operand(EdgeId(1), fid(5)); // back edge: the increment
    phi.state = PhiState::Completed;
    f.phis.insert(BlockId(1), vec![phi]);
    // A φ result is an internal definition, the same discipline the PC-SSA
    // builder uses.
    f.value_defs.insert(
        fid(4),
        ValueDefinition::InternalDefinition(InternalDefId(0)),
    );
    let guard = match (upward, inclusive) {
        (true, false) => PcOp::Lt { a: fid(4), b: fid(2) },
        (true, true) => PcOp::Le { a: fid(4), b: fid(2) },
        (false, false) => PcOp::Gt { a: fid(4), b: fid(2) },
        (false, true) => PcOp::Ge { a: fid(4), b: fid(2) },
    };
    f.insts.insert(InstId(3), guard);
    f.value_defs.insert(fid(6), ValueDefinition::Instruction(InstId(3)));
    f.terminators.insert(
        BlockId(1),
        Terminator::CondBranch { cond: fid(6), then: BlockId(2), r#else: BlockId(3) },
    );

    // b2 — the body: the increment, then back to the header.
    f.blocks.insert(BlockId(2), vec![InstId(4)]);
    let inc = if upward {
        PcOp::Add { a: fid(4), b: fid(3) }
    } else {
        PcOp::Sub { a: fid(4), b: fid(3) }
    };
    f.insts.insert(InstId(4), inc);
    f.value_defs.insert(fid(5), ValueDefinition::Instruction(InstId(4)));
    f.terminators.insert(BlockId(2), Terminator::Jump { target: BlockId(1) });

    // b3 — the exit.
    f.blocks.insert(BlockId(3), vec![]);
    f.terminators.insert(BlockId(3), Terminator::Return { value: Some(fid(4)) });
    f
}

/// The published loop interval is the **continue-edge** interval: it covers
/// every value the induction variable holds while the guard still holds, and
/// it stops one step short of the value the exit edge delivers.
///
/// This is the contract the `FactIndex` edge propagation is built on. If the
/// producer ever published an interval that already contained the exit value,
/// the index's rule of dropping loop facts on the failing arm would become
/// unnecessary; if it published one that missed a value the body really sees,
/// the replay oracle in `tests/verify/facts.rs` would reject it. Either way
/// the index stays sound — but only while the payload means exactly this.
#[test]
fn a_loop_bound_interval_is_the_continue_edge_interval() {
    // (init, bound, upward, inclusive) — rising and falling, both guards.
    let cases: [(i64, i64, bool, bool); 4] = [
        (0, 10, true, false),  // for (i = 0; i < 10; i++)
        (0, 10, true, true),   // for (i = 0; i <= 10; i++)
        (10, 0, false, false), // for (i = 10; i > 0; i--)
        (3, 12, true, false),  // for (i = 3; i < 12; i++)
    ];
    for (init, bound, upward, inclusive) in cases {
        let f = fact_counted_loop(init, bound, upward, inclusive);
        let facts = FactProducer::new(&f, ObjectModel::new()).produce();
        let iv = fid(4);

        let loops: Vec<&ProducedFact> = facts
            .iter()
            .filter(|pf| matches!(pf.witness, FactWitness::LoopBound { .. }))
            .collect();
        assert_eq!(
            loops.len(),
            3,
            "init={init} bound={bound} upward={upward} inclusive={inclusive}: \
             the IV should get ExactInteger/IntRange/InBounds"
        );
        for pf in &loops {
            let FactWitness::LoopBound { iv: w_iv, .. } = pf.witness else {
                unreachable!("filtered above")
            };
            assert_eq!(w_iv, iv, "the loop witness must name the header φ");
        }

        // The visited interval, derived independently from the witness.
        let (lo, hi) = loops[0]
            .witness
            .loop_interval()
            .expect("a well-formed counted loop has a finite interval");
        // The exit value: the first value the guard rejects.
        let exit = match (upward, inclusive) {
            (true, false) => bound,
            (true, true) => bound + 1,
            (false, false) => bound,
            (false, true) => bound - 1,
        };
        assert!(
            exit < lo || exit > hi,
            "init={init} bound={bound} upward={upward} inclusive={inclusive}: \
             the exit value {exit} must lie outside the published interval \
             [{lo}, {hi}] — an interval containing it could not be dropped on \
             the failing arm without losing soundness"
        );

        // And the payloads are exactly that interval.
        let range = loops
            .iter()
            .find(|pf| matches!(pf.fact, Fact::IntRange(..)))
            .expect("an IntRange fact");
        let Fact::IntRange(_, rlo, rhi) = range.fact else {
            unreachable!()
        };
        assert_eq!(
            (rlo, rhi),
            (lo, hi),
            "init={init} bound={bound}: IntRange payload is not the visited interval"
        );
        let bounds = loops
            .iter()
            .find(|pf| matches!(pf.fact, Fact::InBounds(..)))
            .expect("an InBounds fact");
        let Fact::InBounds(_, blo, bhi) = bounds.fact else {
            unreachable!()
        };
        // Half-open [lo, hi + 1): the upper bound is exactly the exit value,
        // which is what makes "the exit edge leaves the interval" true rather
        // than merely convenient.
        assert_eq!(
            (blo, bhi),
            (lo as u64, hi as u64 + 1),
            "init={init} bound={bound}: InBounds payload is not the visited \
             interval widened by one"
        );
        // The exit value is exactly one step outside the published interval,
        // on the side the loop is heading: a rising loop leaves through the
        // half-open upper bound, a falling one past the lower. That is what
        // makes "the exit edge carries the IV out of the interval" a fact
        // about the payload rather than a convention of the index.
        if upward {
            assert_eq!(
                bhi, exit as u64,
                "init={init} bound={bound} inclusive={inclusive}: the \
                 half-open upper bound {bhi} is not the exit value {exit}"
            );
        } else {
            assert_eq!(
                blo as i64,
                exit + 1,
                "init={init} bound={bound} inclusive={inclusive}: the lower \
                 bound {blo} is not one past the exit value {exit}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// T2-E — the shape currency, and why a runtime shape guard cannot be built yet
//
// The C2 guard recipe for a native own-data read has three parts: guard on the
// object's shape id, take the direct fixed-offset access on pass, and leave
// through a terminal action on fail. The pass terminal (`ReadRootSlot` with a
// compile-time-constant index) and the fail terminal (`lower_trap` →
// `jx_trap` → `c1_try_handoff` → the VM re-executes the entry from PC 0) both
// exist and are pinned above.
//
// What does NOT exist is any way for compiled code to *learn* an object's
// shape id. The P0 helper family resolves a root handle to a field name and
// kind through the object's own layout (`NativeRuntimeScope::field_of`,
// `src/backend/metal_dispatch.rs`) but never hands the id back; `MOp` has
// neither a handle→pointer op nor a header-load op; `MOp::AddrOf` only aliases
// a value, so a root handle can never become the `PointerValue` that
// `MOp::Load` requires; and a builder-local `#[no_mangle]` shim cannot be
// linked, because `resolve_runtime_symbol` consults the declared helper table
// and then dlsym, and this crate exports no `jx_rt_*` dynamic symbol.
//
// These tests pin the consequences of that gap so a future change that
// *appears* to close it cannot do so unsoundly:
//
//   * E1/E2/E3/E5 — every way a unit can name something the heap does not
//     have is refused by the shim, and the unit leaves through the fallback
//     terminal with a trap rather than returning a fabricated value.
//   * E4 — a fixed-offset read resolves the field from the object's *own*
//     shape, so two distinct shapes with identical layouts are
//     interchangeable to the read. The read is therefore always correct, and
//     at the same time no available primitive can tell those two shapes
//     apart: which is exactly why a shape-id guard must decline rather than
//     assume.
// ---------------------------------------------------------------------------

/// T2-E1: a slot index past the end of the object's shape is refused.
///
/// The index is the unit's half of the shape currency: it is only meaningful
/// against a layout, and `field_of` resolves it against the object's own
/// registered layout. An index that layout does not describe has no field to
/// name, so the read declines instead of reaching past the object.
#[test]
fn t2_e1_an_out_of_range_slot_index_declines_and_traps() {
    let mut heap = t2_heap();
    let shape = t2_owner_shape(&mut heap);

    let mut mssa = MssaFunction::new(MType::I64);
    let e = mssa.entry;
    let shape_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    let count_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let owner = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    // The owner shape has two fields; slot 5 is past the end of it.
    let i5 = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(5) }, MType::I64);
    let _declined = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::ReadRootSlot),
            args: vec![owner, i5],
            ret: MType::I64,
        },
        MType::I64,
    );
    let zero = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    t2_def(&mut mssa, e, MOp::Ret { val: Some(zero) }, MType::Void);

    t2_assert_unit_traps(&mssa, heap, HELPER_THROWN_TRAP_ID);
}

/// T2-E2: a shape id the layout table has never heard of is refused.
///
/// Shape ids are validated currency, not a constant a unit may forge: an
/// allocation built on one declines instead of producing an object whose
/// layout nobody described. A real shape is registered first, so the refusal
/// is about *this* id and not about an empty table.
#[test]
fn t2_e2_a_forged_shape_id_declines_the_allocation_and_traps() {
    let mut heap = t2_heap();
    let _ = t2_owner_shape(&mut heap);

    let mut mssa = MssaFunction::new(MType::I64);
    let e = mssa.entry;
    let forged = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(9999) }, MType::I64);
    let count_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let _declined = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::AllocObject),
            args: vec![forged, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let zero = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    t2_def(&mut mssa, e, MOp::Ret { val: Some(zero) }, MType::Void);

    t2_assert_unit_traps(&mssa, heap, HELPER_THROWN_TRAP_ID);
}

/// T2-E3: a field count that disagrees with the registered layout is refused.
///
/// The count is the other half of the shape currency: an object allocated
/// with the wrong one would describe a layout the GC's per-shape mask does not
/// match, so every later slot read on it would be resolving against a
/// descriptor the object does not have.
#[test]
fn t2_e3_a_field_count_that_disagrees_with_the_layout_declines_and_traps() {
    let mut heap = t2_heap();
    let shape = t2_owner_shape(&mut heap);

    let mut mssa = MssaFunction::new(MType::I64);
    let e = mssa.entry;
    let shape_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    // The owner shape has two fields; seven describes a different object.
    let count_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(7) }, MType::I64);
    let _declined = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    let zero = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    t2_def(&mut mssa, e, MOp::Ret { val: Some(zero) }, MType::Void);

    t2_assert_unit_traps(&mssa, heap, HELPER_THROWN_TRAP_ID);
}

/// T2-E5: a null reference slot read through the scalar helper declines.
///
/// A null reference has no root to hand back and no scalar word, so the shim
/// reports a fallback rather than encoding null as 0. A unit that took 0 here
/// would turn "no object" into a number, which is the kind of wrong answer
/// that only shows up once someone stores the result.
#[test]
fn t2_e5_a_null_reference_slot_declines_the_scalar_read_and_traps() {
    let mut heap = t2_heap();
    let shape = t2_owner_shape(&mut heap);

    let mut mssa = MssaFunction::new(MType::I64);
    let e = mssa.entry;
    let shape_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64);
    let count_v = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64);
    let owner = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    );
    // Slot 1 is the owner shape's reference field, and a fresh allocation
    // leaves it null: nothing has been stored into it.
    let i1 = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let _declined = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::ReadRootSlot),
            args: vec![owner, i1],
            ret: MType::I64,
        },
        MType::I64,
    );
    let zero = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    t2_def(&mut mssa, e, MOp::Ret { val: Some(zero) }, MType::Void);

    t2_assert_unit_traps(&mssa, heap, HELPER_THROWN_TRAP_ID);
}

/// T2-E4: a fixed-offset own-data read resolves the field from the object's
/// *own* shape, so two distinct shapes with identical layouts are
/// interchangeable to it.
///
/// The unit reads slot 0 of whatever root it is handed. Handed an `A` object
/// it returns `A`'s field-0 word; handed a `B` object — a different shape id,
/// a different field name, the same one-scalar-field layout — it returns
/// `B`'s. Both answers are that object's own value, so the read is sound
/// whatever shape arrives.
///
/// The same fact is why a runtime shape guard cannot be assembled from the
/// available primitives: nothing the unit can call reports a shape id or a
/// field name, so `A` and `B` are indistinguishable to it. A guard built from
/// what *is* observable (slot count, per-slot kind) would certify "shape is
/// S" on the strength of a layout match, which is the F3 error — a valid fact
/// standing in for a rewrite it does not license. The sound answer is to
/// decline, which is what the Metal scalar bridge does.
#[test]
fn t2_e4_a_fixed_offset_read_resolves_the_field_from_the_objects_own_shape() {
    use jx_ir::runtime::layout::LayoutShapeId;

    // read(root) -> raw word: slot 0 of whatever object the handle names.
    let mut mssa = MssaFunction::new(MType::I64);
    mssa.params.push((MValueId(100), MType::I64));
    let e = mssa.entry;
    let i0 = t2_def(&mut mssa, e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let read = t2_def(
        &mut mssa,
        e,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::ReadRootSlot),
            args: vec![MValueId(100), i0],
            ret: MType::I64,
        },
        MType::I64,
    );
    t2_def(&mut mssa, e, MOp::Ret { val: Some(read) }, MType::Void);

    let mut img = t2_compile(&mssa).expect("MSSA → LLVM → install");
    // The unit must not trap: both reads are legal, and a trap here would
    // mean the read itself was unsound rather than the guard being absent.
    img.patch(&[("jx_trap", t2_trap_unreachable as *const () as usize)])
        .expect("every helper symbol must resolve");
    img.assert_calls("jx_trap", t2_trap_unreachable as *const () as usize);

    // Two shapes, one layout: different ids, different field names, the same
    // single non-reference field.
    let mut heap = NativeHeap::new();
    let a = heap.define_shape("E4A", &[("x", false)]).0;
    let b = heap.define_shape("E4B", &[("y", false)]).0;
    assert_ne!(a, b, "two define_shape calls must produce two shape ids");
    let oa = heap.allocate_object_fields(LayoutShapeId(a), &[NativeField::Bits(111)]);
    let ob = heap.allocate_object_fields(LayoutShapeId(b), &[NativeField::Bits(222)]);

    let _guard = NativeRuntimeScope::enter(&mut heap).expect("native scope");
    // The host boundary for adopting an object it already owns: hand the
    // shim the object's address and take the root it issues back.
    let adopt = |object: jx_ir::runtime::heap::ObjectRef| -> u64 {
        let (status, block) =
            t2_shim_call("jx_rt_pin_root", &[object.0.as_ptr() as usize as u64]);
        assert_eq!(status, JX_RT_OK, "the host must be able to adopt the object");
        block.ret_root().expect("pin must issue a root")
    };
    let ha = adopt(oa);
    let hb = adopt(ob);

    let read_slot0: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(img.entry()) };
    assert_eq!(
        read_slot0(ha as i64),
        111,
        "the read must return A's own field-0 word"
    );
    assert_eq!(
        read_slot0(hb as i64),
        222,
        "the read must return B's own field-0 word, not A's: the field is \
         resolved from the object's own shape, so a different shape with the \
         same layout is read correctly rather than trusted"
    );
    // The same unit, the same two roots, in the other order: the answer
    // follows the root, not the call. A unit that cached the first shape's
    // answer would return 111 twice.
    assert_eq!(read_slot0(hb as i64), 222, "the second read must not be cached");
    assert_eq!(read_slot0(ha as i64), 111, "nor may the first be overwritten");
    drop(_guard);
    drop(img);
}

// ---------------------------------------------------------------------------
// T2-G — the C2 runtime shape guard
// ---------------------------------------------------------------------------

/// The trap id the shape guard's own fail edge carries.
///
/// Deliberately distinct from [`HELPER_THROWN_TRAP_ID`]: observing THIS id at
/// the trap site proves the guard's comparison refused, which is a different
/// event from a runtime helper declining. Sharing one id would let a unit
/// that never asked for the shape pass a test written for one that did.
const T2_SHAPE_GUARD_TRAP: u64 = 0x5A17_0001;

/// The unit every T2-G test drives: ask the runtime what the object IS, and
/// take the fixed-offset read only when the answer is the shape the access
/// was admitted under.
///
/// ```text
/// b0: shape  = RootShape(root)            // the collector's current record
///     expect = Const(expected)            // the compile-time fact
///     ok     = ICmp.Eq(shape, expect)
///     Guard(ok, T2_SHAPE_GUARD_TRAP)      // fail → trap, never the fast path
///     Jump b1
/// b1: read   = ReadRootSlot(root, 0)      // the guarded fixed-offset access
///     Ret(read)
/// ```
///
/// The unit takes exactly ONE parameter — the root. The expected shape is a
/// constant baked into the image rather than an argument, so no caller can
/// supply the very answer the guard exists to check. That is the property
/// the forged-input test below pins down.
fn t2_shape_guard_unit(expected: u32) -> MssaFunction {
    let mut mssa = MssaFunction::new(MType::I64);
    mssa.params.push((MValueId(100), MType::I64));
    let b0 = mssa.entry;
    let b1 = mssa.add_block();
    let root = MValueId(100);

    let shape = t2_def(
        &mut mssa,
        b0,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::RootShape),
            args: vec![root],
            ret: MType::I64,
        },
        MType::I64,
    );
    let expect = t2_def(
        &mut mssa,
        b0,
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(expected)) },
        MType::I64,
    );
    let ok = t2_def(
        &mut mssa,
        b0,
        MOp::ICmp { op: CmpOp::Eq, ty: MType::I64, a: shape, b: expect },
        MType::I8,
    );
    t2_def(&mut mssa, b0, MOp::Guard { cond: ok, trap: T2_SHAPE_GUARD_TRAP }, MType::Void);
    t2_def(&mut mssa, b0, MOp::Jump { target: b1 }, MType::Void);

    let i0 =
        t2_def(&mut mssa, b1, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    let read = t2_def(
        &mut mssa,
        b1,
        MOp::HelperCall {
            helper: t2_hid(RuntimeHelper::ReadRootSlot),
            args: vec![root, i0],
            ret: MType::I64,
        },
        MType::I64,
    );
    t2_def(&mut mssa, b1, MOp::Ret { val: Some(read) }, MType::Void);
    mssa
}

/// What the forked child hands the unit as its root parameter.
///
/// The distinction matters: a scope releases every root it issued when it
/// ends, so a handle adopted in the PARENT is already dead by the time the
/// child runs. Anything that must still resolve has to be adopted inside the
/// child's own scope.
enum T2RootInput {
    /// Adopt this host-owned object inside the child's scope.
    Adopt(jx_ir::runtime::heap::ObjectRef),
    /// Hand the unit this raw word — for inputs that are not roots at all.
    Word(u64),
}

/// Run `unit` in a forked child inside a native scope, hand it the root named
/// by `input`, and require that it leaves through a trap carrying `expected`.
///
/// The fork is required for the same reason the other trap tests fork: the
/// trap stub never returns, and a leaked native scope would poison every
/// later test on this thread.
fn t2_assert_guarded_unit_traps(
    unit: &MssaFunction,
    heap: NativeHeap,
    input: T2RootInput,
    expected: u64,
) {
    let _serial = T2_FORK_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut img = t2_compile(unit).expect("MSSA → LLVM → install");
    img.patch(&[("jx_trap", t2_trap_report as *const () as usize)])
        .expect("every helper symbol must resolve");
    img.assert_calls("jx_trap", t2_trap_report as *const () as usize);

    let mut fds = [0i32; 2];
    assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0, "pipe");
    T2_TRAP_FD.store(fds[1], Ordering::SeqCst);
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0, "fork");
    if pid == 0 {
        unsafe { libc::close(fds[0]) };
        let mut child_heap = heap;
        let _guard = match NativeRuntimeScope::enter(&mut child_heap) {
            Ok(g) => g,
            Err(_) => unsafe { libc::_exit(2) },
        };
        // Adopt inside THIS scope: a root issued by the parent's scope was
        // released when that scope ended, and the fork inherited the release.
        let root = match input {
            T2RootInput::Adopt(object) => {
                let (status, block) =
                    t2_shim_call("jx_rt_pin_root", &[object.0.as_ptr() as usize as u64]);
                if status != JX_RT_OK {
                    unsafe { libc::_exit(2) };
                }
                match block.ret_root() {
                    Some(root) => root,
                    None => unsafe { libc::_exit(2) },
                }
            }
            T2RootInput::Word(word) => word,
        };
        let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(img.entry()) };
        let _ = f(root as i64);
        // `t2_trap_report` exits; arriving here means the unit did NOT trap.
        unsafe { libc::_exit(3) };
    }

    unsafe { libc::close(fds[1]) };
    let mut buf = [0u8; 8];
    let n = unsafe { libc::read(fds[0], buf.as_mut_ptr() as *mut libc::c_void, 8) };
    unsafe { libc::close(fds[0]) };
    let mut status = 0i32;
    unsafe { libc::waitpid(pid, &mut status, 0) };
    T2_TRAP_FD.store(-1, Ordering::SeqCst);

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

/// Adopt a host-owned object into the active scope and return its root.
fn t2_adopt(object: jx_ir::runtime::heap::ObjectRef) -> u64 {
    let (status, block) = t2_shim_call("jx_rt_pin_root", &[object.0.as_ptr() as usize as u64]);
    assert_eq!(status, JX_RT_OK, "the host must be able to adopt the object");
    block.ret_root().expect("pin must issue a root")
}

/// G1: the guard passes for the shape the access was admitted under, and the
/// guarded read returns the field the canonical owner wrote.
///
/// This is the case the fast path exists for. The evidence that the guard is
/// a real check and not decoration is the scope's own counters: the shape
/// read succeeded (`fallbacks == 0`), so the comparison ran against an answer
/// the runtime actually produced.
#[test]
fn t2_g1_the_shape_guard_passes_for_the_shape_it_was_admitted_under() {
    use jx_ir::runtime::layout::LayoutShapeId;

    let mut heap = NativeHeap::new();
    let a = heap.define_shape("G1", &[("x", false)]).0;
    let obj = heap.allocate_object_fields(LayoutShapeId(a), &[NativeField::Bits(111)]);

    let mut img = t2_compile(&t2_shape_guard_unit(a)).expect("MSSA → LLVM → install");
    img.patch(&[("jx_trap", t2_trap_unreachable as *const () as usize)])
        .expect("every helper symbol must resolve");
    img.assert_calls("jx_trap", t2_trap_unreachable as *const () as usize);

    let _guard = NativeRuntimeScope::enter(&mut heap).expect("native scope");
    let root = t2_adopt(obj);

    let read: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(img.entry()) };
    assert_eq!(
        read(root as i64),
        111,
        "the guarded read must return the field the canonical owner wrote"
    );
    // Repeated calls must not be served from a cached first answer: the guard
    // re-reads the header every time.
    assert_eq!(read(root as i64), 111, "the second guarded read must agree");

    let stats = NativeRuntimeScope::last_scope_stats();
    assert_eq!(stats.fallbacks, 0, "the shape read must not decline for a live root");
    drop(_guard);
    drop(img);
}

/// G2 — the guard3 defect, now closed.
///
/// `t2_e4` proved a fixed-offset read resolves the field from the object's
/// OWN shape, which is correct but unguarded: code admitted under shape A's
/// facts would happily read a shape-B object that happens to share A's
/// layout. "Same offsets" is not "same shape", and the guard is what says so.
///
/// Two shapes, one layout, different ids. The unit is admitted under A and
/// handed B. It must refuse — trap on its own fail edge — rather than return
/// B's field-0 word as though it were A's.
#[test]
fn t2_g2_a_different_shape_with_the_same_layout_fails_the_guard() {
    use jx_ir::runtime::layout::LayoutShapeId;

    let mut heap = NativeHeap::new();
    let a = heap.define_shape("G2A", &[("x", false)]).0;
    let b = heap.define_shape("G2B", &[("y", false)]).0;
    assert_ne!(a, b, "two define_shape calls must mint two shape ids");
    let obj = heap.allocate_object_fields(LayoutShapeId(b), &[NativeField::Bits(222)]);

    t2_assert_guarded_unit_traps(
        &t2_shape_guard_unit(a),
        heap,
        T2RootInput::Adopt(obj),
        T2_SHAPE_GUARD_TRAP,
    );
}

/// G3: a word that is not a live root cannot answer the guard.
///
/// The unit's only parameter is the root, so the expected shape is not
/// caller-supplied — but the ROOT is, and a root that resolves to nothing
/// must not produce a shape the guard can be satisfied with. The shim
/// declines, the helper call's own failure exit fires with the reserved id,
/// and the guard never runs against a forged answer.
#[test]
fn t2_g3_a_word_that_is_not_a_root_cannot_answer_the_guard() {
    let mut heap = NativeHeap::new();
    let a = heap.define_shape("G3", &[("x", false)]).0;
    let unit = t2_shape_guard_unit(a);

    // Handle 0 is permanently "no object"; a far out-of-range index names a
    // slot the scope's table does not have. Both decline at the shim, before
    // any comparison, so the observed id is the helper's reserved one.
    t2_assert_guarded_unit_traps(
        &unit,
        NativeHeap::new(),
        T2RootInput::Word(0),
        HELPER_THROWN_TRAP_ID,
    );
    t2_assert_guarded_unit_traps(
        &unit,
        NativeHeap::new(),
        T2RootInput::Word(1 << 40),
        HELPER_THROWN_TRAP_ID,
    );
}

/// G4: a shape change after admission invalidates the guard.
///
/// The object is allocated under A and the unit is admitted under A. The
/// collector then records a different shape for it — which is what a property
/// addition does at the physical level. The guard must refuse, because the
/// facts the fixed-offset access was admitted under no longer describe the
/// object.
///
/// The replacement shape is a real, GC-registered shape with an identical
/// field mask, so the header write is exactly what a genuine transition
/// leaves behind and the collector can still scan the object.
#[test]
fn t2_g4_a_shape_change_after_admission_invalidates_the_guard() {
    use jx_ir::runtime::layout::LayoutShapeId;

    let mut heap = NativeHeap::new();
    let a = heap.define_shape("G4A", &[("x", false)]).0;
    let c = heap.define_shape("G4C", &[("z", false)]).0;
    assert_ne!(a, c, "the replacement must be a different shape id");
    let obj = heap.allocate_object_fields(LayoutShapeId(a), &[NativeField::Bits(333)]);
    // The transition. Same mask, so the collector's scan is unaffected; the
    // shape id is what the guard reads, and it is now C rather than A.
    unsafe { (*obj.0.as_ptr()).shape_id = c as u16 };

    t2_assert_guarded_unit_traps(
        &t2_shape_guard_unit(a),
        heap,
        T2RootInput::Adopt(obj),
        T2_SHAPE_GUARD_TRAP,
    );
}

/// G5: the shape read agrees with the canonical owner, and declines for a
/// root it cannot resolve.
///
/// G5: the shape read reports the id the canonical owner minted, and the
/// guarded field read agrees with the canonical owner's own own-data access.
///
/// Two differentials, because they check different halves of the chain:
///
///   * the SHAPE answer is checked against the id `define_shape` handed back
///     — an independently known constant — so a wrong handle resolution, a
///     mis-widened header word or a mis-encoded tag all show up here;
///   * the FIELD answer is checked against
///     `NativeOrdinaryContext::load_own_data`, which resolves the field by
///     NAME through the layout table rather than by the fixed offset the
///     compiled code uses. Two different code paths to the same slot.
///
/// A released root is the interesting decline: the handle is gone, so there
/// is no object to describe, and answering with the last known id would be a
/// lie the guard would act on.
#[test]
fn t2_g5_the_shape_read_agrees_with_the_canonical_owner() {
    use jx_ir::runtime::context::NativeOrdinaryContext;
    use jx_ir::runtime::layout::LayoutShapeId;

    let mut heap = NativeHeap::new();
    let a = heap.define_shape("G5", &[("x", false), ("next", true)]).0;
    // An identical layout under a different name: the guard must be able to
    // tell these apart, so the test needs both ids to exist.
    let b = heap.define_shape("G5Other", &[("x", false), ("next", true)]).0;
    assert_ne!(a, b, "identical layouts still mint distinct shape ids");
    let obj = heap.allocate_object_fields(
        LayoutShapeId(a),
        &[NativeField::Bits(7), NativeField::NullReference],
    );

    // A second, GC-level root to the same object — the canonical owner's own
    // currency, independent of the scope's handle table.
    let canonical = heap.pin_native_object(obj);
    // The reference field read, by name rather than by offset.
    let reference_field = {
        let mut ctx = NativeOrdinaryContext::from_native_heap(&mut heap);
        match ctx.load_own_data(canonical, "x") {
            Ok(NativeField::Bits(bits)) => bits,
            other => panic!("the canonical owner must read its own scalar slot, got {other:?}"),
        }
    };

    let mut img = t2_compile(&t2_shape_guard_unit(a)).expect("MSSA → LLVM → install");
    img.patch(&[("jx_trap", t2_trap_unreachable as *const () as usize)])
        .expect("every helper symbol must resolve");
    img.assert_calls("jx_trap", t2_trap_unreachable as *const () as usize);

    let _guard = NativeRuntimeScope::enter(&mut heap).expect("native scope");
    let root = t2_adopt(obj);

    let (status, block) = t2_shim_call("jx_rt_root_shape", &[root]);
    assert_eq!(status, JX_RT_OK, "a live root must be describable");
    assert_eq!(
        block.ret,
        u64::from(a),
        "the native shape read must report the id the canonical owner minted"
    );
    assert_ne!(
        block.ret,
        u64::from(b),
        "a layout twin must not be reported as this object's shape"
    );
    assert_eq!(block.ret_tag, WIRE_RAW, "a shape id is a bare machine word, not a JS value");

    // The guarded read, compared against the owner's by-name access.
    let read: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(img.entry()) };
    assert_eq!(
        read(root as i64),
        i64::try_from(reference_field).expect("the fixture word fits i64"),
        "the guarded fixed-offset read must agree with the canonical owner's by-name read"
    );

    // A released root declines rather than answering with a stale id.
    let (released_status, _) = t2_shim_call("jx_rt_release_root", &[root]);
    assert_eq!(released_status, JX_RT_OK, "releasing a live root must succeed");
    let (status, block) = t2_shim_call("jx_rt_root_shape", &[root]);
    assert_eq!(status, JX_RT_FALLBACK, "a released root must not be describable");
    assert!(block.ret_root().is_none(), "a decline must not issue a root");

    // Handle 0 is permanently "no object".
    let (status, _) = t2_shim_call("jx_rt_root_shape", &[0]);
    assert_eq!(status, JX_RT_FALLBACK, "handle 0 names no object");

    drop(_guard);
    drop(img);
    // The GC-level root is released through the owner, not the scope table:
    // it was pinned outside the scope and outlives it.
    assert!(
        NativeOrdinaryContext::from_native_heap(&mut heap).release_root(canonical),
        "the canonical root must be releasable"
    );
}

// ---------------------------------------------------------------------------
// PART H — `ToBoolean` on a branch/guard condition.
//
// `Jcc` and the guard contract are "branch if `ToBoolean(cond)`"
// (`vm/opcodes.rs`), and the bytecode→PC-SSA lowering passes the condition
// through untyped, so the machine type reaching `MOp::Br`/`MOp::Guard` is
// whatever produced it. `lower_cond_to_bool` applies the truthiness table for
// the types that carry a JS value directly and DECLINES for the ones that do
// not. These tests pin each half: the numeric half is lowered inline and
// checked differentially against the canonical table
// (`runtime/coercion.rs::to_boolean`); the boxed half declines to JX-VM
// bytecode rather than guessing a tag.
// ---------------------------------------------------------------------------

/// `f(x: f64) -> i64 { if (x) { 1 } else { 0 } }` — the condition is a JS
/// *number*, so `ToBoolean` is false exactly for `+0`, `-0` and `NaN`.
/// Executed as native machine code and differentially checked against the
/// canonical table for every interesting bit pattern.
#[test]
fn llvm_native_exec_branch_on_f64_condition_is_to_boolean() {
    let mut mssa = MssaFunction::new(MType::I64);
    mssa.params.push((MValueId(100), MType::F64));
    let entry = mssa.entry;
    let then_b = mssa.add_block();
    let else_b = mssa.add_block();

    let one = t2_def(&mut mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let zero = t2_def(&mut mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    t2_def(&mut mssa, entry, MOp::Br { cond: MValueId(100), then: then_b, els: else_b }, MType::Void);
    t2_def(&mut mssa, then_b, MOp::Ret { val: Some(one) }, MType::Void);
    t2_def(&mut mssa, else_b, MOp::Ret { val: Some(zero) }, MType::Void);

    let (installed, off) = compile_and_install(&mssa, "jx_func_0").expect("compile+install");
    let entry_ptr = unsafe { installed.code_ptr.add(off as usize) };
    let f: extern "C" fn(f64) -> i64 = unsafe { std::mem::transmute(entry_ptr) };

    // Every falsy pattern and a spread of truthy ones, including the
    // subnormals and both infinities.
    let cases = [
        0.0f64,
        -0.0,
        f64::NAN,
        -f64::NAN,
        1.5,
        -3.25,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::MAX,
        f64::MIN,
    ];
    for x in cases {
        let expected =
            i64::from(jx_ir::runtime::coercion::to_boolean(&jx_ir::runtime::value::Value::Float(x)));
        assert_eq!(
            f(x),
            expected,
            "native ToBoolean({x}) must agree with the canonical table (expected {expected})"
        );
    }
    drop(installed);
}

/// The same contract for `f32`, which reaches the builder as a `FloatValue`
/// of a narrower type and must be widened before the compare. The oracle is
/// the canonical table on the widened value, so a missing `fpext` shows up as
/// a wrong branch rather than as a build error.
#[test]
fn llvm_native_exec_branch_on_f32_condition_is_to_boolean() {
    let mut mssa = MssaFunction::new(MType::I64);
    mssa.params.push((MValueId(100), MType::F32));
    let entry = mssa.entry;
    let then_b = mssa.add_block();
    let else_b = mssa.add_block();

    let one = t2_def(&mut mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let zero = t2_def(&mut mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    t2_def(&mut mssa, entry, MOp::Br { cond: MValueId(100), then: then_b, els: else_b }, MType::Void);
    t2_def(&mut mssa, then_b, MOp::Ret { val: Some(one) }, MType::Void);
    t2_def(&mut mssa, else_b, MOp::Ret { val: Some(zero) }, MType::Void);

    let (installed, off) = compile_and_install(&mssa, "jx_func_0").expect("compile+install");
    let entry_ptr = unsafe { installed.code_ptr.add(off as usize) };
    let f: extern "C" fn(f32) -> i64 = unsafe { std::mem::transmute(entry_ptr) };

    let cases = [0.0f32, -0.0, f32::NAN, 1.5, -2.5, f32::INFINITY, f32::MIN_POSITIVE];
    for x in cases {
        let expected =
            i64::from(jx_ir::runtime::coercion::to_boolean(&jx_ir::runtime::value::Value::Float(f64::from(x))));
        assert_eq!(
            f(x),
            expected,
            "native ToBoolean({x}f32) must agree with the canonical table (expected {expected})"
        );
    }
    drop(installed);
}

/// Regression lock for the pre-existing contract: a non-`i1` integer word is
/// a *boolean-valued* word (an `ICmp` result or a 0/1 flag) and is truncated
/// to `i1`, exactly as before. It is deliberately NOT re-read as a JS number
/// — `2` truncates to `0`, which is what the old code did and what every
/// admitted scalar comparison relies on.
#[test]
fn llvm_native_exec_branch_on_int_condition_still_truncates() {
    let mut mssa = MssaFunction::new(MType::I64);
    mssa.params.push((MValueId(100), MType::I64));
    let entry = mssa.entry;
    let then_b = mssa.add_block();
    let else_b = mssa.add_block();

    let one = t2_def(&mut mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let zero = t2_def(&mut mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    t2_def(&mut mssa, entry, MOp::Br { cond: MValueId(100), then: then_b, els: else_b }, MType::Void);
    t2_def(&mut mssa, then_b, MOp::Ret { val: Some(one) }, MType::Void);
    t2_def(&mut mssa, else_b, MOp::Ret { val: Some(zero) }, MType::Void);

    let (installed, off) = compile_and_install(&mssa, "jx_func_0").expect("compile+install");
    let entry_ptr = unsafe { installed.code_ptr.add(off as usize) };
    let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(entry_ptr) };

    assert_eq!(f(1), 1, "an odd word is a true boolean-valued word");
    assert_eq!(f(0), 0, "zero is false");
    // The low bit, not "nonzero": this is the pre-existing truncation.
    assert_eq!(f(2), 0, "an even non-zero word truncates to false — the old contract");
    assert_eq!(f(-1), 1, "an all-ones word truncates to true");
    drop(installed);
}

/// A `Guard` whose condition is a JS number: the fail edge must be taken
/// exactly when `ToBoolean` is false. `lower_guard` shares
/// `lower_cond_to_bool` with `lower_br`, so the truthy case runs natively and
/// the falsy case leaves through the reserved trap id.
#[test]
fn llvm_native_guard_on_an_f64_condition_applies_to_boolean() {
    // Truthy: the guard passes and the unit runs natively to completion.
    let mut mssa = MssaFunction::new(MType::I64);
    mssa.params.push((MValueId(100), MType::F64));
    let entry = mssa.entry;
    let tail = mssa.add_block();

    let forty_two =
        t2_def(&mut mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    t2_def(&mut mssa, entry, MOp::Guard { cond: MValueId(100), trap: 0x5151 }, MType::Void);
    t2_def(&mut mssa, entry, MOp::Jump { target: tail }, MType::Void);
    t2_def(&mut mssa, tail, MOp::Ret { val: Some(forty_two) }, MType::Void);

    let mut img = t2_compile(&mssa).expect("the f64 guard must lower to valid IR");
    img.patch(&[("jx_trap", t2_trap_unreachable as *const () as usize)])
        .expect("every helper symbol must resolve");

    let f: extern "C" fn(f64) -> i64 = unsafe { std::mem::transmute(img.entry()) };
    assert_eq!(f(1.5), 42, "a truthy number passes the guard");
    assert_eq!(f(-3.25), 42, "a negative non-zero number is truthy too");
    drop(img);

    // Falsy: `ToBoolean(0.0)` is false, so the fail edge must be taken with
    // the reserved trap id — never a silently-wrong branch. The condition is a
    // compile-time constant so the outcome does not depend on whatever the
    // forked child happens to find in the FP argument register.
    let mut zeroed = MssaFunction::new(MType::I64);
    let entry = zeroed.entry;
    let tail = zeroed.add_block();
    let zero_f64 = t2_def(
        &mut zeroed,
        entry,
        MOp::Const { ty: MType::F64, imm: ConstImm::Float(0.0f64.to_bits()) },
        MType::F64,
    );
    let forty_two =
        t2_def(&mut zeroed, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    t2_def(&mut zeroed, entry, MOp::Guard { cond: zero_f64, trap: 0x5151 }, MType::Void);
    t2_def(&mut zeroed, entry, MOp::Jump { target: tail }, MType::Void);
    t2_def(&mut zeroed, tail, MOp::Ret { val: Some(forty_two) }, MType::Void);

    t2_assert_unit_traps(&zeroed, t2_heap(), 0x5151);
}

/// The adversarial half of the contract: a condition that is a *boxed* JS
/// value. `ToBoolean` on a boxed value dispatches on the value's tag (and, for
/// an object, may run user code), so it is NOT derivable from the machine
/// word. The only authority is the `jx_rt_to_boolean` runtime helper, which
/// has no pinned wire encoding yet, so the unit must DECLINE to JX-VM
/// bytecode — where the full table, side effects included, still runs —
/// rather than probe a tag it cannot read soundly.
#[test]
fn llvm_native_branch_on_a_boxed_condition_declines_to_the_vm() {
    let mut mssa = MssaFunction::new(MType::I64);
    let entry = mssa.entry;
    let then_b = mssa.add_block();
    let else_b = mssa.add_block();

    // `Alloc` yields a machine pointer — exactly the shape the bytecode
    // boundary type (`lower/bytecode_to_pcssa.rs` `BOUNDARY_TY`) produces for
    // every instruction result, including a `Jcc` condition.
    let boxed = t2_def(&mut mssa, entry, MOp::Alloc { ty: MType::I64, count: 1 }, MType::Ptr);
    let one = t2_def(&mut mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let zero = t2_def(&mut mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    t2_def(&mut mssa, entry, MOp::Br { cond: boxed, then: then_b, els: else_b }, MType::Void);
    t2_def(&mut mssa, then_b, MOp::Ret { val: Some(one) }, MType::Void);
    t2_def(&mut mssa, else_b, MOp::Ret { val: Some(zero) }, MType::Void);

    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_exec");
    let err = match builder.build_function(&mssa) {
        Ok(_) => panic!("a boxed condition must not be guessed at"),
        Err(e) => e,
    };
    assert!(
        err.contains("jx_rt_to_boolean"),
        "the decline must name the helper whose absence forces it, got: {err}"
    );
    assert!(
        err.contains("falling back to JX-VM bytecode"),
        "the decline must state the sound fallback, got: {err}"
    );
}

/// The same adversarial shape through `Guard`: a guard on a boxed value must
/// decline before any IR is emitted, so the builder is left with no half-built
/// block and the module stays verifiable for the next unit.
#[test]
fn llvm_native_guard_on_a_boxed_condition_declines_to_the_vm() {
    let mut mssa = MssaFunction::new(MType::I64);
    let entry = mssa.entry;
    let tail = mssa.add_block();

    let boxed = t2_def(&mut mssa, entry, MOp::Alloc { ty: MType::I64, count: 1 }, MType::Ptr);
    let forty_two =
        t2_def(&mut mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    t2_def(&mut mssa, entry, MOp::Guard { cond: boxed, trap: 0x5151 }, MType::Void);
    t2_def(&mut mssa, entry, MOp::Jump { target: tail }, MType::Void);
    t2_def(&mut mssa, tail, MOp::Ret { val: Some(forty_two) }, MType::Void);

    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_exec");
    let err = match builder.build_function(&mssa) {
        Ok(_) => panic!("a guard on a boxed value must not be guessed at"),
        Err(e) => e,
    };
    assert!(
        err.contains("jx_rt_to_boolean"),
        "the decline must name the helper whose absence forces it, got: {err}"
    );
}

/// The admission delta, measured rather than asserted.
///
/// `lower_cond_to_bool` replaced `get_int_value(cond)?` in both `lower_br`
/// and `lower_guard`. The old predicate was literally "is this value an
/// `IntValue`", so the before-set is computable from the same probe: a shape
/// is admitted iff the builder accepts the unit. This builds one branch per
/// machine type, records accepted/declined for each, and pins the delta to
/// exactly the two float types — nothing else may move.
#[test]
fn llvm_native_branch_condition_admission_delta_is_the_float_types() {
    /// `f(x: ty) -> i64 { if (x) { 1 } else { 0 } }` with the condition typed
    /// `ty`, returning whether the builder admits it.
    fn admits(ty: MType) -> Result<(), String> {
        let mut mssa = MssaFunction::new(MType::I64);
        mssa.params.push((MValueId(100), ty));
        let entry = mssa.entry;
        let then_b = mssa.add_block();
        let else_b = mssa.add_block();
        let one = t2_def(&mut mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
        let zero = t2_def(&mut mssa, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
        t2_def(&mut mssa, entry, MOp::Br { cond: MValueId(100), then: then_b, els: else_b }, MType::Void);
        t2_def(&mut mssa, then_b, MOp::Ret { val: Some(one) }, MType::Void);
        t2_def(&mut mssa, else_b, MOp::Ret { val: Some(zero) }, MType::Void);

        let context = inkwell::context::Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_exec");
        builder.build_function(&mssa).map(|_| ())
    }

    // `old_is_int` is the predicate the replaced code applied: `get_int_value`
    // succeeds exactly for an `IntValue`, i.e. every integer width.
    let shapes: [(MType, bool, &str); 7] = [
        (MType::I8, true, "i8"),
        (MType::I16, true, "i16"),
        (MType::I32, true, "i32"),
        (MType::I64, true, "i64"),
        (MType::F32, false, "f32"),
        (MType::F64, false, "f64"),
        (MType::Ptr, false, "ptr"),
    ];

    let mut newly_admitted: Vec<&str> = Vec::new();
    let mut lost: Vec<&str> = Vec::new();
    for (ty, old_is_int, name) in shapes {
        let now = admits(ty).is_ok();
        match (old_is_int, now) {
            (false, true) => newly_admitted.push(name),
            (true, false) => lost.push(name),
            _ => {}
        }
        println!("admission[{name}]: before={old_is_int} after={now}");
    }

    assert!(
        newly_admitted == ["f32", "f64"],
        "the delta must be exactly the float types, got {newly_admitted:?}"
    );
    assert!(lost.is_empty(), "no previously admitted shape may regress, lost {lost:?}");
}

/// The corpus census behind the delta: what machine types do REAL branch and
/// guard conditions carry?
///
/// The bytecode→PC-SSA path types every instruction result as the boundary
/// type `MType::Ptr` (`lower/bytecode_to_pcssa.rs` `BOUNDARY_TY`), so a `Jcc`
/// condition reaches the backend boxed and the decline above is the only
/// sound answer — which is why the float admission shows up on the paths that
/// type a comparison result as a scalar, not here. This measures the corpus
/// so the claim is evidence, not assumption.
#[test]
fn corpus_branch_condition_shape_census() {
    let corpus: [(&str, &str); 5] = [
        ("fib", include_str!("../bench/jx/fib.js")),
        ("mandelbrot", include_str!("../bench/jx/mandelbrot.js")),
        ("spectral", include_str!("../bench/jx/spectral.js")),
        ("fannkuch", include_str!("../bench/jx/fannkuch.js")),
        ("nbody", include_str!("../bench/jx/nbody.js")),
    ];

    let mut census: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut total_conditions = 0usize;
    for (name, src) in corpus {
        let prog = jx_ir::frontend::parse(src).unwrap_or_else(|e| panic!("parse {name}: {e}"));
        let module = jx_ir::lower::BytecodeLowerer::lower_program(&prog)
            .unwrap_or_else(|e| panic!("lower {name}: {e}"))
            .module;
        let views = jx_ir::lower::bytecode_to_pcssa::build_all_views(&module)
            .unwrap_or_else(|e| panic!("views {name}: {e}"));
        for lowered in &views {
            let mssa = jx_ir::backend::mssa::MssaBuilder::lower_function(&lowered.view);
            for inst in mssa.insts.values() {
                let cond = match inst.op {
                    MOp::Br { cond, .. } => Some(cond),
                    MOp::Guard { cond, .. } => Some(cond),
                    _ => None,
                };
                let Some(cond) = cond else { continue };
                total_conditions += 1;
                // The condition's own defining instruction carries its type.
                let ty = mssa
                    .insts
                    .get(&MInstId(cond.0))
                    .map(|i| i.ty)
                    .unwrap_or(MType::Void);
                let label = match ty {
                    MType::I8 => "i8",
                    MType::I16 => "i16",
                    MType::I32 => "i32",
                    MType::I64 => "i64",
                    MType::F32 => "f32",
                    MType::F64 => "f64",
                    MType::Ptr => "ptr (boxed)",
                    MType::V128 => "v128",
                    MType::V256 => "v256",
                    MType::V512 => "v512",
                    MType::Void => "void (a parameter or an external)",
                };
                *census.entry(label).or_insert(0) += 1;
            }
        }
    }

    println!("corpus branch/guard conditions: {total_conditions} total");
    for (label, n) in &census {
        println!("  {label}: {n}");
    }
    assert!(
        total_conditions > 0,
        "the corpus must contain branch conditions, or the census measures nothing"
    );
}
