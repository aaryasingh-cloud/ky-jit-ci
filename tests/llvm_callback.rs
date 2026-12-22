//! C1 Callback-Return Protocol on the native path (feature-gated).
//!
//! A native kernel reads its own data (`a[i]`), calls back into a runtime
//! function, and — per C1 — must treat the callback as an invalidation
//! trigger: after the callback returns it RE-READS the own data instead of
//! using the stale cached value. Differential tests:
//!   * no-op callback      → result equals Σ a[i]
//!   * mutating callback   → result equals Σ (a[i] * 2) — only possible if
//!                            the fresh post-callback value is used (a stale
//!                            read would produce Σ a[i] and fail).
#![cfg(feature = "llvm-backend")]

use jx_ir::artifact::cache::ArtifactCache;
use jx_ir::artifact::format::{NativeVariant, StackMap, TargetFeatures, UnwindInfo};
use jx_ir::artifact::install::install_native_variant;
use jx_ir::backend::llvm::{link_text_image, LlvmBuilder, LlvmEmitter, LlvmPipeline, OptimizationLevel};
use jx_ir::backend::mssa::{CmpOp, ConstImm, MBlockId, MInstId, MOp, MType, MValueId, MssaFunction};
use jx_ir::ir::pcssa::ids::EdgeId;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicPtr, Ordering};

const N: i64 = 500;

/// Buffer the mutating callback writes through (set by the test).
static CB_BUF: AtomicPtr<f64> = AtomicPtr::new(std::ptr::null_mut());

/// C1 no-op callback: observes the value, changes nothing.
extern "C" fn cb_noop(_i: i64, v: f64) -> f64 {
    v
}

/// C1 invalidating callback: doubles `a[i]` (own-data mutation across the
/// callback) and returns the observed value.
extern "C" fn cb_mutate(i: i64, v: f64) -> f64 {
    let buf = CB_BUF.load(Ordering::SeqCst);
    if !buf.is_null() && i >= 0 {
        unsafe { buf.add(i as usize).write(v * 2.0) };
    }
    v
}

/// sum(a: f64*, n: i64, cb: fn(i64, f64) -> f64) -> f64
/// { s = 0; for (i = 0; i < n; i++) { v = a[i]; cb(i, v); s += a[i]; } return s; }
///
/// The second `a[i]` load is the C1 recheck: it happens AFTER the callback
/// returns, so it observes any mutation the callback performed.
fn sum_loop_callback_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::F64);
    f.params.push((MValueId(0), MType::Ptr)); // a
    f.params.push((MValueId(1), MType::I64)); // n
    f.params.push((MValueId(2), MType::Ptr)); // cb
    let b0 = f.entry;
    let b1 = f.add_block();
    let b2 = f.add_block();
    let b3 = f.add_block();
    f.add_inst_at(b0, MInstId(100), MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64); // i
    f.add_inst_at(b0, MInstId(101), MOp::Const { ty: MType::F64, imm: ConstImm::Float(0.0f64.to_bits()) }, MType::F64); // s
    f.add_inst_at(b0, MInstId(102), MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64); // one
    f.add_inst_at(b0, MInstId(103), MOp::Jump { target: b1 }, MType::Void);
    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, MValueId(100)));
    ops_i.insert(EdgeId(1), (b2, MValueId(113)));
    f.add_inst_at(b1, MInstId(104), MOp::Phi { block: b1, operands: ops_i }, MType::I64); // phi_i
    let mut ops_s = BTreeMap::new();
    ops_s.insert(EdgeId(0), (b0, MValueId(101)));
    ops_s.insert(EdgeId(1), (b2, MValueId(112)));
    f.add_inst_at(b1, MInstId(105), MOp::Phi { block: b1, operands: ops_s }, MType::F64); // phi_s
    f.add_inst_at(b1, MInstId(106), MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(104), b: MValueId(1) }, MType::I8);
    f.add_inst_at(b1, MInstId(107), MOp::Br { cond: MValueId(106), then: b2, els: b3 }, MType::Void);
    // body: gep a[i]; v = load; r = cb(i, v); gep a[i]; v2 = load (C1 recheck); s2 = s + v2; i2 = i + 1
    f.add_inst_at(b2, MInstId(108), MOp::Gep { ty: MType::F64, base: MValueId(0), index: MValueId(104) }, MType::Ptr);
    f.add_inst_at(b2, MInstId(109), MOp::Load { ty: MType::F64, addr: MValueId(108), offset: 0 }, MType::F64); // v
    f.add_inst_at(b2, MInstId(110), MOp::Call { target: MValueId(2), args: vec![MValueId(104), MValueId(109)], ret: MType::F64 }, MType::F64); // r
    f.add_inst_at(b2, MInstId(111), MOp::Gep { ty: MType::F64, base: MValueId(0), index: MValueId(104) }, MType::Ptr); // gep again
    f.add_inst_at(b2, MInstId(114), MOp::Load { ty: MType::F64, addr: MValueId(111), offset: 0 }, MType::F64); // v2 (fresh)
    f.add_inst_at(b2, MInstId(112), MOp::FAdd { ty: MType::F64, a: MValueId(105), b: MValueId(114) }, MType::F64); // s2
    f.add_inst_at(b2, MInstId(113), MOp::Add { ty: MType::I64, a: MValueId(104), b: MValueId(102) }, MType::I64); // i2
    f.add_inst_at(b2, MInstId(115), MOp::Jump { target: b1 }, MType::Void);
    f.add_inst_at(b3, MInstId(116), MOp::Ret { val: Some(MValueId(105)) }, MType::Void);
    f
}

fn compile_callback_kernel() -> (jx_ir::artifact::format::InstalledVariant, usize) {
    let mssa = sum_loop_callback_mssa();
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_c1");
    builder.build_function(&mssa).expect("IR build");
    let triple = inkwell::targets::TargetMachine::get_default_triple();
    let triple_str = triple.as_str().to_str().unwrap().to_string();
    let pipeline = LlvmPipeline::new(OptimizationLevel::Aggressive, &triple_str).unwrap();
    pipeline.run(builder.module()).unwrap();
    let emitter = LlvmEmitter::new(&triple_str).unwrap();
    let obj = emitter.emit(builder.module()).unwrap();
    let linked = link_text_image(&obj.code, "jx_func_0").unwrap();
    let variant = NativeVariant {
        func_id: 101,
        bytecode_hash: [0u8; 32],
        summary_hashes: vec![],
        target_features: TargetFeatures { arch: "x86_64".into(), features: vec![] },
        abi_fingerprint: [0u8; 32],
        code: linked.image,
        relocations: vec![],
        stack_maps: Vec::<StackMap>::new(),
        unwind_info: UnwindInfo {
            func_id: 101,
            frame_size: 0,
            spill_map: HashMap::new(),
            gc_ref_offsets: vec![],
            continuation_links: vec![],
        },
    };
    let dir = std::env::temp_dir().join(format!("jx-c1-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cache = ArtifactCache::new(dir).unwrap();
    let installed = install_native_variant(&variant, &cache).unwrap();
    (installed, linked.entry as usize)
}

type CbFn = extern "C" fn(i64, f64) -> f64;

#[test]
fn c1_noop_callback_matches_plain_sum() {
    let (installed, off) = compile_callback_kernel();
    let entry = unsafe { installed.code_ptr.add(off) };
    let k: extern "C" fn(*mut f64, i64, usize) -> f64 = unsafe { std::mem::transmute(entry) };
    let mut buf: Vec<f64> = (0..N).map(|i| i as f64 * 0.5 - 50.0).collect();
    let r = k(buf.as_mut_ptr(), N, cb_noop as usize);
    drop(installed);
    let expected: f64 = buf.iter().copied().sum();
    assert_eq!(r.to_bits(), expected.to_bits(), "no-op callback: native must equal Σ a[i]");
}

#[test]
fn c1_mutating_callback_forces_fresh_read() {
    let (installed, off) = compile_callback_kernel();
    let entry = unsafe { installed.code_ptr.add(off) };
    let k: extern "C" fn(*mut f64, i64, usize) -> f64 = unsafe { std::mem::transmute(entry) };
    let mut buf: Vec<f64> = (0..N).map(|i| i as f64 * 0.5 - 50.0).collect();
    CB_BUF.store(buf.as_mut_ptr(), Ordering::SeqCst);
    let r = k(buf.as_mut_ptr(), N, cb_mutate as usize);
    CB_BUF.store(std::ptr::null_mut(), Ordering::SeqCst);
    drop(installed);

    // The callback doubles every element; the C1 recheck must observe the
    // post-callback values, so the result is Σ (a[i] * 2). A stale cached
    // read would produce Σ a[i] and fail this assert.
    let original: f64 = (0..N).map(|i| i as f64 * 0.5 - 50.0).sum();
    let expected = original * 2.0;
    assert_eq!(
        r.to_bits(),
        expected.to_bits(),
        "mutating callback: native must use the FRESH post-callback value (got {r}, stale would be {original})"
    );
    // And the buffer really was mutated (the callback ran).
    assert_eq!(buf[10], 10.0 * 0.5 - 50.0 + 10.0 * 0.5 - 50.0, "callback must have doubled buf[10]");
}

#[test]
fn c1_nan_across_callback_propagates() {
    let (installed, off) = compile_callback_kernel();
    let entry = unsafe { installed.code_ptr.add(off) };
    let k: extern "C" fn(*mut f64, i64, usize) -> f64 = unsafe { std::mem::transmute(entry) };
    let mut buf: Vec<f64> = (0..N).map(|i| i as f64).collect();
    buf[7] = f64::NAN;
    let r = k(buf.as_mut_ptr(), N, cb_noop as usize);
    drop(installed);
    assert!(r.is_nan(), "NaN in own data must propagate across the callback, got {r}");
}
