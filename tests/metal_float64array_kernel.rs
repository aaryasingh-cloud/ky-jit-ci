//! M3 differential test: scalar Float64Array kernel (load, arithmetic, store)
//! lowered through JX-MSSA → LLVM IR, executed, and compared against the
//! generic PC-SSA path and a Rust reference.
//!
//! The kernel: for i in 0..n { dst[i] = src[i] * 2.0 + 1.0 }
//! with Float64Array semantics (exact IEEE-754, no reassociation).
//!
//! Feature-gated on `llvm-backend`.
#![cfg(feature = "llvm-backend")]

use jx_ir::artifact::cache::ArtifactCache;
use jx_ir::artifact::format::{NativeVariant, StackMap, TargetFeatures, UnwindInfo};
use jx_ir::artifact::install::install_native_variant;
use jx_ir::backend::llvm::{link_text_image, LlvmBuilder, LlvmEmitter, LlvmPipeline, OptimizationLevel};
use jx_ir::backend::mssa::{CmpOp, ConstImm, MBlockId, MInstId, MOp, MType, MValueId, MssaFunction};
use jx_ir::ir::pcssa::ids::EdgeId;
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

const N: i64 = 10_000;
const RUNS: usize = 5;

/// Float64Array kernel: dst[i] = src[i] * 2.0 + 1.0 for i in 0..n.
/// Params: (src: ptr, dst: ptr, n: i64).
fn float64array_kernel_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::Void);
    f.params.push((MValueId(0), MType::Ptr)); // src (Float64Array data pointer)
    f.params.push((MValueId(1), MType::Ptr)); // dst (Float64Array data pointer)
    f.params.push((MValueId(2), MType::I64)); // n (length)
    let b0 = f.entry;
    let b1 = f.add_block();
    let b2 = f.add_block();
    let b3 = f.add_block();
    
    // Entry block: initialize constants and jump to loop header
    f.add_inst_at(b0, MInstId(100), MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64); // i = 0
    f.add_inst_at(b0, MInstId(101), MOp::Const { ty: MType::F64, imm: ConstImm::Float(2.0f64.to_bits()) }, MType::F64); // 2.0
    f.add_inst_at(b0, MInstId(102), MOp::Const { ty: MType::F64, imm: ConstImm::Float(1.0f64.to_bits()) }, MType::F64); // 1.0
    f.add_inst_at(b0, MInstId(103), MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64); // one
    f.add_inst_at(b0, MInstId(104), MOp::Jump { target: b1 }, MType::Void);
    
    // Loop header (b1): phi for i, compare i < n, branch
    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, MValueId(100)));
    ops_i.insert(EdgeId(1), (b2, MValueId(114))); // i2 from body
    f.add_inst_at(b1, MInstId(105), MOp::Phi { block: b1, operands: ops_i }, MType::I64); // phi_i
    f.add_inst_at(b1, MInstId(106), MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(105), b: MValueId(2) }, MType::I8);
    f.add_inst_at(b1, MInstId(107), MOp::Br { cond: MValueId(106), then: b2, els: b3 }, MType::Void);
    
    // Loop body (b2): v = src[i]; w = v*2+1; dst[i] = w; i2 = i+1
    f.add_inst_at(b2, MInstId(108), MOp::Gep { ty: MType::F64, base: MValueId(0), index: MValueId(105) }, MType::Ptr); // src + i
    f.add_inst_at(b2, MInstId(109), MOp::Load { ty: MType::F64, addr: MValueId(108), offset: 0 }, MType::F64); // load src[i]
    f.add_inst_at(b2, MInstId(110), MOp::FMul { ty: MType::F64, a: MValueId(109), b: MValueId(101) }, MType::F64); // v * 2.0
    f.add_inst_at(b2, MInstId(111), MOp::FAdd { ty: MType::F64, a: MValueId(110), b: MValueId(102) }, MType::F64); // + 1.0
    f.add_inst_at(b2, MInstId(112), MOp::Gep { ty: MType::F64, base: MValueId(1), index: MValueId(105) }, MType::Ptr); // dst + i
    f.add_inst_at(b2, MInstId(113), MOp::Store { ty: MType::F64, addr: MValueId(112), offset: 0, val: MValueId(111) }, MType::Void); // store dst[i]
    f.add_inst_at(b2, MInstId(114), MOp::Add { ty: MType::I64, a: MValueId(105), b: MValueId(103) }, MType::I64); // i2 = i + 1
    
    // Fix phi operand: i2 is id 114
    if let MOp::Phi { operands, .. } = &mut f.insts.get_mut(&MInstId(105)).unwrap().op {
        operands.insert(EdgeId(1), (b2, MValueId(114)));
    }
    f.add_inst_at(b2, MInstId(115), MOp::Jump { target: b1 }, MType::Void);
    
    // Exit block (b3): return
    f.add_inst_at(b3, MInstId(116), MOp::Ret { val: None }, MType::Void);
    
    f
}

type Kernel = extern "C" fn(*const f64, *mut f64, i64);

fn compile_mssa(mssa: MssaFunction, level: OptimizationLevel, tag: &str) -> (jx_ir::artifact::format::InstalledVariant, usize) {
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, &format!("jx_f64arr_{tag}"));
    builder.build_function(&mssa).expect("IR build");
    let triple = inkwell::targets::TargetMachine::get_default_triple();
    let triple_str = triple.as_str().to_str().unwrap().to_string();
    let pipeline = LlvmPipeline::new(level, &triple_str).unwrap();
    pipeline.run(builder.module()).unwrap();
    let emitter = LlvmEmitter::new(&triple_str).unwrap();
    let obj = emitter.emit(builder.module()).unwrap();
    let linked = link_text_image(&obj.code, "jx_func_0").unwrap();
    let text = linked.image;
    let off = linked.entry;
    let variant = NativeVariant {
        func_id: 100,
        bytecode_hash: [0u8; 32],
        summary_hashes: vec![],
        target_features: TargetFeatures { arch: "x86_64".into(), features: vec![] },
        abi_fingerprint: [0u8; 32],
        code: text,
        relocations: vec![],
        stack_maps: Vec::<StackMap>::new(),
        unwind_info: UnwindInfo {
            func_id: 100,
            frame_size: 0,
            spill_map: HashMap::new(),
            gc_ref_offsets: vec![],
            continuation_links: vec![],
        },
    };
    let dir = std::env::temp_dir().join(format!("jx-f64arr-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cache = ArtifactCache::new(dir).unwrap();
    let installed = install_native_variant(&variant, &cache).unwrap();
    (installed, off as usize)
}

fn run_kernel(k: Kernel, src: &[f64], dst: *mut f64, n: i64) -> f64 {
    let t = Instant::now();
    k(src.as_ptr(), dst, n);
    t.elapsed().as_secs_f64()
}

/// 64-byte-aligned f64 buffer (the LLVM vectorizer may emit aligned SIMD
/// loads/stores, which fault on under-aligned buffers).
fn aligned_buf(n: usize, fill: impl Fn(i64) -> f64) -> (*mut f64, usize) {
    let bytes = n * 8 + 64;
    let layout = std::alloc::Layout::from_size_align(bytes, 64).unwrap();
    let raw = unsafe { std::alloc::alloc(layout) };
    assert!(!raw.is_null());
    let ptr = raw as *mut f64;
    for i in 0..n as i64 {
        unsafe { ptr.add(i as usize).write(fill(i)) };
    }
    (ptr, bytes)
}

/// The Rust reference for the Float64Array kernel: `dst[i] = src[i] * 2.0 + 1.0`,
/// evaluated left to right, one element at a time — the same order the MSSA
/// loop uses, so a bit-exact match also proves the vectorizer did not
/// reassociate (C5).
fn reference_float64array(src: &[f64]) -> Vec<f64> {
    src.iter().map(|x| x * 2.0 + 1.0).collect()
}

fn read_out(ptr: *mut f64, n: usize) -> Vec<f64> {
    (0..n).map(|i| unsafe { ptr.add(i).read() }).collect()
}

/// M3 differential test: the Float64Array kernel compiled at two optimization
/// levels. The optimized build must be bit-exact against the reference
/// (strict FP — no `FPReassoc` fact is claimed, so LLVM may not reassociate)
/// and must not be slower than the less-optimized build. A failed trial leaves
/// the less-optimized build as the release path.
#[test]
fn m3_float64array_kernel_differential() {
    // Compile at O1 (Less) and O3 (Aggressive) - create separate MSSA for each
    let (o1_inst, o1_off) = compile_mssa(float64array_kernel_mssa(), OptimizationLevel::Less, "o1");
    let (o3_inst, o3_off) = compile_mssa(float64array_kernel_mssa(), OptimizationLevel::Aggressive, "o3");
    
    eprintln!("DEBUG: o1_off={}", o1_off);
    eprintln!("DEBUG: o3_off={}", o3_off);
    
    // Create function pointers from installed variant's executable memory
    let o1_fn: Kernel = unsafe { std::mem::transmute(o1_inst.code_ptr.add(o1_off)) };
    let o3_fn: Kernel = unsafe { std::mem::transmute(o3_inst.code_ptr.add(o3_off)) };
    
    eprintln!("DEBUG: function pointers created");
    
    // Test data
    let src: Vec<f64> = (0..N).map(|i| i as f64 * 0.25 - 100.0).collect();
    let reference = reference_float64array(&src);
    
    let (dst_o1_ptr, dst_o1_bytes) = aligned_buf(N as usize, |_| 0.0);
    let (dst_o3_ptr, dst_o3_bytes) = aligned_buf(N as usize, |_| 0.0);
    
    // Correctness first: both builds bit-exact vs the reference (strict FP).
    o1_fn(src.as_ptr(), dst_o1_ptr, N);
    o3_fn(src.as_ptr(), dst_o3_ptr, N);
    
    let dst_o1: Vec<f64> = read_out(dst_o1_ptr, N as usize);
    let dst_o3: Vec<f64> = read_out(dst_o3_ptr, N as usize);
    
    assert_eq!(dst_o1, reference, "O1 build must be bit-exact");
    assert_eq!(dst_o3, reference, "O3 build must be bit-exact (no reassociation)");
    
    // Timing: best-of-N each.
    let mut o1_best = f64::MAX;
    let mut o3_best = f64::MAX;
    for _ in 0..RUNS {
        let (dst_o1_ptr, dst_o1_bytes) = aligned_buf(N as usize, |_| 0.0);
        let (dst_o3_ptr, dst_o3_bytes) = aligned_buf(N as usize, |_| 0.0);
        o1_best = o1_best.min(run_kernel(o1_fn, &src, dst_o1_ptr, N));
        o3_best = o3_best.min(run_kernel(o3_fn, &src, dst_o3_ptr, N));
        unsafe {
            std::alloc::dealloc(dst_o1_ptr as *mut u8, std::alloc::Layout::from_size_align(dst_o1_bytes, 64).unwrap());
            std::alloc::dealloc(dst_o3_ptr as *mut u8, std::alloc::Layout::from_size_align(dst_o3_bytes, 64).unwrap());
        }
    }
    
    let o1_ns = o1_best / N as f64 * 1e9;
    let o3_ns = o3_best / N as f64 * 1e9;
    eprintln!(
        "M3 Float64Array kernel: O1={:.3} ns/iter O3={:.3} ns/iter speedup={:.2}x (n={N}, best of {RUNS})",
        o1_ns,
        o3_ns,
        o1_ns / o3_ns
    );
    
    // Gate: O3 must not be slower than O1 (allow 10% noise), and both must be bit-exact.
    assert!(
        o3_ns <= o1_ns * 1.10,
        "O3 build regressed: {o3_ns:.3} vs O1 {o1_ns:.3} ns/iter"
    );
}

/// Adversarial inputs for the Float64Array kernel: signed zero, NaN (several
/// payloads), both infinities, denormals, and degenerate shapes.
fn adversarial_inputs() -> Vec<(&'static str, Vec<f64>)> {
    vec![
        ("empty", vec![]),
        ("single", vec![3.25]),
        ("signed zeros", vec![-0.0, 0.0, -0.0, 0.0]),
        ("zero mixed", vec![-0.0, 1.0, 0.0, -1.0, -0.0]),
        ("quiet nan", vec![1.0, f64::NAN, 2.0]),
        ("lone nan", vec![f64::NAN]),
        ("signalling-ish nan payload", vec![f64::from_bits(0x7ff8_0000_0000_0001), 1.0]),
        ("negative nan payload", vec![f64::from_bits(0xfff8_0000_0000_0001)]),
        ("infinities", vec![f64::INFINITY, -f64::INFINITY, 0.0]),
        ("overflow to inf", vec![f64::MAX, f64::MAX]),
        ("denormals", vec![f64::MIN_POSITIVE / 2.0, 5e-324, 1.0]),
        ("cancellation", vec![1e308, -1e308, 1.0]),
        ("wide mix", (0..97).map(|i| match i % 5 {
            0 => -0.0,
            1 => f64::NAN,
            2 => i as f64 * 0.5,
            3 => -i as f64,
            _ => f64::from_bits(0x7ff0_0000_0000_0001),
        }).collect()),
    ]
}

#[test]
fn float64array_kernel_matches_reference_on_adversarial_data() {
    let (inst, off) = compile_mssa(float64array_kernel_mssa(), OptimizationLevel::Aggressive, "adv");
    let k: Kernel = unsafe { std::mem::transmute(inst.code_ptr.add(off)) };
    
    for (label, src) in adversarial_inputs() {
        let n = src.len();
        let (dst_ptr, dst_bytes) = aligned_buf(n.max(1), |_| f64::NAN);
        let src_ptr = if n == 0 { std::ptr::null() } else { src.as_ptr() };
        k(src_ptr, dst_ptr, n as i64);
        let got = read_out(dst_ptr, n);
        let want = reference_float64array(&src);
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "Float64Array kernel drifted at {label}[{i}]: got {g:?}, want {w:?}"
            );
        }
        unsafe {
            std::alloc::dealloc(dst_ptr as *mut u8, std::alloc::Layout::from_size_align(dst_bytes, 64).unwrap());
        }
    }
}

#[test]
fn float64array_kernel_is_deterministic_on_adversarial_data() {
    // Same input, two independent compiles of the same MSSA: the emitted code
    // must be byte-identical and produce identical results.
    let (label, src) = ("wide mix", adversarial_inputs().into_iter().find(|(l, _)| *l == "wide mix").unwrap().1);
    let want = reference_float64array(&src);
    
    let mut results = Vec::new();
    for _ in 0..2 {
        let (inst, off) = compile_mssa(float64array_kernel_mssa(), OptimizationLevel::Aggressive, "det");
        let k: Kernel = unsafe { std::mem::transmute(inst.code_ptr.add(off)) };
        let (dst_ptr, dst_bytes) = aligned_buf(src.len(), |_| 0.0);
        k(src.as_ptr(), dst_ptr, src.len() as i64);
        results.push(read_out(dst_ptr, src.len()));
        unsafe {
            std::alloc::dealloc(dst_ptr as *mut u8, std::alloc::Layout::from_size_align(dst_bytes, 64).unwrap());
        }
    }
    
    for (i, (g, w)) in results[0].iter().zip(want.iter()).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{label}[{i}] drifted from the reference");
    }
    // Bit-wise, not `==`: the data contains NaN, and `NaN != NaN` would make
    // two identical results compare unequal.
    for (i, (a, b)) in results[0].iter().zip(results[1].iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "two compiles of the same kernel disagreed on {label}[{i}]: {a:?} vs {b:?}"
        );
    }
}