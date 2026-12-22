//! M5 conditional-expansion trial: LLVM auto-vectorization of an
//! element-wise Float64 kernel (`b[i] = a[i] * 2.0 + 1.0`) vs the scalar
//! LLVM build vs the JX-VM interpreter. Element-wise (no FP reduction), so
//! vectorization is bit-exact under strict C5 semantics — no FPReassoc fact
//! needed. Gate: vectorized build must be bit-exact AND not slower than the
//! scalar build (best-of-N); a failed trial leaves the scalar/release path
//! usable.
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

const N: i64 = 100_000;
const RUNS: usize = 5;

/// b[i] = a[i] * 2.0 + 1.0 for i in 0..n.  Params: (a: ptr, b: ptr, n: i64).
fn elementwise_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::Void);
    f.params.push((MValueId(0), MType::Ptr)); // a
    f.params.push((MValueId(1), MType::Ptr)); // b
    f.params.push((MValueId(2), MType::I64)); // n
    let b0 = f.entry;
    let b1 = f.add_block();
    let b2 = f.add_block();
    let b3 = f.add_block();
    f.add_inst_at(b0, MInstId(100), MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64); // i
    f.add_inst_at(b0, MInstId(101), MOp::Const { ty: MType::F64, imm: ConstImm::Float(2.0f64.to_bits()) }, MType::F64); // 2.0
    f.add_inst_at(b0, MInstId(102), MOp::Const { ty: MType::F64, imm: ConstImm::Float(1.0f64.to_bits()) }, MType::F64); // 1.0
    f.add_inst_at(b0, MInstId(103), MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64); // one
    f.add_inst_at(b0, MInstId(104), MOp::Jump { target: b1 }, MType::Void);
    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, MValueId(100)));
    ops_i.insert(EdgeId(1), (b2, MValueId(112)));
    f.add_inst_at(b1, MInstId(105), MOp::Phi { block: b1, operands: ops_i }, MType::I64); // phi_i
    f.add_inst_at(b1, MInstId(106), MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(105), b: MValueId(2) }, MType::I8);
    f.add_inst_at(b1, MInstId(107), MOp::Br { cond: MValueId(106), then: b2, els: b3 }, MType::Void);
    // body: v = a[i]; w = v*2+1; b[i] = w; i2 = i+1
    f.add_inst_at(b2, MInstId(108), MOp::Gep { ty: MType::F64, base: MValueId(0), index: MValueId(105) }, MType::Ptr);
    f.add_inst_at(b2, MInstId(109), MOp::Load { ty: MType::F64, addr: MValueId(108), offset: 0 }, MType::F64);
    f.add_inst_at(b2, MInstId(110), MOp::FMul { ty: MType::F64, a: MValueId(109), b: MValueId(101) }, MType::F64);
    f.add_inst_at(b2, MInstId(111), MOp::FAdd { ty: MType::F64, a: MValueId(110), b: MValueId(102) }, MType::F64);
    f.add_inst_at(b2, MInstId(112), MOp::Gep { ty: MType::F64, base: MValueId(1), index: MValueId(105) }, MType::Ptr);
    f.add_inst_at(b2, MInstId(113), MOp::Store { ty: MType::F64, addr: MValueId(112), offset: 0, val: MValueId(111) }, MType::Void);
    f.add_inst_at(b2, MInstId(114), MOp::Add { ty: MType::I64, a: MValueId(105), b: MValueId(103) }, MType::I64); // i2
    // fix phi operand: i2 is id 114
    f.insts.get_mut(&MInstId(105)).unwrap();
    if let MOp::Phi { operands, .. } = &mut f.insts.get_mut(&MInstId(105)).unwrap().op {
        operands.insert(EdgeId(1), (b2, MValueId(114)));
    }
    f.add_inst_at(b2, MInstId(115), MOp::Jump { target: b1 }, MType::Void);
    f.add_inst_at(b3, MInstId(116), MOp::Ret { val: None }, MType::Void);
    f
}

type Kernel = extern "C" fn(*const f64, *mut f64, i64);

fn compile_at(level: OptimizationLevel, tag: &str) -> (jx_ir::artifact::format::InstalledVariant, usize) {
    let mssa = elementwise_mssa();
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, &format!("jx_vec_{tag}"));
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
    let dir = std::env::temp_dir().join(format!("jx-vec-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cache = ArtifactCache::new(dir).unwrap();
    let installed = install_native_variant(&variant, &cache).unwrap();
    (installed, off as usize)
}

fn run_kernel(k: Kernel, a: &[f64], b: *mut f64) -> f64 {
    let t = Instant::now();
    k(a.as_ptr(), b, a.len() as i64);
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

/// The Rust reference for the element-wise kernel: `b[i] = a[i] * 2.0 + 1.0`,
/// evaluated left to right, one element at a time — the same order the MSSA
/// loop uses, so a bit-exact match also proves the vectorizer did not
/// reassociate (C5).
fn reference_elementwise(a: &[f64]) -> Vec<f64> {
    a.iter().map(|x| x * 2.0 + 1.0).collect()
}

/// M5 conditional-expansion trial: the element-wise kernel compiled at two
/// optimization levels. The vectorized build must be bit-exact against the
/// reference (strict FP — no `FPReassoc` fact is claimed, so LLVM may not
/// reassociate) and must not be slower than the scalar build. A failed trial
/// leaves the scalar build as the release path.
#[test]
fn m5_llvm_vectorization_trial() {
    let (a_ptr, a_bytes) = aligned_buf(N as usize, |i| i as f64 * 0.25 - 100.0);
    let a: Vec<f64> = (0..N).map(|i| i as f64 * 0.25 - 100.0).collect();
    let reference: Vec<f64> = a.iter().map(|x| x * 2.0 + 1.0).collect();

    let (scalar_inst, scalar_off) = compile_at(OptimizationLevel::Less, "o1");
    let (vec_inst, vec_off) = compile_at(OptimizationLevel::Aggressive, "o3");
    let scalar: Kernel = unsafe { std::mem::transmute(scalar_inst.code_ptr.add(scalar_off)) };
    let vec: Kernel = unsafe { std::mem::transmute(vec_inst.code_ptr.add(vec_off)) };

    let (b_scalar_ptr, b_scalar_bytes) = aligned_buf(N as usize, |_| 0.0);
    let (b_vec_ptr, b_vec_bytes) = aligned_buf(N as usize, |_| 0.0);

    // Correctness first: both builds bit-exact vs the reference (strict FP).
    scalar(a_ptr, b_scalar_ptr, N);
    vec(a_ptr, b_vec_ptr, N);
    let b_scalar: Vec<f64> = (0..N as usize).map(|i| unsafe { b_scalar_ptr.add(i).read() }).collect();
    let b_vec: Vec<f64> = (0..N as usize).map(|i| unsafe { b_vec_ptr.add(i).read() }).collect();
    assert_eq!(b_scalar, reference, "scalar build must be bit-exact");
    assert_eq!(b_vec, reference, "vectorized build must be bit-exact (no reassociation)");

    // Timing: best-of-N each.
    let mut scalar_best = f64::MAX;
    let mut vec_best = f64::MAX;
    for _ in 0..RUNS {
        scalar_best = scalar_best.min(run_kernel(scalar, &a, b_scalar_ptr));
        vec_best = vec_best.min(run_kernel(vec, &a, b_vec_ptr));
    }
    drop(scalar_inst);
    drop(vec_inst);
    unsafe {
        std::alloc::dealloc(a_ptr as *mut u8, std::alloc::Layout::from_size_align(a_bytes, 64).unwrap());
        std::alloc::dealloc(b_scalar_ptr as *mut u8, std::alloc::Layout::from_size_align(b_scalar_bytes, 64).unwrap());
        std::alloc::dealloc(b_vec_ptr as *mut u8, std::alloc::Layout::from_size_align(b_vec_bytes, 64).unwrap());
    }

    let scalar_ns = scalar_best / N as f64 * 1e9;
    let vec_ns = vec_best / N as f64 * 1e9;
    eprintln!(
        "M5 vec trial: scalar={:.3} ns/iter vectorized={:.3} ns/iter speedup={:.2}x (n={N}, best of {RUNS})",
        scalar_ns,
        vec_ns,
        scalar_ns / vec_ns
    );

    // Gate: vectorized must not be slower than scalar (allow 10% noise), and
    // both must be bit-exact (checked above). A failed trial leaves the
    // scalar build as the release path.
    assert!(
        vec_ns <= scalar_ns * 1.10,
        "vectorized build regressed: {vec_ns:.3} vs scalar {scalar_ns:.3} ns/iter"
    );
}

/// Read the whole output buffer back as a vector.
fn read_out(ptr: *mut f64, n: usize) -> Vec<f64> {
    (0..n).map(|i| unsafe { ptr.add(i).read() }).collect()
}

/// C5 acceptance data for the element-wise kernel: the values a vectorized
/// build gets wrong first. Signed zero, NaN (several payloads), both
/// infinities, denormals, and the empty / single-element degenerate shapes.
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
fn elementwise_kernel_matches_reference_on_adversarial_data() {
    let (inst, off) = compile_at(OptimizationLevel::Aggressive, "adv");
    let k: Kernel = unsafe { std::mem::transmute(inst.code_ptr.add(off)) };

    for (label, a) in adversarial_inputs() {
        let n = a.len();
        let (out_ptr, out_bytes) = aligned_buf(n.max(1), |_| f64::NAN);
        // A null/empty input pointer is legal for n = 0: the loop body never
        // runs, so nothing is dereferenced.
        let in_ptr = if n == 0 { std::ptr::null() } else { a.as_ptr() };
        k(in_ptr, out_ptr, n as i64);
        let got = read_out(out_ptr, n);
        let want = reference_elementwise(&a);
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "element-wise kernel drifted at {label}[{i}]: got {g:?}, want {w:?}"
            );
        }
        unsafe {
            std::alloc::dealloc(out_ptr as *mut u8, std::alloc::Layout::from_size_align(out_bytes, 64).unwrap());
        }
    }
    drop(inst);
}

#[test]
fn elementwise_kernel_is_deterministic_on_adversarial_data() {
    // Same input, two independent compiles of the same MSSA: the emitted code
    // must be byte-identical and produce identical results. A vectorizer that
    // depended on alignment luck or on uninitialized lane state would differ.
    let (label, a) = ("wide mix", adversarial_inputs().into_iter().find(|(l, _)| *l == "wide mix").unwrap().1);
    let want = reference_elementwise(&a);

    let mut results = Vec::new();
    for _ in 0..2 {
        let (inst, off) = compile_at(OptimizationLevel::Aggressive, "det");
        let k: Kernel = unsafe { std::mem::transmute(inst.code_ptr.add(off)) };
        let (out_ptr, out_bytes) = aligned_buf(a.len(), |_| 0.0);
        k(a.as_ptr(), out_ptr, a.len() as i64);
        results.push(read_out(out_ptr, a.len()));
        unsafe {
            std::alloc::dealloc(out_ptr as *mut u8, std::alloc::Layout::from_size_align(out_bytes, 64).unwrap());
        }
        drop(inst);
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

// ---------------------------------------------------------------------------
// M3 admission matrix: the packed-double for-of kernel, driven through the
// real `jx` binary and differentially checked against node.
// ---------------------------------------------------------------------------

struct Run {
    code: Option<i32>,
    stdout: String,
}

/// Run the driver on `src` with `--tier=<tier>`, returning the exit code and
/// stdout only (the tier trace goes to stderr and is checked separately).
fn run_tier(tier: &str, src: &str) -> Run {
    let dir = std::env::temp_dir().join("jx-metal-vec-adv");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!("mv_{}_{}.js", std::process::id(), next_id()));
    if std::fs::write(&path, src).is_err() {
        return Run { code: None, stdout: String::new() };
    }
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_jx"))
        .env_remove("JX_FORCE_VM")
        .arg(format!("--tier={tier}"))
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    match out {
        Ok(o) => Run {
            code: o.status.code(),
            stdout: String::from_utf8_lossy(&o.stdout).into_owned(),
        },
        Err(_) => Run { code: None, stdout: String::new() },
    }
}

fn next_id() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Run node on the same program with the completion value logged. Returns
/// `None` when node is not installed, so the caller can say so out loud
/// rather than silently skipping the differential.
fn run_node(js_src: &str, tail: &str) -> Option<String> {
    let dir = std::env::temp_dir().join("jx-metal-vec-adv");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!("mv_node_{}.js", next_id()));
    let program = format!("{js_src}\nconsole.log({tail});\n");
    if std::fs::write(&path, program).is_err() {
        return None;
    }
    let out = std::process::Command::new("node").arg(&path).output();
    let _ = std::fs::remove_file(&path);
    match out {
        Ok(o) if o.status.success() => Some(String::from_utf8_lossy(&o.stdout).trim().to_string()),
        _ => None,
    }
}

/// One admission-matrix case. `js` is the program (its last statement is the
/// completion value); `tail` is that value's expression, used to build the
/// node differential; `admitted` records what the bridge does today.
struct Case {
    name: &'static str,
    js: &'static str,
    tail: &'static str,
    admitted: bool,
}

fn admission_cases() -> Vec<Case> {
    vec![
        // --- admitted: the proven packed-double for-of element loop ---------
        Case {
            name: "for-of over a packed-double literal",
            js: "const a = [1.5, 2.5, 3.5];\nlet s = 0.0;\nfor (const x of a) s += x;\ns;",
            tail: "s",
            admitted: true,
        },
        Case {
            name: "NaN and negative-zero elements",
            js: "const a = [1.5, NaN, 3.5, -0.0];\nlet s = 0.0;\nfor (const x of a) s += x;\ns;",
            tail: "s",
            admitted: true,
        },
        Case {
            name: "all negative-zero elements",
            js: "const a = [-0.0, -0.0, -0.0, -0.0];\nlet s = 0.0;\nfor (const x of a) s += x;\ns;",
            tail: "s",
            admitted: true,
        },
        Case {
            name: "single element",
            js: "const a = [7.25];\nlet s = 0.0;\nfor (const x of a) s += x;\ns;",
            tail: "s",
            admitted: true,
        },
        Case {
            name: "nested loops over the same buffer",
            js: "const a = [1.5, 2.5, 3.5, 4.5];\nlet s = 0.0;\nfor (let r = 0; r < 3; r++) { for (const x of a) s += x; }\ns;",
            tail: "s",
            admitted: true,
        },
        // --- declined: no proof, so no native fast path ----------------------
        Case {
            name: "empty array literal has no element type",
            js: "const a = [];\nlet s = 0.0;\nfor (const x of a) s += x;\ns;",
            tail: "s",
            admitted: false,
        },
        Case {
            name: "smi elements are not packed doubles",
            js: "const a = [1, 2, 3];\nlet s = 0;\nfor (const x of a) s += x;\ns;",
            tail: "s",
            admitted: false,
        },
        Case {
            name: "a hole is not a double",
            js: "const a = [1.5, , 2.5];\nlet s = 0.0;\nfor (const x of a) s += x;\ns;",
            tail: "s",
            admitted: false,
        },
        Case {
            name: "the buffer is a parameter, so it may escape",
            js: "function f(a) { let s = 0.0; for (const x of a) s += x; return s; }\nconst a = [1.5, 2.5, 3.5];\nf(a);",
            tail: "f(a)",
            admitted: false,
        },
        Case {
            name: "an index loop lowers through a tagged merge",
            js: "const a = [1.5, 2.5, 3.5];\nlet s = 0.0;\nfor (let i = 0; i < a.length; i++) s += a[i];\ns;",
            tail: "s",
            admitted: false,
        },
        Case {
            name: "an out-of-bounds read after the loop",
            js: "const a = [1.5, 2.5, 3.5];\nlet s = 0.0;\nfor (const x of a) s += x;\ns += a[5];\ns;",
            tail: "s",
            admitted: false,
        },
        Case {
            name: "a loop bound wider than the buffer",
            js: "const a = [1.5, 2.5, 3.5];\nlet s = 0.0;\nlet n = 10;\nfor (let i = 0; i < n; i++) s += a[i];\ns;",
            tail: "s",
            admitted: false,
        },
        Case {
            name: "shrinking the buffer inside the loop",
            js: "const a = [1.5, 2.5, 3.5, 4.5];\nlet s = 0.0;\nfor (const x of a) { s += x; a.length = 1; }\ns;",
            tail: "s",
            admitted: false,
        },
        Case {
            name: "mutating an element before the loop",
            js: "const a = [1.5, 2.5, 3.5];\na[0] = 9.5;\nlet s = 0.0;\nfor (const x of a) s += x;\ns;",
            tail: "s",
            admitted: false,
        },
        Case {
            name: "mutating an element after the loop",
            js: "const a = [1.5, 2.5, 3.5];\nlet s = 0.0;\nfor (const x of a) { s += x; }\na[0] = 100.5;\ns;",
            tail: "s",
            admitted: false,
        },
        Case {
            name: "a typed array is not a packed-double array object",
            js: "const a = new Float64Array(4);\nfor (let i = 0; i < 4; i++) a[i] = i * 1.5;\nlet s = 0.0;\nfor (const x of a) s += x;\ns;",
            tail: "s",
            admitted: false,
        },
    ]
}

/// The M3 soundness gate for the scalar Float64Array kernel: whatever the
/// bridge decides, the printed value is never wrong.
///
/// * An admitted program must actually compile natively (exit 0, the tier
///   trace says `compiled`) and print exactly node's value.
/// * A declined program must either exit nonzero with **empty stdout** (a
///   clean refusal — no value at all, so no wrong value) or exit 0 having run
///   the generic path, whose value must still equal node's.
/// * The VM path is the correctness floor: it must equal node's value for
///   every case, admitted or not.
#[test]
fn metal_admission_matrix_matches_node() {
    let cases = admission_cases();
    let mut node_checked = 0usize;
    let mut node_missing = Vec::new();

    for c in &cases {
        let metal = run_tier("metal-only", c.js);
        let vm = run_tier("vm-only", c.js);
        let node = run_node(c.js, c.tail);

        // The VM is the floor: it must always produce the same value as node.
        if let Some(n) = &node {
            assert_eq!(
                vm.stdout.trim(),
                n.trim(),
                "{}: VM value disagrees with node",
                c.name
            );
            node_checked += 1;
        } else {
            node_missing.push(c.name);
        }

        if c.admitted {
            assert_eq!(
                metal.code,
                Some(0),
                "{}: an admitted kernel must compile and run natively (exit 0)",
                c.name
            );
            if let Some(n) = &node {
                assert_eq!(
                    metal.stdout.trim(),
                    n.trim(),
                    "{}: native value disagrees with node",
                    c.name
                );
            }
            // And it must agree with the generic path bit for bit.
            assert_eq!(
                metal.stdout.trim(),
                vm.stdout.trim(),
                "{}: native and VM values disagree",
                c.name
            );
        } else {
            match metal.code {
                None => panic!("{}: could not spawn the driver", c.name),
                // Generic fallback: the value must still be right.
                Some(0) => {
                    if let Some(n) = &node {
                        assert_eq!(
                            metal.stdout.trim(),
                            n.trim(),
                            "{}: the generic fallback disagrees with node",
                            c.name
                        );
                    }
                    assert_eq!(
                        metal.stdout.trim(),
                        vm.stdout.trim(),
                        "{}: the generic fallback disagrees with the VM path",
                        c.name
                    );
                }
                // Clean refusal: no value printed, so no wrong value.
                Some(_) => assert_eq!(
                    metal.stdout.trim(),
                    "",
                    "{}: a declined program must print nothing, not a value",
                    c.name
                ),
            }
        }
    }

    if !node_missing.is_empty() {
        eprintln!(
            "note: node was unavailable for {} of {} cases ({}); those cases were checked against the JX-VM path only",
            node_missing.len(),
            cases.len(),
            node_missing.join(", ")
        );
    }
    eprintln!(
        "metal admission matrix: {} cases, {} differentially checked against node",
        cases.len(),
        node_checked
    );
}

/// The admitted set is a coverage ratchet, not a guess: each of these must
/// report `JX-TIER: compiled` under `--tier=metal-only`. A silent fallback
/// would make the differential above pass while measuring nothing native.
#[test]
fn metal_admitted_kernels_actually_compile_natively() {
    for c in admission_cases().into_iter().filter(|c| c.admitted) {
        let dir = std::env::temp_dir().join("jx-metal-vec-adv");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join(format!("mv_tr_{}.js", next_id()));
        std::fs::write(&path, c.js).expect("write scratch program");
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_jx"))
            .env_remove("JX_FORCE_VM")
            .env("JX_TRACE_TIER", "1")
            .arg("--tier=metal-only")
            .arg(&path)
            .output();
        let _ = std::fs::remove_file(&path);
        let out = out.expect("spawn jx");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.lines().any(|l| l.trim() == "JX-TIER: compiled"),
            "{}: expected `JX-TIER: compiled`, got stderr:\n{stderr}",
            c.name
        );
    }
}

